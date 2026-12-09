import tsfel
import json
from pathlib import Path
import pandas as pd
import sys
import datetime
from models import Tree, KNN, Bayes, SVM, NN, Forest
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import firwin, convolve
from numpy import fft
import numpy as np

plot_on = False

#The split of test and train files, load_split must be called for these to be populated
test_files, train_files = [], []

LABEL_ALIASES = {"APULL": "PULL"} #Treat APULL and PULL as one category 

def file_label(file):
    #File names look like 011224_APULL_W61_S1_... -> the 2nd token is the exercise
    tag = file.name.split("_")[1]
    return LABEL_ALIASES.get(tag, tag)

def check_tag(file, folder, classes):
    if file_label(file) in classes:
        folder.append(file)

def load_split(j_cfg):
    test_groups = set(j_cfg.get("test_groups", []))
    classes = set(j_cfg["classes"])

    root = Path(__file__).resolve().parent.parent #data_dirs are relative to the project root, not the cwd
    for folder in j_cfg["data_dirs"]:
        for file in sorted((root / folder).glob("*.csv")):
            if any(f == folder for f in test_groups):
                check_tag(file, test_files, classes)
            else:
                check_tag(file, train_files, classes)

def filter(cutoff, signal):
    h = firwin(101, cutoff, pass_zero='lowpass', fs=100)
    sig_out = convolve(h,signal)
    return sig_out



def compute_correlations(windows_repeated, X_f):
    sensor_col_names = ["rotationRate", "gravity", "acceleration"]
    for id, win in enumerate(windows_repeated):
        for s in sensor_col_names:
            columns = [f"wristMotion_{s}X", f"wristMotion_{s}Y", f"wristMotion_{s}Z"]
            correlation_matrix = win[columns].corr()
            X_f.loc[id, s+"xy_corr"] = correlation_matrix.loc[f"wristMotion_{s}X", f"wristMotion_{s}Y"]
            X_f.loc[id, s+"xz_corr"] = correlation_matrix.loc[f"wristMotion_{s}X", f"wristMotion_{s}Z"]
            X_f.loc[id, s+"yz_corr"] = correlation_matrix.loc[f"wristMotion_{s}Z", f"wristMotion_{s}Y"]

    return X_f

def compute_prominant_freq(windows_repeated, X_f):
    sensor_col_names = ["rotationRate", "gravity", "acceleration"] #, "quaternion"]
    for id, win in enumerate(windows_repeated):
        for s in sensor_col_names:
            columns = [f"wristMotion_{s}X", f"wristMotion_{s}Y", f"wristMotion_{s}Z"]
            for c in columns:
                # Do the math on: win[c]
                #Calculate FFT frequencies
                size = win[c].size
                fft_freq = fft.rfftfreq(size, 1./100)
                #Calculate FFT
                win_fft = np.abs(fft.rfft(win[c]))
                #Pull out peaks
                peaks, peak_properties = signal.find_peaks(win_fft, height=0)
                
                peaks_sorted = peaks[np.argsort(peak_properties["peak_heights"])[::-1]]

                #Assign top 5 frequencies 
                for i in range(5):
                    if(i < peaks.size):
                        bin_index = peaks_sorted[i]
                        X_f.loc[id, c+f"_freq{i}_magnitude"] = win_fft[bin_index]
                        X_f.loc[id, c+f"_freq{i}"] = fft_freq[bin_index]
                    else:
                        X_f.loc[id, c+f"_freq{i}_magnitude"] = 0.0
                        X_f.loc[id, c+f"_freq{i}"] = 0.0


    return X_f

def extract(files, t_cfg, j_cfg):
    windows, labels, groups = [], [], []

    for f in files:
        data = pd.read_csv(f)[list(j_cfg.get("train_cols", []))].dropna()
        if len(data) < w_s:
            print(f"Skipping {f.name}: only {len(data)} usable rows")
            continue

        data_filtered = pd.DataFrame()
        
        if(j_cfg.get("filter") == True):
            i = 0
            for label, values in data.items():
                data_filtered.insert(i, label, filter(j_cfg.get("cutoff"), values)) 
                i += 1

            X_f = tsfel.time_series_features_extractor(
                            t_cfg, data_filtered, fs=100, window_size=w_s,
                            overlap=ov, verbose=0)
        else:
            #tsfel.time_series_features_extractor returns: 
            # A DataFrame containing the extracted features, where: 
            # - Columns represent the names of the features. 
            # - Rows contain the feature values for each signal window.
            X_f = tsfel.time_series_features_extractor(
                                        t_cfg, data, fs=100, window_size=w_s,
                                        overlap=ov, verbose=0)

             
            windows_repeated = tsfel.utils.signal_processing.signal_window_splitter(data, window_size=w_s,
                                        overlap=ov) 

            if(j_cfg.get("compute_additional_features") == True):
                #Calculate Pearson Correlation Coefficient for all 3 pairs of axis for each sensor 
                #The idea for this feature came from 
                # "Preprocessing techniques for context recognition from accelerometer data" - David Figo et. al.
                X_f = compute_correlations(windows_repeated, X_f)

                #Another paper (I dont have the reference), computed the top 5 most prominant frequencies
                #in a window. I think this will be good for determining the shape of things
                X_f = compute_prominant_freq(windows_repeated, X_f)

        windows.append(X_f)
        labels += [file_label(f)] * len(X_f)
        groups += [f.name.split("_")[0]] * len(X_f) # group by recording session/date

    return pd.concat(windows, ignore_index=True), labels, groups

def train_test(j_cfg, stamp):
    root = Path(__file__).resolve().parent.parent
    t_cfg = tsfel.get_features_by_domain(json_path = root / "knn-configs" / "my_features.json")

    # ======================================================================
    # Written by Claude (AI) - purely for debugging/convenience purposes.
    # Feature caching: "calculate_features": true in data_split.json
    # recomputes features and overwrites the cache; false loads the cache.
    # All outputs for this run go in results/<stamp>/ at the project root:
    # features_summary.txt plus each model's confusion matrix png.
    # The feature cache lives in cache/features_cache.pkl at the project root.
    # ======================================================================
    root = Path(__file__).resolve().parent.parent
    run_dir = root / "results" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving results to {run_dir}")
    cache, skip = root / "cache" / "features_cache.pkl", {"_help", "models", "calculate_features"}
    cache.parent.mkdir(exist_ok=True)
    params = lambda c: {k: v for k, v in c.items() if k not in skip}
    recalc = j_cfg.get("calculate_features", True) or not cache.exists()
    if recalc:
        X_train, Y_train, groups_train = extract(train_files, t_cfg, j_cfg)
        X_test, Y_test, groups_test = extract(test_files, t_cfg, j_cfg)
        pd.to_pickle((X_train, Y_train, groups_train, X_test, Y_test, groups_test, j_cfg), cache)
    else:
        X_train, Y_train, groups_train, X_test, Y_test, groups_test, c_cfg = pd.read_pickle(cache)
        if params(c_cfg) != params(j_cfg):
            print("WARNING: cached features were built with different data_split.json params - set calculate_features to true")
    with open(run_dir / "features_summary.txt", "w") as f:
        f.write(f"Features {'recalculated' if recalc else 'loaded from ' + str(cache)}\n\n")
        f.write("data_split.json:\n" + json.dumps(j_cfg, indent=4) + "\n\n")
        f.write(f"Train: {len(X_train)} windows | Test: {len(X_test)} windows | {X_train.shape[1]} features\n")
        # Split the feature count by where it came from (see compute_correlations /
        # compute_prominant_freq for the naming of the hand-computed ones).
        cols = pd.Series(X_train.columns)
        is_corr = cols.str.fullmatch(r"[A-Za-z]+?(xy|xz|yz)_corr")
        is_freq = cols.str.contains(r"_freq\d+(_magnitude)?$")
        f.write(f"  tsfel: {int((~is_corr & ~is_freq).sum())} | axis correlation: {int(is_corr.sum())}"
                f" | dominant frequency: {int(is_freq.sum())}\n")
        f.write(f"Train class counts: {pd.Series(Y_train).value_counts().to_dict()}\n")
        f.write(f"Test class counts:  {pd.Series(Y_test).value_counts().to_dict()}\n\n")
        f.write("Train feature stats (before clean_features):\n" + X_train.describe().T.to_string())
    # ===================== End of Claude-written block =====================

    m_s = (sorted(set(j_cfg.get("models", []))))
    for m in m_s:
        if(m == "tree"):
            tree = Tree(X_train, Y_train, X_test, Y_test, run_dir)
            tree.run(15)
        elif(m == "knn"):
            knn = KNN(X_train, Y_train, X_test, Y_test, run_dir, groups_train)
            knn.run()
        elif(m == "bayes"):
            bayes = Bayes(X_train, Y_train, X_test, Y_test, run_dir)
            bayes.run()
        elif(m == "svm"):
            svm = SVM(X_train, Y_train, X_test, Y_test, run_dir)
            svm.run()
        elif(m == "nn"):
            nn = NN(X_train, Y_train, X_test, Y_test, run_dir)
            nn.run()
        elif(m == "forest"):
            forest = Forest(X_train, Y_train, X_test, Y_test, run_dir)
            forest.run()
        else:
            print("Model not supported: " + m)

def main() -> int:
    global w_s, ov
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(__file__).resolve().parent.parent
    j_cfg = json.loads((root / "knn-configs" / "data_split.json").read_text())

    w_s = j_cfg.get("window_size")
    ov = j_cfg.get("overlap")
    
    load_split(j_cfg)
    train_test(j_cfg, stamp)
    
    if(plot_on):
        plt.show()
    return 0

if __name__ == '__main__':
    sys.exit(main())
