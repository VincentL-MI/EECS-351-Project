import tsfel
import json
from pathlib import Path
import pandas as pd
import sys
import datetime
from models import Tree, KNN, Bayes, SVM, NN
import matplotlib.pyplot as plt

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

def extract(files, t_cfg, j_cfg):
    windows, labels, groups = [], [], []

    for f in files:
        data = pd.read_csv(f)[list(j_cfg.get("train_cols", []))].dropna()
        if len(data) < w_s:
            print(f"Skipping {f.name}: only {len(data)} usable rows")
            continue
        X_f = tsfel.time_series_features_extractor(
                t_cfg, data, fs=100, window_size=w_s,
                overlap=ov, verbose=0) #tsfel overlap is a fraction (0-1)
        windows.append(X_f)
        labels += [file_label(f)] * len(X_f)
        groups += [f.name.split("_")[0]] * len(X_f) # group by recording session/date

    return pd.concat(windows, ignore_index=True), labels, groups

def train_test(j_cfg, stamp):
    t_cfg = tsfel.get_features_by_domain()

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
        else:
            print("Model not supported: " + m)

def main() -> int:
    global w_s, ov
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    root = Path(__file__).resolve().parent.parent
    j_cfg = json.loads((root / "splits/data_split.json").read_text())

    w_s = j_cfg.get("window_size")
    ov = j_cfg.get("overlap")
    
    load_split(j_cfg)
    train_test(j_cfg, stamp)
    
    if(plot_on):
        plt.show()
    return 0

if __name__ == '__main__':
    sys.exit(main())
