# For testing purposes

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

import trad_models as tm
from models import KNN

CONFIDENCE_THRESHOLD = 0.95   # Below this confidence -> "REST"
MOTION_STD_THRESHOLD = 0.05   # Minimum acceleration std (g) to count as active movement

TRIM_START_SEC = 18         # e.g., 5.0 to skip the first 5 seconds (None = from beginning)
TRIM_END_SEC = 125           # e.g., 60.0 to stop at 60 seconds (None = until end)


class SequenceKNN(KNN):
    """Uses your exact KNN.pca() + GridSearchCV pipeline, but stores the fitted model."""
    def run(self):
        self.pca()
        params = {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        }
        cv = StratifiedGroupKFold(n_splits=5)
        knn = GridSearchCV(KNeighborsClassifier(), params, cv=cv, scoring="f1_macro", n_jobs=-1)
        knn.fit(self.X_train, self.Y_train, groups=self.groups_train)
        self.best_params = knn.best_params_
        self.clf = knn


def extract_features_from_csv(csv_path: Path, t_cfg, j_cfg) -> tuple[pd.DataFrame, list, float]:
    train_cols = list(j_cfg.get("train_cols", []))
    raw_df = pd.read_csv(csv_path)
    data = raw_df[train_cols].dropna().reset_index(drop=True)

    # Apply start/end trimming at 100 Hz
    start_idx = int(TRIM_START_SEC * 100) if TRIM_START_SEC is not None else 0
    end_idx = int(TRIM_END_SEC * 100) if TRIM_END_SEC is not None else len(data)
    data = data.iloc[start_idx:end_idx].reset_index(drop=True)
    time_offset = start_idx / 100.0

    if len(data) < tm.w_s:
        raise ValueError(f"Recording too short after trimming: {len(data)} rows (need at least {tm.w_s})")

    if j_cfg.get("filter") is True:
        data_filtered = pd.DataFrame()
        for i, (label, values) in enumerate(data.items()):
            data_filtered.insert(i, label, tm.filter(j_cfg.get("cutoff"), values))
        X_f = tm.tsfel.time_series_features_extractor(
            t_cfg, data_filtered, fs=100, window_size=tm.w_s, overlap=tm.ov, verbose=0
        )
        windows_repeated = tm.tsfel.utils.signal_processing.signal_window_splitter(
            data_filtered, window_size=tm.w_s, overlap=tm.ov
        )
    else:
        X_f = tm.tsfel.time_series_features_extractor(
            t_cfg, data, fs=100, window_size=tm.w_s, overlap=tm.ov, verbose=0
        )
        windows_repeated = tm.tsfel.utils.signal_processing.signal_window_splitter(
            data, window_size=tm.w_s, overlap=tm.ov
        )
        if j_cfg.get("compute_additional_features") is True:
            X_f = tm.compute_correlations(windows_repeated, X_f)
            X_f = tm.compute_prominant_freq(windows_repeated, X_f)

    return X_f, windows_repeated, time_offset


def merge_into_timeline(window_preds: list[tuple[float, float, str, float]]) -> list[dict]:
    """Merges consecutive windows with the same label into clean start-to-end workout blocks."""
    labels = [p[2] for p in window_preds]
    smoothed = labels[:]
    for i in range(1, len(labels) - 1):
        if labels[i - 1] == labels[i + 1] and labels[i] != labels[i - 1]:
            smoothed[i] = labels[i - 1]

    segments = []
    for (t0, t1, _, conf), lbl in zip(window_preds, smoothed):
        if segments and segments[-1]["label"] == lbl:
            segments[-1]["end"] = t1
            segments[-1]["confs"].append(conf)
        else:
            segments.append({"label": lbl, "start": t0, "end": t1, "confs": [conf]})
    return segments


def main():
    if len(sys.argv) < 2:
        print("Usage: python models/predict.py Sequence.csv")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    j_cfg = json.loads((ROOT / "configs" / "data_split.json").read_text())
    tm.w_s = j_cfg["window_size"]
    tm.ov = j_cfg["overlap"]

    t_cfg = tm.tsfel.get_features_by_domain(json_path=ROOT / "configs" / "my_features.json")
    tm.load_split(j_cfg)

    cache = ROOT / "cache" / "features_cache.pkl"
    if cache.exists():
        X_train, Y_train, groups_train, _, _, _, _ = pd.read_pickle(cache)
    else:
        print("Extracting training features...")
        X_train, Y_train, groups_train = tm.extract(tm.train_files, t_cfg, j_cfg)
        X_test_tmp, Y_test_tmp, _ = tm.extract(tm.test_files, t_cfg, j_cfg)
        cache.parent.mkdir(exist_ok=True)
        pd.to_pickle((X_train, Y_train, groups_train, X_test_tmp, Y_test_tmp, [], j_cfg), cache)

    print(f"Extracting windows from {csv_path.name}...")
    X_rec, raw_windows, time_offset = extract_features_from_csv(csv_path, t_cfg, j_cfg)

    dummy_y = np.array([Y_train[0]] * len(X_rec))
    knn = SequenceKNN(X_train, Y_train, X_rec.copy(), dummy_y, ROOT / "results", groups_train)
    knn.run()

    probs = knn.clf.predict_proba(knn.X_test)
    classes = knn.clf.classes_
    acc_cols = [c for c in j_cfg["train_cols"] if "acceleration" in c]

    step_sec = (tm.w_s * (1 - tm.ov)) / 100.0
    win_sec = tm.w_s / 100.0

    window_preds = []
    for i, (prob_row, win_df) in enumerate(zip(probs, raw_windows)):
        t0 = time_offset + (i * step_sec)
        t1 = t0 + win_sec
        best_idx = int(np.argmax(prob_row))
        conf = float(prob_row[best_idx])
        motion_std = float(win_df[acc_cols].to_numpy().std()) if acc_cols else 1.0

        if motion_std < MOTION_STD_THRESHOLD or conf < CONFIDENCE_THRESHOLD:
            label = "REST"
        else:
            label = str(classes[best_idx])

        window_preds.append((t0, t1, label, conf))

    segments = merge_into_timeline(window_preds)

    print(f"\n================ WORKOUT TIMELINE ({csv_path.name}) ================")
    for seg in segments:
        dur = seg["end"] - seg["start"]
        avg_conf = np.mean(seg["confs"]) * 100
        if seg["label"] == "REST":
            print(f"{seg['start']:6.1f}s -> {seg['end']:6.1f}s  ({dur:4.1f}s)  |  REST")
        else:
            print(f"{seg['start']:6.1f}s -> {seg['end']:6.1f}s  ({dur:4.1f}s)  |  {seg['label']} (avg conf: {avg_conf:.1f}%)")
    print("===================================================================\n")


if __name__ == "__main__":
    main()