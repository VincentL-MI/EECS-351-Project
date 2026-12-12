import datetime
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

plot_on = False

#The split of test and train files, load_split must be called for these to be populated
test_files, train_files = [], []

LABEL_ALIASES = {"APULL": "PULL"} #Treat APULL and PULL as one category 

def file_label(file):
    # File names look like 011224_APULL_W61_S1_... -> the 2nd token is the exercise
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
               
# Parse each recording into raw 2D time-series windows (channels = 9, time_steps = 400)
# 4-second chunks using 9 channels 
# Channels: rotation rate (X, Y, Z), gravity (X, Y, Z), user acceleration (X, Y, Z), altitude quaternions (W, X, Y, Z)
# RR, GRAV, UA capture how wrist moves rel to gravity (consistent regardless of where person is facing)
# DROPPED altitude quaternions (W, X, Y, Z) - measure watch rotation related to NWSE (2024 dataset used these to guess workouts bringing our model accuracy down b/c we were facing somewhere else in our data)
def extract(files, j_cfg):
    windows, labels, groups = [], [], []
    cols = []
    for c in j_cfg.get("train_cols", []):
        if "quaternion" not in c: # filter out wristMotion_quaternionW, wristMotion_quaternionX, wristMotion_quaternionY, wristMotion_quaternionZ
            cols.append(c)
    step = int(w_s * (1 - ov))  # 400 * (1-0.5) = 200

    for f in files:
        data = pd.read_csv(f)[cols].dropna().to_numpy(dtype=np.float32)  # <-- use `cols` and convert to float32 numpy array
        if len(data) < w_s: # if less than 4 seconds
            print(f"Skipping {f.name}: only {len(data)} usable rows")
            continue
        
        for i in range(0, len(data) - w_s + 1, step): # slide 4 second window (0-400, 200-600, 400-800..)
            windows.append(data[i:i + w_s].T) # slice (400 x 9)^T -> 9 x 400 chunk of data (channels, time_steps) for conv
            labels.append(file_label(f))
            # groups.append(f.name.split("_")[0])  # group by recording session/date
            groups.append(f.stem)  # group by recording file instead of date b/c running only has 3 dates

    return np.stack(windows), labels, groups # 3D array of shape (# windows, 9, 400)

class Conv1DNet(nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.3):
        super().__init__()
        # input: (9, 400)
        self.net = nn.Sequential(
            # Detect small movements (wrist flicks etc.) (kernel_size = 7 samples = 0.07s windows)
            # output: (32, 200)
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3), # pad w 0s to get 4 seconds
            nn.BatchNorm1d(32), # normalizes the values to mean 0 and std 1
            nn.ReLU(), # max(0, x) element-by-element keeping only useful signals active
            nn.MaxPool1d(2), # downsamples time axis 400 -> 200 (keeps the larger events (spikes))

            # Combines short movements into rep phases (pushing, lowering, etc.)
            # output: (64, 100)
            nn.Conv1d(32, 64, kernel_size=5, padding=2), # 1 step = 0.02 secs, 5-sample = 0.10s windows
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # downsamples time axis 200 -> 100

            # Builds exercise 'signature' combines 9 sensors into 128 features 
            # ex. "repeated overhead push-pull cycle with specific forearm tilt = 30DBP"
            # output: (128, 1)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), # averages across time -> (batch, 128, 1), making predictions shift-invariant within a window
            
            # turn 128 features into final probs for exercises
            nn.Flatten(),
            nn.Dropout(dropout), # randomly zeroes 30% of activations during training to prevent memorizing 2024 sessions
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)
    
def train_eval_split(X_train, y_train, X_eval, num_classes, epochs=40, batch_size=32, lr=1e-3, dropout=0.3):
    # Use Apple Silicon GPU (mps) if available on MacBook Air, otherwise CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # compute mean and std. dev of each sensor across all training windows and 400 time steps
    # (1, 9, 1) array (one mean one std. dev per channel)
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train_s = (X_train - mean) / std # standardize x_train
    X_eval_s = (X_eval - mean) / std  # standardize x_eval

    counts = np.bincount(y_train, minlength=num_classes) # count # training windows per exercise 
    weights = torch.tensor(len(y_train) / (num_classes * np.maximum(counts, 1)), dtype=torch.float32) # fair comparison by balancing weights

    loader = DataLoader(
        TensorDataset(torch.tensor(X_train_s, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = Conv1DNet(X_train.shape[1], num_classes, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device)) # measures how wrong the model's exercise guess is compared to the real label, penalize mistakes on rarer exercises
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)  # weight_decay adds L2 regularization, keep weights small, learning rate 1e-3

    model.train()
    for _ in range(epochs): # process batches of 32 windows at a time
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    # model.eval()
    # with torch.no_grad():
    #     logits = model(torch.tensor(X_eval_s, dtype=torch.float32).to(device))
    #     return logits.argmax(dim=1).cpu().numpy()
    
    # test
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_eval_s, dtype=torch.float32).to(device))
        preds = logits.argmax(dim=1).cpu().numpy()

    return preds, model, mean, std

# Train on 4 folds, test on the 5th fold
def train_test(j_cfg, stamp):
    root = Path(__file__).resolve().parent.parent
    run_dir = root / "results" / f"{stamp}_cnn"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving results to {run_dir}")

    cache, skip = root / "cache" / "raw_windows_cache.pkl", {"_help", "models", "calculate_features"}
    cache.parent.mkdir(exist_ok=True)
    params = lambda c: {k: v for k, v in c.items() if k not in skip}
    recalc = j_cfg.get("calculate_features", True) or not cache.exists()
    if recalc:
        X_train, Y_train, groups_train = extract(train_files, j_cfg)
        X_test, Y_test, groups_test = extract(test_files, j_cfg)
        pd.to_pickle((X_train, Y_train, groups_train, X_test, Y_test, groups_test, j_cfg), cache)
    else:
        X_train, Y_train, groups_train, X_test, Y_test, groups_test, c_cfg = pd.read_pickle(cache)
        if params(c_cfg) != params(j_cfg):
            print("WARNING: cached windows were built with different data_split.json params - set calculate_features to true")
    
    with open(run_dir / "features_summary.txt", "w") as f:
        f.write(f"Raw windows {'recalculated' if recalc else 'loaded from ' + str(cache)}\n\n")
        f.write("data_split.json:\n" + json.dumps(j_cfg, indent=4) + "\n\n")
        f.write(f"Train: {len(X_train)} windows | Test: {len(X_test)} windows | shape {X_train.shape[1:]} (channels, time_steps)\n")
        f.write(f"Train class counts: {pd.Series(Y_train).value_counts().to_dict()}\n")
        f.write(f"Test class counts:  {pd.Series(Y_test).value_counts().to_dict()}\n")

    classes = sorted(set(Y_train))
    c2i = {c: i for i, c in enumerate(classes)}
    y_train_idx = np.array([c2i[y] for y in Y_train])

    cv = StratifiedGroupKFold(n_splits=5)
    cv_preds = np.zeros_like(y_train_idx)
    for tr_idx, val_idx in cv.split(X_train, y_train_idx, groups_train):
        # cv_preds[val_idx] = train_eval_split(
        #     X_train[tr_idx], y_train_idx[tr_idx], X_train[val_idx], len(classes)
        # )
        
        # test (train_eval_split returns tuples (preds, model, mean, std) so we want preds)
        cv_preds[val_idx] = train_eval_split(
            X_train[tr_idx], y_train_idx[tr_idx], X_train[val_idx], len(classes)
        )[0]
    cv_report = classification_report(Y_train, [classes[i] for i in cv_preds], zero_division=0)

    # trains final Conv1DNet on 100% of the 2024 training windows, predicts on the unseen 2026 test windows
    # test_preds_idx = train_eval_split(X_train, y_train_idx, X_test, len(classes))
    # y_pred = [classes[i] for i in test_preds_idx]
    
    # test
    test_preds_idx, final_model, tr_mean, tr_std = train_eval_split(
        X_train, y_train_idx, X_test, len(classes)
    )
    y_pred = [classes[i] for i in test_preds_idx]

    with open(run_dir / "1D_CNN.txt", "w") as f:
        f.write("Best Params: {'arch': 'Conv1D(32->64->128)', 'epochs': 40, 'batch_size': 32, 'lr': 1e-3, 'dropout': 0.3}\n\n")
        f.write("=== 2026 Test Set ===\n")
        f.write(classification_report(Y_test, y_pred, zero_division=0))
        f.write("\n=== 2024 5-Fold Session-Grouped CV ===\n")
        f.write(cv_report)

    disp = ConfusionMatrixDisplay.from_predictions(Y_test, y_pred, xticks_rotation=45)
    disp.ax_.set_title("1D CNN")
    disp.figure_.tight_layout()
    disp.figure_.savefig(run_dir / "1D_CNN.png", dpi=150)

    # Export ONNX model + scaler stats
    cols = [c for c in j_cfg["train_cols"] if "quaternion" not in c]
    meta = {
        "mean": tr_mean.squeeze().tolist(),
        "std": tr_std.squeeze().tolist(),
        "classes": classes,
        "channels": cols,
    }
    with open(run_dir / "cnn_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    final_model.to("cpu").eval()
    torch.onnx.export(
        final_model,
        torch.randn(1, len(cols), 400),
        run_dir / "workout_cnn.onnx",
        input_names=["sensor_window"],
        output_names=["logits"],
        dynamic_axes={"sensor_window": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )

def main() -> int:
    global w_s, ov
    torch.manual_seed(42)  # Added seed for reproducible weight initialization and batch shuffling
    np.random.seed(42)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    ROOT = Path(__file__).resolve().parent.parent #data_dirs are relative to the project root, not the cwd
    j_cfg = json.loads((ROOT / "configs" / "cnn_data_split.json").read_text())

    w_s = j_cfg.get("window_size")
    ov = j_cfg.get("overlap")

    load_split(j_cfg)
    train_test(j_cfg, stamp)

    if plot_on:
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())