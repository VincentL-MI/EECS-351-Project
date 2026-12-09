# this file takes in a directory of training files
# it spits out a directory of augmented files, currently set to 5x the size of the input

# it adds 0 mean gaussian noise to provide data robustness, scales the amplitude of measurements
# to account for exercise intensity, stretches time to account for exercise speed, and includes 
# time shifts to account for different exercise starting times when measuring

# import libraries
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation

# JSON config file path
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "knn-configs" / "data_split.json"
OUTPUT_DIR = ROOT / "data_augmented"

# data augmentation settings
FS = 100 # sampling frequency
NUM_AUGS = 5 # number of generated augmented files per input file
NOISE_FACTOR = 0.05 # noise std deviation
SCALE_RANGE = (0.85, 1.15) # scales amplitude by this range
STRETCH_RANGE = (0.85, 1.15) # stretches time by this range
MAX_SHIFT = 0.5 # maximum time shift applied
ROTATION_RANGE = (-20, 20)  # degree range per axis

SEED = 42 # convention for random seeds

# csv columns
# only dynamic columns are affected by amplitude scaling and noise
# quarternions have to satisfy specific relationships (their squares have to sum to 1)
# gravity doesn't make sense to be scaled and isn't affected by exercise intensity anyways
PREFIX = "wristMotion_"
DYNAMIC_COLS = [PREFIX + sensor + axis
                for sensor in ("acceleration", "rotationRate")
                for axis in "XYZ"]
GRAVITY_COLS = [PREFIX + "gravity" + axis
                for axis in "XYZ"]
QUATERNION_COLS = [PREFIX + "quaternion" + axis
                for axis in "WXYZ"]
SENSOR_COLS = DYNAMIC_COLS + GRAVITY_COLS + QUATERNION_COLS

# random number generator, seed 42 is convention
rng = np.random.default_rng(42)

# adds gaussian noise
def add_noise(data):
     # column wise standard deviaiton, so noise is added proportionally to data
    std = np.nanstd(data, axis=0)

    # creates 0 mean noise with noise factor weighting and standard deviation
    noise = rng.normal(loc=0, scale=NOISE_FACTOR * std, size=data.shape)

    return data + noise

# scales amplitude
def scale_amplitude(data):

    # uniform random distribution
    scale = rng.uniform(*SCALE_RANGE)

    return data * scale

# stretches time
def stretch_time(df, factor):

    n = len(df)
    new_n = max(2, round((n-1) * factor) + 1)

    old_index = np.arange(n)
    new_index = np.linspace(0, n-1, new_n)

    out = df.iloc[np.rint(new_index).astype(int)].copy().reset_index(drop=True)

    for col in SENSOR_COLS:
        out[col] = np.interp(new_index, old_index, df[col].to_numpy())

    q = out[QUATERNION_COLS].to_numpy(dtype=float)

    norm = np.linalg.norm(q, axis=1, keepdims=True)

    out[QUATERNION_COLS] = q / np.maximum(norm, 1e-12)

    out["secondsElapsed"] = np.arange(new_n) / FS

    return out

# shifts time
def shift_time(df, min_samples):
    max_shift = min(round(MAX_SHIFT * FS), len(df) - min_samples)

    offset = (int(rng.integers(0, max_shift+1))
              if max_shift > 0 else 0)

    out = df.iloc[offset:].copy().reset_index(drop=True)

    out["secondsElapsed"] = np.arange(len(out)) / FS

    return out

# applies a rotation matrix
def rotate_sensors(df):

    angles = rng.uniform(-15, 15, size=3)

    rotation = Rotation.from_euler(
        "xyz", angles, degrees=True
    )

    out = df.copy()

    for sensor in ("acceleration", "rotationRate", "gravity"):

        cols = [
            PREFIX + sensor + axis
            for axis in "XYZ"
        ]

        out[cols] = rotation.apply(
            out[cols].to_numpy(dtype=float)
        )

    return out

# implements all data augmentation
def augment_data(df, min_samples):

    # makes sure final number of samples is greater than the minimum sample size
    minimum = max(STRETCH_RANGE[0], (min_samples-1)/(len(df)-1))

    # uniform random distribution
    factor = rng.uniform(minimum, STRETCH_RANGE[1])

    out = stretch_time(df, factor)
    out = shift_time(out, min_samples)

    # only scale amplitude and add noise to the specific columns where it makes sense
    data = out[DYNAMIC_COLS].to_numpy(dtype=float)

    data = scale_amplitude(data)
    data = add_noise(data)

    out[DYNAMIC_COLS] = data

    # rotate the data
    out = rotate_sensors(out)

    return out[df.columns]

# augments a single csv file
def process_file(file, min_samples):

    # read file as a pandas dataframe
    df = pd.read_csv(file)

    df[SENSOR_COLS] = df[SENSOR_COLS].replace(
    [np.inf, -np.inf], np.nan
    )

    df[SENSOR_COLS] = df[SENSOR_COLS].interpolate(
        method="linear",
        limit_direction="both"
    )

    if df[SENSOR_COLS].isna().any().any():
        print(f"Skipping {file.name}: invalid sensor data")
        return 0

    # makes sure there are enough data entries in the csv
    if len(df) < 2 or ((len(df) - 1) * STRETCH_RANGE[1] + 1 < min_samples):
        print(f"Skipping {file.name}: recording too short")
        return 0

    # creates NUM_AUGS number of augmented data files
    for i in range(NUM_AUGS):

        # augments data
        df_aug = augment_data(df, min_samples)

        # creates filename
        filename = f"{file.stem}_aug{i+1}.csv"
        output_file = OUTPUT_DIR / filename

        # converts augmented dataframe into output csv file
        df_aug.to_csv(output_file, index=False)
    
    return NUM_AUGS

def main():

    # reads from the json config file
    json_config = json.loads(CONFIG_PATH.read_text())

    # sets parameters based on the json config file
    test_groups = json_config["test_groups"]
    train_dirs = [folder for folder in json_config["data_dirs"]
                  if folder not in test_groups and folder != "data_augmented"]
    min_samples = json_config["window_size"]

    # creates output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # running count of total number of augmented output files created
    total_augs = 0

    # goes through each folder of training data
    for folder in train_dirs:
        # creates a list of all input files in this folder
        input_dir = ROOT / folder
        input_files = sorted(input_dir.glob("*.csv"))

        print(f"{len(input_files)} number of input recordings in {folder}")

        # creates augmented output files for each input file
        for file in input_files:
            total_augs += process_file(file, min_samples)

    print(f"Created {total_augs} augmented output files")

if __name__ == "__main__":
    main()