import os
import pandas as pd
import numpy as np

DATA_DIR = "./baseline/open/data"

def inspect_data():
    print("=== Loading train.csv sample ===")
    train_head = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), nrows=1000)
    print(f"Train columns count: {len(train_head.columns)}")
    print("Train columns:", list(train_head.columns))
    
    print("\n=== Loading test.csv ===")
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"Test columns count: {len(test.columns)}")
    print("Test columns:", list(test.columns))
    
    print("\n=== Loading trackman_history.csv sample ===")
    trackman_head = pd.read_csv(os.path.join(DATA_DIR, "trackman_history.csv"), nrows=1000)
    print(f"Trackman columns count: {len(trackman_head.columns)}")
    print("Trackman columns:", list(trackman_head.columns))
    
    print("\n=== Train missing values (sample 10,000 rows) ===")
    train_sample = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), nrows=10000)
    missing = train_sample.isnull().sum()
    missing = missing[missing > 0]
    print(missing)

    print("\n=== Unique Pitchers / Batters in train vs trackman ===")
    print(f"Train sample pitcher_id unique: {train_sample['pitcher_id'].nunique()}")
    print(f"Trackman sample pitcher_trackman_id unique: {trackman_head['pitcher_trackman_id'].nunique()}")

if __name__ == "__main__":
    inspect_data()
