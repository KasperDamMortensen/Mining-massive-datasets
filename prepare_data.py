import os
import sys
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 0
# låst til et commit, så vi altid får de samme data (ADBench, Han et al. 2022)
ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
URL = f"https://raw.githubusercontent.com/Minqi824/ADBench/{ADBENCH_COMMIT}/adbench/datasets/Classical/{{}}.npz"
DATASETS = {"donors": "11_donors", "census": "9_census", "fraud": "13_fraud"}
DONORS_SIZES = {"donors_10k": 10_000, "donors_50k": 50_000}


def download(adbench_name):
    path = os.path.join("raw_data", f"{adbench_name}.npz")
    if not os.path.exists(path):
        print(f"Downloading {adbench_name} ...")
        urllib.request.urlretrieve(URL.format(adbench_name), path)
    data = np.load(path)
    return data["X"], data["y"]


def split_and_save(name, X, y):
    # stratify, så andelen af anomalier er den samme i train og test især vigtigt for Fraud
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED)
    np.savez(os.path.join("data", f"{name}.npz"),
             X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print(f"{name:12s} train {X_train.shape}  test {X_test.shape}  anomaly rate {y.mean():.2%}")


if __name__ == "__main__":
    os.makedirs("raw_data", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    for name in sys.argv[1:] or DATASETS:
        X, y = download(DATASETS[name])
        split_and_save(name, X, y)

        if name == "donors":
            for sample_name, size in DONORS_SIZES.items():
                X_sample, _, y_sample, _ = train_test_split(
                    X, y, train_size=size, stratify=y, random_state=SEED)
                split_and_save(sample_name, X_sample, y_sample)

    print("\nSaved to data/")
