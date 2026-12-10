
import os
import sys
import gc
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 0

ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
URL = (
    "https://raw.githubusercontent.com/Minqi824/ADBench/"
    + ADBENCH_COMMIT
    + "/adbench/datasets/Classical/{}.npz"
)

DATASETS = {
    "donors": "11_donors",
    "census": "9_census",
    "fraud": "13_fraud",
}

SAMPLE_SIZES = {
    "1k": 1_000,
    "5k": 5_000,
    "10k": 10_000,
    "50k": 50_000,
    "100k": 100_000,
    "250k": 250_000,
}


def download(adbench_name):
    os.makedirs("raw_data", exist_ok=True)
    path = os.path.join("raw_data", f"{adbench_name}.npz")

    if not os.path.exists(path):
        print(f"Downloading {adbench_name} ...")
        urllib.request.urlretrieve(URL.format(adbench_name), path)

    with np.load(path, allow_pickle=True) as data:
        return data["X"], data["y"]


def split_and_save(name, X, y, indices=None):
    if indices is None:
        indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.3,
        stratify=y[indices],
        random_state=SEED,
    )

    np.savez(
        os.path.join("data", f"{name}.npz"),
        X_train=X[train_idx],
        X_test=X[test_idx],
        y_train=y[train_idx],
        y_test=y[test_idx],
    )

    print(
        f"{name:15s} train {(len(train_idx), X.shape[1])} "
        f"test {(len(test_idx), X.shape[1])} "
        f"anomaly rate {y[indices].mean():.2%}",
        flush=True,
    )


def main():
    os.makedirs("data", exist_ok=True)

    chosen = sys.argv[1:] or list(DATASETS)

    for name in chosen:
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset: {name}")

        X, y = download(DATASETS[name])

        # Full dataset
        split_and_save(name, X, y)

        # Different sample sizes
        all_indices = np.arange(len(y))

        for suffix, size in SAMPLE_SIZES.items():
            if size >= len(X):
                print(f"Skipping {name}_{suffix}: dataset too small")
                continue

            sample_indices, _ = train_test_split(
                all_indices,
                train_size=size,
                stratify=y,
                random_state=SEED,
            )

            split_and_save(
                f"{name}_{suffix}",
                X,
                y,
                sample_indices,
            )

        del X, y, all_indices
        gc.collect()

    print("\nSaved to data/")


if __name__ == "__main__":
    main()
