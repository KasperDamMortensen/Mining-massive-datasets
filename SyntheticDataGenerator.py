
# Synthetic dataset generator

from pathlib import Path
import tempfile

import numpy as np
from pyod.utils.data import _generate_data
from sklearn.utils import check_random_state


"""READ ME: This script requires that a 'data' folder exists next to it.
Create it first if you do not have it."""

data_folder = Path(__file__).parent / "data"

if not data_folder.is_dir():
    raise FileNotFoundError(
        f"Folder '{data_folder.resolve()}' not found. Create it first."
    )


def generatePool(n, d, p, seed, batch_size=25_000):
    """Generates a dataset with the chosen properties and saves it to the data folder.

    n = size
    d = dimensionality
    p = prevalence of the anomalies
    seed = random number to make the process repeatably random

    Uses PyOD's internal data generation function in batches to avoid
    keeping the entire dataset in RAM.
    """

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    output_file = data_folder / f"{name}.npz"

    print(f"\nGenerating {name}")
    print(f"Size: {n:,}, dimensions: {d}, contamination: {p}")

    # Initialize the random state exactly as PyOD does.
    rng = check_random_state(seed)

    # Reproduce PyOD's default offset and coefficient initialization.
    offset = 10
    offset_ = rng.randint(low=offset)

    if offset_ == 0:
        offset_ = rng.randint(low=1, high=offset)

    coef_ = rng.random_sample() + 0.001

    # Calculate the number of normal and anomalous observations.
    n_outliers = int(n * p)
    n_inliers = n - n_outliers

    # Temporary disk-backed arrays.
    # This avoids allocating the entire dataset in RAM.
    with tempfile.TemporaryDirectory(dir=data_folder) as temp_dir:

        X = np.memmap(
            Path(temp_dir) / "X.dat",
            dtype=np.float64,
            mode="w+",
            shape=(n, d)
        )

        y = np.memmap(
            Path(temp_dir) / "y.dat",
            dtype=np.float64,
            mode="w+",
            shape=(n,)
        )

        # Generate normal observations using PyOD.
        # PyOD generates all normal observations before the anomalies.
        print("\nGenerating normal observations...")

        for start in range(0, n_inliers, batch_size):
            end = min(start + batch_size, n_inliers)
            size = end - start

            X_batch, y_batch = _generate_data(
                size,
                0,
                d,
                coef_,
                offset_,
                rng
            )

            X[start:end] = X_batch
            y[start:end] = y_batch

            print(
                f"Normal observations: {end:,}/{n_inliers:,}",
                end="\r"
            )

        # Generate anomalous observations using PyOD.
        print("\nGenerating anomalous observations...")

        for start in range(0, n_outliers, batch_size):
            end = min(start + batch_size, n_outliers)
            size = end - start

            X_batch, y_batch = _generate_data(
                0,
                size,
                d,
                coef_,
                offset_,
                rng
            )

            X[n_inliers + start:n_inliers + end] = X_batch
            y[n_inliers + start:n_inliers + end] = y_batch

            print(
                f"Anomalous observations: {end:,}/{n_outliers:,}",
                end="\r"
            )

        # Ensure all data is written to disk.
        X.flush()
        y.flush()

        print("\nSaving dataset...")

        # Save in the original NPZ format.
        np.savez(output_file, X=X, y=y)

        # Release the memory-mapped arrays.
        del X
        del y

    # Temporary files are automatically deleted here.
    print(f"Finished: {output_file}")
    print(
        f"File size: {output_file.stat().st_size / (1024**3):.2f} GiB"
    )


def loadPool(n, d, p, seed):
    """Loads a pool from the data folder."""

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    data = np.load(data_folder / f"{name}.npz")

    return data["X"], data["y"]


def draw(X, y, n, p, seed):
    """Takes an existing dataset and draws a smaller subset of it
    with the specified size n and prevalence p.

    The seed makes the process repeatable.
    """

    rng = np.random.default_rng(seed)

    n_anom = int(round(n * p))

    idx_a = rng.choice(
        np.flatnonzero(y == 1),
        n_anom,
        replace=False
    )

    idx_n = rng.choice(
        np.flatnonzero(y == 0),
        n - n_anom,
        replace=False
    )

    idx = rng.permutation(np.concatenate([idx_a, idx_n]))

    return X[idx], y[idx]


def generatePools():
    """Generates the datasets needed for the different scalability experiments."""

    # Generate the big pools from which to subsample for size and
    # prevalence experiments, using five different seeds.
    for i in range(5):
        generatePool(15_000_000, 20, 0.2, i)

    # Generate the datasets for the dimensionality tests.
    dimensions = [2, 5, 10, 20, 50, 100, 250, 500]

    for i in dimensions:
        for j in range(5):
            generatePool(100_000, i, 0.01, j)


# Generate all datasets when running this script directly.
if __name__ == "__main__":
    generatePools()
