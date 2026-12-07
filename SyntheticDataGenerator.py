
# Synthetic dataset generator

from pathlib import Path
import tempfile
import numpy as np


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

    Uses disk-backed arrays and batch generation to avoid loading the
    entire dataset into RAM.
    """

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    output_file = data_folder / f"{name}.npz"

    print(f"\nGenerating {name}")
    print(f"Size: {n:,}, dimensions: {d}, contamination: {p}")

    # Reproduce PyOD's random initialization.
    # RandomState is used because this is what PyOD uses internally.
    rng = np.random.RandomState(seed)

    offset = 10
    offset_ = rng.randint(low=offset)

    if offset_ == 0:
        offset_ = rng.randint(low=1, high=offset)

    coef_ = rng.random_sample() + 0.001

    # Calculate the number of normal and anomalous observations.
    n_outliers = int(n * p)
    n_inliers = n - n_outliers

    # Temporary files are removed automatically when generation finishes.
    with tempfile.TemporaryDirectory(dir=data_folder) as temp_dir:

        # Create disk-backed arrays instead of allocating everything in RAM.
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

        # Generate normal observations first, matching PyOD's implementation.
        print("Generating normal observations...")

        for start in range(0, n_inliers, batch_size):
            end = min(start + batch_size, n_inliers)
            size = end - start

            X[start:end] = (
                coef_ * rng.randn(size, d) + offset_
            )

            y[start:end] = 0

            print(
                f"Normal observations: {end:,}/{n_inliers:,}",
                end="\r"
            )

        print("\nGenerating anomalous observations...")

        # Generate anomalies after the normal observations.
        for start in range(0, n_outliers, batch_size):
            end = min(start + batch_size, n_outliers)
            size = end - start

            X[n_inliers + start:n_inliers + end] = rng.uniform(
                low=-offset_,
                high=offset_,
                size=(size, d)
            )

            y[n_inliers + start:n_inliers + end] = 1

            print(
                f"Anomalous observations: {end:,}/{n_outliers:,}",
                end="\r"
            )

        # Make sure all data has been written to disk.
        X.flush()
        y.flush()

        print("\nSaving dataset...")

        # Write the final dataset in the original NPZ format.
        np.savez(output_file, X=X, y=y)

        del X
        del y

    print(f"Finished: {output_file}")
    print(f"File size: {output_file.stat().st_size / (1024**3):.2f} GiB")


def loadPool(n, d, p, seed):
    """Loads a pool from the data folder."""

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"

    with np.load(data_folder / f"{name}.npz") as data:
        return data["X"], data["y"]


def draw(X, y, n, p, seed):
    """Takes an existing dataset and draws a smaller subset."""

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

    # Generate the big pools for size and prevalence experiments.
    # Five different seeds.
    for i in range(5):
        generatePool(15_000_000, 20, 0.2, i)

    # Generate the datasets for the dimensionality tests.
    dimensions = [2, 5, 10, 20, 50, 100, 250, 500]

    for i in dimensions:
        for j in range(5):
            generatePool(100_000, i, 0.01, j)



generatePools()
