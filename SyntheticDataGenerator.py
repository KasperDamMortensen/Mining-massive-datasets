
# Synthetic dataset generator

from pathlib import Path
import gc
import numpy as np
from pyod.utils.data import generate_data

"""READ ME: This script requires that a 'data' folder exists next to it.
Create it first if you do not have it."""

data_folder = Path(__file__).parent / "data"

if not data_folder.is_dir():
    raise FileNotFoundError(
        f"Folder '{data_folder.resolve()}' not found. Create it first."
    )


def generatePool(n, d, p, seed):
    """Generates a dataset with the chosen properties and saves it to the data folder.

    n = size
    d = dimensionality
    p = prevalence of the anomalies
    seed = random number to make the process repeatably random
    """

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    output_file = data_folder / f"{name}.npz"

    print(f"\nGenerating {name}")
    print(f"Size: {n:,}, dimensions: {d}, contamination: {p}")

    X, y = generate_data(
        n_train=n,
        n_features=d,
        contamination=p,
        train_only=True,
        random_state=seed
    )

    # y: 0 = normal, 1 = anomaly
    print("Saving dataset...")
    np.savez(output_file, X=X, y=y)

    # Release the generated dataset before generating the next one.
    del X, y
    gc.collect()

    print(f"Finished: {output_file}")


def loadPool(n, d, p, seed):
    """Loads a pool from the data folder."""

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"

    with np.load(data_folder / f"{name}.npz") as data:
        return data["X"], data["y"]


def draw(X, y, n, p, seed):
    """Takes an existing dataset and draws a smaller
    subset of it with the specified size n and prevalence p.
    The seed makes the process repeatable."""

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
