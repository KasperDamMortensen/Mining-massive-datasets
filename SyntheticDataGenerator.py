# Synthetic dataset generator

import json
from pathlib import Path
import numpy as np
from pyod.utils.data import generate_data

"""READ ME: This script requires that a 'data' folder exists next to it. 
Create it first if you do not have it."""

data_folder = Path(__file__).parent / "data"
if not data_folder.is_dir():
    raise FileNotFoundError(f"Folder '{data_folder.resolve()}' not found. Create it first.")

def generatePool(n, d, p, seed):
    """Generates a dataset with the chosen properties and saves it to the data folder. 
   n = size
   d = dimensionality
   p = prevalence of the anomalies
   seed = random number to make the process repeatably random"""

    X, y = generate_data(n_train=n, n_features=d, contamination=p,
                        train_only=True, random_state=seed)
    # y: 0 = normal, 1 = anomaly

    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    np.savez(data_folder / f"{name}.npz", X=X, y=y)

    meta = {"n": n, "d": d, "contamination": p, "seed": seed,
            "generator": "pyod.utils.data.generate_data"}
    (data_folder / f"{name}.json").write_text(json.dumps(meta, indent=2))
    
    
def loadPool(n, d, p, seed):
    """Loads a pool from the data folder."""
    name = f"synthetic_n{n}_d{d}_c{p}_seed{seed}"
    data = np.load(data_folder / f"{name}.npz")
    return data["X"], data["y"]


def draw(X, y, n, p, seed):
    """Takes an existing dataset and draws a smaller 
    subset of it with the specified size n and prevalence p. 
    The seed makes the process repeatable."""
    rng = np.random.default_rng(seed)
    n_anom = int(round(n * p))
    idx_a = rng.choice(np.flatnonzero(y == 1), n_anom, replace=False)
    idx_n = rng.choice(np.flatnonzero(y == 0), n - n_anom, replace=False)
    idx = rng.permutation(np.concatenate([idx_a, idx_n]))
    return X[idx], y[idx]


# Use the functions like this:  ;)

# Create the pool
# generatePool(100_000, 20, 0.1, 6)

# Load the pool from the data folder
# X, y = loadPool(100_000, 20, 0.1, 6)

# Draw a smaller subset from the pool
# X_subset, y_subset = draw(X, y, 10_000, 0.01, 2)

# To check, this prints how many anomalies were included.
# print(y_subset.sum())

# To check, this prints how many observations were included. 
# print(len(y_subset))

