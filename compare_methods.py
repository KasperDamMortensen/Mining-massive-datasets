"""Temporarily resume only missing synthetic scalability runs."""

import csv
import gc
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import autoencoder
import isoforest
import knn
from ecod import LowMemoryECOD
from shared_tools import evaluate, peak_memory_mb, scale

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
METHODS = ("IForest", "kNN", "ECOD", "AE")
POOL_SEEDS = range(4)
SIZE_POOL = (15_000_000, 20, 0.2)
DIM_POOL = (100_000, 0.01)
SIZE_LEVELS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
DIMENSIONS = [2, 5, 10, 20, 50, 100, 250, 500]
PREVALENCE_N = 100_000
PREVALENCE_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
TEST_MAX = 10_000
PREVALENCE_TEST_MAX = 30_000
SIZE_KNN_MAX = 50_000
OTHER_KNN_MAX = 10_000

# Matches the existing synthetic CSV shown in the conversation.
FIELDS = [
    "study", "dataset", "pool_seed", "method", "model_seed", "n_total",
    "n_features", "contamination", "train_rows_available", "train_rows_used",
    "test_rows", "ap", "baseline", "train_s", "score_s", "memory_mb",
    "status", "error",
]
KEY_FIELDS = (
    "study", "dataset", "pool_seed", "method", "model_seed",
    "n_total", "n_features", "contamination",
)


def find_output():
    """Append to the existing synthetic CSV; support the unified results.csv too."""
    for path in (ROOT / "synthetic_scalability.csv", ROOT / "results.csv"):
        if not path.exists() or path.stat().st_size == 0:
            continue
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if set(FIELDS).issubset(header) or {
            "study", "dataset", "method", "seed", "pool_seed", "n_total",
            "n_features", "contamination", "status",
        }.issubset(header):
            return path, header
    return ROOT / "synthetic_scalability.csv", FIELDS


def value(row, field):
    """Read either the synthetic CSV schema or the merged results.csv schema."""
    aliases = {"model_seed": "seed", "train_rows_used": "train_rows"}
    return row.get(field, row.get(aliases.get(field, ""), ""))


def norm(value, numeric=False):
    if value in (None, ""):
        return ""
    if numeric:
        return format(float(value), ".12g")
    return str(value)


def row_key(row):
    numeric = {"pool_seed", "model_seed", "n_total", "n_features", "contamination"}
    return tuple(norm(value(row, field), field in numeric) for field in KEY_FIELDS)


def load_completed(path):
    completed = set()

    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("study") not in {"size", "dimensionality", "prevalence"}
                    or row.get("status") != "ok"
                ):
                    continue

                try:
                    n_total = int(float(row["n_total"]))
                    test_rows = int(float(row["test_rows"]))
                except (ValueError, KeyError):
                    continue

                expected_test_rows = int(np.ceil(0.3 * n_total))

                # Only consider results with the complete test split finished.
                if test_rows == expected_test_rows:
                    completed.add(row_key(row))

    return completed

def output_row(row, header):
    """Adapt rows if the existing results.csv uses the merged schema."""
    if "model_seed" in header:
        return {key: row.get(key, "") for key in header}
    merged = dict(row)
    merged["seed"] = merged.get("model_seed", "")
    merged["train_rows"] = merged.get("train_rows_used", "")
    return {key: merged.get(key, "") for key in header}


def make_model(method, seed, n_features):
    if method == "IForest":
        return isoforest.make_model(seed=seed)
    if method == "kNN":
        return knn.make_model()
    if method == "ECOD":
        return LowMemoryECOD()
    if method == "AE":
        return autoencoder.make_model(n_features=n_features, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def seeds_for(method):
    if method == "IForest":
        return isoforest.SEEDS
    if method == "AE":
        return autoencoder.SEEDS
    return (0, 1, 2, 3, 4)


@contextmanager
def mapped_pool(n, d, p, seed):
    """Yield a memory-mapped view of one compressed NPZ pool."""
    path = DATA_DIR / f"synthetic_n{n}_d{d}_c{p}_seed{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    temp = tempfile.TemporaryDirectory(prefix="pool_", dir=DATA_DIR)
    folder = Path(temp.name)
    try:
        with zipfile.ZipFile(path) as archive:
            for key in ("X", "y"):
                with archive.open(f"{key}.npy") as src, (folder / f"{key}.npy").open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        X = np.load(folder / "X.npy", mmap_mode="r")
        y = np.load(folder / "y.npy", mmap_mode="r")
        try:
            yield X, y
        finally:
            X._mmap.close()
            y._mmap.close()
    finally:
        temp.cleanup()


@contextmanager
def open_pool(n, d, p, seed):
    with mapped_pool(n, d, p, seed) as pool:
        yield pool


def prepare_split(X_pool, y_pool, n, rate, seed, pool_rate, test_max):
    n_out = int(len(y_pool) * pool_rate)
    n_in = len(y_pool) - n_out
    take_out, take_in = round(n * rate), n - round(n * rate)
    if n > len(y_pool) or take_in > n_in or take_out > n_out:
        raise ValueError("Synthetic pool is too small for this configuration")

    rng = np.random.default_rng(seed)
    idx = np.concatenate((
        rng.choice(n_in, take_in, replace=False),
        rng.choice(n_out, take_out, replace=False) + n_in,
    ))
    rng.shuffle(idx)
    labels = np.asarray(y_pool[idx])
    train_pos, test_pos = train_test_split(
        np.arange(n), test_size=0.3, stratify=labels, random_state=seed
    )
    """
    if len(test_pos) > test_max:
        keep, _ = train_test_split(
            np.arange(len(test_pos)), train_size=test_max,
            stratify=labels[test_pos], random_state=seed,
        )
        test_pos = test_pos[keep]
        """

    X_train = np.asarray(X_pool[idx[train_pos]])
    X_test = np.asarray(X_pool[idx[test_pos]])
    y_test = np.asarray(y_pool[idx[test_pos]])
    return (*scale(X_train, X_test), y_test)


def sample_rows(X, limit):
    if len(X) <= limit:
        return X
    idx = np.random.default_rng(0).choice(len(X), limit, replace=False)
    return X[idx]


def run_case(writer, file, header, completed, study, name, pool_seed,
             X_pool, y_pool, n, d, rate, pool_rate, knn_limit, test_max):
    expected = [
        (study, name, str(pool_seed), method, str(seed), str(n), str(d), norm(rate, True))
        for method in METHODS for seed in seeds_for(method)
    ]
    if all(key in completed for key in expected):
        print(f"Skip completed: {study}/{name}, pool seed={pool_seed}", flush=True)
        return

    X_train, X_test, y_test = prepare_split(
        X_pool, y_pool, n, rate, pool_seed, pool_rate, test_max
    )
    baseline = float(y_test.mean())
    print(f"\n{study}: {name}, pool seed={pool_seed} | "
          f"train={len(X_train):,} x {d}, test={len(X_test):,}, "
          f"prevalence={baseline:.3%}", flush=True)

    for method in METHODS:
        X_fit = sample_rows(X_train, knn_limit) if method == "kNN" else X_train
        for seed in seeds_for(method):
            row = {
                "study": study, "dataset": name, "pool_seed": pool_seed,
                "method": method, "model_seed": seed, "n_total": n,
                "n_features": d, "contamination": rate,
                "train_rows_available": len(X_train),
                "train_rows_used": len(X_fit), "test_rows": len(X_test),
                "ap": "", "baseline": round(baseline, 6),
                "train_s": "", "score_s": "", "memory_mb": "",
                "status": "failed", "error": "",
            }
            if row_key(row) in completed:
                continue

            print(f"  {method} seed={seed}...", flush=True)
            try:
                model = make_model(method, seed, d)
                ap, train_s, score_s = evaluate(model, X_fit, X_test, y_test)
                del model
                row.update(ap=round(ap, 6), train_s=round(train_s, 2),
                           score_s=round(score_s, 2), status="ok")
                try:
                    memory_model = make_model(method, seed, d)
                    memory, _ = peak_memory_mb(memory_model, X_fit, X_test)
                    row["memory_mb"] = round(memory)
                    del memory_model
                except Exception as exc:
                    row["error"] = f"Memory measurement failed: {exc}"
                completed.add(row_key(row))
                print(f"  {method} seed={seed}: AP={ap:.3f}, "
                      f"train={train_s:.2f}s, score={score_s:.2f}s, "
                      f"memory={row['memory_mb']} MB", flush=True)
            except Exception as exc:
                row["error"] = str(exc)
                print(f"  FAILED {method} seed={seed}: {exc}", flush=True)

            writer.writerow(output_row(row, header))
            file.flush()
            gc.collect()

        if X_fit is not X_train:
            del X_fit
        gc.collect()

    del X_train, X_test, y_test
    gc.collect()


def check_pools():
    required = [
        DATA_DIR / f"synthetic_n{SIZE_POOL[0]}_d{SIZE_POOL[1]}_c{SIZE_POOL[2]}_seed{s}.npz"
        for s in POOL_SEEDS
    ] + [
        DATA_DIR / f"synthetic_n{DIM_POOL[0]}_d{d}_c{DIM_POOL[1]}_seed{s}.npz"
        for d in DIMENSIONS for s in POOL_SEEDS
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing synthetic pools: " + ", ".join(missing[:10]))


def run_remaining():
    check_pools()
    output, header = find_output()
    completed = load_completed(output)
    exists = output.exists() and output.stat().st_size > 0
    mode = "a" if exists else "w"
    print(f"Appending missing runs to: {output}", flush=True)
    print(f"Already completed synthetic runs: {len(completed)}", flush=True)

    with output.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header, extrasaction="ignore")
        if not exists:
            writer.writeheader()
            file.flush()

        # Finish size and prevalence studies from the 15M x 20 pools.
        for seed in POOL_SEEDS:
            with open_pool(*SIZE_POOL, seed) as (X, y):
                for n in SIZE_LEVELS:
                    run_case(writer, file, header, completed, "size",
                             f"synthetic_n{n}", seed, X, y, n,
                             SIZE_POOL[1], SIZE_POOL[2], SIZE_POOL[2],
                             50_000, TEST_MAX)
                for rate in PREVALENCE_RATES:
                    run_case(writer, file, header, completed, "prevalence",
                             f"synthetic_p{rate:g}", seed, X, y,
                             PREVALENCE_N, SIZE_POOL[1], rate, SIZE_POOL[2],
                             OTHER_KNN_MAX, PREVALENCE_TEST_MAX)

        # Finish dimensionality study.
        for d in DIMENSIONS:
            for seed in POOL_SEEDS:
                with open_pool(DIM_POOL[0], d, DIM_POOL[1], seed) as (X, y):
                    run_case(writer, file, header, completed, "dimensionality",
                             f"synthetic_d{d}", seed, X, y,
                             DIM_POOL[0], d, DIM_POOL[1], DIM_POOL[1],
                             OTHER_KNN_MAX, TEST_MAX)

    print(f"\nResume complete. Results in {output}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run_remaining()
