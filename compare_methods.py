"""Run ADBench comparisons and synthetic scalability experiments."""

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
from shared_tools import evaluate, load_data, peak_memory_mb, print_data, scale

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_FILE = Path(__file__).resolve().parent / "results.csv"

METHODS = ("IForest", "kNN", "ECOD", "AE")
KNN_MAX_TRAIN = 50_000
POOL_SEEDS = range(4)

# Synthetic pool settings must match the filenames produced by the generator.
SIZE_POOL = (15_000_000, 20, 0.2)
DIM_POOL = (100_000, 0.01)
SIZE_LEVELS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
DIMENSIONS = [2, 5, 10, 20, 50, 100, 250, 500]
PREVALENCE_N = 100_000
PREVALENCE_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
SYNTHETIC_TEST_MAX = 10_000
PREVALENCE_TEST_MAX = 30_000

ADBENCH_FIELDS = [
    "dataset", "method", "seed", "ap", "baseline", "train_s",
    "score_s", "memory_mb", "train_rows", "status", "error",
]
SYNTHETIC_FIELDS = [
    "study", "dataset", "pool_seed", "method", "model_seed", "n_total",
    "n_features", "contamination", "train_rows_available", "train_rows_used",
    "test_rows", "ap", "baseline", "train_s", "score_s", "memory_mb",
    "status", "error",
]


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


def sample_rows(X, limit):
    if len(X) <= limit:
        return X
    idx = np.random.default_rng(0).choice(len(X), limit, replace=False)
    return X[idx]


def run_methods(writer, file, X_train, X_test, y_test, metadata,
                knn_limit, synthetic=False):
    """Run all methods, write each run immediately, and report mean AP."""
    baseline = float(y_test.mean())
    print(f"\n=== {metadata.get('dataset', '')} ===", flush=True)

    for method in METHODS:
        X_fit = sample_rows(X_train, knn_limit) if method == "kNN" else X_train
        scores = []

        for seed in seeds_for(method):
            row = {
                **metadata,
                "method": method,
                "model_seed" if synthetic else "seed": seed,
                "ap": "", "baseline": round(baseline, 6),
                "train_s": "", "score_s": "", "memory_mb": "",
                "status": "failed", "error": "",
            }
            if synthetic:
                row.update(train_rows_used=len(X_fit), test_rows=len(X_test))
            else:
                row["train_rows"] = len(X_fit)

            try:
                model = make_model(method, seed, X_fit.shape[1])
                ap, train_s, score_s = evaluate(model, X_fit, X_test, y_test)
                del model
                row.update(ap=round(ap, 6), train_s=round(train_s, 2),
                           score_s=round(score_s, 2), status="ok")
                scores.append((ap, train_s, score_s))

                try:
                    memory_model = make_model(method, seed, X_fit.shape[1])
                    memory_mb, _ = peak_memory_mb(memory_model, X_fit, X_test)
                    row["memory_mb"] = round(memory_mb)
                    del memory_model
                except Exception as exc:
                    row["error"] = f"Memory measurement failed: {exc}"

                print(f"  {method:<5} seed={seed} AP={ap:.3f} | "
                      f"train={train_s:.2f}s | score={score_s:.2f}s | "
                      f"memory={row['memory_mb']} MB", flush=True)
            except Exception as exc:
                row["error"] = str(exc)
                print(f"  FAILED {method} seed={seed}: {exc}", flush=True)

            writer.writerow(row)
            file.flush()
            gc.collect()

        if scores:
            values = np.asarray(scores)
            print(f"  {method} mean AP={values[:, 0].mean():.3f} "
                  f"± {values[:, 0].std():.3f}", flush=True)
        if method == "kNN" and X_fit is not X_train:
            del X_fit
        gc.collect()


def run_adbench():
    required = {"X_train", "X_test", "y_train", "y_test"}
    paths = []
    for path in sorted(DATA_DIR.rglob("*.npz")):
        try:
            with np.load(path) as data:
                if required.issubset(data.files):
                    paths.append(path)
                elif {"X", "y"}.issubset(data.files):
                    print(f"Skipping raw pool in ADBench run: {path.name}")
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}", flush=True)

    if not paths:
        raise FileNotFoundError(f"No prepared datasets found in {DATA_DIR}")

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ADBENCH_FIELDS)
        writer.writeheader()
        for path in paths:
            name = path.relative_to(DATA_DIR).with_suffix("").as_posix()
            print(f"\n=== {name} ===", flush=True)
            try:
                X_train, X_test, y_test = load_data(str(path))
            except Exception as exc:
                print(f"  Failed to load: {exc}", flush=True)
                continue
            print_data(str(path), X_train, X_test, y_test)
            run_methods(writer, file, X_train, X_test, y_test,
                        {"dataset": name}, KNN_MAX_TRAIN)
            del X_train, X_test, y_test
            gc.collect()

    print(f"\nADBench results saved to {RESULTS_FILE}", flush=True)


@contextmanager
def open_pool(n, d, p, seed):
    """Extract an NPZ pool to temporary NPY files and memory-map its arrays."""
    path = DATA_DIR / f"synthetic_n{n}_d{d}_c{p}_seed{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(path)

    with tempfile.TemporaryDirectory(prefix="pool_", dir=DATA_DIR) as temp:
        temp = Path(temp)
        with zipfile.ZipFile(path) as archive:
            for key in ("X", "y"):
                with archive.open(f"{key}.npy") as src, (temp / f"{key}.npy").open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        X = np.load(temp / "X.npy", mmap_mode="r")
        y = np.load(temp / "y.npy", mmap_mode="r")
        try:
            yield X, y
        finally:
            X._mmap.close()
            y._mmap.close()


def prepare_split(X_pool, y_pool, n, rate, seed, pool_rate=None, test_max=SYNTHETIC_TEST_MAX):
    """Sample class-balanced counts from the class-ordered PyOD pool."""
    pool_rate = rate if pool_rate is None else pool_rate
    n_out = int(len(y_pool) * pool_rate)
    n_in = len(y_pool) - n_out
    take_out = round(n * rate)
    take_in = n - take_out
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
   

    X_train = np.asarray(X_pool[idx[train_pos]])
    X_test = np.asarray(X_pool[idx[test_pos]])
    y_test = np.asarray(y_pool[idx[test_pos]])
    X_train, X_test = scale(X_train, X_test)
    return X_train, X_test, y_test


def synthetic_case(writer, file, study, name, pool_seed, X_pool, y_pool,
                   n, d, rate, pool_rate, knn_limit, test_max=SYNTHETIC_TEST_MAX):
    X_train, X_test, y_test = prepare_split(
        X_pool, y_pool, n, rate, pool_seed, pool_rate, test_max
    )
    print(f"\nSynthetic {study}: {name}, pool seed={pool_seed} | "
          f"train={len(X_train):,} x {d}, test={len(X_test):,}, "
          f"prevalence={y_test.mean():.3%}", flush=True)
    run_methods(
        writer, file, X_train, X_test, y_test,
        {"study": study, "dataset": name, "pool_seed": pool_seed,
         "n_total": n, "n_features": d, "contamination": rate,
         "train_rows_available": len(X_train)},
        knn_limit, synthetic=True,
    )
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
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing synthetic pools; generate them first:\n" +
                                "\n".join(str(p.name) for p in missing[:10]))


def run_synthetic():
    check_pools()
    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SYNTHETIC_FIELDS)
        writer.writeheader()

        # Size and prevalence use the same 15M x 20, 20%-contamination pools.
        for seed in POOL_SEEDS:
            with open_pool(*SIZE_POOL, seed) as (X, y):
                for n in SIZE_LEVELS:
                    synthetic_case(writer, file, "size", f"synthetic_n{n}", seed,
                                   X, y, n, SIZE_POOL[1], SIZE_POOL[2], SIZE_POOL[2],
                                   50_000)
                for rate in PREVALENCE_RATES:
                    synthetic_case(writer, file, "prevalence", f"synthetic_p{rate:g}",
                                   seed, X, y, PREVALENCE_N, SIZE_POOL[1], rate,
                                   SIZE_POOL[2], 10_000, PREVALENCE_TEST_MAX)

        # Dimensionality pools: 100k observations, 1% contamination.
        for d in DIMENSIONS:
            for seed in POOL_SEEDS:
                with open_pool(DIM_POOL[0], d, DIM_POOL[1], seed) as (X, y):
                    synthetic_case(writer, file, "dimensionality", f"synthetic_d{d}",
                                   seed, X, y, DIM_POOL[0], d, DIM_POOL[1],
                                   DIM_POOL[1], 10_000)

    print(f"\nSynthetic results saved to {RESULTS_FILE}", flush=True)


def main():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(DATA_DIR)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run_adbench()
        run_synthetic()


if __name__ == "__main__":
    main()
