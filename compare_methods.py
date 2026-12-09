#Kræver at prepare_data.py er kørt, så Donors, Census og Fraud ligger i data/.
#Resultaterne gemmes i results.csv.
import csv

import numpy as np
from threadpoolctl import threadpool_limits #en CPU-kerne 

import isoforest
import knn
from shared_tools import evaluate, load_data, peak_memory_mb, print_data
from ecod import LowMemoryECOD

DATASETS = ["donors", "census", "fraud"]
METHODS = ["IForest", "kNN", "ECOD"]
# exact kNN er kvadratisk og ville tage timer på Census. den trænes derfor på en
# tilfældig stikprøve af træningsdata, samme ide som IF's stikprøver
KNN_MAX_TRAIN = 50_000


def make_model(name, seed=0):
    # standardværdierne står i hver metodes eget script
    if name == "IForest":
        return isoforest.make_model(seed=seed)
    if name == "kNN":
        return knn.make_model()
    if name == "ECOD":
        # samme scorer som PyOD's ECOD, men PyOD's version løber tør for hukommelse på Census
        return LowMemoryECOD()
    raise ValueError(f"unknown method: {name}")


def knn_sample(X_train):
    if len(X_train) <= KNN_MAX_TRAIN:
        return X_train
    # tilfældige rækker uden at se på labels, så det er stadig unsupervised
    rng = np.random.default_rng(0)
    return X_train[rng.choice(len(X_train), KNN_MAX_TRAIN, replace=False)]


if __name__ == "__main__":
    rows = []
    # numpy bruger ellers flere kerner i baggrunden, og så er tiderne ikke fair
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            path = f"data/{dataset}.npz"
            X_train, X_test, y_test = load_data(path)
            print()
            print_data(path, X_train, X_test, y_test)

            for name in METHODS:
                X_fit = knn_sample(X_train) if name == "kNN" else X_train
                # kun IF er tilfældig
                seeds = isoforest.SEEDS if name == "IForest" else [0]
                results = np.array([evaluate(make_model(name, seed), X_fit, X_test, y_test)
                                    for seed in seeds])
                ap, train_time, score_time = results.mean(axis=0)
                ap_std = results[:, 0].std()
                memory, _ = peak_memory_mb(make_model(name), X_fit, X_test)

                print(f"  {name:<8s} AP {ap:.3f} ± {ap_std:.3f} | train {train_time:6.2f} s | "
                      f"score {score_time:6.2f} s | memory {memory:6.0f} MB | trained on {len(X_fit)} rows")
                rows.append({"dataset": dataset, "method": name, "ap": round(ap, 4),
                             "ap_std": round(ap_std, 4), "baseline": round(y_test.mean(), 4),
                             "train_s": round(train_time, 2), "score_s": round(score_time, 2),
                             "memory_mb": round(memory), "train_rows": len(X_fit)})

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved to results.csv")
