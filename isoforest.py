import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from pyod.models.iforest import IForest
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# standardværdier fra Liu et al. (2008) Tager udgang punkt i artiklen 
N_TREES = 100
SAMPLE_SIZE = 256

# Iso F er tilfældig, så vi kører hver indstilling med flere seeds
SEEDS = [0, 1, 2, 3, 4]

DEFAULT_DATA = "data/donors_10k.npz"


def make_model(n_trees=N_TREES, sample_size=SAMPLE_SIZE, seed=0):
    # n_jobs=1 så alle metoder kører på en kerne
    return IForest(n_estimators=n_trees, max_samples=sample_size, random_state=seed, n_jobs=1)


def load_data(path):
    data = np.load(path)
    # IF påvirkes ikke af skalering, men vi gør det for at give
    # alle metoder præcis samme input
    scaler = StandardScaler().fit(data["X_train"])
    return scaler.transform(data["X_train"]), scaler.transform(data["X_test"]), data["y_test"]


def toy_example():
    # 300 normale punkter + 10 anomalier i 2D, giver en figur til rapporten
    rng = np.random.default_rng(0)
    normal = rng.normal(loc=0, scale=1, size=(300, 2))
    anomalies = rng.uniform(low=-6, high=6, size=(10, 2))
    X = np.vstack([normal, anomalies])

    model = make_model().fit(X)
    scores = model.decision_scores_  # højere score = mere anomal

    # anomalierne er de sidste 10 rækker (index 300-309)
    top10 = np.argsort(scores)[-10:]
    print(f"[toy] {np.sum(top10 >= 300)} of the 10 highest scores are true anomalies")

    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(X[:, 0], X[:, 1], c=scores, cmap="viridis", s=18)
    ax.scatter(anomalies[:, 0], anomalies[:, 1], facecolors="none", edgecolors="red", s=90, label="true anomalies")
    fig.colorbar(points, label="anomaly score")
    ax.set_title("Isolation Forest on 2D data")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("iforest_2d.png", dpi=130)
    plt.show()


def run_default(X_train, X_test, y_test):
    model = make_model()
    start = time.perf_counter()
    model.fit(X_train)  # unsupervised, ingen labels
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    scores = model.decision_function(X_test)
    score_time = time.perf_counter() - start

    # labels bruges kun her til evaluering
    ap = average_precision_score(y_test, scores)
    # random baseline for AP er bare andelen af anomalier
    print(f"[default] AP = {ap:.3f} (random baseline {y_test.mean():.3f}) | "
          f"train {train_time:.2f} s | score {score_time:.2f} s")


def evaluate(X_train, X_test, y_test, n_trees, sample_size):
    aps, times = [], []
    for seed in SEEDS:
        model = make_model(n_trees, sample_size, seed)
        start = time.perf_counter()
        model.fit(X_train)
        times.append(time.perf_counter() - start)
        aps.append(average_precision_score(y_test, model.decision_function(X_test)))
    return np.mean(aps), np.std(aps), np.mean(times)


def hyperparameter_study(X_train, X_test, y_test):
    # en parameter ad gangen, den anden står på standardværdien
    print(f"\n[n_estimators] max_samples={SAMPLE_SIZE}, {len(SEEDS)} seeds")
    for n_trees in [10, 50, 100, 200]:
        mean_ap, std_ap, sec = evaluate(X_train, X_test, y_test, n_trees, SAMPLE_SIZE)
        print(f"  n_estimators={n_trees:<5d} AP {mean_ap:.3f} ± {std_ap:.3f}   train {sec:.2f} s")

    print(f"\n[max_samples] n_estimators={N_TREES}, {len(SEEDS)} seeds")
    for sample_size in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        mean_ap, std_ap, sec = evaluate(X_train, X_test, y_test, N_TREES, sample_size)
        print(f"  max_samples={sample_size:<5d} AP {mean_ap:.3f} ± {std_ap:.3f}   train {sec:.2f} s")


def scaling_study():
    # tilfældige data er fint her, tiden afhænger kun af antal punkter og features.
    # forventer ca. 2x pr. fordobling (lineært), fordi PyOD også scorer
    # træningsdata inde i fit()
    print("\n[scaling] train time vs. n (10 features)")
    rng = np.random.default_rng(0)
    previous = None
    for n in [25_000, 50_000, 100_000, 200_000, 400_000]:
        X = rng.normal(size=(n, 10))
        start = time.perf_counter()
        make_model().fit(X)
        sec = time.perf_counter() - start
        ratio = f"  (x{sec / previous:.1f})" if previous else ""
        print(f"  n={n:<8d} {sec:6.2f} s{ratio}")
        previous = sec


if __name__ == "__main__":
    # numpy/sklearn bruger ellers flere kerner i baggrunden, det ville gøre tiderne unfair
    with threadpool_limits(limits=1):
        path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
        X_train, X_test, y_test = load_data(path)

        print(f"Isolation Forest | n_estimators={N_TREES}, max_samples={SAMPLE_SIZE}")
        print(f"Data: {path} | train {X_train.shape[0]} x {X_train.shape[1]} | "
              f"test {X_test.shape[0]} | anomaly rate {y_test.mean():.2%}\n")

        toy_example()
        run_default(X_train, X_test, y_test)
        hyperparameter_study(X_train, X_test, y_test)
        scaling_study()
