import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from pyod.models.knn import KNN
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# PyOD giver en gammel advarsel om algorithm, men brute bliver stadig brugt
warnings.filterwarnings("ignore", message="algorithm parameter is deprecated")

K = 20
# kNN er ikke tilfældig, så ingen seeds her

DEFAULT_DATA = "data/donors_10k.npz"


def make_model(k=K):
    # score = afstand til k  nabo, brute = exact (alle mod alle), en kerne
    return KNN(n_neighbors=k, method="largest", algorithm="brute", n_jobs=1)


def load_data(path):
    data = np.load(path)
    # vigtigt for kNN, ellers dominerer features med store værdier afstandene
    scaler = StandardScaler().fit(data["X_train"])
    return scaler.transform(data["X_train"]), scaler.transform(data["X_test"]), data["y_test"]


def toy_example():
    # samme 2D-data som i run_iforest.py så de kan sammenlignes
    rng = np.random.default_rng(0)
    normal = rng.normal(loc=0, scale=1, size=(300, 2))
    anomalies = rng.uniform(low=-6, high=6, size=(10, 2))
    X = np.vstack([normal, anomalies])

    model = make_model().fit(X)
    scores = model.decision_scores_  # afstand til 20. nabo, højere = mere anomal

    # anomalierne er de sidste 10 rækker (index 300-309)
    top10 = np.argsort(scores)[-10:]
    print(f"[toy] {np.sum(top10 >= 300)} of the 10 highest scores are true anomalies")

    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(X[:, 0], X[:, 1], c=scores, cmap="viridis", s=18)
    ax.scatter(anomalies[:, 0], anomalies[:, 1], facecolors="none", edgecolors="red", s=90, label="true anomalies")
    fig.colorbar(points, label=f"distance to {K}th neighbour")
    ax.set_title("kNN on 2D data")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("knn_2d.png", dpi=130)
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


def k_study(X_train, X_test, y_test):
    print("\n[n_neighbors]")
    for k in [1, 5, 10, 20, 50, 100]:
        model = make_model(k)
        start = time.perf_counter()
        model.fit(X_train)
        sec = time.perf_counter() - start
        ap = average_precision_score(y_test, model.decision_function(X_test))
        print(f"  k={k:<5d} AP {ap:.3f}   train {sec:.2f} s")


def scaling_study():
    # tilfældige data er fint her, tiden afhænger kun af antal punkter og features.
    # forventer ca. 4x pr. fordobling, da alle punkter sammenlignes med alle (O(n^2))
    print("\n[scaling] train time vs. n (10 features)")
    rng = np.random.default_rng(0)
    previous = None
    for n in [2_000, 4_000, 8_000, 16_000, 32_000]:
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

        print(f"kNN | n_neighbors={K}, method=largest, exact (brute force)")
        print(f"Data: {path} | train {X_train.shape[0]} x {X_train.shape[1]} | "
              f"test {X_test.shape[0]} | anomaly rate {y_test.mean():.2%}\n")

        toy_example()
        run_default(X_train, X_test, y_test)
        k_study(X_train, X_test, y_test)
        scaling_study()
