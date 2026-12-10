#Dette er hvad alle scirpts bruger iforhold til Data,måling og ap 
import time
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def scale(X_train, X_test):
    # fittes kun på træningsdata. kNN har brug for det, IF og ECOD påvirkes ikke,
    # men alle metoder får præcis samme input
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test)



def load_data(path):
    with np.load(path) as data:
        if "X_train" in data.files:
            X_train = data["X_train"]
            X_test = data["X_test"]
            y_test = data["y_test"]

        elif "X" in data.files and "y" in data.files:
            X_train, X_test, _, y_test = train_test_split(
                data["X"],
                data["y"],
                test_size=0.3,
                random_state=42,
                stratify=data["y"]
            )

        else:
            raise ValueError(
                f"Unsupported dataset format in {path}. "
                f"Found: {data.files}"
            )

    X_train, X_test = scale(X_train, X_test)
    return X_train, X_test, y_test

def print_data(path, X_train, X_test, y_test):
    print(f"Data: {path} | train {X_train.shape[0]} x {X_train.shape[1]} | "
          f"test {X_test.shape[0]} | anomaly rate {y_test.mean():.2%}")


def evaluate(model, X_train, X_test, y_test):
    start = time.perf_counter()
    model.fit(X_train)  # unsupervised, ingen labels
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    scores = model.decision_function(X_test)
    score_time = time.perf_counter() - start

    # labels bruges kun her, til evaluering
    return average_precision_score(y_test, scores), train_time, score_time


def run_default(model, X_train, X_test, y_test):
    ap, train_time, score_time = evaluate(model, X_train, X_test, y_test)
    # random baseline for AP er andelen af anomalier
    print(f"[default] AP = {ap:.3f} (random baseline {y_test.mean():.3f}) | "
          f"train {train_time:.2f} s | score {score_time:.2f} s")


def toy_example(make_model, title, filename):
    # 300 normale punkter og 10 anomalier i 2D. anomalierne er de sidste 10 rækker
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(300, 2))
    anomalies = rng.uniform(-6, 6, size=(10, 2))
    X = np.vstack([normal, anomalies])
    scores = make_model().fit(X).decision_scores_
    print(f"\n[toy] {np.sum(np.argsort(scores)[-10:] >= 300)} of the 10 highest scores are true anomalies")

    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(X[:, 0], X[:, 1], c=scores, cmap="viridis", s=18)
    ax.scatter(anomalies[:, 0], anomalies[:, 1], facecolors="none", edgecolors="red", s=90,
               label="true anomalies")
    fig.colorbar(points, label="anomaly score")
    ax.set_title(f"{title} on 2D data")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.show()


def correlation_example(make_model):
    # normale punkter følger x2 = x1, anomalierne ligger på x2 = -x1.
    # hver værdi ser normal ud for sig, kun kombinationen er mærkelig
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=300)
    normal = np.column_stack([x1, x1 + rng.normal(scale=0.2, size=300)])
    t = rng.choice([-1, 1], size=10) * rng.uniform(1, 2, size=10)
    X = np.vstack([normal, np.column_stack([t, -t])])
    scores = make_model().fit(X).decision_scores_
    print(f"[correlated] {np.sum(np.argsort(scores)[-10:] >= 300)} of the 10 highest scores are true anomalies")


def scaling_study(make_model, sizes):
    # tilfældige data er fint her, tiden afhænger kun af antal punkter og features
    print("\n[scaling] train time vs. n (10 features)")
    rng = np.random.default_rng(0)
    previous = None
    for n in sizes:
        X = rng.normal(size=(n, 10))
        start = time.perf_counter()
        make_model().fit(X)
        seconds = time.perf_counter() - start
        ratio = f"  (x{seconds / previous:.1f})" if previous else ""
        print(f"  n={n:<8d} {seconds:6.2f} s{ratio}")
        previous = seconds


def peak_memory_mb(model, X_train, X_test):
    # tracemalloc ser det, numpy allokerer, altså den ekstra hukommelse metoden bruger.
    # den gør koden langsommere, så hukommelse måles i en kørsel for sig
    tracemalloc.start()
    scores = model.fit(X_train).decision_function(X_test)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return peak, scores
