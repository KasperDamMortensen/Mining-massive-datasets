#Bruger donors_50k, så exact kNN kan køre på hele træningssættet i alle forsøg.

import numpy as np
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from shared_tools import evaluate, print_data, scale
from compare_methods import METHODS, make_model

DATA = "data/donors_50k.npz"

# færre seeds end i compare_methods scriptet, så forsøgene ikke tager for lang tid
SEEDS = [0, 1, 2]


def mean_over_seeds(name, X_train, X_test, y_test, seeds=SEEDS):
    # kNN og ECOD giver det samme hver gang, så de køres kun en gang
    if name != "IForest":
        seeds = seeds[:1]
    results = np.array([evaluate(make_model(name, seed), X_train, X_test, y_test) for seed in seeds])
    ap, train_time, score_time = results.mean(axis=0)
    return ap, train_time + score_time


def with_anomaly_rate(X, y, rate, seed):
    # alle normale punkter beholdes, og anomalierne udvælges tilfældigt, så andelen bliver rate
    rng = np.random.default_rng(seed)
    normal = np.flatnonzero(y == 0)
    n_anomalies = round(rate * len(normal) / (1 - rate))
    anomalies = rng.choice(np.flatnonzero(y == 1), n_anomalies, replace=False)
    keep = np.concatenate([normal, anomalies])
    return X[keep], y[keep]


def prevalence_study(data):
    # baseline for AP følger andelen af anomalier, så vi viser også lift = AP / baseline
    print("\n[prevalence] fewer anomalies in both train and test, AP (lift over random)")
    for rate in [0.005, 0.01, 0.02, 0.05]:
        aps = {name: [] for name in METHODS}
        for seed in SEEDS:
            X_train, _ = with_anomaly_rate(data["X_train"], data["y_train"], rate, seed)
            X_test, y_test = with_anomaly_rate(data["X_test"], data["y_test"], rate, seed)
            X_train, X_test = scale(X_train, X_test)
            for name in METHODS:
                ap, _ = mean_over_seeds(name, X_train, X_test, y_test, seeds=[seed])
                aps[name].append(ap)
        results = [f"{name} {np.mean(aps[name]):.3f} (x{np.mean(aps[name]) / rate:.1f})" for name in METHODS]
        print(f"  rate {rate:5.1%} | " + " | ".join(results))


def neighbour_ratio(X):
    # afstand til 20. nabo delt med gennemsnitsafstanden. tæt på 1 betyder, at naboerne
    # ikke er tættere på end alle andre punkter, og så siger kNN scoren ikke meget
    rng = np.random.default_rng(0)
    sample = X[rng.choice(len(X), 2000, replace=False)]
    distances = np.sort(pairwise_distances(sample[:200], sample), axis=1)
    return np.mean(distances[:, 20] / distances.mean(axis=1))  # kolonne 0 er punktet selv


def dimension_study(data):
    # støj-features med samme skala som de rigtige features efter standardisering
    print("\n[dimensions] Donors + extra noise features, AP (fit + score time)")
    X_train, X_test = scale(data["X_train"], data["X_test"])
    rng = np.random.default_rng(0)
    for extra in [0, 10, 50, 100]:
        X_train_noise = np.hstack([X_train, rng.normal(size=(len(X_train), extra))])
        X_test_noise = np.hstack([X_test, rng.normal(size=(len(X_test), extra))])
        results = []
        for name in METHODS:
            ap, seconds = mean_over_seeds(name, X_train_noise, X_test_noise, data["y_test"])
            results.append(f"{name} {ap:.3f} ({seconds:.1f} s)")
        print(f"  d={X_train_noise.shape[1]:<4d} neighbour ratio {neighbour_ratio(X_train_noise):.2f} | "
              + " | ".join(results))


def representation_study(data):
    # ADBench leverer features skaleret til 0-1. vi sammenligner med standardisering
    print("\n[representation] as delivered (0-1) vs. standardized, AP")
    X_train, X_test = scale(data["X_train"], data["X_test"])
    for name in METHODS:
        ap_raw, _ = mean_over_seeds(name, data["X_train"], data["X_test"], data["y_test"])
        ap_scaled, _ = mean_over_seeds(name, X_train, X_test, data["y_test"])
        print(f"  {name:<8s} 0-1 {ap_raw:.3f} | standardized {ap_scaled:.3f}")


if __name__ == "__main__":
    # numpy bruger ellers flere kerner i baggrunden, og så er tiderne ikke fair
    with threadpool_limits(limits=1):
        data = dict(np.load(DATA))
        print("RQ3")
        print_data(DATA, data["X_train"], data["X_test"], data["y_test"])

        prevalence_study(data)
        dimension_study(data)
        representation_study(data)
