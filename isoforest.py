import sys

import numpy as np
from pyod.models.iforest import IForest
from threadpoolctl import threadpool_limits

from shared_tools import (correlation_example, evaluate, load_data, print_data, run_default,
                    scaling_study, toy_example)

# standardværdier fra Liu et al. (2008) artiklen bruger den som udgagspunkt 
N_TREES = 100
SAMPLE_SIZE = 256

# IF er tilfældig, så hver indstilling køres med flere seeds
SEEDS = [0, 1, 2, 3, 4]


def make_model(n_trees=N_TREES, sample_size=SAMPLE_SIZE, seed=0):
    return IForest(n_estimators=n_trees, max_samples=sample_size, random_state=seed, n_jobs=1)


def mean_over_seeds(n_trees, sample_size, X_train, X_test, y_test):
    results = np.array([evaluate(make_model(n_trees, sample_size, seed), X_train, X_test, y_test)
                        for seed in SEEDS])
    return results[:, 0].mean(), results[:, 0].std(), results[:, 1].mean()


def hyperparameter_study(X_train, X_test, y_test):
    # viser kun hvor følsom IF er. hovedresultatet bruger stadig standardværdierne,
    # så labels bruges ikke til at vælge parametre. en parameter ad gangen
    print(f"\n[n_estimators] max_samples={SAMPLE_SIZE}, {len(SEEDS)} seeds")
    for n_trees in [10, 50, 100, 200]:
        ap, ap_std, seconds = mean_over_seeds(n_trees, SAMPLE_SIZE, X_train, X_test, y_test)
        print(f"  n_estimators={n_trees:<5d} AP {ap:.3f} ± {ap_std:.3f}   train {seconds:.2f} s")

    print(f"\n[max_samples] n_estimators={N_TREES}, {len(SEEDS)} seeds")
    for sample_size in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        ap, ap_std, seconds = mean_over_seeds(N_TREES, sample_size, X_train, X_test, y_test)
        print(f"  max_samples={sample_size:<5d} AP {ap:.3f} ± {ap_std:.3f}   train {seconds:.2f} s")


if __name__ == "__main__":
    # numpy bruger ellers flere kerner i baggrunden, og så er tiderne ikke fair
    with threadpool_limits(limits=1):
        path = sys.argv[1] if len(sys.argv) > 1 else "data/donors_10k.npz"
        X_train, X_test, y_test = load_data(path)
        print(f"Isolation Forest | n_estimators={N_TREES}, max_samples={SAMPLE_SIZE}")
        print_data(path, X_train, X_test, y_test)

        toy_example(make_model, "Isolation Forest", "iforest_2d.png")
        correlation_example(make_model)
        run_default(make_model(), X_train, X_test, y_test)
        hyperparameter_study(X_train, X_test, y_test)
        # forventer ca. 2x pr. fordobling: træerne har fast størrelse, men PyOD scorer
        # også træningsdata inde i fit()
        scaling_study(make_model, [25_000, 50_000, 100_000, 200_000, 400_000])
