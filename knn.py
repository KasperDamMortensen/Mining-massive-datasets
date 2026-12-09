import sys
import warnings

from pyod.models.knn import KNN
from threadpoolctl import threadpool_limits

from shared_tools import (correlation_example, evaluate, load_data, print_data, run_default,
                    scaling_study, toy_example)

# PyOD kalder algorithm forældet, men sender den stadig videre til sklearn
warnings.filterwarnings("ignore", message="algorithm parameter is deprecated")

# kNN er ikke tilfældig, så ingen seeds
K = 20


def make_model(k=K):
    # score = afstand til k'te nabo. brute er exact (alle mod alle), så tiden er den rene O(n^2)
    return KNN(n_neighbors=k, method="largest", algorithm="brute", n_jobs=1)


def k_study(X_train, X_test, y_test):
    # viser kun hvor følsom kNN er over for k. hovedresultatet bruger stadig k=20
    print("\n[n_neighbors]")
    for k in [1, 5, 10, 20, 50, 100]:
        ap, train_time, _ = evaluate(make_model(k), X_train, X_test, y_test)
        print(f"  k={k:<5d} AP {ap:.3f}   train {train_time:.2f} s")


if __name__ == "__main__":
    # numpy bruger ellers flere kerner i baggrunden, og så er tiderne ikke fair
    with threadpool_limits(limits=1):
        path = sys.argv[1] if len(sys.argv) > 1 else "data/donors_10k.npz"
        X_train, X_test, y_test = load_data(path)
        print(f"kNN | n_neighbors={K}, method=largest, exact (brute force)")
        print_data(path, X_train, X_test, y_test)

        toy_example(make_model, "kNN", "knn_2d.png")
        correlation_example(make_model)
        run_default(make_model(), X_train, X_test, y_test)
        k_study(X_train, X_test, y_test)
        # forventer ca. 4x pr. fordobling, fordi alle punkter sammenlignes med alle
        scaling_study(make_model, [2_000, 4_000, 8_000, 16_000, 32_000])
