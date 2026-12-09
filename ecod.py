import sys
import warnings

import numpy as np
from pyod.models.ecod import ECOD
from pyod.utils.stat_models import column_ecdf
from scipy.stats import skew
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from shared_tools import (correlation_example, load_data, peak_memory_mb, print_data, run_default,
                    scaling_study, toy_example)

# nogle one hhot kolonner i Census er næsten konstante. scipy advarer om skewness,
# men PyOD's ECOD regner på præcis samme måde
warnings.filterwarnings("ignore", message="Precision loss occurred in moment calculation")

# ECOD har ingen hyperparametre og er ikke tilfældig, så hverken tuning eller seeds


def make_model():
    return ECOD(n_jobs=1)


class LowMemoryECOD(ECOD):
    # samme beregning som PyOD's ECOD, men en feature ad gangen.
    # PyOD holder flere n x d matricer i hukommelsen og løber tør på Census (500 features)
    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        train = getattr(self, "X_train", None)  # findes ikke endnu, når fit() scorer træningsdata
        scores = np.zeros(len(X))
        for j in range(X.shape[1]):
            # som i PyOD rangeres testværdierne sammen med træningsdata
            column = X[:, j] if train is None else np.concatenate([train[:, j], X[:, j]])
            left = -np.log(column_ecdf(column[:, None])[:, 0])
            right = -np.log(column_ecdf(-column[:, None])[:, 0])
            # skewness afgør hvilken hale der er den interessante
            skew_sign = np.sign(np.nan_to_num(skew(column)))
            tail = -left * np.sign(skew_sign - 1) + right * np.sign(skew_sign + 1)
            scores += np.maximum.reduce([left, right, tail])[-len(X):]
        return scores


def memory_study(X_train, X_test, y_test):
    print("\n[memory] PyOD ECOD vs. one feature at a time")
    peak_pyod, scores_pyod = peak_memory_mb(make_model(), X_train, X_test)
    peak_low, scores_low = peak_memory_mb(LowMemoryECOD(), X_train, X_test)
    print(f"  PyOD        peak {peak_pyod:7.0f} MB   AP {average_precision_score(y_test, scores_pyod):.3f}")
    print(f"  per feature peak {peak_low:7.0f} MB   AP {average_precision_score(y_test, scores_low):.3f}")
    # sammenligningen er kun fair, hvis scorerne er de samme
    print(f"  same scores: {np.allclose(scores_pyod, scores_low)}")


if __name__ == "__main__":
    # numpy bruger ellers flere kerner i baggrunden, og så er tiderne ikke fair
    with threadpool_limits(limits=1):
        path = sys.argv[1] if len(sys.argv) > 1 else "data/donors_10k.npz"
        X_train, X_test, y_test = load_data(path)
        print("ECOD | no hyperparameters")
        print_data(path, X_train, X_test, y_test)

        toy_example(make_model, "ECOD", "ecod_2d.png")
        correlation_example(make_model)
        # PyOD sorterer train og test sammen igen ved scoring, så score tiden
        # afhænger også af størrelsen på træningsdata
        run_default(make_model(), X_train, X_test, y_test)
        memory_study(X_train, X_test, y_test)
        # hver feature sorteres for sig (n log n), så lidt over 2x pr. fordobling
        scaling_study(make_model, [25_000, 50_000, 100_000, 200_000, 400_000])
