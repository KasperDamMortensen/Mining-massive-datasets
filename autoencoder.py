"""PyOD AutoEncoder used by the shared anomaly-detection benchmark.

The benchmark runner imports this module alongside ``isoforest``, ``knn`` and
``ecod``. It calls ``make_model(n_features=..., seed=...)`` and then evaluates
the returned estimator through the common ``fit`` / ``decision_function``
interface.

Input data is expected to have been preprocessed by the shared benchmark
pipeline. Therefore PyOD's internal preprocessing is disabled here.
"""

from pyod.models.auto_encoder import AutoEncoder


# Five independent model initializations for each stochastic benchmark run.
SEEDS = (0, 1, 2, 3, 4)

# Fixed AutoEncoder configuration used in the benchmark.
EPOCHS = 10
BATCH_SIZE = 256
LEARNING_RATE = 0.001
CONTAMINATION = 0.1
LAYER_RATIO = 0.5


def hidden_neurons(n_features: int, ratio: float = LAYER_RATIO) -> list[int]:
    """Build the dimension-dependent hidden-layer widths.

    The architecture is determined by the number of input features and a fixed
    reduction ratio. This is the benchmark's normal configuration; no
    architecture sensitivity experiment is performed.
    """
    n_features = int(n_features)
    if n_features < 1:
        raise ValueError("n_features must be a positive integer")
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be between 0 and 1")

    if n_features <= 3:
        return [3]

    bottleneck = max(3, min(64, int(round(n_features * 0.10))))
    bottleneck = min(bottleneck, n_features - 1)

    hidden: list[int] = []
    width = n_features
    while width > bottleneck:
        next_width = max(bottleneck, int(round(width * ratio)))
        if next_width >= width:
            break
        hidden.append(next_width)
        width = next_width

    return hidden or [bottleneck]


def make_model(n_features: int, seed: int = 0) -> AutoEncoder:
    """Create one CPU PyOD AutoEncoder for the shared benchmark.

    Args:
        n_features: Number of input columns in the already-preprocessed data.
        seed: Random state for this model run (normally one of ``SEEDS``).

    Returns:
        An unfitted PyOD AutoEncoder. The shared benchmark is responsible for
        fitting it and measuring fit/scoring time and peak memory.
    """
    return AutoEncoder(
        contamination=CONTAMINATION,
        preprocessing=False,
        lr=LEARNING_RATE,
        epoch_num=EPOCHS,
        batch_size=BATCH_SIZE,
        hidden_neuron_list=hidden_neurons(n_features),
        random_state=int(seed),
        device="cpu",
        verbose=0,
    )
