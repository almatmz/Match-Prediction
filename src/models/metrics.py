"""Consistent three-class scores, no-margin benchmarks and calibration bins."""

import numpy as np
from sklearn.metrics import accuracy_score, log_loss


def no_margin(odds: np.ndarray) -> np.ndarray:
    """Proportional overround removal; reject missing or invalid triplets."""
    values = np.asarray(odds, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all() or (values <= 1).any():
        raise ValueError("Expected finite decimal odds >1 with shape (n,3)")
    implied = 1 / values
    return implied / implied.sum(axis=1, keepdims=True)


def evaluate(y: np.ndarray, probabilities: np.ndarray) -> dict:
    """Brier is sum over all three classes (range 0..2), without division by 3."""
    y, probabilities = np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float)
    if len(y) == 0 or probabilities.shape != (len(y), 3):
        raise ValueError("Empty/misaligned evaluation sample")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1)
    ):
        raise ValueError("Invalid probability simplex")
    return {
        "n": len(y),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1, 2])),
        "brier_score": float(np.square(probabilities - np.eye(3)[y]).sum(axis=1).mean()),
        "accuracy": float(accuracy_score(y, probabilities.argmax(1))),
    }


def calibration_bins(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> dict:
    """Per-class empirical reliability; include counts, omit empty bins."""
    result = {}
    for k, name in enumerate(("H", "D", "A")):
        rows = []
        labels = np.minimum((probabilities[:, k] * bins).astype(int), bins - 1)
        for index in range(bins):
            selected = labels == index
            if selected.any():
                rows.append(
                    {
                        "mean_prediction": float(probabilities[selected, k].mean()),
                        "observed_frequency": float((y[selected] == k).mean()),
                        "count": int(selected.sum()),
                    }
                )
        result[name] = rows
    return result
