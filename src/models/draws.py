"""Draw-specific diagnostics and an auditable one-parameter calibration experiment."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss


def draw_summary(score: dict) -> dict:
    """Recover exact draw counts and mean probability from confusion/reliability sufficient statistics."""
    matrix = np.asarray(score["confusion_matrix"], dtype=int)
    n = int(matrix.sum())
    actual, predicted, correct = int(matrix[1].sum()), int(matrix[:, 1].sum()), int(matrix[1, 1])
    return dict(
        actual=actual,
        predicted=predicted,
        true_positive=correct,
        precision=correct / predicted if predicted else 0.0,
        recall=correct / actual if actual else 0.0,
        mean_probability=sum(p["count"] * p["mean_prediction"] for p in score["calibration"]["D"]) / n,
        observed_rate=actual / n,
    )


def recalibrate_draw(probabilities: np.ndarray, bias: float) -> np.ndarray:
    """Shift draw log odds, preserving the home/away odds ratio and the probability simplex."""
    values = np.asarray(probabilities, dtype=float).copy()
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite (n, 3) probabilities")
    if (values < 0).any() or not np.allclose(values.sum(1), 1) or not np.isfinite(bias):
        raise ValueError("Invalid probabilities/bias")
    values[:, 1] *= np.exp(bias)
    return values / values.sum(1, keepdims=True)


def fit_draw_bias(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Fit on the calibration period only; later validation decides whether to retain the experiment."""
    fit = minimize_scalar(
        lambda bias: log_loss(y, recalibrate_draw(probabilities, bias), labels=[0, 1, 2]),
        bounds=(-1.0, 1.0),
        method="bounded",
    )
    if not fit.success:
        raise RuntimeError("Draw calibration optimization failed")
    return float(fit.x)
