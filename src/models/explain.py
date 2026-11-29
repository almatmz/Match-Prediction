"""Tree SHAP in raw-score units and calibrated probability SHAP without unit confusion."""

import numpy as np
import pandas as pd
import shap


def explain_prediction(bundle: dict, x: pd.DataFrame, dc_probabilities: list[float], outcome: int) -> dict:
    """Explain LGBM's contribution to the blend with the DC forecast held constant.

    TreeExplainer for multiclass LightGBM produces raw logits. A separate
    permutation SHAP pass through calibration supplies probability-point
    contributions. These units must never be silently interchanged.
    """
    features = bundle["features"]
    x = x[features]
    raw = shap.TreeExplainer(bundle["base"])(x).values
    if isinstance(raw, list):
        raw = np.stack(raw, axis=-1)
    raw = np.asarray(raw)
    if raw.shape != (1, len(features), 3):
        raise RuntimeError(f"Unsupported TreeExplainer shape: {raw.shape}")
    background = bundle["background"][features]

    def probability(values: np.ndarray) -> np.ndarray:
        return bundle["calibrated"].predict_proba(pd.DataFrame(values, columns=features))

    explainer = shap.PermutationExplainer(
        probability, shap.maskers.Independent(background, max_samples=24), seed=42
    )
    explanation = explainer(x, max_evals=4 * (2 * len(features) + 1), silent=True)
    weight = 1 - bundle["dc_weight"]
    values = explanation.values[0, :, outcome] * weight
    top = np.argsort(np.abs(values))[::-1][:6]
    factors = [
        {
            "feature": features[i],
            "value": float(x.iloc[0, i]) if pd.notna(x.iloc[0, i]) else None,
            "probability_contribution": float(values[i]),
            "tree_raw_contribution": float(raw[0, i, outcome]),
        }
        for i in top
    ]
    baseline = bundle["dc_weight"] * dc_probabilities[outcome] + weight * float(
        explanation.base_values[0, outcome]
    )
    target = bundle["dc_weight"] * dc_probabilities[outcome] + weight * float(
        bundle["calibrated"].predict_proba(x)[0, outcome]
    )
    return {
        "outcome": ("H", "D", "A")[outcome],
        "scope": "Calibrated LightGBM component; Dixon-Coles held constant",
        "method": "Permutation SHAP in probability space + TreeExplainer raw logits",
        "baseline_probability": baseline,
        "predicted_probability": target,
        "factors": factors,
        "other_factors_contribution": float(values.sum() - values[top].sum()),
        "additivity_residual": float(target - baseline - values.sum()),
    }
