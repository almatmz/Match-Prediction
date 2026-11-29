"""Probability support, calibration freezing, metrics and explainability contracts."""

import numpy as np
import pandas as pd
import pytest

from src.models.dixon_coles import DixonColes
from src.models.lightgbm_model import train_classifier
from src.models.metrics import evaluate, no_margin
from src.models.train import validation_blocks


def test_dc_probabilities_and_tail(matches):
    cutoff = matches.stats_available_at.max() + pd.Timedelta(days=1)
    model = DixonColes().fit(matches, cutoff)
    forecast = model.predict(1, 2)
    assert model.optimizer["success"]
    assert model.attack.sum() == pytest.approx(0, abs=1e-10)
    matrix = np.asarray(forecast.score_matrix)
    assert matrix.shape == (6, 6)
    assert (matrix >= 0).all()
    assert matrix.sum() + forecast.matrix_tail_mass == pytest.approx(1)
    assert sum(forecast.probabilities) == pytest.approx(1)
    assert forecast.markets["over_2_5"] + forecast.markets["under_2_5"] == pytest.approx(1)
    assert forecast.markets["btts_yes"] + forecast.markets["btts_no"] == pytest.approx(1)


def test_dc_fit_filters_future_results(matches):
    cutoff = matches.kickoff_utc.iloc[40]
    first = DixonColes().fit(matches, cutoff)
    modified = matches.copy()
    modified.loc[modified.kickoff_utc >= cutoff, "fthg"] = 200
    second = DixonColes().fit(modified, cutoff)
    assert first.predict(1, 2).probabilities == pytest.approx(second.predict(1, 2).probabilities)


def test_dc_unseen_team_prior_is_valid(matches):
    model = DixonColes().fit(matches, matches.stats_available_at.max() + pd.Timedelta(days=1))
    result = model.predict(35, 1)
    assert sum(result.probabilities) == pytest.approx(1)


def test_metrics_brier_scale_and_no_margin():
    y = np.array([0, 1, 2])
    assert evaluate(y, np.eye(3))["brier_score"] == 0
    assert evaluate(y, np.roll(np.eye(3), 1, axis=1))["brier_score"] == 2
    assert np.allclose(no_margin(np.array([[2, 3, 4]])).sum(axis=1), 1)
    with pytest.raises(ValueError):
        no_margin(np.array([[2, np.nan, 4]]))


def test_validation_blocks_are_disjoint_and_test_is_untouched():
    frame = pd.DataFrame(
        {
            "season": ["2022-23", "2023-24", "2023-24", "2023-24", "2024-25", "2025-26"],
            "kickoff_utc": pd.to_datetime(
                ["2023-05-01", "2023-08-12", "2024-01-01", "2024-04-01", "2024-08-12", "2025-08-12"], utc=True
            ),
            "is_finished": True,
        }
    )
    blocks = validation_blocks(frame)
    assert sum(mask.astype(int) for mask in blocks.values()).max() == 1
    assert not any(mask.iloc[4:].any() for mask in blocks.values())


@pytest.fixture(scope="module")
def classifier():
    rng = np.random.default_rng(12)
    x = pd.DataFrame(rng.normal(size=(360, 6)), columns=[f"f{i}" for i in range(6)])
    y = np.tile(np.arange(3), 120)
    base, calibrated, _ = train_classifier(
        x.iloc[:200], y[:200], x.iloc[200:280], y[200:280], x.iloc[280:], y[280:], trials=1
    )
    return x, base, calibrated


def test_calibration_does_not_refit_base_classifier(classifier):
    x, base, calibrated = classifier
    assert np.array_equal(base.classes_, calibrated.classes_)
    before = base.booster_.model_to_string()
    probabilities = calibrated.predict_proba(x.iloc[:5])
    assert before == base.booster_.model_to_string()
    assert probabilities.shape == (5, 3)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert calibrated.calibrated_classifiers_[0].estimator.estimator is base


def test_probability_shap_adds_to_final_probability(classifier):
    from src.models.explain import explain_prediction

    x, base, calibrated = classifier
    bundle = dict(base=base, calibrated=calibrated, background=x.iloc[:12], features=list(x), dc_weight=0.4)
    result = explain_prediction(bundle, x.iloc[[0]], [0.4, 0.3, 0.3], 0)
    assert len(result["factors"]) == 6
    total = (
        result["baseline_probability"]
        + sum(f["probability_contribution"] for f in result["factors"])
        + result["other_factors_contribution"]
    )
    assert total == pytest.approx(result["predicted_probability"], abs=1e-7)
    assert abs(result["additivity_residual"]) < 1e-7
