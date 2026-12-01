"""Audit split barriers, zero-probability diagnostics, and frozen calibration contracts."""

import numpy as np
import pandas as pd
import pytest
from datetime import timedelta
from lightgbm import LGBMClassifier
from pandas.testing import assert_frame_equal

from src.models.audit import (
    dataset_fingerprint,
    diagnostics,
    fit_blend,
    fit_calibrator,
    paired_interval,
    rolling_folds,
    validation_only,
)


def audit_history():
    rows = []
    for month in range(12, 18):
        year, actual_month = (2024, month) if month == 12 else (2025, month - 12)
        for day in range(1, 21):
            kickoff = pd.Timestamp(year=year, month=actual_month, day=day, hour=12, tz="UTC")
            rows.append(
                dict(
                    id=len(rows) + 1,
                    season="2024-25",
                    kickoff_utc=kickoff,
                    stats_available_at=kickoff.to_pydatetime() + timedelta(hours=3),
                    ftr=("H", "D", "A")[day % 3],
                    is_finished=True,
                )
            )
    return pd.DataFrame(rows)


def test_audit_fits_before_blending_and_blends_before_evaluation():
    frame = audit_history()
    late = frame.iloc[[0]].copy()
    late["id"] = 999
    late["kickoff_utc"] = pd.Timestamp("2024-12-31T23:00Z")
    late["stats_available_at"] = pd.Timestamp("2025-01-02T02:00Z")
    frame = pd.concat([frame, late], ignore_index=True)
    by_id = frame.set_index("id")
    folds = rolling_folds(frame)
    assert len(folds) == 4 and 999 not in folds[0].calibrate
    for fold in folds:
        assert not (set(fold.calibrate) & set(fold.blend))
        assert not (set(fold.evaluate) & (set(fold.calibrate) | set(fold.blend)))
        assert by_id.loc[list(fold.calibrate)].stats_available_at.max() < fold.blend_start
        assert by_id.loc[list(fold.blend)].stats_available_at.max() < fold.evaluate_start


def test_future_test_outcomes_cannot_change_audit_selection_inputs():
    history = audit_history()
    future = history.iloc[:25].assign(
        season="2025-26",
        id=lambda x: x.id + 1000,
        kickoff_utc=pd.Timestamp("2026-03-01T12:00Z"),
        stats_available_at=pd.Timestamp("2026-03-01T15:00Z"),
    )
    combined = pd.concat([history, future], ignore_index=True)
    before = validation_only(combined)
    combined.loc[combined.season.eq("2025-26"), "ftr"] = "D"
    assert_frame_equal(before, validation_only(combined))
    assert rolling_folds(combined) == rolling_folds(history)


def test_zero_actual_probability_is_reported_without_modifying_predictions():
    p = np.array([[0.0, 0.4, 0.6], [0.2, 0.2, 0.6]])
    original = p.copy()
    report = diagnostics(np.array([0, 2]), p)
    assert report["zero_for_actual_class"] == report["zero_cells"] == 1
    assert report["zero_loss_contribution"] > 10
    assert np.isfinite(report["log_loss"])
    assert np.array_equal(p, original)


def test_audit_fingerprint_is_invariant_to_database_row_order():
    matches = audit_history()
    players = pd.DataFrame(
        dict(season=["2024-25"] * 3, fixture_id=[1, 2, 3], player_id=[7, 8, 9], xg=[0.1, 0.2, 0.3])
    )
    assert dataset_fingerprint(matches, players) == dataset_fingerprint(
        matches.sample(frac=1, random_state=4), players.sample(frac=1, random_state=7)
    )


@pytest.mark.parametrize("method", ["raw", "sigmoid", "isotonic", "temperature"])
def test_audit_calibration_preserves_base_and_class_order(method):
    rng = np.random.default_rng(14)
    x = pd.DataFrame(rng.normal(size=(240, 4)))
    y = np.tile([0, 1, 2], 80)
    base = LGBMClassifier(n_estimators=10, n_jobs=1, verbosity=-1).fit(x.iloc[:120], y[:120])
    before = base.booster_.model_to_string()
    calibrated = fit_calibrator(base, x.iloc[120:210], y[120:210], method)
    p = calibrated.predict_proba(x.iloc[210:])
    assert base.booster_.model_to_string() == before
    assert list(calibrated.classes_) == [0, 1, 2]
    assert p.shape == (30, 3) and np.allclose(p.sum(1), 1)
    if method == "temperature":
        assert np.array_equal(p.argmax(1), base.predict_proba(x.iloc[210:]).argmax(1))


def test_blend_optimizer_and_paired_loss_difference_have_correct_direction():
    y = np.tile([0, 1, 2], 12)
    good = np.full((36, 3), 0.1)
    good[np.arange(36), y] = 0.8
    baseline = np.full((36, 3), 1 / 3)
    assert fit_blend(y, good, baseline) > 0.99
    dates = pd.Series(pd.date_range("2025-02-01", periods=36, freq="h", tz="UTC"))
    comparison = paired_interval(y, good, baseline, dates, repetitions=100)
    assert comparison["ci95"][1] < 0
    identical = paired_interval(y, good, good, dates, repetitions=100)
    assert identical["ci95"] == [0.0, 0.0]
