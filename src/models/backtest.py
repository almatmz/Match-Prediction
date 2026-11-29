"""Frozen LightGBM+calibrator with a predeclared daily-refit Dixon-Coles backtest."""

import hashlib

import pandas as pd

from src.config import get_settings
from src.etl.quality import data_quality
from src.features.build import OUTCOMES, build_features
from src.models.artifacts import atomic_json, load_bundle
from src.models.metrics import calibration_bins, evaluate, no_margin
from src.models.train import walkforward_dc


def backtest(matches: pd.DataFrame, players: pd.DataFrame, availability: pd.DataFrame, version: str) -> dict:
    """Evaluate 2024/25–2025/26 once per frozen candidate; expose missing coverage."""
    bundle, manifest = load_bundle(version)
    if manifest["profile"] != "benchmark":
        raise ValueError(
            "The fixed 2024..2025 holdout requires a benchmark artifact; a live artifact has seen that period"
        )
    quality = data_quality(matches, players, 2025)
    if not quality["passed"] and not manifest.get("allow_incomplete", False):
        raise ValueError("Test source coverage failed: " + "; ".join(quality["failures"]))
    tests = matches[matches.season.isin(["2024-25", "2025-26"]) & matches.is_finished].sort_values(
        ["kickoff_utc", "id"]
    )
    if set(tests.season) != {"2024-25", "2025-26"}:
        raise ValueError("Both final test seasons must be present")
    if (tests.kickoff_utc <= pd.Timestamp(bundle["selection_completed_before"])).any():
        raise ValueError("Model selection overlaps test")
    x = build_features(matches, players, availability, query_ids=tests.id.tolist())
    ids = tests.id.tolist()
    y = tests.ftr.map(OUTCOMES).to_numpy(int)
    dc, forecasts = walkforward_dc(matches, tests, bundle["dc_decay"])
    raw = bundle["base"].predict_proba(x.loc[ids, bundle["features"]])
    lgb = bundle["calibrated"].predict_proba(x.loc[ids, bundle["features"]])
    final = bundle["dc_weight"] * dc + (1 - bundle["dc_weight"]) * lgb
    # Source explicitly warns its Pinnacle feed is stale from 2025-07-23 onward.
    reliable = tests.odds_source.eq("pinnacle_closing") & (
        tests.kickoff_utc < pd.Timestamp("2025-07-23", tz="UTC")
    )
    reliable &= tests[["odds_home", "odds_draw", "odds_away"]].notna().all(axis=1)
    mask = reliable.to_numpy()
    market = None
    if mask.any():
        odds = tests.loc[reliable, ["odds_home", "odds_draw", "odds_away"]].to_numpy(float)
        market = {
            "pinnacle_no_margin": evaluate(y[mask], no_margin(odds)),
            "ensemble_same_matches": evaluate(y[mask], final[mask]),
            "coverage": int(mask.sum()),
            "excluded_missing_or_unreliable": int((~mask).sum()),
            "policy": "Exclude Pinnacle from 2025-07-23 per publisher feed warning",
        }
    report = {
        "data_quality": quality,
        "incomplete_data_experiment": manifest.get("allow_incomplete", False),
        "model_version": version,
        "protocol": "Train 2014-15..2022-23; validation 2023-24 in three chronological blocks; test 2024-25..2025-26",
        "mode": "prequential daily DC refit; frozen LGBM, calibration and blend weight",
        "data_sha256": hashlib.sha256(matches.to_json(date_format="iso").encode()).hexdigest(),
        "models": {
            "dixon_coles": evaluate(y, dc),
            "lightgbm_raw": evaluate(y, raw),
            "lightgbm_calibrated": evaluate(y, lgb),
            "ensemble": evaluate(y, final),
        },
        "per_season": {
            season: evaluate(y[tests.season.to_numpy() == season], final[tests.season.to_numpy() == season])
            for season in sorted(tests.season.unique())
        },
        "expected_matches": 760,
        "complete_test": len(tests) == 760,
        "market": market,
        "calibration": calibration_bins(y, final),
        "targets": {"log_loss_max": 0.96, "brier_max": 0.58, "accuracy_reference": [0.53, 0.56]},
        "targets_are_guarantees": False,
    }
    root = get_settings().artifact_dir / "backtests"
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / f"{version}.json", report)
    predictions = tests[["id", "season", "kickoff_utc", "ftr"]].copy()
    predictions[["prob_home", "prob_draw", "prob_away"]] = final
    predictions[["dc_home", "dc_draw", "dc_away"]] = dc
    predictions["lambda_home"] = [f.lambda_home for f in forecasts]
    predictions["lambda_away"] = [f.lambda_away for f in forecasts]
    predictions.to_csv(root / f"{version}.csv", index=False)
    return report
