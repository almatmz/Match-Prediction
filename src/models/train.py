"""Chronological training protocol with disjoint tuning/calibration/blend blocks."""

import importlib.metadata
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from src.config import get_settings
from src.etl.quality import data_quality
from src.features.build import FEATURE_VERSION, OUTCOMES, build_features
from src.models.artifacts import save_bundle
from src.models.dixon_coles import DixonColes
from src.models.lightgbm_model import train_classifier
from src.models.metrics import evaluate

log = logging.getLogger(__name__)


def validation_blocks(matches: pd.DataFrame, validation_start: int = 2023) -> dict[str, pd.Series]:
    """No random split. All blocks are disjoint calendar intervals within one season."""
    start_year = matches.season.str[:4].astype(int)
    stamp = matches.kickoff_utc
    return {
        "train": (start_year >= 2014) & (start_year < validation_start) & matches.is_finished,
        "tune": (start_year == validation_start)
        & (stamp < pd.Timestamp(f"{validation_start}-12-01", tz="UTC"))
        & matches.is_finished,
        "calibrate": (start_year == validation_start)
        & (stamp >= pd.Timestamp(f"{validation_start}-12-01", tz="UTC"))
        & (stamp < pd.Timestamp(f"{validation_start + 1}-03-01", tz="UTC"))
        & matches.is_finished,
        "blend": (start_year == validation_start)
        & (stamp >= pd.Timestamp(f"{validation_start + 1}-03-01", tz="UTC"))
        & matches.is_finished,
    }


def walkforward_dc(
    matches: pd.DataFrame, queries: pd.DataFrame, decay: float = 0.0019
) -> tuple[np.ndarray, list]:
    """Refit once per UTC date, only on results available before that day's first kickoff.

    This operationally reproducible daily refit schedule is also used in serving.
    Matches later on that day share the same fit; no within-day future updates.
    """
    queries = queries.sort_values(["kickoff_utc", "id"])
    forecasts: dict[int, object] = {}
    for day, group in queries.groupby(queries.kickoff_utc.dt.floor("D"), sort=True):
        model = DixonColes(decay=decay).fit(matches, day)
        for row in group.itertuples(index=False):
            forecasts[row.id] = model.predict(row.home_team_id, row.away_team_id)
    ordered = [forecasts[index] for index in queries.id]
    return np.asarray([f.probabilities for f in ordered]), ordered


def train(
    matches: pd.DataFrame,
    players: pd.DataFrame,
    availability: pd.DataFrame,
    trials: int = 40,
    calibration: str = "sigmoid",
    profile: str = "benchmark",
    allow_incomplete: bool = False,
) -> str:
    """Benchmark is fixed to 2014..2022 / 2023; live profile is explicitly separate."""
    settings = get_settings()
    matches = matches.copy().sort_values(["kickoff_utc", "id"]).reset_index(drop=True)
    if profile == "benchmark":
        val_start = 2023
    elif profile == "live":
        now = datetime.now(timezone.utc)
        val_start = now.year - (1 if now.month >= 7 else 2)
    else:
        raise ValueError("Unknown profile")
    quality = data_quality(matches, players, val_start)
    if not quality["passed"] and not allow_incomplete:
        raise ValueError(
            "Training source coverage failed: "
            + "; ".join(quality["failures"])
            + ". Load missing sources; --allow-incomplete explicitly records an incomplete-data experiment."
        )
    blocks = validation_blocks(matches, val_start)
    for name, mask in blocks.items():
        if int(mask.sum()) < 40:
            raise ValueError(
                f"Insufficient {name} block: {int(mask.sum())}; ingest the full protocol seasons"
            )
    # Never even construct future test features while choosing the model or hyperparameters.
    allowed = matches[matches.season.str[:4].astype(int) <= val_start]
    x = build_features(allowed, players, availability)
    targets = matches.set_index("id").ftr.map(OUTCOMES)
    ids = {name: matches.loc[mask, "id"].tolist() for name, mask in blocks.items()}
    # Features with no observations in TRAIN cannot learn an injury effect; keep them out of the estimator.
    features = [name for name in x if x.loc[ids["train"], name].notna().any()]
    base, calibrated, tuning = train_classifier(
        x.loc[ids["train"], features],
        targets.loc[ids["train"]].to_numpy(int),
        x.loc[ids["tune"], features],
        targets.loc[ids["tune"]].to_numpy(int),
        x.loc[ids["calibrate"], features],
        targets.loc[ids["calibrate"]].to_numpy(int),
        trials=trials,
        method=calibration,
        seed=settings.random_seed,
    )
    blend_matches = matches[matches.id.isin(ids["blend"])].sort_values(["kickoff_utc", "id"])
    dc_probs, _ = walkforward_dc(allowed, blend_matches)
    blend_ids = blend_matches.id.tolist()
    lgb_probs = calibrated.predict_proba(x.loc[blend_ids, features])
    y_blend = targets.loc[blend_ids].to_numpy(int)
    fit = minimize_scalar(
        lambda weight: log_loss(y_blend, weight * dc_probs + (1 - weight) * lgb_probs, labels=[0, 1, 2]),
        bounds=(0, 1),
        method="bounded",
    )
    if not fit.success:
        raise RuntimeError("Ensemble weight optimization failed")
    weight = float(fit.x)
    end = pd.Timestamp(f"{val_start + 1}-07-01", tz="UTC")
    version = f"{profile}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}"
    background_ids = np.linspace(0, len(ids["train"]) - 1, 24, dtype=int)
    background = x.loc[np.asarray(ids["train"])[background_ids], features]
    manifest = {
        "version": version,
        "profile": profile,
        "feature_version": FEATURE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_completed_before": end.isoformat(),
        "train_seasons": ["2014-15", f"{val_start - 1}-{val_start % 100:02d}"],
        "validation_season": f"{val_start}-{(val_start + 1) % 100:02d}",
        "blocks": {
            name: {
                "n": len(values),
                "first": matches.set_index("id").loc[values, "kickoff_utc"].min().isoformat(),
                "last": matches.set_index("id").loc[values, "kickoff_utc"].max().isoformat(),
            }
            for name, values in ids.items()
        },
        "features": features,
        "excluded_all_missing_train": [name for name in x if name not in features],
        "dc_weight": weight,
        "dc_refit_schedule": "UTC midnight daily; no test-time hyperparameter changes",
        "dc_decay": 0.0019,
        "data_quality": quality,
        "allow_incomplete": allow_incomplete,
        "tuning": tuning,
        "blend_selection_metrics": evaluate(y_blend, weight * dc_probs + (1 - weight) * lgb_probs),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "pandas", "scikit-learn", "lightgbm", "shap", "soccerdata"]
        },
    }
    bundle = {
        "base": base,
        "calibrated": calibrated,
        "features": features,
        "background": background,
        "dc_weight": weight,
        "dc_decay": 0.0019,
        "feature_version": FEATURE_VERSION,
        "selection_completed_before": end.isoformat(),
    }
    log.info("Trained %s, DC weight %.3f, %d features", version, weight, len(features))
    return save_bundle(bundle, manifest)
