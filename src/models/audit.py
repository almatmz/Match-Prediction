"""Read-only calibration audit: rolling validation selects, previously inspected tests diagnose."""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.features.build import OUTCOMES
from src.features.core import cached_core
from src.models.artifacts import atomic_json
from src.models.season import dc_forecasts, detailed_metrics, elo_probabilities

log = logging.getLogger(__name__)
METHODS = ("raw", "sigmoid", "isotonic", "temperature")
BASELINES = ("prior", "elo", "dixon_coles")


@dataclass(frozen=True)
class AuditFold:
    """Calibration, blend fitting and evaluation are three disjoint available-information periods."""

    name: str
    calibrate: tuple[int, ...]
    blend: tuple[int, ...]
    evaluate: tuple[int, ...]
    blend_start: pd.Timestamp
    evaluate_start: pd.Timestamp


def validation_only(matches: pd.DataFrame) -> pd.DataFrame:
    """The selection engine can see 2016/17–2024/25 only, regardless of later DB contents."""
    frame = matches[matches.season.str[:4].astype(int).between(2016, 2024)].copy()
    return frame.sort_values(["kickoff_utc", "id"]).reset_index(drop=True)


def rolling_folds(matches: pd.DataFrame) -> list[AuditFold]:
    """Frozen base is tuned by December 2024; evaluate February–May 2025 month by month.

    Example: February scores use calibration on December and blending on January.
    Later folds expand calibration, reserving the previous month for blend fitting.
    Publication/availability timestamps, not just kickoff dates, restrict fitting rows.
    """
    valid = validation_only(matches)
    valid = valid[valid.season.eq("2024-25") & valid.is_finished]
    result = []
    for month in range(2, 6):
        start = pd.Timestamp(year=2025, month=month, day=1, tz="UTC")
        blend_start = start - pd.DateOffset(months=1)
        end = start + pd.DateOffset(months=1)
        calibration = valid[
            (valid.kickoff_utc >= pd.Timestamp("2024-12-01", tz="UTC"))
            & (valid.kickoff_utc < blend_start)
            & (valid.stats_available_at < blend_start)
        ]
        blend = valid[
            (valid.kickoff_utc >= blend_start)
            & (valid.kickoff_utc < start)
            & (valid.stats_available_at < start)
        ]
        evaluation = valid[(valid.kickoff_utc >= start) & (valid.kickoff_utc < end)]
        for name, block in (("calibrate", calibration), ("blend", blend), ("evaluate", evaluation)):
            if len(block) < 15 or set(block.ftr) != {"H", "D", "A"}:
                raise ValueError(f"Insufficient three-class {name} data for {start:%Y-%m}")
        result.append(
            AuditFold(
                f"{start:%Y-%m}",
                tuple(calibration.id),
                tuple(blend.id),
                tuple(evaluation.id),
                blend_start,
                start,
            )
        )
    return result


def diagnostics(y: np.ndarray, probabilities: np.ndarray) -> dict:
    """Retain unmodified probabilities; clipping occurs only in the definition of finite log loss."""
    p, y = np.asarray(probabilities, dtype=float), np.asarray(y, dtype=int)
    score = detailed_metrics(y, p)
    draw_target = y == 1
    score["draw"]["roc_auc"] = (
        float(roc_auc_score(draw_target, p[:, 1])) if len(np.unique(draw_target)) == 2 else None
    )
    score["draw"]["average_precision"] = (
        float(average_precision_score(draw_target, p[:, 1])) if draw_target.any() else None
    )
    true = p[np.arange(len(y)), y]
    eps = np.finfo(p.dtype).eps
    zero = true == 0
    score.update(
        zero_cells=int((p == 0).sum()),
        zero_for_actual_class=int(zero.sum()),
        below_001_for_actual_class=int((true < 0.001).sum()),
        zero_loss_contribution=float(-np.log(eps) * zero.sum() / len(y)),
        minimum_probability=float(p.min()),
        true_probability_quantiles={
            str(q): float(v)
            for q, v in zip(
                (0, 0.01, 0.05, 0.5, 0.95, 1), np.quantile(true, [0, 0.01, 0.05, 0.5, 0.95, 1]), strict=True
            )
        },
        actual_class_counts=np.bincount(y, minlength=3).tolist(),
        predicted_class_counts=np.bincount(p.argmax(1), minlength=3).tolist(),
        zero_cells_by_class=(p == 0).sum(0).tolist(),
        zero_for_actual_by_class=[int(((y == k) & zero).sum()) for k in range(3)],
    )
    return score


def fit_calibrator(base, x: pd.DataFrame, y: np.ndarray, method: str):
    """Do not refit the classifier. Temperature requires the project's locked sklearn environment."""
    if method not in METHODS:
        raise ValueError("Unknown calibration method")
    if method == "raw":
        return base
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method=method).fit(x, y)
    if list(calibrated.classes_) != [0, 1, 2]:
        raise ValueError("Expected class order H,D,A")
    return calibrated


def fit_blend(y: np.ndarray, dc: np.ndarray, other: np.ndarray) -> float:
    """Fit the DC weight using the previous month, not the month being evaluated."""
    fit = minimize_scalar(
        lambda weight: log_loss(y, weight * dc + (1 - weight) * other, labels=[0, 1, 2]),
        bounds=(0, 1),
        method="bounded",
    )
    if not fit.success:
        raise RuntimeError("Blend optimization failed")
    # Bounded scalar optimization does not evaluate the exact endpoints.
    choices = [(float(fit.fun), float(fit.x))]
    for weight in (0.0, 1.0):
        choices.append((float(log_loss(y, weight * dc + (1 - weight) * other, labels=[0, 1, 2])), weight))
    return min(choices)[1]


def paired_interval(
    y: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    dates: pd.Series,
    repetitions: int = 3000,
) -> dict:
    """Paired matchday-block bootstrap; negative loss differences favour the candidate."""
    labels, inverse = np.unique(pd.to_datetime(dates, utc=True).dt.strftime("%Y-%m-%d"), return_inverse=True)
    eps = np.finfo(float).eps
    diff = -np.log(np.clip(candidate[np.arange(len(y)), y], eps, 1)) + np.log(
        np.clip(baseline[np.arange(len(y)), y], eps, 1)
    )
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(2026).integers(0, len(labels), size=(repetitions, len(labels)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(
        delta_log_loss=float(diff.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        method="paired matchday-block bootstrap",
        repetitions=repetitions,
    )


def dataset_fingerprint(matches: pd.DataFrame, players: pd.DataFrame) -> str:
    """Only selection-era records participate; later revisions cannot silently change this identity."""
    digest = hashlib.sha256()
    for frame in (matches, players):
        keys = (
            ["season", "fixture_id", "player_id"]
            if {"season", "fixture_id", "player_id"} <= set(frame)
            else ["id"]
        )
        frame = frame.sort_values(keys, kind="stable")
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def rolling_validation(
    matches: pd.DataFrame, players: pd.DataFrame, bundle: dict, manifest: dict
) -> tuple[dict, pd.DataFrame]:
    """Compare calibration recipes without reading 2025/26 or 2026/27 labels for selection."""
    allowed = validation_only(matches)
    for year in range(2016, 2025):
        n = int((allowed.season.eq(f"{year}-{(year + 1) % 100:02d}") & allowed.is_finished).sum())
        if n != 380:
            raise ValueError(f"Audit requires 380 completed fixtures for season starting {year}; got {n}")
    if tuple(bundle["base"].classes_) != (0, 1, 2):
        raise ValueError("Frozen classifier class ordering mismatch")
    if (
        manifest.get("train_seasons") != ["2016-17", "2023-24"]
        or manifest.get("validation_season") != "2024-25"
    ):
        raise ValueError("This audit protocol requires the documented season-2026 frozen-base split")
    if pd.Timestamp(manifest["blocks"]["tune"]["last"]) >= pd.Timestamp("2024-12-01", tz="UTC"):
        raise ValueError("Base tuning must finish before calibration can begin")
    players = players[players.stats_available_at < pd.Timestamp("2025-07-01", tz="UTC")].copy()
    before = bundle["base"].booster_.model_to_string()
    x = cached_core(allowed, players)[bundle["features"]]
    valid = allowed[allowed.season.eq("2024-25") & allowed.is_finished].copy()
    lookup = valid.set_index("id")
    y = lookup.ftr.map(OUTCOMES).astype(int)
    log.info("Preparing validation-only DC probabilities for %d fixtures", len(valid))
    forecasts = dc_forecasts(allowed, valid, bundle["dc_decay"])
    dc = pd.DataFrame([forecasts[index].probabilities for index in valid.id], index=valid.id)
    names = (
        list(BASELINES)
        + [f"lightgbm_{method}" for method in METHODS]
        + [f"ensemble_{method}" for method in METHODS]
    )
    accumulated = {name: [] for name in names}
    all_ids, fold_reports, rows = [], [], []
    for fold in rolling_folds(allowed):
        log.info(
            "Fold %s: calibrate=%d blend=%d evaluate=%d",
            fold.name,
            len(fold.calibrate),
            len(fold.blend),
            len(fold.evaluate),
        )
        calibration, blend, evaluation = list(fold.calibrate), list(fold.blend), list(fold.evaluate)
        test_y = y.loc[evaluation].to_numpy()
        dc_test, dc_blend = dc.loc[evaluation].to_numpy(), dc.loc[blend].to_numpy()
        probabilities = dict(
            prior=np.tile(bundle["prior"], (len(evaluation), 1)),
            elo=elo_probabilities(x.loc[evaluation], bundle["elo_draw"]),
            dixon_coles=dc_test,
        )
        weights = {}
        for method in METHODS:
            estimator = fit_calibrator(
                bundle["base"], x.loc[calibration], y.loc[calibration].to_numpy(), method
            )
            p_blend, p_eval = (
                estimator.predict_proba(x.loc[blend]),
                estimator.predict_proba(x.loc[evaluation]),
            )
            weight = fit_blend(y.loc[blend].to_numpy(), dc_blend, p_blend)
            probabilities[f"lightgbm_{method}"] = p_eval
            probabilities[f"ensemble_{method}"] = weight * dc_test + (1 - weight) * p_eval
            weights[method] = weight
        scores = {name: diagnostics(test_y, p) for name, p in probabilities.items()}
        fold_reports.append(
            dict(
                month=fold.name,
                calibration_n=len(calibration),
                blend_n=len(blend),
                evaluation_n=len(evaluation),
                calibration_available_until=lookup.loc[calibration, "stats_available_at"].max().isoformat(),
                blend_start=fold.blend_start.isoformat(),
                blend_available_until=lookup.loc[blend, "stats_available_at"].max().isoformat(),
                evaluate_start=fold.evaluate_start.isoformat(),
                weights=weights,
                models=scores,
            )
        )
        all_ids.extend(evaluation)
        for name, p in probabilities.items():
            accumulated[name].append(p)
            for position, identifier in enumerate(evaluation):
                rows.append(
                    dict(
                        match_id=identifier,
                        kickoff_utc=lookup.loc[identifier, "kickoff_utc"],
                        fold=fold.name,
                        model=name,
                        actual=int(test_y[position]),
                        prob_home=float(p[position, 0]),
                        prob_draw=float(p[position, 1]),
                        prob_away=float(p[position, 2]),
                    )
                )
    if before != bundle["base"].booster_.model_to_string():
        raise RuntimeError("Audit unexpectedly mutated the frozen classifier")
    pooled_p = {name: np.concatenate(parts) for name, parts in accumulated.items()}
    pooled_y, dates = y.loc[all_ids].to_numpy(), lookup.loc[all_ids, "kickoff_utc"]
    pooled = {name: diagnostics(pooled_y, p) for name, p in pooled_p.items()}
    winner = min(pooled, key=lambda name: pooled[name]["log_loss"])
    comparisons = {
        name: {
            baseline: paired_interval(pooled_y, p, pooled_p[baseline], dates)
            for baseline in ("elo", "ensemble_isotonic")
        }
        for name, p in pooled_p.items()
    }
    wins = sum(
        fold["models"][winner]["log_loss"] < fold["models"]["elo"]["log_loss"] for fold in fold_reports
    )
    checks = dict(
        no_zero_true_probabilities=pooled[winner]["zero_for_actual_class"] == 0,
        improvement_over_elo_at_least_005=pooled["elo"]["log_loss"] - pooled[winner]["log_loss"] >= 0.005,
        paired_ci_better_than_elo=comparisons[winner]["elo"]["ci95"][1] < 0,
        paired_ci_better_than_legacy_recipe=comparisons[winner]["ensemble_isotonic"]["ci95"][1] < 0,
        brier_not_worse_than_elo=pooled[winner]["brier_score"] <= pooled["elo"]["brier_score"],
        improves_elo_in_at_least_three_folds=wins >= 3,
    )
    report = dict(
        protocol="rolling-validation-v1",
        validation_season="2024-25",
        n=len(pooled_y),
        base_model_refitted=False,
        test_used_for_selection=False,
        dataset_fingerprint=dataset_fingerprint(allowed, players),
        folds=fold_reports,
        pooled=pooled,
        paired_comparisons=comparisons,
        decision=dict(
            winner=winner,
            checks=checks,
            validation_gate_passed=all(checks.values()),
            active_model_changed=False,
            monthly_wins_over_elo=wins,
            warning="Exploratory validation model selection; intervals are not corrected for multiple comparisons.",
        ),
        limitations=[
            "Four monthly folds from one season; no independent multi-season evidence",
            "2024/25 validation has been inspected previously; these scores are selection evidence, not an unseen test",
            "Legacy recipe is refitted chronologically; original artifact weights are not applied before their selection date",
            "Base parameters remain frozen after November tuning; calibration and blending use disjoint periods",
            "Backfilled publication times and later data revisions cannot reconstruct every historical information set",
        ],
    )
    return report, pd.DataFrame(rows)


def saved_test_diagnostics(session, version: str) -> tuple[dict, pd.DataFrame]:
    """Post-hoc diagnosis of already inspected 2025/26; never passed to the selection engine."""
    from sqlalchemy import select
    from src.db.models import Match, Prediction

    records = session.execute(
        select(
            Match.id,
            Match.ftr,
            Match.kickoff_utc,
            Prediction.component_probabilities,
            Prediction.fixture_kickoff_utc,
            Prediction.created_at,
        )
        .join(Prediction, Prediction.match_id == Match.id)
        .where(Match.season == "2025-26", Match.is_finished.is_(True), Prediction.model_version == version)
        .order_by(Prediction.created_at.desc())
    ).all()
    latest = {}
    for row in records:
        if row.fixture_kickoff_utc is not None and row.fixture_kickoff_utc != row.kickoff_utc:
            continue
        latest.setdefault(row.id, row)
    if len(latest) != 380:
        raise ValueError(f"Expected 380 stored test forecasts, got {len(latest)}")
    records = sorted(latest.values(), key=lambda row: (row.kickoff_utc, row.id))
    y = np.array([OUTCOMES[row.ftr] for row in records])
    models, rows, probabilities = {}, [], {}
    for name in ("prior", "elo", "dixon_coles", "lightgbm_raw", "lightgbm_calibrated", "ensemble"):
        p = np.array([row.component_probabilities[name] for row in records], dtype=float)
        models[name] = diagnostics(y, p)
        probabilities[name] = p
        for position, row in enumerate(records):
            rows.append(
                dict(
                    match_id=row.id,
                    kickoff_utc=row.kickoff_utc,
                    model=name,
                    actual=int(y[position]),
                    prob_home=p[position, 0],
                    prob_draw=p[position, 1],
                    prob_away=p[position, 2],
                    actual_probability=p[position, y[position]],
                )
            )
    dates = pd.Series([row.kickoff_utc for row in records])
    comparisons = dict(
        ensemble_minus_elo=paired_interval(y, probabilities["ensemble"], probabilities["elo"], dates),
        calibrated_minus_raw=paired_interval(
            y, probabilities["lightgbm_calibrated"], probabilities["lightgbm_raw"], dates
        ),
    )
    return dict(
        kind="previously_inspected_test_diagnostics",
        used_for_selection=False,
        models=models,
        paired_comparisons=comparisons,
    ), pd.DataFrame(rows)


def save_selection(path: Path, report: dict, manifest: dict) -> None:
    """Freeze validation decisions on disk before any post-hoc test diagnostics are loaded."""
    atomic_json(path, dict(model_version=manifest["version"], **report))


def versions() -> dict:
    return {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")
    }
