"""Frozen season experiments, daily prequential DC, and persisted all-season predictions."""

import hashlib
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import get_settings
from src.config.teams import TeamRegistry
from src.db.models import MatchFeature, Prediction
from src.etl.common import utcnow
from src.features.build import OUTCOMES, json_features, load_data
from src.features.core import VERSION, cached_core
from src.models.artifacts import atomic_json, load_bundle, save_bundle
from src.models.dixon_coles import DixonColes
from src.models.explain import explain_prediction
from src.models.lightgbm_model import train_classifier
from src.models.metrics import calibration_bins, evaluate
from src.models.draws import draw_summary
from src.models.train import validation_blocks

log = logging.getLogger(__name__)
MODEL_NAMES = ("prior", "elo", "dixon_coles", "lightgbm_raw", "lightgbm_calibrated", "ensemble")


def elo_probabilities(x: pd.DataFrame, draw: float) -> np.ndarray:
    """Davidson three-way rating baseline, with draw parameter fitted only on validation."""
    strength = 10 ** ((x.elo_diff.to_numpy() + 65) / 400)
    denominator = 1 + strength + draw * np.sqrt(strength)
    return np.column_stack((strength / denominator, draw * np.sqrt(strength) / denominator, 1 / denominator))


def dc_forecasts(
    matches: pd.DataFrame, queries: pd.DataFrame, decay: float, now: pd.Timestamp | None = None
) -> dict:
    """One fit at UTC midnight per requested day; completed later matches cannot enter earlier fits."""
    root = get_settings().artifact_dir / "daily_dc"
    root.mkdir(parents=True, exist_ok=True)
    requests = queries.copy()
    requests["day"] = requests.kickoff_utc.dt.floor("D")
    if now is not None:
        requests["day"] = requests.day.clip(upper=now.floor("D"))
    output, model = {}, DixonColes(decay=decay)
    for day, group in requests.groupby("day", sort=True):
        history = matches[
            matches.is_finished & (matches.stats_available_at < day) & (matches.kickoff_utc < day)
        ]
        identity = history[
            ["id", "home_team_id", "away_team_id", "fthg", "ftag", "kickoff_utc", "stats_available_at"]
        ]
        signature = hashlib.sha256(
            pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()
        ).hexdigest()[:20]
        path = root / f"{decay}_{day:%Y%m%d}_{signature}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            model.fit(history, day)
            joblib.dump(model, path)
        for row in group.itertuples(index=False):
            output[row.id] = model.predict(row.home_team_id, row.away_team_id)
    return output


def detailed_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Common 1X2 scores plus macro F1, confusion matrix and count-weighted per-class ECE."""
    result = evaluate(y, p)
    result["macro_f1"] = float(f1_score(y, p.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0))
    result["confusion_matrix"] = confusion_matrix(y, p.argmax(1), labels=[0, 1, 2]).tolist()
    result["calibration"] = calibration_bins(y, p)
    result["draw"] = draw_summary(result)
    result["ece"] = float(
        np.mean(
            [
                sum(b["count"] * abs(b["mean_prediction"] - b["observed_frequency"]) for b in points) / len(y)
                for points in result["calibration"].values()
            ]
        )
    )
    return result


def block_intervals(y: np.ndarray, p: np.ndarray, days: pd.Series, repetitions: int = 500) -> dict:
    """Matchday-block bootstrap describes sampling uncertainty; it is not a new train/test split."""
    labels = np.asarray(pd.to_datetime(days, utc=True).dt.strftime("%Y-%m-%d"))
    groups = [np.flatnonzero(labels == day) for day in np.unique(labels)]
    rng, losses, accuracies = np.random.default_rng(42), [], []
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    correct = p.argmax(1) == y
    for _ in range(repetitions):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        losses.append(float(nll[indices].mean()))
        accuracies.append(float(correct[indices].mean()))
    return {
        "method": "matchday block bootstrap, 95% percentile",
        "repetitions": repetitions,
        "log_loss": np.quantile(losses, [0.025, 0.975]).tolist(),
        "accuracy": np.quantile(accuracies, [0.025, 0.975]).tolist(),
    }


def train_season(matches: pd.DataFrame, players: pd.DataFrame, trials: int = 40) -> str:
    """Train 2016/17–2023/24, split 2024/25 into tune/calibrate/blend, never select on 2025/26 or 2026/27."""
    matches = matches.sort_values(["kickoff_utc", "id"]).reset_index(drop=True)
    for year in range(2016, 2025):
        season = f"{year}-{(year + 1) % 100:02d}"
        n = int((matches.season.eq(season) & matches.is_finished).sum())
        if n != 380:
            raise ValueError(f"{season}: expected 380 completed matches, got {n}")
    allowed = matches[matches.season.str[:4].astype(int).between(2016, 2024)]
    end = pd.Timestamp("2025-07-01", tz="UTC")
    players_train = players[players.stats_available_at < end] if not players.empty else players
    x = cached_core(allowed, players_train)
    masks = validation_blocks(allowed, 2024)
    ids = {key: allowed.loc[mask, "id"].tolist() for key, mask in masks.items()}
    y = allowed.set_index("id").ftr.map(OUTCOMES).astype(int)
    features = [
        name
        for name in x
        if x.loc[ids["train"], name].notna().mean() > 0.03 and x.loc[ids["train"], name].nunique() > 1
    ]
    base, calibrated, tuning = train_classifier(
        x.loc[ids["train"], features],
        y.loc[ids["train"]].to_numpy(),
        x.loc[ids["tune"], features],
        y.loc[ids["tune"]].to_numpy(),
        x.loc[ids["calibrate"], features],
        y.loc[ids["calibrate"]].to_numpy(),
        trials=trials,
    )
    tune = allowed[allowed.id.isin(ids["tune"])].sort_values(["kickoff_utc", "id"])
    tune_y = y.loc[tune.id].to_numpy()
    elo_fit = minimize_scalar(
        lambda draw: log_loss(tune_y, elo_probabilities(x.loc[tune.id], draw), labels=[0, 1, 2]),
        bounds=(0.2, 1.5),
        method="bounded",
    )
    dc_trials = []
    for decay in (0.0009, 0.0019, 0.0038):
        forecast = dc_forecasts(allowed, tune, decay)
        p = np.array([forecast[index].probabilities for index in tune.id])
        score = float(log_loss(tune_y, p, labels=[0, 1, 2]))
        dc_trials.append({"decay": decay, "log_loss": score})
        log.info("DC validation decay=%s log_loss=%.5f", decay, score)
    decay = min(dc_trials, key=lambda v: v["log_loss"])["decay"]
    blend = allowed[allowed.id.isin(ids["blend"])].sort_values(["kickoff_utc", "id"])
    forecasts = dc_forecasts(allowed, blend, decay)
    dc = np.array([forecasts[index].probabilities for index in blend.id])
    lgb = calibrated.predict_proba(x.loc[blend.id, features])
    blend_y = y.loc[blend.id].to_numpy()
    prior = (np.bincount(y.loc[ids["train"]], minlength=3) + 1).astype(float)
    prior /= prior.sum()
    # Jointly compare sigmoid/isotonic on the later blend block, not on either untouched test season.
    alternatives = [("sigmoid", calibrated, lgb)]
    isotonic = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic").fit(
        x.loc[ids["calibrate"], features], y.loc[ids["calibrate"]]
    )
    alternatives.append(("isotonic", isotonic, isotonic.predict_proba(x.loc[blend.id, features])))
    selections = []
    for method, estimator, probabilities in alternatives:
        fit = minimize_scalar(
            lambda weight: log_loss(blend_y, weight * dc + (1 - weight) * probabilities, labels=[0, 1, 2]),
            bounds=(0.0, 1.0),
            method="bounded",
        )
        selections.append((float(fit.fun), method, estimator, float(fit.x)))
    _, calibration_method, calibrated, weight = min(selections, key=lambda v: v[0])
    tuning["initial_calibration_method"] = tuning["calibration_method"]
    tuning["calibration_method"] = calibration_method
    lgb = calibrated.predict_proba(x.loc[blend.id, features])
    candidates = {
        "prior": np.tile(prior, (len(blend), 1)),
        "elo": elo_probabilities(x.loc[blend.id], float(elo_fit.x)),
        "dixon_coles": dc,
        "lightgbm_raw": base.predict_proba(x.loc[blend.id, features]),
        "lightgbm_calibrated": lgb,
        "ensemble": weight * dc + (1 - weight) * lgb,
    }
    scores = {name: evaluate(blend_y, value) for name, value in candidates.items()}
    champion = min(scores, key=lambda name: scores[name]["log_loss"])
    version = f"season26-{utcnow():%Y%m%dT%H%M%S%f}"
    background = x.loc[ids["train"], features].iloc[np.linspace(0, len(ids["train"]) - 1, 24, dtype=int)]
    manifest = {
        "version": version,
        "profile": "fpl-season-2026",
        "feature_version": VERSION,
        "created_at": utcnow().isoformat(),
        "selection_completed_before": end.isoformat(),
        "train_seasons": ["2016-17", "2023-24"],
        "validation_season": "2024-25",
        "test_season": "2025-26",
        "deployment_holdout": "2026-27",
        "champion": champion,
        "dc_weight": weight,
        "dc_decay": decay,
        "elo_draw": float(elo_fit.x),
        "calibration_method": calibration_method,
        "features": features,
        "tuning": tuning,
        "dc_trials": dc_trials,
        "validation_metrics": scores,
        "blocks": {
            key: {
                "n": len(value),
                "first": allowed.set_index("id").loc[value, "kickoff_utc"].min().isoformat(),
                "last": allowed.set_index("id").loc[value, "kickoff_utc"].max().isoformat(),
            }
            for key, value in ids.items()
        },
        "source_profile": "Real FPL fixture results and player aggregates; Understat PPDA absent, not imputed",
        "limitations": [
            "Historical availability snapshots unavailable",
            "Rest calendar covers EPL",
            "Distant fixtures preliminary",
            "2026 results never used for hyperparameter selection",
        ],
    }
    bundle = dict(
        base=base,
        calibrated=calibrated,
        features=features,
        background=background,
        feature_version=VERSION,
        dc_weight=weight,
        dc_decay=decay,
        elo_draw=float(elo_fit.x),
        prior=prior,
        champion=champion,
        selection_completed_before=end.isoformat(),
    )
    return save_bundle(bundle, manifest)


def component_probabilities(bundle: dict, x: pd.DataFrame, dc: np.ndarray) -> dict[str, np.ndarray]:
    """All baselines and candidate outputs share identical samples and class ordering."""
    lgb = bundle["calibrated"].predict_proba(x[bundle["features"]])
    return {
        "prior": np.tile(bundle["prior"], (len(x), 1)),
        "elo": elo_probabilities(x, bundle["elo_draw"]),
        "dixon_coles": dc,
        "lightgbm_raw": bundle["base"].predict_proba(x[bundle["features"]]),
        "lightgbm_calibrated": lgb,
        "ensemble": bundle["dc_weight"] * dc + (1 - bundle["dc_weight"]) * lgb,
    }


def eligible_saved_predictions(persisted: pd.DataFrame, query: pd.DataFrame, version: str) -> pd.DataFrame:
    """Require the actual fixture timestamp and a pre-kickoff information cutoff.

    Calculation time remains separate: a valid historical replay is never counted
    as a forecast saved before the match. Invalid newer rows cannot hide a valid
    earlier forecast for the same kickoff.
    """
    saved = persisted[(persisted.model_version == version) & persisted.match_id.isin(query.id)].copy()
    expected = saved.match_id.map(query.set_index("id").kickoff_utc)
    fixture_time = pd.to_datetime(saved.fixture_kickoff_utc, utc=True)
    cutoff = pd.to_datetime(saved.as_of, utc=True)
    saved = saved[fixture_time.eq(expected) & cutoff.lt(expected)].copy()
    saved["published_before_kickoff"] = pd.to_datetime(saved.created_at, utc=True).lt(
        fixture_time.loc[saved.index]
    ) & saved.prediction_kind.isin(["live", "preliminary"])
    return saved.sort_values("created_at").drop_duplicates("match_id", keep="last").set_index("match_id")


def evaluate_season(
    matches: pd.DataFrame,
    players: pd.DataFrame,
    season: str,
    version: str,
    persisted: pd.DataFrame | None = None,
) -> dict:
    """Untouched chronological evaluation with paired baselines, per-round/team errors and uncertainty."""
    bundle, manifest = load_bundle(version)
    query = matches[matches.season.eq(season) & matches.is_finished].sort_values(["kickoff_utc", "id"])
    if query.empty or (query.kickoff_utc <= pd.Timestamp(bundle["selection_completed_before"])).any():
        raise ValueError("Evaluation requires played matches strictly after selection cutoff")
    # Evaluate no future-season match statistics in the current season's feature materialization.
    history = matches[matches.kickoff_utc <= query.kickoff_utc.max()]
    x = cached_core(history, players).loc[query.id]
    forecasts = dc_forecasts(matches, query, bundle["dc_decay"])
    dc = np.array([forecasts[index].probabilities for index in query.id])
    probabilities = component_probabilities(bundle, x, dc)
    stored_count = 0
    prediction_counts = {}
    prospective_ids: set[int] = set()
    goal_estimates = np.array(
        [[forecasts[index].lambda_home, forecasts[index].lambda_away] for index in query.id]
    )
    if persisted is not None and not persisted.empty:
        saved = eligible_saved_predictions(persisted, query, version)
        stored_count = len(saved)
        prediction_counts = {str(k): int(v) for k, v in saved.prediction_kind.value_counts().items()}
        prospective_ids = set(saved.index[saved.published_before_kickoff])
        for position, index in enumerate(query.id):
            if index not in saved.index:
                continue
            row = saved.loc[index]
            for name in MODEL_NAMES:
                value = row.component_probabilities.get(name)
                if value is not None:
                    probabilities[name][position] = value
            probabilities[bundle["champion"]][position] = [row.prob_home, row.prob_draw, row.prob_away]
            goal_estimates[position] = [row.lambda_home, row.lambda_away]
    y = query.ftr.map(OUTCOMES).to_numpy(int)
    chosen = probabilities[bundle["champion"]]
    correct = chosen.argmax(1) == y
    per_round = []
    for week, group in query.groupby("gameweek", dropna=False):
        indices = query.index.get_indexer(group.index)
        per_round.append(
            {"gameweek": None if pd.isna(week) else int(week), **evaluate(y[indices], chosen[indices])}
        )
    per_team = []
    registry = TeamRegistry()
    for team in sorted(set(query.home_team_id) | set(query.away_team_id)):
        indices = np.flatnonzero(((query.home_team_id == team) | (query.away_team_id == team)).to_numpy())
        per_team.append(
            {"team": registry.by_id[int(team)]["canonical_name"], **evaluate(y[indices], chosen[indices])}
        )
    cumulative = [
        {
            "n": i,
            "accuracy": float(correct[:i].mean()),
            "log_loss": float(-np.log(np.clip(chosen[np.arange(i), y[:i]], 1e-15, 1)).mean()),
        }
        for i in range(1, len(y) + 1)
    ]
    baseline_comparison = {name: detailed_metrics(y, value) for name, value in probabilities.items()}
    prospective = query.id.isin(prospective_ids).to_numpy()
    report = {
        "stored_predictions": stored_count,
        "replayed_predictions": len(query) - stored_count,
        "prediction_counts": prediction_counts,
        "prospective": detailed_metrics(y[prospective], chosen[prospective]) if prospective.any() else None,
        "historical": detailed_metrics(y[~prospective], chosen[~prospective])
        if (~prospective).any()
        else None,
        "prospective_n": int(prospective.sum()),
        "historical_n": int((~prospective).sum()),
        "season": season,
        "model_version": version,
        "champion": bundle["champion"],
        "protocol": manifest["blocks"],
        "evaluation_kind": "untouched_test" if season == "2025-26" else "retrospective_prequential_holdout",
        "models": baseline_comparison,
        "selected": baseline_comparison[bundle["champion"]],
        "per_round": per_round,
        "per_team": per_team,
        "cumulative": cumulative,
        "confidence_intervals": block_intervals(y, chosen, query.kickoff_utc),
        "n": len(query),
        "complete_season": len(query) == 380,
        "selection_used_this_season": False,
        "goal_mae": float(np.abs(query[["fthg", "ftag"]].to_numpy(float) - goal_estimates).mean()),
        "market": None,
        "created_at": utcnow().isoformat(),
    }
    root = get_settings().artifact_dir / "evaluations"
    atomic_json(root / f"{version}_{season}.json", report)
    csv = query[
        ["id", "season", "gameweek", "kickoff_utc", "home_team_id", "away_team_id", "fthg", "ftag", "ftr"]
    ].copy()
    csv[["prob_home", "prob_draw", "prob_away"]] = chosen
    csv["predicted_outcome"] = np.array(["H", "D", "A"])[chosen.argmax(1)]
    csv["correct"] = correct
    csv["saved_before_kickoff"] = prospective
    csv.to_csv(root / f"{version}_{season}.csv", index=False)
    return report


def score_season(
    session: Session,
    season: str = "2026-27",
    explain: bool = True,
    match_ids: list[int] | None = None,
    as_of: datetime | None = None,
) -> dict:
    """Precompute every scheduled fixture; historical forecasts are explicitly labelled retrospective."""
    bundle, manifest = load_bundle()
    if bundle["feature_version"] != VERSION:
        raise ValueError("Activate a season-2026 model before scoring the season")
    matches, players, _ = load_data(session)
    query = matches[matches.season.eq(season)].sort_values(["kickoff_utc", "id"])
    if match_ids is not None:
        query = query[query.id.isin(match_ids)]
    if query.empty or (query.kickoff_utc <= pd.Timestamp(bundle["selection_completed_before"])).any():
        raise ValueError("Model selection must precede every requested fixture")
    now = pd.Timestamp(as_of or utcnow())
    x = cached_core(matches, players, now)
    forecasts = dc_forecasts(matches, query, bundle["dc_decay"], now)
    dc = np.array([forecasts[index].probabilities for index in query.id])
    components = component_probabilities(bundle, x.loc[query.id], dc)
    final = components[bundle["champion"]]
    counts = {"retrospective": 0, "live": 0, "preliminary": 0}
    for position, row in enumerate(query.itertuples(index=False)):
        kind = (
            "retrospective"
            if row.kickoff_utc <= now
            else "preliminary"
            if row.kickoff_utc > now + pd.Timedelta(days=14)
            else "live"
        )
        existing = session.scalar(
            select(Prediction)
            .where(Prediction.match_id == row.id, Prediction.model_version == manifest["version"])
            .order_by(Prediction.created_at.desc())
            .limit(1)
        )
        if (
            kind == "retrospective"
            and existing is not None
            and (
                existing.fixture_kickoff_utc is None
                or pd.to_datetime(existing.fixture_kickoff_utc, utc=True)
                == pd.to_datetime(row.kickoff_utc, utc=True)
            )
        ):
            continue  # Preserve a previously saved genuine pre-match forecast.
        as_of = min(now, row.kickoff_utc - pd.Timedelta(microseconds=1)).to_pydatetime()
        goal = forecasts[row.id]
        explanation = (
            explain_prediction(bundle, x.loc[[row.id]], goal.probabilities, int(final[position].argmax()))
            if explain
            else {"factors": [], "scope": "SHAP not computed"}
        )
        explanation["scope"] = (
            "Calibrated LightGBM contribution to the DC/LGBM candidate blend; selected model: "
            + bundle["champion"]
        )
        session.add(
            Prediction(
                match_id=row.id,
                model_version=manifest["version"],
                as_of=as_of,
                created_at=utcnow(),
                prob_home=float(final[position, 0]),
                prob_draw=float(final[position, 1]),
                prob_away=float(final[position, 2]),
                lambda_home=goal.lambda_home,
                lambda_away=goal.lambda_away,
                score_matrix=goal.score_matrix,
                markets=goal.markets,
                matrix_tail_mass=goal.matrix_tail_mass,
                shap_top_factors=explanation,
                prediction_kind=kind,
                fixture_kickoff_utc=row.kickoff_utc,
                component_probabilities={
                    name: value[position].tolist() for name, value in components.items()
                },
            )
        )
        session.merge(
            MatchFeature(
                match_id=row.id,
                feature_version=VERSION,
                features_json=json_features(x.loc[row.id]),
                created_at=utcnow(),
            )
        )
        counts[kind] += 1
        if (position + 1) % 25 == 0:
            session.flush()
            log.info("Scored %d/%d season fixtures", position + 1, len(query))
    return {"season": season, "model_version": manifest["version"], "counts": counts, "total": len(query)}
