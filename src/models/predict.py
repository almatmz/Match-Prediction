"""Serving uses the same point-in-time feature builder and daily DC refit policy."""

import hashlib
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db.models import MatchFeature, Prediction
from src.etl.common import SourceUnavailableError, utcnow
from src.features.build import FEATURE_VERSION, build_features, json_features, load_data
from src.models.artifacts import load_bundle
from src.models.dixon_coles import DixonColes
from src.models.explain import explain_prediction


def forecast(
    session: Session, match_id: int, as_of: datetime | None = None, explain: bool = True
) -> Prediction:
    """Persist a future fixture forecast; no placeholder model or market probabilities."""
    captured = as_of or utcnow()
    cutoff = pd.Timestamp(captured)
    if cutoff.tzinfo is None:
        raise ValueError("as_of must be timezone aware")
    matches, players, availability = load_data(session)
    if match_id not in set(matches.id):
        raise LookupError("Match does not exist")
    match = matches.set_index("id").loc[match_id]
    if match.is_finished or match.kickoff_utc <= cutoff:
        raise ValueError("Prediction endpoint accepts only future unplayed fixtures")
    bundle, manifest = load_bundle()
    if pd.Timestamp(bundle["selection_completed_before"]) >= cutoff:
        raise ValueError("Active model has been selected after prediction time")
    if bundle["feature_version"] == "pit-fpl-v2":
        from src.models.season import score_season
        from sqlalchemy import select

        score_season(session, str(match.season), explain, match_ids=[match_id], as_of=captured)
        session.flush()
        return session.scalar(
            select(Prediction)
            .where(Prediction.match_id == match_id, Prediction.model_version == manifest["version"])
            .order_by(Prediction.created_at.desc())
            .limit(1)
        )
    if bundle["feature_version"] != FEATURE_VERSION:
        raise RuntimeError("Model/serving feature versions differ; retrain")
    if not manifest.get("allow_incomplete", False):
        played = matches[matches.is_finished & (matches.stats_available_at < cutoff)]
        for team in (match.home_team_id, match.away_team_id):
            recent = (
                played[(played.home_team_id == team) | (played.away_team_id == team)]
                .sort_values("kickoff_utc")
                .tail(5)
            )
            if (
                not recent.empty
                and recent[["home_xg", "away_xg", "home_ppda", "away_ppda"]].notna().all(axis=1).mean() < 0.8
            ):
                raise SourceUnavailableError(
                    "Recent xG/PPDA coverage is incomplete. Refresh Understat or import a verified archive before generating a full-data forecast."
                )
    x = build_features(matches, players, availability, as_of=captured, query_ids=[match_id])
    day = cutoff.floor("D")
    history = matches[matches.is_finished & (matches.stats_available_at < day)].sort_values("id")
    fingerprint = hashlib.sha256(
        history[["id", "kickoff_utc", "stats_available_at", "fthg", "ftag"]]
        .to_json(date_format="iso")
        .encode()
    ).hexdigest()[:16]
    root = get_settings().artifact_dir / "dc_cache"
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"{manifest['version']}_{day:%Y%m%d}_{fingerprint}.joblib"
    with FileLock(str(cache) + ".lock"):
        if cache.exists():
            dc_model = joblib.load(cache)
        else:
            dc_model = DixonColes(decay=bundle["dc_decay"]).fit(matches, day)
            joblib.dump(dc_model, cache)
    dc = dc_model.predict(int(match.home_team_id), int(match.away_team_id))
    classifier = bundle["calibrated"].predict_proba(x[bundle["features"]])[0]
    probabilities = (
        bundle["dc_weight"] * np.asarray(dc.probabilities) + (1 - bundle["dc_weight"]) * classifier
    )
    explanation = (
        explain_prediction(bundle, x, dc.probabilities, int(probabilities.argmax()))
        if explain
        else {"factors": [], "scope": "Explanations explicitly disabled"}
    )
    session.merge(
        MatchFeature(
            match_id=match_id,
            feature_version=FEATURE_VERSION,
            features_json=json_features(x.loc[match_id]),
            created_at=utcnow(),
        )
    )
    prediction = Prediction(
        match_id=match_id,
        model_version=manifest["version"],
        prob_home=float(probabilities[0]),
        prob_draw=float(probabilities[1]),
        prob_away=float(probabilities[2]),
        lambda_home=dc.lambda_home,
        lambda_away=dc.lambda_away,
        score_matrix=dc.score_matrix,
        matrix_tail_mass=dc.matrix_tail_mass,
        markets=dc.markets,
        shap_top_factors=explanation,
        as_of=captured,
        created_at=utcnow(),
    )
    session.add(prediction)
    session.flush()
    return prediction
