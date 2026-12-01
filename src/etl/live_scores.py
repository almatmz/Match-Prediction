"""Lightweight observed scoreboard polling, independent of expensive ETL/model updates."""

import json
import logging
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.models import FixtureLiveState, Match
from src.db.session import session_factory
from src.etl.common import SourceSchemaError, current_season, download, season_name, utcnow
from src.etl.pipeline import PipelineBusyError, advisory_lock, upsert
from src.fixtures import as_utc

log = logging.getLogger(__name__)
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"


def normalize_scores(payload: list[dict], captured: datetime) -> dict[int, dict]:
    """Validate real FPL fields; never infer kickoff or a running clock from wall time."""
    required = {"id", "started", "finished", "finished_provisional", "kickoff_time"}
    rows = {}
    for fixture in payload:
        if not required <= fixture.keys():
            raise SourceSchemaError("FPL scoreboard schema changed")
        if any(type(fixture[name]) is not bool for name in ("started", "finished", "finished_provisional")):
            raise SourceSchemaError("Invalid FPL scoreboard status")
        if fixture["kickoff_time"] is None:
            continue
        kickoff = datetime.fromisoformat(fixture["kickoff_time"].replace("Z", "+00:00"))
        home, away = fixture.get("team_h_score"), fixture.get("team_a_score")
        for value in (home, away, fixture.get("minutes")):
            if value is not None and (type(value) is not int or value < 0):
                raise SourceSchemaError("Invalid FPL scoreboard number")
        if fixture["finished"] and (home is None or away is None):
            raise SourceSchemaError("Finished FPL fixture lacks score")
        rows[int(fixture["id"])] = dict(
            fixture_kickoff_utc=kickoff,
            started=bool(fixture["started"]),
            finished=bool(fixture["finished"]),
            finished_provisional=bool(fixture["finished_provisional"]),
            home_score=home,
            away_score=away,
            elapsed_minutes=fixture.get("minutes") if fixture["started"] else None,
            observed_at=captured,
        )
    return rows


def refresh_scores(session: Session) -> int:
    """Store observations and reconcile explicitly confirmed finals in one transaction.

    A provisional/full-time observation remains separate from training results.
    Saved pre-match predictions are never updated by scoreboard polling.
    """
    payload, captured = download(FIXTURES_URL, "fpl_scoreboard")
    states = normalize_scores(json.loads(payload), captured)
    records = []
    for game in session.scalars(
        select(Match).where(Match.season == season_name(current_season()), Match.fpl_fixture_id.is_not(None))
    ):
        state = states.get(game.fpl_fixture_id)
        if state is None:
            continue
        records.append(dict(match_id=game.id, **state))
        if not game.is_finished and as_utc(game.kickoff_utc) != as_utc(state["fixture_kickoff_utc"]):
            game.kickoff_utc = state["fixture_kickoff_utc"]
            game.stats_available_at = game.kickoff_utc + timedelta(hours=3)
        if state["finished"] and as_utc(game.kickoff_utc) == as_utc(state["fixture_kickoff_utc"]):
            home, away = state["home_score"], state["away_score"]
            game.fthg, game.ftag = home, away
            game.ftr = "H" if home > away else "A" if away > home else "D"
            game.is_finished = True
    upsert(session, FixtureLiveState, records, ["match_id"])
    return len(records)


def score_poll_due(session: Session, now: datetime) -> bool:
    """Keep checking missed finals after downtime, with a slower off-match cadence."""
    season = season_name(current_season(now))
    observed = session.scalar(
        select(func.max(FixtureLiveState.observed_at)).join(Match).where(Match.season == season)
    )
    if observed is None:
        return True
    recent = session.scalar(
        select(Match.id)
        .where(
            Match.season == season,
            Match.is_finished.is_(False),
            Match.kickoff_utc > now - timedelta(hours=6),
            Match.kickoff_utc < now + timedelta(minutes=20),
        )
        .limit(1)
    )
    pending = session.scalar(
        select(Match.id)
        .where(
            Match.season == season,
            Match.is_finished.is_(False),
            Match.fpl_fixture_id.is_not(None),
            Match.kickoff_utc < now,
        )
        .limit(1)
    )
    interval = timedelta(minutes=1 if recent is not None else 15 if pending is not None else 60)
    return as_utc(now) - as_utc(observed) >= interval


def scheduled_scores() -> None:
    """Poll live games each minute; catch up pending finals even days after kickoff."""
    try:
        with session_factory().begin() as session:
            if not score_poll_due(session, utcnow()):
                return
            # Share the ETL lock: a slow full refresh must not overwrite a newer final.
            advisory_lock(session)
            count = refresh_scores(session)
            log.info("FPL scoreboard updated: %d fixtures", count)
    except PipelineBusyError:
        log.info("Scoreboard deferred while the data pipeline is running; retrying next minute")
    except Exception:
        # Keep the last observed snapshot; API explicitly reports staleness.
        log.exception("Scoreboard refresh failed; previous observation retained")
