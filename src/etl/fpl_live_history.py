"""Bounded official FPL element-history refresh when the GitHub mirror lags."""

import json
import logging
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.models import Match, PlayerGWStat
from src.db.session import session_factory
from src.etl.common import download
from src.etl.fpl import fetch_live, normalize_history
from src.etl.pipeline import advisory_lock, seed_teams, upsert

log = logging.getLogger(__name__)


def refresh_player_history(force: bool = False, session: Session | None = None) -> dict:
    """At most three HTTP requests in flight; retain immutable raw captures and exact fixture joins."""
    with session_factory().begin() if session is None else nullcontext(session) as session:
        advisory_lock(session)
        registry = seed_teams(session)
        fixtures, _, bootstrap = fetch_live(registry)
        season = fixtures[0]["season"]
        latest = session.scalar(
            select(func.max(PlayerGWStat.kickoff_utc)).where(PlayerGWStat.season == season)
        )
        last_match = max((row["kickoff_utc"] for row in fixtures if row["is_finished"]), default=None)
        if not force and latest is not None and last_match is not None and latest >= last_match:
            return {"season": season, "cached": True}
        matches = [
            {c.name: getattr(row, c.name) for c in Match.__table__.columns}
            for row in session.scalars(select(Match).where(Match.season == season))
        ]
        teams = {int(team["id"]): registry.resolve(team["name"]) for team in bootstrap["teams"]}
        positions = {
            int(p["id"]): int(p["element_type"])
            for p in bootstrap["elements"]
            if p["element_type"] in [1, 2, 3, 4]
        }
        players = [p for p in bootstrap["elements"] if p["element_type"] in [1, 2, 3, 4] and p["minutes"] > 0]

        def fetch(player):
            payload, captured = download(
                f"https://fantasy.premierleague.com/api/element-summary/{player['id']}/",
                "fpl_element_history",
            )
            history = json.loads(payload).get("history")
            if history is None:
                raise ValueError("FPL element-summary missing history")
            if not history:
                return []
            frame = pd.DataFrame(history).assign(element=int(player["id"]))
            return normalize_history(frame, positions, teams, matches, season, captured)

        total = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, records in enumerate(pool.map(fetch, players), start=1):
                upsert(session, PlayerGWStat, records, ["season", "player_id", "fixture_id"])
                total += len(records)
                if i % 50 == 0:
                    log.info("Official FPL player history %d/%d", i, len(players))
        return {
            "season": season,
            "players": len(players),
            "player_fixtures": total,
            "source": "official FPL element-summary",
        }
