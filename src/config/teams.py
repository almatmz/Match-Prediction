"""Exact cross-provider team mapping; unknown names fail instead of fuzzy joins."""

import json
from datetime import date
from importlib.resources import files
from typing import Any


class TeamRegistry:
    """Resolve aliases and stadium locations with effective-date intervals."""

    def __init__(self) -> None:
        payload = json.loads(files("src.config").joinpath("team_mapping.json").read_text(encoding="utf-8"))
        self.teams: list[dict[str, Any]] = payload["teams"]
        self.by_id = {t["id"]: t for t in self.teams}
        self.by_code = {t["fpl_code"]: t for t in self.teams}
        self.aliases: dict[str, dict] = {}
        for team in self.teams:
            for name in [team["canonical_name"], team["fd_name"], team["understat_name"], *team["aliases"]]:
                key = name.casefold().strip()
                if key in self.aliases and self.aliases[key]["id"] != team["id"]:
                    raise ValueError(f"Ambiguous team alias: {name}")
                self.aliases[key] = team

    def resolve(self, name: str) -> int:
        """Return stable internal id, never a season-dependent FPL team id."""
        try:
            return self.aliases[name.casefold().strip()]["id"]
        except KeyError as exc:
            raise ValueError(f"Unknown club {name!r}; update team_mapping.json explicitly") from exc

    def stadium(self, team_id: int, on_date: date) -> tuple[float, float]:
        """Return approximate stadium coordinates valid on match date."""
        team = self.by_id[team_id]
        for stadium in team.get("stadium_history", []):
            if date.fromisoformat(stadium["from"]) <= on_date < date.fromisoformat(stadium["until"]):
                return stadium["latitude"], stadium["longitude"]
        return team["latitude"], team["longitude"]
