"""soccerdata Understat adapter, validated against its actual wide match schema."""

import hashlib
import json
import os
from uuid import uuid4

import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import get_settings
from src.config.teams import TeamRegistry
from src.etl.common import SourceUnavailableError, download, optional_number, require_columns, utcnow


def normalize(frame: pd.DataFrame, registry: TeamRegistry) -> list[dict]:
    """Understat has home_xg/home_np_xg/home_ppda, not a raw 'ppda' object here."""
    data = frame.reset_index()
    require_columns(
        data,
        {"season_id", "date", "home_team", "away_team", "home_xg", "away_xg", "home_ppda", "away_ppda"},
        "soccerdata.Understat",
    )
    result = []
    for _, row in data.iterrows():
        values = {
            "season_start": int(row["season_id"]),
            "date": pd.Timestamp(row["date"]).date(),
            "home_team_id": registry.resolve(str(row["home_team"])),
            "away_team_id": registry.resolve(str(row["away_team"])),
        }
        for side in ("home", "away"):
            for db, source in [
                ("xg", "xg"),
                ("npxg", "np_xg"),
                ("ppda", "ppda"),
                ("deep", "deep_completions"),
            ]:
                values[f"{side}_{db}"] = optional_number(row.get(f"{side}_{source}"))
        result.append(values)
    return result


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(max=20),
    retry=retry_if_exception_type(requests.RequestException),
    reraise=True,
)
def fetch(start: int, registry: TeamRegistry) -> list[dict]:
    """Understat EPL starts at 2014/15; do not silently drop a failed season."""
    settings = get_settings()
    # The source can return HTTP 200 with a maintenance HTML page. Avoid an opaque
    # JSONDecodeError (and avoid persisting invalid HTML in soccerdata's JSON cache).
    probe, _ = download(
        "https://understat.com/getStatData",
        "understat_probe",
        "raw",
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    try:
        payload = json.loads(probe)
    except (ValueError, UnicodeDecodeError) as exc:
        maintenance = b"We will come back soon" in probe
        message = (
            "Understat maintenance: We will come back soon"
            if maintenance
            else "Understat returned non-JSON instead of its statistics API"
        )
        raise SourceUnavailableError(
            message + "; xG/PPDA were not replaced. Retry later or import a verified soccerdata export."
        ) from exc
    if "stat" not in payload:
        raise SourceUnavailableError("Understat getStatData schema is unavailable; expected 'stat'")
    os.environ.setdefault("SOCCERDATA_DIR", str((settings.data_dir / "soccerdata").resolve()))
    import soccerdata as sd

    frame = sd.Understat(
        leagues="ENG-Premier League",
        seasons=f"{start}/{start + 1}",
        data_dir=settings.data_dir / "soccerdata",
    ).read_team_match_stats()
    root = settings.data_dir / "raw" / "understat"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{start}_{uuid4().hex[:10]}.csv"
    frame.to_csv(path)
    path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "recorded_at": utcnow().isoformat(),
                "season": start,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "adapter": "soccerdata.Understat.read_team_match_stats",
            }
        ),
        encoding="utf-8",
    )
    return normalize(frame, registry)
