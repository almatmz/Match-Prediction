"""Opt-in live source contract smoke test, no database writes or fake data."""

import json
from pathlib import Path

from src.config.teams import TeamRegistry
from src.etl import football_data, fpl, understat
from src.etl.common import utcnow


def main() -> None:
    """Fetch historical and current schemas; keep actual failures in the report."""
    registry = TeamRegistry()
    result = {"checked_at": utcnow().isoformat(), "sources": {}}
    for name, operation in {
        "football_data_2014": lambda: len(football_data.fetch(2014, registry)),
        "understat_2014": lambda: len(understat.fetch(2014, registry)),
        "fpl_history_2016": lambda: len(
            fpl.fetch_history(2016, registry, football_data.fetch(2016, registry))
        ),
        "fpl_live": lambda: [len(part) for part in fpl.fetch_live(registry)[:2]],
    }.items():
        try:
            rows = operation()
            result["sources"][name] = {"status": "passed", "normalized_rows": rows}
            print(f"{name}: passed {rows}", flush=True)
        except Exception as exc:
            result["sources"][name] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "message": str(exc)[:500],
            }
            print(f"{name}: failed {type(exc).__name__}: {exc}", flush=True)
    target = Path("docs/validation")
    target.mkdir(parents=True, exist_ok=True)
    (target / "source_contracts.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if any(source["status"] != "passed" for source in result["sources"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
