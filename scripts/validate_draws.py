"""Reproduce the draw audit without tuning against either test season or changing the active model."""

import logging

import numpy as np
import pandas as pd

from src.config import get_settings
from src.db.session import session_factory
from src.features.build import OUTCOMES, load_data
from src.features.core import cached_core
from src.models.artifacts import atomic_json, load_bundle
from src.models.draws import fit_draw_bias, recalibrate_draw
from src.models.season import component_probabilities, dc_forecasts, detailed_metrics
from src.models.train import validation_blocks


def main() -> None:
    """Fit in December–February 2024/25; compare in March–May of the same validation season."""
    bundle, manifest = load_bundle()
    with session_factory()() as session:
        matches, players, _ = load_data(session)
    allowed = matches[matches.season.str[:4].astype(int).between(2016, 2024)]
    allowed = allowed.sort_values(["kickoff_utc", "id"]).reset_index(drop=True)
    players = players[players.stats_available_at < pd.Timestamp("2025-07-01", tz="UTC")]
    x = cached_core(allowed, players)
    blocks = validation_blocks(allowed, 2024)
    probabilities, labels = {}, {}
    for key in ("calibrate", "blend"):
        query = allowed[blocks[key]].sort_values(["kickoff_utc", "id"])
        forecasts = dc_forecasts(allowed, query, bundle["dc_decay"])
        dc = np.array([forecasts[index].probabilities for index in query.id])
        probabilities[key] = component_probabilities(bundle, x.loc[query.id], dc)[bundle["champion"]]
        labels[key] = query.ftr.map(OUTCOMES).to_numpy(int)
    bias = fit_draw_bias(labels["calibrate"], probabilities["calibrate"])
    baseline = detailed_metrics(labels["blend"], probabilities["blend"])
    candidate = detailed_metrics(labels["blend"], recalibrate_draw(probabilities["blend"], bias))
    report = dict(
        model_version=manifest["version"], fit_block="2024/25 December-February",
        selection_block="2024/25 March-May", test_used_for_selection=False,
        draw_logit_bias=bias, baseline=baseline, candidate=candidate,
        accepted=candidate["log_loss"] < baseline["log_loss"] and candidate["brier_score"] <= baseline["brier_score"],
        active_model_changed=False,
    )
    path = get_settings().artifact_dir / "diagnostics" / f"{manifest['version']}_draw_validation.json"
    atomic_json(path, report)
    print(f"Saved {path}; accepted={report['accepted']}; active model unchanged")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
