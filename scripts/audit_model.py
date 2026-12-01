"""Run the read-only model audit against existing data and a trusted local artifact."""

import argparse
import hashlib
import json
import importlib.metadata
import logging
from pathlib import Path

import pandas as pd

from src.config import get_settings
from src.db.session import session_factory
from src.etl.common import utcnow
from src.features.build import load_data
from src.models.artifacts import atomic_json, load_bundle
from src.models.audit import rolling_validation, saved_test_diagnostics, save_selection, versions
from src.models.audit_report import plot_audit, render_html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--plots", action="store_true", help="Requires optional matplotlib; no serving dependency"
    )
    parser.add_argument(
        "--no-posthoc", action="store_true", help="Do not read the already inspected test forecasts"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings, stamp = get_settings(), utcnow()
    active = settings.artifact_dir / "active.json"
    before = hashlib.sha256(active.read_bytes()).hexdigest()
    bundle, manifest = load_bundle()
    root = args.output or settings.artifact_dir / "audits" / f"{stamp:%Y%m%dT%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    with session_factory().begin() as session:
        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        matches, players, _ = load_data(session)
    validation, predictions = rolling_validation(matches, players, bundle, manifest)
    # This decision is persisted BEFORE the test-diagnostic reader is called.
    save_selection(root / "selection.json", validation, manifest)
    predictions.to_csv(root / "validation_predictions.csv", index=False)
    report = dict(
        created_at=stamp.isoformat(),
        model_version=manifest["version"],
        versions=versions(),
        model_sha256=manifest["sha256"],
        active_pointer_sha256=before,
        validation=validation,
        original_selection=dict(
            calibration_n=manifest["blocks"]["calibrate"]["n"],
            selection_n=manifest["blocks"]["blend"]["n"],
            calibrator=manifest["calibration_method"],
            tuning_metadata_calibrator=manifest["tuning"].get("calibration_method"),
            dc_weight=manifest["dc_weight"],
            caveat="Original blend weight and calibration method were selected and reported on the same block",
        ),
    )
    posthoc_frame = pd.DataFrame()
    if not args.no_posthoc:
        with session_factory()() as session:
            report["posthoc_test"], posthoc_frame = saved_test_diagnostics(session, manifest["version"])
        posthoc_frame.to_csv(root / "posthoc_predictions.csv", index=False)
    after = hashlib.sha256(active.read_bytes()).hexdigest()
    if after != before:
        raise RuntimeError("Active model changed externally during the audit; rerun against a stable version")
    report["active_pointer_unchanged"] = True
    report["figures"] = plot_audit(report, predictions, posthoc_frame, root) if args.plots else []
    if args.plots:
        report["plotting_version"] = importlib.metadata.version("matplotlib")
    atomic_json(root / "report.json", report)
    render_html(report, root, report["figures"])
    print(
        json.dumps(
            dict(output=str(root), decision=validation["decision"], active_model_changed=False), indent=2
        )
    )


if __name__ == "__main__":
    main()
