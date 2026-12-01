"""Standalone audit tables and optional scientific figures, independent of serving code."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


def plot_audit(report: dict, validation: pd.DataFrame, posthoc: pd.DataFrame, root: Path) -> list[str]:
    """Use Matplotlib for exportable figures; this optional dependency is not needed by the API."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.facecolor": "#fafbfe",
        }
    )
    scores = report["validation"]["pooled"]
    names = sorted(scores, key=lambda name: scores[name]["log_loss"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.barh(names[::-1], [scores[name]["log_loss"] for name in names[::-1]], color="#2563eb")
    ax.set_xlabel("Multiclass Log Loss (lower is better)")
    ax.set_title("Rolling validation: February–May 2025; no test-set model selection")
    fig.tight_layout()
    files = ["validation_logloss.png"]
    fig.savefig(root / files[-1], dpi=170, bbox_inches="tight")
    plt.close(fig)

    winner = report["validation"]["decision"]["winner"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for k, label in enumerate(("H", "D", "A")):
        ax = axes[k]
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
        for name, color in (("elo", "#0d9488"), (winner, "#2563eb")):
            bins = scores[name]["calibration"][label]
            ax.plot(
                [b["mean_prediction"] for b in bins],
                [b["observed_frequency"] for b in bins],
                "o-",
                color=color,
                label=name,
            )
        ax.set(title=f"Outcome {label}", xlabel="Mean predicted probability", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Observed frequency")
    axes[-1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Rolling-validation calibration; bins are noisy on small samples", fontsize=11)
    fig.tight_layout()
    files.append("validation_reliability.png")
    fig.savefig(root / files[-1], dpi=170, bbox_inches="tight")
    plt.close(fig)

    if not posthoc.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for name, color in (("lightgbm_raw", "#2563eb"), ("lightgbm_calibrated", "#d97706")):
            values = posthoc.loc[posthoc.model.eq(name), "actual_probability"].to_numpy()
            axes[0].hist(values, bins=np.linspace(0, 1, 21), alpha=0.55, label=name, color=color)
        axes[0].set(
            xlabel="Probability assigned to the actual outcome",
            ylabel="Matches",
            title="Previously inspected 2025/26: probability tails",
        )
        axes[0].legend(fontsize=8)
        post = report["posthoc_test"]["models"]
        labels = ["lightgbm_raw", "lightgbm_calibrated", "ensemble"]
        axes[1].bar(
            labels,
            [post[name]["zero_for_actual_class"] for name in labels],
            color=["#2563eb", "#d97706", "#0d9488"],
        )
        axes[1].tick_params(axis="x", labelrotation=15)
        axes[1].set(ylabel="Matches", title="Exact zero for an outcome that actually happened")
        fig.tight_layout()
        files.append("posthoc_zero_probabilities.png")
        fig.savefig(root / files[-1], dpi=170, bbox_inches="tight")
        plt.close(fig)
    return files


def render_html(report: dict, root: Path, figures: list[str]) -> None:
    """Self-contained text tables; chart files are relative local assets."""
    validation = report["validation"]
    decision = validation["decision"]

    def table(scores: dict) -> str:
        rows = []
        for name, score in sorted(scores.items(), key=lambda item: item[1]["log_loss"]):
            rows.append(
                f"<tr><td>{escape(name)}</td><td>{score['n']}</td><td>{score['log_loss']:.5f}</td>"
                f"<td>{score['brier_score']:.5f}</td><td>{score['accuracy']:.1%}</td>"
                f"<td>{score['zero_for_actual_class']}</td><td>{score['draw']['predicted']}</td></tr>"
            )
        return (
            "<div class='scroll'><table><thead><tr><th>Model</th><th>N</th><th>Log Loss</th>"
            "<th>Brier</th><th>Accuracy</th><th>Zero on actual outcome</th><th>Draw argmax</th></tr>"
            "</thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        )

    blocks = "".join(
        f"<tr><td>{escape(fold['month'])}</td><td>{fold['calibration_n']}</td>"
        f"<td>{fold['blend_n']}</td><td>{fold['evaluation_n']}</td></tr>"
        for fold in validation["folds"]
    )
    checks = "".join(
        f"<li>{escape(key)}: <strong>{'PASS' if value else 'FAIL'}</strong></li>"
        for key, value in decision["checks"].items()
    )
    images = "".join(
        f"<figure><img src='{escape(name)}' alt='{escape(name.replace('_', ' '))}'></figure>"
        for name in figures
    )
    posthoc = report.get("posthoc_test")
    post_section = ""
    if posthoc:
        post_section = (
            "<h2>Previously inspected 2025/26: diagnosis only</h2>"
            "<p>These results were loaded after the validation decision was saved. "
            "They did not select a calibration method or an ensemble weight.</p>" + table(posthoc["models"])
        )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PitchPulse ML audit</title><style>
body{{font:16px/1.6 system-ui,sans-serif;color:#172b4d;background:#f4f6fa;margin:0}}main{{max-width:1120px;margin:0 auto;padding:36px 24px}}
section{{padding:26px;background:white;border:1px solid #dfe6ef;border-radius:12px;margin:20px 0}}h1{{margin:0;font-size:32px}}h2{{font-size:22px}}
p,li{{color:#53647d}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #e3e9f2;text-align:left;white-space:nowrap}}
th{{background:#f4f7fc}}figure{{margin:26px 0}}img{{max-width:100%;height:auto}}code{{overflow-wrap:anywhere}}.decision{{padding:18px;background:#edf3ff;border-radius:8px}}
</style><main><h1>PitchPulse ML audit</h1><p>{escape(report["created_at"])} · {escape(report["model_version"])}</p>
<section><h2>Decision</h2><div class="decision">Validation winner: <strong>{escape(decision["winner"])}</strong>.<br>
Validation gate: <strong>{"PASSED" if decision["validation_gate_passed"] else "NOT PASSED"}</strong>. Active model unchanged.</div>
<p>{escape(decision["warning"])} A new prospective period is needed before claiming independent improvement.</p><ul>{checks}</ul></section>
<section><h2>Rolling validation: 2024/25 only</h2><p>The base classifier and its November-selected hyperparameters remain frozen.
Calibration expands from December, ensemble fitting uses the following month, and evaluation uses a later disjoint month.
Every fitting label must have been available before the next period begins.</p>
<table><thead><tr><th>Evaluation month</th><th>Calibration</th><th>Blend fitting</th><th>Evaluation</th></tr></thead><tbody>{blocks}</tbody></table>
{table(validation["pooled"])}</section><section>{post_section}</section><section><h2>Figures</h2>{images or "<p>Run with --plots to generate Matplotlib figures.</p>"}</section>
<section><h2>Reproducibility</h2><p>Validation data fingerprint: <code>{escape(validation["dataset_fingerprint"])}</code></p>
<p>Class order: H / D / A. No promotion, retraining of the frozen base, forecast overwrite, or test-based parameter selection was performed.</p>
<p>Artifacts: selection.json, report.json, validation_predictions.csv, posthoc_predictions.csv. Dependency versions and source snapshot hashes are in report.json.</p></section></main></html>"""
    (root / "report.html").write_text(page, encoding="utf-8")
