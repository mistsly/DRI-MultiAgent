"""Split overlap checks and report-level calibration distributions."""

import hashlib
import json
import unicodedata
from pathlib import Path

import polars as pl


def question_fingerprint(query: str) -> str:
    canonical = " ".join(unicodedata.normalize("NFKC", query).casefold().split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def reject_calibration_overlap(queries: list[str], manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reserved = set(manifest["excluded_from_final_test"])
    overlap = sum(question_fingerprint(query) in reserved for query in queries)
    if overlap:
        raise ValueError(f"Final test includes {overlap} questions reserved for calibration")


def export_distributions(
    steps: pl.DataFrame, directory: Path, *, tau_relay: float, tau_gravity: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    specs = (
        ("relay_score_m", r"$\mathcal{M}_{\mathrm{relay}}$", tau_relay),
        ("gravity_shift_delta_i", r"$\Delta\hat{I}$", tau_gravity),
    )
    stats = {}
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, (field, label, threshold) in zip(axes, specs, strict=True):
        frame = steps.filter(pl.col(field).is_finite())
        if field == "relay_score_m":
            frame = frame.filter(pl.col("mean_token_logprob").is_not_null())
        values = frame[field].to_numpy()
        domain = [0, 1] if field == "relay_score_m" else [0, max(threshold * 1.05, values.max(initial=0))]
        bins = np.linspace(*domain, 21)
        groups = {}
        for policy in ("static_hier", "ours"):
            group = frame.filter(pl.col("policy_name") == policy)
            scores = group[field]
            if scores.len():
                axis.hist(scores.to_numpy(), bins=bins, histtype="step", linewidth=1.6, label=policy)
            groups[policy] = {
                "scored_reports": scores.len(),
                "episodes_with_scores": group["task_id"].n_unique(),
                "at_or_above_threshold": int((scores >= threshold).sum()),
                "threshold_percentile": (
                    float((scores < threshold).mean() * 100) if scores.len() else None
                ),
                "median": scores.median(),
                "p90": scores.quantile(0.9),
            }
        axis.axvline(threshold, color="#b6403a", linestyle="--", label=f"Threshold {threshold:g}")
        axis.set(xlabel=label, ylabel="Scored reports")
        axis.legend(frameon=False)
        stats[field] = {"threshold": threshold, "policies": groups}

    (directory / "calibration_distribution.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    try:
        if any(group["scored_reports"] for item in stats.values() for group in item["policies"].values()):
            figure.savefig(directory / "calibration_histograms.png", dpi=180)
    finally:
        plt.close(figure)
