"""Recompute goal-drift metrics with the v5.3 answer-anchored definition.

Old definition trusted the LLM judge's ``final_satisfied`` alone, producing the
inverted ranking (flat_swarm/wo_oracle showing lower drift than Ours despite much
lower accuracy). The corrected definition anchors on whether the final answer
actually hits the target entity (verified_em >= 1.0):

* ``final_goal_drift_rate`` = 0 if the target was hit (including Oracle-driven
  recovery), else the judge's constraint-violation ratio;
* ``goal_drift_rate`` = fraction of constraints that were either not pursued
  late or ended unsatisfied with a missed target;
* ``late_goal_drift_rate`` = unchanged (late direction loss only).

Read-only: prints a comparison table; no run directory is modified.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

POLICIES = (
    "ours_splay_dri", "static_hier", "single_react", "flat_swarm",
    "meta_router", "wo_quant_metric", "wo_oracle",
)


def load_verified(paths: list[Path]) -> dict[tuple[str, str], float]:
    result = {}
    for path in paths:
        if not path.is_file():
            continue
        for detail in json.loads(path.read_text(encoding="utf-8"))["details"]:
            result[(detail["sample_id"], detail["policy"])] = detail["judge"]
    return result


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Calibration run directories")
    parser.add_argument(
        "--judge-reports", nargs="+", type=Path,
        default=[
            Path("results/v52_llm_judge_report.json"),
            Path("results/stage1_llm_judge_report.json"),
        ],
    )
    args = parser.parse_args()

    verified = load_verified(args.judge_reports)
    per_policy = defaultdict(lambda: defaultdict(list))
    for run in args.runs:
        with (run / "traces.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "constraint_judgments" not in record:
                    continue
                sample_id = record["run"]["sample_id"]
                policy = record["run"]["name"]
                judgments = record["constraint_judgments"]
                if not judgments:
                    continue
                constraints = len(judgments)
                late_assessed = sum(j.get("late_aligned") is not None for j in judgments)
                hit = verified.get((sample_id, policy), 0.0) >= 1.0
                late_false = sum(j.get("late_aligned") is False for j in judgments)
                final_false = sum(not j.get("final_satisfied", False) for j in judgments)
                old_drift = mean([
                    float(
                        j.get("late_aligned") is False
                        or not j.get("final_satisfied", False)
                    )
                    for j in judgments
                ])
                old_final = final_false / constraints
                new_final = 0.0 if hit else old_final
                new_drift = mean([
                    float(
                        j.get("late_aligned") is False
                        or (not hit and not j.get("final_satisfied", False))
                    )
                    for j in judgments
                ])
                new_late = late_false / late_assessed if late_assessed else 0.0
                row = per_policy[policy]
                row["old_drift"].append(old_drift)
                row["old_final"].append(old_final)
                row["new_drift"].append(new_drift)
                row["new_final"].append(new_final)
                row["new_late"].append(new_late)
                row["verified"].append(verified.get((sample_id, policy), 0.0))

    print(
        f"{'policy':<18}{'Verified':>9}{'oldDrift':>10}{'newDrift':>10}"
        f"{'oldFinal':>10}{'newFinal':>10}{'lateDrift':>10}"
    )
    for policy in POLICIES:
        if policy not in per_policy:
            continue
        row = per_policy[policy]
        print(
            f"{policy:<18}{mean(row['verified']):>9.3f}{mean(row['old_drift']):>10.3f}"
            f"{mean(row['new_drift']):>10.3f}{mean(row['old_final']):>10.3f}"
            f"{mean(row['new_final']):>10.3f}{mean(row['new_late']):>10.3f}"
        )


if __name__ == "__main__":
    main()
