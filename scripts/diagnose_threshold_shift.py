"""Read-only diagnosis of threshold miscalibration under the v2 sandbox.

Reports:
1. P50/P65/P70/P75/P80/P85/P90 of relay_score and gravity_shift over all
   valid IC-report steps in the two v2-sandbox runs.
2. Inversion trigger source (gravity vs relay) and step distribution, including
   the share of premature inversions at step <= 8.
3. "Observed but lost" episodes: GT entity appeared in tool observations but
   the final answer missed it, with inversion context for each case.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from src.eval.metrics_tracker import _answer_scores, _answer_tokens

QUANTILES = (0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _answer_tokens(text or "")]


def _gt_in_observations(gt: str, observations: list[str]) -> bool:
    needle = _tokens(gt)
    if not needle:
        return False
    for obs in observations:
        hay = _tokens(obs)
        if all(token in hay for token in needle):
            return True
    return False


def audit(run: Path) -> dict:
    rows = []
    with (run / "traces.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if "constraint_judgments" not in record:
                continue
            rows.append(record)

    relay_values: list[float] = []
    gravity_values: list[float] = []
    report_steps = 0
    for record in rows:
        if record["run"]["name"] != "ours_splay_dri":
            continue
        for step in record["trace"]["steps"]:
            if step.get("action_type") == "REPORT_UP" and step.get("applied"):
                report_steps += 1
            # Metric annotations are attached to the DRI step that consumed the
            # IC report (often DELEGATE/TOOL_CALL), not to REPORT_UP itself.
            if (score := step.get("relay_score")) is not None:
                relay_values.append(float(score))
            if (shift := step.get("gravity_shift")) is not None:
                gravity_values.append(float(shift))

    reasons: Counter = Counter()
    steps: Counter = Counter()
    premature = 0
    total_inversions = 0
    for record in rows:
        if record["run"]["name"] != "ours_splay_dri":
            continue
        for transition in record["trace"].get("transitions") or []:
            total_inversions += 1
            reasons[transition.get("reason", "unknown")] += 1
            step = int(transition.get("step", 0))
            steps[step] += 1
            if step <= 8:
                premature += 1

    lost = []
    for record in rows:
        if record["run"]["name"] != "ours_splay_dri":
            continue
        trace = record["trace"]
        gt = trace.get("ground_truth") or ""
        observations = [
            step.get("observation") or ""
            for step in trace["steps"]
            if step.get("applied") and step.get("action_type") == "TOOL_CALL"
        ]
        if not _gt_in_observations(gt, observations):
            continue
        answer = trace.get("final_canonical_answer") or trace.get("final_answer") or ""
        exact, f1, containment = _answer_scores(answer, gt)
        if exact >= 1.0:
            continue
        first_transition = (trace.get("transitions") or [{}])[0]
        lost.append({
            "sample_id": record["run"]["sample_id"],
            "gt": gt,
            "answer": answer[:90],
            "strict": round(exact, 3),
            "f1": round(f1, 3),
            "contain": round(containment, 3),
            "inversion_step": first_transition.get("step"),
            "inversion_reason": first_transition.get("reason"),
            "gravity": first_transition.get("gravity_shift"),
            "relay": first_transition.get("relay_score"),
        })

    return {
        "run": run.name,
        "judged_episodes": len(rows),
        "ic_report_steps": report_steps,
        "relay_n": len(relay_values),
        "gravity_n": len(gravity_values),
        "relay_quantiles": {
            f"P{int(q * 100)}": round(_quantile(relay_values, q), 4) for q in QUANTILES
        },
        "gravity_quantiles": {
            f"P{int(q * 100)}": round(_quantile(gravity_values, q), 4) for q in QUANTILES
        },
        "inversions": {
            "total": total_inversions,
            "by_reason": dict(reasons),
            "by_step": dict(sorted(steps.items())),
            "premature_step_le_8": premature,
            "premature_share": round(premature / total_inversions, 4) if total_inversions else 0.0,
        },
        "observed_but_lost": lost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    report = [audit(run) for run in args.runs]
    for block in report:
        print(f"=== {block['run']}  judged={block['judged_episodes']}  IC reports={block['ic_report_steps']}")
        for name, key in (("M_relay", "relay"), ("delta_I", "gravity")):
            quantiles = block[f"{key}_quantiles"]
            print(f"  {name:<10} n={block[f'{key}_n']:<4} " + "  ".join(
                f"{label}={value}" for label, value in quantiles.items()
            ))
        inv = block["inversions"]
        print(
            f"  inversions total={inv['total']}  by_reason={inv['by_reason']}  "
            f"step<=8={inv['premature_step_le_8']} ({inv['premature_share']:.1%})"
        )
        print(f"  step distribution: {inv['by_step']}")
        print(f"  observed-but-lost: {len(block['observed_but_lost'])}")
        for item in block["observed_but_lost"]:
            print(
                f"    {item['sample_id']}  GT={item['gt'][:38]!r}  answer={item['answer'][:50]!r}  "
                f"strict={item['strict']} f1={item['f1']} contain={item['contain']}  "
                f"inv=step{item['inversion_step']}/{item['inversion_reason']} "
                f"relay={round(item['relay'] or 0, 3)} grav={round(item['gravity'] or 0, 2)}"
            )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
