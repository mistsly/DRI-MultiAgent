"""Read-only diagnosis of the non-inversion subset in a calibration run.

Checks why Ours and Static-Hier differ on questions where Ours never inverted:
whether Oracle intervention leaked in, whether action paths diverged, and how
the three late zero-tool inversions compare.

Usage::

    python scripts/diagnose_non_inversion.py results/20261123T135548Z-_poiv_px
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import polars as pl

from src.eval.metrics_tracker import _answer_scores

DEFAULT_RUN = ROOT / "results" / "20261123T135548Z-_poiv_px"
OURS, STATIC = "ours_splay_dri", "static_hier"


def load(run_dir: Path) -> dict:
    online = {
        (row["sample_id"], row["policy"]): row
        for row in pl.read_csv(run_dir / "episodes.csv").to_dicts()
    }
    episodes = {}
    with (run_dir / "traces.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if "constraint_judgments" not in record:
                continue
            identity = record["run"]
            trace = record["trace"]
            key = (identity["sample_id"], identity["name"])
            canonical = trace.get("final_canonical_answer") or trace.get("final_answer")
            exact, f1, _ = _answer_scores(canonical, trace.get("ground_truth") or "")
            steps = trace["steps"]
            episodes[key] = {
                "sample_id": identity["sample_id"],
                "policy": identity["name"],
                "exact": exact,
                "f1": f1,
                "steps": steps,
                "transitions": trace.get("transitions") or [],
                "prompt_tokens": online.get(key, {}).get("prompt_tokens", 0),
                "answer_chars": len(canonical or ""),
            }
    return episodes


def oracle_activity(steps: list[dict]) -> dict:
    return {
        "consult_oracle": sum(
            1 for step in steps if step["action_type"] == "CONSULT_ORACLE" and step["applied"]
        ),
        "final_oracle_gate": sum(1 for step in steps if step.get("source") == "final_oracle_gate"),
        "oracle_node_actions": sum(
            1 for step in steps if step["role"] == "GLOBAL_ALIGNMENT_ORACLE"
        ),
        "mid_window_18_24_oracle_actions": sum(
            1 for step in steps if 18 <= step["step"] <= 24
            and (step["action_type"] == "CONSULT_ORACLE"
                 or step["role"] == "GLOBAL_ALIGNMENT_ORACLE")
        ),
    }


def action_signature(steps: list[dict]) -> tuple:
    return tuple(step["action_type"] for step in steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?", default=DEFAULT_RUN)
    args = parser.parse_args()
    episodes = load(args.run_directory.resolve())
    non_inversion = sorted({
        sid for (sid, policy), episode in episodes.items()
        if policy == OURS and not episode["transitions"]
    })
    pairs = [sid for sid in non_inversion if (sid, STATIC) in episodes]
    ours_only = [
        sid for sid in pairs
        if episodes[(sid, OURS)]["exact"] >= 1.0 and episodes[(sid, STATIC)]["exact"] < 1.0
    ]
    static_only = [
        sid for sid in pairs
        if episodes[(sid, STATIC)]["exact"] >= 1.0 and episodes[(sid, OURS)]["exact"] < 1.0
    ]
    activities = [
        oracle_activity(episodes[(sid, OURS)]["steps"]) for sid in pairs
    ]
    identical = [
        sid for sid in pairs
        if action_signature(episodes[(sid, OURS)]["steps"])
        == action_signature(episodes[(sid, STATIC)]["steps"])
    ]
    late = []
    all_ids = sorted({sid for sid, _ in episodes})
    for target in ("6355", "7963", "8302"):
        matched = [sid for sid in all_ids if sid.endswith("-" + target)]
        if not matched:
            continue
        sample_id = matched[0]
        episode = episodes.get((sample_id, OURS))
        if episode is None:
            continue
        late.append({
            "sample_id": sample_id,
            "inversion_steps": [t["step"] for t in episode["transitions"]],
            "new_dri_ids": [t["new_dri_id"] for t in episode["transitions"]],
            "ours_exact": episode["exact"],
            "static_exact": episodes.get((sample_id, STATIC), {}).get("exact"),
            "last_step_source": episode["steps"][-1].get("source", "agent"),
        })
    report = {
        "run_directory": str(args.run_directory.resolve()),
        "non_inversion_ours_count": len(non_inversion),
        "paired_count": len(pairs),
        "ours_only_correct": ours_only,
        "static_only_correct": static_only,
        "ours_oracle_activity": {
            "episodes_with_any_oracle_action": sum(any(activity.values()) for activity in activities),
            "totals": {
                key: sum(activity[key] for activity in activities)
                for key in activities[0]
            } if activities else {},
        },
        "identical_action_sequence_pairs": len(identical),
        "identical_action_sequence_share": (
            round(len(identical) / len(pairs), 4) if pairs else None
        ),
        "divergent_action_sequence_samples": [sid for sid in pairs if sid not in set(identical)][:20],
        "avg_steps": {
            OURS: round(statistics.mean([len(episodes[(sid, OURS)]["steps"]) for sid in pairs]), 2),
            STATIC: round(statistics.mean([len(episodes[(sid, STATIC)]["steps"]) for sid in pairs]), 2),
        } if pairs else {},
        "avg_prompt_tokens": {
            OURS: round(statistics.mean([episodes[(sid, OURS)]["prompt_tokens"] for sid in pairs]), 1),
            STATIC: round(statistics.mean([episodes[(sid, STATIC)]["prompt_tokens"] for sid in pairs]), 1),
        } if pairs else {},
        "late_zero_tool_inversions": late,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
