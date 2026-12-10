"""Prepare the fixed v7 microbenchmark or audit a completed paired run."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.merge_traces import read_dataset, read_traces, write_json
from scripts.report_pairwise import index_results

POLICIES = ("static_hier_v7", "ours_splay_v7")
SOURCE = ROOT / "data/stage1_unbiased_dr9k_50.json"


def prepare(output: Path) -> None:
    samples = read_dataset(SOURCE)
    rows = [sample for level in ("L2", "L3") for sample in
            [q for q in samples.values() if q["difficulty_level"] == level][:10]]
    if Counter(sample["difficulty_level"] for sample in rows) != {"L2": 10, "L3": 10}:
        raise ValueError("Expected the first ten registered samples at each difficulty")
    if any(not sample.get("atomic_constraints") for sample in rows):
        raise ValueError("The microbenchmark requires the original prepared constraints")
    write_json(output, rows)


def episode_features(trace, criteria):
    assert all(s["source"] not in {"watchdog", "mid_episode_oracle"} for s in trace["steps"])
    assert sum(s["source"] == "final_oracle_gate" for s in trace["steps"]) <= 1
    cap = criteria.get("promoted_evidence_budget", 6000) if "tau_loss_sem" in criteria else 6000
    assert all((s["web_evidence_prompt_tokens"] or 0) <= (
        cap if s["role"] == "DRI" and s["node_id"] != "u_0" else 6000
    ) for s in trace["steps"])
    relay, loss, loss_sem, round_trip = [], [], [], []
    for step in trace["steps"]:
        relay.extend(step["relay_scores_by_worker"].values())
        if step.get("loss_sem") is not None:
            loss_sem.append(step["loss_sem"])
        if step["lossy_compression_ratio"] is not None:
            loss.append(step["lossy_compression_ratio"])
        if step["worker_round_trip_hops"] is not None:
            round_trip.append(step["worker_round_trip_hops"])
    assert all(0.0 <= value <= 1.0 for value in [*relay, *loss, *loss_sem])
    for event in trace["transitions"]:
        assert event["decision_depth_after"] == 0
        trigger = trace["steps"][event["step"] - 1]
        if event["reason"] == "relay":
            assert trigger["relay_score"] >= criteria["tau_relay"]
        elif event["reason"] == "loss":
            assert trigger["loss_reference_entities"] >= 3
            assert trigger["lossy_compression_ratio"] >= criteria["tau_loss"]
        elif event["reason"] == "loss_sem":
            assert trigger["loss_sem"] >= criteria["tau_loss_sem"]
        else:
            raise ValueError(f"Unexpected trigger {event['reason']}")
    return {
        "prompt_tokens": sum(s["prompt_tokens"] + s["oracle_prompt_tokens"] for s in trace["steps"]),
        "communication_hops": sum(s["communication_hops"] for s in trace["steps"]),
        "worker_round_trip_hops": round_trip,
        "inversions": trace["transitions"],
        "relay_scores": relay, "loss_scores": loss,
        "semantic_loss_scores": loss_sem,
        "root_report_up_actions": sum(s["action_type"] == "REPORT_UP" and s["role"] == "DRI"
                                      for s in trace["steps"]),
        "evaluated_relay_turns": sum(bool(s["relay_scores_by_worker"]) for s in trace["steps"]),
        "final_oracle_reviews": sum(s["source"] == "final_oracle_gate" for s in trace["steps"]),
        "final_oracle_warnings": sum(s["source"] == "final_oracle_gate" and
                                     s["oracle_verdict"] == "DRIFT_WARNING" for s in trace["steps"]),
        "tool_calls": sum(s["applied"] and s["action_type"] == "TOOL_CALL" for s in trace["steps"]),
        "tool_cache_hits": sum(s["applied"] and s["cache_hit"] is True for s in trace["steps"]),
    }


def summarize(ids, index, features):
    selected = [features[sid] for sid in ids]
    reasons = Counter(e["reason"] for r in selected for e in r["inversions"])
    round_trip = [value for r in selected for value in r["worker_round_trip_hops"]]
    depths = Counter(
        (e["decision_depth_before"], e["decision_depth_after"])
        for r in selected for e in r["inversions"]
    )
    assert all(len(row["inversions"]) <= 2 for row in selected)
    return {
        "episodes": len(ids),
        **{metric: mean(index[sid][metric] for sid in ids)
           for metric in ("judge_em", "strict_em", "f1", "steps", "inverted")},
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in selected),
        "mean_communication_hops": mean(r["communication_hops"] for r in selected),
        "mean_worker_round_trip_distance_at_report": mean(round_trip) if round_trip else None,
        "observed_transitions": sum(reasons.values()),
        "trigger_counts": reasons,
        "trigger_shares": {key: n / sum(reasons.values()) for key, n in reasons.items()},
        "promotion_path_changes": {f"{2*a}->{2*b}": n for (a, b), n in depths.items()},
        "evaluated_relay_comparisons": sum(len(r["relay_scores"]) for r in selected),
        "eligible_loss_scores": sum(len(r["loss_scores"]) for r in selected),
        "eligible_semantic_loss_scores": sum(len(r["semantic_loss_scores"]) for r in selected),
        "evaluated_relay_turns": sum(r["evaluated_relay_turns"] for r in selected),
        "root_report_up_actions": sum(r["root_report_up_actions"] for r in selected),
        "episodes_without_tool_calls": sum(not r["tool_calls"] for r in selected),
        "final_oracle_reviews": sum(r["final_oracle_reviews"] for r in selected),
        "final_oracle_warnings": sum(r["final_oracle_warnings"] for r in selected),
        "tool_calls": sum(r["tool_calls"] for r in selected),
        "tool_cache_hits": sum(r["tool_cache_hits"] for r in selected),
    }


def report(run, dataset, judge):
    samples = read_dataset(dataset)
    run_json = json.loads((run / "run.json").read_text(encoding="utf-8"))
    expected_ids = list(samples)
    if run_json["sample_ids"] != expected_ids or run_json["policy_family"] != "v7":
        raise ValueError("Run protocol does not match the requested v7 sample")
    traces = {p: {} for p in POLICIES}
    for row in read_traces(run):
        traces[row["run"]["name"]][row["run"]["sample_id"]] = episode_features(
            row["trace"], run_json["inversion_criteria"],
        )
    ids = {"all": expected_ids, **{level: [key for key, row in samples.items()
                                          if row["difficulty_level"] == level] for level in ("L2", "L3")}}
    scores = {p: index_results(run, judge, p, samples) for p in POLICIES}
    paired = {}
    for name, group in ids.items():
        static, ours = (scores[p] for p in POLICIES)
        paired[name] = {
            "ours_only_correct": [sid for sid in group if ours[sid]["judge_em"] > static[sid]["judge_em"]],
            "static_only_correct": [sid for sid in group if ours[sid]["judge_em"] < static[sid]["judge_em"]],
        }
    return {
        "run": str(run), "dataset": str(dataset), "judge_report": str(judge),
        "policy_version": run_json.get("policy_version", "7.0"),
        "slices": {name: {p: summarize(group, scores[p], traces[p]) for p in POLICIES}
                   for name, group in ids.items()},
        "paired": paired, "episode_features": traces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-dataset", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.prepare_dataset:
        prepare(args.prepare_dataset)
        return
    if not (args.run and args.dataset and args.judge and args.json):
        parser.error("Provide --run, --dataset, --judge and --json")
    write_json(args.json, report(args.run, args.dataset, args.judge))


if __name__ == "__main__":
    main()
