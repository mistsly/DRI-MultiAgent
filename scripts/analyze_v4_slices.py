"""Read-only stratified attribution slices for one Stage 0 calibration run.

No network, no LLM calls, no writes into the run directory (except the optional
--json report). Scoring is aligned with the v5.2 unified ruler:

* offline strict (primary): ``_answer_scores(final_canonical_answer or final_answer,
  ground_truth)`` -- reported as ``offline_*`` (canonical) columns
* raw payload (auxiliary): ``_answer_scores(final_answer, ground_truth)`` -- reported
  as ``raw_payload_*``, diagnostic only
* online: the ``exact_match`` / ``token_f1`` / ``containment_match`` columns written
  by ``MetricsTracker.assess`` (also canonical)

Slices:
  A  questions where Ours actually inverted (transitions > 0)
  B  episodes with at least one IC report
  C  episodes with zero IC reports (single-agent-like path)
  D  per-inversion behaviour of the promoted DRI

Usage::

    python scripts/analyze_v4_slices.py results/20261121T113552Z-kfkg_uxi
    python scripts/analyze_v4_slices.py RUN --json report.json
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import polars as pl

from src.eval.metrics_tracker import _answer_scores, _normalized_answer

POLICIES = ("ours_splay_dri", "static_hier")
OFFLINE = ("offline_exact", "offline_f1", "offline_contain")
RAW = ("raw_payload_exact", "raw_payload_f1", "raw_payload_contain")
ONLINE = ("online_exact", "online_f1")
DEFAULT_RUN = ROOT / "results" / "20261121T113552Z-kfkg_uxi"


def _mean(values):
    return round(statistics.mean(values), 4) if values else None


def load_episodes(run_dir: Path) -> dict:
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
            key = (identity["sample_id"], identity["name"])
            trace = record["trace"]
            steps = trace["steps"]
            truth = trace.get("ground_truth") or ""
            canonical = trace.get("final_canonical_answer") or trace.get("final_answer")
            exact, f1, contain = _answer_scores(canonical, truth)
            raw_exact, raw_f1, raw_contain = _answer_scores(trace.get("final_answer"), truth)
            row = online.get(key, {})
            episodes[key] = {
                "sample_id": identity["sample_id"],
                "policy": identity["name"],
                "final_answer": trace.get("final_answer"),
                "canonical_answer": canonical,
                "steps": len(steps),
                "offline_exact": exact,
                "offline_f1": f1,
                "offline_contain": contain,
                "raw_payload_exact": raw_exact,
                "raw_payload_f1": raw_f1,
                "raw_payload_contain": raw_contain,
                "online_exact": row.get("exact_match"),
                "online_f1": row.get("token_f1"),
                "online_contain": row.get("containment_match"),
                "webpage_captures": row.get("webpage_captures") or 0,
                "ic_reports": sum(
                    1 for step in steps
                    if step["action_type"] == "REPORT_UP" and step["applied"] and step["role"] == "IC"
                ),
                "env_obs": sum(
                    1 for step in steps
                    if step["action_type"] == "TOOL_CALL" and step["applied"]
                    and step.get("error") is None and step.get("observation") is not None
                ),
                "delegations": sum(
                    1 for step in steps if step["action_type"] == "DELEGATE" and step["applied"]
                ),
                "delegate_targets": [
                    step["target"] for step in steps
                    if step["action_type"] == "DELEGATE" and step["applied"]
                ],
                "transitions": trace.get("transitions") or [],
                "step_records": steps,
                "last_source": steps[-1].get("source", "agent") if steps else "",
            }
    return episodes


def _stats(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        **{metric: _mean([row[metric] for row in rows]) for metric in (*OFFLINE, *RAW, *ONLINE)},
        "avg_steps": _mean([row["steps"] for row in rows]),
        "avg_webpage_captures": _mean([row["webpage_captures"] for row in rows]),
        "avg_ic_reports": _mean([row["ic_reports"] for row in rows]),
    }


def _delta(ours: dict, static: dict, metric: str):
    if ours[metric] is None or static[metric] is None:
        return None
    return round(ours[metric] - static[metric], 4)


def _correct(row: dict, ruler: str) -> bool:
    field = "offline_exact" if ruler == "offline" else "online_exact"
    return row[field] is not None and row[field] >= 1.0


def paired_slice(episodes: dict, ids: list[str]) -> dict:
    pairs = [
        (episodes[(sample_id, POLICIES[0])], episodes[(sample_id, POLICIES[1])])
        for sample_id in ids
        if (sample_id, POLICIES[0]) in episodes and (sample_id, POLICIES[1]) in episodes
    ]
    ours_rows = [pair[0] for pair in pairs]
    static_rows = [pair[1] for pair in pairs]
    ours, static = _stats(ours_rows), _stats(static_rows)
    agreement = _mean([
        float(
            _normalized_answer(ours_row["canonical_answer"] or "")
            == _normalized_answer(static_row["canonical_answer"] or "")
        )
        for ours_row, static_row in pairs
    ])
    return {
        "n_pairs": len(pairs),
        "ours": ours,
        "static_hier": static,
        "ours_minus_static": {
            **{metric: _delta(ours, static, metric) for metric in (*OFFLINE, *RAW, *ONLINE)},
            "steps": _delta(ours, static, "avg_steps"),
            "webpage_captures": _delta(ours, static, "avg_webpage_captures"),
        },
        "answer_agreement": agreement,
        "ours_only_correct_offline": [
            o["sample_id"] for o, s in pairs if _correct(o, "offline") and not _correct(s, "offline")
        ],
        "static_only_correct_offline": [
            o["sample_id"] for o, s in pairs if _correct(s, "offline") and not _correct(o, "offline")
        ],
        "ours_only_correct_online": [
            o["sample_id"] for o, s in pairs if _correct(o, "online") and not _correct(s, "online")
        ],
        "static_only_correct_online": [
            o["sample_id"] for o, s in pairs if _correct(s, "online") and not _correct(o, "online")
        ],
    }


def inversion_diagnostics(episodes: dict) -> dict:
    details = []
    for episode in episodes.values():
        if episode["policy"] != POLICIES[0]:
            continue
        for transition in episode["transitions"]:
            step, new_id = transition["step"], transition["new_dri_id"]
            after = [
                record for record in episode["step_records"]
                if record["step"] > step and record["node_id"] == new_id
            ]
            tools_after = [r for r in after if r["action_type"] == "TOOL_CALL" and r["applied"]]
            details.append({
                "sample_id": episode["sample_id"],
                "inversion_step": step,
                "new_dri_id": new_id,
                "reason": transition["reason"],
                "episode_steps": episode["steps"],
                "remaining_nominal_budget": 30 - step,
                "steps_after_inversion": episode["steps"] - step,
                "tool_calls_by_new_dri_after": len(tools_after),
                "reads_by_new_dri_after": sum(1 for r in tools_after if r["target"] == "read_webpage"),
                "forced_commit_after": any(
                    r.get("source") in {"forced_commit", "last_step_commit"}
                    for r in episode["step_records"] if r["step"] > step
                ),
                "final_answer": episode["final_answer"],
                "offline_exact": episode["offline_exact"],
            })
    return {
        "n_inversions": len(details),
        "new_dri_distribution": dict(Counter(item["new_dri_id"] for item in details)),
        "avg_remaining_nominal_budget": _mean([d["remaining_nominal_budget"] for d in details]),
        "avg_steps_after_inversion": _mean([d["steps_after_inversion"] for d in details]),
        "avg_tool_calls_by_new_dri": _mean([d["tool_calls_by_new_dri_after"] for d in details]),
        "avg_reads_by_new_dri": _mean([d["reads_by_new_dri_after"] for d in details]),
        "no_tool_call_after": sum(d["tool_calls_by_new_dri_after"] == 0 for d in details),
        "inversions_at_step_25_plus": sum(d["inversion_step"] >= 25 for d in details),
        "forced_commit_after": sum(d["forced_commit_after"] for d in details),
        "details": sorted(details, key=lambda d: (d["sample_id"], d["inversion_step"])),
    }


def analyze(run_dir: Path) -> dict:
    episodes = load_episodes(run_dir)
    ours_ids = sorted({
        episode["sample_id"] for episode in episodes.values()
        if episode["policy"] == POLICIES[0] and episode["transitions"]
    })
    reported_ids = sorted({
        episode["sample_id"] for episode in episodes.values() if episode["ic_reports"] >= 1
    })
    zero_ids = sorted({
        episode["sample_id"] for episode in episodes.values() if episode["ic_reports"] == 0
    })
    reported_episodes = [e for e in episodes.values() if e["ic_reports"] >= 1]
    zero_episodes = [e for e in episodes.values() if e["ic_reports"] == 0]
    return {
        "run_directory": str(run_dir),
        "n_episodes": len(episodes),
        "slice_A_inverted_questions": {
            "n_questions": len(ours_ids),
            "paired": paired_slice(episodes, ours_ids),
        },
        "slice_B_ic_reports_ge_1": {
            "n_episodes": len(reported_episodes),
            "by_policy": {
                policy: _stats([e for e in reported_episodes if e["policy"] == policy])
                for policy in POLICIES
            },
            "paired_both_reported": paired_slice(episodes, [
                sid for sid in reported_ids
                if all((sid, p) in episodes and episodes[(sid, p)]["ic_reports"] >= 1 for p in POLICIES)
            ]),
        },
        "slice_C_ic_reports_eq_0": {
            "n_episodes": len(zero_episodes),
            "by_policy": {
                policy: _stats([e for e in zero_episodes if e["policy"] == policy])
                for policy in POLICIES
            },
            "paired_both_zero": paired_slice(episodes, [
                sid for sid in zero_ids
                if all((sid, p) in episodes and episodes[(sid, p)]["ic_reports"] == 0 for p in POLICIES)
            ]),
        },
        "inversion_diagnostics": inversion_diagnostics(episodes),
        "delegate_targets_all": dict(Counter(
            target for e in episodes.values() for target in e["delegate_targets"]
        )),
    }


def _print_table(report: dict) -> None:
    def line(label, block):
        ours, static = block["ours"], block["static_hier"]
        gap = block["ours_minus_static"]
        print(
            f"| {label} | {block['n_pairs']} | "
            f"{ours['offline_exact']} / {static['offline_exact']} | "
            f"{ours['offline_f1']} / {static['offline_f1']} | "
            f"{ours['offline_contain']} / {static['offline_contain']} | "
            f"{ours['raw_payload_f1']} / {static['raw_payload_f1']} | "
            f"{ours['online_exact']} / {static['online_exact']} | "
            f"{ours['online_f1']} / {static['online_f1']} | "
            f"{ours['avg_steps']} / {static['avg_steps']} | "
            f"{ours['avg_webpage_captures']} / {static['avg_webpage_captures']} | "
            f"{gap['offline_exact']} / {gap['offline_f1']} | {block['answer_agreement']} |"
        )

    print("| 切片 | 配对数 | canonical EM O/S | canonical F1 O/S | canonical Contain O/S | raw F1 O/S | 线上EM O/S | 线上F1 O/S | 步数 O/S | 网页 O/S | ΔEM/ΔF1 | 答案一致率 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    line("A 反转题目", report["slice_A_inverted_questions"]["paired"])
    line("B 双策略均有IC汇报", report["slice_B_ic_reports_ge_1"]["paired_both_reported"])
    line("C 双策略均零汇报", report["slice_C_ic_reports_eq_0"]["paired_both_zero"])
    a = report["slice_A_inverted_questions"]["paired"]
    print("\nA: Ours 独占正确(离线)", a["ours_only_correct_offline"])
    print("A: Static 独占正确(离线)", a["static_only_correct_offline"])
    print("A: Ours 独占正确(线上)", a["ours_only_correct_online"])
    print("A: Static 独占正确(线上)", a["static_only_correct_online"])
    d = report["inversion_diagnostics"]
    print("\n反转诊断", {k: v for k, v in d.items() if k != "details"})
    for item in d["details"]:
        print("  ", item["sample_id"], "step", item["inversion_step"], "->", item["new_dri_id"],
              "剩余预算", item["remaining_nominal_budget"], "提级后工具", item["tool_calls_by_new_dri_after"],
              "深读", item["reads_by_new_dri_after"], "forced_after", item["forced_commit_after"],
              "EM", item["offline_exact"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?", default=DEFAULT_RUN)
    parser.add_argument("--json", type=Path, help="Also write the full JSON report here")
    args = parser.parse_args()
    run_dir = args.run_directory.resolve()
    report = analyze(run_dir)
    _print_table(report)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")
        print(f"\nJSON report: {args.json}")


if __name__ == "__main__":
    main()
