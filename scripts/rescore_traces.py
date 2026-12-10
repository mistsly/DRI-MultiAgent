"""Offline fair rescoring of calibration runs under the unified v5.2 ruler.

No network, no LLM calls, and no writes into the run directories. Every run is
scored with one ruler -- ``src.eval.metrics_tracker._answer_scores`` -- with an
explicit split between primary and auxiliary columns:

* primary   -- ``canonical_em`` / ``canonical_f1`` / ``canonical_containment``
               scored on ``trace.final_canonical_answer or trace.final_answer``
* auxiliary -- ``raw_payload_em`` / ``raw_payload_f1`` / ``raw_payload_containment``
               scored on the raw ``trace.final_answer`` payload, diagnostic only

The primary ruler matches the online ``metrics_tracker`` and the evaluator, so
v4 / v5 / v5.1 / v5.2 episodes are directly comparable. The auxiliary columns
expose the v5.1 "long payload" effect without letting it drift into the headline
EM/F1 numbers.

Strict decoupling is preserved:

* ``canonical_em``       strict normalized equality only
* ``canonical_f1``       pure bag-of-token overlap F1
* ``canonical_containment`` separate substring/containment column

The report also isolates the ``steps >= 3`` deep-research subset (excluding
``steps <= 2`` blind guesses) and compares ``ours_splay_dri`` with
``static_hier`` on that subset, both unpaired and paired by ``sample_id``.

Usage::

    python scripts/rescore_traces.py \
        results/20261120T063533Z-_h0d9091 \
        results/20261120T160615Z-ahmetlap --json report.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics_tracker import _answer_relaxed_em, _answer_scores  # noqa: E402

POLICIES = ("ours_splay_dri", "static_hier")
PRIMARY_METRICS = ("canonical_em", "canonical_relaxed_em", "canonical_f1", "canonical_containment")
AUX_METRICS = ("raw_payload_em", "raw_payload_f1", "raw_payload_containment")
METRICS = PRIMARY_METRICS + AUX_METRICS


def read_episodes(run_dir: Path) -> list[dict]:
    """Return judged episodes only, mirroring calibration_status.py semantics.

    The canonical short answer is always the primary ruler. The raw payload is
    scored separately and exposed only through the ``raw_payload_*`` columns.
    """
    path = run_dir / "traces.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    seen: set[tuple[str, str]] = set()
    episodes = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if "constraint_judgments" not in record:
                continue
            identity = record["run"]
            key = (identity["sample_id"], identity["name"])
            if key in seen:
                continue
            seen.add(key)
            trace = record["trace"]
            raw_payload = trace.get("final_answer")
            canonical = trace.get("final_canonical_answer") or raw_payload
            truth = trace.get("ground_truth") or ""
            canonical_scores = _answer_scores(canonical, truth)
            payload_scores = _answer_scores(raw_payload, truth)
            episodes.append({
                "sample_id": identity["sample_id"],
                "policy": identity["name"],
                "answer": canonical,
                "canonical_answer": canonical,
                "raw_payload_answer": raw_payload,
                "steps": len(trace.get("steps") or []),
                "canonical_em": canonical_scores[0],
                "canonical_relaxed_em": _answer_relaxed_em(
                    canonical, truth,
                    exact=canonical_scores[0], f1=canonical_scores[1],
                    containment=canonical_scores[2],
                ),
                "canonical_f1": canonical_scores[1],
                "canonical_containment": canonical_scores[2],
                "raw_payload_em": payload_scores[0],
                "raw_payload_f1": payload_scores[1],
                "raw_payload_containment": payload_scores[2],
            })
    return episodes


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _stats(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "answered": sum(row["answer"] is not None for row in rows),
        **{metric: _mean([row[metric] for row in rows]) for metric in METRICS},
        "avg_steps": _mean([row["steps"] for row in rows]),
    }


def _delta(new, old):
    return None if new is None or old is None else new - old


def _by_policy(rows: list[dict]) -> dict:
    return {
        policy: _stats([row for row in rows if row["policy"] == policy])
        for policy in POLICIES
    }


def summarize(run_dir: Path) -> dict:
    episodes = read_episodes(run_dir)
    deep = [row for row in episodes if row["steps"] >= 3]
    shallow = [row for row in episodes if row["steps"] <= 2]
    overall = _by_policy(episodes)
    deep_by_policy = _by_policy(deep)
    ours, static = (deep_by_policy[name] for name in POLICIES)
    unpaired_delta = {
        metric: _delta(ours[metric], static[metric]) for metric in METRICS
    }

    index = {(row["sample_id"], row["policy"]): row for row in deep}
    pairs = [
        (index[(sample_id, POLICIES[0])], index[(sample_id, POLICIES[1])])
        for sample_id in sorted({row["sample_id"] for row in deep})
        if (sample_id, POLICIES[0]) in index and (sample_id, POLICIES[1]) in index
    ]
    paired_delta = {
        metric: _mean([ours_row[metric] - static_row[metric] for ours_row, static_row in pairs])
        for metric in METRICS
    }
    return {
        "run_directory": str(run_dir),
        "n_judged": len(episodes),
        "n_answered": sum(row["answer"] is not None for row in episodes),
        "steps_le_2_excluded": len(shallow),
        "steps_le_2_share": _mean([float(row["steps"] <= 2) for row in episodes]),
        "overall": {"all": _stats(episodes), "by_policy": overall},
        "deep_subset": {
            "filter": "steps >= 3",
            "all": _stats(deep),
            "by_policy": deep_by_policy,
            "ours_minus_static": unpaired_delta,
            "paired_by_sample_id": {
                "n_pairs": len(pairs),
                "ours_minus_static": paired_delta,
            },
        },
    }


def compare(old: dict, new: dict) -> dict:
    by_policy = {
        policy: {
            metric: _delta(
                new["deep_subset"]["by_policy"][policy][metric],
                old["deep_subset"]["by_policy"][policy][metric],
            )
            for metric in METRICS
        }
        for policy in POLICIES
    }
    gap = {
        metric: _delta(
            new["deep_subset"]["ours_minus_static"][metric],
            old["deep_subset"]["ours_minus_static"][metric],
        )
        for metric in METRICS
    }
    return {
        "deep_subset_new_minus_old": {
            "by_policy": by_policy,
            "n": {
                policy: new["deep_subset"]["by_policy"][policy]["n"]
                - old["deep_subset"]["by_policy"][policy]["n"]
                for policy in POLICIES
            },
            "ours_minus_static_gap": gap,
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_run", type=Path, help="Earlier calibration result directory")
    parser.add_argument("new_run", type=Path, help="Later calibration result directory")
    parser.add_argument("--json", type=Path, help="Also write the JSON report to this path")
    parser.add_argument(
        "--judge", action="store_true",
        help="Add LLM-as-a-Judge semantic accuracy (requires --judge-config and OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--judge-config", type=Path,
        default=Path("/tmp/dri-v3-calibration-20261121.yaml"),
    )
    parser.add_argument(
        "--judge-cache-dir", type=Path,
        default=ROOT / ".cache_sandbox" / "llm_judge",
    )
    args = parser.parse_args()
    old = summarize(args.old_run.resolve())
    new = summarize(args.new_run.resolve())
    report = {
        "scoring": {
            "ruler": "src.eval.metrics_tracker._answer_scores",
            "primary_answer_field": "final_canonical_answer or final_answer",
            "primary_metrics": list(PRIMARY_METRICS),
            "auxiliary_metrics": list(AUX_METRICS),
            "normalization": "NFKC + casefold + regex word tokens + drop a/an/the",
            "metrics": {
                "canonical_em": "strict normalized equality only (PRIMARY)",
                "canonical_relaxed_em": "deterministic alias / parenthetical / high-overlap relaxed equality (PRIMARY reporting)",
                "canonical_f1": "pure bag-of-token overlap F1, never overwritten by EM (PRIMARY)",
                "canonical_containment": "separate normalized substring column (PRIMARY)",
                "raw_payload_em": "same strict EM on raw final_answer (AUXILIARY diagnostic)",
                "raw_payload_f1": "same token F1 on raw final_answer (AUXILIARY diagnostic)",
                "raw_payload_containment": "same containment on raw final_answer (AUXILIARY diagnostic)",
            },
        },
        "old": {"label": args.old_run.resolve().name, **old},
        "new": {"label": args.new_run.resolve().name, **new},
        "comparison": compare(old, new),
    }
    if args.judge:
        import asyncio

        from scripts.llm_judge import judge_run

        report["llm_judge"] = {
            label: asyncio.run(judge_run(
                run.resolve(), args.judge_config.resolve(), args.judge_cache_dir.resolve(),
            ))
            for label, run in (("old", args.old_run), ("new", args.new_run))
        }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    print(payload)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
