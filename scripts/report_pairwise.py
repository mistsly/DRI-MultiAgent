"""Compare fully paired Stage 1 runs overall, by difficulty, and by sample."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.merge_traces import OURS, STATIC, check_sample, read_dataset, read_traces, write_json
from src.eval.metrics_tracker import _answer_relaxed_em, _answer_scores

METRICS = ("strict_em", "relaxed_em", "f1", "judge_em", "steps", "inverted")


def index_results(run_dir: Path, judge_path: Path, policy: str, samples: dict) -> dict:
    judgments = {}
    judge_report = json.loads(judge_path.read_text(encoding="utf-8"))
    for row in judge_report["details"]:
        if row["policy"] != policy:
            continue
        sample_id = row["sample_id"]
        if sample_id in judgments:
            raise ValueError(f"Duplicate judgment for {policy}/{sample_id} in {judge_path}")
        judgments[sample_id] = row

    results = {}
    for row in read_traces(run_dir):
        if row["run"]["name"] != policy:
            continue
        sample_id = check_sample(row, samples, run_dir)
        if sample_id in results:
            raise ValueError(f"Duplicate trace for {policy}/{sample_id} in {run_dir}")
        trace = row["trace"]
        answer = trace.get("final_canonical_answer") or trace.get("final_answer") or ""
        truth = trace["ground_truth"]
        judgment = judgments.get(sample_id)
        if judgment is None or judgment["answer"] != answer or judgment["ground_truth"] != truth:
            raise ValueError(f"Missing or mismatched answer judgment for {policy}/{sample_id}")
        if judgment.get("judge_reason", "").startswith("Judge call failed"):
            raise ValueError(f"Judge call failed for {policy}/{sample_id}")
        judge_em = judgment["judge"]
        if judge_em not in (0, 1):
            raise ValueError(f"Invalid judge score for {policy}/{sample_id}")
        exact, f1, containment = _answer_scores(answer, truth)
        results[sample_id] = {
            "answer": answer,
            "strict_em": exact,
            "relaxed_em": _answer_relaxed_em(answer, truth, exact=exact, f1=f1, containment=containment),
            "f1": f1,
            "judge_em": judge_em,
            "steps": len(trace["steps"]),
            "inverted": bool(trace["transitions"]),
        }

    missing = samples.keys() - results.keys()
    extra_judgments = judgments.keys() - results.keys()
    if missing or extra_judgments:
        raise ValueError(
            f"Incomplete pairing for {policy} in {run_dir}; "
            f"missing traces={sorted(missing)}, unmatched judgments={sorted(extra_judgments)}"
        )
    return results


def summarize(sample_ids: list[str], candidate: dict, reference: dict) -> dict:
    scores = {}
    for metric in METRICS:
        left = mean(candidate[sample_id][metric] for sample_id in sample_ids)
        right = mean(reference[sample_id][metric] for sample_id in sample_ids)
        scores[metric] = {"candidate": left, "reference": right, "delta": left - right}
    return {
        "n_pairs": len(sample_ids),
        "metrics": scores,
        "candidate_only_correct": [
            sid for sid in sample_ids if candidate[sid]["judge_em"] > reference[sid]["judge_em"]
        ],
        "reference_only_correct": [
            sid for sid in sample_ids if reference[sid]["judge_em"] > candidate[sid]["judge_em"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--policy", default=OURS)
    parser.add_argument("--reference", type=Path, help="Defaults to the candidate's paired directory")
    parser.add_argument("--reference-judge", type=Path)
    parser.add_argument("--reference-policy", default=STATIC)
    parser.add_argument("--case", action="append", default=[], help="Sample ID or unique ID suffix")
    parser.add_argument("--json", type=Path, help="Write to a new file")
    args = parser.parse_args()
    if args.reference and args.reference_judge is None:
        parser.error("--reference requires --reference-judge")
    reference_run = args.reference or args.run
    reference_judge = args.reference_judge or args.judge
    try:
        if args.judge.resolve() != reference_judge.resolve():
            versions = {
                json.loads(path.read_text(encoding="utf-8"))["judge_version"]
                for path in (args.judge, reference_judge)
            }
            if len(versions) != 1:
                raise ValueError("Judge reports use different versions")
        samples = read_dataset(args.dataset)
        candidate = index_results(args.run, args.judge, args.policy, samples)
        reference = index_results(reference_run, reference_judge, args.reference_policy, samples)
        slices = {"all": list(samples)}
        for sample_id, sample in samples.items():
            slices.setdefault(sample.get("difficulty_level") or "unknown", []).append(sample_id)
        cases = {}
        for case in args.case:
            matches = [sid for sid in samples if sid == case or sid.endswith("-" + case)]
            if len(matches) != 1:
                raise ValueError(f"Expected one sample matching {case}")
            sid = matches[0]
            cases[sid] = {
                "ground_truth": samples[sid]["ground_truth"],
                "candidate": candidate[sid],
                "reference": reference[sid],
            }
        report = {
            "candidate": {"run": str(args.run), "policy": args.policy, "judge": str(args.judge)},
            "reference": {"run": str(reference_run), "policy": args.reference_policy, "judge": str(reference_judge)},
            "slices": {name: summarize(ids, candidate, reference) for name, ids in slices.items()},
            "cases": cases,
        }
        if args.json:
            write_json(args.json, report)
        else:
            print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
