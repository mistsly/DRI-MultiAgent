"""Read-only diagnosis of the Stage 1 floor effect.

For every episode, checks whether the ground-truth entity string appeared in ANY
applied tool observation (search snippets or webpage text) during the whole run.
This separates search-recall failures (GT never observed) from aggregation/
commit failures (GT observed but not selected).

Also reports answer-granularity effects via the cached llm_judge scores.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics_tracker import _answer_scores, _answer_tokens  # noqa: E402


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _answer_tokens(text or "")]


def gt_present(gt: str, observations: list[str], *, require_all: bool) -> bool:
    needles = [_tokens(alias) for alias in ([gt] if isinstance(gt, str) else gt)]
    haystacks = [_tokens(obs) for obs in observations]
    for needle in needles:
        if not needle:
            continue
        for hay in haystacks:
            if not hay:
                continue
            if require_all:
                if all(token in hay for token in needle):
                    return True
            else:
                width = len(needle)
                if any(hay[i:i + width] == needle for i in range(len(hay) - width + 1)):
                    return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--judge-reports", nargs="+", type=Path, default=[])
    args = parser.parse_args()

    judge = {}
    for path in args.judge_reports:
        if not path.is_file():
            continue
        for detail in json.loads(path.read_text(encoding="utf-8"))["details"]:
            judge[(detail["sample_id"], detail["policy"])] = detail["judge"]

    for run in args.runs:
        # Difficulty lives in the benchmark JSON, not in trace run metadata.
        dataset = ROOT / "data/stage1_deepresearch_hard_50.json"
        level_by_id = {}
        if dataset.is_file():
            level_by_id = {
                item["id"]: item.get("difficulty_level", "")
                for item in json.loads(dataset.read_text(encoding="utf-8"))
            }
        hard = bool(level_by_id)
        records = []
        with (run / "traces.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "constraint_judgments" not in record:
                    continue
                trace = record["trace"]
                observations = [
                    step.get("observation") or ""
                    for step in trace["steps"]
                    if step.get("applied") and step.get("action_type") == "TOOL_CALL"
                ]
                gt = trace.get("ground_truth") or ""
                answer = trace.get("final_canonical_answer") or trace.get("final_answer") or ""
                exact, f1, containment = _answer_scores(answer, gt)
                key = (record["run"]["sample_id"], record["run"]["name"])
                records.append({
                    "sample_id": key[0],
                    "policy": key[1],
                    "difficulty": level_by_id.get(record["run"]["sample_id"], ""),
                    "gt": gt,
                    "answer": answer,
                    "exact": exact,
                    "containment": containment,
                    "gt_exact_in_obs": gt_present(gt, observations, require_all=False),
                    "gt_tokens_in_obs": gt_present(gt, observations, require_all=True),
                    "n_observations": len(observations),
                    "judge": judge.get(key),
                })

        print(f"=== {run.name}  ({len(records)} judged episodes)")
        for policy in sorted({r["policy"] for r in records}):
            rows = [r for r in records if r["policy"] == policy]
            n = len(rows)
            judged = [r["judge"] for r in rows if r["judge"] is not None]
            line = (
                f"  {policy:<16} n={n:<3} "
                f"gt_exact_in_obs={sum(r['gt_exact_in_obs'] for r in rows)/n:.3f} "
                f"gt_tokens_in_obs={sum(r['gt_tokens_in_obs'] for r in rows)/n:.3f} "
                f"strict={sum(r['exact'] for r in rows)/n:.3f} "
                f"contain={sum(r['containment'] for r in rows)/n:.3f}"
            )
            if judged:
                line += f" judge={sum(judged)/len(judged):.3f}"
            print(line)
            if hard:
                for level in ("L2", "L3"):
                    sub = [r for r in rows if r["difficulty"] == level]
                    if not sub:
                        continue
                    line = (
                        f"    {level}: n={len(sub)} gt_in_obs={sum(r['gt_exact_in_obs'] for r in sub)/len(sub):.3f} "
                        f"strict={sum(r['exact'] for r in sub)/len(sub):.3f}"
                    )
                    jsub = [r["judge"] for r in sub if r["judge"] is not None]
                    if jsub:
                        line += f" judge={sum(jsub)/len(jsub):.3f}"
                    print(line)
        unseen = [r for r in records if r["policy"] == "ours_splay_dri" and not r["gt_exact_in_obs"]]
        print(f"  Ours episodes where GT never observed: {len(unseen)}/{sum(1 for r in records if r['policy']=='ours_splay_dri')}")


if __name__ == "__main__":
    main()
