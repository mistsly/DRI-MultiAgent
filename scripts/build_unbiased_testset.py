"""Unbiased Stage 1 sampling: no ground-truth filtering at all.

Only the 50 Stage-0 calibration fingerprints are excluded (per instruction);
all other questions and ground-truth forms are kept as-is. Fixed seed 20261124.

Outputs:

* data/stage1_unbiased_dr9k_50.json
* data/stage1_unbiased_browsecomp_50.json
"""

import argparse
import base64
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261124
SIZE = 50
MANIFEST = ROOT / "data/deepresearch_9k_calibration_50_split.json"
DR9K = ROOT / "data/raw_hf/DeepResearch-9K-train.parquet"
BROWSE = ROOT / "data/raw_hf/BrowseComp-test.parquet"


def _fingerprint(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().casefold()).encode()).hexdigest()


def _decode(value: str, canary: str) -> str:
    raw = base64.b64decode(value, validate=True)
    key = hashlib.sha256(canary.encode()).digest()
    return bytes(byte ^ key[i % len(key)] for i, byte in enumerate(raw)).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--size", type=int, default=SIZE)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    excluded = set(manifest["calibration_fingerprints"])  # only the 50 used items
    rng = random.Random(args.seed)

    import pyarrow.parquet as pq

    dr9k = []
    for row in pq.read_table(DR9K, columns=["question", "difficulty", "final answer"]).to_pylist():
        question = (row.get("question") or "").strip()
        if not question or _fingerprint(question) in excluded:
            continue
        difficulty = row.get("difficulty")
        dr9k.append({
            "id": f"unbiased-dr9k-{hashlib.sha1(question.encode()).hexdigest()[:10]}",
            "query": question,
            "ground_truth": (row.get("final answer") or "").strip(),
            "difficulty_level": {1: "L1", 2: "L2", 3: "L3"}.get(difficulty, "unknown"),
            "source": "DeepResearch-9K",
        })
    rng.shuffle(dr9k)
    dr9k = dr9k[:args.size]

    browse = []
    for row in pq.read_table(BROWSE).to_pylist():
        try:
            question = _decode(row["problem"], row["canary"]).strip()
            answer = _decode(row["answer"], row["canary"]).strip()
        except Exception:
            continue
        if not question or _fingerprint(question) in excluded:
            continue
        browse.append({
            "id": f"unbiased-browse-{hashlib.sha1(question.encode()).hexdigest()[:10]}",
            "query": question,
            "ground_truth": answer,
            "difficulty_level": "standard",
            "problem_topic": row.get("problem_topic", "Other"),
            "source": "BrowseComp",
        })
    rng.shuffle(browse)
    browse = browse[:args.size]

    assert not ({_fingerprint(r["query"]) for r in dr9k + browse} & excluded)
    for path, rows in [
        (ROOT / "data/stage1_unbiased_dr9k_50.json", dr9k),
        (ROOT / "data/stage1_unbiased_browsecomp_50.json", browse),
    ]:
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(rows)} rows")
        for row in rows[:3]:
            print(f"  GT={row['ground_truth'][:50]!r} Q={row['query'][:80]!r}")
    print(f"excluded calibration fingerprints: {len(excluded)}")


if __name__ == "__main__":
    main()
