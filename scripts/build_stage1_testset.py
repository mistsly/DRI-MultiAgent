"""Build an out-of-sample, short-entity-only Stage 1 benchmark.

Two source pools:

* DeepResearch-Hard (3,974 rows): question / difficulty / search trajectory /
  final answer. All 150 calibration fingerprints (50 used + 100 withheld
  same-group siblings) are excluded by normalized question hash.
* BrowseComp (1,266 rows): encrypted problem / answer with per-row canary;
  decoded with the repository's existing XOR-SHA256 scheme.

Only rows with a short, explicit ground truth are kept. Descriptive/riddle
answers (the "The institution/author/person known for ..." style that broke
strict EM on the calibration set) are rejected so Strict EM and Verified EM
agree on the Stage 1 benchmark.

Outputs (seed 20261124):

* data/stage1_deepresearch_hard_100.json  (30 L2 + 70 L3; each 50-row half = 15 L2 + 35 L3)
* data/stage1_deepresearch_hard_50.json   (first half: 15 L2 + 35 L3)
* data/stage1_browsecomp_100.json
* data/stage1_browsecomp_50.json          (first half of browsecomp_100)
"""

import argparse
import base64
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARD_PARQUET = ROOT / "data/raw_hf/DeepResearch-Hard-train.parquet"
BROWSE_PARQUET = ROOT / "data/raw_hf/BrowseComp-test.parquet"
DR9K_PARQUET = ROOT / "data/raw_hf/DeepResearch-9K-train.parquet"
MANIFEST = ROOT / "data/deepresearch_9k_calibration_50_split.json"
UNBIASED_DR9K = ROOT / "data/stage1_unbiased_dr9k_50.json"
SUPPLEMENT = ROOT / "data/stage1_unbiased_dr9k_supp_50.json"
SUPPLEMENT_SEED = 20261128
SEED = 20261124
SAMPLE_SIZE = 100

# Descriptive/riddle GT markers observed in the calibration set.
_RIDDLE = re.compile(
    r"^(the|a|an)\b.*\b(that|known for|established|author of|institution|publication|"
    r"one who|first|only|force|club|show|composer|group|pioneer|industrial)\b",
    re.IGNORECASE,
)
# Short-entity GTs may still be phrases ("Louise of Great Britain", "New York City"),
# so cap on words plus a rejection list rather than demanding a single token.
_MAX_GT_WORDS = 5


def _decode_browsecomp(value: str, canary: str) -> str:
    encrypted = base64.b64decode(value, validate=True)
    key = hashlib.sha256(canary.encode()).digest()
    return bytes(byte ^ key[index % len(key)] for index, byte in enumerate(encrypted)).decode()


def _fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip().casefold())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _calibration_fingerprints() -> set[str]:
    """All 150 reserved fingerprints (50 calibration + 100 same-group siblings)."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return set(manifest["excluded_from_final_test"])


def _short_entity_gt(gt: str) -> bool:
    gt = gt.strip()
    if not gt or len(gt.split()) > _MAX_GT_WORDS:
        return False
    if _RIDDLE.match(gt):
        return False
    # Reject sentences: a short answer should not contain sentence punctuation
    # or explanatory connectives.
    if any(mark in gt for mark in (". ", "; ", ": ", " because ", " which ", " who ")):
        return False
    return True


def read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def build_hard(excluded: set[str], rng: random.Random, size: int) -> list[dict]:
    """Sample only L2/L3; each half of the output is 15 L2 + 35 L3."""
    pools: dict[str, list[dict]] = {"L2": [], "L3": []}
    for index, row in enumerate(read_parquet(HARD_PARQUET), start=1):
        difficulty = row.get("difficulty")
        if difficulty not in (2, 3):
            continue
        question = (row.get("question") or "").strip()
        answer = (row.get("final answer") or "").strip()
        if not question or not _short_entity_gt(answer):
            continue
        if _fingerprint(question) in excluded:
            continue
        pools[{2: "L2", 3: "L3"}[difficulty]].append({
            "id": f"stage1-hard-{index:04d}",
            "query": question,
            "ground_truth": answer,
            "difficulty_level": {2: "L2", 3: "L3"}[difficulty],
            "source": "DeepResearch-Hard",
            "source_row": index - 1,
        })
    for pool in pools.values():
        rng.shuffle(pool)
    half = size // 2
    per_half = {"L2": round(half * 0.3), "L3": half - round(half * 0.3)}
    first = pools["L2"][:per_half["L2"]] + pools["L3"][:per_half["L3"]]
    second = (
        pools["L2"][per_half["L2"]:2 * per_half["L2"]]
        + pools["L3"][per_half["L3"]:2 * per_half["L3"]]
    )
    for group in (first, second):
        rng.shuffle(group)
    return first + second


def build_browsecomp(excluded: set[str], rng: random.Random, size: int) -> list[dict]:
    rows = []
    for index, row in enumerate(read_parquet(BROWSE_PARQUET), start=1):
        try:
            question = _decode_browsecomp(row["problem"], row["canary"])
            answer = _decode_browsecomp(row["answer"], row["canary"])
        except Exception:
            continue
        question, answer = question.strip(), answer.strip()
        if not question or not _short_entity_gt(answer):
            continue
        if _fingerprint(question) in excluded:
            continue
        rows.append({
            "id": f"stage1-browsecomp-{index:04d}",
            "query": question,
            "ground_truth": answer,
            "difficulty_level": "standard",
            "problem_topic": row.get("problem_topic", "Other"),
            "source": "BrowseComp",
            "source_row": index - 1,
        })
    rng.shuffle(rows)
    return rows[:size]


def build_unbiased_supplement() -> None:
    import polars as pl

    sys.path.insert(0, str(ROOT))
    from src.eval.calibration import question_fingerprint

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    calibration = set(manifest["calibration_fingerprints"])
    original = json.loads(UNBIASED_DR9K.read_text(encoding="utf-8"))
    prior = {question_fingerprint(row["query"]) for row in original}
    if len(calibration) != 50 or len(prior) != 50:
        raise ValueError("Expected 50 distinct fingerprints for each excluded set")

    pools = {level: [] for level in (1, 2, 3)}
    seen = calibration | prior
    for index, row in enumerate(pl.read_parquet(
        DR9K_PARQUET, columns=["question", "difficulty", "final answer"],
    ).iter_rows(named=True)):
        query = (row["question"] or "").strip()
        level = row["difficulty"]
        if not query or level not in pools:
            continue
        fingerprint = question_fingerprint(query)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        pools[level].append({
            "id": f"unbiased-dr9k-{hashlib.sha1(query.encode()).hexdigest()[:10]}",
            "query": query,
            "ground_truth": row["final answer"],
            "difficulty_level": f"L{level}",
            "source": "DeepResearch-9K",
            "source_row": index,
        })

    rng = random.Random(SUPPLEMENT_SEED)
    rows = [row for level, count in zip((1, 2, 3), (17, 16, 17), strict=True)
            for row in rng.sample(pools[level], count)]
    rng.shuffle(rows)
    fingerprints = {question_fingerprint(row["query"]) for row in rows}
    if len(fingerprints) != 50 or fingerprints & (calibration | prior):
        raise ValueError("Supplement does not have 50 disjoint questions")
    SUPPLEMENT.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{SUPPLEMENT.relative_to(ROOT)}: 50 unique questions (L1/L2/L3 = 17/16/17); "
          "zero overlap with calibration and original Stage 1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--unbiased-supplement", action="store_true",
                        help="Build only the independent DR9K 50-question supplement with seed 20261128")
    args = parser.parse_args()
    if args.unbiased_supplement:
        build_unbiased_supplement()
        return

    rng = random.Random(args.seed)
    excluded = _calibration_fingerprints()
    hard = build_hard(excluded, rng, args.size)
    browse = build_browsecomp(excluded, rng, args.size)
    assert not ({_fingerprint(r["query"]) for r in hard} & excluded)
    assert not ({_fingerprint(r["query"]) for r in browse} & excluded)
    assert all(_short_entity_gt(r["ground_truth"]) for r in hard + browse)
    for half in (hard[:len(hard) // 2], hard[len(hard) // 2:]):
        assert sum(r["difficulty_level"] == "L2" for r in half) == round(len(half) * 0.3)
        assert all(r["difficulty_level"] in {"L2", "L3"} for r in half)

    outputs = [
        (ROOT / "data/stage1_deepresearch_hard_100.json", hard),
        (ROOT / "data/stage1_deepresearch_hard_50.json", hard[:len(hard) // 2]),
        (ROOT / "data/stage1_browsecomp_100.json", browse),
        (ROOT / "data/stage1_browsecomp_50.json", browse[:len(browse) // 2]),
    ]
    for path, rows in outputs:
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{path.relative_to(ROOT)}: {len(rows)} rows")
        for row in rows[:3]:
            print(f"  {row['id']}  GT={row['ground_truth']!r}  Q={row['query'][:90]!r}")
    print(f"excluded calibration fingerprints: {len(excluded)}")


if __name__ == "__main__":
    main()
