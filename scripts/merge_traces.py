"""Create a Stage 1 retry dataset or assemble completed Stage 1 traces."""

import argparse
import json
from pathlib import Path

OURS = "ours_splay_dri"
STATIC = "static_hier"
PROTOCOL_FIELDS = (
    "llm_model", "max_steps", "search_provider", "free_search_v2",
    "metrics", "inversion_criteria", "offline_smoke",
)


def read_dataset(path: Path) -> dict:
    samples = json.loads(path.read_text(encoding="utf-8"))
    by_id = {sample["id"]: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return by_id


def read_traces(run_dir: Path):
    path = run_dir / "traces.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if isinstance(row.get("constraint_judgments"), list):
                    yield row


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def retry_dataset(dataset: Path, run_dir: Path, output: Path, *, policy: str) -> int:
    samples = read_dataset(dataset)
    errors = json.loads((run_dir / "errors.json").read_text(encoding="utf-8"))
    ids = {row["sample_id"] for row in errors if row["name"] == policy}
    unknown = ids - samples.keys()
    if unknown:
        raise ValueError(f"Failed sample IDs missing from {dataset}: {sorted(unknown)}")
    if not ids:
        raise ValueError(f"No failed samples for {policy} in {run_dir}")
    failed = [sample for sample_id, sample in samples.items() if sample_id in ids]
    write_json(output, failed)
    return len(failed)


def check_sample(row: dict, samples: dict, source: Path) -> str:
    sample_id = row["run"]["sample_id"]
    if sample_id not in samples:
        raise ValueError(f"Unexpected sample {sample_id} in {source}")
    sample = samples[sample_id]
    if any(row["trace"][field] != sample[field] for field in ("query", "ground_truth")):
        raise ValueError(f"Question or reference changed for {sample_id} in {source}")
    return sample_id


def check_retry_protocol(runs: list[Path]) -> None:
    observed = {}
    for source in runs:
        path = source / "run.json"
        if not path.is_file():
            continue
        metadata = json.loads(path.read_text(encoding="utf-8"))
        for field in PROTOCOL_FIELDS:
            if field in metadata and observed.setdefault(field, metadata[field]) != metadata[field]:
                raise ValueError(f"Main and retry protocols differ on {field} in {source}")


def merge(dataset: Path, runs: list[Path], output: Path, *, baseline: Path | None) -> int:
    samples = read_dataset(dataset)
    check_retry_protocol(runs)
    groups = {OURS: {}}
    sources = {OURS: runs}
    if baseline is not None:
        groups[STATIC] = {}
        sources[STATIC] = [baseline]

    for policy, paths in sources.items():
        records = groups[policy]
        for source in paths:
            for row in read_traces(source):
                if row["run"]["name"] != policy:
                    continue
                sample_id = check_sample(row, samples, source)
                if row["run"].get("tau_gravity") is not None:
                    raise ValueError(f"Unexpected threshold sweep trace in {source}")
                # A retry never replaces a completed main-run episode.
                records.setdefault(sample_id, row)
        missing = samples.keys() - records.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} judged {policy} samples: {sorted(missing)}")

    output.mkdir(parents=True, exist_ok=False)
    with (output / "traces.jsonl").open("x", encoding="utf-8") as handle:
        for sample_id in samples:
            for records in groups.values():
                handle.write(json.dumps(records[sample_id], ensure_ascii=False) + "\n")
    write_json(output / "sources.json", {
        "dataset": str(dataset.resolve()),
        "sample_ids": list(samples),
        "sources": {policy: [str(path.resolve()) for path in paths] for policy, paths in sources.items()},
    })
    return len(samples) * len(groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    retry = commands.add_parser("retry", help="Select failed sample IDs from errors.json")
    retry.add_argument("--dataset", type=Path, required=True)
    retry.add_argument("--run", type=Path, required=True)
    retry.add_argument("--output", type=Path, required=True)
    retry.add_argument("--policy", default=OURS)
    combine = commands.add_parser("merge", help="Merge main and retry runs in that order")
    combine.add_argument("--dataset", type=Path, required=True)
    combine.add_argument("--ours", type=Path, nargs="+", required=True)
    combine.add_argument("--static", type=Path, help="Add a complete Static-Hier run to the output")
    combine.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    try:
        if args.command == "retry":
            count = retry_dataset(args.dataset, args.run, args.output, policy=args.policy)
        else:
            count = merge(args.dataset, args.ours, args.output, baseline=args.static)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {count} records to {args.output}")


if __name__ == "__main__":
    main()
