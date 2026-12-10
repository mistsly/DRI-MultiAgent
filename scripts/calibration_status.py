"""Read progress for one Stage 0 run without contacting external services."""

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as file:
        for line in file:
            # The runner may be appending the last record concurrently.
            if line.endswith("\n"):
                yield json.loads(line)


def get_status(directory: Path) -> dict:
    metadata = directory / "run.json"
    if directory.is_dir() and not metadata.exists():
        return {"state": "initializing", "run_directory": str(directory)}
    run = json.loads(metadata.read_text(encoding="utf-8"))
    target = len(run["sample_ids"])
    strategy = {
        policy["name"]: {
            "target": target, "judged": 0, "answered": 0, "scored_relay": 0,
            "scored_gravity": 0, "inversions": 0, "pages_direct": 0, "pages_proxy": 0, "pages_snippet": 0,
            "cache_hits": 0, "cache_misses": 0,
            "page_attempts": 0, "page_failures_with_route_timeout": 0,
            "page_failures_all_routes_timed_out": 0,
        }
        for policy in run["policies"]
    }
    seen = set()
    for record in read_jsonl(directory / "traces.jsonl"):
        identity = record["run"]
        key = (identity["name"], identity["sample_id"])
        if "constraint_judgments" not in record or key in seen:
            continue
        seen.add(key)
        summary = strategy[identity["name"]]
        trace = record["trace"]
        summary["judged"] += 1
        summary["answered"] += trace["final_answer"] is not None
        summary["scored_relay"] += sum(
            step.get("relay_score") is not None and step.get("mean_token_logprob") is not None
            for step in trace["steps"]
        )
        summary["scored_gravity"] += sum(
            step.get("gravity_shift") is not None for step in trace["steps"]
        )
        summary["inversions"] += len(trace["transitions"])
        for step in trace["steps"]:
            if step["action_type"] == "TOOL_CALL" and step["applied"]:
                hit = step.get("cache_hit")
                if hit is not None:
                    summary["cache_hits"] += hit is True
                    summary["cache_misses"] += hit is False
                elif run.get("cache_only"):
                    summary["cache_hits"] += step["observation"] is not None
                    summary["cache_misses"] += step.get("error") == "Replay cache miss"
            if step["action_type"] == "TOOL_CALL" and step["target"] == "read_webpage" and step["applied"]:
                summary["page_attempts"] += 1
                error = step["error"] or ""
                if error:
                    timeouts = ["TimeoutError" in cause for cause in error.split("; ")]
                    summary["page_failures_with_route_timeout"] += any(timeouts)
                    summary["page_failures_all_routes_timed_out"] += all(timeouts)
                route = step.get("webpage_route")
                if route in {"direct", "proxy", "snippet"}:
                    summary[f"pages_{route}"] += 1

    artifacts = {
        name: str(directory / name)
        for name in (
            "summary.csv", "calibration_distribution.json", "calibration_histograms.png",
            "telemetry_steps.parquet", "telemetry_episodes.parquet", "errors.json",
        )
        if (directory / name).is_file()
    }
    failed = json.loads(Path(artifacts["errors.json"]).read_text()) if "errors.json" in artifacts else []
    total = target * len(strategy)
    if failed:
        state = "finished_with_errors"
    elif len(seen) == total and "summary.csv" in artifacts:
        state = "complete"
    elif len(seen) == total:
        state = "export_pending"
    else:
        state = "results_incomplete"
    return {
        "state": state, "model": run["llm_model"], "judged": len(seen), "target": total,
        "recorded_failures": len(failed), "policies": strategy, "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(get_status(args.run_directory.resolve()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
