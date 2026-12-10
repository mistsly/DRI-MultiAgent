"""Run public-web research episodes and export reproducible benchmark traces."""

import argparse
import asyncio
import base64
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from urllib.parse import quote

import polars as pl

import yaml
from pydantic import BaseModel, Field, field_validator
from rich.console import Console

from src.core.gpu_metrics import GPUMetrics
from src.eval.calibration import export_distributions, question_fingerprint, reject_calibration_overlap
from src.eval.evaluator import ConstraintJudgment, judge_goal_drift, prepare_atomic_constraints
from src.eval.metrics_tracker import MetricsTracker, paper_telemetry
from src.eval.smoke import SAMPLE_ID, SmokeLLM, SmokeMetrics, SmokeSingleLLM, SmokeV7LLM, SmokeV8LLM, SmokeWeb
from src.llm_engine import LLMEngine
from src.policies.ablations import TauSweepPolicy, WoOraclePolicy, WoQuantMetricPolicy
from src.policies.base import EpisodeTrace, StepTrace, TransitionTrace
from src.policies.baselines import FlatSwarmPolicy, MetaRouterPolicy, SingleReActPolicy, StaticHierPolicy
from src.policies.ours_splay_dri import OursSplayDRIPolicy
from src.policies.v7 import (
    OursSplayV741, OursSplayV742Comp, StaticHierV741,
    OursSplayV7, OursSplayV72, OursSplayV73, OursSplayV731, OursSplayV732, OursSplayV74,
    StaticHierV7, StaticHierV72, StaticHierV73, StaticHierV731, StaticHierV75, OursSplayV75,
)
from src.policies.v8 import OursV8
from src.sandbox.web_env import WebEnvironment
from src.schemas import AgentRole


ROOT = Path(__file__).resolve().parent
CALIBRATION_DATA = ROOT / "data/deepresearch_9k_calibration_50.json"
CALIBRATION_MANIFEST = ROOT / "data/deepresearch_9k_calibration_50_split.json"
CALIBRATION_SIZE = 50
CALIBRATION_MODEL = "openai/DeepSeek-V4-Flash-0731-W8A8"
DATASETS = {
    "deepresearch": ROOT / "data/deepresearch_9k_l3.json",
    "browsecomp": ROOT / "data/browsecomp_sample.json",
}
POLICIES = {
    policy.name: policy
    for policy in (
        OursSplayDRIPolicy, SingleReActPolicy, StaticHierPolicy, FlatSwarmPolicy,
        MetaRouterPolicy, WoQuantMetricPolicy, WoOraclePolicy, TauSweepPolicy,
    )
}
V7_POLICIES = {policy.name: policy for policy in (StaticHierV7, OursSplayV7)}
V72_POLICIES = {policy.name: policy for policy in (StaticHierV72, OursSplayV72)}
V73_POLICIES = {policy.name: policy for policy in (StaticHierV73, OursSplayV73)}
V731_POLICIES = {policy.name: policy for policy in (StaticHierV731, OursSplayV731)}
V7_FAMILIES = {"v7": V7_POLICIES, "v72": V72_POLICIES, "v73": V73_POLICIES,
               "v731": V731_POLICIES, "v732": {OursSplayV732.name: OursSplayV732},
               "v74": {OursSplayV74.name: OursSplayV74},
               "v75": {StaticHierV75.name: StaticHierV75, OursSplayV75.name: OursSplayV75},
               "v741": {StaticHierV741.name: StaticHierV741, OursSplayV741.name: OursSplayV741},
               "v742_comp": {OursSplayV742Comp.name: OursSplayV742Comp}}
V7_POLICY_NAMES = {name for family in V7_FAMILIES.values() for name in family}
logger = logging.getLogger(__name__)


class BenchmarkSample(BaseModel):
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    ground_truth: str | list[str]
    global_constraints: list[str] = Field(default_factory=list)
    atomic_constraints: list[str] = Field(default_factory=list)
    difficulty_level: str = "standard"

    @field_validator("ground_truth")
    @classmethod
    def _answer_is_nonempty(cls, value):
        aliases = [value] if isinstance(value, str) else value
        if not aliases or not all(alias.strip() for alias in aliases):
            raise ValueError("Each answer alias must be nonempty")
        return value


@dataclass(frozen=True)
class PolicyVariant:
    name: str
    tau_gravity: float | None = None


def _decode_browsecomp(value: str, canary: str) -> str:
    encrypted = base64.b64decode(value, validate=True)
    key = hashlib.sha256(canary.encode()).digest()
    return bytes(byte ^ key[index % len(key)] for index, byte in enumerate(encrypted)).decode()


def load_samples(path: Path) -> list[BenchmarkSample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a nonempty JSON array in {path}")
    samples = []
    for index, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object in row {index} of {path}")
        fields = {"id": f"{path.stem}-{index:04d}", **row}
        if "query" not in fields and "original_query" in row:
            fields["query"] = row["original_query"]
        difficulty = row.get("difficulty_level", row.get("difficulty", "standard"))
        fields["difficulty_level"] = {
            "1": "L1", "2": "L2", "3": "L3", "l1": "L1", "l2": "L2", "l3": "L3",
        }.get(str(difficulty).lower(), "standard")
        if "canary" in row:
            fields.update(
                query=_decode_browsecomp(row["problem"], row["canary"]),
                ground_truth=_decode_browsecomp(row["answer"], row["canary"]),
            )
        samples.append(BenchmarkSample.model_validate(fields))
    if len({sample.id for sample in samples}) != len(samples):
        raise ValueError(f"Sample IDs must be unique in {path}")
    return samples


def _variants(args, default_tau: float) -> list[PolicyVariant]:
    names = list(dict.fromkeys(args.policy or [OursSplayDRIPolicy.name]))
    if "all" in names:
        names = [name for name in POLICIES if name != TauSweepPolicy.name]
        if args.tau_gravity is not None or TauSweepPolicy.name in (args.policy or []):
            names.append(TauSweepPolicy.name)
    elif args.tau_gravity is not None and TauSweepPolicy.name not in names:
        names = [TauSweepPolicy.name] if args.policy is None else [*names, TauSweepPolicy.name]
    thresholds = list(dict.fromkeys(args.tau_gravity or [default_tau]))
    if any(not math.isfinite(value) or value < 0 for value in thresholds):
        raise ValueError("Gravity thresholds must be finite and nonnegative")
    return [
        PolicyVariant(name, tau)
        for name in names
        for tau in (thresholds if name == TauSweepPolicy.name else [None])
    ]


def _plot_sweep(summary, path: Path) -> None:
    data = summary.filter(summary["policy"] == TauSweepPolicy.name).sort("tau_gravity")
    if data.is_empty():
        return
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for axis, (field, label) in zip(axes, (
        ("exact_match", "Strict EM"), ("goal_drift_rate", "Goal drift rate"), ("inversions", "Mean inversions"),
    )):
        axis.plot(data["tau_gravity"].to_list(), data[field].to_list(), marker="o", color="#176780")
        axis.set(xlabel=r"$\tau_{\mathrm{gravity}}$", ylabel=label)
        axis.grid(alpha=0.22)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--dataset", default="deepresearch", help="deepresearch, browsecomp, or a JSON path")
    parser.add_argument("--dataset-name", choices=["browsecomp", "deepresearch_9k"], help="Telemetry dataset label for a custom JSON file")
    parser.add_argument("--policy", nargs="+",
                        choices=[*POLICIES, *sorted(V7_POLICY_NAMES), OursV8.name, "all"])
    parser.add_argument("--tau_gravity", "--tau-gravity", type=float, nargs="+")
    parser.add_argument("--goal-gravity", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--anti-bridge", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--model", help="Override the configured LiteLLM model")
    parser.add_argument("--device", help="Override the configured metrics device, e.g. cpu")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--concurrency", type=int, help="Maximum simultaneous episodes and LLM requests")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected samples")
    parser.add_argument("--results-dir", type=Path, help="Base directory for a new run")
    parser.add_argument("--smoke", action="store_true", help="Use the bundled L3 example with local fixtures")
    parser.add_argument("--live", action="store_true", help="Use real services for the L3 smoke case")
    parser.add_argument("--real-metrics", action="store_true", help="Use model-backed metrics in offline smoke mode")
    parser.add_argument("--prepare-constraints", action="store_true", help="Cache atomic constraints and exit before episodes")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--calibration", action="store_true", help="Run the fixed 50-question Stage 0 protocol")
    split.add_argument("--final-test", action="store_true", help="Reject any dataset overlapping the Stage 0 split")
    parser.add_argument("--resume-from", type=Path, help="Reuse judged episodes from a prior Stage 0 run")
    parser.add_argument("--quiet-tree", action="store_true", help="Hide topology prints")
    return parser


async def run(args) -> Path:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # Older run configs may still carry the retired flag.
    config["sandbox"].pop("cache_only", None)
    search_api_base = os.getenv("SEARCH_API_BASE", config["sandbox"].get("search_api_base", "")).strip()
    sandbox_provider = os.getenv(
        "SEARCH_PROVIDER", str(config["sandbox"].get("search_provider", "auto")),
    ).lower()
    if sandbox_provider == "local":
        search_provider = "local_search_api"
    elif sandbox_provider == "serper":
        search_provider = "serper"
    else:
        search_provider = (
            "serper" if os.getenv("SERPER_API_KEY")
            else "local_search_api" if search_api_base else "serper"
        )
    prompts_path = args.config.parent / "prompts.yaml"
    if not prompts_path.is_file():
        prompts_path = ROOT / "configs/prompts.yaml"
    prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    if any(not isinstance(prompts.get(role.value), str) for role in AgentRole):
        raise ValueError("prompts.yaml must define all three role prompts")

    llm_config = config["llm"].copy()
    metrics_config = config["local_gpu"].copy()
    feature_defaults = {"mechanism_goal_gravity": False, "mechanism_anti_bridge": False}
    criteria = {**feature_defaults, **config["inversion_criteria"]}
    if args.goal_gravity is not None:
        criteria["mechanism_goal_gravity"] = args.goal_gravity
    if args.anti_bridge is not None:
        criteria["mechanism_anti_bridge"] = args.anti_bridge
    anti_bridge_prompt = prompts.get("DRI_ANTI_BRIDGE")
    if criteria["mechanism_anti_bridge"] and (
        not isinstance(anti_bridge_prompt, str) or not anti_bridge_prompt.strip()
    ):
        raise ValueError("Anti-Bridge requires DRI_ANTI_BRIDGE in prompts.yaml")
    free_search_v2 = config["sandbox"].get("free_search_v2", False)
    experiment = config["experiment"]
    family = experiment.get("policy_family")
    v7_policies = V7_FAMILIES.get(family, {})
    v7 = bool(v7_policies)
    v7_version = {"v72": "7.2", "v73": "7.3", "v731": "7.3.1", "v732": "7.3.2", "v74": "7.4",
                  "v75": "7.5", "v741": "7.4.1", "v742_comp": "7.4.2-comp"}.get(family)
    v8 = experiment.get("policy_family") == "v8"
    clean_single = experiment.get("policy_family") == "single_react"
    single_bge = clean_single and experiment.get("bge_pruning_enabled", False)
    symmetric_single = clean_single and experiment.get("symmetric_context", False)
    single_v75 = clean_single and experiment.get("research_protocol_v75", False)
    skip_drift_judge = v7 or v8 or clean_single
    if any(name in V7_POLICY_NAMES and name not in v7_policies
           for name in args.policy or ()):
        raise ValueError("Match the v7 policy names to their configuration family")
    if not v8 and OursV8.name in (args.policy or ()):
        raise ValueError("ours_v8 requires configs/config_v8.yaml")
    if args.model is not None:
        llm_config["model_name"] = args.model
    if args.device is not None:
        metrics_config["device"] = args.device
    if args.concurrency is not None:
        llm_config["max_concurrency"] = args.concurrency
    concurrency = llm_config.get("max_concurrency", 16)
    budget_key = "max_total_llm_calls" if v8 else "max_steps_per_episode"
    max_steps = args.max_steps if args.max_steps is not None else experiment[budget_key]
    if min(concurrency, max_steps) < 1 or args.limit is not None and args.limit < 1:
        raise ValueError("Concurrency, maximum steps, and sample limit must be positive")
    if (args.live or args.real_metrics) and not args.smoke:
        raise ValueError("--live and --real-metrics are options for --smoke")

    if clean_single:
        if (args.calibration or args.prepare_constraints or args.tau_gravity is not None
                or args.policy not in (None, [SingleReActPolicy.name]) or not llm_config.get("direct_connection")):
            raise ValueError("Clean Single-ReAct requires direct transport and runs only single_react")
        variants = [PolicyVariant(SingleReActPolicy.name)]
    elif v8:
        if (args.calibration or args.prepare_constraints or args.tau_gravity is not None
                or args.policy not in (None, ["all"], [OursV8.name])
                or not llm_config.get("direct_connection")):
            raise ValueError("v8 requires direct transport and runs only ours_v8 without calibration")
        variants = [PolicyVariant(OursV8.name)]
    elif v7:
        names = dict.fromkeys(args.policy or v7_policies)
        if "all" in names:
            names = v7_policies
        if args.calibration or args.tau_gravity is not None or any(name not in v7_policies for name in names):
            raise ValueError("v7 runs only the two v7 policies and uses no gravity threshold")
        variants = [PolicyVariant(name) for name in names]
    elif args.calibration:
        expected = {"static_hier", "ours_splay_dri"}
        if (
            args.smoke or args.limit not in {None, CALIBRATION_SIZE} or args.tau_gravity is not None
            or args.policy is not None and set(args.policy) != expected
            or llm_config["model_name"] != CALIBRATION_MODEL
            or not llm_config.get("direct_connection")
        ):
            raise ValueError("Stage 0 requires DeepSeek-V4-Flash direct and exactly Static-Hier plus Ours")
        if not args.prepare_constraints and not (
            search_api_base or os.getenv("SERPER_API_KEY")
        ):
            raise ValueError("Stage 0 requires SEARCH_API_BASE or SERPER_API_KEY for live retrieval")
        variants = [PolicyVariant("static_hier"), PolicyVariant("ours_splay_dri")]
    else:
        variants = _variants(args, criteria["tau_gravity"])
    dataset = DATASETS["deepresearch"] if args.smoke else DATASETS.get(args.dataset, Path(args.dataset))
    if args.calibration:
        dataset = CALIBRATION_DATA
    samples = load_samples(dataset)
    if args.final_test:
        reject_calibration_overlap([sample.query for sample in samples], CALIBRATION_MANIFEST)
    if args.calibration:
        reserved = json.loads(CALIBRATION_MANIFEST.read_text(encoding="utf-8"))["calibration_fingerprints"]
        if len(samples) != CALIBRATION_SIZE or {question_fingerprint(sample.query) for sample in samples} != set(reserved):
            raise ValueError("Stage 0 dataset does not match the reserved calibration questions")
    if args.smoke:
        samples = [sample for sample in samples if sample.id == SAMPLE_ID]
        if len(samples) != 1:
            raise ValueError("Missing bundled L3 smoke sample")
    if args.limit is not None:
        samples = samples[:args.limit]
    offline = args.smoke and not args.live
    if offline and args.prepare_constraints:
        raise ValueError("Constraint preprocessing requires a live evaluator")
    dataset_name = args.dataset_name or (
        "deepresearch_9k" if dataset.resolve() in {DATASETS["deepresearch"], CALIBRATION_DATA}
        else "browsecomp" if dataset.resolve() == DATASETS["browsecomp"] else dataset.stem
    )
    model_name = "offline-fixture" if offline else llm_config["model_name"].removeprefix("openai/")
    encoding = metrics_config.get("tokenizer_encoding", "cl100k_base")
    tracker = MetricsTracker(tokenizer_encoding=encoding)
    console = Console()
    slots = asyncio.Semaphore(concurrency)
    errors = []
    rows = []
    episode_telemetry = []
    step_telemetry = []
    resumed = {}
    if args.resume_from:
        if not args.calibration or args.prepare_constraints:
            raise ValueError("--resume-from is supported for live Stage 0 runs")
        prior = json.loads((args.resume_from / "run.json").read_text(encoding="utf-8"))
        prior["inversion_criteria"] = {**feature_defaults, **prior.get("inversion_criteria", {})}
        expected = {
            "llm_model": llm_config["model_name"], "max_steps": max_steps,
            "inversion_criteria": criteria, "sample_ids": [sample.id for sample in samples],
            "policies": [asdict(variant) for variant in variants],
        }
        if prior.get("free_search_v2", False) != free_search_v2 or (
            prior.get("search_provider", "serper") != search_provider
        ) or any(
            prior.get(key) != value for key, value in expected.items()
        ):
            raise ValueError("The prior run used a different calibration protocol")
        for line in (args.resume_from / "traces.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if "constraint_judgments" in entry:
                identity = entry["run"]
                resumed[identity["sample_id"], identity["name"]] = entry
    base_path = args.results_dir or Path(experiment["results_dir"])
    base_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_dir = Path(mkdtemp(prefix=f"{timestamp}-", dir=base_path)).resolve()
    console.print(f"Results directory {results_dir}", markup=False)

    if resumed:
        console.print(f"Reusing {len(resumed)} completed episodes", markup=False)

    async with AsyncExitStack() as resources:
        if offline:
            fixture = SmokeSingleLLM if clean_single else SmokeV8LLM if v8 else SmokeV7LLM if v7 else SmokeLLM
            llm, web = fixture(), SmokeWeb()
        else:
            llm = LLMEngine(**llm_config)
            resources.push_async_callback(llm.aclose)
            if not args.prepare_constraints:
                web = await resources.enter_async_context(
                    WebEnvironment(**config["sandbox"], tokenizer_encoding=encoding)
                )
        judge_config = config.get("judge_llm")
        judge = llm
        if judge_config and not offline:
            judge = LLMEngine(**{**llm_config, **judge_config})
            resources.push_async_callback(judge.aclose)
        constraints_by_id = (
            {sample.id: sample.atomic_constraints or sample.global_constraints or [sample.query]
             for sample in samples}
            if offline or v8 or clean_single else await prepare_atomic_constraints(dataset, samples, judge, slots)
        )
        if args.prepare_constraints:
            console.print(f"Prepared {len(constraints_by_id)} questions in {dataset}", markup=False)
            return results_dir
        metrics = (
            None if clean_single and not single_bge
            else SmokeMetrics() if offline and not args.real_metrics
            else await asyncio.to_thread(GPUMetrics, **metrics_config)
        )

        (results_dir / "run.json").write_text(json.dumps({
            "dataset": str(dataset.resolve()),
            "sample_ids": [sample.id for sample in samples],
            "policies": [asdict(variant) for variant in variants],
            "offline_smoke": offline,
            "llm_model": "offline-fixture" if offline else llm_config["model_name"],
            "cache_strategy": "read_through",
            "search_provider": "offline-fixture" if offline else search_provider,
            "free_search_v2": free_search_v2,
            "mechanism_goal_gravity": criteria["mechanism_goal_gravity"],
            "mechanism_anti_bridge": criteria["mechanism_anti_bridge"],
            "mechanism_hotfix_v5": criteria.get("mechanism_hotfix_v5", not skip_drift_judge),
            "tau_relay": criteria.get("m_relay_threshold", criteria.get("tau_relay", 0.72)),
            "tau_gravity": criteria.get("tau_gravity"),
            **({"policy_family": "v7",
                "policy_version": v7_version or ("7.1" if "tau_loss_sem" in criteria else "7.0"),
                **({"tau_loss_sem": criteria["tau_loss_sem"]} if "tau_loss_sem" in criteria
                   else {"tau_loss": criteria["tau_loss"]}),
                "goal_drift_judged": False, "initial_tree_depth": criteria.get("tree_depth", 2),
                **({"oracle_enabled": criteria.get("oracle_enabled", False),
                    "trigger_mode": criteria.get("trigger_mode", "selective")} if v7_version else {})} if v7 else {}),
            **({"policy_family": "v8", "policy_version": "8.4", "goal_drift_judged": False,
                "max_total_llm_calls": max_steps, "max_rounds": experiment["max_rounds"],
                "max_dri_steps": experiment["max_dri_steps"],
                "evidence_min_similarity": experiment["evidence_min_similarity"]} if v8 else {}),
            **({"policy_family": "single_react",
                "policy_version": ("7.5" if single_v75 else "7.3.1" if symmetric_single
                                   else "clean-v2-bge" if single_bge else "clean-v2"),
                "goal_drift_judged": False, "llm_temperature": llm_config["temperature"],
                "bge_pruning_enabled": single_bge,
                **({"evidence_budget": experiment["evidence_budget"]} if single_bge else {}),
                **({"symmetric_context": True, "history_steps": experiment["history_steps"],
                    "oracle_enabled": False} if symmetric_single else {}),
                "max_context_tokens": experiment["max_context_tokens"]} if clean_single else {}),
            "llm_max_tokens": llm_config["max_tokens"],
            "llm_timeout": llm_config["timeout"],
            "llm_num_retries": llm_config.get("num_retries", 0),
            "webpage_timeout_seconds": config["sandbox"].get("webpage_timeout", 25.0),
            "race_webpage_proxy": config["sandbox"].get("race_webpage_proxy", False),
            "metrics": "unused" if metrics is None else (
                "offline-fixture" if isinstance(metrics, SmokeMetrics) else metrics_config
            ),
            "max_steps": max_steps,
            "inversion_criteria": criteria,
            "requests_per_minute": llm_config.get("requests_per_minute"),
            "resume_from": str(args.resume_from) if args.resume_from else None,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        policies = {}
        for variant in variants:
            if clean_single:
                policies[variant] = SingleReActPolicy(
                    llm, web, metrics, prompts, clean=True, show_tree=False, tokenizer_encoding=encoding,
                    bge_pruning_enabled=single_bge, evidence_budget=experiment.get("evidence_budget", 3500),
                    symmetric_context=symmetric_single, history_steps=experiment.get("history_steps", 5),
                    research_protocol_v75=single_v75,
                    max_steps=max_steps, max_context_tokens=experiment["max_context_tokens"],
                )
                continue
            if v8:
                policies[variant] = OursV8(
                    llm, web, metrics, tokenizer_encoding=encoding, max_total_llm_calls=max_steps,
                    max_rounds=experiment["max_rounds"], max_dri_steps=experiment["max_dri_steps"],
                    evidence_min_similarity=experiment["evidence_min_similarity"],
                )
                continue
            if v7:
                policies[variant] = v7_policies[variant.name](
                    llm, web, metrics, prompts, max_steps=max_steps, tokenizer_encoding=encoding,
                    **config["inversion_criteria"],
                )
                continue
            thresholds = criteria if variant.tau_gravity is None else {
                **criteria, "tau_gravity": variant.tau_gravity,
            }
            policies[variant] = POLICIES[variant.name](
                llm, web, metrics, prompts, console=console, show_tree=not args.quiet_tree,
                tokenizer_encoding=encoding, max_steps=max_steps, entity_metrics=metrics,
                shadow_report_metrics=args.calibration and variant.name == "static_hier", **thresholds,
            )

        async def episode(sample: BenchmarkSample, variant: PolicyVariant):
            trace = None
            try:
                constraints = constraints_by_id[sample.id]
                saved = resumed.get((sample.id, variant.name))
                if saved is not None:
                    payload = saved["trace"].copy()
                    steps = [
                        StepTrace(**{**step, "role": AgentRole(step["role"])})
                        for step in payload.pop("steps")
                    ]
                    transitions = [TransitionTrace(**event) for event in payload.pop("transitions")]
                    trace = EpisodeTrace(**payload, steps=steps, transitions=transitions)
                    if trace.query != sample.query or trace.global_constraints != constraints:
                        raise ValueError("The prior trace has a different question or constraint cache")
                    judgments = [
                        ConstraintJudgment.model_validate(item) for item in saved["constraint_judgments"]
                    ]
                else:
                    async with slots:
                        started = perf_counter()
                        trace = await policies[variant].run_episode(
                            sample.query, sample.ground_truth, global_constraints=constraints,
                        )
                        if skip_drift_judge:
                            judgments = None
                        elif offline:
                            judgments = [
                                ConstraintJudgment(
                                    constraint_id=index,
                                    late_aligned=True if any(
                                        step.step > len(trace.steps) // 2 and step.applied and step.action_type == "TOOL_CALL"
                                        for step in trace.steps
                                    ) else None,
                                    final_satisfied=trace.final_answer is not None,
                                )
                                for index in range(1, len(constraints) + 1)
                            ]
                        else:
                            judgments = await judge_goal_drift(
                                trace, judge, late_after_step=len(trace.steps) // 2,
                            )
                        trace.total_wall_time_sec = perf_counter() - started
                row = tracker.assess(
                    trace, sample_id=sample.id, policy_label=variant.name,
                    tau_gravity=variant.tau_gravity, constraint_judgments=judgments,
                )
                return sample.id, variant, trace, row, judgments, None
            except Exception as error:
                return sample.id, variant, trace, None, None, f"{type(error).__name__}: {error}"

        samples_by_id = {sample.id: sample for sample in samples}
        pending = [
            asyncio.create_task(episode(sample, variant))
            for sample in samples for variant in variants
        ]
        try:
            with (results_dir / "traces.jsonl").open("w", encoding="utf-8") as output:
                for task in asyncio.as_completed(pending):
                    sample_id, variant, trace, row, judgments, error = await task
                    identity = {"sample_id": sample_id, **asdict(variant)}
                    if trace is not None:
                        entry = {"run": identity, "trace": asdict(trace)}
                        if judgments is not None:
                            entry["constraint_judgments"] = [item.model_dump() for item in judgments]
                        elif skip_drift_judge and error is None:
                            entry["constraint_judgments"] = []
                        output.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        output.flush()
                    if error is not None:
                        errors.append({**identity, "error": error})
                        console.print(f"{sample_id} {variant.name} failed | {error}", markup=False)
                    else:
                        sample = samples_by_id[sample_id]
                        episode_summary, steps = paper_telemetry(
                            trace, tracker, row, judgments, dataset=dataset_name,
                            difficulty=sample.difficulty_level, model=model_name,
                        )
                        summary_data = episode_summary.model_dump()
                        step_data = [step.model_dump() for step in steps]
                        identity_fields = {"run_id": results_dir.name, "tau_gravity": variant.tau_gravity}
                        paper_entry = {
                            **identity_fields, "episode_summary": summary_data,
                            "steps": step_data,
                            "atomic_constraints": trace.global_constraints,
                            "constraint_judgments": [item.model_dump() for item in (judgments or ())],
                        }
                        if (sample_id, variant.name) not in resumed:
                            partition = base_path.joinpath(*(
                                quote(part, safe="").replace(".", "%2E") if part in {".", ".."}
                                else quote(part, safe="")
                                for part in (model_name, dataset_name, episode_summary.policy_name)
                            ))
                            partition.mkdir(parents=True, exist_ok=True)
                            with (partition / "telemetry.jsonl").open("a", encoding="utf-8") as log:
                                log.write(json.dumps(paper_entry, ensure_ascii=False, allow_nan=False) + "\n")
                        episode_telemetry.append({**identity_fields, **summary_data})
                        step_identity = {key: summary_data[key] for key in (
                            "task_id", "dataset", "difficulty_level", "model_name", "policy_name",
                        )}
                        step_telemetry.extend(
                            {**identity_fields, **step_identity, **step} for step in step_data
                        )
                        rows.append(row)
                        console.print(
                            f"{sample_id} {variant.name} | "
                            f"{len(trace.steps)} steps | {len(trace.transitions)} handoffs",
                            markup=False,
                        )
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    if errors:
        (results_dir / "errors.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    if rows:
        rows.sort(key=lambda row: (row.policy, -1 if row.tau_gravity is None else row.tau_gravity, row.sample_id))
        pl.DataFrame(episode_telemetry, schema_overrides={"tau_gravity": pl.Float64}).write_parquet(
            results_dir / "telemetry_episodes.parquet"
        )
        steps_frame = pl.DataFrame(step_telemetry, schema_overrides={
            **dict.fromkeys((
                "tau_gravity", "mean_token_logprob", "relay_score_m",
                "gravity_shift_delta_i", "lossy_compression_ratio",
            ), pl.Float64),
            "oracle_verdict": pl.String, "inversion_edge": pl.String, "webpage_route": pl.String, "cache_hit": pl.Boolean,
        })
        steps_frame.write_parquet(results_dir / "telemetry_steps.parquet")
        if args.calibration:
            export_distributions(
                steps_frame, results_dir, tau_relay=criteria["tau_relay"],
                tau_gravity=criteria["tau_gravity"],
            )
        summary = tracker.export(rows, results_dir)
        _plot_sweep(summary, results_dir / "tau_sweep.png")
    if errors:
        raise RuntimeError(f"{len(errors)} episode(s) failed. See {results_dir / 'errors.json'}")
    return results_dir


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = _parser().parse_args()
    try:
        asyncio.run(run(args))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
