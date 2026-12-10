"""Episode-level research metrics and reproducible tabular summaries."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import tiktoken
from pydantic import BaseModel

from src.eval.evaluator import ConstraintJudgment, _validate_judgments, judge_goal_drift, split_query_constraints

if TYPE_CHECKING:
    from src.policies.base import EpisodeTrace, StepTrace, TransitionTrace


_COMMUNICATION_ACTIONS = {"DELEGATE", "REPORT_UP", "CONSULT_ORACLE"}


@dataclass(frozen=True)
class EpisodeMetrics:
    sample_id: str
    policy: str
    tau_gravity: float | None
    answered: bool
    exact_match: float
    relaxed_em: float
    token_f1: float
    canonical_answer: str | None
    containment_match: float
    steps: int
    prompt_tokens: int
    completion_tokens: int
    tool_tokens: int
    observation_tokens: int
    communication_tokens: int
    acr: float | None
    webpage_captures: int
    retained_webpage_captures: int | None
    context_fidelity: float | None
    constraints: int
    late_constraints_assessed: int
    goal_drift_rate: float | None
    late_goal_drift_rate: float | None
    final_goal_drift_rate: float | None
    inversions: int
    handoffs: int
    ping_pong_count: int
    ping_pong_rate: float | None

    @property
    def accuracy(self) -> float:
        """Backward-compatible alias for the decoupled strict EM column."""
        return self.exact_match

    @property
    def f1(self) -> float:
        """Backward-compatible alias for the decoupled token F1 column."""
        return self.token_f1


_EPISODE_SCHEMA = {
    "sample_id": pl.String,
    "policy": pl.String,
    "tau_gravity": pl.Float64,
    "answered": pl.Boolean,
    "exact_match": pl.Float64,
    "relaxed_em": pl.Float64,
    "token_f1": pl.Float64,
    "canonical_answer": pl.String,
    "containment_match": pl.Float64,
    "steps": pl.Int64,
    "prompt_tokens": pl.Int64,
    "completion_tokens": pl.Int64,
    "tool_tokens": pl.Int64,
    "observation_tokens": pl.Int64,
    "communication_tokens": pl.Int64,
    "acr": pl.Float64,
    "webpage_captures": pl.Int64,
    "retained_webpage_captures": pl.Int64,
    "context_fidelity": pl.Float64,
    "constraints": pl.Int64,
    "late_constraints_assessed": pl.Int64,
    "goal_drift_rate": pl.Float64,
    "late_goal_drift_rate": pl.Float64,
    "final_goal_drift_rate": pl.Float64,
    "inversions": pl.Int64,
    "handoffs": pl.Int64,
    "ping_pong_count": pl.Int64,
    "ping_pong_rate": pl.Float64,
}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


_ARTICLES = {"a", "an", "the"}


def _answer_tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"\d+(?:[.,]\d+)+|[^\W_]+|[+#%]", value)


def _normalized_answer(text: str) -> list[str]:
    return [token for token in _answer_tokens(text) if token not in _ARTICLES]


def _contains_answer(prediction: list[str], reference: list[str]) -> bool:
    if not reference or len(reference) > len(prediction):
        return False
    width = len(reference)
    return any(
        prediction[index:index + width] == reference
        for index in range(len(prediction) - width + 1)
    )


def _answer_scores(
    answer: str | None, ground_truth: str | list[str],
) -> tuple[float, float, float]:
    """Return independent (exact_match, token_f1, containment_match) scores.

    Containment is reported separately: it never promotes exact_match and never
    overwrites the bag-of-token F1.
    """
    if not answer:
        return 0.0, 0.0, 0.0
    prediction = _normalized_answer(answer)
    if not prediction:
        return 0.0, 0.0, 0.0
    aliases = [ground_truth] if isinstance(ground_truth, str) else ground_truth
    scores = []
    counts = Counter(prediction)
    for alias in aliases:
        reference = _normalized_answer(alias)
        if not reference:
            continue
        overlap = sum((counts & Counter(reference)).values())
        exact = float(prediction == reference)
        f1 = 2 * overlap / (len(prediction) + len(reference))
        containment = float(
            _contains_answer(prediction, reference)
            or _contains_answer(reference, prediction)
        )
        scores.append((exact, f1, containment))
    return (
        max((exact for exact, _, _ in scores), default=0.0),
        max((f1 for _, f1, _ in scores), default=0.0),
        max((containment for _, _, containment in scores), default=0.0),
    )


_RELAXED_ALIASES = (
    {"united states", "usa", "us", "united states of america", "america"},
    {"united kingdom", "uk", "britain", "great britain", "england"},
    {"soviet union", "ussr"},
    {"new york city", "nyc", "new york"},
    {"los angeles", "la"},
)
# Deterministic entity-type abbreviations that must not be penalised.
_RELAXED_ABBREV = {
    "fc": "football club",
    "inc": "incorporated",
    "corp": "corporation",
    "co": "company",
    "univ": "university",
    "st": "saint",
    "usa": "united states",
    "uk": "united kingdom",
}


def _expand_abbreviations(tokens: list[str]) -> list[str]:
    """Expand dotted/split abbreviations such as F.C. -> football club."""
    merged: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if len(token) == 1 and token.isalpha():
            run = []
            while index < len(tokens) and len(tokens[index]) == 1 and tokens[index].isalpha():
                run.append(tokens[index])
                index += 1
            joined = "".join(run)
            merged.extend(_RELAXED_ABBREV.get(joined, joined).split())
            continue
        core = token.rstrip(".")
        merged.extend(_RELAXED_ABBREV.get(core, token).split())
        index += 1
    return merged


def _answer_relaxed_em(
    answer: str | None, ground_truth: str | list[str],
    *, exact: float, f1: float, containment: float,
) -> float:
    """Deterministic relaxed EM for semantically equivalent surface forms.

    Covers three documented cases without an LLM call: canonical entity aliases,
    parenthetical year/state additions, and high-overlap containment answers.
    Strict EM is never modified; this is a separate reporting column.
    """
    if exact >= 1.0 or not answer:
        return float(exact >= 1.0)
    # Word-order-independent equality and high-overlap containment are explicit
    # deterministic equivalences ("7 January 1995" vs "January 7, 1995";
    # "Orlando, Florida" vs "Orlando").
    if f1 >= 0.99 or (containment >= 1.0 and f1 >= 0.5):
        return 1.0
    prediction = _normalized_answer(answer)
    aliases = [ground_truth] if isinstance(ground_truth, str) else ground_truth
    for alias in aliases:
        reference = _normalized_answer(alias)
        if not prediction or not reference:
            continue
        pred_tokens = _expand_abbreviations(prediction)
        ref_tokens = _expand_abbreviations(reference)
        if Counter(pred_tokens) == Counter(ref_tokens):
            return 1.0
        pred_set, ref_set = set(pred_tokens), set(ref_tokens)
        if pred_set == ref_set:
            return 1.0
        if pred_set <= ref_set or ref_set <= pred_set:
            shorter, longer = (pred_set, ref_set) if len(pred_set) <= len(ref_set) else (ref_set, pred_set)
            if shorter and all(
                any(token == other or token in other or other in token for other in longer)
                for token in shorter
            ):
                return 1.0
        for group in _RELAXED_ALIASES:
            group_keys = {" ".join(sorted(_normalized_answer(alias))) for alias in group}
            if " ".join(sorted(pred_set)) in group_keys and " ".join(sorted(ref_set)) in group_keys:
                return 1.0
    return 0.0


def _captures(trace: "EpisodeTrace") -> tuple[int, int | None]:
    captures = {
        step.step: (step.payload.strip(), step.observation)
        for step in trace.steps
        if (
            step.applied
            and step.error is None
            and step.action_type == "TOOL_CALL"
            and step.target == "read_webpage"
            and step.webpage_route != "snippet"
            and step.observation
        )
    }
    total = len(set(captures.values()))
    if trace.final_answer is None:
        return total, None
    retained = {
        captures[step] for step in trace.final_dri_observation_steps if step in captures
    }
    return total, len(retained)


def _ping_pongs(transitions: Sequence["TransitionTrace"]) -> int:
    last_owner_by_pair: dict[frozenset[str], str] = {}
    count = 0
    for change in transitions:
        pair = frozenset((change.old_dri_id, change.new_dri_id))
        if last_owner_by_pair.get(pair) == change.old_dri_id:
            count += 1
        last_owner_by_pair[pair] = change.new_dri_id
    return count


def _latex(value: str) -> str:
    escapes = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(escapes.get(character, character) for character in value)


def _write_latex(summary: pl.DataFrame, path: Path) -> None:
    headers = {
        "policy": "Policy",
        "tau_gravity": r"$\tau_{\mathrm{gravity}}$",
        "episodes": "$N$",
        "exact_match": "Strict EM",
        "relaxed_em": "Relaxed EM",
        "token_f1": "Token F1",
        "containment_match": "Contain",
        "acr": "ACR",
        "context_fidelity": "Fidelity",
        "goal_drift_rate": "Drift",
        "inversions": "Inversions",
        "handoffs": "Handoffs",
        "ping_pong_rate": "Ping-pong",
    }
    end_row = r" \\"
    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\toprule",
        " & ".join(headers.values()) + end_row,
        r"\midrule",
    ]
    for row in summary.select(list(headers)).iter_rows():
        cells = [
            "--" if value is None else f"{value:.3f}" if isinstance(value, float) else _latex(str(value))
            for value in row
        ]
        lines.append(" & ".join(cells) + end_row)
    lines.extend((r"\bottomrule", r"\end{tabular}", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


class MetricsTracker:
    """Score structured traces and export episode and policy-level measurements."""

    def __init__(self, tokenizer_encoding: str = "cl100k_base") -> None:
        self.tokenizer = tiktoken.get_encoding(tokenizer_encoding)

    def assess(
        self,
        trace: "EpisodeTrace",
        *,
        sample_id: str,
        policy_label: str | None = None,
        tau_gravity: float | None = None,
        constraint_judgments: Sequence[ConstraintJudgment] | None = None,
    ) -> EpisodeMetrics:
        tool_tokens = observation_tokens = communication_tokens = 0
        for step in trace.steps:
            if not step.applied:
                continue
            if step.action_type == "TOOL_CALL":
                tool_tokens += len(self.tokenizer.encode_ordinary(step.payload))
                if step.observation is not None and step.error is None:
                    observation_tokens += len(self.tokenizer.encode_ordinary(step.observation))
            elif step.action_type in _COMMUNICATION_ACTIONS:
                communication_tokens += len(self.tokenizer.encode_ordinary(step.payload))

        canonical_answer = trace.final_canonical_answer or trace.final_answer
        exact_match, token_f1, containment = _answer_scores(canonical_answer, trace.ground_truth)
        relaxed = _answer_relaxed_em(
            canonical_answer, trace.ground_truth,
            exact=exact_match, f1=token_f1, containment=containment,
        )
        captures, retained = _captures(trace)
        inversions = [] if trace.policy in {"flat_swarm", "meta_router"} else trace.transitions
        ping_pongs = _ping_pongs(inversions)
        constraints = len(trace.global_constraints)
        late_assessed = 0
        drift_rate = late_drift = final_drift = None
        if constraint_judgments is not None:
            judgments = _validate_judgments(constraint_judgments, constraints)
            late_assessed = sum(item.late_aligned is not None for item in judgments)
            # v5.3: anchor drift on whether the final answer actually hits the target
            # entity/constraint. Relying on the judge's final_satisfied alone let a
            # wrong entity satisfy "implicit" requirements and produced the inverted
            # ranking (low-accuracy variants showing low drift).
            answer_hit = relaxed >= 1.0
            final_drift = 0.0 if answer_hit else _ratio(
                sum(not item.final_satisfied for item in judgments), constraints,
            )
            late_drift = _ratio(sum(item.late_aligned is False for item in judgments), late_assessed)
            drift_rate = _ratio(
                sum(
                    item.late_aligned is False
                    or (not answer_hit and not item.final_satisfied)
                    for item in judgments
                ),
                constraints,
            )

        return EpisodeMetrics(
            sample_id=sample_id,
            policy=policy_label or trace.policy,
            tau_gravity=tau_gravity,
            answered=trace.final_answer is not None,
            exact_match=exact_match,
            relaxed_em=relaxed,
            token_f1=token_f1,
            canonical_answer=canonical_answer,
            containment_match=containment,
            steps=len(trace.steps),
            prompt_tokens=sum(step.prompt_tokens + step.oracle_prompt_tokens for step in trace.steps),
            completion_tokens=sum(step.completion_tokens + step.oracle_completion_tokens for step in trace.steps),
            tool_tokens=tool_tokens,
            observation_tokens=observation_tokens,
            communication_tokens=communication_tokens,
            acr=_ratio(tool_tokens + observation_tokens, communication_tokens),
            webpage_captures=captures,
            retained_webpage_captures=retained,
            context_fidelity=_ratio(retained, captures) if retained is not None else None,
            constraints=constraints,
            late_constraints_assessed=late_assessed,
            goal_drift_rate=drift_rate,
            late_goal_drift_rate=late_drift,
            final_goal_drift_rate=final_drift,
            inversions=len(inversions),
            handoffs=len(trace.transitions),
            ping_pong_count=ping_pongs,
            ping_pong_rate=_ratio(ping_pongs, len(inversions)),
        )

    @staticmethod
    def export(rows: Sequence[EpisodeMetrics], results_dir: str | Path) -> pl.DataFrame:
        destination = Path(results_dir)
        destination.mkdir(parents=True, exist_ok=True)
        episodes = pl.DataFrame([asdict(row) for row in rows], schema=_EPISODE_SCHEMA)
        communication = pl.col("communication_tokens").sum()
        inversions = pl.col("inversions").sum()
        summary = episodes.group_by("policy", "tau_gravity").agg(
            pl.len().alias("episodes"),
            pl.col("exact_match", "relaxed_em", "token_f1", "containment_match").mean(),
            pl.when(communication > 0)
            .then((pl.col("tool_tokens").sum() + pl.col("observation_tokens").sum()) / communication)
            .alias("acr"),
            pl.col(
                "context_fidelity", "goal_drift_rate", "late_goal_drift_rate", "final_goal_drift_rate",
                "inversions", "handoffs", "ping_pong_count",
            ).mean(),
            pl.when(inversions > 0)
            .then(pl.col("ping_pong_count").sum() / inversions)
            .alias("ping_pong_rate"),
        ).sort("policy", "tau_gravity")
        episodes.write_csv(destination / "episodes.csv")
        summary.write_csv(destination / "summary.csv")
        _write_latex(summary, destination / "summary.tex")
        return summary


class StepTelemetry(BaseModel):
    step_idx: int
    active_node_id: str
    active_node_role: str
    current_root_id: str
    action_type: str
    action_prompt_tokens: int
    action_completion_tokens: int
    env_observation_tokens: int
    comm_prompt_tokens: int
    comm_completion_tokens: int
    mean_token_logprob: float | None
    relay_score_m: float | None
    gravity_shift_delta_i: float | None
    lossy_compression_ratio: float | None
    triggered_inversion: bool = False
    inversion_edge: str | None = None
    oracle_intervened: bool = False
    oracle_verdict: str | None = None
    total_unique_entities_in_graph: int
    root_accessible_entities: int
    step_context_fidelity: float
    llm_api_latency_ms: float
    webpage_route: str | None = None
    cache_hit: bool | None = None
    search_backend: str | None = None
    canonical_answer: str | None = None
    sandbox_io_latency_ms: float
    gpu_metrics_latency_ms: float


class EpisodeSummary(BaseModel):
    task_id: str
    dataset: str
    difficulty_level: str
    model_name: str
    policy_name: str
    is_success: bool
    f1_score: float
    total_steps: int
    total_action_tokens: int
    total_comm_tokens: int
    total_tokens: int
    acr_ratio: float
    inversion_count: int
    ping_pong_count: int
    final_dri_specialty: str
    final_context_fidelity: float
    atomic_constraints_total: int
    atomic_constraints_satisfied: int | None
    goal_drift_rate: float | None
    avg_gpu_metrics_ms: float
    total_wall_time_sec: float


def paper_telemetry(
    trace: "EpisodeTrace", tracker: MetricsTracker, row: EpisodeMetrics,
    judgments: Sequence[ConstraintJudgment] | None, *, dataset: str, difficulty: str, model: str,
) -> tuple[EpisodeSummary, list[StepTelemetry]]:
    aliases = {
        "ours_splay_dri": "ours", "single_react": "single", "wo_oracle": "ablation_wo_oracle",
        "wo_quant_metric": "ablation_wo_quant_metric", "tau_sweep": "ablation_tau_sweep",
    }
    inversions = {} if trace.policy in {"flat_swarm", "meta_router"} else {
        event.step: event for event in trace.transitions
    }
    steps = []
    for record in trace.steps:
        action = record.action_type == "TOOL_CALL"
        comm = record.action_type in _COMMUNICATION_ACTIONS
        event = inversions.get(record.step)
        steps.append(StepTelemetry(
            step_idx=record.step,
            active_node_id=record.node_id,
            active_node_role=record.role.value,
            current_root_id=record.current_root_id,
            action_type=record.action_type,
            action_prompt_tokens=record.prompt_tokens if action else 0,
            action_completion_tokens=record.completion_tokens if action else 0,
            env_observation_tokens=len(tracker.tokenizer.encode_ordinary(record.observation or "")),
            comm_prompt_tokens=(record.prompt_tokens if comm else 0) + record.oracle_prompt_tokens,
            comm_completion_tokens=(record.completion_tokens if comm else 0) + record.oracle_completion_tokens,
            mean_token_logprob=record.mean_token_logprob,
            relay_score_m=record.relay_score,
            gravity_shift_delta_i=record.gravity_shift,
            lossy_compression_ratio=record.lossy_compression_ratio,
            triggered_inversion=event is not None,
            inversion_edge=(
                f"{event.old_dri_id} -> {event.new_dri_id} inverted to "
                f"{event.new_dri_id} -> {event.old_dri_id}" if event else None
            ),
            oracle_intervened=record.oracle_verdict is not None or record.applied and (
                record.action_type == "CONSULT_ORACLE"
                or (record.role.value == "GLOBAL_ALIGNMENT_ORACLE" and record.action_type == "REPORT_UP")
            ),
            oracle_verdict=record.oracle_verdict,
            total_unique_entities_in_graph=record.total_unique_entities_in_graph,
            root_accessible_entities=record.root_accessible_entities,
            step_context_fidelity=record.root_accessible_entities / max(1, record.total_unique_entities_in_graph),
            llm_api_latency_ms=record.llm_api_latency_ms,
            sandbox_io_latency_ms=record.sandbox_io_latency_ms,
            webpage_route=record.webpage_route,
            cache_hit=record.cache_hit,
            search_backend=record.search_backend,
            canonical_answer=record.canonical_answer,
            gpu_metrics_latency_ms=record.gpu_metrics_latency_ms,
        ))
    action_tokens = sum(
        s.action_prompt_tokens + s.action_completion_tokens + s.env_observation_tokens for s in steps
    )
    comm_tokens = sum(s.comm_prompt_tokens + s.comm_completion_tokens for s in steps)
    satisfied = (
        sum(j.final_satisfied and j.late_aligned is not False for j in judgments)
        if judgments is not None else None
    )
    return EpisodeSummary(
        task_id=row.sample_id, dataset=dataset, difficulty_level=difficulty, model_name=model,
        policy_name=aliases.get(trace.policy, trace.policy), is_success=bool(row.exact_match),
        f1_score=row.token_f1, total_steps=len(steps), total_action_tokens=action_tokens,
        total_comm_tokens=comm_tokens,
        total_tokens=row.prompt_tokens + row.completion_tokens + sum(s.env_observation_tokens for s in steps),
        acr_ratio=action_tokens / max(1, comm_tokens),
        inversion_count=row.inversions, ping_pong_count=row.ping_pong_count,
        final_dri_specialty=trace.final_dri_specialty if trace.final_answer is not None else "",
        final_context_fidelity=steps[-1].step_context_fidelity if steps and trace.final_answer is not None else 0.0,
        atomic_constraints_total=len(trace.global_constraints), atomic_constraints_satisfied=satisfied,
        goal_drift_rate=1 - satisfied / max(1, len(trace.global_constraints)) if satisfied is not None else None,
        avg_gpu_metrics_ms=sum(s.gpu_metrics_latency_ms for s in steps) / max(1, len(steps)),
        total_wall_time_sec=trace.total_wall_time_sec,
    ), steps
