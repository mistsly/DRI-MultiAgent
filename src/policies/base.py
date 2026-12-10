"""Shared episode runner and trace contract for web research policies."""

import asyncio
import json
from statistics import mean
from time import perf_counter
from collections import defaultdict
from dataclasses import dataclass, field

import tiktoken
from rich.console import Console
from rich.tree import Tree

from src.core.gpu_metrics import GPUMetrics
from src.core.node import AgentNode
from src.core.tree_manager import TreeManager
from src.llm_engine import LLMEngine
from src.sandbox.web_env import WebEnvironment, WebToolError
from src.schemas import AgentAction, AgentRole, FinalAnswerAction, GoalResidual, StepLLMResult


_EVIDENCE_GATE_REJECTION = (
    "REJECTED: You cannot commit a FINAL_ANSWER without gathering external evidence "
    "and delegating at least one verification step to an IC sub-agent. "
    "Use TOOL_CALL (search_web) or DELEGATE first."
)
_MIN_ENV_OBSERVATIONS = 2
_MIN_IC_REPORTS = 1


@dataclass
class StepTrace:
    step: int
    node_id: str
    role: AgentRole
    action_type: str
    target: str | None
    payload: str
    thought: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    observation: str | None = None
    error: str | None = None
    applied: bool = True
    source: str = "agent"
    report_step: int | None = None
    relay_score: float | None = None
    gravity_shift: float | None = None
    current_root_id: str = ""
    mean_token_logprob: float | None = None
    lossy_compression_ratio: float | None = None
    oracle_verdict: str | None = None
    oracle_missing_constraints: list[str] = field(default_factory=list)
    oracle_feedback: str | None = None
    oracle_violation_kind: str | None = None
    oracle_evidence_quote: str | None = None
    web_evidence_prompt_tokens: int | None = None
    oracle_prompt_tokens: int = 0
    oracle_completion_tokens: int = 0
    total_unique_entities_in_graph: int = 0
    root_accessible_entities: int = 0
    llm_api_latency_ms: float = 0.0
    sandbox_io_latency_ms: float = 0.0
    webpage_route: str | None = None
    cache_hit: bool | None = None
    gpu_metrics_latency_ms: float = 0.0
    canonical_answer: str | None = None
    search_backend: str | None = None
    communication_hops: int = 0
    worker_round_trip_hops: int | None = None
    relay_scores_by_worker: dict[str, float] = field(default_factory=dict)
    loss_reference_entities: int | None = None
    loss_sem: float | None = None


@dataclass
class TransitionTrace:
    step: int
    old_dri_id: str
    new_dri_id: str
    reason: str
    relay_score: float | None = None
    gravity_shift: float | None = None
    decision_depth_before: int | None = None
    decision_depth_after: int | None = None


@dataclass
class EpisodeTrace:
    policy: str
    query: str
    ground_truth: str | list[str]
    global_constraints: list[str]
    steps: list[StepTrace] = field(default_factory=list)
    transitions: list[TransitionTrace] = field(default_factory=list)
    final_answer: str | None = None
    final_dri_id: str = ""
    final_dri_specialty: str = ""
    total_wall_time_sec: float = 0.0
    final_dri_observations: list[str] = field(default_factory=list)
    final_dri_observation_steps: list[int] = field(default_factory=list)
    final_canonical_answer: str | None = None
    constraint_checklist: dict | None = None


@dataclass
class EpisodeState:
    tree: TreeManager
    trace: EpisodeTrace
    active_id: str
    observation_steps: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    # The scheduler evaluates the next parent action before applying it.
    pending_report: StepTrace | None = None
    relay_streaks: dict[tuple[str, str], int] = field(default_factory=dict)
    oracle_steps: int = 0
    oracle_reviewed: bool = False
    forced_audit_count: int = 0
    last_inversion_by_pair: dict[frozenset[str], int] = field(default_factory=dict)
    received_ic_report: bool = False
    last_meta_review: int = 0
    entities_by_observation: dict[int, set[str]] = field(default_factory=dict)
    discovered_entities: set[str] = field(default_factory=set)
    reported_observation_counts: dict[str, int] = field(default_factory=dict)
    mid_episode_reviewed: bool = False
    steps_since_promotion: int = 0
    grace_deadline: int | None = None
    failed_urls: set[str] = field(default_factory=set)
    total_env_observations: int = 0
    total_ic_reports: int = 0
    total_delegations: int = 0
    root_tool_calls: int = 0
    ic_tenure: int = 0
    last_inversion_step: int | None = None
    post_inversion_actions: int = 0
    web_evidence_key: tuple[str, str, tuple[int, ...]] | None = None
    web_evidence: dict[int, str] = field(default_factory=dict)


class BasePolicy:
    """Execute protocol actions while a subclass controls ownership changes."""

    name = "base"
    single = False
    oracle_enabled = False
    requires_metrics = False

    def __init__(
        self,
        llm: LLMEngine,
        web: WebEnvironment,
        metrics: GPUMetrics | None,
        prompts: dict[str, str],
        *,
        entity_metrics: GPUMetrics | None = None,
        shadow_report_metrics: bool = False,
        mechanism_hotfix: bool = False,
        mechanism_hotfix_v2: bool = False,
        mechanism_hotfix_v3: bool = False,
        cooldown_steps: int = 4,
        max_steps: int = 30,
        tau_relay: float = 0.72,
        k_consecutive_steps: int = 2,
        tau_gravity: float = 3.5,
        oracle_watchdog_steps: int = 4,
        mid_episode_step: int = 20,
        mid_episode_start_step: int = 18,
        mid_episode_tenure: int = 6,
        grace_steps: int = 4,
        grace_step_cap: int = 34,
        console: Console | None = None,
        show_tree: bool = True,
        max_context_tokens: int = 60_000,
        tokenizer_encoding: str = "cl100k_base",
        # Live runs keep the hard gate on; offline fixtures/handoff unit tests
        # can disable these explicitly.
        evidence_gated_commit: bool = True,
        mechanism_hotfix_v5: bool = True,
        mechanism_goal_gravity: bool = False,
        mechanism_anti_bridge: bool = False,
        mid_episode_oracle_enabled: bool = True,
        final_oracle_hard_only: bool = False,
        dri_prune_web_evidence: bool = False,
        min_inversion_step: int = 9,
        ic_tenure_limit: int = 4,
    ) -> None:
        if min(
            max_steps, k_consecutive_steps, oracle_watchdog_steps, cooldown_steps,
            mid_episode_step, mid_episode_start_step, mid_episode_tenure,
            grace_steps, grace_step_cap, ic_tenure_limit, min_inversion_step,
        ) < 1:
            raise ValueError("Step budgets and consecutive step thresholds must be positive")
        if not 0 <= tau_relay <= 1 or not tau_gravity >= 0:
            raise ValueError("tau_relay must be in [0, 1], and tau_gravity must be non-negative")
        if max_context_tokens < 1:
            raise ValueError("Context token limit must be positive")
        if self.requires_metrics and metrics is None:
            raise ValueError(f"{self.name} requires an initialized GPUMetrics")
        self.llm = llm
        self.web = web
        self.metrics = metrics
        self.mechanism_hotfix_v3 = mechanism_hotfix_v3
        self.mechanism_hotfix_v2 = mechanism_hotfix_v2 or mechanism_hotfix_v3
        self.mechanism_hotfix = mechanism_hotfix or self.mechanism_hotfix_v2
        self.mid_episode_step = mid_episode_step
        self.mid_episode_start_step = mid_episode_start_step
        self.mid_episode_tenure = mid_episode_tenure
        self.grace_steps = grace_steps
        self.grace_step_cap = grace_step_cap
        self.cooldown_steps = cooldown_steps
        self.entity_metrics = entity_metrics
        self.shadow_report_metrics = shadow_report_metrics
        self.prompts = prompts
        self.max_steps = max_steps
        self.tau_relay = tau_relay
        self.k_consecutive_steps = k_consecutive_steps
        self.tau_gravity = tau_gravity
        self.oracle_watchdog_steps = oracle_watchdog_steps
        self.console = (console or Console()) if show_tree else None
        self.max_context_tokens = max_context_tokens
        self.tokenizer = tiktoken.get_encoding(tokenizer_encoding)
        self.evidence_gated_commit = evidence_gated_commit
        self.mechanism_hotfix_v5 = mechanism_hotfix_v5
        self.mechanism_goal_gravity = mechanism_goal_gravity
        self.anti_bridge_prompt = prompts["DRI_ANTI_BRIDGE"].strip() if mechanism_anti_bridge else ""
        self.mid_episode_oracle_enabled = mid_episode_oracle_enabled
        self.final_oracle_hard_only = final_oracle_hard_only
        self.dri_prune_web_evidence = dri_prune_web_evidence
        self.min_inversion_step = min_inversion_step
        self.ic_tenure_limit = ic_tenure_limit

    async def run_episode(
        self,
        query: str,
        ground_truth: str | list[str],
        *,
        global_constraints: list[str] | None = None,
    ) -> EpisodeTrace:
        started = perf_counter()
        constraints = list(global_constraints or [query])
        tree = TreeManager(
            GoalResidual(original_query=query, global_constraints=constraints, subgoals=[]),
            single=self.single,
        )
        trace = EpisodeTrace(self.name, query, ground_truth, constraints)
        state = EpisodeState(tree, trace, tree.root_id)
        step = 1
        limit = self.max_steps
        while step <= limit:
            limit = self._effective_limit(state, limit)
            previous_review = state.last_meta_review
            scheduler_started = perf_counter()
            await self._before_step(state)
            scheduler_ms = (
                (perf_counter() - scheduler_started) * 1000
                if state.last_meta_review != previous_review else 0.0
            )
            if await self._mid_episode_oracle(state, step, limit):
                step += 1
                continue

            in_grace = state.grace_deadline is not None
            if self.mechanism_hotfix_v2:
                force_commit = step >= limit if in_grace else step >= limit - 1
                last_step_commit = step >= limit
            else:
                force_commit = last_step_commit = False
            if force_commit:
                state.active_id = tree.root_id
                state.pending_report = None
            node = tree.nodes[state.active_id]
            if not force_commit and self._watchdog_due(state, node):
                oracle_id = self._oracle_ids(state, node.id)[0]
                record = StepTrace(
                    step, node.id, node.role, "CONSULT_ORACLE", oracle_id,
                    "Review the current research direction and identify unmet constraints.",
                    "The alignment review interval has elapsed.",
                    source="watchdog", llm_api_latency_ms=scheduler_ms,
                )
                trace.steps.append(record)
                await self._dispatch_oracle(state, node, oracle_id, record)
                self._snapshot(state, record)
                step += 1
                continue

            web_evidence = await self._prepare_web_evidence(state, node)
            messages = self._messages(state, node, step, limit=limit, web_evidence=web_evidence)
            use_forced_schema = force_commit and hasattr(self.llm, "complete_forced")
            if use_forced_schema:
                messages = self._forced_commit_messages(messages, state.trace.query)
            elif last_step_commit:
                messages[0]["content"] += (
                    "\nFINAL STEP: Return only reasoning_summary and short_canonical_answer. "
                    "Do not call tools, delegate, or add explanations."
                )
            elif force_commit:
                messages[0]["content"] += (
                    "\nCRITICAL: Step budget reached. You MUST output action_type='FINAL_ANSWER' "
                    "right now with your best concise answer based on all gathered evidence. "
                    "Set canonical_answer to the bare entity or value."
                )
            ic_report_due = self._ic_report_due(state, node)
            if ic_report_due:
                messages = self._forced_report_messages(messages)
                use_forced_schema = False
            api_started = perf_counter()
            if use_forced_schema:
                result = await self.llm.complete_forced(messages)
            else:
                result = await self.llm.complete(
                    messages,
                    response_model=(
                        FinalAnswerAction if force_commit and not ic_report_due
                        else self._response_model(state, node)
                    ),
                )
            if ic_report_due and result.action.action_type != "REPORT_UP":
                result = StepLLMResult(
                    action=self._wrap_as_report_up(result.action, state, node),
                    token_logprobs=result.token_logprobs,
                    logprobs_fallback=result.logprobs_fallback,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                )
            action = result.action
            record = StepTrace(
                step, node.id, node.role, action.action_type, action.target,
                action.payload, action.thought, result.prompt_tokens, result.completion_tokens,
            )
            record.canonical_answer = (
                (getattr(action, "canonical_answer", None) or "").strip() or None
            )
            if web_evidence is not None:
                record.web_evidence_prompt_tokens = sum(
                    len(self.tokenizer.encode_ordinary(span)) for span in web_evidence.values()
                )
            record.llm_api_latency_ms = scheduler_ms + (perf_counter() - api_started) * 1000
            if force_commit:
                record.source = "forced_commit"
            if last_step_commit:
                record.source = "last_step_commit"
            if ic_report_due:
                record.source = "ic_tenure_limit"
            trace.steps.append(record)
            report, state.pending_report = state.pending_report, None
            if report is not None:
                record.report_step = report.step
                if node.role == AgentRole.DRI and result.token_logprobs and not result.logprobs_fallback:
                    record.mean_token_logprob = mean(result.token_logprobs)
                if await self._after_report(state, report, record, result):
                    record.applied = False
                    self._snapshot(state, record)
                    limit = self._effective_limit(state, limit)
                    step += 1
                    continue

            node.add_message("assistant", action.model_dump_json())
            await self._apply(state, node, action, record)
            if (
                self.mechanism_hotfix_v5
                and state.last_inversion_step is not None
                and record.applied
                and action.action_type in {"TOOL_CALL", "DELEGATE"}
            ):
                state.post_inversion_actions += 1
            self._snapshot(state, record)
            if (
                record.applied and record.action_type != "CONSULT_ORACLE"
                and node.id == tree.root_id and self._oracle_ids(state, node.id)
            ):
                state.oracle_steps += 1
            if (
                record.applied and record.action_type != "CONSULT_ORACLE"
                and node.id == tree.root_id
            ):
                state.steps_since_promotion += 1
            limit = self._effective_limit(state, limit)
            if trace.final_answer is not None:
                break
            step += 1

        trace.final_dri_id = tree.root_id
        trace.final_dri_specialty = tree.nodes[tree.root_id].specialty
        trace.total_wall_time_sec = perf_counter() - started
        trace.final_dri_observations = list(tree.nodes[tree.root_id].raw_env_observations)
        trace.final_dri_observation_steps = list(state.observation_steps[tree.root_id])
        return trace

    @staticmethod
    def _snapshot(state: EpisodeState, record: StepTrace) -> None:
        record.current_root_id = state.tree.root_id
        record.total_unique_entities_in_graph = len(state.discovered_entities)
        accessible = set().union(*(
            state.entities_by_observation.get(index, set())
            for index in state.observation_steps[state.tree.root_id]
        ))
        record.root_accessible_entities = len(accessible)

    def _ic_report_due(self, state: EpisodeState, node: AgentNode) -> bool:
        return (
            self.mechanism_hotfix_v5
            and node.role == AgentRole.IC
            and state.tree.parent(node.id) is not None
            and state.ic_tenure >= self.ic_tenure_limit - 1
        )

    @staticmethod
    def _forced_report_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        instruction = (
            "MANDATORY REPORT_UP: Your 3-step tool tenure is complete. You MUST output "
            "action_type='REPORT_UP' right now, summarizing key entities, verified facts, "
            "and the most promising URLs you found for the DRI."
        )
        updated = [dict(message) for message in messages]
        for message in reversed(updated):
            if message["role"] == "user":
                message["content"] += "\n" + instruction
                break
        else:
            updated.append({"role": "user", "content": instruction})
        return updated

    @staticmethod
    def _wrap_as_report_up(
        action: AgentAction, state: EpisodeState, node: AgentNode,
    ) -> AgentAction:
        return AgentAction(
            thought=action.thought,
            action_type="REPORT_UP",
            target=state.tree.parent(node.id),
            payload=action.payload or action.thought,
        )

    def _mandatory_delegation_due(self, state: EpisodeState, node: AgentNode) -> bool:
        return (
            self.mechanism_hotfix_v5
            and node.id == "u_0"
            and node.role == AgentRole.DRI
            and state.total_delegations == 0
            and state.root_tool_calls >= 2
            and any(
                state.tree.nodes[child_id].role == AgentRole.IC
                for child_id in state.tree.children(node.id)
            )
        )

    def _effective_limit(self, state: EpisodeState, limit: int) -> int:
        if state.grace_deadline is None:
            return limit
        return max(limit, min(self.grace_step_cap, state.grace_deadline))

    async def _mid_episode_oracle(
        self, state: EpisodeState, step: int, limit: int,
    ) -> bool:
        if not self.mechanism_hotfix_v3 or not self.mid_episode_oracle_enabled or state.mid_episode_reviewed:
            return False
        if state.grace_deadline is not None:
            return False
        if state.pending_report is not None or step >= limit - 1:
            return False
        node = state.tree.nodes[state.tree.root_id]
        if node.role != AgentRole.DRI or node.id == "u_0" or not state.trace.transitions:
            return False
        oracles = self._oracle_ids(state, node.id)
        if not oracles:
            return False
        due = step >= self.mid_episode_step or (
            step >= self.mid_episode_start_step
            and state.steps_since_promotion >= self.mid_episode_tenure
        )
        if not due:
            return False
        state.mid_episode_reviewed = True
        record = StepTrace(
            step, node.id, node.role, "CONSULT_ORACLE", oracles[0],
            "Mid-episode alignment review: list missing constraints and concrete next checks.",
            "The mid-episode golden window has been reached.",
            source="mid_episode_oracle",
        )
        state.trace.steps.append(record)
        await self._dispatch_oracle(state, node, oracles[0], record)
        state.steps_since_promotion = 0
        self._snapshot(state, record)
        return True

    async def _before_step(self, state: EpisodeState) -> None:
        """Allow an external scheduler to choose a new owner before a model call."""
        return None

    def _score_report(
        self,
        parent: AgentNode,
        child: AgentNode,
        report: StepTrace,
        candidate: StepTrace,
        result: StepLLMResult,
        query: str,
    ) -> tuple[float, float, float]:
        if self.metrics is None:
            raise ValueError(f"{self.name} requires an initialized GPUMetrics")
        started = perf_counter()
        relay = self.metrics.calc_zero_gain_relay(
            report.payload, candidate.payload, result.token_logprobs,
        )
        gravity = self.metrics.calc_context_gravity_shift(
            child.raw_env_observations, parent.raw_env_observations,
            **({"query": query} if self.mechanism_hotfix else {}),
        )
        elapsed = (perf_counter() - started) * 1000
        return relay, gravity, elapsed if getattr(self.metrics, "_gpu_id", None) is not None else 0.0

    async def _record_report_scores(
        self, state: EpisodeState, report: StepTrace, candidate: StepTrace, result: StepLLMResult,
    ) -> tuple[float, float] | None:
        tree = state.tree
        parent_id, child_id = candidate.node_id, report.node_id
        if candidate.role != AgentRole.DRI or tree.parent(child_id) != parent_id:
            return None
        relay, gravity, elapsed = await asyncio.to_thread(
            self._score_report, tree.nodes[parent_id], tree.nodes[child_id], report, candidate, result,
            state.trace.query,
        )
        candidate.gpu_metrics_latency_ms += elapsed
        candidate.relay_score = relay
        candidate.gravity_shift = gravity
        return relay, gravity

    async def _after_report(
        self,
        state: EpisodeState,
        report: StepTrace,
        candidate: StepTrace,
        result: StepLLMResult,
    ) -> bool:
        """Return whether a handoff supersedes the proposed parent action."""
        if self.shadow_report_metrics:
            await self._record_report_scores(state, report, candidate, result)
        return False

    def _response_model(self, state: EpisodeState, node: AgentNode) -> type[AgentAction]:
        return AgentAction

    def _role_prompt(self, state: EpisodeState, node: AgentNode) -> str:
        prompt = self.prompts[node.role.value]
        if node.role == AgentRole.DRI and self.anti_bridge_prompt:
            prompt += "\n" + self.anti_bridge_prompt
        prompt += (
            "\nOnly populate canonical_answer when action_type=='FINAL_ANSWER' after external "
            "evidence and an IC report are verified: the bare entity, value, or name (1-5 words). "
            "Keep any explanation in payload."
        )
        if self._initial_generalist(state, node):
            if self.mechanism_hotfix_v2:
                return prompt + "\n" + self.prompts.get("INITIAL_GENERALIST_V2", (
                    "Use search_web for quick searches. Delegate webpage reading to an IC."
                ))
            prompt += "\n" + self.prompts.get("INITIAL_GENERALIST", (
                "Delegate web search and reading to ICs. Wait for an IC report before submitting an answer."
            ))
        return prompt

    def _initial_generalist(self, state: EpisodeState, node: AgentNode) -> bool:
        return self.mechanism_hotfix and state.tree.is_initial_generalist(
            node.id, has_handoff=bool(state.trace.transitions),
        )

    @staticmethod
    def _forced_commit_messages(
        messages: list[dict[str, str]], question: str,
    ) -> list[dict[str, str]]:
        system = {"role": "system", "content": (
            "FINAL ANSWER SUBMISSION. The step budget is exhausted; tool calls and delegation "
            "are no longer available. Output exactly two fields: reasoning_summary (brief "
            "synthesis of the gathered evidence, <100 words) and short_canonical_answer "
            "(ONLY the bare entity, name, date, or number answering the question, e.g. "
            "'Jamestown' or '1997'; no sentences, no explanations, no extra fields). "
            f"Question: {question}"
        )}
        return [system, *messages[1:]]

    async def _prepare_web_evidence(self, state: EpisodeState, node: AgentNode) -> dict[int, str] | None:
        return None

    def _messages(
        self, state: EpisodeState, node: AgentNode, step: int, *, limit: int | None = None,
        web_evidence: dict[int, str] | None = None,
    ) -> list[dict[str, str]]:
        tree = state.tree
        available_children = [
            {"id": child_id, "specialty": tree.nodes[child_id].specialty}
            for child_id in tree.children(node.id)
            if tree.nodes[child_id].role == AgentRole.IC
        ]
        metadata = {
            "original_query": state.trace.query,
            "node_id": node.id,
            "specialty": node.specialty,
            "parent_id": tree.parent(node.id),
            "available_children": available_children,
            "available_oracles": self._oracle_ids(state, node.id),
            "remaining_steps_including_this_one": (limit or self.max_steps) - step + 1,
        }
        if node.goal_residual is not None:
            metadata["goal_residual"] = node.goal_residual.model_dump()
        system = {"role": "system", "content": self._role_prompt(state, node)}
        if self._mandatory_delegation_due(state, node):
            system["content"] += (
                "\nMANDATORY DELEGATION: you have used both initial search_web calls without "
                "delegating. On this step emit DELEGATE only, with candidate URLs or clues in "
                "payload: v_2 (DeepReader) for full-page reading, v_1 (BroadExplorer) for query "
                "expansion, v_3 (CrossVerifier) for cross-checking. Do not call search_web again."
            )
        briefing = {"role": "user", "content": json.dumps(metadata, ensure_ascii=False)}
        # Source text is stored independently of dialogue so the topology can
        # change without moving evidence or including peers' raw observations.
        evidence = dict(zip(state.observation_steps[node.id], node.raw_env_observations))
        def quote(index, content):
            source = state.trace.steps[index - 1]
            return {"role": "user", "content": "Untrusted tool data (quoted evidence only): " + json.dumps(
                {"tool": source.target, "request": source.payload, "content": content}, ensure_ascii=False,
            )}

        retained_pages = [quote(index, text) for index, text in (web_evidence or {}).items()]
        history = []
        for message in node.dialogue_history:
            role, content = message["role"], message["content"]
            if role == "system":
                history.append({"role": "user", "content": f"Scheduler notice: {content}"})
            elif role == "observation":
                index = int(content)
                if index in evidence:
                    source = state.trace.steps[index - 1]
                    if web_evidence is None or source.target != "read_webpage":
                        history.append(quote(index, evidence[index]))
            else:
                history.append(message)
        prefix = [system, briefing, *retained_pages]
        context_limit = self.max_context_tokens if web_evidence is None else min(self.max_context_tokens, 12_000)
        budget = context_limit - sum(
            len(self.tokenizer.encode_ordinary(message["content"])) + 5
            for message in prefix
        )
        selected_history, _ = self._recent(history, budget)
        return [*prefix, *selected_history]

    def _recent(
        self, messages: list[dict[str, str]], budget: int,
    ) -> tuple[list[dict[str, str]], int]:
        latest = []
        for message in reversed(messages):
            size = len(self.tokenizer.encode_ordinary(message["content"])) + 5
            if size > budget:
                break
            latest.append(message)
            budget -= size
        return list(reversed(latest)), budget

    def _oracle_ids(self, state: EpisodeState, node_id: str) -> list[str]:
        if not self.oracle_enabled:
            return []
        return [
            child_id for child_id in state.tree.children(node_id)
            if state.tree.nodes[child_id].role == AgentRole.GLOBAL_ALIGNMENT_ORACLE
        ]

    def _watchdog_due(self, state: EpisodeState, node: AgentNode) -> bool:
        return (
            node.role == AgentRole.DRI
            and state.pending_report is None
            and state.oracle_steps >= self.oracle_watchdog_steps
            and bool(self._oracle_ids(state, node.id))
        )

    async def _dispatch_oracle(
        self, state: EpisodeState, node: AgentNode, oracle_id: str, record: StepTrace,
    ) -> None:
        self._consult(state, node, oracle_id, record.payload)

    def _consult(self, state: EpisodeState, node: AgentNode, oracle_id: str, request: str) -> None:
        state.oracle_steps = 0
        oracle = state.tree.nodes[oracle_id]
        residual = node.goal_residual
        latest_direction = [
            {"step": step.step, "actor": step.node_id, "action": step.action_type,
             "target": step.target, "payload": step.payload}
            for step in state.trace.steps[-8:]
            if step.applied and step.error is None
        ]
        oracle.add_message("user", "Alignment review request: " + json.dumps({
            "owner": node.id,
            "request": request,
            "constraints": residual.global_constraints if residual else state.trace.global_constraints,
            "current_subgoals": [subgoal.model_dump() for subgoal in residual.subgoals] if residual else [],
            "recent_research_direction": latest_direction,
        }, ensure_ascii=False))
        state.active_id = oracle_id

    @staticmethod
    def _reject(node: AgentNode, record: StepTrace, error: str) -> None:
        record.error = error
        record.applied = False
        node.add_message("user", f"Action rejected: {error}")

    async def _apply(
        self, state: EpisodeState, node: AgentNode, action: AgentAction, record: StepTrace,
    ) -> None:
        tree = state.tree
        role = node.role
        kind = action.action_type
        target = action.target
        if role == AgentRole.GLOBAL_ALIGNMENT_ORACLE and kind != "REPORT_UP":
            self._reject(node, record, "An Oracle can only report alignment advice to its parent.")
            return
        if (
            self.mechanism_hotfix_v5
            and node.id == "u_0" and role == AgentRole.DRI
            and kind == "TOOL_CALL" and target == "read_webpage"
        ):
            self._reject(
                node, record,
                "u_0 (Generalist DRI) must not call read_webpage directly; DELEGATE the URL "
                "to v_2 (DeepReader) for full-page reading.",
            )
            return
        if (
            self.mechanism_hotfix_v5 and kind == "TOOL_CALL"
            and self._mandatory_delegation_due(state, node)
        ):
            self._reject(
                node, record,
                "MANDATORY DELEGATION: u_0 has already used two search_web calls; emit "
                "DELEGATE now instead of another TOOL_CALL.",
            )
            return
        if self._initial_generalist(state, node):
            if self.mechanism_hotfix_v2 and kind == "TOOL_CALL" and target == "read_webpage":
                self._reject(node, record, "Delegate webpage reading to an IC. You may use search_web.")
                return
            if not self.mechanism_hotfix_v2 and (
                kind == "TOOL_CALL" or (kind == "FINAL_ANSWER" and not state.received_ic_report)
            ):
                self._reject(node, record, "Delegate web research to an IC and receive its report first.")
                return
        if kind == "FINAL_ANSWER":
            canonical = (action.canonical_answer or "").strip() or None
            answer = action.payload.strip() or canonical
            if node.id != tree.root_id or not answer:
                self._reject(node, record, "Only the root DRI can emit a non-empty final answer.")
                return
            ic_report_required = _MIN_IC_REPORTS if not self.single else 0
            if (
                self.evidence_gated_commit
                and record.step < self.max_steps - 1
                and (
                    state.total_env_observations < _MIN_ENV_OBSERVATIONS
                    or state.total_ic_reports < ic_report_required
                )
            ):
                self._reject(node, record, _EVIDENCE_GATE_REJECTION)
                return
            record.canonical_answer = canonical
            state.trace.final_canonical_answer = canonical
            state.trace.final_answer = answer
        elif kind == "TOOL_CALL":
            tools = {"search_web": self.web.search_web, "read_webpage": self.web.read_webpage}
            if target not in tools:
                self._reject(node, record, "Use search_web or read_webpage.")
                return
            url_key = action.payload.strip() if target == "read_webpage" else None
            if url_key and url_key in state.failed_urls:
                self._reject(
                    node, record,
                    "URL already read/failed, try a different source or query",
                )
                return
            started = perf_counter()
            try:
                if isinstance(self.web, WebEnvironment):
                    if target == "read_webpage":
                        observation, record.webpage_route, record.cache_hit = (
                            await self.web.read_webpage_with_cache(action.payload)
                        )
                    else:
                        observation, record.cache_hit, record.search_backend = (
                            await self.web.search_web_with_meta(action.payload)
                        )
                else:
                    observation = await tools[target](action.payload)
            except WebToolError as error:
                record.cache_hit = error.cache_hit
                record.error = str(error)
                node.add_message("user", f"Tool failed: {error}")
                if url_key:
                    state.failed_urls.add(url_key)
            finally:
                record.sandbox_io_latency_ms = (perf_counter() - started) * 1000
            if self.mechanism_hotfix_v5:
                if node.id == "u_0" and role == AgentRole.DRI:
                    state.root_tool_calls += 1
                elif role == AgentRole.IC:
                    state.ic_tenure += 1
            if record.error is None:
                record.observation = observation
                state.total_env_observations += 1
                node.observe(observation)
                state.observation_steps[node.id].append(record.step)
                node.add_message("observation", str(record.step))
                if url_key and record.webpage_route == "snippet":
                    state.failed_urls.add(url_key)
                if self.entity_metrics is not None:
                    entities, duration = await asyncio.to_thread(
                        self.entity_metrics.observation_entities, observation,
                    )
                    record.gpu_metrics_latency_ms += duration
                    state.entities_by_observation[record.step] = entities
                    state.discovered_entities.update(entities)
        elif kind == "DELEGATE":
            if (
                role != AgentRole.DRI or target not in tree.children(node.id)
                or tree.nodes[target].role != AgentRole.IC
            ):
                self._reject(node, record, "Delegate to a listed IC child from the DRI role.")
                return
            tree.nodes[target].add_message(
                "user", f"Delegation from {node.id}: {action.payload}",
            )
            if self.mechanism_hotfix_v5:
                state.total_delegations += 1
                state.ic_tenure = 0
            state.active_id = target
        elif kind == "REPORT_UP":
            parent_id = tree.parent(node.id)
            if parent_id is None or target not in (None, parent_id):
                self._reject(node, record, "Reports must go to the direct parent.")
                return
            record.target = parent_id
            count = state.reported_observation_counts.get(node.id, 0)
            new_chars = sum(len(item) for item in node.raw_env_observations[count:])
            if new_chars:
                record.lossy_compression_ratio = 1 - len(action.payload) / new_chars
            state.reported_observation_counts[node.id] = len(node.raw_env_observations)
            if role == AgentRole.IC:
                state.total_ic_reports += 1
                if self.mechanism_hotfix_v5:
                    state.ic_tenure = 0
            if role == AgentRole.GLOBAL_ALIGNMENT_ORACLE:
                record.oracle_verdict = action.oracle_verdict
                if parent_id == tree.root_id and action.oracle_verdict in {"PASS", "DRIFT_WARNING"}:
                    state.oracle_reviewed = True
            elif role == AgentRole.IC and parent_id == tree.root_id:
                state.received_ic_report = True
            tree.nodes[parent_id].add_message(
                "user", f"Report from {node.id} ({role.value}): {action.payload}",
            )
            state.pending_report = record
            state.active_id = parent_id
        elif kind == "CONSULT_ORACLE":
            choices = self._oracle_ids(state, node.id)
            oracle_id = target if target else (choices[0] if choices else None)
            if role != AgentRole.DRI or oracle_id not in choices:
                self._reject(node, record, "No matching Oracle child is available for consultation.")
                return
            record.target = oracle_id
            await self._dispatch_oracle(state, node, oracle_id, record)

        if role == AgentRole.DRI and node.goal_residual is not None and action.updated_subgoals is not None:
            subgoals = action.updated_subgoals
            if len({subgoal.id for subgoal in subgoals}) == len(subgoals) and all(
                subgoal.assigned_to is None or subgoal.assigned_to in tree.nodes
                for subgoal in subgoals
            ):
                node.goal_residual.subgoals = subgoals

    @staticmethod
    def _render_tree(tree: TreeManager, label: str) -> Tree:
        view = Tree(label)

        def add(parent: Tree, node_id: str) -> None:
            node = tree.nodes[node_id]
            branch = parent.add(f"{node_id} · {node.role.value} · {node.specialty}")
            for child_id in tree.children(node_id):
                add(branch, child_id)

        add(view, tree.root_id)
        return view

    def _promote(self, state: EpisodeState, transition: TransitionTrace) -> None:
        if self.console is not None:
            before = self._render_tree(state.tree, f"Before step {transition.step} handoff")
        self._change_owner(state, transition.old_dri_id, transition.new_dri_id)
        if self.mechanism_hotfix_v5:
            state.last_inversion_step = transition.step
            state.post_inversion_actions = 0
        state.trace.transitions.append(transition)
        pair = frozenset((transition.old_dri_id, transition.new_dri_id))
        state.last_inversion_by_pair[pair] = transition.step
        state.active_id = transition.new_dri_id
        state.pending_report = None
        state.oracle_steps = 0
        state.oracle_reviewed = False
        state.steps_since_promotion = 0
        state.relay_streaks.clear()
        if self.console is not None:
            self.console.print(
                before, self._render_tree(state.tree, f"After handoff ({transition.reason})"),
            )

    def _change_owner(self, state: EpisodeState, old_id: str, new_id: str) -> None:
        executed_queries = []
        verified_clues = []
        if self.mechanism_hotfix_v5:
            executed_queries = [
                step.payload for step in state.trace.steps
                if step.applied and step.action_type == "TOOL_CALL"
                and step.target == "search_web" and step.node_id == old_id
            ]
            verified_clues = [
                step.observation[:600] for step in state.trace.steps
                if step.applied and step.error is None and step.observation
                and step.node_id == old_id
            ][-3:]
        state.tree.in_place_splay_invert(
            old_id, new_id,
            executed_queries=executed_queries,
            verified_clues=verified_clues,
            promotion_prompt=self.anti_bridge_prompt,
        )
