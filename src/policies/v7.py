"""Shared three-tier runner for the v7 static and adaptive policies."""

import asyncio
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
import tiktoken

from src.core.node import AgentNode
from src.core.tree_manager import ThreeTierTree
from src.core.web_evidence import select_web_evidence, select_web_evidence_spans
from src.llm_engine import LLMEngine
from src.metrics.info_theory import summary_entity_loss, zero_gain_relay
from src.policies.base import BasePolicy, EpisodeTrace, StepTrace, TransitionTrace
from src.policies.evidence_gate import entity_grounding, subgoal_top1
from src.policies.research_protocol import (
    compact_prompt, duplicate_prompt_fields, earlier_queries, quoted_evidence_tokens, tool_request_key,
)
from src.sandbox.web_env import WebEnvironment, WebToolError
from src.schemas import AgentAction, AgentRole, GoalResidual, HardOracleVerdict, StepLLMResult


class ConstraintChecklist(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_type: str | None = Field(description="Explicit requested answer type, or null if ambiguous.")
    core_conditions: list[str] = Field(description="Only hard conditions explicitly stated in the query.")


class V7Action(AgentAction):
    action_type: Literal["TOOL_CALL", "DELEGATE", "REPORT_UP", "FINAL_ANSWER"]


class V75WorkerAction(V7Action):
    action_type: Literal["TOOL_CALL", "REPORT_UP"]


class V741ForcedReportPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    payload: str = Field(description="Concise research report for your parent, with evidence and source URLs.")

    @field_validator("payload")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A worker report must be nonempty")
        return value

class V7OpeningAction(V7Action):
    checklist: ConstraintChecklist


class V7RootAction(V7Action):
    action_type: Literal["TOOL_CALL", "DELEGATE", "FINAL_ANSWER"]


class V7RootOpeningAction(V7RootAction):
    checklist: ConstraintChecklist


class V73DelegatingAction(AgentAction):
    target: str | None = Field(default=None, description="Permitted target node ID, or null for a final answer.")
    payload: str = Field(description="Concise assignment, evidence report, or brief final-answer rationale.")
    canonical_answer: str | None = Field(default=None, description="Exact short answer for FINAL_ANSWER, else null.")


class V73NonToolRootAction(V73DelegatingAction):
    action_type: Literal["DELEGATE", "FINAL_ANSWER"]


class V73OpeningAction(V73NonToolRootAction):
    checklist: ConstraintChecklist


class V73MiddleAction(V73DelegatingAction):
    action_type: Literal["DELEGATE", "REPORT_UP"]


class V73ReportAction(V73DelegatingAction):
    action_type: Literal["REPORT_UP"]


class V731DelegateOnly(V73DelegatingAction):
    action_type: Literal["DELEGATE"]
    target: str = Field(description="ID of a child in the current routing metadata.")
    payload: str = Field(description="Concise research assignment for the child.")
    canonical_answer: None = None


class V731OpeningAction(V731DelegateOnly):
    checklist: ConstraintChecklist


class V7RequiredReport(V7Action):
    action_type: Literal["REPORT_UP"]

    @field_validator("payload")
    @classmethod
    def require_report(cls, payload: str) -> str:
        if not payload.strip():
            raise ValueError("A worker report must be nonempty")
        return payload


@dataclass
class V7Episode:
    tree: ThreeTierTree
    trace: EpisodeTrace
    active_id: str = "u_0"
    checklist: ConstraintChecklist | None = None
    oracle_used: bool = False
    worker_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    observations: dict[str, dict[int, str]] = field(default_factory=lambda: defaultdict(dict))
    selected: dict[str, tuple[tuple[tuple[int, ...], str, int], dict[int, str]]] = field(default_factory=dict)
    evidence_focus: dict[str, str] = field(default_factory=dict)
    lead_inputs: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    root_reports: list[str] = field(default_factory=list)
    root_report_steps: list[int] = field(default_factory=list)
    history_offsets: dict[int, dict[str, int]] = field(default_factory=dict)
    executed_tools: dict[str, dict[tuple[str, str], int]] = field(default_factory=lambda: defaultdict(dict))
    tool_attempts: dict[str, dict[tuple[str, str], int]] = field(default_factory=lambda: defaultdict(dict))
    episode_executed_tool_calls: int = 0
    received_child_report: set[str] = field(default_factory=set)
    child_reports_received: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    assigned_subgoals: dict[str, str] = field(default_factory=dict)
    consecutive_duplicate_blocks: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    blocked_requests: dict[str, dict[tuple[str, str], int]] = field(default_factory=lambda: defaultdict(dict))
    tenure_circuit_breakers: int = 0
    evaluated_leaf_reports: dict[str, dict] = field(default_factory=dict)
    first_comparison_complete: bool = False


@dataclass
class V7AuditedStep(StepTrace):
    structured_requests: int = 0
    structured_responses: int = 0
    structured_rejections: int = 0


@dataclass
class V73Step(V7AuditedStep):
    bounded_prompt_tokens: int | None = None
    peak_gateway_prompt_tokens: int | None = None
    duplicate_tool_call_blocked: bool = False


@dataclass
class V731Step(V73Step):
    duplicate_tool_circuit_breaker: bool = False


@dataclass
class V732Step(V731Step):
    relay_child_reports_received: int | None = None
    relay_min_reports_passed: bool | None = None
    relay_trigger_eligible: bool | None = None


@dataclass
class V74Step(V732Step):
    loss_sem_1p5k: float | None = None
    r_sub_top1: float | None = None
    entity_grounding: float | None = None
    gate_status: str | None = None


@dataclass
class V741Step(V74Step):
    worker_forced_report_payload_only: bool = False


@dataclass
class V742Step(V741Step):
    deferred_promotion_candidate: dict | None = None
    comparative_candidates: list[dict] | None = None
    comparative_winner: str | None = None


@dataclass
class V75Step(V74Step):
    tenure_circuit_breakers: int = 0
    self_tools_lock_triggered: bool = False
    self_tools_locked: bool = False


class StaticHierV7:
    name = "static_hier_v7"
    protocol_gates = False
    protocol_step_type = V731Step
    _PROMOTION_NOTICE = (
        "ROLE PROMOTION: You are now the top-level Root DRI. You have NO superior "
        "(your former Lead is no longer above you). Never attempt REPORT_UP. Directly use tools, "
        "DELEGATE sub-tasks to other nodes, or output FINAL_ANSWER."
    )
    _DUPLICATE_NOTICE = (
        "Duplicate tool call blocked: use existing evidence, try a different query or URL, "
        "or finish using your permitted reporting or answering action."
    )
    _PROMOTED_DRI_DIRECTIVE = (
        "You are the promoted Root DRI with NO superior (never REPORT_UP). "
        "Investigate your strongest local lead directly, or DELEGATE unverified constraints / "
        "alternative hypotheses to idle peers. If 2 tool steps yield no new evidence, "
        "delegate to a peer instead of looping."
    )

    def __init__(
        self, llm, web, metrics, prompts, *, max_steps=36, tokenizer_encoding="cl100k_base",
        tau_relay=0.78, tau_loss=0.50, evidence_min_similarity=0.50, tau_loss_sem=None,
        promoted_evidence_budget=3500, oracle_enabled=True, tree_depth=2,
        prompt_token_limit=None, promoted_history_steps=5, symmetric_context=False, research_protocol_v75=False,
        worker_forced_report_payload_only=False,
    ):
        thresholds = (tau_relay, tau_loss if tau_loss_sem is None else tau_loss_sem, evidence_min_similarity)
        if max_steps < 1 or not all(0 <= v <= 1 for v in thresholds):
            raise ValueError("Expected a positive step budget and v7 thresholds in [0, 1]")
        if not 1 <= promoted_evidence_budget <= 6000:
            raise ValueError("Promoted evidence budget must be between 1 and 6000")
        self.llm, self.web, self.metrics, self.prompts = llm, web, metrics, prompts
        self.max_steps = max_steps
        self.tau_relay, self.tau_loss = tau_relay, tau_loss
        self.tau_loss_sem = tau_loss_sem
        self.v71 = tau_loss_sem is not None
        self.oracle_enabled = oracle_enabled
        self.tree_depth = tree_depth
        self.promoted_evidence_budget = promoted_evidence_budget
        if prompt_token_limit is not None and (
            not 2000 <= prompt_token_limit < 6000 or promoted_history_steps < 1
        ):
            raise ValueError("Expected a structured prompt limit in [2000, 6000) and a positive history window")
        self.prompt_token_limit = prompt_token_limit
        self.promoted_history_steps = promoted_history_steps
        if symmetric_context and (not self.protocol_gates or prompt_token_limit is None):
            raise ValueError("Symmetric context requires the bounded v7.3.1 protocol")
        self.symmetric_context = symmetric_context
        if research_protocol_v75 and not symmetric_context:
            raise ValueError("v7.5 research protocol requires symmetric context")
        self.research_protocol_v75 = research_protocol_v75
        if worker_forced_report_payload_only and (not self.protocol_gates or not self.v71):
            raise ValueError("Payload-only worker reports require the v7.3.1 role protocol")
        self.worker_forced_report_payload_only = worker_forced_report_payload_only
        self.evidence_min_similarity = evidence_min_similarity
        self.tokenizer = tiktoken.get_encoding(tokenizer_encoding)

    def _routes(self, state: V7Episode, node: AgentNode):
        tree = state.tree
        children = [cid for cid in tree.children(node.id) if tree.nodes[cid].role != AgentRole.GLOBAL_ALIGNMENT_ORACLE]
        if self.protocol_gates:
            # A flattened intermediary cannot obtain a child report and has no tools.
            children = [cid for cid in children if cid in tree.workers or tree.children(cid)]
        worker = tree.workers.get(node.id)
        if not worker or self._self_tools_locked(state, node) or self._circuit_breaker(state, node) or (
            node.id != tree.root_id and state.worker_calls[node.id] >= 3
        ):
            return children, ()
        return children, ("search_web", "read_webpage") if self.v71 else (worker[1],)

    def _circuit_breaker(self, state, node):
        return self.protocol_gates and state.consecutive_duplicate_blocks[node.id] >= 2

    def _promoted_dri(self, state, node):
        return self.research_protocol_v75 and node.id == state.tree.root_id and node.id != "u_0"

    def _self_tools_locked(self, state, node):
        return self._promoted_dri(state, node) and state.tenure_circuit_breakers >= 2

    def _can_report(self, state, node):
        return (not self.protocol_gates or node.id in state.tree.workers
                or node.id in state.received_child_report)

    def _can_answer(self, state):
        return not self.protocol_gates or state.episode_executed_tool_calls > 0

    async def _evidence(self, state: V7Episode, node: AgentNode) -> dict[int, str]:
        observations = state.observations[node.id]
        promoted = self.v71 and node.id == state.tree.root_id and node.id != "u_0"
        goal = state.trace.query
        focus = state.evidence_focus.get(node.id)
        if (promoted or self.symmetric_context) and focus:
            goal = f"{goal}\nCurrent subgoal: {focus}"
        budget = self.promoted_evidence_budget if promoted or self.symmetric_context else 6000
        signature = (tuple(observations), goal, budget)
        cached = state.selected.get(node.id)
        if not cached or cached[0] != signature:
            passages = await asyncio.to_thread(
                select_web_evidence, observations, goal, self.metrics, self.tokenizer, budget=budget,
            )
            state.selected[node.id] = signature, passages
        return state.selected[node.id][1]

    def _messages(self, state: V7Episode, node: AgentNode, step: int, evidence: dict[int, str]):
        tree = state.tree
        children, tools = self._routes(state, node)
        parent = tree.parent(node.id)
        allowed = []
        if children:
            allowed.append("DELEGATE")
        if tools:
            allowed.append("TOOL_CALL")
        if parent and self._can_report(state, node):
            allowed.append("REPORT_UP")
        elif parent is None and self._can_answer(state):
            allowed.append("FINAL_ANSWER")
        system = "V7_AGENT"
        if self.v71:
            system = "V71_AGENT" if parent else "V71_ROOT"
        directive = {}
        if self.research_protocol_v75:
            system = "V75_AGENT" if parent else "V75_ROOT"
            if self._promoted_dri(state, node):
                directive["promoted_dri_directive"] = self._PROMOTED_DRI_DIRECTIVE
                if self._self_tools_locked(state, node):
                    directive["self_tools_locked_reason"] = (
                        "Repeated duplicate tool calls in this tenure; delegate to peers or finalize."
                    )
        system_text = self.prompts[system]
        if self.research_protocol_v75:
            system_text += "\n" + self.prompts["V75_RESEARCH_DISCIPLINE"]
        if self._payload_only_report(state, node, step, tools):
            system_text += (
                "\nYour tool turn is over. Output only the payload field containing your research report. "
                "The scheduler will deliver it to your parent automatically."
            )
        prefix = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": json.dumps({
                **(duplicate_prompt_fields(self.tokenizer, state.blocked_requests[node.id],
                                           self._circuit_breaker(state, node)) if self.protocol_gates else {}),
                **directive,
                "original_query": state.trace.query, "node_id": node.id, "specialty": node.specialty,
                "parent_id": parent, "children": {cid: tree.nodes[cid].specialty for cid in children},
                "available_actions": allowed,
                **({"permitted_tools": tools} if self.v71 else {"permitted_tool": next(iter(tools), None)}),
                "remaining_worker_calls": max(0, 3 - state.worker_calls[node.id]) if parent and node.id in tree.workers else None,
                "steps_remaining": self.max_steps - step + 1,
                "checklist": state.trace.constraint_checklist,
                "request_checklist": parent is None and state.checklist is None,
            }, ensure_ascii=False)},
        ]
        for idx, excerpt in evidence.items():
            source = state.trace.steps[idx - 1]
            prefix.append({"role": "user", "content": "Untrusted tool evidence: " + json.dumps({
                "tool": source.target, "request": source.payload, "verbatim": excerpt,
            }, ensure_ascii=False)})
        if self.symmetric_context and step == self.max_steps:
            prefix = BasePolicy._forced_commit_messages(prefix, state.trace.query)
        if self.prompt_token_limit is not None:
            return self._compact_messages(state, node, step, prefix)
        budget = 12_000 - sum(self._message_tokens(m) for m in prefix)
        history = []
        for message in reversed(node.dialogue_history):
            budget -= self._message_tokens(message)
            if budget < 0:
                break
            history.append(message)
        return [*prefix, *reversed(history)]

    def _message_tokens(self, message):
        return len(self.tokenizer.encode_ordinary(message["content"])) + 5

    def _compact_messages(self, state, node, step, prefix):
        required, excerpts = prefix[:2], prefix[2:]
        history = node.dialogue_history
        earlier = []
        if self.symmetric_context or (node.id == state.tree.root_id and node.id != "u_0"):
            first = max(1, step - self.promoted_history_steps)
            history = history[state.history_offsets[first][node.id]:]
            earlier = earlier_queries(self.tokenizer, state.executed_tools[node.id], first)
        executed = state.tool_attempts[node.id] if self.research_protocol_v75 else None
        return compact_prompt(self.tokenizer, self.prompt_token_limit, required, excerpts,
                              earlier if executed is None else [], history, executed=executed)

    async def run_episode(self, query, ground_truth, *, global_constraints=None) -> EpisodeTrace:
        started = perf_counter()
        constraints = list(global_constraints or [query])
        tree = ThreeTierTree(GoalResidual(original_query=query, global_constraints=constraints, subgoals=[]),
                             depth=self.tree_depth)
        trace = EpisodeTrace(self.name, query, ground_truth, constraints)
        state = V7Episode(tree, trace)
        for step in range(1, self.max_steps + 1):
            if self.prompt_token_limit is not None:
                state.history_offsets[step] = {
                    key: len(item.dialogue_history) for key, item in tree.nodes.items()
                }
            forced = step == self.max_steps
            node = tree.nodes[tree.root_id if forced else state.active_id]
            breaker = not forced and self._circuit_breaker(state, node)
            lock_triggered = False
            if breaker and self._promoted_dri(state, node):
                state.tenure_circuit_breakers += 1
                lock_triggered = state.tenure_circuit_breakers == 2
            locked = self._self_tools_locked(state, node)
            evidence = await self._evidence(state, node)
            messages = self._messages(state, node, step, evidence)
            _, tools = self._routes(state, node)
            payload_only_report = self._payload_only_report(state, node, step, tools)
            schema = V7RootAction if self.v71 and node.id == tree.root_id else V7Action
            if state.checklist is None:
                schema = V7RootOpeningAction if self.v71 else V7OpeningAction
            elif node.id in tree.workers and node.id != tree.root_id and not tools:
                schema = V7RequiredReport
            bounded = self.prompt_token_limit is not None
            if bounded and node.id not in tree.workers:
                children, _ = self._routes(state, node)
                if node.id == tree.root_id:
                    schema = V73OpeningAction if state.checklist is None else V73NonToolRootAction
                else:
                    schema = V73MiddleAction if children else V73ReportAction
            if self.protocol_gates:
                if node.id == tree.root_id and not self._can_answer(state):
                    schema = V731OpeningAction if state.checklist is None else V731DelegateOnly
                elif node.id != tree.root_id and not self._can_report(state, node):
                    schema = V731DelegateOnly
                elif breaker:
                    schema = V73NonToolRootAction if node.id == tree.root_id else V73ReportAction
            if locked:
                schema = V73NonToolRootAction
            elif self.research_protocol_v75 and schema is V7Action and node.id in tree.workers:
                schema = V75WorkerAction
            api_started = perf_counter()
            auditing = isinstance(self.llm, LLMEngine) and (
                self.symmetric_context or getattr(self, "trigger_mode", None) == "always_first_report"
            )
            with (
                self.llm.validation_audit() if auditing else nullcontext() as audit,
                self.llm.prompt_budget(self.tokenizer, self.prompt_token_limit)
                if bounded and isinstance(self.llm, LLMEngine) else nullcontext() as budget,
            ):
                if forced:
                    result = await self.llm.complete_forced(
                        messages if self.symmetric_context else BasePolicy._forced_commit_messages(messages, query)
                    )
                elif payload_only_report:
                    report, prompt, completion = await self.llm.structured_with_usage(messages, V741ForcedReportPayload)
                    result = StepLLMResult(
                        action=AgentAction(thought="", action_type="REPORT_UP", target=tree.parent(node.id),
                                           payload=report.payload),
                        token_logprobs=[], prompt_tokens=prompt, completion_tokens=completion,
                    )
                else:
                    result = await self.llm.complete(messages, response_model=schema)
            action = result.action
            record_type = V75Step if self.research_protocol_v75 else self.protocol_step_type if self.protocol_gates else (
                V73Step if bounded else V7AuditedStep if audit is not None else StepTrace
            )
            if self.worker_forced_report_payload_only and not self.research_protocol_v75:
                record_type = self.protocol_step_type if issubclass(self.protocol_step_type, V741Step) else V741Step
            evidence_tokens = (
                quoted_evidence_tokens(self.tokenizer, messages) if bounded
                else sum(len(self.tokenizer.encode_ordinary(s)) for s in evidence.values())
            )
            record = record_type(
                step, node.id, node.role, action.action_type, action.target, action.payload, action.thought,
                (budget.gateway_prompt_total or result.prompt_tokens) if budget is not None else result.prompt_tokens,
                (budget.gateway_completion_total or result.completion_tokens)
                if budget is not None else result.completion_tokens,
                source="last_step_commit" if forced else "agent", canonical_answer=action.canonical_answer,
                llm_api_latency_ms=(perf_counter() - api_started) * 1000,
                web_evidence_prompt_tokens=evidence_tokens,
                **({"duplicate_tool_circuit_breaker": breaker} if self.protocol_gates else {}),
                **({"worker_forced_report_payload_only": payload_only_report}
                   if issubclass(record_type, V741Step) else {}),
                **({"tenure_circuit_breakers": state.tenure_circuit_breakers if self._promoted_dri(state, node) else 0,
                    "self_tools_lock_triggered": lock_triggered, "self_tools_locked": locked}
                   if self.research_protocol_v75 else {}),
                **({"bounded_prompt_tokens": budget.peak_input_tokens,
                    "peak_gateway_prompt_tokens": budget.peak_gateway_tokens or None}
                   if budget is not None else {}),
                **({"structured_requests": audit.requests, "structured_responses": audit.responses,
                    "structured_rejections": audit.rejected}
                   if audit is not None else {}),
            )
            trace.steps.append(record)
            if isinstance(action, (V7OpeningAction, V7RootOpeningAction, V73OpeningAction, V731OpeningAction)):
                state.checklist = action.checklist
                trace.constraint_checklist = action.checklist.model_dump()
            history_index = len(node.dialogue_history)
            node.add_message("assistant", action.model_dump_json(exclude={"checklist"}))
            await self._apply(state, node, record, forced=forced)
            became_root = bool(
                state.trace.transitions and state.trace.transitions[-1].step == step
                and node.id == tree.root_id
            )
            if self.protocol_gates:
                if record.duplicate_tool_call_blocked:
                    del node.dialogue_history[history_index]
                elif breaker or became_root or (record.applied and record.error is None):
                    state.consecutive_duplicate_blocks[node.id] = 0
            if self.v71 and (record.applied or became_root):
                subgoals = [g.description for g in (action.updated_subgoals or ()) if g.status != "VERIFIED"]
                focus = " ".join(subgoals) or action.thought.strip()
                if focus:
                    state.evidence_focus[node.id] = focus
            record.current_root_id = tree.root_id
            if trace.final_answer is not None:
                break
        root = tree.nodes[tree.root_id]
        trace.final_dri_id, trace.final_dri_specialty = root.id, root.specialty
        trace.final_dri_observations = list(root.raw_env_observations)
        trace.final_dri_observation_steps = list(state.observations[root.id])
        trace.total_wall_time_sec = perf_counter() - started
        return trace

    def _payload_only_report(self, state, node, step, tools):
        return (self.worker_forced_report_payload_only and step != self.max_steps
                and node.id in state.tree.workers and state.tree.parent(node.id) is not None and not tools)

    @staticmethod
    def _reject(node, record, message):
        record.applied, record.error = False, message
        node.add_message("user", f"Scheduler: {message}")

    async def _apply(self, state, node, record, *, forced):
        tree = state.tree
        children, tools = self._routes(state, node)
        action, target = record.action_type, record.target
        if action == "DELEGATE" and target in children and record.payload.strip():
            record.communication_hops = 1
            child = tree.nodes[target]
            state.worker_calls[target] = 0
            state.lead_inputs[target].clear()
            state.assigned_subgoals[target] = record.payload
            if self.protocol_gates:
                state.received_child_report.discard(target)
            child.add_message("user", f"Task from {node.id}: {record.payload}")
            state.active_id = target
        elif action == "TOOL_CALL" and target in tools and record.payload.strip():
            await self._call_tool(state, node, record)
        elif (action == "REPORT_UP" and tree.parent(node.id) is not None
              and self._can_report(state, node) and record.payload.strip()):
            parent = tree.parent(node.id)
            if target is not None and target != parent:
                self._reject(node, record, f"Report only to your parent {parent}.")
                return
            record.target = parent
            if node.id in tree.workers:
                record.worker_round_trip_hops = 2 * tree.decision_depth(node.id)
            if await self._maybe_promote(state, node, record):
                return
            self._mark_child_report(state, parent)
            message = f"Evidence report from {node.id}: {record.payload}"
            tree.nodes[parent].add_message("user", message)
            if parent == tree.root_id:
                state.root_reports.append(message)
                state.root_report_steps.append(record.step)
            elif node.id in tree.workers:
                state.lead_inputs[parent][node.id] = record.payload
            elif self.tree_depth >= 3:
                # Compare with the immediate relay report while retaining its originating workers.
                for worker in state.lead_inputs.get(node.id, {}):
                    state.lead_inputs[parent][worker] = record.payload
            record.communication_hops = 1
            state.active_id = parent
        elif action == "FINAL_ANSWER" and node.id == tree.root_id and (forced or self._can_answer(state)) and (
            record.canonical_answer or record.payload.strip()
        ):
            if self.oracle_enabled and state.trace.transitions and not state.oracle_used:
                state.oracle_used = True
                warning = await self._final_oracle(state, node, record)
                if warning and not forced:
                    record.applied = False
                    return
            state.trace.final_canonical_answer = (record.canonical_answer or "").strip() or None
            state.trace.final_answer = record.payload.strip() or state.trace.final_canonical_answer
        else:
            self._reject(node, record, "Use a permitted action and target from the routing metadata.")

    def _mark_child_report(self, state, parent):
        if self.protocol_gates:
            state.received_child_report.add(parent)

    async def _call_tool(self, state, node, record):
        executed = None
        if self.prompt_token_limit is not None:
            executed = state.executed_tools[node.id]
            key = tool_request_key(record.target, record.payload)
            if key in executed:
                record.duplicate_tool_call_blocked = True
                if self.protocol_gates:
                    state.consecutive_duplicate_blocks[node.id] += 1
                    state.blocked_requests[node.id][key] = record.step
                    record.applied, record.error = False, self._DUPLICATE_NOTICE
                else:
                    self._reject(node, record, self._DUPLICATE_NOTICE)
                return
        if node.id != state.tree.root_id:
            state.worker_calls[node.id] += 1
        if self.research_protocol_v75:
            attempts = state.tool_attempts[node.id]
            attempts.pop(key, None)
            attempts[key] = record.step
        started = perf_counter()
        try:
            if isinstance(self.web, WebEnvironment):
                if record.target == "search_web":
                    text, record.cache_hit, record.search_backend = await self.web.search_web_with_meta(record.payload)
                else:
                    text, record.webpage_route, record.cache_hit = await self.web.read_webpage_with_cache(record.payload)
            else:
                text = await getattr(self.web, record.target)(record.payload)
            record.observation = text
            if self.protocol_gates and text.strip():
                state.episode_executed_tool_calls += 1
            state.observations[node.id][record.step] = text
            node.observe(text)
            if executed is not None:
                executed[key] = record.step
        except WebToolError as error:
            record.error, record.cache_hit = str(error), error.cache_hit
            node.add_message("user", f"Tool error: {error}")
        finally:
            record.sandbox_io_latency_ms = (perf_counter() - started) * 1000

    async def _maybe_promote(self, state, node, record) -> bool:
        return False

    async def _final_oracle(self, state, node, record):
        record.source = "final_oracle_gate"
        evidence = [*(await self._evidence(state, node)).values(), *state.root_reports[-6:]]
        messages = [
            {"role": "system", "content": self.prompts["ORACLE_HARD_FINAL_REVIEW"]},
            {"role": "user", "content": json.dumps({
                "original_query": state.trace.query, "constraint_checklist": state.trace.constraint_checklist,
                "draft_canonical_answer": record.canonical_answer, "draft_answer": record.payload,
                "supporting_rationale": record.thought, "evidence_summary": evidence,
            }, ensure_ascii=False)},
        ]
        # A completed episode has one review at most and no added steps.
        started = perf_counter()
        try:
            if isinstance(self.llm, LLMEngine):
                verdict, record.oracle_prompt_tokens, record.oracle_completion_tokens = (
                    await self.llm.structured_with_usage(messages, HardOracleVerdict)
                )
            else:
                verdict = await self.llm.structured(messages, HardOracleVerdict)
        except Exception as error:
            record.oracle_verdict = "PASS"
            record.oracle_feedback = f"Final review unavailable ({type(error).__name__})."
            return False
        finally:
            record.llm_api_latency_ms += (perf_counter() - started) * 1000
        quote = (verdict.evidence_quote or "").strip()
        grounded = verdict.violation_kind == "DIRECT_CONSTRAINT_CONTRADICTION" and bool(quote) and any(
            quote in excerpt for excerpt in evidence
        )
        warning = verdict.verdict == "DRIFT_WARNING" and (
            verdict.violation_kind == "ENTITY_TYPE_MISMATCH" or grounded
        )
        record.oracle_verdict = "DRIFT_WARNING" if warning else "PASS"
        if warning:
            record.oracle_violation_kind = verdict.violation_kind
            record.oracle_evidence_quote = quote or None
            record.oracle_feedback = verdict.feedback
            record.oracle_missing_constraints = verdict.missing_constraints
            node.add_message("user", f"Final review found a hard issue: {verdict.feedback}")
        return warning


class OursSplayV7(StaticHierV7):
    name = "ours_splay_v7"
    loss_sem_evidence_budget = 6000

    def __init__(self, *args, trigger_mode="selective", **kwargs):
        super().__init__(*args, **kwargs)
        if trigger_mode not in {"selective", "always_first_report"}:
            raise ValueError("Unknown v7 Splay trigger mode")
        if trigger_mode == "always_first_report" and (self.tree_depth != 2 or self.oracle_enabled or not self.v71):
            raise ValueError("Always-Splay uses the frozen v7.2 d=2 protocol")
        self.trigger_mode = trigger_mode

    async def _maybe_promote(self, state, node, record):
        tree = state.tree
        if self.trigger_mode == "always_first_report":
            parent = tree.parent(node.id)
            if (state.trace.transitions or tree.root_id != "u_0"
                    or node.id not in tree.workers or parent not in tree.children("u_0")):
                return False
            target, reason = node.id, "always_first_report"
        else:
            if len(state.trace.transitions) >= 2:
                return False
            started = perf_counter()
            target, reason = await asyncio.to_thread(self._bottleneck_trigger, state, node, record)
            if getattr(self.metrics, "_gpu_id", None) is not None:
                record.gpu_metrics_latency_ms = (perf_counter() - started) * 1000
        if target is None:
            return False

        old_root, depth = tree.root_id, tree.decision_depth(target)
        tree.in_place_splay_invert(target)
        if self.research_protocol_v75:
            state.tenure_circuit_breakers = 0
            state.consecutive_duplicate_blocks[target] = 0
        new_root = tree.nodes[target]
        if self.v71:
            new_root.add_message("user", self._PROMOTION_NOTICE)
        comparative = bool(getattr(record, "comparative_winner", None))
        recent_start = 0
        if comparative and self.symmetric_context:
            first = max(1, record.step + 1 - self.promoted_history_steps)
            recent_start = state.history_offsets[first][target]
        report_history = {message["content"] for message in new_root.dialogue_history[recent_start:]}
        for report_step, report in zip(state.root_report_steps, state.root_reports, strict=True):
            if (self.symmetric_context and not comparative
                    and report_step <= record.step - self.promoted_history_steps):
                continue
            if report not in report_history:
                new_root.add_message("user", report)
                report_history.add(report)
        if target != node.id:
            report = f"Evidence report from {node.id}: {record.payload}"
            if not comparative or report not in report_history:
                new_root.add_message("user", report)
        state.lead_inputs.clear()
        state.active_id = target
        record.applied = False
        record.communication_hops = 0
        state.trace.transitions.append(TransitionTrace(
            record.step, old_root, target, reason, relay_score=record.relay_score,
            decision_depth_before=depth, decision_depth_after=tree.decision_depth(target),
        ))
        return True

    def _bottleneck_trigger(self, state, node, record):
        if node.id in state.tree.workers:
            if self.v71:
                selected = select_web_evidence_spans(
                    state.observations[node.id], state.trace.query, self.metrics, self.tokenizer,
                    budget=self.loss_sem_evidence_budget, min_similarity=self.evidence_min_similarity,
                )
                spans = [span for group in selected.values() for span in group]
                if spans:
                    record.loss_sem = self.metrics.report_semantic_loss(record.payload, spans)
                if self._loss_allows_promotion(state, node, record, spans):
                    return node.id, "loss_sem"
                return None, None
            selected = select_web_evidence(
                state.observations[node.id], state.trace.query, self.metrics, self.tokenizer,
                min_similarity=self.evidence_min_similarity,
            )
            relevant = set().union(*(self._entities(span) for span in selected.values()))
            record.loss_reference_entities = len(relevant)
            if len(relevant) >= 3:
                record.lossy_compression_ratio = summary_entity_loss(relevant, self._entities(record.payload))
                if record.lossy_compression_ratio >= self.tau_loss:
                    return node.id, "loss"
        elif state.lead_inputs.get(node.id):
            middle = self._entities(record.payload)
            for worker, report in state.lead_inputs[node.id].items():
                record.relay_scores_by_worker[worker] = zero_gain_relay(
                    self.metrics.report_similarity(record.payload, report), middle, self._entities(report),
                )
            target = max(record.relay_scores_by_worker, key=record.relay_scores_by_worker.get)
            record.relay_score = record.relay_scores_by_worker[target]
            if self._relay_allows_promotion(state, node, record):
                return target, "relay"
        return None, None

    def _relay_allows_promotion(self, state, node, record):
        return record.relay_score >= self.tau_relay

    def _loss_allows_promotion(self, state, node, record, spans):
        return record.loss_sem is not None and record.loss_sem >= self.tau_loss_sem

    def _entities(self, text):
        return self.metrics.observation_entities(text)[0]


class StaticHierV72(StaticHierV7):
    name = "static_hier_v72"

    def __init__(self, *args, oracle_enabled=False, **kwargs):
        super().__init__(*args, oracle_enabled=oracle_enabled, **kwargs)


class OursSplayV72(OursSplayV7):
    name = "ours_splay_v72"

    def __init__(self, *args, oracle_enabled=False, **kwargs):
        super().__init__(*args, oracle_enabled=oracle_enabled, **kwargs)


class StaticHierV73(StaticHierV72):
    name = "static_hier_v73"

    def __init__(self, *args, prompt_token_limit=4700, promoted_evidence_budget=1500, **kwargs):
        super().__init__(*args, prompt_token_limit=prompt_token_limit,
                         promoted_evidence_budget=promoted_evidence_budget, **kwargs)


class OursSplayV73(OursSplayV72):
    name = "ours_splay_v73"

    def __init__(self, *args, prompt_token_limit=4700, promoted_evidence_budget=1500, **kwargs):
        super().__init__(*args, prompt_token_limit=prompt_token_limit,
                         promoted_evidence_budget=promoted_evidence_budget, **kwargs)


class StaticHierV731(StaticHierV73):
    name = "static_hier_v731"
    protocol_gates = True

    def __init__(self, *args, splay_enabled=False, **kwargs):
        if splay_enabled:
            raise ValueError("Static v7.3.1 cannot enable Splay")
        super().__init__(*args, **kwargs)


class OursSplayV731(OursSplayV73):
    name = "ours_splay_v731"
    protocol_gates = True

    def __init__(self, *args, splay_enabled=True, **kwargs):
        if not splay_enabled:
            raise ValueError("Use the Static policy to disable Splay")
        super().__init__(*args, **kwargs)


class OursSplayV732(OursSplayV731):
    name = "ours_splay_v732"
    protocol_step_type = V732Step

    def __init__(self, *args, m_relay_min_child_reports=2, m_relay_threshold=0.88, **kwargs):
        if m_relay_min_child_reports < 1 or not 0 <= m_relay_threshold <= 1:
            raise ValueError("Expected a positive child report count and a relay threshold in [0, 1]")
        super().__init__(*args, **kwargs)
        self.m_relay_min_child_reports = m_relay_min_child_reports
        self.m_relay_threshold = m_relay_threshold

    def _mark_child_report(self, state, parent):
        super()._mark_child_report(state, parent)
        state.child_reports_received[parent] += 1

    def _relay_allows_promotion(self, state, node, record):
        # Count delivered reports over the whole episode, across assignments.
        record.relay_child_reports_received = state.child_reports_received[node.id]
        record.relay_min_reports_passed = record.relay_child_reports_received >= self.m_relay_min_child_reports
        record.relay_trigger_eligible = record.relay_min_reports_passed and record.relay_score >= self.m_relay_threshold
        return record.relay_trigger_eligible


class OursSplayV74(OursSplayV732):
    name = "ours_splay_v74"
    protocol_step_type = V74Step

    def __init__(self, *args, loss_sem_evidence_budget=1500, loss_sem_min_r_sub_top1=0.575,
                 loss_sem_min_entity_grounding=0.15, **kwargs):
        super().__init__(*args, **kwargs)
        if (loss_sem_evidence_budget != self.promoted_evidence_budget
                or not all(0 <= t <= 1 for t in (loss_sem_min_r_sub_top1, loss_sem_min_entity_grounding))):
            raise ValueError("Expected aligned loss and prompt evidence budgets and evidence thresholds in [0, 1]")
        self.loss_sem_evidence_budget = loss_sem_evidence_budget
        self.loss_sem_min_r_sub_top1 = loss_sem_min_r_sub_top1
        self.loss_sem_min_entity_grounding = loss_sem_min_entity_grounding

    def _loss_allows_promotion(self, state, node, record, spans):
        record.loss_sem_1p5k = record.loss_sem
        record.r_sub_top1 = subgoal_top1(self.metrics, state.assigned_subgoals.get(node.id), spans)
        record.entity_grounding = entity_grounding(self.metrics, record.payload, state.observations[node.id].values())
        relevant = record.r_sub_top1 is not None and record.r_sub_top1 >= self.loss_sem_min_r_sub_top1
        grounded = (record.entity_grounding is not None
                    and record.entity_grounding >= self.loss_sem_min_entity_grounding)
        record.gate_status = {
            (True, True): "PASS", (False, True): "BLOCKED_R_SUB",
            (True, False): "BLOCKED_GROUNDING", (False, False): "BLOCKED_BOTH",
        }[relevant, grounded]
        return relevant and grounded and super()._loss_allows_promotion(state, node, record, spans)


class StaticHierV75(StaticHierV731):
    name = "static_hier_v75"


class OursSplayV75(OursSplayV74):
    name = "ours_splay_v75"


class StaticHierV741(StaticHierV731):
    name = "static_hier_v741"


class OursSplayV741(OursSplayV74):
    name = "ours_splay_v741"

    def __init__(self, *args, splay_min_evaluated_leaves=1, **kwargs):
        super().__init__(*args, **kwargs)
        if not 1 <= splay_min_evaluated_leaves <= len(ThreeTierTree.workers):
            raise ValueError("Minimum evaluated leaves must be between 1 and the number of workers")
        if splay_min_evaluated_leaves > 1 and (
            not self.worker_forced_report_payload_only or self.research_protocol_v75 or self.trigger_mode != "selective"
        ):
            raise ValueError("Comparative Splay requires the selective v7.4.1 protocol")
        self.splay_min_evaluated_leaves = splay_min_evaluated_leaves
        if splay_min_evaluated_leaves > 1:
            self.protocol_step_type = V742Step

    def _bottleneck_trigger(self, state, node, record):
        target, reason = super()._bottleneck_trigger(state, node, record)
        if self.splay_min_evaluated_leaves == 1 or state.first_comparison_complete or state.trace.transitions:
            return target, reason
        if node.id not in state.tree.workers:
            # Continue scoring relays, but block an inversion before the first leaf comparison.
            if record.relay_trigger_eligible:
                record.relay_trigger_eligible = False
            return None, None
        if record.loss_sem is None:
            return None, None
        candidate = {
            "node_id": node.id, "step": record.step, "loss_sem": record.loss_sem,
            "r_sub_top1": record.r_sub_top1, "entity_grounding": record.entity_grounding,
            "qualified": target is not None, "report": record.payload,
        }
        pool = state.evaluated_leaf_reports
        previous = pool.get(node.id)
        if previous is None or not previous["qualified"] or (
            candidate["qualified"] and self._candidate_rank(candidate) > self._candidate_rank(previous)
        ):
            pool[node.id] = candidate
        if len(pool) < self.splay_min_evaluated_leaves:
            if candidate["qualified"]:
                record.deferred_promotion_candidate = candidate
            return None, None
        state.first_comparison_complete = True
        record.comparative_candidates = list(pool.values())
        winner = max((entry for entry in pool.values() if entry["qualified"]),
                     key=self._candidate_rank, default=None)
        if winner is None:
            record.comparative_winner = "NONE"
            return None, None
        record.comparative_winner = winner["node_id"]
        return winner["node_id"], "loss_sem"

    @staticmethod
    def _candidate_rank(candidate):
        return candidate["loss_sem"], candidate["r_sub_top1"]


class OursSplayV742Comp(OursSplayV741):
    name = "ours_splay_v742_comp"
