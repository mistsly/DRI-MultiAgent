"""Information-theoretic in-place re-rooting."""

import asyncio
import json
import logging
from time import perf_counter

from src.core.node import AgentNode
from src.core.web_evidence import select_web_evidence
from src.llm_engine import LLMEngine
from src.metrics.info_theory import residual_text
from src.policies.base import BasePolicy, EpisodeState, StepTrace, TransitionTrace
from src.schemas import AgentAction, AgentRole, HardOracleVerdict, OracleVerdict, StepLLMResult

logger = logging.getLogger(__name__)

_CLEAN_ORACLE_SYSTEM = (
    "You are a read-only final alignment reviewer. Return ONLY a valid OracleVerdict JSON object "
    "with exactly these fields: verdict ('PASS' or 'DRIFT_WARNING'), missing_constraints (array "
    "of strings), feedback (at most 100 words). Never output AgentAction fields such as thought, "
    "action_type, target, payload, canonical_answer, or updated_subgoals. Do not restate dialogue "
    "history. Decide only from the supplied query, residual constraints, draft answer, and evidence."
)

_POST_INVERSION_REJECTION = (
    "REJECTED: You were just promoted to DRI based on promising local evidence. "
    "Before committing FINAL_ANSWER, you MUST perform at least ONE verification action "
    "(either call read_webpage/search_web to verify remaining constraints in GoalResidual, "
    "or DELEGATE to v_3 CrossVerifier)."
)

# v5.2: an inversion needs at least this many steps of headroom for the promoted
# DRI to verify evidence and commit a final answer. Inversions after this cutoff
# would leave too little budget and only add search-path noise.
_INVERSION_TAIL_STEPS = 6


class OursSplayDRIPolicy(BasePolicy):
    name = "ours_splay_dri"
    oracle_enabled = True
    requires_metrics = True

    async def _prepare_web_evidence(self, state: EpisodeState, node: AgentNode) -> dict[int, str] | None:
        if not self.dri_prune_web_evidence or node.id == "u_0" or node.id != state.tree.root_id:
            return None
        pages = {
            index: text for index, text in zip(state.observation_steps[node.id], node.raw_env_observations)
            if state.trace.steps[index - 1].target == "read_webpage"
        }
        query = state.trace.query
        residual = residual_text(node.goal_residual, query)
        goal = "\n".join(dict.fromkeys((query, *residual.splitlines())))
        key = (node.id, goal, tuple(pages))
        if key != state.web_evidence_key:
            state.web_evidence = await asyncio.to_thread(
                select_web_evidence, pages, goal, self.metrics, self.tokenizer,
            )
            state.web_evidence_key = key
        return state.web_evidence

    async def _apply(
        self, state: EpisodeState, node: AgentNode, action: AgentAction, record: StepTrace,
    ) -> None:
        if (
            self.mechanism_hotfix_v5
            and action.action_type == "FINAL_ANSWER"
            and node.id != "u_0" and node.role == AgentRole.DRI
            and state.last_inversion_step is not None
            and state.post_inversion_actions < 1
            and record.step < self.max_steps - 1
        ):
            self._reject(node, record, _POST_INVERSION_REJECTION)
            return
        # v5.2: freeze all Oracle intervention until a real in-place inversion
        # has happened. ``_mid_episode_oracle`` carries the same guard, so both
        # the scheduled review and the final gate stay dormant on non-inversion
        # episodes and Ours follows the same sampling path as Static there.
        if not state.trace.transitions:
            await super()._apply(state, node, action, record)
            return
        oracles = self._oracle_ids(state, node.id)
        if self.mechanism_hotfix_v2:
            if (
                action.action_type == "FINAL_ANSWER" and action.payload.strip()
                and node.id == state.tree.root_id and node.id != "u_0"
                and state.trace.transitions and oracles and state.forced_audit_count < 1
            ):
                state.forced_audit_count += 1
                record.source = "final_oracle_gate"
                verdict = await self._review_oracle(state, node, oracles[0], record, draft=action.payload)
                if verdict.verdict == "DRIFT_WARNING":
                    record.applied = False
                    if self.mechanism_hotfix_v3 and record.step >= 25:
                        state.grace_deadline = min(
                            self.grace_step_cap,
                            max(self.max_steps, record.step + self.grace_steps),
                        )
                    return
            await super()._apply(state, node, action, record)
            return
        if (
            self.mechanism_hotfix and action.action_type == "FINAL_ANSWER" and action.payload.strip()
            and state.trace.transitions and node.id == state.tree.root_id
            and oracles and not state.oracle_reviewed
        ):
            record.source = "final_oracle_gate"
            record.action_type = "CONSULT_ORACLE"
            record.target = oracles[0]
            record.payload = "Review the proposed answer against every atomic constraint: " + json.dumps({
                "proposed_answer": action.payload, "supporting_rationale": action.thought,
            }, ensure_ascii=False)
            self._consult(state, node, oracles[0], record.payload)
            return
        await super()._apply(state, node, action, record)

    async def _dispatch_oracle(
        self, state: EpisodeState, node: AgentNode, oracle_id: str, record: StepTrace,
    ) -> None:
        if self.mechanism_hotfix_v2:
            await self._review_oracle(state, node, oracle_id, record)
        else:
            await super()._dispatch_oracle(state, node, oracle_id, record)

    async def _review_oracle(
        self, state: EpisodeState, node: AgentNode, oracle_id: str, record: StepTrace,
        *, draft: str | None = None,
    ) -> OracleVerdict:
        residual = node.goal_residual
        hard_final = self.final_oracle_hard_only and draft is not None
        context = {
            "original_query": state.trace.query,
            "goal_residual": (
                residual.model_dump() if residual is not None else {
                    "original_query": state.trace.query,
                    "global_constraints": state.trace.global_constraints,
                    "subgoals": [],
                    "visited_dead_ends": [],
                }
            ),
            "draft_answer": draft,
            "review_request": record.payload if draft is None else None,
            "supporting_rationale": record.thought if draft is not None else None,
            "evidence_summary": [item[:1200] for item in node.raw_env_observations[-3:]],
        }
        schema = OracleVerdict
        system = self.prompts.get("ORACLE_CLEAN_REVIEW", _CLEAN_ORACLE_SYSTEM)
        if hard_final:
            schema = HardOracleVerdict
            system = self.prompts["ORACLE_HARD_FINAL_REVIEW"]
            context["draft_canonical_answer"] = record.canonical_answer
            pages = await self._prepare_web_evidence(state, node)
            if pages is not None:
                search_excerpts = [text[:1200] for index, text in zip(
                    state.observation_steps[node.id], node.raw_env_observations,
                ) if state.trace.steps[index - 1].target != "read_webpage"]
                context["evidence_summary"] = [*pages.values(), *search_excerpts[-3:]]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ]
        started = perf_counter()
        try:
            if isinstance(self.llm, LLMEngine):
                verdict, record.oracle_prompt_tokens, record.oracle_completion_tokens = (
                    await self.llm.structured_with_usage(messages, response_model=schema)
                )
            else:
                verdict = await self.llm.structured(messages, response_model=schema)
        except Exception as error:
            warning = not hard_final and ("DRIFT" in str(error).upper() or "WARNING" in str(error).upper())
            verdict = OracleVerdict(
                verdict="DRIFT_WARNING" if warning else "PASS",
                missing_constraints=(
                    ["Oracle review unavailable; verify constraints manually"] if warning else []
                ),
                feedback="Oracle structured call failed; continuing with a conservative fallback verdict.",
            )
            logger.warning(
                "Oracle review fell back to %s after %s", verdict.verdict, type(error).__name__,
            )
        if hard_final and verdict.verdict == "DRIFT_WARNING":
            kind = getattr(verdict, "violation_kind", None)
            quote = (getattr(verdict, "evidence_quote", None) or "").strip()
            contradicted = kind == "DIRECT_CONSTRAINT_CONTRADICTION" and bool(quote) and any(
                quote in excerpt for excerpt in context["evidence_summary"]
            )
            if kind == "ENTITY_TYPE_MISMATCH" or contradicted:
                record.oracle_violation_kind = kind
                record.oracle_evidence_quote = quote or None
            else:
                verdict = OracleVerdict(verdict="PASS", feedback="No supported hard violation in the review.")
        record.llm_api_latency_ms += (perf_counter() - started) * 1000
        record.oracle_verdict = verdict.verdict
        record.oracle_missing_constraints = verdict.missing_constraints
        record.oracle_feedback = verdict.feedback
        state.oracle_steps = 0
        state.active_id = node.id
        if draft is None or verdict.verdict == "DRIFT_WARNING":
            node.add_message("system", "Oracle alignment review. Address the listed constraints: "
                             + verdict.model_dump_json())
        return verdict

    def _score_report(self, parent, child, report, candidate, result, query):
        relay, gravity, elapsed = super()._score_report(
            parent, child, report, candidate, result, query,
        )
        if not self.mechanism_goal_gravity:
            return relay, gravity, elapsed
        scorer = getattr(self.metrics, "calc_goal_conditioned_gravity_shift", None)
        if scorer is None:
            return relay, gravity, elapsed
        goal = residual_text(parent.goal_residual, query)
        if not goal:
            return relay, gravity, elapsed
        started = perf_counter()
        conditioned = scorer(
            child.raw_env_observations,
            parent.raw_env_observations,
            goal,
            **({"query": query} if self.mechanism_hotfix else {}),
        )
        if getattr(self.metrics, "_gpu_id", None) is not None:
            elapsed += (perf_counter() - started) * 1000
        return relay, conditioned, elapsed

    def _can_consider_promotion(self, state: EpisodeState, report: StepTrace, candidate: StepTrace) -> bool:
        tree = state.tree
        if candidate.role != AgentRole.DRI or tree.parent(report.node_id) != candidate.node_id:
            return False
        # v5.2: no inversion in the final tail. The promoted DRI needs enough
        # remaining steps to verify residual constraints before committing.
        if (
            self.mechanism_hotfix_v5
            and candidate.step > self.max_steps - _INVERSION_TAIL_STEPS
        ):
            return False
        # v5.3: require a minimal breadth sweep before any inversion. The root
        # DRI must collect at least two IC reports; otherwise the first wiki
        # hop hijacks the search and L3 multi-hop questions get locked early.
        if (
            self.mechanism_hotfix_v5
            and (candidate.step < self.min_inversion_step or state.total_ic_reports < 2)
        ):
            return False
        if not self.mechanism_hotfix_v2:
            return True
        if (
            report.action_type != "REPORT_UP" or not report.applied
            or report.role != AgentRole.IC or tree.nodes[report.node_id].role != AgentRole.IC
        ):
            return False
        pair = frozenset((candidate.node_id, report.node_id))
        last = state.last_inversion_by_pair.get(pair)
        return last is None or candidate.step - last > self.cooldown_steps

    async def _after_report(
        self,
        state: EpisodeState,
        report: StepTrace,
        candidate: StepTrace,
        result: StepLLMResult,
    ) -> bool:
        if not self._can_consider_promotion(state, report, candidate):
            return False
        scores = await self._record_report_scores(state, report, candidate, result)
        if scores is None:
            return False
        relay, gravity = scores
        old_id, new_id = candidate.node_id, report.node_id
        edge = (old_id, new_id)
        streak = state.relay_streaks.get(edge, 0) + 1 if relay >= self.tau_relay else 0
        state.relay_streaks[edge] = streak
        relay_triggers = streak >= self.k_consecutive_steps
        gravity_triggers = gravity >= self.tau_gravity
        if gravity_triggers and self.mechanism_hotfix:
            child = state.tree.nodes[new_id]
            parent = state.tree.nodes[old_id]
            child_tokens = set(self.tokenizer.encode_ordinary("\n".join(child.raw_env_observations)))
            parent_tokens = set(self.tokenizer.encode_ordinary("\n".join(parent.raw_env_observations)))
            gravity_triggers = (
                len(state.observation_steps[new_id]) >= 2
                and len(child_tokens - parent_tokens) >= 800
            )
        if not (relay_triggers or gravity_triggers):
            return False
        reason = "+".join(
            name for name, triggers in (("relay", relay_triggers), ("gravity", gravity_triggers))
            if triggers
        )
        self._promote(
            state, TransitionTrace(candidate.step, old_id, new_id, reason, relay, gravity),
        )
        return True
