"""Ablations over the ownership trigger, Oracle, and gravity threshold."""

from src.core.node import AgentNode
from src.policies.base import EpisodeState, StepTrace, TransitionTrace
from src.policies.ours_splay_dri import OursSplayDRIPolicy
from src.schemas import AgentAction, AgentRole, PromotionAgentAction, StepLLMResult


class WoQuantMetricPolicy(OursSplayDRIPolicy):
    name = "wo_quant_metric"
    requires_metrics = False

    def _response_model(self, state: EpisodeState, node: AgentNode) -> type[AgentAction]:
        if state.pending_report is not None and node.role == AgentRole.DRI:
            return PromotionAgentAction
        return super()._response_model(state, node)

    def _role_prompt(self, state: EpisodeState, node: AgentNode) -> str:
        prompt = super()._role_prompt(state, node)
        if self._response_model(state, node) is PromotionAgentAction:
            prompt += (
                "\nA direct child just reported. Set promote_child_to_dri based on your "
                "qualitative judgment of whether that child should own the task."
            )
        return prompt

    async def _after_report(
        self,
        state: EpisodeState,
        report: StepTrace,
        candidate: StepTrace,
        result: StepLLMResult,
    ) -> bool:
        if not isinstance(result.action, PromotionAgentAction) or not result.action.promote_child_to_dri:
            return False
        old_id, new_id = candidate.node_id, report.node_id
        if not self._can_consider_promotion(state, report, candidate):
            return False
        self._promote(state, TransitionTrace(candidate.step, old_id, new_id, "llm_judgment"))
        return True


class WoOraclePolicy(OursSplayDRIPolicy):
    name = "wo_oracle"
    oracle_enabled = False


class TauSweepPolicy(OursSplayDRIPolicy):
    name = "tau_sweep"
