from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentRole(str, Enum):
    DRI = "DRI"
    IC = "IC"
    GLOBAL_ALIGNMENT_ORACLE = "GLOBAL_ALIGNMENT_ORACLE"


class SubGoal(BaseModel):
    id: str
    description: str
    status: Literal["PENDING", "IN_PROGRESS", "VERIFIED"] = "PENDING"
    assigned_to: str | None = None
    evidence_summary: str | None = None


class GoalResidual(BaseModel):
    """Transferable task state independent of each node's local context."""

    original_query: str
    global_constraints: list[str]
    subgoals: list[SubGoal]
    visited_dead_ends: list[str] = Field(default_factory=list)
    verified_clues: list[str] = Field(default_factory=list)


class AgentAction(BaseModel):
    thought: str = Field(description="Keep thought concise (strictly < 120 words).")
    action_type: Literal[
        "TOOL_CALL", "DELEGATE", "REPORT_UP", "CONSULT_ORACLE", "FINAL_ANSWER"
    ]
    target: str | None = Field(
        default=None, description="Tool name (search_web/read_webpage) or target node ID"
    )
    payload: str = Field(
        description=(
            "Search query or URL, delegation instruction, report, or final answer. "
            "For FINAL_ANSWER keep payload to ONE or TWO core evidence sentences, strictly "
            "under 40 words. For other actions keep it concise (strictly < 200 words), "
            "summarize key facts and NEVER paste raw webpage text dumps."
        )
    )
    canonical_answer: str | None = Field(
        default=None,
        description=(
            "Leave as null during TOOL_CALL, DELEGATE, REPORT_UP, or CONSULT_ORACLE. "
            "For FINAL_ANSWER, put ONLY the exact target entity, name, date, or number as "
            "the shortest normalized string (no full sentences or explanation). The "
            "evaluator scores this field as the primary answer."
        ),
    )
    oracle_verdict: Literal["PASS", "DRIFT_WARNING"] | None = None
    updated_subgoals: list[SubGoal] | None = Field(
        default=None, description="Subgoal updates for the current DRI"
    )


class FinalAnswerAction(AgentAction):
    action_type: Literal["FINAL_ANSWER"]

    @field_validator("payload")
    @classmethod
    def require_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Submit a non-empty answer")
        return value


class ForcedFinalAnswer(BaseModel):
    """Last-step schema with no tool or delegation fields."""

    model_config = ConfigDict(extra="forbid")

    reasoning_summary: str = Field(
        description="Brief synthesis of gathered evidence (<100 words)"
    )
    short_canonical_answer: str = Field(
        description=(
            "ONLY the exact target entity, name, date, or number required by the question "
            "(e.g., 'Jamestown', '1997'). NO full sentences or extra explanations."
        )
    )

    @field_validator("short_canonical_answer")
    @classmethod
    def require_short_answer(cls, value: str) -> str:
        answer = value.strip()
        if not answer:
            raise ValueError("Submit a non-empty short answer")
        return answer


class OracleVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "DRIFT_WARNING"] = Field(
        description="Use PASS if the answer meets all original constraints and the evidence suffices, otherwise DRIFT_WARNING."
    )
    missing_constraints: list[str] = Field(
        default_factory=list, description="List missing or unverified original constraints for DRIFT_WARNING."
    )
    feedback: str = Field(description="Concise correction and follow-up advice in at most 100 words.")

    @field_validator("feedback")
    @classmethod
    def limit_feedback(cls, value: str) -> str:
        if len(value.split()) > 100:
            raise ValueError("Oracle feedback must be at most 100 words")
        return value


class HardOracleVerdict(OracleVerdict):
    verdict: Literal["PASS", "DRIFT_WARNING"] = Field(
        description="Default to PASS. Warn only for a clear type mismatch or direct evidence of contradiction."
    )
    missing_constraints: list[str] = Field(
        default_factory=list, description="Only explicitly violated original-query requirements."
    )
    violation_kind: Literal["ENTITY_TYPE_MISMATCH", "DIRECT_CONSTRAINT_CONTRADICTION"] | None = None
    evidence_quote: str | None = Field(
        default=None, description="An exact quote from supplied tool evidence for a direct contradiction."
    )


class PromotionAgentAction(AgentAction):
    promote_child_to_dri: bool = Field(
        description="Whether the reporting child should take ownership of this task"
    )


class StepLLMResult(BaseModel):
    action: AgentAction
    token_logprobs: list[float]
    logprobs_fallback: bool = False
    prompt_tokens: int
    completion_tokens: int
