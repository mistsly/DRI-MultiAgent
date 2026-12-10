from dataclasses import dataclass, field

from src.schemas import AgentRole, GoalResidual


@dataclass
class AgentNode:
    id: str
    specialty: str
    role: AgentRole
    goal_residual: GoalResidual | None = None
    dialogue_history: list[dict[str, str]] = field(default_factory=list)
    raw_env_observations: list[str] = field(default_factory=list)

    def add_message(self, role: str, content: str) -> None:
        self.dialogue_history.append({"role": role, "content": content})

    def observe(self, content: str) -> None:
        self.raw_env_observations.append(content)
