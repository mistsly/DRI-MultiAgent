import numpy as np

from src.metrics.info_theory import (
    cosine_similarity,
    goal_conditioned_gravity,
    observation_summary,
    residual_text,
)
from src.schemas import GoalResidual, SubGoal


def test_residual_text_keeps_unresolved_subgoals_only():
    residual = GoalResidual(
        original_query="Who wrote the book?",
        global_constraints=["Identify the author", "Provide the year"],
        subgoals=[
            SubGoal(id="s1", description="Find the publisher", status="VERIFIED"),
            SubGoal(id="s2", description="Find the author", status="PENDING"),
        ],
    )
    text = residual_text(residual, "fallback")
    assert "Identify the author" in text
    assert "Find the author" in text
    assert "Find the publisher" not in text
    assert residual_text(None, "fallback") == "fallback"


def test_observation_summary_uses_newest_evidence():
    summary = observation_summary(
        [
            "ancient evidence", "older evidence", "old evidence",
            "new evidence A", "new evidence B",
        ]
    )
    assert "ancient evidence" not in summary
    assert "older evidence" not in summary
    assert "new evidence A" in summary
    assert "new evidence B" in summary


def test_goal_conditioned_gravity_floors_and_scales_by_s_squared():
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == 0.0
    assert goal_conditioned_gravity(20.0, 0.3) == 20.0 * 0.09
    assert goal_conditioned_gravity(20.0, -2.0) == 20.0 * 0.01
    assert goal_conditioned_gravity(0.0, 0.9) == 0.0
