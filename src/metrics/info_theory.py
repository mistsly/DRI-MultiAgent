"""Goal-residual conditioned information-gravity helpers (v5.4)."""

from __future__ import annotations

import numpy as np

from src.schemas import GoalResidual

MIN_GOAL_SIMILARITY = 0.1
MAX_OBSERVATION_CHARS = 6000
MAX_OBSERVATIONS = 3


def observation_summary(observations: list[str] | None) -> str:
    """Select the newest local evidence as the observation embedding text."""
    if not observations:
        return ""
    cleaned = [text.strip() for text in observations if text and text.strip()]
    if not cleaned:
        return ""
    picked = cleaned[-MAX_OBSERVATIONS:]
    budget = MAX_OBSERVATION_CHARS // len(picked)
    return "\n".join(text[-budget:] for text in picked)[:MAX_OBSERVATION_CHARS]


def residual_text(residual: GoalResidual | None, query: str = "") -> str:
    """Render unresolved goal residual text for semantic conditioning."""
    if residual is None:
        return query.strip()
    parts = [*residual.global_constraints]
    parts.extend(
        subgoal.description
        for subgoal in residual.subgoals
        if subgoal.status != "VERIFIED" and subgoal.description.strip()
    )
    if residual.original_query.strip():
        parts.append(residual.original_query.strip())
    if not parts and query.strip():
        parts.append(query.strip())
    return "\n".join(dict.fromkeys(part for part in parts if part.strip()))


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Clamp cosine similarity to [0, 1] for retrieval-style embeddings."""
    if left.size == 0 or right.size == 0:
        return MIN_GOAL_SIMILARITY
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0.0:
        return MIN_GOAL_SIMILARITY
    return float(np.clip(np.dot(left, right) / denominator, 0.0, 1.0))


def goal_conditioned_gravity(raw_shift: float, similarity: float) -> float:
    """Apply s_goal^2 attenuation with a 0.1 similarity floor."""
    if raw_shift <= 0.0:
        return 0.0
    score = max(MIN_GOAL_SIMILARITY, min(float(similarity), 1.0))
    return float(raw_shift * score * score)


def zero_gain_relay(similarity: float, middle_entities: set[str], worker_entities: set[str]) -> float:
    novelty = len(middle_entities - worker_entities) / max(1, len(middle_entities))
    return float(np.clip(similarity, 0.0, 1.0)) * (1 - novelty)


def summary_entity_loss(relevant_entities: set[str], report_entities: set[str]) -> float | None:
    if len(relevant_entities) < 3:
        return None
    return 1 - len(relevant_entities & report_entities) / len(relevant_entities)


def summary_semantic_loss(report: np.ndarray, chunks: np.ndarray) -> float:
    """Cosine distance to the equally weighted centroid of the top spans."""
    return 1 - cosine_similarity(report.astype(np.float32), chunks.astype(np.float32).mean(axis=0))
