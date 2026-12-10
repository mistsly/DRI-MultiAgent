"""Local evidence features calibrated in Route A1."""

import re
import unicodedata


def normalize_entity(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def subgoal_top1(metrics, subgoal, spans):
    return max(metrics.rank_evidence_spans(subgoal, spans)) if subgoal and spans else None


def entity_grounding(metrics, report, observations):
    named, _ = metrics.observation_entities(re.sub(r"https?://\S+", "", report))
    stop = {"a", "the", "of", "one", "first", "second", "new", "today", "wikipedia", "source",
            "google", "initial", "web", "search", "key findings", "united states"}
    entities = {normalize_entity(e) for e in named}
    entities = {e for e in entities if len(e) >= 3 and e not in stop and any(c.isalpha() for c in e)}
    if not entities:
        return None
    pages = [f" {normalize_entity(page)} " for page in observations]
    return sum(any(f" {e} " in page for page in pages) for e in entities) / len(entities)
