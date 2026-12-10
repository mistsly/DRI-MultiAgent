import json
import os
from pathlib import Path

import pytest

from src.policies.v7 import OursSplayV74, OursSplayV732
from test_v7 import SemanticV7Metrics, policy_for


@pytest.mark.parametrize(("similarity", "report", "status", "promoted"), [
    (.574, "Alice", "BLOCKED_R_SUB", False),
    (.575, "Madrid", "BLOCKED_GROUNDING", False),
    (.574, "Madrid", "BLOCKED_BOTH", False),
    (.575, "Alice", "PASS", True),
])
async def test_v74_gates_leaf_promotion(similarity, report, status, promoted):
    class Metrics(SemanticV7Metrics):
        def rank_evidence_spans(self, query, spans):
            return [similarity if query == "Specific search" else 1.] * len(spans)

        def observation_entities(self, text):
            return set(text.split()) & {"Alice", "Madrid"}, 0

    actions = [("DELEGATE", "m_1", "Research"), ("DELEGATE", "w_1", "Specific search"),
               ("TOOL_CALL", "search_web", "Source"), ("REPORT_UP", "m_1", report)]
    if not promoted:
        actions += [("REPORT_UP", "u_0", report)]
    policy, _, _ = policy_for(OursSplayV74, actions + [("FINAL_ANSWER", None, "Gold")],
                              metrics=Metrics(.28), tau_loss_sem=.28)
    trace = await policy.run_episode("Original", "Gold")
    step = trace.steps[3]
    assert step.loss_sem_1p5k == .28 and step.r_sub_top1 == similarity
    assert step.entity_grounding == (1. if report == "Alice" else 0.)
    assert step.gate_status == status
    assert bool(trace.transitions) == promoted


def test_v732_retains_6000_loss_budget():
    assert OursSplayV732.loss_sem_evidence_budget == 6000


@pytest.mark.skipif(os.environ.get("RUN_DRI_GPU_TEST") != "1", reason="requires local CUDA models")
def test_v74_production_features_exactly_replay_all_a1_events():
    from src.core.gpu_metrics import GPUMetrics
    from src.core.web_evidence import select_web_evidence_spans
    from src.policies.evidence_gate import entity_grounding, subgoal_top1

    root = Path(__file__).resolve().parents[1]
    trace = root / "results/oos_blind_v732_ours_20261204/paired/traces.jsonl"
    event_file = root / "results/route_a_gate_calibration_20261204/events.json"
    if not trace.is_file() or not event_file.is_file():
        pytest.skip("A1 local archives are required")
    events = json.loads(event_file.read_text())
    episodes = {r["run"]["sample_id"]: r["trace"] for r in map(json.loads, trace.open())}
    gpu = GPUMetrics()
    assert len(events) == 53
    for event in events:
        t = episodes[event["id"]]
        pages = {i: t["steps"][i - 1]["observation"] for i in event["observation_steps"]}
        spans = [s for group in select_web_evidence_spans(
            pages, t["query"], gpu, gpu.tokenizer, budget=1500, min_similarity=.5,
        ).values() for s in group]
        assert subgoal_top1(gpu, event["subgoal"], spans) == event["r_sub_top1"]
        assert entity_grounding(gpu, event["report"], pages.values()) == event["entity_grounding"]
        assert gpu.report_semantic_loss(event["report"], spans) == event["loss_1p5k"]
