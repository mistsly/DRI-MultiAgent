import json

import pytest

from src.policies.v7 import OursSplayV742Comp, StaticHierV741, V741ForcedReportPayload
from test_v7 import SemanticV7Metrics, policy_for
from test_v741 import PayloadLLM


async def test_flat_root_routes_directly_to_all_workers():
    actions = [("DELEGATE", "w_4", "Check evidence")]
    actions += [("TOOL_CALL", "search_web", query) for query in ("one", "two", "three")]
    actions += [("REPORT_UP", "u_0", "Alice"), ("FINAL_ANSWER", None, "Gold")]
    policy, _, _ = policy_for(StaticHierV741, actions, tree_depth=1, tau_loss_sem=.28,
                                symmetric_context=True, worker_forced_report_payload_only=True)
    llm = policy.llm = PayloadLLM(actions)
    trace = await policy.run_episode("Question", "Gold")
    meta = json.loads(llm.messages[0][1]["content"])
    assert set(meta["children"]) == {"w_1", "w_2", "w_3", "w_4"}
    assert meta["available_actions"] == ["DELEGATE"] and not meta["permitted_tools"]
    assert llm.schemas[4] is V741ForcedReportPayload and trace.steps[4].target == "u_0"
    assert trace.steps[4].worker_round_trip_hops == 2 and not trace.transitions


@pytest.mark.parametrize(("first_loss", "second_loss", "winner"), [
    (.5, .65, "w_2"), (.65, .12, "w_1"), (.65, .50, "w_1"), (.10, .12, "NONE"),
])
async def test_distinct_leaf_comparison_preserves_reports(first_loss, second_loss, winner):
    class Metrics(SemanticV7Metrics):
        def report_semantic_loss(self, report, spans):
            return second_loss if "SECOND" in report else first_loss

    actions = [("DELEGATE", "m_1", "Investigate"), ("DELEGATE", "w_1", "Find Alice"),
               ("TOOL_CALL", "search_web", "branch one"), ("REPORT_UP", "m_1", "Alice FIRST"),
               ("DELEGATE", "w_1", "Check Alice again"), ("REPORT_UP", "m_1", "Alice FIRST"),
               ("REPORT_UP", "u_0", "Alice ARCHIVED"),
               ("DELEGATE", "m_1", "Investigate second branch"), ("DELEGATE", "w_2", "Find Bob"),
               ("TOOL_CALL", "search_web", "branch two"), ("REPORT_UP", "m_1", "Bob SECOND")]
    if winner == "NONE":
        actions += [("REPORT_UP", "u_0", "Bob and Alice")]
    actions += [("FINAL_ANSWER", None, "Gold")]
    policy, llm, _ = policy_for(OursSplayV742Comp, actions, tau_loss_sem=.28, symmetric_context=True,
                                 worker_forced_report_payload_only=True, splay_min_evaluated_leaves=2,
                                 metrics=Metrics(0))
    trace = await policy.run_episode("Question", "Gold")
    assert bool(trace.steps[3].deferred_promotion_candidate) == (first_loss >= .28)
    assert trace.steps[5].comparative_candidates is None
    assert trace.steps[6].relay_min_reports_passed and not trace.steps[6].relay_trigger_eligible
    comparison = trace.steps[10]
    assert comparison.comparative_winner == winner
    assert {x["node_id"] for x in comparison.comparative_candidates} == {"w_1", "w_2"}
    if winner == "NONE":
        assert not trace.transitions and trace.final_dri_id == "u_0"
        return
    assert [(t.step, t.new_dri_id) for t in trace.transitions] == [(11, winner)]
    assert trace.final_dri_observations == ["Alice Bob France Paris"]
    if winner == "w_1":
        messages = llm.messages[11]
        assert "Evidence report from w_2: Bob SECOND" in str(messages)
        assert "Evidence report from m_1: Alice ARCHIVED" in str(messages)
        assert any("Untrusted tool evidence:" in m["content"] and "branch one" in m["content"] for m in messages)
