import json

import networkx as nx
import pytest

from src.core.tree_manager import ThreeTierTree
from src.policies.v7 import (
    OursSplayV741, StaticHierV741, V73MiddleAction, V731DelegateOnly, V741ForcedReportPayload,
)
from test_v7 import MockV7LLM, SemanticV7Metrics, policy_for


class PayloadLLM(MockV7LLM):
    async def structured_with_usage(self, messages, model):
        self.schemas.append(model)
        self.messages.append(messages)
        kind, _, payload = next(self.actions)
        assert kind == "REPORT_UP"
        assert set(model.model_json_schema()["properties"]) == {"payload"}
        assert json.loads(messages[1]["content"])["available_actions"] == ["REPORT_UP"]
        return model.model_validate({"payload": payload, "action_type": "TOOL_CALL"}), 10, 1


@pytest.mark.parametrize("policy_type", [StaticHierV741, OursSplayV741])
@pytest.mark.parametrize("breaker", [False, True])
async def test_payload_only_reports_through_depth_four(policy_type, breaker):
    opening = [("DELEGATE", name, "Research") for name in ("d_1", "s_1", "m_1", "w_1")]
    tools = [("TOOL_CALL", "search_web", q) for q in (("a", "a", "a") if breaker else ("a", "b", "c"))]
    up = [("REPORT_UP", parent, "Alice") for parent in ("m_1", "s_1", "d_1", "u_0")]
    actions = opening + tools + up + [("FINAL_ANSWER", None, "Gold")]
    policy, _, web = policy_for(policy_type, actions, tree_depth=4, tau_loss_sem=.28,
                                worker_forced_report_payload_only=True, metrics=SemanticV7Metrics(.1))
    llm = policy.llm = PayloadLLM(actions)
    trace = await policy.run_episode("Question", "Gold")
    assert llm.schemas[1:4] == [V731DelegateOnly] * 3
    assert llm.schemas[7] is V741ForcedReportPayload
    assert llm.schemas[8:11] == [V73MiddleAction] * 3
    assert len(web.calls) == (1 if breaker else 3)
    report = trace.steps[7]
    assert report.worker_forced_report_payload_only and report.action_type == "REPORT_UP"
    assert report.duplicate_tool_circuit_breaker is breaker and report.applied
    assert report.target == "m_1" and report.worker_round_trip_hops == 8
    if policy_type is OursSplayV741:
        assert [s.relay_child_reports_received for s in trace.steps[8:11]] == [1, 1, 1]
        assert not any(s.relay_min_reports_passed for s in trace.steps[8:11])


async def test_depth_four_relay_promotes_after_two_delivered_reports():
    actions = [("DELEGATE", name, "Research") for name in ("d_1", "s_1", "m_1", "w_1")]
    actions += [("TOOL_CALL", "search_web", "a"), ("REPORT_UP", "m_1", "Alice"),
                ("DELEGATE", "w_1", "Check Alice"), ("REPORT_UP", "m_1", "Alice"),
                ("REPORT_UP", "s_1", "Alice"), ("FINAL_ANSWER", None, "Gold")]
    policy, llm, _ = policy_for(OursSplayV741, actions, tree_depth=4, tau_loss_sem=.28,
                                worker_forced_report_payload_only=True, metrics=SemanticV7Metrics(.1))
    trace = await policy.run_episode("Question", "Gold")
    assert trace.steps[8].relay_min_reports_passed
    assert trace.transitions[0].reason == "relay" and trace.transitions[0].decision_depth_before == 4
    meta = json.loads(llm.messages[9][1]["content"])
    assert meta["node_id"] == "w_1" and set(meta["children"]) == {"w_2", "w_3", "w_4"}
    assert "REPORT_UP" not in meta["available_actions"]


def test_depth_four_graph_invariants():
    tree = ThreeTierTree(depth=4)
    assert all(tree.decision_depth(w) == 4 for w in tree.workers)
    assert len(tree.nodes) == 15 and nx.is_arborescence(tree.G)
    tree.in_place_splay_invert("w_4")
    assert nx.is_arborescence(tree.G) and tree.decision_depth("w_4") == 0
