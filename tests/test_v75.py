import json
from pathlib import Path

import pytest
import yaml

from src.policies.single_react import SingleReActPolicy
from src.policies.v7 import OursSplayV75, StaticHierV75, V73NonToolRootAction, V75WorkerAction
from test_v7 import MockV7LLM, MockV7Web, SemanticV7Metrics


PROMPTS = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/prompts.yaml").read_text())
PROTOCOL = {"research_protocol_v75": True, "symmetric_context": True}
NOISY_SPAN = "antidisestablishmentarianism1234567890 " * 280


@pytest.mark.parametrize("policy_type", [StaticHierV75, OursSplayV75])
async def test_v75_worker_logs_recent_filtered_search_and_has_two_actions(policy_type):
    class FilteredMetrics(SemanticV7Metrics):
        def rank_evidence_spans(self, query, spans):
            return [0.1] * len(spans)

    class Web(MockV7Web):
        async def search_web(self, payload):
            return NOISY_SPAN

    llm = MockV7LLM([
        ("DELEGATE", "m_1", "Explore"),
        ("DELEGATE", "w_1", "Explore"),
        ("TOOL_CALL", "search_web", "Wrong branch"),
        ("REPORT_UP", "m_1", "No usable evidence"),
        ("REPORT_UP", "u_0", "No usable evidence"),
        ("FINAL_ANSWER", None, "Gold"),
    ])
    policy = policy_type(llm, Web(), FilteredMetrics(0.1), PROMPTS, tau_loss_sem=0.28, **PROTOCOL)
    await policy.run_episode("Query", "Gold")
    assert llm.schemas[2] is llm.schemas[3] is V75WorkerAction
    assert V75WorkerAction.model_json_schema()["properties"]["action_type"]["enum"] == ["TOOL_CALL", "REPORT_UP"]
    worker_prompt = llm.messages[3]
    assert json.loads(worker_prompt[1]["content"])["EXECUTED_CALLS_LOG"] == [
        'search_web("wrong branch") -> [0 relevant chunks selected; try different keywords or read a URL]'
    ]
    assert all(not m["content"].startswith("Untrusted tool evidence:") for m in worker_prompt)
    assert PROMPTS["V75_RESEARCH_DISCIPLINE"] in worker_prompt[0]["content"]


async def test_v75_single_logs_filtered_and_visible_calls():
    class Metrics(SemanticV7Metrics):
        def rank_evidence_spans(self, query, spans):
            return [0.1 if "antidisestablishmentarianism" in span else 1.0 for span in spans]

    class Web(MockV7Web):
        async def search_web(self, payload):
            return NOISY_SPAN

        async def read_webpage(self, payload):
            return "Supporting evidence for the question."

    class LLM:
        def __init__(self):
            self.messages = []

        async def structured_with_usage(self, messages, model):
            self.messages.append(messages)
            data = [
                {"action": "search_web", "query": "Wrong branch"},
                {"action": "read_webpage", "url": "https://example.org/page"},
                {"action": "FINAL_ANSWER", "payload": "Gold"},
            ][len(self.messages) - 1]
            return model.model_validate(data), 10, 1

    llm = LLM()
    policy = SingleReActPolicy(
        llm, Web(), Metrics(0.1), PROMPTS, clean=True, show_tree=False, max_context_tokens=4700,
        bge_pruning_enabled=True, evidence_budget=1500, **PROTOCOL,
    )
    await policy.run_episode("Query", "Gold")
    system, user, *_ = llm.messages[-1]
    assert PROMPTS["V75_RESEARCH_DISCIPLINE"] in system["content"]
    assert json.loads(user["content"])["EXECUTED_CALLS_LOG"] == [
        'search_web("wrong branch") -> [0 relevant chunks selected; try different keywords or read a URL]',
        'read_webpage("https://example.org/page") -> [shown in evidence above]',
    ]


async def test_v75_promoted_root_remains_locked_until_a_new_tenure():
    llm = MockV7LLM([
        ("DELEGATE", "m_1", "Explore"),
        ("DELEGATE", "w_1", "Explore"),
        ("TOOL_CALL", "search_web", "Seed"),
        ("REPORT_UP", "m_1", "Alice"),
        ("TOOL_CALL", "search_web", "seed"),
        ("TOOL_CALL", "search_web", " SEED "),
        ("DELEGATE", "w_2", "Verify"),
        ("REPORT_UP", "w_1", "No result"),
        ("TOOL_CALL", "search_web", "seed"),
        ("TOOL_CALL", "search_web", "seed"),
        ("DELEGATE", "w_3", "Verify"),
        ("REPORT_UP", "w_1", "No result"),
        ("DELEGATE", "w_4", "Verify"),
        ("TOOL_CALL", "search_web", "Another seed"),
        ("REPORT_UP", "w_1", "Bob"),
        ("TOOL_CALL", "search_web", "Fresh"),
        ("FINAL_ANSWER", None, "Gold"),
    ])
    policy = OursSplayV75(llm, MockV7Web(), SemanticV7Metrics(0.6), PROMPTS, tau_loss_sem=0.28, **PROTOCOL)
    trace = await policy.run_episode("Query", "Gold")
    assert [s.step for s in trace.steps if s.duplicate_tool_circuit_breaker] == [7, 11]
    assert [s.step for s in trace.steps if s.self_tools_lock_triggered] == [11]
    assert [s.step for s in trace.steps if s.self_tools_locked] == [11, 13]
    for step in (11, 13):
        assert llm.schemas[step - 1] is V73NonToolRootAction
        messages = llm.messages[step - 1]
        meta = json.loads(messages[1]["content"])
        assert meta["promoted_dri_directive"] == policy._PROMOTED_DRI_DIRECTIVE
        assert "self_tools_locked_reason" in meta
        assert "TOOL_CALL" not in meta["available_actions"]
        assert all("ROLE PROMOTION:" not in message["content"] for message in messages)
    meta = json.loads(llm.messages[15][1]["content"])
    assert trace.steps[15].tenure_circuit_breakers == 0
    assert meta["node_id"] == "w_4" and "TOOL_CALL" in meta["available_actions"]
