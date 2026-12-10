import pytest
from pydantic import ValidationError

from src.llm_engine import SingleCallResult
from src.policies.single_react import SingleForcedFinalAnswer, SingleReActAction, SingleReActPolicy


@pytest.mark.asyncio
async def test_clean_single_keeps_verbatim_observations_and_forces_only_the_last_call():
    class Web:
        async def read_webpage(self, url):
            return "chapter " * 1000 + url

    class LLM:
        def __init__(self):
            self.calls = 0

        async def complete_once(self, messages, response_model, *, capture_context_overflow=False):
            self.calls += 1
            assert capture_context_overflow
            if self.calls == 2:
                assert messages[-1]["content"].endswith("chapter " * 1000 + "https://example.org/1")
            if self.calls == 4:
                assert response_model is SingleForcedFinalAnswer
                assert messages[-2]["content"].endswith("https://example.org/3")
                assert "Tools are unavailable" in messages[-1]["content"]
                assert not any(m["role"] == "assistant" for m in messages)
                assert all("https://example.org/1" not in m["content"] for m in messages)
                data = {"answer": "Exact answer", "thought": None}
            else:
                assert response_model is SingleReActAction
                data = {"action": "read_webpage", "url": f"https://example.org/{self.calls}"}
            return SingleCallResult(response_model.model_validate(data), 100, 10, 1)

    llm = LLM()
    policy = SingleReActPolicy(llm, Web(), None, {}, clean=True, show_tree=False, max_steps=4, max_context_tokens=1500)
    trace = await policy.run_episode("Question", "Exact answer")
    assert trace.final_canonical_answer == "Exact answer"
    assert llm.calls == sum(s.llm_requests for s in trace.steps) == 4
    assert [s.source for s in trace.steps] == ["agent"] * 3 + ["last_step_commit"]
    assert not trace.transitions and {s.node_id for s in trace.steps} == {"u_0"}
    assert trace.steps[-1].dropped_history_turns == 2
    assert all(s.observation.startswith("chapter " * 1000) for s in trace.steps[:-1])


def test_single_schema_permits_aliases_but_no_router_or_oracle_actions():
    action = SingleReActAction.model_validate({
        "action": "call tool", "tool_name": "SEARCH_WEB", "arguments": {"query": "a fact"},
        "thought": None, "extra": "ignore",
    })
    assert action.action_type == "TOOL_CALL" and action.payload == "a fact" and action.thought == ""
    with pytest.raises(ValidationError):
        SingleReActAction.model_validate({"action": "CONSULT_ORACLE", "payload": "Check"})
    with pytest.raises(ValidationError):
        SingleForcedFinalAnswer.model_validate({"action_type": "TOOL_CALL", "payload": "https://example.org"})


@pytest.mark.asyncio
async def test_step_36_cannot_apply_tool_or_leave_blank():
    class Web:
        calls = 0

        async def search_web(self, query):
            self.calls += 1
            return "Evidence"

    class LLM:
        calls = 0

        async def complete_once(self, messages, response_model, **options):
            self.calls += 1
            if self.calls == 36:
                assert response_model is SingleForcedFinalAnswer
                properties = response_model.model_json_schema()["properties"]
                assert properties["action_type"]["const"] == "FINAL_ANSWER"
                assert not {"target", "payload", "tool"} & properties.keys()
                with pytest.raises(ValidationError):
                    response_model.model_validate({"action_type": "TOOL_CALL", "short_canonical_answer": "x"})
                with pytest.raises(ValidationError):
                    response_model.model_validate({"short_canonical_answer": " "})
                return SingleCallResult(None, 10, 1, 1, "Invalid structured completion")
            return SingleCallResult(response_model.model_validate({"action": "search_web", "query": "q"}), 10, 1, 1)

    web = Web()
    trace = await SingleReActPolicy(LLM(), web, None, {}, clean=True, show_tree=False, max_steps=36).run_episode("Q", "A")
    assert web.calls == 35 and len(trace.steps) == 36
    assert trace.steps[-1].action_type == "FINAL_ANSWER" and trace.final_answer == "Unknown"
    assert trace.steps[-1].source == "last_step_abstention" and not trace.steps[-1].applied


@pytest.mark.asyncio
async def test_bge_single_uses_receipts_and_exact_shared_evidence_budget():
    import json
    import tiktoken

    tokenizer = tiktoken.get_encoding("cl100k_base")
    page = " ".join(f"prefix clause number {i} encodes evidence" for i in range(2700))

    class Web:
        async def read_webpage(self, url):
            return page + url

    class Metrics:
        def __init__(self):
            self.goals = []

        def rank_evidence_spans(self, goal, chunks):
            self.goals.append(goal)
            return [1] * len(chunks)

    class LLM:
        calls = 0

        async def complete_once(self, messages, response_model, **options):
            self.calls += 1
            excerpts = [json.loads(m["content"].removeprefix("Untrusted tool evidence: "))["verbatim"]
                        for m in messages if m["content"].startswith("Untrusted tool evidence: ")]
            assert all(page not in m["content"] for m in messages)
            if self.calls > 1:
                assert excerpts and sum(len(tokenizer.encode_ordinary(t)) for t in excerpts) <= 3500
                assert any('"status": "ok"' in m["content"] for m in messages)
            data = ({"short_canonical_answer": "A"} if self.calls == 3 else
                    {"action": "read_webpage", "url": f"https://example.org/{self.calls}", "thought": f"link {self.calls}"})
            return SingleCallResult(response_model.model_validate(data), 100, 1, 1)

    metrics = Metrics()
    policy = SingleReActPolicy(LLM(), Web(), metrics, {}, clean=True, show_tree=False, max_steps=3,
                               bge_pruning_enabled=True)
    trace = await policy.run_episode("Q", "A")
    assert metrics.goals == ["Q\nCurrent subgoal: link 1", "Q\nCurrent subgoal: link 2"]
    assert trace.steps[0].observation == page + "https://example.org/1"
    assert 0 < trace.steps[-1].web_evidence_prompt_tokens <= 3500
    assert trace.final_answer == "A" and trace.steps[-1].source == "last_step_commit"


async def test_symmetric_single_uses_the_same_prompt_gates_and_duplicate_breaker():
    import json
    import tiktoken
    from src.llm_engine import PromptBudget
    from src.policies.research_protocol import quoted_evidence_tokens
    from src.policies.single_react import SingleFinalOnly, SingleToolOnly

    tokenizer = tiktoken.get_encoding("cl100k_base")
    page = " ".join(f"clause {i} has supporting evidence" for i in range(2000))

    class Web:
        calls = []

        async def search_web(self, query):
            self.calls.append(query)
            return page

    class Metrics:
        goals = []

        def rank_evidence_spans(self, goal, spans):
            self.goals.append(goal)
            return [1] * len(spans)

    class LLM:
        count = 0

        async def structured_with_usage(self, messages, model):
            self.count += 1
            assert PromptBudget(tokenizer, 4700).size(messages) <= 4700
            assert quoted_evidence_tokens(tokenizer, messages) <= 1500
            assert page not in str(messages)
            if self.count == 1:
                assert model is SingleToolOnly
                with pytest.raises(ValidationError):
                    model.model_validate({"action_type": "FINAL_ANSWER", "payload": "Early"})
            if self.count >= 8:
                metadata = json.loads(messages[1]["content"])
                assert metadata["FORBIDDEN_DUPLICATE_QUERIES"] == [{"tool": "search_web", "request": "q1"}]
                text = str(messages)
                assert "Earlier executed queries/URLs:" in text
                assert "thought1" not in text and "thought6" in text
                assert "DUPLICATE_THOUGHT" not in text
            if self.count == 9:
                assert model is SingleFinalOnly
                assert "duplicate_circuit_breaker" in metadata
                with pytest.raises(ValidationError):
                    model.model_validate({"action_type": "TOOL_CALL", "target": "search_web", "payload": "q"})
                data = {"action_type": "FINAL_ANSWER", "payload": "Gold"}
            else:
                data = {"action_type": "TOOL_CALL", "target": "search_web",
                        "payload": f"q{self.count}" if self.count <= 6 else " Q1 ",
                        "thought": f"thought{self.count}" if self.count <= 6 else "DUPLICATE_THOUGHT"}
            return model.model_validate(data), 100, 10

    web, metrics = Web(), Metrics()
    policy = SingleReActPolicy(LLM(), web, metrics, {}, clean=True, show_tree=False, max_steps=12,
                               max_context_tokens=4700, evidence_budget=1500, bge_pruning_enabled=True,
                               symmetric_context=True)
    trace = await policy.run_episode("Question", "Gold")
    assert web.calls == [f"q{i}" for i in range(1, 7)]
    assert [step.step for step in trace.steps if step.duplicate_tool_call_blocked] == [7, 8]
    assert [step.step for step in trace.steps if step.duplicate_tool_circuit_breaker] == [9]
    assert trace.final_answer == "Gold"
    assert metrics.goals[-1] == "Question\nCurrent subgoal: thought6"
