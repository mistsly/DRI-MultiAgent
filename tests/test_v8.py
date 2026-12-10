import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from src.llm_engine import LLMEngine, SingleCallResult
from src.policies.v8 import (
    BranchReport, CoordinatorAction, DRIAction, DRITenureEnd, FrontierMemory, OursV8, ResearchAction,
    V8FinalAnswer, VerificationAction, VerificationReport,
)


class EvidenceMetrics:
    def rank_evidence_spans(self, goal, spans):
        return [0.9] * len(spans)

    def report_semantic_loss(self, report, spans):
        return 0.2


class TestWeb:
    __test__ = False

    async def search_web(self, query):
        return f"Private raw source for {query}."

    async def read_webpage(self, url):
        return f"Source text from {url}."


def response(schema, **data):
    return SingleCallResult(schema.model_validate(data), 10, 2, 1)


@pytest.mark.asyncio
async def test_parallel_isolation_splay_and_yield_clean_up_branch_evidence():
    class Script:
        def __init__(self):
            self.started = set()
            self.both_started = asyncio.Event()
            self.coordinations = 0

        async def complete_once(self, messages, schema):
            meta = json.loads(messages[1]["content"])
            context = json.dumps(messages)
            if issubclass(schema, CoordinatorAction):
                self.coordinations += 1
                assert "Private raw source" not in context
                if self.coordinations == 2:
                    assert "Compact verified update" in context and meta["frontier"]["dead_ends"] == ["beta"]
                    return response(schema, action="FINAL_ANSWER", canonical_answer="Target")
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["alpha", "beta"])
            if schema is ResearchAction:
                hypothesis = meta["hypothesis"]
                other = "beta" if hypothesis == "alpha" else "alpha"
                assert f"Private raw source for {other}" not in context
                if "quoted_evidence" not in context:
                    self.started.add(hypothesis)
                    if len(self.started) == 2:
                        self.both_started.set()
                    await asyncio.wait_for(self.both_started.wait(), 2)
                    return response(schema, action="TOOL_CALL", tool="search_web", argument=hypothesis)
                return response(schema, action="BRANCH_REPORT", report={
                    "summary": "Found a cited fact" if hypothesis == "alpha" else "Look elsewhere",
                    "candidate_entities": ["Target"] if hypothesis == "alpha" else [],
                    "found_verified_fact": hypothesis == "alpha",
                    "is_dead_end": hypothesis == "beta",
                })
            assert schema is DRIAction
            assert "Private raw source for alpha" in context and "Private raw source for beta" not in context
            return response(schema, action="YIELD_CONTROL", verified_facts=["Compact verified update"])

    trace = await OursV8(Script(), TestWeb(), EvidenceMetrics()).run_episode("Question", "Target")
    assert trace.final_canonical_answer == "Target"
    assert trace.splay_count == trace.yield_count == 1
    assert trace.total_llm_calls == 7 and trace.wall_clock_rounds == 5 and trace.total_prompt_tokens == 70
    assert next(event for event in trace.events if event["kind"] == "splay")["worker"] == "w_a"
    assert next(event for event in trace.events if event["kind"] == "yield")["reason"] == "voluntary"
    assert all(step.observation is None for step in trace.steps)
    assert trace.frontier_memory["verified_facts"] == ["Found a cited fact", "Compact verified update"]
    assert all("oracle" not in step.source for step in trace.steps)


@pytest.mark.asyncio
async def test_three_rounds_with_bounded_worker_calls_and_no_splay_when_both_dead_end():
    class Script:
        async def complete_once(self, messages, schema):
            if issubclass(schema, CoordinatorAction):
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["alpha", "beta"])
            if schema is ResearchAction:
                return response(schema, action="TOOL_CALL", tool="search_web", argument="probe")
            if schema is BranchReport:
                return response(schema, summary="No relevant source", is_dead_end=True, found_verified_fact=False)
            assert schema is V8FinalAnswer
            return response(schema, short_canonical_answer="Target", reasoning_summary="Known answer")

    trace = await OursV8(Script(), TestWeb(), EvidenceMetrics(), max_rounds=3).run_episode("Question", "Target")
    assert trace.total_llm_calls == 28 and trace.wall_clock_rounds == 16
    assert trace.splay_count == trace.yield_count == 0
    assert sum(e["kind"] == "no_splay" for e in trace.events) == 3
    assert sum(step.action_type == "TOOL_CALL" for step in trace.steps) == 18
    assert trace.steps[-1].phase == "forced" and trace.final_answer == "Target"


@pytest.mark.asyncio
async def test_full_tenure_and_budget_reserve_one_final_call():
    class Script:
        def __init__(self):
            self.round = 0
            self.probe = 0

        async def complete_once(self, messages, schema):
            if issubclass(schema, CoordinatorAction):
                self.round += 1
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["alpha", "beta"])
            if schema is ResearchAction:
                self.probe += 1
                return response(schema, action="TOOL_CALL", tool="search_web", argument=f"probe {self.probe}")
            if schema is BranchReport:
                return response(schema, summary=f"Fact {self.round}", is_dead_end=False,
                                found_verified_fact=True, candidate_entities=[f"Target {self.round}"])
            if schema is DRIAction:
                return response(schema, action="TOOL_CALL", tool="read_webpage", argument="https://example.com")
            if schema is DRITenureEnd:
                return response(schema, action="YIELD_CONTROL", open_subgoals=["Verify another link"])
            if schema is VerificationAction:
                self.probe += 1
                return response(schema, action="TOOL_CALL", tool="search_web", argument=f"verification {self.probe}")
            if schema is VerificationReport:
                return response(schema, supporting_evidence="Inconclusive")
            assert schema is V8FinalAnswer
            return response(schema, short_canonical_answer="Target", reasoning_summary="Evidence")

    trace = await OursV8(Script(), TestWeb(), EvidenceMetrics()).run_episode("Question", "Target")
    assert trace.total_llm_calls == 32 and trace.steps[-1].phase == "forced"
    assert trace.splay_count == trace.yield_count == 2
    assert sum(s.phase == "exploit" and s.round_index == 1 for s in trace.steps) == 3
    event = next(e for e in trace.events if e["kind"] == "verification")
    assert event["reason"] == "budget_closeout" and event["worker_calls"] == [3, 3]
    assert all(s.web_evidence_prompt_tokens <= 3000 for s in trace.steps)
    assert trace.wall_clock_rounds < trace.total_llm_calls


@pytest.mark.asyncio
async def test_direct_transport_counts_malformed_output_and_http_failure_without_retry(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    engine = LLMEngine(model_name="openai/mock", api_base="http://example.test/v1", direct_connection=True)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 2:
            return httpx.Response(500, json={"error": {"message": "temporary"}})
        return httpx.Response(200, json={
            "id": "mock", "object": "chat.completion", "created": 1, "model": "mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 123, "completion_tokens": 4, "total_tokens": 127},
        })

    engine._direct_client._client._transport = httpx.MockTransport(handler)
    try:
        messages = [{"role": "system", "content": "Test"}]
        bad, unavailable = [await engine.complete_once(messages, CoordinatorAction) for _ in range(2)]
    finally:
        await engine.aclose()
    assert len(calls) == 2 and bad.requests == unavailable.requests == 1
    assert bad.value is None and bad.prompt_tokens == 123 and bad.error
    assert unavailable.error == "Gateway HTTP 500"


@pytest.mark.parametrize(("schema", "raw", "field", "expected"), [
    (CoordinatorAction, '```json\n{"action_type":"delegate-parallel","hypotheses":"A", "thought":null,}\n```',
     "hypotheses", ["A"]),
    (ResearchAction, '{"action":"call tool","tool":"SEARCH_WEB","arguments":{"query":"A"},"summary":null}',
     "argument", "A"),
    (BranchReport, '{"report":{"summary":"Found A","candidate_entities":"A","is_dead_end":null},"extra":0}',
     "candidate_entities", ["A"]),
    (DRIAction, '{"action":"yield","thought":null,"verified_facts":"A","dead_ends":null,"extra":0}',
     "verified_facts", ["A"]),
])
def test_completion_normalization(schema, raw, field, expected):
    from src.llm_engine import _completion_object

    assert getattr(schema.model_validate(_completion_object(raw)), field) == expected


@pytest.mark.asyncio
async def test_single_branch_and_terminal_report_retry_under_call_budget():
    class Script:
        def __init__(self):
            self.tools = 0
            self.reports = 0

        async def complete_once(self, messages, schema):
            if issubclass(schema, CoordinatorAction):
                return response(schema, action="DELEGATE_PARALLEL", hypotheses="one branch")
            if schema is ResearchAction:
                self.tools += 1
                return response(schema, action="TOOL_CALL", tool="search_web", argument="probe")
            if schema is BranchReport:
                self.reports += 1
                if self.reports == 1:
                    return SingleCallResult(None, 10, 2, 1, "Invalid structured completion", ("tool_in_report",))
                assert "Tools are closed" in messages[-1]["content"]
                return response(schema, summary="No relevant source", is_dead_end=True)
            assert schema is V8FinalAnswer
            return response(schema, answer="Target")

    script = Script()
    trace = await OursV8(script, TestWeb(), EvidenceMetrics(), max_rounds=1, max_total_llm_calls=8).run_episode(
        "Question", "Target"
    )
    assert script.tools == 3 and script.reports == 2
    assert trace.total_llm_calls == trace.wall_clock_rounds == 7
    fan_out = next(event for event in trace.events if event["kind"] == "fan_out")
    assert [r["id"] for r in fan_out["branches"]] == ["w_a"]
    assert trace.final_answer == "Target"


def test_captured_coordinator_hypotheses_over_previous_character_limit():
    from src.llm_engine import _completion_object

    raw = '''{"action": "DELEGATE_PARALLEL", "hypotheses": ["The query describes a football player (boots on a battleground) from a city/town with a municipal name (e.g., 'Municipality' or a place like 'Borough'), who is connected to a screenwriter/actor from that same place who wrote a TV comedy with a well-known TV comedian. Search for a TV show created by a person from a place named after a municipality (e.g., 'Municipality of X') that features a comedian known from sitcoms, possibly linking to a football player's biography.", "The 'man whose boots have danced' is a footballer born in a place like 'Municipality' (e.g., 'Municipio' in Spanish/Italian) or a city with 'City' in its name (e.g., 'Mexico City'? but 'municipally named' suggests a place like 'Municipality of...'). One of its natives wrote a film (silver screens) with a TV comedian. Identify the TV show by finding a footballer from a place like 'Municipality of X' and a screenwriter from same place who co-wrote a comedy series with a famous TV actor."], "canonical_answer": null}'''
    original = json.loads(raw)
    assert max(map(len, original["hypotheses"])) > 480
    result = CoordinatorAction.model_validate(_completion_object(raw))
    assert result.action == "DELEGATE_PARALLEL"
    assert result.hypotheses == [text[:480] for text in original["hypotheses"]]


def test_captured_worker_tool_call_with_flat_report_fields():
    from src.llm_engine import _completion_object

    raw = '''{"action": "TOOL_CALL", "tool": "search_web", "argument": "Claude Monet village Normandy water lily pond Giverny", "thought": "The hypothesis is that the village is Giverny. I need to verify this with a reliable source.", "summary": "Searching for confirmation that Giverny is the Normandy village associated with Monet and his water lily pond.", "candidate_entities": ["Giverny"], "found_verified_fact": false, "is_dead_end": false, "open_subgoals": ["Confirm Giverny is in Normandy", "Confirm Monet lived there", "Confirm water lily pond is there"]}'''
    result = ResearchAction.model_validate(_completion_object(raw))
    assert result.action == "TOOL_CALL"
    assert result.tool == "search_web"
    assert result.argument == "Claude Monet village Normandy water lily pond Giverny"


def test_role_and_terminal_action_boundaries_survive_normalization():
    with pytest.raises(ValidationError) as report:
        BranchReport.model_validate({"action": "tool-call", "tool": "search_web", "argument": "probe"})
    assert report.value.errors()[0]["type"] == "tool_in_report"
    with pytest.raises(ValidationError):
        DRIAction.model_validate({"action": "report-up", "summary": "Partial evidence"})
    with pytest.raises(ValidationError):
        DRITenureEnd.model_validate({"action": "read_webpage", "url": "https://example.com"})


def test_search_memory_preserves_last_15_and_rejects_evicted_exact_duplicates():
    memory = FrontierMemory()
    for index in range(16):
        assert memory.remember_search(f"query {index}")
    assert memory.searched_queries == [f"query {index}" for index in range(1, 16)]
    assert not memory.remember_search("  QUERY   0 ")
    memory.remember_entities(["John Doe", "john doe", "Bridge"])
    assert memory.visited_entities == ["john doe", "Bridge"]


@pytest.mark.asyncio
async def test_six_fan_outs_block_duplicate_searches_and_keep_branch_candidates():
    class Script:
        def __init__(self):
            self.round = 0

        async def complete_once(self, messages, schema):
            meta = json.loads(messages[1]["content"])
            if issubclass(schema, CoordinatorAction):
                self.round += 1
                if self.round > 1:
                    assert meta["frontier"]["searched_queries"] == ["same query"]
                    assert meta["frontier"]["visited_entities"] == []
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["A", "B"])
            if schema is ResearchAction:
                has_feedback = any("duplicate_search" in m["content"] or "quoted_evidence" in m["content"]
                                   for m in messages)
                if not has_feedback:
                    return response(schema, action="TOOL_CALL", tool="search_web", argument="same query")
                return response(schema, action="BRANCH_REPORT", summary="No next link", is_dead_end=True)
            if schema is BranchReport:
                return response(schema, summary="No next link", is_dead_end=True)
            assert schema is V8FinalAnswer
            return response(schema, answer="Target")

    trace = await OursV8(Script(), TestWeb(), EvidenceMetrics(), max_total_llm_calls=40).run_episode("Question", "Target")
    assert sum(event["kind"] == "fan_out" for event in trace.events) == 6
    duplicate_steps = [s for s in trace.steps if s.error == "Duplicate search query"]
    assert len(duplicate_steps) == 11
    assert all(not s.applied for s in duplicate_steps)
    assert trace.total_llm_calls == 31 and trace.splay_count == 0


@pytest.mark.asyncio
async def test_coordinator_verification_is_parallel_and_converges_on_supported_candidate():
    class Script:
        def __init__(self):
            self.started = set()
            self.both_started = asyncio.Event()

        async def complete_once(self, messages, schema):
            meta = json.loads(messages[1]["content"])
            frontier = meta["frontier"]
            assert "target_answer_type" not in frontier
            if schema is CoordinatorAction:
                if frontier["candidate_pool"]:
                    return response(schema, action="verify", candidates=["Barry", "Henry Winkler"])
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["series", "actor"])
            if schema is ResearchAction:
                candidate = {"series": "Barry", "actor": "Henry Winkler"}[meta["hypothesis"]]
                if "quoted_evidence" in json.dumps(messages):
                    return response(schema, action="BRANCH_REPORT", summary="Partial clue", candidate_entities=candidate)
                return response(schema, action="TOOL_CALL", tool="search_web", argument=meta["hypothesis"])
            if schema is VerificationAction:
                candidate = "Barry" if "Verify Barry " in meta["hypothesis"] else "Henry Winkler"
                self.started.add(candidate)
                if len(self.started) == 2:
                    self.both_started.set()
                await asyncio.wait_for(self.both_started.wait(), 2)
                return response(schema, action="verification report", candidate=candidate,
                                satisfies_all_constraints=candidate == "Barry",
                                failed_constraints=None if candidate == "Barry" else "The question asks for a series",
                                supporting_evidence="Actor played the coach in the series.")
            assert schema is V8FinalAnswer
            assert frontier["verification_reports"][0]["satisfies_all_constraints"]
            assert frontier["candidate_pool"]["henry winkler"]["contradicted"]
            return response(schema, answer="Barry")

    trace = await OursV8(Script(), TestWeb(), EvidenceMetrics()).run_episode("Question", "Barry")
    assert trace.final_answer == "Barry" and trace.verify_count == 1 and trace.splay_count == 0
    verify = next(e for e in trace.events if e["kind"] == "verification")
    assert verify["reason"] == "coordinator" and verify["candidates"] == ["Barry", "Henry Winkler"]
    assert trace.total_llm_calls == 9 and trace.wall_clock_rounds == 6


def test_verification_schema_tolerates_nulls_aliases_and_overflow():
    report = VerificationReport.model_validate({
        "candidate": None, "satisfies_all_constraints": None, "failed_constraints": None,
        "supporting_evidence": None, "extra": "ignore",
    })
    assert report.model_dump() == {"candidate": "", "satisfies_all_constraints": False,
                                   "failed_constraints": [], "supporting_evidence": ""}
    check = VerificationAction.model_validate({"action": "verify report", "report": {
        "candidate": "Barry", "failed_constraints": "Wrong category", "satisfies_all_constraints": "no",
    }})
    assert check.action == "VERIFICATION_REPORT" and check.failed_constraints == ["Wrong category"]
    with pytest.raises(ValidationError):
        VerificationReport.model_validate({"action": "search_web", "query": "Barry"})


@pytest.mark.asyncio
async def test_report_progress_survives_dead_end_flag_and_low_bge():
    class WeakMetrics(EvidenceMetrics):
        def rank_evidence_spans(self, goal, spans):
            assert goal in {"first hop\nQuestion", "second hop\nQuestion"}
            return [0.12] * len(spans)

    class Script:
        async def complete_once(self, messages, schema):
            meta = json.loads(messages[1]["content"])
            if schema is CoordinatorAction:
                return response(schema, action="DELEGATE_PARALLEL", hypotheses=["first hop", "second hop"])
            if schema is VerificationAction:
                return response(schema, action="VERIFICATION_REPORT")
            if schema is ResearchAction:
                hypothesis = meta["hypothesis"]
                if "quoted_evidence" not in json.dumps(messages):
                    return response(schema, action="TOOL_CALL", tool="search_web", argument=hypothesis)
                return response(schema, action="BRANCH_REPORT", summary="End unresolved",
                                candidate_entities="Barry" if hypothesis == "first hop" else "",
                                found_verified_fact="Actor starred in Barry." if hypothesis == "second hop" else "",
                                is_dead_end=True)
            assert schema is V8FinalAnswer
            return response(schema, answer="Barry")

    trace = await OursV8(Script(), TestWeb(), WeakMetrics(), max_rounds=1).run_episode("Question", "Barry")
    fan_out = next(event for event in trace.events if event["kind"] == "fan_out")
    assert all(branch["report"]["is_dead_end"] and not branch["effective_is_dead_end"]
               for branch in fan_out["branches"])
    assert [branch["evaluation"]["relevance"] for branch in fan_out["branches"]] == [0.12, 0.12]
    assert trace.frontier_memory["verified_facts"] == ["Actor starred in Barry."]
    assert trace.frontier_memory["visited_entities"] == ["Barry"]
    assert not trace.frontier_memory["dead_ends"]
    assert trace.splay_count == trace.yield_count == 0
    assert trace.verify_count == 1
