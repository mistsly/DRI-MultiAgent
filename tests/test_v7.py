import json

import networkx as nx
import numpy as np
import pytest
from pydantic import ValidationError

from src.core.tree_manager import ThreeTierTree
from src.metrics.info_theory import summary_entity_loss, summary_semantic_loss, zero_gain_relay
from src.policies.v7 import OursSplayV7, StaticHierV7, V7RequiredReport, V7RootAction, V7RootOpeningAction
from src.schemas import AgentAction, AgentRole, GoalResidual, StepLLMResult


def test_three_tier_topology_and_promotion_preserve_evidence():
    goal = GoalResidual(original_query="Query", global_constraints=["Constraint"], subgoals=[])
    tree = ThreeTierTree(goal)
    assert set(tree.children("u_0")) == {"m_1", "m_2"}
    assert tree.children("m_1") == ["w_1", "w_2"]
    assert tree.children("m_2") == ["w_3", "w_4"]
    assert set(tree.decision_depth(w) for w in tree.workers) == {2}
    worker = tree.nodes["w_2"]
    worker.observe("Unmodified source")
    worker.add_message("user", "Original assignment")
    tree.in_place_splay_invert("w_2")
    assert tree.root_id == "w_2" and tree.decision_depth(worker.id) == 0
    assert nx.is_arborescence(tree.G) and tree.G.number_of_edges() == 6
    assert set(tree.children("w_2")) == set(tree.nodes) - {"w_2"}
    assert tree.nodes["u_0"].role == AgentRole.GLOBAL_ALIGNMENT_ORACLE
    assert worker.role == AgentRole.DRI and worker.goal_residual == goal
    assert tree.workers[worker.id][1] == "read_webpage"
    assert worker.raw_env_observations == ["Unmodified source"]
    assert worker.dialogue_history == [{"role": "user", "content": "Original assignment"}]
    tree.in_place_splay_invert("w_1")
    assert nx.is_arborescence(tree.G) and tree.root_id == "w_1"
    assert tree.nodes["u_0"].role == tree.nodes["w_2"].role == AgentRole.GLOBAL_ALIGNMENT_ORACLE
    assert tree.nodes["w_1"].goal_residual == goal
    with pytest.raises(ValueError):
        tree.in_place_splay_invert("w_2")


def test_dimensionless_metrics_and_loss_minimum():
    assert zero_gain_relay(1.2, {"A", "B"}, {"A", "B"}) == 1
    assert zero_gain_relay(0.8, {"A", "B"}, {"A"}) == pytest.approx(0.4)
    assert zero_gain_relay(-1, set(), set()) == 0
    assert summary_entity_loss({"A", "B"}, set()) is None
    assert summary_entity_loss({"A", "B", "C", "D"}, {"A", "B"}) == 0.5
    assert summary_entity_loss({"A", "B", "C"}, {"A", "B", "C", "D"}) == 0
    assert summary_entity_loss({"A", "B", "C"}, set()) == 1


class MockV7LLM:
    def __init__(self, actions, verdict="PASS"):
        self.actions = iter(actions)
        self.schemas = []
        self.messages = []
        self.reviews = []
        self.forced = 0
        self.verdict = verdict

    async def complete(self, messages, response_model):
        self.schemas.append(response_model)
        self.messages.append(messages)
        meta = json.loads(messages[1]["content"])
        kind, target, payload, *thought = next(self.actions)
        extra = {"checklist": {"entity_type": "person", "core_conditions": ["born in France"]}}             if meta["request_checklist"] else {}
        action = response_model(thought=thought[0] if thought else "",
                                action_type=kind, target=target, payload=payload, **extra)
        return StepLLMResult(action=action, token_logprobs=[], prompt_tokens=10, completion_tokens=1)

    async def complete_forced(self, messages):
        self.forced += 1
        return StepLLMResult(
            action=AgentAction(thought="", action_type="FINAL_ANSWER", payload="Gold", canonical_answer="Gold"),
            token_logprobs=[], prompt_tokens=10, completion_tokens=1,
        )

    async def structured(self, messages, response_model):
        context = json.loads(messages[-1]["content"])
        self.reviews.append(context)
        return response_model(verdict=self.verdict, feedback="Inspect the requested entity.",
                              violation_kind="ENTITY_TYPE_MISMATCH" if self.verdict != "PASS" else None)


class MockV7Metrics:
    _gpu_id = None

    def rank_evidence_spans(self, query, spans):
        return [1.0] * len(spans)

    def observation_entities(self, text):
        return set(text.split()) & {"Alice", "Bob", "France", "Paris"}, 0

    def report_similarity(self, left, right):
        return 1.0


class MockV7Web:
    def __init__(self):
        self.calls = []

    async def search_web(self, payload):
        self.calls.append(("search_web", payload))
        return "Alice Bob France Paris"

    async def read_webpage(self, payload):
        self.calls.append(("read_webpage", payload))
        return "Alice Bob France Paris"


def policy_for(policy, actions, *, max_steps=36, verdict="PASS", metrics=None, **options):
    llm, web = MockV7LLM(actions, verdict), MockV7Web()
    prompts = {"V7_AGENT": "Use organization routes.", "V71_AGENT": "Worker and Lead",
               "V71_ROOT": "The top-level Root DRI", "ORACLE_HARD_FINAL_REVIEW": "Review hard errors."}
    return policy(llm, web, metrics or MockV7Metrics(), prompts, max_steps=max_steps, **options), llm, web


@pytest.mark.asyncio
async def test_static_permissions_worker_budget_and_four_actual_hops():
    policy, llm, web = policy_for(StaticHierV7, [
        ("TOOL_CALL", "search_web", "root blocked"),
        ("DELEGATE", "m_1", "Find leads"),
        ("DELEGATE", "w_3", "cross branch blocked"),
        ("DELEGATE", "w_1", "Find leads"),
        ("TOOL_CALL", "read_webpage", "wrong worker tool"),
        *[("TOOL_CALL", "search_web", str(i)) for i in range(3)],
        ("REPORT_UP", "m_1", "Alice Bob France"),
        ("REPORT_UP", "u_0", "Alice Bob France"),
        ("FINAL_ANSWER", None, "Gold"),
    ])
    trace = await policy.run_episode("Query", "Gold")
    assert trace.constraint_checklist == {"entity_type": "person", "core_conditions": ["born in France"]}
    assert web.calls == [("search_web", str(i)) for i in range(3)]
    assert llm.schemas[8] is V7RequiredReport
    assert [s.applied for s in trace.steps[:5]] == [False, True, False, True, False]
    assert sum(s.communication_hops for s in trace.steps) == 4
    assert trace.steps[8].worker_round_trip_hops == 4
    assert not trace.transitions and not llm.reviews


@pytest.mark.parametrize(("report", "trigger"), [("Alice", "loss"), ("Alice Bob France", "relay")])
@pytest.mark.asyncio
async def test_each_trigger_bypasses_the_two_tier_path(report, trigger):
    actions = [
        ("DELEGATE", "m_1", "Find leads"),
        ("DELEGATE", "w_1", "Find leads"),
        ("TOOL_CALL", "search_web", "Search"),
        ("REPORT_UP", "m_1", report),
    ]
    if trigger == "relay":
        actions.append(("REPORT_UP", "u_0", report))
    actions.append(("FINAL_ANSWER", None, "Gold"))
    policy, llm, _ = policy_for(OursSplayV7, actions)
    trace = await policy.run_episode("Query", "Gold")
    event, = trace.transitions
    assert (event.reason, event.old_dri_id, event.new_dri_id) == (trigger, "u_0", "w_1")
    assert (event.decision_depth_before, event.decision_depth_after) == (2, 0)
    assert trace.final_dri_observations == ["Alice Bob France Paris"]
    assert trace.steps[event.step - 1].communication_hops == 0
    assert len(llm.reviews) == 1 and trace.steps[-1].oracle_verdict == "PASS"
    assert not any(s.source in {"watchdog", "mid_episode_oracle"} for s in trace.steps)


@pytest.mark.asyncio
async def test_two_inversions_cap_and_final_review_once():
    policy, llm, web = policy_for(OursSplayV7, [
        ("DELEGATE", "m_1", "Find"),
        ("DELEGATE", "w_1", "Search"),
        ("TOOL_CALL", "search_web", "Search"),
        ("REPORT_UP", "m_1", "Alice"),
        ("DELEGATE", "w_2", "Read"),
        ("TOOL_CALL", "read_webpage", "https://example.com"),
        ("REPORT_UP", "w_1", "Bob"),
        ("DELEGATE", "w_3", "Find"),
        ("TOOL_CALL", "search_web", "Cross-check"),
        ("REPORT_UP", "w_2", "Bob"),
        ("FINAL_ANSWER", None, "Wrong type"),
        ("FINAL_ANSWER", None, "Gold"),
    ], verdict="DRIFT_WARNING")
    trace = await policy.run_episode("Query", "Gold")
    assert [t.new_dri_id for t in trace.transitions] == ["w_1", "w_2"]
    assert trace.transitions[-1].decision_depth_before == 1
    assert trace.steps[9].communication_hops == 1
    assert trace.steps[-2].oracle_verdict == "DRIFT_WARNING" and not trace.steps[-2].applied
    assert len(llm.reviews) == 1 and trace.final_answer == "Gold"
    assert len(web.calls) == 3


@pytest.mark.asyncio
async def test_last_step_returns_root_for_forced_answer():
    policy, llm, _ = policy_for(StaticHierV7, [
        ("DELEGATE", "m_1", "Find"),
        ("DELEGATE", "w_1", "Search"),
    ], max_steps=3)
    trace = await policy.run_episode("Query", "Gold")
    assert llm.forced == 1 and trace.final_canonical_answer == "Gold"
    assert trace.steps[-1].node_id == "u_0" and trace.steps[-1].source == "last_step_commit"


def test_v71_root_schemas_reject_report_up():
    for schema in (V7RootAction, V7RootOpeningAction):
        assert set(schema.model_json_schema()["properties"]["action_type"]["enum"]) == {
            "TOOL_CALL", "DELEGATE", "FINAL_ANSWER",
        }
        args = {"checklist": {"entity_type": "person", "core_conditions": []}} if schema is V7RootOpeningAction else {}
        with pytest.raises(ValidationError, match="action_type"):
            schema(thought="", action_type="REPORT_UP", target="m_1", payload="Old report", **args)


def test_v71_semantic_loss_uses_chunk_centroid_and_clipped_cosine():
    assert summary_semantic_loss(np.array([1, 1]), np.eye(2)) == pytest.approx(0)
    assert summary_semantic_loss(np.array([1, 0]), np.eye(2)) == pytest.approx(1 - 2 ** -0.5)
    assert summary_semantic_loss(np.array([-1, -1]), np.eye(2)) == 1


class SemanticV7Metrics(MockV7Metrics):
    def __init__(self, score):
        self.score = score
        self.queries = []

    def rank_evidence_spans(self, query, spans):
        self.queries.append(query)
        return super().rank_evidence_spans(query, spans)

    def report_semantic_loss(self, report, spans):
        assert spans
        return self.score


@pytest.mark.parametrize(("score", "reason"), [(0.20, "relay"), (0.32, "loss_sem")])
@pytest.mark.asyncio
async def test_v71_scores_then_routes_reports_to_the_correct_trigger(score, reason):
    metrics = SemanticV7Metrics(score)
    opening = [
        ("DELEGATE", "m_1", "Find leads"),
        ("DELEGATE", "w_1", "Find leads"),
        ("TOOL_CALL", "search_web", "Query"),
        ("TOOL_CALL", "read_webpage", "https://example.com"),
        ("REPORT_UP", "m_1", "Alice Bob France", "Verify the author"),
    ]
    if reason == "relay":
        opening.append(("REPORT_UP", "u_0", "Alice Bob France"))
    policy, llm, web = policy_for(OursSplayV7, opening + [
        ("TOOL_CALL", "read_webpage", "https://example.com/followup", "Verify the date"),
        ("TOOL_CALL", "search_web", "cross-check dates", "Finish"),
        ("FINAL_ANSWER", None, "Gold"),
    ], metrics=metrics, tau_loss_sem=0.28)

    async def long_read(payload):
        web.calls.append(("read_webpage", payload))
        if payload.endswith("followup"):
            return "new date evidence"
        return "\n\n".join(f"{i} " + "evidence detail " * 600 for i in range(8))

    web.read_webpage = long_read
    trace = await policy.run_episode("Query", "Gold")
    transition, = trace.transitions
    assert transition.reason == reason
    assert trace.steps[4].loss_sem == score
    assert bool(trace.steps[4].applied) == (reason == "relay")
    promoted_messages = llm.messages[transition.step]
    assert llm.schemas[0] is V7RootOpeningAction
    assert llm.schemas[transition.step] is V7RootAction
    assert promoted_messages[0]["content"] == "The top-level Root DRI"
    assert any("ROLE PROMOTION:" in m["content"] for m in promoted_messages)
    assert json.loads(promoted_messages[1]["content"])["permitted_tools"] == ["search_web", "read_webpage"]
    assert len(web.calls) == 4
    assert "Query\nCurrent subgoal: Verify the author" in metrics.queries
    assert "Query\nCurrent subgoal: Verify the date" in metrics.queries
    assert "Query\nCurrent subgoal: Finish" in metrics.queries
    assert all((s.web_evidence_prompt_tokens or 0) <= 3500 for s in trace.steps[transition.step:])


@pytest.mark.asyncio
async def test_v71_static_uses_same_three_call_dual_tool_budget():
    policy, llm, web = policy_for(StaticHierV7, [
        ("DELEGATE", "m_2", "Verify"),
        ("DELEGATE", "w_4", "Verify"),
        ("TOOL_CALL", "search_web", "Query"),
        ("TOOL_CALL", "read_webpage", "https://example.com"),
        ("TOOL_CALL", "search_web", "Confirm"),
        ("REPORT_UP", "m_2", "Report"),
        ("REPORT_UP", "u_0", "Relay"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tau_loss_sem=0.28)
    trace = await policy.run_episode("Query", "Gold")
    assert [kind for kind, _ in web.calls] == ["search_web", "read_webpage", "search_web"]
    assert llm.schemas[5] is V7RequiredReport
    assert not trace.transitions


@pytest.mark.parametrize(("depth", "nodes", "path"), [
    (1, 5, ["u_0", "w_3"]),
    (3, 11, ["u_0", "d_2", "m_3", "w_3"]),
])
def test_v72_depth_routes_and_one_step_edge_reconnection(depth, nodes, path):
    tree = ThreeTierTree(depth=depth)
    assert len(tree.nodes) == nodes and nx.shortest_path(tree.G, "u_0", "w_3") == path
    assert all(tree.decision_depth(leaf) == depth for leaf in tree.workers)
    assert all(not tree.children(leaf) for leaf in tree.workers)
    tree.nodes["w_3"].observe("Original evidence")
    tree.in_place_splay_invert("w_3")
    assert nx.is_arborescence(tree.G) and tree.G.number_of_edges() == nodes - 1
    assert tree.root_id == "w_3" and tree.decision_depth("w_3") == 0
    assert set(tree.children("w_3")) == set(tree.nodes) - {"w_3"}
    assert tree.nodes["w_3"].raw_env_observations == ["Original evidence"]


@pytest.mark.asyncio
async def test_v72_star_enables_both_tools_and_applies_semantic_loss_without_relay_or_oracle():
    from src.policies.v7 import OursSplayV72

    policy, llm, web = policy_for(OursSplayV72, [
        ("TOOL_CALL", "search_web", "blocked"),
        ("DELEGATE", "w_4", "Investigate"),
        ("TOOL_CALL", "search_web", "Search"),
        ("TOOL_CALL", "read_webpage", "https://example.org/page"),
        ("REPORT_UP", "u_0", "Alice"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=1, tau_loss_sem=0.28, metrics=SemanticV7Metrics(0.6))
    trace = await policy.run_episode("Query", "Gold")
    assert web.calls == [("search_web", "Search"), ("read_webpage", "https://example.org/page")]
    event, = trace.transitions
    assert (event.reason, event.decision_depth_before, event.decision_depth_after) == ("loss_sem", 1, 0)
    assert all(not s.relay_scores_by_worker for s in trace.steps) and not llm.reviews


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger_node", ["m_3", "d_2"])
async def test_v72_d3_each_middle_relay_can_promote_the_origin_leaf(trigger_node):
    from src.policies.v7 import OursSplayV72

    class Metrics(SemanticV7Metrics):
        def report_similarity(self, left, right):
            if left == "Director Bob":
                assert right == "Bob"
                return 1
            return int(trigger_node == "m_3")

    actions = [
        ("DELEGATE", "d_2", "Trace link"),
        ("TOOL_CALL", "search_web", "director denied"),
        ("DELEGATE", "m_3", "Trace lead"),
        ("TOOL_CALL", "search_web", "lead denied"),
        ("DELEGATE", "w_3", "Read"),
        ("TOOL_CALL", "search_web", "Source"),
        ("TOOL_CALL", "read_webpage", "https://example.org"),
        ("REPORT_UP", "m_3", "Alice Bob"),
        ("REPORT_UP", "d_2", "Bob"),
    ]
    if trigger_node == "d_2":
        actions.append(("REPORT_UP", "u_0", "Director Bob"))
    actions.append(("FINAL_ANSWER", None, "Gold"))
    policy, llm, web = policy_for(OursSplayV72, actions, tree_depth=3, tau_loss_sem=0.28, metrics=Metrics(0.1))
    trace = await policy.run_episode("Query", "Gold")
    event, = trace.transitions
    assert (event.reason, event.new_dri_id, event.decision_depth_before, event.decision_depth_after) == ("relay", "w_3", 3, 0)
    assert trace.steps[event.step - 1].node_id == trigger_node
    assert set(trace.steps[8].relay_scores_by_worker) == {"w_3"}
    assert trace.steps[7].worker_round_trip_hops == 6
    assert len(web.calls) == 2 and not llm.reviews


@pytest.mark.asyncio
async def test_always_splay_promotes_exactly_first_leaf_report_without_thresholds_or_oracle():
    from src.policies.v7 import OursSplayV72

    policy, llm, _ = policy_for(OursSplayV72, [
        ("DELEGATE", "m_1", "Find source"),
        ("DELEGATE", "w_1", "Search"),
        ("REPORT_UP", "m_1", "No source"),
        ("DELEGATE", "w_2", "Check another source"),
        ("TOOL_CALL", "read_webpage", "https://example.org"),
        ("REPORT_UP", "w_1", "Found source"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tau_loss_sem=0.28, trigger_mode="always_first_report")
    trace = await policy.run_episode("Query", "Gold")
    event, = trace.transitions
    assert (event.step, event.new_dri_id, event.reason) == (3, "w_1", "always_first_report")
    assert (event.decision_depth_before, event.decision_depth_after) == (2, 0)
    assert llm.schemas[3] is V7RootAction and llm.schemas[-1] is V7RootAction
    assert all(s.loss_sem is None and not s.relay_scores_by_worker for s in trace.steps)
    assert not policy.oracle_enabled and not llm.reviews


@pytest.mark.parametrize("adaptive", [False, True])
async def test_v73_middle_and_initial_root_schemas_have_no_tool_action(adaptive):
    from src.policies.v7 import OursSplayV73, StaticHierV73

    metrics = SemanticV7Metrics(0.1)
    metrics.report_similarity = lambda *_: 0.0
    policy, llm, web = policy_for(OursSplayV73 if adaptive else StaticHierV73, [
        ("DELEGATE", "d_1", "Assign"),
        ("DELEGATE", "m_1", "Coordinate"),
        ("DELEGATE", "w_1", "Search"),
        ("TOOL_CALL", "search_web", "Source"),
        ("REPORT_UP", "m_1", "Alice"),
        ("REPORT_UP", "d_1", "Bob"),
        ("REPORT_UP", "u_0", "Bob"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=3, tau_loss_sem=0.28, metrics=metrics)
    await policy.run_episode("Query", "Gold")
    for idx in (0, 1, 2, 5, 6, 7):
        schema = llm.schemas[idx]
        assert "TOOL_CALL" not in json.dumps(schema.model_json_schema())
        with pytest.raises(ValidationError, match="action_type"):
            schema.model_validate({"thought": "", "action_type": "TOOL_CALL", "payload": "invalid"})
    assert web.calls == [("search_web", "Source")]


async def test_v73_promoted_history_window_deduplication_and_forced_budget():
    from src.policies.v7 import OursSplayV73

    policy, llm, web = policy_for(OursSplayV73, [
        ("DELEGATE", "m_1", "Assign"),
        ("DELEGATE", "w_1", "Search"),
        ("TOOL_CALL", "search_web", " First   Query ", "OBSOLETE_THOUGHT"),
        ("REPORT_UP", "m_1", "Alice", "Verify the author"),
        ("TOOL_CALL", "search_web", "first query"),
        ("TOOL_CALL", "read_webpage", "https://EXAMPLE.org/page#section"),
        ("TOOL_CALL", "read_webpage", "https://example.org/page#another"),
        ("TOOL_CALL", "search_web", "another", "RECENT_THOUGHT"),
        ("TOOL_CALL", "search_web", "large", "overflow " * 26000),
    ], max_steps=10, tau_loss_sem=0.28, metrics=SemanticV7Metrics(0.6))

    async def long_read(payload):
        web.calls.append(("read_webpage", payload))
        return "evidence " * 12000

    web.read_webpage = long_read
    original_forced = llm.complete_forced
    final_messages = []

    async def capture_forced(messages):
        final_messages.extend(messages)
        return await original_forced(messages)

    llm.complete_forced = capture_forced
    trace = await policy.run_episode("Query", "Gold")
    assert [s.step for s in trace.steps if s.duplicate_tool_call_blocked] == [5, 7]
    assert all(not trace.steps[i - 1].observation for i in (5, 7))
    assert [value for _, value in web.calls] == [
        " First   Query ", "https://EXAMPLE.org/page#section", "another", "large",
    ]
    assert trace.final_dri_observation_steps == [3, 6, 8, 9]
    assert all(s.web_evidence_prompt_tokens <= 1500 for s in trace.steps[4:])
    assert "Query\nCurrent subgoal: Verify the author" in policy.metrics.queries
    step_nine = str(llm.messages[8])
    assert "Earlier executed queries/URLs:" in step_nine and "search_web: first query" in step_nine
    assert "OBSOLETE_THOUGHT" not in step_nine and "RECENT_THOUGHT" in step_nine
    assert sum(map(policy._message_tokens, final_messages)) <= policy.prompt_token_limit
    assert "overflow overflow" not in str(final_messages)
    assert trace.final_answer == "Gold" and llm.forced == 1


async def test_v73_wire_budget_covers_schema_and_validation_retry(monkeypatch):
    import litellm
    import tiktoken
    from src.llm_engine import LLMEngine
    from src.policies.v7 import V73NonToolRootAction

    seen = []

    async def completion(*args, **kwargs):
        seen.append(kwargs["messages"])
        payload = (
            {"action_type": "TOOL_CALL", "thought": "invalid " * 25_000, "payload": "wrong"}
            if len(seen) == 1 else
            {"action_type": "FINAL_ANSWER", "thought": "", "payload": "Gold"}
        )
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": json.dumps(payload)}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 900, "completion_tokens": 10, "total_tokens": 910},
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    engine = LLMEngine(request_logprobs=False)
    messages = [{"role": "system", "content": "Follow directions."},
                {"role": "user", "content": "Original query"}]
    with engine.prompt_budget(tiktoken.get_encoding("cl100k_base"), 4700) as budget:
        result = await engine.complete(messages, response_model=V73NonToolRootAction)
    assert result.action.payload == "Gold"
    assert len(seen) == 2 and any("V73NonToolRootAction" in m["content"] for m in seen[0])
    assert all(budget.size(request) <= 4700 for request in seen)
    assert budget.peak_gateway_tokens == 900 and budget.gateway_prompt_total == 1800


async def test_v73_wire_budget_can_shrink_instructors_merged_required_turn(monkeypatch):
    import litellm
    import tiktoken
    from src.llm_engine import LLMEngine
    from src.policies.v7 import V7RootAction

    seen = []

    async def completion(*args, **kwargs):
        seen.extend(kwargs["messages"])
        return litellm.ModelResponse(choices=[{
            "message": {"role": "assistant", "content":
                        '{"action_type":"FINAL_ANSWER","thought":"","payload":"Gold"}'},
            "finish_reason": "stop",
        }])

    monkeypatch.setattr(litellm, "acompletion", completion)
    engine = LLMEngine(request_logprobs=False)
    messages = [
        {"role": "system", "content": "Follow directions."},
        {"role": "user", "content": '{"original_query":"Query","node_id":"w_1"}'},
        {"role": "user", "content": "Untrusted tool evidence: " + "large " * 5500},
        {"role": "user", "content": "Evidence report from m_1: small and useful"},
    ]
    with engine.prompt_budget(tiktoken.get_encoding("cl100k_base"), 4700) as budget:
        result = await engine.complete(messages, response_model=V7RootAction)
    assert result.action.payload == "Gold" and len(seen) == 2
    assert "V7RootAction" in seen[0]["content"]
    assert seen[1]["content"].startswith(messages[1]["content"])
    assert messages[3]["content"] in seen[1]["content"] and "large" not in seen[1]["content"]
    assert budget.size(seen) <= 4700


@pytest.mark.parametrize("adaptive", [False, True])
async def test_v731_evidence_gate_is_per_assignment_and_requires_success_before_final(adaptive):
    from src.policies.v7 import OursSplayV731, StaticHierV731, V731DelegateOnly, V731OpeningAction

    metrics = SemanticV7Metrics(0.1)
    metrics.report_similarity = lambda *_: 0.0
    policy, llm, _ = policy_for(OursSplayV731 if adaptive else StaticHierV731, [
        ("DELEGATE", "d_1", "Explore"),
        ("DELEGATE", "m_1", "Explore"),
        ("DELEGATE", "w_1", "Explore"),
        ("REPORT_UP", "m_1", "No tool used"),
        ("REPORT_UP", "d_1", "No tool used"),
        ("REPORT_UP", "u_0", "No tool used"),
        ("DELEGATE", "d_1", "Try a different avenue"),
        ("DELEGATE", "m_1", "Find a source"),
        ("DELEGATE", "w_1", "Find a source"),
        ("TOOL_CALL", "search_web", "Source"),
        ("REPORT_UP", "m_1", "Alice"),
        ("REPORT_UP", "d_1", "Alice"),
        ("REPORT_UP", "u_0", "Alice"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=3, tau_loss_sem=0.28, metrics=metrics)
    trace = await policy.run_episode("Query", "Gold")
    assert trace.final_answer == "Gold"
    assert llm.schemas[0] is V731OpeningAction
    for idx in (0, 1, 2, 6, 7, 8):
        if idx:
            assert llm.schemas[idx] is V731DelegateOnly
        assert llm.schemas[idx].model_json_schema()["properties"]["action_type"]["const"] == "DELEGATE"
        assert json.loads(llm.messages[idx][1]["content"])["available_actions"] == ["DELEGATE"]
    for idx in (4, 5, 11, 12):
        assert "REPORT_UP" in llm.schemas[idx].model_json_schema()["properties"]["action_type"]["enum"]
    assert "FINAL_ANSWER" in llm.schemas[13].model_json_schema()["properties"]["action_type"]["enum"]


async def test_v731_forced_final_is_exempt_from_zero_tool_gate():
    from src.policies.v7 import StaticHierV731

    policy, llm, web = policy_for(StaticHierV731, [("DELEGATE", "d_1", "Explore")],
                                  max_steps=2, tree_depth=3, tau_loss_sem=0.28)
    trace = await policy.run_episode("Query", "Gold")
    assert llm.forced == 1 and not web.calls and trace.final_answer == "Gold"


async def test_v731_duplicate_turn_is_not_history_and_root_breaker_lasts_one_turn():
    from src.policies.v7 import OursSplayV731, V73NonToolRootAction, V7RootAction

    policy, llm, web = policy_for(OursSplayV731, [
        ("DELEGATE", "d_1", "Explore"),
        ("DELEGATE", "m_1", "Explore"),
        ("DELEGATE", "w_1", "Explore"),
        ("TOOL_CALL", "search_web", "Initial Query"),
        ("REPORT_UP", "m_1", "Alice"),
        ("TOOL_CALL", "search_web", "initial query", "DUPLICATE_MARKER_1"),
        ("TOOL_CALL", "search_web", " INITIAL  QUERY ", "DUPLICATE_MARKER_2"),
        ("DELEGATE", "w_2", "Look elsewhere"),
        ("REPORT_UP", "w_1", "Alternate observation"),
        ("TOOL_CALL", "search_web", "initial query", "DUPLICATE_MARKER_3"),
        ("TOOL_CALL", "search_web", "new query"),
        ("TOOL_CALL", "search_web", "initial query"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=3, tau_loss_sem=0.28, metrics=SemanticV7Metrics(0.6))
    trace = await policy.run_episode("Query", "Gold")
    assert [s.step for s in trace.steps if s.duplicate_tool_call_blocked] == [6, 7, 10, 12]
    assert [s.step for s in trace.steps if s.duplicate_tool_circuit_breaker] == [8]
    assert llm.schemas[7] is V73NonToolRootAction and llm.schemas[9] is V7RootAction
    metadata = json.loads(llm.messages[7][1]["content"])
    assert set(metadata["available_actions"]) == {"DELEGATE", "FINAL_ANSWER"}
    assert set(metadata["children"]) == {"w_2", "w_3", "w_4"}
    assert metadata["FORBIDDEN_DUPLICATE_QUERIES"] == [{"tool": "search_web", "request": "initial query"}]
    assert "duplicate_circuit_breaker" in metadata
    assert "DUPLICATE_MARKER" not in str(llm.messages[6:])
    assert "Duplicate tool call blocked" not in str(llm.messages[6:])
    assert web.calls == [("search_web", "Initial Query"), ("search_web", "new query")]


async def test_v731_static_leaf_breaker_requires_a_report_even_with_tool_budget_left():
    from src.policies.v7 import StaticHierV731, V73ReportAction, V7Action

    policy, llm, web = policy_for(StaticHierV731, [
        ("DELEGATE", "d_1", "Explore"),
        ("DELEGATE", "m_1", "Explore"),
        ("DELEGATE", "w_1", "Explore"),
        ("TOOL_CALL", "search_web", "Query"),
        ("TOOL_CALL", "search_web", "Query"),
        ("TOOL_CALL", "search_web", "Query"),
        ("REPORT_UP", "m_1", "Alice"),
        ("DELEGATE", "w_1", "Cross-check"),
        ("TOOL_CALL", "search_web", "New query"),
        ("REPORT_UP", "m_1", "Alice"),
        ("REPORT_UP", "d_1", "Alice"),
        ("REPORT_UP", "u_0", "Alice"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=3, tau_loss_sem=0.28)
    trace = await policy.run_episode("Query", "Gold")
    assert [s.step for s in trace.steps if s.duplicate_tool_circuit_breaker] == [7]
    assert llm.schemas[6] is V73ReportAction and llm.schemas[8] is V7Action
    assert json.loads(llm.messages[6][1]["content"])["remaining_worker_calls"] == 2
    assert web.calls == [("search_web", "Query"), ("search_web", "New query")]


async def test_symmetric_static_d2_applies_context_and_gates_before_any_promotion():
    from src.policies.v7 import StaticHierV731, V731DelegateOnly, V731OpeningAction, V73ReportAction

    policy, llm, web = policy_for(StaticHierV731, [
        ("DELEGATE", "m_1", "OLD_ROOT_ASSIGNMENT"),
        ("DELEGATE", "w_1", "Find evidence"),
        ("TOOL_CALL", "search_web", "Query", "Refine evidence"),
        ("TOOL_CALL", "search_web", " query ", "DUPLICATE_THOUGHT"),
        ("TOOL_CALL", "search_web", "QUERY", "DUPLICATE_THOUGHT"),
        ("REPORT_UP", "m_1", "Evidence found"),
        ("REPORT_UP", "u_0", "Evidence found"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=2, tau_loss_sem=0.28, symmetric_context=True, splay_enabled=False,
        metrics=SemanticV7Metrics(1.0))

    async def search(query):
        web.calls.append(("search_web", query))
        return "Long source document text " * 6000

    web.search_web = search
    trace = await policy.run_episode("Question", "Gold")
    assert llm.schemas[0] is V731OpeningAction and llm.schemas[1] is V731DelegateOnly
    assert llm.schemas[5] is V73ReportAction and trace.steps[5].duplicate_tool_circuit_breaker
    assert "FORBIDDEN_DUPLICATE_QUERIES" in llm.messages[5][1]["content"]
    assert "DUPLICATE_THOUGHT" not in str(llm.messages[4:])
    assert "OLD_ROOT_ASSIGNMENT" not in str(llm.messages[-1])
    assert 0 < max(s.web_evidence_prompt_tokens for s in trace.steps) <= 1500
    assert all(sum(map(policy._message_tokens, messages)) < 4700 for messages in llm.messages)
    assert "Question\nCurrent subgoal: Refine evidence" in policy.metrics.queries
    assert web.calls == [("search_web", "Query")] and not trace.transitions and not llm.reviews


@pytest.mark.parametrize(("version", "similarity", "promoted_step"), [
    ("7.3.1", 0.80, 5),
    ("7.3.2", 0.90, 10),
    ("7.3.2", 0.87, None),
])
async def test_v732_relay_count_is_per_lead_and_cumulative(version, similarity, promoted_step):
    from src.policies.v7 import OursSplayV731, OursSplayV732

    metrics = SemanticV7Metrics(0.20)
    metrics.report_similarity = lambda *_: similarity
    actions = [
        ("DELEGATE", "m_1", "Find a source"),
        ("DELEGATE", "w_1", "Search"),
        ("TOOL_CALL", "search_web", "Source A"),
        ("REPORT_UP", "m_1", "Alice"),
        ("REPORT_UP", "u_0", "Alice"),
    ]
    if version == "7.3.2":
        actions += [
            ("DELEGATE", "m_1", "Verify in a new assignment"),
            ("DELEGATE", "w_1", "Search again"),
            ("TOOL_CALL", "search_web", "Source B"),
            ("REPORT_UP", "m_1", "Alice"),
            ("REPORT_UP", "u_0", "Alice"),
        ]
    policy, _, _ = policy_for(OursSplayV732 if version == "7.3.2" else OursSplayV731,
                              actions + [("FINAL_ANSWER", None, "Gold")],
                              tree_depth=2, tau_loss_sem=0.28, metrics=metrics)
    trace = await policy.run_episode("Question", "Gold")
    assert (trace.transitions[0].step if trace.transitions else None) == promoted_step
    assert trace.steps[4].relay_score == pytest.approx(similarity)
    if version == "7.3.2":
        first, second = trace.steps[4], trace.steps[9]
        assert first.relay_child_reports_received == 1 and not first.relay_trigger_eligible
        assert first.applied and first.communication_hops == 1
        assert second.relay_child_reports_received == 2 and second.relay_min_reports_passed
        assert second.relay_trigger_eligible == (promoted_step is not None)
    if promoted_step:
        transition, = trace.transitions
        assert transition.new_dri_id == "w_1" and transition.reason == "relay"


async def test_v732_semantic_loss_can_promote_at_the_first_leaf_report():
    from src.policies.v7 import OursSplayV732

    policy, _, _ = policy_for(OursSplayV732, [
        ("DELEGATE", "m_1", "Find leads"),
        ("DELEGATE", "w_1", "Search"),
        ("TOOL_CALL", "search_web", "Source"),
        ("REPORT_UP", "m_1", "Alice"),
        ("FINAL_ANSWER", None, "Gold"),
    ], tree_depth=2, tau_loss_sem=0.28, m_relay_min_child_reports=2, m_relay_threshold=0.88,
        metrics=SemanticV7Metrics(0.28))
    trace = await policy.run_episode("Question", "Gold")
    transition, = trace.transitions
    assert (transition.step, transition.reason, transition.new_dri_id) == (4, "loss_sem", "w_1")
    assert trace.steps[3].loss_sem == 0.28 and trace.steps[3].relay_min_reports_passed is None
