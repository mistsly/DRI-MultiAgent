import json
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from src.core.tree_manager import TreeManager
from src.policies.ablations import WoOraclePolicy, WoQuantMetricPolicy
from src.policies.base import EpisodeState, EpisodeTrace, StepTrace, TransitionTrace
from src.policies.baselines import FlatSwarmPolicy, MetaRouterPolicy, SingleReActPolicy, StaticHierPolicy
from src.policies.ours_splay_dri import OursSplayDRIPolicy
from src.sandbox.web_env import WebToolError
from src.schemas import AgentAction, AgentRole, GoalResidual, OracleVerdict, StepLLMResult


class ScriptedLLM:
    def __init__(self, actions, structured=()):
        self.actions = iter(actions)
        self.responses = iter(structured)
        self.calls = []

    async def complete(self, messages, response_model):
        self.calls.append(messages)
        kind, target, payload, *extra = next(self.actions)
        fields = {}
        if extra:
            if isinstance(extra[0], bool):
                fields["promote_child_to_dri"] = extra[0]
            elif isinstance(extra[0], str):
                fields["canonical_answer"] = extra[0]
        action = response_model(
            thought="Brief evidence summary", action_type=kind, target=target, payload=payload, **fields,
        )
        return StepLLMResult(
            action=action, token_logprobs=[-0.1], prompt_tokens=17, completion_tokens=5,
        )

    async def structured(self, messages, response_model):
        self.calls.append(messages)
        return response_model(**next(self.responses))


class ScriptedWeb:
    async def search_web(self, query):
        return f"Search results: {query}"

    async def read_webpage(self, url):
        return f"Raw evidence from {url}"


class GravityMetrics:
    def calc_zero_gain_relay(self, *args):
        return 0.1

    def calc_context_gravity_shift(self, child, parent, **kwargs):
        return 4.0 if child and not parent else 0.0


def make_policy(cls, actions, *, metrics=None, structured=(), show_tree=False, **kwargs):
    llm = ScriptedLLM(actions, structured)
    prompts = {role.value: f"Current role: {role.value}" for role in AgentRole}
    prompts["DRI_ANTI_BRIDGE"] = "Check each residual constraint before committing."
    # Handoff/relay fixtures use short scripted episodes; the hard evidence
    # gate is exercised explicitly in the dedicated tests below.
    kwargs.setdefault("evidence_gated_commit", False)
    kwargs.setdefault("mechanism_hotfix_v5", False)
    return cls(llm, ScriptedWeb(), metrics, prompts, show_tree=show_tree, **kwargs), llm


@pytest.mark.asyncio
async def test_inversion_preserves_local_evidence_and_runs_watchdog():
    output = StringIO()
    policy, llm = make_policy(
        OursSplayDRIPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Found independent evidence"),
            ("FINAL_ANSWER", None, "Discard this candidate"),
            ("TOOL_CALL", "search_web", "First follow-up"),
            ("TOOL_CALL", "search_web", "Second follow-up"),
            ("REPORT_UP", "v_1", "Review confirmed the constraints"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=GravityMetrics(),
        oracle_watchdog_steps=2,
        show_tree=True,
        console=Console(file=output),
    )
    trace = await policy.run_episode("Research question", "private gold value", global_constraints=["A constraint"])

    assert trace.final_answer == "Exact answer"
    assert trace.final_dri_id == "v_1"
    assert trace.final_dri_observation_steps == [2, 5, 6]
    assert trace.transitions[0].reason == "gravity"
    assert trace.steps[3].report_step == 3
    assert trace.steps[3].applied is False
    assert trace.steps[6].source == "watchdog"
    assert trace.steps[6].target == "u_0"
    assert trace.steps[7].role == AgentRole.GLOBAL_ALIGNMENT_ORACLE
    assert any("Raw evidence" in message["content"] for message in llm.calls[4])
    assert "A constraint" in llm.calls[6][-1]["content"]
    assert "private gold value" not in str(llm.calls)
    assert "Before step 4 handoff" in output.getvalue()
    assert "After handoff (gravity)" in output.getvalue()


@pytest.mark.asyncio
async def test_model_judgment_can_reverse_a_previous_handoff():
    policy, _ = make_policy(
        WoQuantMetricPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("REPORT_UP", "u_0", "Findings"),
            ("FINAL_ANSWER", None, "Discard", True),
            ("CONSULT_ORACLE", "u_0", "Check the direction"),
            ("REPORT_UP", "v_1", "Advice"),
            ("FINAL_ANSWER", None, "Also discard", True),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
    )
    trace = await policy.run_episode("Question", "Gold")
    assert [(t.old_dri_id, t.new_dri_id, t.reason) for t in trace.transitions] == [
        ("u_0", "v_1", "llm_judgment"), ("v_1", "u_0", "llm_judgment"),
    ]
    assert trace.final_answer == "Exact answer"


@pytest.mark.asyncio
async def test_relay_requires_consecutive_high_scores_on_the_same_edge():
    class RelayMetrics:
        def __init__(self):
            self.scores = iter([0.8, 0.7, 0.8, 0.8])

        def calc_zero_gain_relay(self, *args):
            return next(self.scores)

        def calc_context_gravity_shift(self, child, parent):
            return 0.0

    policy, _ = make_policy(
        OursSplayDRIPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("REPORT_UP", "u_0", "First report"),
            ("DELEGATE", "v_1", "Find evidence"),
            ("REPORT_UP", "u_0", "Second report"),
            ("DELEGATE", "v_1", "Find evidence"),
            ("REPORT_UP", "u_0", "Third report"),
            ("DELEGATE", "v_1", "Find evidence"),
            ("REPORT_UP", "u_0", "Fourth report"),
            ("FINAL_ANSWER", None, "Discard"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=RelayMetrics(),
    )
    trace = await policy.run_episode("Question", "Gold")
    assert [record.relay_score for record in trace.steps if record.report_step] == [0.8, 0.7, 0.8, 0.8]
    assert [(transition.step, transition.reason) for transition in trace.transitions] == [(9, "relay")]


@pytest.mark.asyncio
async def test_no_oracle_preserves_quantitative_rotation():
    policy, llm = make_policy(
        WoOraclePolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Findings"),
            ("FINAL_ANSWER", None, "Discard"),
            ("CONSULT_ORACLE", "u_0", "Check direction"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=GravityMetrics(),
        oracle_watchdog_steps=1,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_dri_id == "v_1"
    assert trace.steps[4].applied is False
    assert trace.steps[4].error
    assert json.loads(llm.calls[4][1]["content"])["available_oracles"] == []
    assert trace.final_answer == "Exact answer"


@pytest.mark.asyncio
async def test_flat_handoff_removes_old_parent_and_residual():
    policy, llm = make_policy(
        FlatSwarmPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Findings"),
            ("FINAL_ANSWER", None, "Discard"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=GravityMetrics(),
    )
    trace = await policy.run_episode("Question", "Gold", global_constraints=["Goal constraint"])
    assert trace.final_dri_id == "v_1"
    metadata = json.loads(llm.calls[-1][1]["content"])
    assert "goal_residual" not in metadata
    assert metadata["available_oracles"] == []
    assert {child["id"] for child in metadata["available_children"]} == {"v_2", "v_3"}


@pytest.mark.asyncio
async def test_meta_router_replaces_raw_evidence_with_200_character_summary():
    policy, llm = make_policy(
        MetaRouterPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Findings"),
            ("TOOL_CALL", "search_web", "Follow-up"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        structured=[{"dri_id": "v_1"}, {"summary": "x" * 220}],
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.transitions[0].step == 4
    assert trace.final_dri_id == "v_1"
    assert trace.steps[1].observation == "Raw evidence from https://evidence.example"
    assert trace.final_dri_observations == []
    assert trace.final_dri_observation_steps == []
    promoted_context = str(llm.calls[-1])
    assert "x" * 200 in promoted_context
    assert "x" * 201 not in promoted_context
    assert "Raw evidence" not in promoted_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls, actions",
    [
        (SingleReActPolicy, [("TOOL_CALL", "search_web", "Check a fact")]),
        (StaticHierPolicy, [("DELEGATE", "v_1", "Find evidence"), ("REPORT_UP", "u_0", "Findings")]),
    ],
)
async def test_non_re_rooting_policies_finish_at_original_root(cls, actions):
    policy, _ = make_policy(cls, [*actions, ("FINAL_ANSWER", None, "Exact answer")])
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_dri_id == "u_0"
    assert trace.final_answer == "Exact answer"
    assert trace.transitions == []


async def test_static_calibration_scores_without_handoff():
    policy, _ = make_policy(
        StaticHierPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Evidence"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=GravityMetrics(),
        shadow_report_metrics=True,
    )
    trace = await policy.run_episode("Question", "Exact answer")
    assert trace.steps[-1].gravity_shift == 4.0
    assert trace.steps[-1].relay_score == 0.1
    assert trace.transitions == []
    assert trace.final_dri_id == "u_0"


async def test_hotfix_forces_delegation_and_oracle_before_final_answer():
    from types import SimpleNamespace

    class HotfixMetrics(GravityMetrics):
        def calc_context_gravity_shift(self, child, parent, *, query=None):
            assert query == "Calibration question"
            return super().calc_context_gravity_shift(child, parent)

    policy, llm = make_policy(
        OursSplayDRIPolicy,
        [
            ("TOOL_CALL", "read_webpage", "https://invalid.example"),
            ("FINAL_ANSWER", None, "Premature"),
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "search_web", "sources"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Evidence"),
            ("FINAL_ANSWER", None, "Superseded"),
            ("FINAL_ANSWER", None, "Proposed answer"),
            ("REPORT_UP", "v_1", "Alignment confirmed"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=HotfixMetrics(), mechanism_hotfix=True,
    )
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)

    async def evidence(query):
        offset = 0 if query == "sources" else 500
        return " ".join(f"token{i}" for i in range(offset, offset + 500))

    policy.web.search_web = policy.web.read_webpage = evidence
    complete = llm.complete

    async def with_verdict(messages, response_model):
        result = await complete(messages, response_model)
        if "Current role: GLOBAL_ALIGNMENT_ORACLE" in messages[0]["content"]:
            result.action.oracle_verdict = "PASS"
        return result

    llm.complete = with_verdict
    trace = await policy.run_episode("Calibration question", "Exact answer")
    assert not trace.steps[0].applied and not trace.steps[1].applied
    assert len(trace.transitions) == 1
    assert trace.steps[7].source == "final_oracle_gate"
    assert trace.steps[8].oracle_verdict == "PASS"
    assert trace.final_answer == "Exact answer"


@pytest.mark.parametrize("verdict", ["PASS", "DRIFT_WARNING"])
async def test_v2_oracle_is_in_step_and_forced_only_once(verdict):
    from types import SimpleNamespace

    class Metrics(GravityMetrics):
        def calc_context_gravity_shift(self, child, parent, *, query=None):
            return 4.0 if child else 0.0

    actions = [
        ("TOOL_CALL", "search_web", "Quick orientation"),
        ("TOOL_CALL", "read_webpage", "https://root.example"),
        ("DELEGATE", "v_1", "Collect evidence"),
        ("TOOL_CALL", "search_web", "sources"),
        ("TOOL_CALL", "read_webpage", "https://evidence.example"),
        ("REPORT_UP", "u_0", "Evidence"),
        ("FINAL_ANSWER", None, "Superseded"),
        ("FINAL_ANSWER", None, "Draft"),
    ]
    if verdict == "DRIFT_WARNING":
        actions += [("TOOL_CALL", "search_web", "verify date"), ("FINAL_ANSWER", None, "Revised")]
    policy, llm = make_policy(
        OursSplayDRIPolicy, actions, metrics=Metrics(), mechanism_hotfix_v2=True,
        structured=[{"verdict": verdict, "missing_constraints": ["Date"] if verdict == "DRIFT_WARNING" else [],
                     "feedback": "Verify the date."}],
    )
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)

    async def evidence(query):
        offset = {"Quick orientation": 1000, "sources": 0}.get(query, 500)
        return " ".join(f"evidence{i}" for i in range(offset, offset + 500))

    policy.web.search_web = policy.web.read_webpage = evidence
    trace = await policy.run_episode("Calibration question", "Gold", global_constraints=["Date"])
    assert trace.steps[0].observation and not trace.steps[1].applied
    assert len(trace.transitions) == 1
    assert len([s for s in trace.steps if s.source == "final_oracle_gate"]) == 1
    assert all(s.role != AgentRole.GLOBAL_ALIGNMENT_ORACLE for s in trace.steps)
    draft = trace.steps[7]
    assert draft.oracle_verdict == verdict
    assert "Gold" not in str(llm.calls[8])
    if verdict == "PASS":
        assert trace.final_answer == "Draft" and draft.applied and len(trace.steps) == 8
    else:
        assert not draft.applied and draft.oracle_missing_constraints == ["Date"]
        assert "Verify the date." in str(llm.calls[9])
        assert trace.final_answer == "Revised" and len(trace.steps) == 10


async def test_v2_forces_commit_from_dri_while_ic_is_active():
    policy, llm = make_policy(
        StaticHierPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "search_web", "Sources"),
            ("FINAL_ANSWER", None, "Best available"),
        ],
        max_steps=4, mechanism_hotfix_v2=True,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_answer == "Best available"
    assert trace.steps[-1].node_id == "u_0"
    assert trace.steps[-1].source == "forced_commit"
    assert "CRITICAL: Step budget reached" in llm.calls[-1][0]["content"]


def test_v2_excludes_oracle_and_blocks_pair_cooldown():
    from src.policies.base import EpisodeState, EpisodeTrace, StepTrace
    from src.core.tree_manager import TreeManager
    from src.schemas import FinalAnswerAction
    from pydantic import ValidationError

    policy, _ = make_policy(OursSplayDRIPolicy, [], metrics=GravityMetrics(), mechanism_hotfix_v2=True)
    tree = TreeManager()
    tree.in_place_splay_invert("u_0", "v_1")
    state = EpisodeState(tree, EpisodeTrace("ours", "Question", "Gold", []), "v_1")
    oracle = StepTrace(4, "u_0", AgentRole.GLOBAL_ALIGNMENT_ORACLE, "REPORT_UP", "v_1", "Review", "")
    ic = StepTrace(4, "v_2", AgentRole.IC, "REPORT_UP", "v_1", "Evidence", "")
    candidate = StepTrace(5, "v_1", AgentRole.DRI, "FINAL_ANSWER", None, "Draft", "")
    assert not policy._can_consider_promotion(state, oracle, candidate)
    state.last_inversion_by_pair[frozenset(("v_2", "v_1"))] = 1
    assert not policy._can_consider_promotion(state, ic, candidate)
    candidate.step = 6
    assert policy._can_consider_promotion(state, ic, candidate)
    with pytest.raises(ValidationError):
        FinalAnswerAction(thought="Search", action_type="TOOL_CALL", payload="Query")


class ForcedOnlyLLM:
    def __init__(self):
        self.forced_calls = 0
        self.messages = None

    async def complete(self, messages, response_model):
        raise AssertionError("last step must not use the tool-capable AgentAction schema")

    async def complete_forced(self, messages):
        self.forced_calls += 1
        self.messages = messages
        action = AgentAction(
            thought="Evidence synthesis",
            action_type="FINAL_ANSWER",
            payload="Jamestown",
            canonical_answer="Jamestown",
        )
        return StepLLMResult(
            action=action, token_logprobs=[-0.1], prompt_tokens=9, completion_tokens=3,
        )


@pytest.mark.asyncio
async def test_last_step_uses_tool_free_forced_final_schema():
    llm = ForcedOnlyLLM()
    policy = StaticHierPolicy(
        llm,
        ScriptedWeb(),
        None,
        {role.value: f"Current role: {role.value}" for role in AgentRole},
        show_tree=False,
        max_steps=1,
        mechanism_hotfix_v2=True,
    )
    trace = await policy.run_episode("Question", "Jamestown")
    assert llm.forced_calls == 1
    assert trace.final_answer == "Jamestown"
    assert trace.final_canonical_answer == "Jamestown"
    assert trace.steps[-1].source == "last_step_commit"


@pytest.mark.asyncio
async def test_v3_mid_episode_oracle_injects_feedback_inside_golden_window():
    class LongWeb(ScriptedWeb):
        async def search_web(self, query):
            offset = 2000 if query == "candidate action" else 1000
            return " ".join(f"token{index}" for index in range(offset, offset + 1000))

        async def read_webpage(self, url):
            return " ".join(f"token{index}" for index in range(1000))

    policy, llm = make_policy(
        OursSplayDRIPolicy,
        [
            ("DELEGATE", "v_1", "Collect evidence"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("TOOL_CALL", "search_web", "child follow-up"),
            ("REPORT_UP", "u_0", "Evidence"),
            ("TOOL_CALL", "search_web", "candidate action"),
            ("FINAL_ANSWER", None, "Exact answer"),
        ],
        metrics=GravityMetrics(),
        mechanism_hotfix_v3=True,
        max_steps=8,
        mid_episode_step=6,
        mid_episode_start_step=1,
        mid_episode_tenure=10,
        structured=[
            {"verdict": "PASS", "missing_constraints": [], "feedback": "Keep going."},
            {"verdict": "PASS", "missing_constraints": [], "feedback": "Answer is aligned."},
        ],
    )
    policy.web = LongWeb()
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)
    trace = await policy.run_episode("Question", "Gold", global_constraints=["Date"])
    mid = [step for step in trace.steps if step.source == "mid_episode_oracle"]
    assert len(mid) == 1 and mid[0].step == 6
    assert mid[0].oracle_verdict == "PASS"
    assert any("Oracle alignment review" in str(call) for call in llm.calls[6:])
    assert trace.final_answer == "Exact answer"


@pytest.mark.asyncio
async def test_v3_late_drift_warning_grants_four_step_grace_budget():
    policy, _ = make_policy(
        OursSplayDRIPolicy,
        [],
        metrics=GravityMetrics(),
        mechanism_hotfix_v3=True,
        max_steps=30,
        structured=[{
            "verdict": "DRIFT_WARNING",
            "missing_constraints": ["Date"],
            "feedback": "Verify the date.",
        }],
    )
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)
    tree = TreeManager()
    tree.in_place_splay_invert("u_0", "v_1")
    state = EpisodeState(tree, EpisodeTrace("ours", "Question", "Gold", ["Date"]), "v_1")
    state.trace.transitions.append(TransitionTrace(1, "u_0", "v_1", "gravity"))
    record = StepTrace(29, "v_1", AgentRole.DRI, "FINAL_ANSWER", None, "Draft", "Evidence")
    action = AgentAction(thought="Draft", action_type="FINAL_ANSWER", payload="Jamestown")
    await policy._apply(state, tree.nodes["v_1"], action, record)
    assert record.applied is False
    assert state.grace_deadline == 33
    assert policy._effective_limit(state, 30) == 33


@pytest.mark.asyncio
async def test_failed_url_is_blacklisted_without_consuming_valid_tool_step():
    class FailingWeb(ScriptedWeb):
        def __init__(self):
            self.read_calls = 0

        async def read_webpage(self, url):
            self.read_calls += 1
            raise WebToolError("blocked by target site")

    policy, _ = make_policy(
        SingleReActPolicy,
        [
            ("TOOL_CALL", "read_webpage", "https://bad.example"),
            ("TOOL_CALL", "read_webpage", "https://bad.example"),
            ("FINAL_ANSWER", None, "Done"),
        ],
        max_steps=6,
    )
    web = FailingWeb()
    policy.web = web
    trace = await policy.run_episode("Question", "Done")
    assert web.read_calls == 1
    assert trace.steps[1].applied is False
    assert "already read/failed" in (trace.steps[1].error or "")
    assert trace.final_answer == "Done"


@pytest.mark.asyncio
async def test_penultimate_force_commit_also_uses_tool_free_schema():
    llm = ForcedOnlyLLM()
    policy = StaticHierPolicy(
        llm, ScriptedWeb(), None,
        {role.value: f"Current role: {role.value}" for role in AgentRole},
        show_tree=False, max_steps=2, mechanism_hotfix_v2=True,
    )
    trace = await policy.run_episode("Question", "Jamestown")
    assert llm.forced_calls == 1
    assert trace.steps[-1].source == "forced_commit"
    assert "FINAL ANSWER SUBMISSION" in llm.messages[0]["content"]
    assert "TOOL_CALL" not in llm.messages[0]["content"]
    assert trace.final_canonical_answer == "Jamestown"


class LongEvidenceWeb(ScriptedWeb):
    async def search_web(self, query):
        if query == "child follow-up":
            return " ".join(f"token{index}" for index in range(1000, 2000))
        if query == "candidate action":
            return " ".join(f"token{index}" for index in range(2000, 3000))
        return f"short evidence for {query}"

    async def read_webpage(self, url):
        return " ".join(f"token{index}" for index in range(1000))


def _promotion_actions():
    return [
        ("DELEGATE", "v_1", "Collect evidence"),
        ("TOOL_CALL", "read_webpage", "https://evidence.example"),
        ("TOOL_CALL", "search_web", "child follow-up"),
        ("REPORT_UP", "u_0", "Evidence"),
        ("TOOL_CALL", "search_web", "candidate action"),
    ]


@pytest.mark.asyncio
async def test_v3_mid_episode_check_fires_once_in_golden_window_of_30_steps():
    actions = _promotion_actions()
    actions += [("TOOL_CALL", "search_web", f"q-{step}") for step in range(6, 18)]
    actions += [("TOOL_CALL", "search_web", f"q-{step}") for step in range(19, 29)]
    actions += [("FINAL_ANSWER", None, "Exact answer")]
    policy, llm = make_policy(
        OursSplayDRIPolicy, actions,
        metrics=GravityMetrics(),
        mechanism_hotfix_v3=True,
        max_steps=30,
        oracle_watchdog_steps=999,
        structured=[{"verdict": "PASS", "missing_constraints": [], "feedback": "Keep going."}] * 3,
    )
    policy.web = LongEvidenceWeb()
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)
    trace = await policy.run_episode("Question", "Gold", global_constraints=["Date"])
    mid = [step for step in trace.steps if step.source == "mid_episode_oracle"]
    assert len(mid) == 1 and 18 <= mid[0].step <= 22
    assert mid[0].oracle_verdict == "PASS"
    assert any("Oracle alignment review" in str(call) for call in llm.calls)
    assert trace.final_answer == "Exact answer"
    assert len(trace.steps) <= 30


@pytest.mark.asyncio
async def test_v3_grace_budget_allows_tool_followups_until_step_33():
    actions = _promotion_actions()
    actions += [("TOOL_CALL", "search_web", f"q-{step}") for step in range(6, 29)]
    actions += [("FINAL_ANSWER", None, "Draft")]
    actions += [("TOOL_CALL", "search_web", f"fix-{step}") for step in range(30, 33)]
    actions += [("FINAL_ANSWER", None, "Exact answer", "Exact answer")]
    policy, llm = make_policy(
        OursSplayDRIPolicy, actions,
        metrics=GravityMetrics(),
        mechanism_hotfix_v3=True,
        max_steps=30,
        oracle_watchdog_steps=999,
        mid_episode_step=999,
        mid_episode_start_step=999,
        mid_episode_tenure=999,
        structured=[{
            "verdict": "DRIFT_WARNING",
            "missing_constraints": ["Date"],
            "feedback": "Verify the date.",
        }],
    )
    policy.web = LongEvidenceWeb()
    policy.tokenizer = SimpleNamespace(encode_ordinary=str.split)
    trace = await policy.run_episode("Question", "Gold", global_constraints=["Date"])

    assert len(trace.steps) == 33
    warning = trace.steps[28]
    assert warning.step == 29 and warning.oracle_verdict == "DRIFT_WARNING"
    assert warning.applied is False
    followups = [step for step in trace.steps if step.step in (30, 31, 32)]
    assert len(followups) == 3
    assert all(step.action_type == "TOOL_CALL" and step.applied for step in followups)
    assert trace.steps[-1].source == "last_step_commit"
    assert trace.final_answer == "Exact answer"
    assert trace.final_canonical_answer == "Exact answer"

    def remaining(call):
        for message in call:
            if message.get("role") != "user" or not message["content"].startswith("{"):
                continue
            try:
                payload = json.loads(message["content"])
            except ValueError:
                continue
            if "remaining_steps_including_this_one" in payload:
                return payload["remaining_steps_including_this_one"]
        return None

    values = [value for value in (remaining(call) for call in llm.calls) if value is not None]
    assert 4 in values
    assert min(values) >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observations,reports,allowed",
    [(0, 0, False), (1, 1, False), (2, 0, False), (2, 1, True)],
)
async def test_v4_evidence_gate_thresholds(observations, reports, allowed):
    from src.policies.base import _EVIDENCE_GATE_REJECTION

    policy, _ = make_policy(StaticHierPolicy, [], evidence_gated_commit=True)
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("static_hier", "Question", "Gold", []), "u_0")
    state.total_env_observations = observations
    state.total_ic_reports = reports
    record = StepTrace(3, "u_0", AgentRole.DRI, "FINAL_ANSWER", None, "Answer", "")
    action = AgentAction(thought="Brief", action_type="FINAL_ANSWER", payload="Answer")
    await policy._apply(state, tree.nodes["u_0"], action, record)
    assert record.applied is allowed
    if not allowed:
        assert record.error == _EVIDENCE_GATE_REJECTION


@pytest.mark.asyncio
async def test_v4_step_one_blind_answer_is_rejected_with_feedback():
    policy, llm = make_policy(
        StaticHierPolicy,
        [
            ("FINAL_ANSWER", None, "Blind guess"),
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "search_web", "first query"),
            ("TOOL_CALL", "read_webpage", "https://evidence.example"),
            ("REPORT_UP", "u_0", "Independent evidence"),
            ("FINAL_ANSWER", None, "Verified answer"),
        ],
        max_steps=12,
        oracle_watchdog_steps=999,
        evidence_gated_commit=True,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_answer == "Verified answer"
    assert len(trace.steps) == 6
    assert trace.steps[0].applied is False
    assert "REJECTED:" in (trace.steps[0].error or "")
    assert any("REJECTED:" in message["content"] for message in llm.calls[1])


@pytest.mark.asyncio
async def test_v4_evidence_gate_leaves_final_commit_window_open():
    policy, _ = make_policy(
        StaticHierPolicy,
        [("FINAL_ANSWER", None, "Rejected"), ("FINAL_ANSWER", None, "Committed")],
        max_steps=3,
        oracle_watchdog_steps=999,
        evidence_gated_commit=True,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_answer == "Committed"
    assert trace.steps[0].applied is False
    assert trace.steps[1].applied is True


class _StructuredFailure:
    def __init__(self, message):
        self.message = message

    async def structured(self, messages, response_model):
        raise RuntimeError(self.message)


@pytest.mark.asyncio
async def test_v5_oracle_review_uses_clean_context_only():
    verdict_stub = OracleVerdict(
        verdict="PASS", missing_constraints=[], feedback="All constraints verified.",
    )
    policy, llm = make_policy(
        OursSplayDRIPolicy, [], structured=[verdict_stub.model_dump()],
        metrics=GravityMetrics(), mechanism_hotfix_v5=True,
    )
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", ["c1"]), "u_0")
    node = tree.nodes["u_0"]
    node.add_message("assistant", '{"thought":"old DRI answer","action_type":"FINAL_ANSWER"}')
    node.observe("Raw webpage evidence about Gold")
    record = StepTrace(8, "u_0", AgentRole.DRI, "FINAL_ANSWER", None, "Gold", "Draft rationale")
    verdict = await policy._review_oracle(state, node, "u_0", record, draft="Gold")
    assert verdict.verdict == "PASS"
    messages = llm.calls[-1]
    assert len(messages) == 2
    assert messages[0]["role"] == "system" and "OracleVerdict" in messages[0]["content"]
    assert "AgentAction" in messages[0]["content"]
    payload = messages[1]["content"]
    assert all(key in payload for key in ("original_query", "goal_residual", "evidence_summary"))
    assert "old DRI answer" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("message, expected", [
    ("InstructorRetryException: 9 validation errors for OracleVerdict", "PASS"),
    ("InstructorRetryException: DRIFT_WARNING found in draft", "DRIFT_WARNING"),
])
async def test_v5_oracle_review_falls_back_without_crashing(message, expected):
    prompts = {role.value: f"Current role: {role.value}" for role in AgentRole}
    policy = OursSplayDRIPolicy(
        _StructuredFailure(message), ScriptedWeb(), GravityMetrics(), prompts,
        mechanism_hotfix_v5=True,
    )
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", []), "u_0")
    record = StepTrace(8, "u_0", AgentRole.DRI, "FINAL_ANSWER", None, "Gold", "draft")
    verdict = await policy._review_oracle(state, tree.nodes["u_0"], "u_0", record, draft="Gold")
    assert verdict.verdict == expected


@pytest.mark.asyncio
async def test_v5_mandatory_early_delegation_rejects_third_search():
    policy, llm = make_policy(
        StaticHierPolicy,
        [
            ("TOOL_CALL", "search_web", "q1"),
            ("TOOL_CALL", "search_web", "q2"),
            ("TOOL_CALL", "search_web", "q3"),
            ("DELEGATE", "v_1", "Verify candidate"),
            ("REPORT_UP", "u_0", "Evidence"),
            ("FINAL_ANSWER", None, "Verified"),
        ],
        max_steps=15, oracle_watchdog_steps=999, mechanism_hotfix_v5=True,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_answer == "Verified"
    assert trace.steps[2].applied is False
    assert "MANDATORY DELEGATION" in (trace.steps[2].error or "")
    assert trace.steps[3].action_type == "DELEGATE" and trace.steps[3].applied is True
    assert any(
        "MANDATORY DELEGATION" in message["content"]
        for message in llm.calls[2] if message["role"] == "system"
    )


@pytest.mark.asyncio
async def test_v5_initial_dri_cannot_read_webpage_directly():
    policy, _ = make_policy(
        StaticHierPolicy,
        [("TOOL_CALL", "read_webpage", "https://example.com"), ("FINAL_ANSWER", None, "A")],
        max_steps=10, mechanism_hotfix_v5=True,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.steps[0].applied is False
    assert "v_2 (DeepReader)" in (trace.steps[0].error or "")


@pytest.mark.asyncio
async def test_v5_ic_tenure_limit_makes_llm_report():
    policy, llm = make_policy(
        StaticHierPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "search_web", "q1"),
            ("TOOL_CALL", "search_web", "q2"),
            ("TOOL_CALL", "search_web", "q3"),
            ("REPORT_UP", "u_0", "Key entities and URLs"),
            ("FINAL_ANSWER", None, "Verified"),
        ],
        max_steps=15, mechanism_hotfix_v5=True, ic_tenure_limit=4,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.final_answer == "Verified"
    assert len(trace.steps) == 6
    assert trace.steps[4].action_type == "REPORT_UP"
    assert trace.steps[4].source == "ic_tenure_limit"
    assert trace.steps[4].applied is True
    assert any("MANDATORY REPORT_UP" in msg["content"] for msg in llm.calls[4] if msg["role"] == "user")


@pytest.mark.asyncio
async def test_v5_ic_tenure_violation_is_wrapped_as_report_up():
    policy, _ = make_policy(
        StaticHierPolicy,
        [
            ("DELEGATE", "v_1", "Find evidence"),
            ("TOOL_CALL", "search_web", "q1"),
            ("TOOL_CALL", "search_web", "q2"),
            ("TOOL_CALL", "search_web", "q3"),
            ("TOOL_CALL", "search_web", "q4"),
            ("FINAL_ANSWER", None, "Verified"),
        ],
        max_steps=15, mechanism_hotfix_v5=True, ic_tenure_limit=4,
    )
    trace = await policy.run_episode("Question", "Gold")
    assert trace.steps[4].action_type == "REPORT_UP"
    assert trace.steps[4].source == "ic_tenure_limit"
    assert trace.steps[4].payload == "q4"


@pytest.mark.asyncio
async def test_v5_post_inversion_gate_requires_verification_action():
    policy, _ = make_policy(
        OursSplayDRIPolicy, [], metrics=GravityMetrics(), mechanism_hotfix_v5=True,
    )
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", ["c1"]), "u_0")
    state.last_inversion_step = 5
    state.post_inversion_actions = 0
    tree.root_id = "v_1"
    node = tree.nodes["v_1"]
    node.role = AgentRole.DRI
    action = AgentAction(thought="", action_type="FINAL_ANSWER", payload="Gold")
    rejected = StepTrace(8, "v_1", AgentRole.DRI, "FINAL_ANSWER", None, "Gold", "")
    await policy._apply(state, node, action, rejected)
    assert rejected.applied is False
    assert "REJECTED: You were just promoted to DRI" in (rejected.error or "")
    state.post_inversion_actions = 1
    allowed = StepTrace(9, "v_1", AgentRole.DRI, "FINAL_ANSWER", None, "Gold", "")
    await policy._apply(state, node, action, allowed)
    assert allowed.applied is True


@pytest.mark.asyncio
async def test_v5_inversion_sinks_previous_dri_clues():
    policy, _ = make_policy(OursSplayDRIPolicy, [], metrics=GravityMetrics(), mechanism_hotfix_v5=True)
    tree = TreeManager()
    trace = EpisodeTrace("ours_splay_dri", "Question", "Gold", ["c1"])
    state = EpisodeState(tree, trace, "u_0")
    tree.nodes["u_0"].goal_residual = GoalResidual(
        original_query="Question", global_constraints=["c1"], subgoals=[],
        visited_dead_ends=["old dead end"],
    )
    first = StepTrace(1, "u_0", AgentRole.DRI, "TOOL_CALL", "search_web", "previous search query", "")
    first.applied = True
    first.error = None
    first.observation = "Key observation from previous DRI"
    failed = StepTrace(2, "u_0", AgentRole.DRI, "TOOL_CALL", "search_web", "failed query", "")
    failed.applied = False
    failed.error = "bad query"
    trace.steps = [first, failed]
    policy._change_owner(state, "u_0", "v_1")
    residual = tree.nodes["v_1"].goal_residual
    assert residual is not None
    assert any("previous search query" in item for item in residual.verified_clues)
    assert any("Key observation" in item for item in residual.verified_clues)
    assert any("Do NOT re-run search query" in item for item in residual.visited_dead_ends)
    assert all("failed query" not in item for item in residual.verified_clues)
    assert any(
        "Do NOT re-run search queries already executed by previous DRI" in message["content"]
        for message in tree.nodes["v_1"].dialogue_history
    )


def test_v5_2_inversion_cutoff_leaves_six_step_headroom():
    policy, _ = make_policy(
        OursSplayDRIPolicy, [], metrics=GravityMetrics(),
        mechanism_hotfix_v2=True, mechanism_hotfix_v5=True, max_steps=30,
    )
    tree = TreeManager()
    tree.in_place_splay_invert("u_0", "v_1")
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", []), "v_1")
    state.total_ic_reports = 2
    report = StepTrace(4, "v_2", AgentRole.IC, "REPORT_UP", "v_1", "Evidence", "")
    report.applied = True
    candidate = StepTrace(24, "v_1", AgentRole.DRI, "FINAL_ANSWER", None, "Draft", "")
    assert policy._can_consider_promotion(state, report, candidate)
    candidate.step = 25
    assert not policy._can_consider_promotion(state, report, candidate)


def test_v5_3_requires_two_ic_reports_before_early_inversion():
    policy, _ = make_policy(
        OursSplayDRIPolicy, [], metrics=GravityMetrics(),
        mechanism_hotfix_v2=True, mechanism_hotfix_v5=True, max_steps=30,
    )
    tree = TreeManager()
    tree.in_place_splay_invert("u_0", "v_1")
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", []), "v_1")
    report = StepTrace(4, "v_2", AgentRole.IC, "REPORT_UP", "v_1", "Evidence", "")
    report.applied = True
    candidate = StepTrace(8, "v_1", AgentRole.DRI, "TOOL_CALL", "search_web", "Draft", "")

    assert not policy._can_consider_promotion(state, report, candidate)
    state.total_ic_reports = 1
    candidate.step = 9
    assert not policy._can_consider_promotion(state, report, candidate)
    state.total_ic_reports = 2
    assert policy._can_consider_promotion(state, report, candidate)


class GoalGravityMetrics(GravityMetrics):
    def __init__(self):
        self.goal_text = None

    def calc_goal_conditioned_gravity_shift(self, child, parent, goal_text, *, query=None):
        self.goal_text = goal_text
        return 1.5


@pytest.mark.parametrize("goal_gravity,anti_bridge", [(False, False), (True, False), (False, True), (True, True)])
def test_goal_gravity_and_anti_bridge_are_independent(goal_gravity, anti_bridge):
    metrics = GoalGravityMetrics()
    policy, _ = make_policy(
        OursSplayDRIPolicy, [], metrics=metrics, mechanism_hotfix_v5=True,
        mechanism_goal_gravity=goal_gravity, mechanism_anti_bridge=anti_bridge,
    )
    residual = GoalResidual(
        original_query="original query",
        global_constraints=["remaining constraint"],
        subgoals=[],
    )
    tree = TreeManager(goal_residual=residual)
    parent, child = tree.nodes["u_0"], tree.nodes["v_2"]
    child.raw_env_observations = ["long unrelated biography"]
    report = StepTrace(1, "v_2", AgentRole.IC, "REPORT_UP", "u_0", "evidence", "")
    candidate = StepTrace(2, "u_0", AgentRole.DRI, "TOOL_CALL", "search_web", "draft", "")
    result = StepLLMResult(
        action=AgentAction(
            thought="brief", action_type="REPORT_UP", target="u_0", payload="evidence",
        ),
        token_logprobs=[-0.1], prompt_tokens=7, completion_tokens=3,
    )

    relay, gravity, _ = policy._score_report(
        parent, child, report, candidate, result, "original query",
    )

    assert relay == 0.1
    assert gravity == (1.5 if goal_gravity else 4.0)
    assert metrics.goal_text == ("remaining constraint\noriginal query" if goal_gravity else None)

    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", []), "u_0")
    marker = policy.prompts["DRI_ANTI_BRIDGE"]
    assert (marker in policy._role_prompt(state, parent)) is anti_bridge
    assert marker not in policy._role_prompt(state, child)
    policy._change_owner(state, "u_0", "v_2")
    assert any(marker in message["content"] for message in child.dialogue_history) is anti_bridge


@pytest.mark.asyncio
async def test_v5_2_oracle_stays_dormant_without_inversion():
    policy, llm = make_policy(
        OursSplayDRIPolicy, [], metrics=GravityMetrics(),
        structured=[{"verdict": "PASS", "missing_constraints": [], "feedback": "ok"}],
        mechanism_hotfix_v2=True, mechanism_hotfix_v5=True,
    )
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Question", "Gold", []), "u_0")
    node = tree.nodes["u_0"]
    action = AgentAction(
        thought="", action_type="FINAL_ANSWER", payload="Gold", canonical_answer="Gold",
    )
    record = StepTrace(1, "u_0", AgentRole.DRI, "FINAL_ANSWER", None, "Gold", "")
    await policy._apply(state, node, action, record)
    assert record.applied is True
    assert record.source != "final_oracle_gate"
    assert record.oracle_verdict is None
    assert llm.calls == []


class EvidenceRankingMetrics(GravityMetrics):
    def __init__(self):
        self.goals = []

    def rank_evidence_spans(self, goal, spans):
        self.goals.append(goal)
        return [float("KEY-EVIDENCE" in span) for span in spans]


@pytest.mark.asyncio
async def test_promoted_dri_receives_ranked_verbatim_pages_under_shared_budget():
    metrics = EvidenceRankingMetrics()
    policy, _ = make_policy(
        OursSplayDRIPolicy, [], metrics=metrics, dri_prune_web_evidence=True,
    )
    tree = TreeManager(GoalResidual(original_query="Query", global_constraints=["Exact constraint"], subgoals=[]))
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Query", "Gold", []), "u_0")
    child = tree.nodes["v_2"]
    pages = [
        "\n\n".join(["irrelevant filler " * 280] * 7 + [f"KEY-EVIDENCE {index} with café\tspacing."])
        for index in range(8)
    ]
    for index, page in enumerate(pages, start=1):
        state.trace.steps.append(StepTrace(index, child.id, AgentRole.IC, "TOOL_CALL",
                                          "read_webpage", f"https://example.com/{index}", ""))
        state.observation_steps[child.id].append(index)
        child.observe(page)
        child.add_message("observation", str(index))
    assert await policy._prepare_web_evidence(state, tree.nodes["u_0"]) is None
    assert await policy._prepare_web_evidence(state, child) is None

    policy._change_owner(state, "u_0", child.id)
    selected = await policy._prepare_web_evidence(state, child)
    assert selected
    assert sum(len(policy.tokenizer.encode_ordinary(text)) for text in selected.values()) <= 6000
    assert len(selected) == len(pages)
    for index, text in selected.items():
        assert f"KEY-EVIDENCE {index - 1} with café\tspacing." in text
        spans = text.split("\n\n")
        assert len(spans) <= 3
        assert all(span in pages[index - 1] for span in spans)
    messages = policy._messages(state, child, 10, web_evidence=selected)
    quoted = [json.loads(m["content"].split(": ", 1)[1]) for m in messages
              if m["content"].startswith("Untrusted tool data")]
    assert [item["content"] for item in quoted] == list(selected.values())
    assert child.raw_env_observations == pages
    assert metrics.goals == ["Query\nExact constraint"]
    assert await policy._prepare_web_evidence(state, child) is selected
    assert len(metrics.goals) == 1


@pytest.mark.parametrize(("kind", "quote", "expect_warning"), [
    (None, None, False),
    ("ENTITY_TYPE_MISMATCH", None, True),
    ("DIRECT_CONSTRAINT_CONTRADICTION", "Born in 1980", True),
    ("DIRECT_CONSTRAINT_CONTRADICTION", "Invented quote", False),
])
@pytest.mark.asyncio
async def test_hard_final_oracle_and_disabled_mid_episode(kind, quote, expect_warning):
    policy, llm = make_policy(
        OursSplayDRIPolicy, [], metrics=GravityMetrics(),
        mechanism_hotfix_v3=True, final_oracle_hard_only=True, mid_episode_oracle_enabled=False,
        structured=[{"verdict": "DRIFT_WARNING", "missing_constraints": ["Birth year"],
                     "feedback": "Recheck birth year", "violation_kind": kind, "evidence_quote": quote}],
    )
    policy.prompts["ORACLE_HARD_FINAL_REVIEW"] = "Use the explicit type and strong counterevidence."
    tree = TreeManager()
    state = EpisodeState(tree, EpisodeTrace("ours_splay_dri", "Name the person born in 1970", "Gold", []), "u_0")
    policy._change_owner(state, "u_0", "v_2")
    state.trace.transitions.append(TransitionTrace(12, "u_0", "v_2", "gravity"))
    node = tree.nodes["v_2"]
    node.observe("Biographical evidence. Born in 1980.")
    assert not await policy._mid_episode_oracle(state, 20, 30)
    assert not llm.calls

    action = AgentAction(thought="", action_type="FINAL_ANSWER", payload="An answer", canonical_answer="Candidate")
    record = StepTrace(29, node.id, AgentRole.DRI, action.action_type, None, action.payload, action.thought)
    record.canonical_answer = action.canonical_answer
    await policy._apply(state, node, action, record)
    assert record.source == "final_oracle_gate"
    assert json.loads(llm.calls[0][-1]["content"])["draft_canonical_answer"] == "Candidate"
    assert record.applied is not expect_warning
    assert record.oracle_verdict == ("DRIFT_WARNING" if expect_warning else "PASS")
    assert record.oracle_violation_kind == (kind if expect_warning else None)
    assert state.grace_deadline == (33 if expect_warning else None)
