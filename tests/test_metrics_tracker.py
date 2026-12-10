import asyncio
import json
from types import SimpleNamespace

import polars as pl
import pytest

from src.eval import metrics_tracker
from src.eval.metrics_tracker import ConstraintJudgment, MetricsTracker, judge_goal_drift
from src.policies.base import EpisodeTrace, StepTrace, TransitionTrace
from src.schemas import AgentRole


@pytest.fixture
def tracker(monkeypatch):
    monkeypatch.setattr(
        metrics_tracker.tiktoken,
        "get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=str.split),
    )
    return MetricsTracker()


def _step(index, action, payload, *, target=None, node="u_0", **kwargs):
    return StepTrace(
        index, node, AgentRole.DRI, action, target, payload, "Research note", **kwargs,
    )


def test_relaxed_em_accepts_aliases_and_rejects_descriptive_ground_truth():
    from src.eval.metrics_tracker import _answer_relaxed_em, _answer_scores

    cases = [
        ("The United States", "USA", 1.0),
        ("The United States", "United States of America", 1.0),
        ("Jamestown (1607) in Virginia", "Jamestown, Virginia (1607)", 1.0),
        ("Porky's Revenge!", "Porky's Revenge! (1985 film)", 1.0),
        ("The premier drumming publication established in 1977", "Modern Drummer", 0.0),
        ("The 23rd decennial census", "2010", 0.0),
        ("Orlando", "Orlando, Florida", 1.0),
        ("7 January 1995", "January 7, 1995", 1.0),
        ("Hyde United Football Club", "Hyde United F.C.", 1.0),
    ]
    for truth, answer, expected in cases:
        exact, f1, containment = _answer_scores(answer, truth)
        assert _answer_relaxed_em(
            answer, truth, exact=exact, f1=f1, containment=containment,
        ) == expected


def test_metrics_count_captures_and_discarded_steps(tracker):
    trace = EpisodeTrace("ours_splay_dri", "question", ["Dark Knight", "The Dark Knight"], ["a", "b"])
    trace.steps = [
        _step(1, "DELEGATE", "check evidence"),
        _step(2, "TOOL_CALL", "https://first.example", target="read_webpage", observation="one two"),
        _step(3, "TOOL_CALL", "https://first.example", target="read_webpage",
              observation="one two", node="v_1"),
        _step(4, "TOOL_CALL", "https://second.example", target="read_webpage", observation="one two"),
        _step(5, "TOOL_CALL", "discarded web query", target="search_web", applied=False, prompt_tokens=7),
        _step(6, "CONSULT_ORACLE", "check", source="watchdog"),
        _step(7, "FINAL_ANSWER", "THE DARK KNIGHT!"),
    ]
    trace.transitions = [
        TransitionTrace(3, "u_0", "v_1", "gravity"),
        TransitionTrace(4, "v_1", "u_0", "gravity"),
    ]
    trace.final_answer = "THE DARK KNIGHT!"
    trace.final_dri_id = "u_0"
    trace.final_dri_observation_steps = [2]
    row = tracker.assess(
        trace,
        sample_id="sample",
        constraint_judgments=[
            ConstraintJudgment(constraint_id=1, final_satisfied=True, late_aligned=False),
            ConstraintJudgment(constraint_id=2, final_satisfied=True),
        ],
    )
    assert (row.exact_match, row.token_f1, row.prompt_tokens) == (1.0, 1.0, 7)
    assert (row.tool_tokens, row.observation_tokens, row.communication_tokens, row.acr) == (3, 6, 3, 3.0)
    assert (row.webpage_captures, row.retained_webpage_captures, row.context_fidelity) == (2, 1, 0.5)
    assert (row.inversions, row.handoffs, row.ping_pong_count, row.ping_pong_rate) == (2, 2, 1, 0.5)
    assert (row.goal_drift_rate, row.late_goal_drift_rate, row.final_goal_drift_rate) == (0.5, 1.0, 0.0)


def test_containment_never_promotes_exact_match_or_f1(tracker):
    """Containment must stay in its own column; EM stays strict and F1 stays pure."""
    exact, f1, containment = metrics_tracker._answer_scores(
        "The Jamestown settlement", "Jamestown",
    )
    assert (exact, containment) == (0.0, 1.0)
    assert 0.0 < f1 < 1.0
    assert metrics_tracker._answer_scores("Jamestown, Virginia", "Jamestown") == (
        0.0, 2 / 3, 1.0,
    )
    assert metrics_tracker._answer_scores("1997", ["1997", "1997 AD"])[0] == 1.0
    # Reverse containment is reported, but still never overrides EM or F1.
    assert metrics_tracker._answer_scores("Jamestown", "The Jamestown settlement") == (
        0.0, 2 / 3, 1.0,
    )

    long_answer = "The evidence indicates the settlement at Jamestown, Virginia."
    trace = EpisodeTrace("ours_splay_dri", "question", ["Jamestown"], ["a"])
    trace.final_answer = long_answer
    trace.steps = [_step(1, "FINAL_ANSWER", long_answer)]
    row = tracker.assess(trace, sample_id="sample")
    assert row.exact_match == 0.0
    assert 0.0 < row.token_f1 < 1.0
    assert row.containment_match == 1.0

    trace.final_canonical_answer = "Jamestown"
    row = tracker.assess(trace, sample_id="sample")
    assert (row.exact_match, row.token_f1, row.containment_match) == (1.0, 1.0, 1.0)
    assert row.canonical_answer == "Jamestown"


def test_export_policy_group_summaries(tracker, tmp_path):
    trace = EpisodeTrace("flat_swarm", "query", "answer", ["constraint"])
    trace.steps = [_step(1, "TOOL_CALL", "search", target="search_web", observation="web result")]
    trace.transitions = [TransitionTrace(1, "u_0", "v_1", "gravity")]
    row = tracker.assess(trace, sample_id="example", tau_gravity=3.5)
    assert (row.inversions, row.handoffs, row.context_fidelity, row.acr) == (0, 1, None, None)

    summary = tracker.export([row], tmp_path)
    episodes = pl.read_csv(tmp_path / "episodes.csv")
    assert episodes.height == 1
    assert {"exact_match", "token_f1", "containment_match"} <= set(episodes.columns)
    assert "accuracy" not in episodes.columns and "f1" not in episodes.columns
    assert {"exact_match", "token_f1", "containment_match"} <= set(summary.columns)
    assert pl.read_csv(tmp_path / "summary.csv")["policy"][0] == "flat_swarm"
    assert summary["acr"][0] is None
    assert summary["ping_pong_rate"][0] is None
    latex = (tmp_path / "summary.tex").read_text()
    assert all(mark in latex for mark in (r"\toprule", r"\midrule", r"\bottomrule", r"flat\_swarm"))


def test_judge_uses_late_research_and_enforces_constraint_ids():
    trace = EpisodeTrace("static_hier", "query", "truth", ["constraint"], final_answer="answer")
    trace.steps = [
        _step(10, "TOOL_CALL", "early", target="search_web"),
        _step(11, "TOOL_CALL", "late", target="search_web"),
        _step(12, "TOOL_CALL", "discarded", target="search_web", applied=False),
        _step(13, "FINAL_ANSWER", "answer"),
    ]

    class Judge:
        async def structured(self, messages, response_model):
            payload = json.loads(messages[-1]["content"])
            assert [item["request"] for item in payload["early_research"]] == ["early"]
            assert [item["request"] for item in payload["late_research"]] == ["late"]
            assert payload["final_rationale"] == "Research note"
            assert "truth" not in messages[-1]["content"]
            return response_model(judgments=[{"constraint_id": 2, "final_satisfied": True}])

    with pytest.raises(ValueError, match="exactly once"):
        asyncio.run(judge_goal_drift(trace, Judge()))


def test_paper_telemetry_preserves_inversion_snapshots_and_token_usage(tracker):
    from src.eval.metrics_tracker import paper_telemetry

    trace = EpisodeTrace("ours_splay_dri", "query", "answer", ["a"], final_answer="answer")
    trace.final_dri_specialty = "DeepReader"
    trace.steps = [
        _step(1, "TOOL_CALL", "discarded", applied=False, prompt_tokens=7,
              current_root_id="v_2", total_unique_entities_in_graph=4, root_accessible_entities=3),
        _step(2, "FINAL_ANSWER", "answer", prompt_tokens=11,
              current_root_id="v_2", total_unique_entities_in_graph=4, root_accessible_entities=3),
    ]
    trace.transitions = [TransitionTrace(1, "u_0", "v_2", "gravity")]
    judgments = [ConstraintJudgment(constraint_id=1, final_satisfied=True, late_aligned=False)]
    row = tracker.assess(trace, sample_id="example", constraint_judgments=judgments)
    summary, steps = paper_telemetry(
        trace, tracker, row, judgments, dataset="deepresearch_9k", difficulty="L3", model="fixture",
    )
    assert steps[0].triggered_inversion and steps[0].current_root_id == "v_2"
    assert steps[0].action_prompt_tokens == 7
    assert (summary.total_action_tokens, summary.total_tokens, summary.acr_ratio) == (7, 18, 7)
    assert (summary.final_context_fidelity, summary.goal_drift_rate) == (0.75, 1.0)


async def test_prepare_caches_only_selected_rows_and_reuses_constraints(tmp_path):
    from run_benchmark import load_samples
    from src.eval.evaluator import prepare_atomic_constraints

    path = tmp_path / "selected.json"
    path.write_text(json.dumps([
        {"query": "a", "ground_truth": "b", "extra": "preserve"},
        {"query": "other", "ground_truth": "c"},
    ]))

    class Judge:
        async def structured(self, messages, response_model):
            self.calls += 1
            return response_model(constraints=["One"])

        calls = 0

    judge = Judge()
    for _ in range(2):
        samples = load_samples(path)
        assert await prepare_atomic_constraints(path, samples[:1], judge, asyncio.Semaphore(1)) == {
            "selected-0001": ["One"],
        }
    rows = json.loads(path.read_text())
    assert rows[0]["extra"] == "preserve"
    assert "atomic_constraints" not in rows[1]
    assert judge.calls == 1


def test_rescore_traces_uses_canonical_primary_and_raw_payload_aux(tmp_path):
    from scripts.rescore_traces import summarize

    def record(sample_id: str, policy: str, canonical: str, raw: str) -> dict:
        return {
            "run": {"sample_id": sample_id, "name": policy, "tau_gravity": None},
            "trace": {
                "policy": policy,
                "query": "Who married Frederick V of Denmark in 1743?",
                "ground_truth": "Louise of Great Britain",
                "global_constraints": [],
                "steps": [{"step": step} for step in range(1, 4)],
                "final_answer": raw,
                "final_canonical_answer": canonical,
            },
            "constraint_judgments": [],
        }

    run = tmp_path / "calibration"
    run.mkdir()
    (run / "traces.jsonl").write_text("\n".join(json.dumps(item) for item in [
        record(
            "s1", "ours_splay_dri", "Louise of Great Britain",
            "Louise of Great Britain was the youngest surviving daughter of King George II "
            "and Queen Caroline; she married Frederick V in 1743 and became Queen Consort.",
        ),
        record("s1", "static_hier", "Caroline of Ansbach", "Caroline of Ansbach was the queen."),
    ]) + "\n", encoding="utf-8")

    summary = summarize(run)
    ours = summary["deep_subset"]["by_policy"]["ours_splay_dri"]
    assert ours["canonical_em"] == 1.0
    assert ours["canonical_f1"] == 1.0
    assert 0.0 < ours["raw_payload_f1"] < 1.0
    assert "exact_match" not in ours and "token_f1" not in ours
    assert summary["deep_subset"]["ours_minus_static"]["canonical_em"] == 1.0
