import math
import os
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import RLock
from time import perf_counter
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from src.core.gpu_metrics import GPUMetrics
from src.core.node import AgentNode
from src.core.tree_manager import TreeManager
from src.schemas import AgentRole, GoalResidual, SubGoal


@pytest.fixture
def residual():
    return GoalResidual(
        original_query="Find an answer.",
        global_constraints=["Use primary sources."],
        subgoals=[SubGoal(id="sources", description="Find relevant sources.")],
    )


def test_root_inversion_keeps_local_state_and_transfers_residual(residual):
    tree = TreeManager(residual)
    promoted = tree.nodes["v_1"]
    promoted.add_message("assistant", "I found a primary source.")
    promoted.observe("Source document")
    history = promoted.dialogue_history
    observations = promoted.raw_env_observations

    tree.in_place_splay_invert("u_0", "v_1")

    assert tree.root_id == "v_1"
    assert set(tree.G.edges) == {("v_1", "u_0"), ("v_1", "v_2"), ("v_1", "v_3")}
    assert nx.is_arborescence(tree.G)
    assert tree.nodes["u_0"].role == AgentRole.GLOBAL_ALIGNMENT_ORACLE
    assert tree.nodes["u_0"].goal_residual is None
    assert tree.nodes["v_1"] is promoted
    assert promoted.role == AgentRole.DRI
    assert promoted.goal_residual == residual
    assert promoted.goal_residual is not residual
    promoted.goal_residual.subgoals[0].status = "VERIFIED"
    assert residual.subgoals[0].status == "PENDING"
    assert promoted.raw_env_observations is observations
    assert observations == ["Source document"]
    assert promoted.dialogue_history is history
    assert history[0] == {"role": "assistant", "content": "I found a primary source."}
    assert len(history) == 3
    assert history[1]["role"] == "system"
    assert "Do NOT re-run search queries" in history[2]["content"]


def test_nested_inversion_reconnects_grandparent_and_keeps_oracle(residual):
    tree = TreeManager(residual)
    tree.nodes["v_1"].role = AgentRole.DRI
    tree.nodes["v_1"].goal_residual = residual
    tree.nodes["v_3"].role = AgentRole.GLOBAL_ALIGNMENT_ORACLE
    tree.nodes["v_4"] = AgentNode("v_4", "Researcher", AgentRole.IC)
    tree.G.remove_edges_from([("u_0", "v_2"), ("u_0", "v_3")])
    tree.G.add_edges_from([("v_1", "v_2"), ("v_1", "v_3"), ("v_1", "v_4")])

    tree.in_place_splay_invert("v_1", "v_2")

    assert tree.root_id == "u_0"
    assert set(tree.G.edges) == {
        ("u_0", "v_2"),
        ("v_2", "v_1"),
        ("v_2", "v_4"),
        ("v_1", "v_3"),
    }
    assert nx.is_arborescence(tree.G)
    assert tree.parent("v_2") == "u_0"
    assert tree.parent("u_0") is None
    assert set(tree.children("v_2")) == {"v_1", "v_4"}


def test_reverse_rotation_and_invalid_edge(residual):
    tree = TreeManager(residual)
    with pytest.raises(ValueError):
        tree.in_place_splay_invert("v_1", "v_2")
    tree.in_place_splay_invert("u_0", "v_1")
    tree.in_place_splay_invert("v_1", "u_0")

    assert tree.root_id == "u_0"
    assert set(tree.G.edges) == {("u_0", "v_1"), ("u_0", "v_2"), ("u_0", "v_3")}
    assert tree.nodes["u_0"].goal_residual == residual


def test_single_agent_tree(residual):
    tree = TreeManager(residual, single=True)
    assert list(tree.nodes) == ["u_0"]
    assert tree.nodes["u_0"].goal_residual is residual
    assert nx.is_arborescence(tree.G)


@pytest.fixture
def metrics():
    class Embedder:
        def encode(self, texts, *, normalize_embeddings):
            assert normalize_embeddings
            return np.asarray(
                [[-1.0, 0.0] if text == "unrelated" else [1.0, 0.0] for text in texts]
            )

    class NER:
        def __init__(self):
            self.calls = []

        def pipe(self, texts, *, batch_size):
            self.calls.append((list(texts), batch_size))
            entities = {
                "2": ("Acme", "ORG"),
                "3": ("Paris", "GPE"),
                "4": ("42", "CARDINAL"),
            }
            for text in texts:
                yield SimpleNamespace(
                    ents=[
                        SimpleNamespace(text=entities[token][0], label_=entities[token][1])
                        for token in text.split()
                        if token in entities
                    ]
                )

    engine = GPUMetrics.__new__(GPUMetrics)
    engine.tokenizer = SimpleNamespace(encode_ordinary=lambda text: list(map(int, text.split())))
    engine.embedder = Embedder()
    engine.nlp = NER()
    engine._gpu_id = None
    engine._lock = RLock()
    engine._cache_features()
    return engine


def test_zero_gain_relay_confidence_similarity_and_fallback(metrics):
    assert metrics.calc_zero_gain_relay("report", "command", [-0.2, -0.6]) == pytest.approx(
        math.exp(-0.4)
    )
    assert metrics.calc_zero_gain_relay("report", "command", []) == pytest.approx(0.5)
    assert metrics.calc_zero_gain_relay("report", "unrelated", [-0.2]) == 0.0


def test_context_gravity_uses_unique_tokens_full_parent_length_and_named_entities(metrics):
    parent = ["1 1 2"]
    assert metrics.calc_context_gravity_shift(["1 2"], parent) == 0.0
    assert metrics.calc_context_gravity_shift([], []) == 0.0
    # Tokens 3 and 4 are novel, but only Paris is an allowed new entity.
    assert metrics.calc_context_gravity_shift(["1 2 3 3 4"], parent) == pytest.approx(
        math.log2(1 + 2 / 103) * (1 + 1) / (1 + 1)
    )
    assert metrics.calc_context_gravity_shift(["3"], []) == pytest.approx(
        math.log2(1 + 1 / 100) * 2
    )


def test_context_gravity_batches_misses_and_reuses_observations(metrics):
    metrics.calc_context_gravity_shift(["3"], ["2"])
    metrics.calc_context_gravity_shift(["3"], ["4"])

    assert metrics.nlp.calls == [(["3", "2"], 2), (["4"], 2)]


@pytest.mark.skipif(os.environ.get("RUN_DRI_GPU_TEST") != "1", reason="requires CUDA and both models")
def test_real_gpu_metrics_and_latency():
    metrics = GPUMetrics()
    assert metrics.embedder.device.type == "cuda"
    assert metrics.nlp.get_pipe("ner").model.ops.device_type == "gpu"

    def calculate(index: int) -> tuple[float, float, float, float]:
        child = f"Barack Obama spoke at the United Nations in New York. Archive item {index}."
        parent = f"A speaker addressed an assembly. Archive item {index}."
        started = perf_counter()
        relay = metrics.calc_zero_gain_relay(child, parent, [-0.2])
        relay_finished = perf_counter()
        gravity = metrics.calc_context_gravity_shift([child], [parent])
        finished = perf_counter()
        assert 0 < relay <= math.exp(-0.2)
        assert gravity > 0
        return relay, gravity, (relay_finished - started) * 1000, (finished - relay_finished) * 1000

    with ThreadPoolExecutor(max_workers=1) as worker:
        # Prime CUDA resources with a separate input before timing cache misses.
        worker.submit(calculate, -1).result()
        uncached = list(worker.map(calculate, range(12)))
        cached = list(worker.map(calculate, range(12)))

    assert [sample[:2] for sample in cached] == [sample[:2] for sample in uncached]
    for label, samples in [("uncached", uncached), ("cached", cached)]:
        print(
            f"{label} median ms, relay={median(row[2] for row in samples):.3f}, "
            f"gravity={median(row[3] for row in samples):.3f}"
        )
