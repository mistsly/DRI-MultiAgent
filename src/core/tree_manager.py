import networkx as nx

from src.core.node import AgentNode
from src.schemas import AgentRole, GoalResidual


class TreeManager:
    """Store local agent state independently from the directed hierarchy."""

    def __init__(
        self, goal_residual: GoalResidual | None = None, *, single: bool = False
    ) -> None:
        self.root_id = "u_0"
        self.G = nx.DiGraph()
        self.nodes = {
            "u_0": AgentNode("u_0", "Generalist", AgentRole.DRI, goal_residual)
        }
        if not single:
            for node_id, specialty in (
                ("v_1", "BroadExplorer (multi-angle query rewriting and candidate entity discovery)"),
                ("v_2", "DeepReader (long webpage reading, in-page link following, raw context retention)"),
                ("v_3", "CrossVerifier (independent claim and constraint cross-checking)"),
            ):
                self.nodes[node_id] = AgentNode(node_id, specialty, AgentRole.IC)
        self.G.add_nodes_from(self.nodes)
        self.G.add_edges_from(
            (self.root_id, node_id) for node_id in self.nodes if node_id != self.root_id
        )

    def is_initial_generalist(self, node_id: str, *, has_handoff: bool) -> bool:
        return not has_handoff and node_id == self.root_id == "u_0" and self.G.out_degree(node_id) > 0

    def parent(self, node_id: str) -> str | None:
        return next(self.G.predecessors(node_id), None)

    def children(self, node_id: str) -> list[str]:
        return list(self.G.successors(node_id))

    def in_place_splay_invert(
        self, u_id: str, v_id: str, *,
        executed_queries: list[str] | None = None,
        verified_clues: list[str] | None = None,
        promotion_prompt: str = "",
    ) -> None:
        """Reverse one parent-child edge and transfer task ownership.

        The edge rotation touches a fixed number of edges. Moving IC siblings
        scales with the old parent's degree, and copying the residual scales
        with its size. Local dialogue and evidence are kept in place.
        """
        if not self.G.has_edge(u_id, v_id):
            raise ValueError(f"{v_id!r} must be a direct child of {u_id!r}")

        parent = self.nodes[u_id]
        child = self.nodes[v_id]
        if parent.role != AgentRole.DRI:
            raise ValueError(f"{u_id!r} must be a DRI")
        if child.role == AgentRole.DRI:
            raise ValueError(f"{v_id!r} already owns a task")

        grandparent_id = self.parent(u_id)
        siblings = [
            sibling_id
            for sibling_id in self.G.successors(u_id)
            if sibling_id != v_id and self.nodes[sibling_id].role == AgentRole.IC
        ]
        residual = parent.goal_residual
        transferred = residual.model_copy(deep=True) if residual is not None else None
        if transferred is not None:
            queries = list(dict.fromkeys(executed_queries or []))
            transferred.verified_clues = [
                *transferred.verified_clues,
                *[f"Executed search query (previous DRI): {query}" for query in queries],
                *[
                    f"Key observation (previous DRI): {clue}"
                    for clue in list(verified_clues or [])[:3]
                ],
            ]
            transferred.visited_dead_ends = [
                *transferred.visited_dead_ends,
                *[f"Do NOT re-run search query: {query}" for query in queries],
            ]

        self.G.remove_edge(u_id, v_id)
        self.G.add_edge(v_id, u_id)
        if grandparent_id is None:
            self.root_id = v_id
        else:
            self.G.remove_edge(grandparent_id, u_id)
            self.G.add_edge(grandparent_id, v_id)
        for sibling_id in siblings:
            self.G.remove_edge(u_id, sibling_id)
            self.G.add_edge(v_id, sibling_id)

        parent.role = AgentRole.GLOBAL_ALIGNMENT_ORACLE
        child.role = AgentRole.DRI
        child.goal_residual = transferred
        parent.goal_residual = None
        child.add_message("system", f"You are now the DRI. {u_id} is your alignment oracle.")
        rendered_queries = ", ".join(dict.fromkeys(executed_queries or [])) or "none"
        child.add_message(
            "system",
            f"Do NOT re-run search queries already executed by previous DRI: {rendered_queries}. "
            "Build directly upon your local webpage observations and the inherited GoalResidual. "
            "CRITICAL: Do NOT blindly discard candidate entities already found by u_0 in early "
            "hops. Use your local deep webpage context to VERIFY and narrow down the exact "
            "target entity requested by the original query."
            + (f" {promotion_prompt}" if promotion_prompt else ""),
        )


class ThreeTierTree(TreeManager):
    """The v7 organization, with node identity and observations stable across promotion."""

    workers = {
        "w_1": ("BroadSearcher", "search_web"),
        "w_2": ("DeepReader", "read_webpage"),
        "w_3": ("VerifierSearcher", "search_web"),
        "w_4": ("VerifierReader", "read_webpage"),
    }

    def __init__(self, goal_residual: GoalResidual | None = None, *, depth: int = 2) -> None:
        if depth not in {1, 2, 3, 4}:
            raise ValueError("V7 tree depth must be between 1 and 4")
        self.root_id = "u_0"
        self.nodes = {
            "u_0": AgentNode("u_0", "Executive_DRI", AgentRole.DRI, goal_residual),
        }
        if depth == 1:
            edges = [("u_0", worker) for worker in self.workers]
        elif depth == 2:
            self.nodes["m_1"] = AgentNode("m_1", "Exploration_Lead", AgentRole.IC)
            self.nodes["m_2"] = AgentNode("m_2", "Verification_Lead", AgentRole.IC)
            edges = [("u_0", "m_1"), ("u_0", "m_2"), ("m_1", "w_1"), ("m_1", "w_2"),
                     ("m_2", "w_3"), ("m_2", "w_4")]
        else:
            edges = [("u_0", "d_1"), ("u_0", "d_2")]
            for index, name in enumerate(("Exploration_Director", "Verification_Director"), 1):
                node = f"d_{index}"
                self.nodes[node] = AgentNode(node, name, AgentRole.IC)
            for index, worker in enumerate(self.workers, 1):
                node = f"m_{index}"
                self.nodes[node] = AgentNode(node, f"{self.workers[worker][0]}_Lead", AgentRole.IC)
                parent = f"d_{(index + 1) // 2}"
                if depth == 4:
                    supervisor = f"s_{index}"
                    self.nodes[supervisor] = AgentNode(
                        supervisor, f"{self.workers[worker][0]}_Supervisor", AgentRole.IC,
                    )
                    edges.append((parent, supervisor))
                    parent = supervisor
                edges.extend(((parent, node), (node, worker)))
        self.nodes.update({key: AgentNode(key, specialty, AgentRole.IC)
                           for key, (specialty, _) in self.workers.items()})
        self.G = nx.DiGraph(edges)

    def decision_depth(self, node_id: str) -> int:
        return nx.shortest_path_length(self.G, self.root_id, node_id)

    def in_place_splay_invert(self, target_leaf_id: str) -> None:
        if target_leaf_id not in self.workers or self.nodes[target_leaf_id].role != AgentRole.IC:
            raise ValueError("Promotion requires an active worker")
        old = self.nodes[self.root_id]
        new = self.nodes[target_leaf_id]
        new.goal_residual, old.goal_residual = old.goal_residual, None
        old.role = AgentRole.GLOBAL_ALIGNMENT_ORACLE
        new.role = AgentRole.DRI
        self.root_id = target_leaf_id
        self.G.remove_edges_from(list(self.G.edges))
        self.G.add_edges_from((self.root_id, key) for key in self.nodes if key != self.root_id)
