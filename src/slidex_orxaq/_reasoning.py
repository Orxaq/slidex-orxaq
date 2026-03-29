"""Minimal causal reasoning engine for slidex-orxaq."""
from __future__ import annotations
import itertools
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import networkx as nx
import numpy as np

class NodeType(Enum):
    OBSERVED = "observed"
    LATENT = "latent"
    INTERVENED = "intervened"

class EdgeType(Enum):
    LINEAR = "linear"
    MONOTONIC = "monotonic"
    THRESHOLD = "threshold"
    OPAQUE = "opaque"

@dataclass
class CausalNode:
    name: str
    node_type: NodeType = NodeType.OBSERVED
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

@dataclass
class CausalEdge:
    source: str
    target: str
    edge_type: EdgeType = EdgeType.OPAQUE
    confidence: float = 1.0

class WorldDAG:
    def __init__(self) -> None:
        self._graph = nx.DiGraph()
        self._nodes: dict[str, CausalNode] = {}
        self._edges: dict[tuple[str, str], CausalEdge] = {}

    @property
    def nodes(self) -> dict[str, CausalNode]:
        return dict(self._nodes)

    @property
    def edges(self) -> dict[tuple[str, str], CausalEdge]:
        return dict(self._edges)

    def add_node(self, node: CausalNode) -> None:
        self._nodes[node.name] = node
        self._graph.add_node(node.name)

    def add_edge(self, edge: CausalEdge) -> None:
        if edge.source == edge.target:
            raise ValueError(f"Cannot add self-loop on '{edge.source}'")
        if nx.has_path(self._graph, edge.target, edge.source):
            raise ValueError(f"Adding edge {edge.source} -> {edge.target} would create a cycle")
        self._edges[(edge.source, edge.target)] = edge
        self._graph.add_edge(edge.source, edge.target)

    def get_node(self, name: str) -> CausalNode:
        return self._nodes[name]

    def topological_sort(self) -> list[str]:
        return list(nx.topological_sort(self._graph))

    def ancestors(self, node: str) -> set[str]:
        return nx.ancestors(self._graph, node)

    def descendants(self, node: str) -> set[str]:
        return nx.descendants(self._graph, node)

    def d_separated(self, x: set[str], y: set[str], z: set[str] | None = None) -> bool:
        if x & y:
            return False
        z = z or set()
        reachable = self._bayes_ball(x, z)
        return not bool(reachable & y)

    def _bayes_ball(self, sources: set[str], observed: set[str]) -> set[str]:
        visited_up: set[str] = set()
        visited_down: set[str] = set()
        reachable: set[str] = set()
        queue: deque[tuple[str, str]] = deque()
        for s in sources:
            queue.append((s, "up"))
        while queue:
            node, direction = queue.popleft()
            if direction == "up" and node not in visited_up:
                visited_up.add(node)
                reachable.add(node)
                if node not in observed:
                    for child in self._graph.successors(node):
                        queue.append((child, "down"))
                    for parent in self._graph.predecessors(node):
                        queue.append((parent, "up"))
            elif direction == "down" and node not in visited_down:
                visited_down.add(node)
                reachable.add(node)
                if node not in observed:
                    for child in self._graph.successors(node):
                        queue.append((child, "down"))
                if node in observed:
                    for parent in self._graph.predecessors(node):
                        queue.append((parent, "up"))
        return reachable

    def valid_adjustment_sets(self, treatment: str, outcome: str) -> list[set[str]]:
        descendants_of_treatment = self.descendants(treatment)
        candidates = {
            n for n in self._nodes
            if n != treatment and n != outcome
            and n not in descendants_of_treatment
            and self._nodes[n].node_type != NodeType.LATENT
        }
        valid: list[set[str]] = []
        for size in range(len(candidates) + 1):
            for subset in itertools.combinations(candidates, size):
                z = set(subset)
                dag_without = self._graph.copy()
                dag_without.remove_edges_from(list(self._graph.out_edges(treatment)))
                blocked = True
                for path in nx.all_simple_paths(dag_without.to_undirected(), treatment, outcome):
                    path_nodes = set(path) - {treatment, outcome}
                    if not (path_nodes & z):
                        blocked = False
                        break
                if blocked:
                    valid.append(z)
            if valid:
                break
        return valid

class DoCalculusEngine:
    def __init__(self, dag: WorldDAG) -> None:
        self.dag = dag

    def identify(self, treatment: str, outcome: str) -> str | None:
        adj_sets = self.dag.valid_adjustment_sets(treatment, outcome)
        observed_sets = [
            s for s in adj_sets
            if all(self.dag.get_node(n).node_type != NodeType.LATENT for n in s)
        ]
        if observed_sets:
            z = observed_sets[0]
            if z:
                z_str = ", ".join(sorted(z))
                return f"sum_({z_str}) P({outcome}|{treatment},{z_str})P({z_str})"
            return f"P({outcome}|{treatment})"
        mediator = self._find_frontdoor_mediator(treatment, outcome)
        if mediator:
            return (
                f"sum_({mediator}) P({mediator}|{treatment}) "
                f"sum_({treatment}) P({outcome}|{mediator},{treatment})P({treatment})"
            )
        return None

    def compute_ate(self, treatment: str, outcome: str, data: dict[str, np.ndarray]) -> float | None:
        adj_sets = self.dag.valid_adjustment_sets(treatment, outcome)
        observed_sets = [
            s for s in adj_sets
            if all(self.dag.get_node(n).node_type != NodeType.LATENT for n in s)
        ]
        if not observed_sets:
            return None
        z_set = observed_sets[0]
        x = data[treatment]
        y = data[outcome]
        n = len(x)
        design = np.column_stack([np.ones(n), x] + [data[z] for z in sorted(z_set)])
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(coeffs[1])

    def _find_frontdoor_mediator(self, treatment: str, outcome: str) -> str | None:
        for node in self.dag.nodes:
            if node == treatment or node == outcome:
                continue
            if node not in self.dag.descendants(treatment):
                continue
            if outcome not in self.dag.descendants(node):
                continue
            if self.dag.d_separated({treatment}, {node}):
                continue
            if not self.dag.d_separated({node}, {outcome}, {treatment}):
                continue
            return node
        return None
