"""CausalSpec — user-provided causal graph definition."""
from __future__ import annotations
from typing import Any
from slidex_orxaq._reasoning import CausalEdge, CausalNode, WorldDAG


class CausalSpec:
    """Specification of causal relationships between data dimensions."""

    def __init__(self, nodes: list[str], edges: list[tuple[str, str]]) -> None:
        if not nodes:
            raise ValueError("CausalSpec requires at least one node")
        node_set = set(nodes)
        for source, target in edges:
            if source not in node_set:
                raise ValueError(f"Unknown node in edge: '{source}'")
            if target not in node_set:
                raise ValueError(f"Unknown node in edge: '{target}'")
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.to_dag()  # validate acyclicity

    def to_dag(self) -> WorldDAG:
        dag = WorldDAG()
        for name in self.nodes:
            dag.add_node(CausalNode(name=name))
        for source, target in self.edges:
            dag.add_edge(CausalEdge(source=source, target=target))
        return dag

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CausalSpec:
        edges = [tuple(e) for e in d["edges"]]
        return cls(nodes=d["nodes"], edges=edges)
