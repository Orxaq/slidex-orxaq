"""Shared test fixtures for slidex-orxaq."""

from __future__ import annotations
import pytest
from slidex_orxaq._reasoning import CausalEdge, CausalNode, NodeType, WorldDAG

@pytest.fixture
def simple_dag() -> WorldDAG:
    """A -> B -> C chain."""
    dag = WorldDAG()
    dag.add_node(CausalNode(name="A"))
    dag.add_node(CausalNode(name="B"))
    dag.add_node(CausalNode(name="C"))
    dag.add_edge(CausalEdge(source="A", target="B"))
    dag.add_edge(CausalEdge(source="B", target="C"))
    return dag

@pytest.fixture
def fork_dag() -> WorldDAG:
    """A -> B, A -> C (fork/common cause)."""
    dag = WorldDAG()
    dag.add_node(CausalNode(name="A"))
    dag.add_node(CausalNode(name="B"))
    dag.add_node(CausalNode(name="C"))
    dag.add_edge(CausalEdge(source="A", target="B"))
    dag.add_edge(CausalEdge(source="A", target="C"))
    return dag

@pytest.fixture
def backdoor_dag() -> WorldDAG:
    """X -> Y with confounder Z: Z -> X, Z -> Y."""
    dag = WorldDAG()
    dag.add_node(CausalNode(name="X"))
    dag.add_node(CausalNode(name="Y"))
    dag.add_node(CausalNode(name="Z"))
    dag.add_edge(CausalEdge(source="X", target="Y"))
    dag.add_edge(CausalEdge(source="Z", target="X"))
    dag.add_edge(CausalEdge(source="Z", target="Y"))
    return dag
