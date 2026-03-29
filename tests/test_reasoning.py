"""Tests for the causal reasoning engine."""
from __future__ import annotations
import numpy as np
import pytest
from slidex_orxaq._reasoning import (
    CausalEdge, CausalNode, DoCalculusEngine, EdgeType, NodeType, WorldDAG,
)

class TestCausalNode:
    def test_create_observed(self):
        node = CausalNode(name="X")
        assert node.name == "X"
        assert node.node_type == NodeType.OBSERVED

    def test_create_latent(self):
        node = CausalNode(name="U", node_type=NodeType.LATENT)
        assert node.node_type == NodeType.LATENT

class TestCausalEdge:
    def test_create(self):
        edge = CausalEdge(source="A", target="B")
        assert edge.source == "A"
        assert edge.target == "B"
        assert edge.edge_type == EdgeType.OPAQUE
        assert edge.confidence == 1.0

    def test_create_with_type(self):
        edge = CausalEdge(source="A", target="B", edge_type=EdgeType.LINEAR)
        assert edge.edge_type == EdgeType.LINEAR

class TestWorldDAG:
    def test_add_node(self):
        dag = WorldDAG()
        dag.add_node(CausalNode(name="X"))
        assert "X" in dag.nodes

    def test_add_edge(self):
        dag = WorldDAG()
        dag.add_node(CausalNode(name="A"))
        dag.add_node(CausalNode(name="B"))
        dag.add_edge(CausalEdge(source="A", target="B"))
        assert ("A", "B") in dag.edges

    def test_rejects_cycle(self):
        dag = WorldDAG()
        dag.add_node(CausalNode(name="A"))
        dag.add_node(CausalNode(name="B"))
        dag.add_edge(CausalEdge(source="A", target="B"))
        with pytest.raises(ValueError, match="cycle"):
            dag.add_edge(CausalEdge(source="B", target="A"))

    def test_rejects_self_loop(self):
        dag = WorldDAG()
        dag.add_node(CausalNode(name="A"))
        with pytest.raises(ValueError, match="self-loop"):
            dag.add_edge(CausalEdge(source="A", target="A"))

    def test_topological_sort(self, simple_dag):
        order = simple_dag.topological_sort()
        assert order.index("A") < order.index("B") < order.index("C")

    def test_ancestors(self, simple_dag):
        assert simple_dag.ancestors("C") == {"A", "B"}

    def test_descendants(self, simple_dag):
        assert simple_dag.descendants("A") == {"B", "C"}

class TestDSeparation:
    def test_chain_not_separated(self, simple_dag):
        assert simple_dag.d_separated({"A"}, {"C"}) is False

    def test_chain_separated_by_middle(self, simple_dag):
        assert simple_dag.d_separated({"A"}, {"C"}, {"B"}) is True

    def test_fork_not_separated(self, fork_dag):
        assert fork_dag.d_separated({"B"}, {"C"}) is False

    def test_fork_separated_by_common_cause(self, fork_dag):
        assert fork_dag.d_separated({"B"}, {"C"}, {"A"}) is True

    def test_same_node_trivially_not_separated(self, simple_dag):
        assert simple_dag.d_separated({"A"}, {"A"}) is False

class TestValidAdjustmentSets:
    def test_no_confounding(self, simple_dag):
        sets = simple_dag.valid_adjustment_sets("B", "C")
        assert any(s == set() for s in sets)

    def test_with_confounder(self, backdoor_dag):
        sets = backdoor_dag.valid_adjustment_sets("X", "Y")
        assert any({"Z"} <= s for s in sets) or {"Z"} in sets

class TestDoCalculusEngine:
    def test_identify_direct_effect(self, simple_dag):
        engine = DoCalculusEngine(simple_dag)
        estimand = engine.identify("A", "B")
        assert estimand is not None

    def test_identify_with_confounder(self, backdoor_dag):
        engine = DoCalculusEngine(backdoor_dag)
        estimand = engine.identify("X", "Y")
        assert estimand is not None

    def test_compute_ate(self, backdoor_dag):
        engine = DoCalculusEngine(backdoor_dag)
        rng = np.random.default_rng(42)
        n = 200
        z = rng.normal(0, 1, n)
        x = 0.5 * z + rng.normal(0, 0.1, n)
        y = 2.0 * x + 0.3 * z + rng.normal(0, 0.1, n)
        data = {"X": x, "Y": y, "Z": z}
        ate = engine.compute_ate("X", "Y", data)
        assert ate is not None
        assert abs(ate - 2.0) < 0.5
