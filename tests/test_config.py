"""Tests for CausalSpec configuration."""
from __future__ import annotations
import pytest
from slidex_orxaq._reasoning import WorldDAG
from slidex_orxaq.config import CausalSpec


class TestCausalSpec:
    def test_create(self):
        spec = CausalSpec(nodes=["A", "B", "C"], edges=[("A", "B"), ("B", "C")])
        assert spec.nodes == ["A", "B", "C"]
        assert spec.edges == [("A", "B"), ("B", "C")]

    def test_to_dag(self):
        spec = CausalSpec(nodes=["X", "Y", "Z"], edges=[("X", "Y"), ("Z", "X"), ("Z", "Y")])
        dag = spec.to_dag()
        assert isinstance(dag, WorldDAG)
        assert "X" in dag.nodes
        assert ("X", "Y") in dag.edges

    def test_rejects_cycle(self):
        with pytest.raises(ValueError, match="cycle"):
            CausalSpec(nodes=["A", "B"], edges=[("A", "B"), ("B", "A")])

    def test_rejects_unknown_node_in_edge(self):
        with pytest.raises(ValueError, match="Unknown node"):
            CausalSpec(nodes=["A", "B"], edges=[("A", "C")])

    def test_rejects_empty_nodes(self):
        with pytest.raises(ValueError):
            CausalSpec(nodes=[], edges=[])

    def test_from_dict(self):
        d = {"nodes": ["A", "B"], "edges": [["A", "B"]]}
        spec = CausalSpec.from_dict(d)
        assert spec.nodes == ["A", "B"]
        assert spec.edges == [("A", "B")]

    def test_to_dict(self):
        spec = CausalSpec(nodes=["A", "B"], edges=[("A", "B")])
        d = spec.to_dict()
        assert d["nodes"] == ["A", "B"]
        assert d["edges"] == [("A", "B")]

    def test_dag_has_correct_structure(self):
        spec = CausalSpec(nodes=["region", "spend", "churn"], edges=[("region", "spend"), ("spend", "churn")])
        dag = spec.to_dag()
        assert dag.ancestors("churn") == {"region", "spend"}
        assert dag.descendants("region") == {"spend", "churn"}
