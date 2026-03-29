"""Tests for OrxaqEngine — the slidex AnalysisEngine implementation."""
from __future__ import annotations
from typing import Any
import pytest
from slidex.plugins import AnalysisEngine, FilterSuggestion
from slidex_orxaq.config import CausalSpec
from slidex_orxaq.engine import OrxaqEngine

@pytest.fixture
def pricing_spec() -> CausalSpec:
    return CausalSpec(
        nodes=["region", "marketing_spend", "pricing_model", "churn_rate"],
        edges=[
            ("region", "marketing_spend"),
            ("marketing_spend", "churn_rate"),
            ("pricing_model", "churn_rate"),
        ],
    )

@pytest.fixture
def pricing_data() -> list[dict[str, Any]]:
    return [
        {"region": "EMEA", "marketing_spend": 100, "pricing_model": "A", "churn_rate": 5},
        {"region": "EMEA", "marketing_spend": 100, "pricing_model": "B", "churn_rate": 8},
        {"region": "APAC", "marketing_spend": 200, "pricing_model": "A", "churn_rate": 3},
        {"region": "APAC", "marketing_spend": 200, "pricing_model": "B", "churn_rate": 6},
        {"region": "AMER", "marketing_spend": 150, "pricing_model": "A", "churn_rate": 4},
        {"region": "AMER", "marketing_spend": 150, "pricing_model": "B", "churn_rate": 7},
    ]

@pytest.fixture
def pricing_specs() -> list[dict[str, Any]]:
    return [{
        "mark": "bar",
        "encoding": {
            "x": {"field": "region", "type": "nominal"},
            "y": {"field": "churn_rate", "type": "quantitative"},
        },
    }]

class TestOrxaqEngineProtocol:
    def test_satisfies_analysis_engine(self, pricing_spec):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        assert isinstance(engine, AnalysisEngine)

    def test_has_suggest_filters(self, pricing_spec):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        assert callable(engine.suggest_filters)

class TestSuggestFilters:
    def test_returns_list(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        assert isinstance(result, list)

    def test_all_suggestions_are_filter_suggestions(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        for s in result:
            assert isinstance(s, FilterSuggestion)

    def test_suggestions_reference_real_dimensions(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        data_dims = {k for row in pricing_data for k in row}
        for s in result:
            assert s.dimension in data_dims

    def test_suggestions_have_causal_path(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        for s in result:
            assert "causal_path" in s.metadata

    def test_suggestions_have_rationale(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        for s in result:
            assert len(s.rationale) > 0

    def test_suggestions_have_values(self, pricing_spec, pricing_specs, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, pricing_data)
        for s in result:
            assert len(s.values) > 0

class TestSuggestFiltersEdgeCases:
    def test_empty_data(self, pricing_spec, pricing_specs):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters(pricing_specs, [])
        assert result == []

    def test_empty_specs(self, pricing_spec, pricing_data):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        result = engine.suggest_filters([], pricing_data)
        assert isinstance(result, list)

    def test_data_missing_dag_dimensions(self, pricing_spec):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        data = [{"other_field": 1, "region": "EMEA", "churn_rate": 5}]
        specs = [{"mark": "bar", "encoding": {"x": {"field": "region"}}}]
        result = engine.suggest_filters(specs, data)
        assert isinstance(result, list)

class TestSpeqrContract:
    def test_suggest_filters_has_speqr_contract(self, pricing_spec):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        assert hasattr(engine.suggest_filters, "__speqr_contract__")

    def test_contract_has_seven_roles(self, pricing_spec):
        engine = OrxaqEngine(causal_spec=pricing_spec)
        contract = engine.suggest_filters.__speqr_contract__
        assert len(contract.roles) == 7
