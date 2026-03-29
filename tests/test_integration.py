"""End-to-end integration test with slidex."""

from __future__ import annotations

from typing import Any

import pytest

from slidex.ir import Deck, SlideChart
from slidex.plugins import AnalysisEngine, FilterSuggestion

from slidex_orxaq import OrxaqEngine, CausalSpec, create_engine


class TestCreateEngineFactory:
    def test_create_engine_returns_analysis_engine(self):
        engine = create_engine()
        assert isinstance(engine, AnalysisEngine)


class TestEndToEnd:
    def test_full_pipeline(self):
        spec = CausalSpec(
            nodes=["quarter", "marketing", "revenue"],
            edges=[("quarter", "marketing"), ("marketing", "revenue")],
        )
        engine = OrxaqEngine(causal_spec=spec)

        data = [
            {"quarter": "Q1", "marketing": 100, "revenue": 500},
            {"quarter": "Q2", "marketing": 200, "revenue": 800},
            {"quarter": "Q3", "marketing": 150, "revenue": 650},
        ]
        specs = [
            {
                "mark": "bar",
                "encoding": {
                    "x": {"field": "quarter", "type": "nominal"},
                    "y": {"field": "revenue", "type": "quantitative"},
                },
            }
        ]

        suggestions = engine.suggest_filters(specs, data)
        assert len(suggestions) > 0

        data_dims = {"quarter", "marketing", "revenue"}
        for s in suggestions:
            assert s.dimension in data_dims
            assert "causal_path" in s.metadata
            assert len(s.rationale) > 0

    def test_with_slidex_deck(self):
        chart = SlideChart(spec={
            "mark": "bar",
            "data": {"values": [
                {"region": "EMEA", "spend": 100, "churn": 5},
                {"region": "APAC", "spend": 200, "churn": 3},
            ]},
            "encoding": {
                "x": {"field": "region", "type": "nominal"},
                "y": {"field": "churn", "type": "quantitative"},
            },
            "x-slide-title": "Churn by Region",
        })
        deck = Deck(name="test", charts=[chart])

        spec = CausalSpec(
            nodes=["region", "spend", "churn"],
            edges=[("region", "spend"), ("spend", "churn")],
        )
        engine = OrxaqEngine(causal_spec=spec)

        all_data = [row for c in deck.charts for row in c.data_values]
        all_specs = [c.spec for c in deck.charts]

        suggestions = engine.suggest_filters(all_specs, all_data)
        assert isinstance(suggestions, list)
