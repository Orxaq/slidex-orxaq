# slidex-orxaq

Causal reasoning plugin for [slidex](https://github.com/Orxaq/slidex) dashboards.

Transforms "what happened" dashboards into "why it happened" dashboards by suggesting
causally meaningful filters using causal graph analysis.

## Install

```bash
pip install slidex-orxaq
```

## Quick Start

```python
from slidex import ingest
from slidex_orxaq import OrxaqEngine, CausalSpec

spec = CausalSpec(
    nodes=["region", "marketing_spend", "pricing_model", "churn_rate"],
    edges=[
        ("marketing_spend", "churn_rate"),
        ("pricing_model", "churn_rate"),
        ("region", "marketing_spend"),
    ],
)

engine = OrxaqEngine(causal_spec=spec)
deck = ingest("quarterly_review.pptx")

suggestions = engine.suggest_filters(
    specs=[c.spec for c in deck.charts],
    data=[row for c in deck.charts for row in c.data_values],
)

for s in suggestions:
    print(f"Filter {s.dimension} to {s.values}: {s.rationale}")
```

## Auto-Discovery

When installed, slidex automatically discovers this plugin:

```python
from slidex import discover_engines

engines = discover_engines()  # includes OrxaqEngine if installed
```
