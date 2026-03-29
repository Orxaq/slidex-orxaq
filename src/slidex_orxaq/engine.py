"""OrxaqEngine — causal reasoning plugin for slidex dashboards."""
from __future__ import annotations
from typing import Any
from speqr import CaseRole, GuaranteeLevel, contract
from slidex.plugins import FilterSuggestion
from slidex_orxaq._reasoning import DoCalculusEngine, WorldDAG
from slidex_orxaq.config import CausalSpec

class OrxaqEngine:
    def __init__(self, causal_spec: CausalSpec) -> None:
        self._spec = causal_spec
        self._dag = causal_spec.to_dag()
        self._engine = DoCalculusEngine(self._dag)

    @contract(
        name="suggest_causal_filters",
        agent="orxaq_engine",
        patient="dashboard_data",
        instrument="causal_dag",
        result="filter_suggestions",
        source="vegalite_specs",
        destination="dashboard_filters",
        experiencer="analyst",
        pre=["data is a list of dicts with consistent keys",
             "causal spec nodes reference dimensions present in data"],
        post=["all suggestions reference dimensions present in data",
              "all suggestions have causal_path in metadata"],
        guarantee_target=GuaranteeLevel.TESTED,
    )
    def suggest_filters(
        self, specs: list[dict[str, Any]], data: list[dict[str, Any]],
    ) -> list[FilterSuggestion]:
        if not data:
            return []
        data_dims = {k for row in data for k in row}
        dag_dims = set(self._spec.nodes)
        available_dims = data_dims & dag_dims
        if len(available_dims) < 2:
            return []
        suggestions: list[FilterSuggestion] = []
        for treatment in sorted(available_dims):
            for outcome in sorted(available_dims):
                if treatment == outcome:
                    continue
                if outcome not in self._dag.descendants(treatment):
                    continue
                estimand = self._engine.identify(treatment, outcome)
                if estimand is None:
                    continue
                adj_sets = self._dag.valid_adjustment_sets(treatment, outcome)
                confounders = adj_sets[0] if adj_sets else set()
                values = sorted({row[treatment] for row in data if treatment in row})
                if not values:
                    continue
                causal_path = _find_directed_path(self._dag, treatment, outcome)
                rationale = _build_rationale(treatment, outcome, confounders, causal_path)
                suggestions.append(FilterSuggestion(
                    dimension=treatment,
                    values=values,
                    rationale=rationale,
                    metadata={
                        "causal_path": causal_path,
                        "outcome": outcome,
                        "confounders": sorted(confounders),
                        "estimand": estimand,
                    },
                ))
        return suggestions

def _extract_chart_dimensions(specs: list[dict[str, Any]]) -> set[str]:
    dims: set[str] = set()
    for spec in specs:
        encoding = spec.get("encoding", {})
        for channel in encoding.values():
            if isinstance(channel, dict) and "field" in channel:
                dims.add(channel["field"])
    return dims

def _find_directed_path(dag: WorldDAG, source: str, target: str) -> list[str]:
    import networkx as nx
    try:
        path = nx.shortest_path(dag._graph, source, target)
        return list(path)
    except nx.NetworkXNoPath:
        return [source, target]

def _build_rationale(
    treatment: str, outcome: str, confounders: set[str], causal_path: list[str],
) -> str:
    path_str = " -> ".join(causal_path)
    if confounders:
        conf_str = ", ".join(sorted(confounders))
        return (
            f"Filtering by '{treatment}' isolates its causal effect on "
            f"'{outcome}' (path: {path_str}). "
            f"Controlling for {conf_str} removes confounding."
        )
    return (
        f"Filtering by '{treatment}' reveals its direct causal effect on "
        f"'{outcome}' (path: {path_str})."
    )
