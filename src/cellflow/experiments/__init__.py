"""Configurable comparisons of flow-matching variants on low-dimensional views of a single-cell time course.

A comparison trains one model per variant (Riemannian or Euclidean flow matching × biharmonic,
Euclidean or no OT coupling) from the cells of a source time point to those of a target time
point, in every configured view, and evaluates the models on held-out cells. It is driven by a YAML
configuration (:func:`load_config`), run with :func:`run_scenario_comparison` (or
``scripts/run_scenario_comparison.py``), and its results are read back with :func:`load_results`
and drawn with :mod:`cellflow.plotting`.
"""

from cellflow.experiments._config import (
    COUPLINGS,
    FLOWS,
    DataConfig,
    EvaluationConfig,
    FMConfig,
    GraphConfig,
    KernelConfig,
    KernelSelectionConfig,
    OTConfig,
    OutputConfig,
    RFMConfig,
    ScenarioConfig,
    SplitConfig,
    TrainingConfig,
    VariantConfig,
    ViewConfig,
    apply_overrides,
    config_from_dict,
    config_to_dict,
    load_config,
)
from cellflow.experiments._data import ScenarioData, View, load_scenario_data
from cellflow.experiments._pipeline import run_scenario_comparison
from cellflow.experiments._results import ScenarioResults, ViewResults, load_results, merge_results
from cellflow.experiments._variants import build_variant, load_params

__all__ = [
    "COUPLINGS",
    "FLOWS",
    "DataConfig",
    "EvaluationConfig",
    "FMConfig",
    "GraphConfig",
    "KernelConfig",
    "KernelSelectionConfig",
    "OTConfig",
    "OutputConfig",
    "RFMConfig",
    "ScenarioConfig",
    "ScenarioData",
    "ScenarioResults",
    "SplitConfig",
    "TrainingConfig",
    "VariantConfig",
    "View",
    "ViewConfig",
    "ViewResults",
    "apply_overrides",
    "build_variant",
    "config_from_dict",
    "config_to_dict",
    "load_config",
    "load_params",
    "load_results",
    "load_scenario_data",
    "merge_results",
    "run_scenario_comparison",
]
