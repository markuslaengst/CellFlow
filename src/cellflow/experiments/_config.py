"""Configuration of a flow-matching variant comparison on low-dimensional views of a single-cell time course.

A configuration is a YAML file with the sections below; :func:`load_config` reads it, applies
command-line overrides and checks it. Every section except ``name``, ``data`` and ``variants`` has
defaults, so a configuration only needs to state what differs from them.

``data``
    The AnnData, its time and group columns, preprocessing, the split, and the views (coordinates) to compare in.
``graph``
    The training cells the kernel graph is built on, and the kernel (profile, bandwidth, spectral modes);
    ``density_k``, ``delta`` and ``sigma`` can be chosen per view (``auto``).
``model`` / ``training``
    Keyword arguments of :meth:`cellflow.model.CellFlow.prepare_model` for the velocity field, and
    the optimizer, iterations, batch size and seed.
``ot`` / ``rfm`` / ``fm``
    The entropic OT coupling, the Riemannian interpolation of ``solver="otrfm"`` and the probability
    path of ``solver="otfm"``.
``variants``
    The models to train: a flow (``rfm`` or ``fm``) and a coupling (``biharmonic``, ``euclidean`` or
    ``independent``) each, optionally with their own ``ot``/``rfm``/``fm`` settings.
``evaluation`` / ``output``
    ODE settings, the sample sizes and seeds of the diagnostics, and where the results are written.
"""

import copy
import dataclasses
import os
import re
import typing
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any

from cellflow.preprocessing._cknn_selection import DEFAULT_DENSITY_K_CANDIDATES
from cellflow.preprocessing._kernels import KERNEL_PROFILE_NAMES

__all__ = [
    "COUPLINGS",
    "FLOWS",
    "VIEW_KINDS",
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
    "SplitConfig",
    "TrainingConfig",
    "VariantConfig",
    "ViewConfig",
    "config_from_dict",
    "config_to_dict",
    "load_config",
    "read_config_dict",
]

FLOWS = ("rfm", "fm")
"""``rfm``: Riemannian flow matching (``solver="otrfm"``); ``fm``: Euclidean flow matching (``solver="otfm"``)."""

COUPLINGS = ("biharmonic", "euclidean", "independent")
"""Entropic OT in the Nyström (biharmonic) embedding, entropic OT on the coordinates, or no OT."""

VIEW_KINDS = ("genes", "pca", "obsm")


# Data --------------------------------------------------------------------------------------------
@dataclass
class SplitConfig:
    """Train/validation/test split within every time point; cells of one group stay in one split."""

    fractions: dict[str, float] = field(default_factory=lambda: {"train": 0.7, "val": 0.1, "test": 0.2})
    seed: int = 0


@dataclass
class ViewConfig:
    """One view: the coordinates in which the graph is built and the flows are trained.

    Attributes
    ----------
    name
        Display name, e.g. ``"3 PCs"``.
    kind
        ``"genes"``: expression of genes (after the preprocessing in ``data``);
        ``"pca"``: columns of the PCA scores in ``data.pca``;
        ``"obsm"``: columns of ``adata.obsm[key]``.
    features
        ``var_names`` or gene symbols (``genes``), or 0-based columns (``pca``, ``obsm``).
        Alternative to ``scenario``.
    scenario
        Path into the scenarios JSON (``data.scenarios``), e.g. ``"genes/3"`` (an entry with
        ``var_names`` and ``symbols``) or ``"pca/time_selected/3"`` (an entry with ``pcs`` and ``labels``).
    key
        ``adata.obsm`` key, for ``kind="obsm"``.
    labels
        Axis labels; by default those of the scenario entry, or the feature names.
    clip
        The coordinates are non-negative (e.g. log-expression): RFM interpolation clips to ``x >= 0``
        and the fraction of negative predictions is reported. Leave off for signed coordinates (PCA).
    unit
        Unit of the coordinates, for figure titles.
    """

    name: str
    kind: str = "genes"
    features: list | None = None
    scenario: str | None = None
    key: str | None = None
    labels: list[str] | None = None
    clip: bool = False
    unit: str = ""

    def __post_init__(self):
        if self.kind not in VIEW_KINDS:
            raise ValueError(f"view {self.name!r}: kind must be one of {VIEW_KINDS}, got {self.kind!r}.")
        if (self.features is None) == (self.scenario is None):
            raise ValueError(f"view {self.name!r}: give exactly one of `features` and `scenario`.")
        if self.kind == "obsm" and (self.key is None or self.features is None):
            raise ValueError(f"view {self.name!r}: kind 'obsm' needs `key` and `features`.")


@dataclass
class DataConfig:
    """The time course: an AnnData file, its annotations and preprocessing, the split and the views.

    Relative paths are resolved against the directory of the configuration file.

    Attributes
    ----------
    adata
        ``.h5ad`` file.
    time_key
        Numeric ``obs`` column with the time of every cell.
    group_key
        ``obs`` column of groups that must not be split (e.g. duplicates). If :obj:`None`, every cell is its own group.
    layer
        Layer the gene views are read from; :obj:`None` for ``X``.
    normalize_total, log1p
        ``scanpy.pp.normalize_total(target_sum=normalize_total)`` (skipped if :obj:`None`) and ``log1p``, applied to ``X``.
    scenarios
        Optional JSON file that ``scenario`` entries of the views refer to.
    pca
        Optional ``.npz`` with ``scores`` (cells × components) and ``obs_names`` (checked against the AnnData).
    source_time, target_time
        The flows transport the cells at ``source_time`` (model time 0) to those at ``target_time`` (model time 1).
    split
        See :class:`SplitConfig`.
    views
        See :class:`ViewConfig`.
    """

    adata: str
    views: list[ViewConfig]
    time_key: str = "experimental_time"
    group_key: str | None = None
    layer: str | None = None
    normalize_total: float | None = None
    log1p: bool = False
    scenarios: str | None = None
    pca: str | None = None
    source_time: float = 0.0
    target_time: float = 1.0
    split: SplitConfig = field(default_factory=SplitConfig)


# Geometry ----------------------------------------------------------------------------------------
@dataclass
class KernelSelectionConfig:
    """How ``auto`` kernel parameters are chosen per view, see :func:`cellflow.preprocessing.select_cknn_parameters`.

    Attributes
    ----------
    density_k_candidates
        The ``density_k`` values tried; the one whose robustly connected graph has the fewest edges is used.
    subsample_fraction, n_subsamples
        The graph must stay connected on ``n_subsamples`` random subsets of this fraction of the graph points.
    min_link_weight
        Smallest weight of the weakest link that keeps the graph connected (sets ``sigma`` for
        ``fixed_gaussian`` and the margin of ``delta`` for ``polynomial`` and ``bump``).
    margin
        ``delta`` is at least this factor above the largest connectivity threshold.
    seed
        Seed of the subsets.
    """

    density_k_candidates: list[int] = field(default_factory=lambda: list(DEFAULT_DENSITY_K_CANDIDATES))
    subsample_fraction: float = 0.8
    n_subsamples: int = 20
    min_link_weight: float = 0.01
    margin: float = 1.05
    seed: int = 0


@dataclass
class KernelConfig:
    """Kernel graph and spectral (Nyström) geometry, see :func:`cellflow.preprocessing.fit_kernel_nystroem`.

    ``profile`` is one of ``fixed_gaussian`` (one global bandwidth ``sigma``), ``gaussian``
    (variable bandwidth), ``polynomial``, ``bump`` or ``indicator``; all use the CkNN support
    ``||x - y||^2 < delta^2 rho_x rho_y`` with ``rho`` the distance to the ``density_k``-th neighbour.

    ``density_k``, ``delta`` and ``sigma`` may be ``"auto"``: they are then chosen for the graph
    points of every view, as set in ``selection`` (see :class:`KernelSelectionConfig`).
    ``density_k: auto`` needs ``delta: auto``. ``sigma: null`` is the median distance of the points
    to their ``density_k`` nearest neighbours; it only affects ``fixed_gaussian``.
    """

    profile: str = "fixed_gaussian"
    sigma: float | str | None = None
    density_k: int | str = 24
    delta: float | str = 2.0
    n_modes: int = 32
    laplacian_type: str = "unnormalized"
    spectral_weight_type: str = "biharmonic"
    selection: KernelSelectionConfig = field(default_factory=KernelSelectionConfig)

    def __post_init__(self):
        if self.profile not in KERNEL_PROFILE_NAMES:
            raise ValueError(f"kernel profile must be one of {list(KERNEL_PROFILE_NAMES)}, got {self.profile!r}.")
        if self.laplacian_type not in ("unnormalized", "normalized"):
            raise ValueError(f"laplacian_type must be 'unnormalized' or 'normalized', got {self.laplacian_type!r}.")
        for name in ("density_k", "delta", "sigma"):
            value = getattr(self, name)
            if isinstance(value, str) and value != "auto":
                raise ValueError(f"kernel {name} must be a number or 'auto', got {value!r}.")
        if self.density_k == "auto" and self.delta != "auto":
            raise ValueError("kernel density_k: auto needs delta: auto (each density_k is judged at its own delta).")

    @property
    def display_name(self):
        """E.g. ``"fixed Gaussian"``."""
        return KERNEL_PROFILE_NAMES[self.profile]

    @property
    def is_auto(self):
        """Whether any of ``density_k``, ``delta`` and ``sigma`` is chosen per view."""
        return "auto" in (self.density_k, self.delta, self.sigma)


@dataclass
class GraphConfig:
    """The graph points and kernel of every view.

    Attributes
    ----------
    max_cells, seed
        The graph is built on ``max_cells`` training cells drawn over all time points, reduced to distinct points.
    kernel
        See :class:`KernelConfig`.
    on_disconnected
        ``"drop"``: a view whose graph is disconnected is left out of the comparison (with diagnostics);
        ``"error"``: stop.
    sigma_sweep
        For dropped views with the ``fixed_gaussian`` profile: bandwidth factors at which the graph is rebuilt.
    """

    max_cells: int = 4000
    seed: int = 0
    kernel: KernelConfig = field(default_factory=KernelConfig)
    on_disconnected: str = "drop"
    sigma_sweep: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0])

    def __post_init__(self):
        if self.on_disconnected not in ("drop", "error"):
            raise ValueError(f"on_disconnected must be 'drop' or 'error', got {self.on_disconnected!r}.")


# Flows -------------------------------------------------------------------------------------------
@dataclass
class OTConfig:
    """Entropic OT coupling of every training batch, see :func:`cellflow.utils.make_entropic_match_fn`.

    ``cost`` is ``"euclidean"`` (unsquared) or ``"sqeuclidean"``; for the biharmonic coupling it acts
    on the Nyström embedding. ``tau_a``, ``tau_b`` < 1 give unbalanced OT.
    """

    epsilon: float = 0.05
    cost: str = "euclidean"
    scale_cost: Any = "mean"
    tau_a: float = 1.0
    tau_b: float = 1.0
    threshold: float = 1e-5
    max_iterations: int = 5000

    def __post_init__(self):
        if self.cost not in ("euclidean", "sqeuclidean"):
            raise ValueError(f"ot.cost must be 'euclidean' or 'sqeuclidean', got {self.cost!r}.")


@dataclass
class RFMConfig:
    """Riemannian interpolation of ``solver="otrfm"``, see :class:`cellflow.solvers.OTRFlowMatching`.

    The speed cap is ``max_velocity_norm`` if set, else ``velocity_cap_factor`` × the mean distance
    between independent source and target training cells, else none.
    """

    interpolation_steps: int = 32
    velocity_cap_factor: float | None = 10.0
    max_velocity_norm: float | None = None
    project_to_manifold: bool = False
    min_gradient_norm_sq: float = 0.0
    time_epsilon: float = 1e-6
    velocity_scale: str = "current"
    loss_mode: str = "final"
    trajectory_end_time: float | None = None


@dataclass
class FMConfig:
    """Probability path of ``solver="otfm"``: ``{"constant_noise": s}`` or ``{"bridge": s}``; s = 0 is the straight path."""

    probability_path: dict[str, float] = field(default_factory=lambda: {"constant_noise": 0.0})


@dataclass
class VariantConfig:
    """One model of the comparison.

    ``rfm``, ``fm`` and ``ot`` override the global sections of the same name for this variant only,
    e.g. ``rfm: {loss_mode: trajectory}``.
    """

    name: str
    flow: str
    coupling: str
    color: str | None = None
    rfm: dict[str, Any] = field(default_factory=dict)
    fm: dict[str, Any] = field(default_factory=dict)
    ot: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if "/" in self.name:
            raise ValueError(f"variant {self.name!r}: names must not contain '/'.")
        if self.flow not in FLOWS:
            raise ValueError(f"variant {self.name!r}: flow must be one of {FLOWS}, got {self.flow!r}.")
        if self.coupling not in COUPLINGS:
            raise ValueError(f"variant {self.name!r}: coupling must be one of {COUPLINGS}, got {self.coupling!r}.")


@dataclass
class TrainingConfig:
    """Optimizer (any ``optax`` optimizer by name), iterations, batch size, and the model seed.

    ``gradient_accumulation_steps`` > 1 wraps the optimizer in ``optax.MultiSteps``: it then updates
    once per that many iterations, with the mean gradient. CellFlow's default optimizer is
    ``optimizer: adam``, ``learning_rate: 5.0e-5``, ``gradient_accumulation_steps: 20``.
    """

    num_iterations: int = 1000
    batch_size: int = 64
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    gradient_accumulation_steps: int = 1
    seed: int = 2026
    valid_freq: int = 100

    def __post_init__(self):
        if self.gradient_accumulation_steps < 1:
            raise ValueError(f"gradient_accumulation_steps must be at least 1, got {self.gradient_accumulation_steps}.")


# Evaluation and output ---------------------------------------------------------------------------
@dataclass
class EvaluationConfig:
    """ODE settings and the sample sizes and seeds of all diagnostics.

    Attributes
    ----------
    max_ode_steps, rtol, atol
        Adaptive Tsit5 steps per cell (diffrax's default of 4,096 is too few for stiff RFM fields) and tolerances.
    field_points_per_time, field_seed
        Graph points per time point at which the reference and learned fields are evaluated.
    field_times
        Model times of the learned fields.
    reference_final_time, reference_steps
        Euler integration of the exact RFM reference field.
    reference_starts, reference_start_seed
        Number of extra source graph points the reference paths start from (besides ``x0``).
    velocity_cap_pairs, velocity_cap_seed
        Independent source-target pairs for the mean distance behind ``rfm.velocity_cap_factor``.
    path_starts, path_start_seed, path_save_times
        Learned paths from ``x0`` and from this many test source cells, saved at this many times.
    intermediate_times
        Observed times compared with the integrated validation cells; :obj:`None` for all time points
        strictly between the source and the target time.
    wasserstein_max_points
        Subsample size of the exact-assignment W2.
    check_public_predict
        Check that predictions from arbitrary starts agree with ``CellFlow.predict``.
    """

    max_ode_steps: int = 100_000
    rtol: float = 1e-5
    atol: float = 1e-5
    field_points_per_time: int = 50
    field_seed: int = 0
    field_times: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    reference_final_time: float = 0.99
    reference_steps: int = 800
    reference_starts: int = 12
    reference_start_seed: int = 2026
    velocity_cap_pairs: int = 5000
    velocity_cap_seed: int = 0
    path_starts: int = 8
    path_start_seed: int = 2027
    path_save_times: int = 101
    intermediate_times: list[float] | None = None
    wasserstein_max_points: int = 1500
    check_public_predict: bool = True


@dataclass
class OutputConfig:
    """Results directory (relative to the configuration file), whether to overwrite it, and whether to save weights."""

    dir: str = "results"
    overwrite: bool = False
    save_params: bool = True


@dataclass
class ScenarioConfig:
    """A complete comparison: see the module docstring for the sections."""

    name: str
    data: DataConfig
    variants: list[VariantConfig]
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: dict[str, Any] = field(default_factory=dict)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ot: OTConfig = field(default_factory=OTConfig)
    rfm: RFMConfig = field(default_factory=RFMConfig)
    fm: FMConfig = field(default_factory=FMConfig)
    baseline: str | None = None
    baseline_label: str = "baseline"
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self):
        names = [v.name for v in self.variants]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"variants need unique names, got {names}.")
        if self.baseline is None:
            self.baseline = names[-1]
        if self.baseline not in names:
            raise ValueError(f"baseline {self.baseline!r} is not a variant ({names}).")
        views = [v.name for v in self.data.views]
        if not views or len(set(views)) != len(views):
            raise ValueError(f"data.views need unique names, got {views}.")
        for variant in self.variants:
            for section in ("rfm", "fm", "ot"):
                allowed = {f.name for f in dataclasses.fields(getattr(self, section))}
                unknown = set(getattr(variant, section)) - allowed
                if unknown:
                    raise ValueError(f"variant {variant.name!r}: unknown {section} keys {sorted(unknown)}.")

    def variant_settings(self, variant):
        """The ``(rfm, fm, ot)`` settings of ``variant``: the global sections with its overrides."""
        return tuple(dataclasses.replace(getattr(self, s), **getattr(variant, s)) for s in ("rfm", "fm", "ot"))


# Building, overrides and paths -------------------------------------------------------------------
def _build(cls, data, where):
    if not isinstance(data, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(data).__name__}.")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; allowed are {sorted(known)}.")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, spec in known.items():
        if name not in data:
            if spec.default is MISSING and spec.default_factory is MISSING:
                raise ValueError(f"{where}.{name} is required.")
            continue
        kwargs[name] = _convert(hints[name], data[name], f"{where}.{name}")
    return cls(**kwargs)


def _convert(hint, value, where):
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    if typing.get_origin(hint) is list:
        (item,) = typing.get_args(hint)
        if dataclasses.is_dataclass(item):
            if not isinstance(value, list):
                raise TypeError(f"{where}: expected a list, got {type(value).__name__}.")
            return [_build(item, v, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def config_from_dict(data):
    """Build and check a :class:`ScenarioConfig` from a (YAML-like) dictionary."""
    return _build(ScenarioConfig, copy.deepcopy(data), "config")


def config_to_dict(config):
    """The configuration as plain dictionaries and lists, e.g. for YAML."""
    return dataclasses.asdict(config)


def _set_dotted(data, dotted_key, value):
    """``data["a"]["b"][0]["c"] = value`` for ``dotted_key = "a.b.0.c"``; creates missing mappings."""
    *parents, last = dotted_key.split(".")
    node = data
    for part in parents:
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node.setdefault(part, {})
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


_EXPONENT_FLOAT = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _numbers(value):
    # YAML 1.1 (PyYAML) reads 1e-3 as a string; read it as a float
    if isinstance(value, dict):
        return {key: _numbers(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, str) and _EXPONENT_FLOAT.fullmatch(value.strip()):
        return float(value)
    return value


def apply_overrides(data, overrides):
    """Apply ``"dotted.key=value"`` overrides; values are parsed as YAML (``1e-3``, ``[1, 2]``, ``{a: 1}``, ``null``)."""
    import yaml

    data = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override {item!r} is not of the form key=value.")
        key, raw = item.split("=", 1)
        _set_dotted(data, key.strip(), _numbers(yaml.safe_load(raw)))
    return data


def _resolve(path, base):
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def _merge(base, update):
    # mappings are merged recursively; everything else (including lists) is replaced
    merged = dict(base)
    for key, value in update.items():
        merged[key] = _merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def _resolve_paths(data, directory):
    for key in ("adata", "scenarios", "pca"):
        if key in data.get("data", {}):
            data["data"][key] = _resolve(data["data"][key], directory)
    if "dir" in data.get("output", {}):
        data["output"]["dir"] = _resolve(data["output"]["dir"], directory)
    return data


def read_config_dict(path, _seen=()):
    """The YAML configuration at ``path`` as a dictionary, merged onto its ``base`` configuration (if any).

    ``base`` names another configuration file (relative to this one); its values apply unless this
    file sets them. Relative paths are resolved against the directory of the file that sets them.
    """
    import yaml

    path = Path(path).absolute()
    if path in _seen:
        raise ValueError(f"Circular base configurations: {[str(p) for p in (*_seen, path)]}.")
    with open(path) as handle:
        data = _numbers(yaml.safe_load(handle) or {})
    data = _resolve_paths(data, str(path.parent))
    base = data.pop("base", None)
    if base is None:
        return data
    return _merge(read_config_dict(_resolve(base, str(path.parent)), (*_seen, path)), data)


def load_config(path, overrides=(), views=None, variants=None):
    """Read a YAML configuration, apply overrides and resolve relative paths against its directory.

    Parameters
    ----------
    path
        YAML file. It may name a ``base`` configuration that it extends (see :func:`read_config_dict`).
    overrides
        ``"dotted.key=value"`` strings, applied before the configuration is checked; relative paths
        in them are resolved against the directory of ``path``.
    views, variants
        If given, keep only the views / variants with these names (in the configured order).

    Returns
    -------
    The checked :class:`ScenarioConfig`.
    """
    path = Path(path)
    data = apply_overrides(read_config_dict(path), overrides)
    data = _resolve_paths(data, str(path.absolute().parent))
    data.setdefault("output", {})
    data["output"]["dir"] = _resolve(data["output"].get("dir", "results"), str(path.absolute().parent))
    for section, keep in (("variants", variants), ("views", views)):
        if keep is None:
            continue
        items = data["variants"] if section == "variants" else data["data"]["views"]
        missing = set(keep) - {item["name"] for item in items}
        if missing:
            raise ValueError(f"No {section} named {sorted(missing)}.")
        items[:] = [item for item in items if item["name"] in keep]
    if variants is not None and data.get("baseline") not in variants:
        data["baseline"] = None
    return config_from_dict(data)
