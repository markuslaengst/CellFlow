import numpy as np
import pandas as pd
import pytest

from cellflow.experiments import ScenarioResults, ViewResults, load_results, merge_results

TIME = np.array([0.0, 0.0, 1.0, 1.0])
SPLIT = np.array(["train", "val", "train", "test"])
MODELS = ["RFM", "FM"]


def part(view, runtime, fitted=True):
    meta = {"name": "run", "command": f"run --views {view}", "devices": ["cuda:0"], "created": f"2026-11-30T1{runtime}:00:00",
            "finished": f"2026-11-30T1{runtime + 1}:00:00", "runtime_seconds": 3600.0 * runtime,
            "fitted_views": [view] if fitted else [], "dropped_views": {} if fitted else {view: "disconnected"}}
    tables = {
        "split": pd.DataFrame({0.0: [1, 1], 1.0: [1, 1]}, index=pd.Index(["train", "val"], name="split")),
        "views": pd.DataFrame({"distinct points": [4]}, index=[view]),
        "geometry": pd.DataFrame({view: [1.0, 2.0]}, index=["edges", "lambda_2"]) if fitted else pd.DataFrame(),
        "summary": pd.DataFrame({"val energy²": [0.1, 0.2]},
                                index=pd.MultiIndex.from_product([[view], MODELS], names=["view", "model"])),
    }
    views = {view: ViewResults(view, {"fitted": fitted}, {"X": np.zeros((4, 3))}, {}, TIME, SPLIT)}
    config = {"name": "run", "data": {"adata": "a.h5ad", "views": [{"name": view}]}}
    return ScenarioResults(config, meta, TIME, SPLIT, tables, views)


def test_merge_joins_views_tables_and_metadata(tmp_path):
    merged = merge_results([part("genes", 2), part("PCs", 3)])
    assert list(merged.views) == ["genes", "PCs"]
    assert [v["name"] for v in merged.config["data"]["views"]] == ["genes", "PCs"]
    assert list(merged.tables["geometry"].columns) == ["genes", "PCs"]
    assert list(merged.tables["views"].index) == ["genes", "PCs"]
    assert merged.tables["summary"].index.get_level_values("view").unique().tolist() == ["genes", "PCs"]
    assert merged.tables["split"].equals(part("genes", 2).tables["split"])
    assert merged.meta["runtime_seconds"] == 3 * 3600.0 and len(merged.meta["merged_from"]) == 2
    assert merged.meta["created"] == "2026-11-30T12:00:00" and merged.meta["finished"] == "2026-11-30T14:00:00"

    reloaded = load_results(merged.save(tmp_path / "merged"))
    assert [v.name for v in reloaded.fitted_views] == ["genes", "PCs"]
    assert reloaded.describe().splitlines()[-1].startswith("views fitted: genes, PCs")


def test_merge_keeps_dropped_views_and_refuses_overlap():
    merged = merge_results([part("genes", 2, fitted=False), part("PCs", 3)])
    assert merged.meta["dropped_views"] == {"genes": "disconnected"}
    assert list(merged.tables["geometry"].columns) == ["PCs"]
    with pytest.raises(ValueError, match="share views"):
        merge_results([part("PCs", 2), part("PCs", 3)])
