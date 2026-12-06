"""Tests for shared feature selection and model-grid bookkeeping."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from libs import benchmark, training
from libs.comp_features import COMP_COLS


def test_variables_counts_and_comps():
    class Data:
        amenities = [f"amenity_{i}" for i in range(249)]
        map_cols = [f"map_{i}" for i in range(40)]
        has_comps = False
        features = [*training.model_comparison.NUMERIC, *training.model_comparison.CATEGORICAL,
                   *amenities, *map_cols]

    data = Data()
    v34 = training.variables(data, "34 variables", False)
    assert len(v34["numbers"]) + len(v34["strings"]) == 34
    v297 = training.variables(data, "297 features", False)
    assert len(v297["numbers"]) + len(v297["strings"]) == 297
    assert len(training.variables(data, "297 features", True)["numbers"]) - len(v297["numbers"]) == len(COMP_COLS)


def test_version_name():
    assert training.version_name("Gradient boosting, tuned", "297 features", True) == (
        "Gradient boosting, tuned (297 features, comps)")
    assert training.version_name("Ridge, tuned", "34 variables", False) == (
        "Ridge, tuned (34 variables, no comps)")


def test_run_grid_writes_and_reuses_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "BENCH", tmp_path)
    monkeypatch.setattr(benchmark, "BENCH", tmp_path)
    test = pd.DataFrame({"listing_id": ["t1", "t2"], "rent_amount": [100., 200.], "bedrooms": [0, 1]})
    cal = pd.DataFrame({"listing_id": ["v1", "v2"], "rent_amount": [100., 200.], "bedrooms": [0, 1]})
    test.to_csv(tmp_path / benchmark.TEST_FILE, index=False)
    cal.to_csv(tmp_path / benchmark.CAL_FILE, index=False)
    frame = pd.concat([pd.DataFrame({"listing_id": ["a", "b"], "rent_amount": [100., 200.], "x": [1., 2.]}), cal.assign(x=[3., 4.]), test.assign(x=[5., 6.])], ignore_index=True)
    data = type("D", (), {"frame": frame, "train": pd.Series([True, True, False, False, False, False]),
                           "cal": pd.Series([False, False, True, True, False, False]),
                           "test": pd.Series([False, False, False, False, True, True])})()
    monkeypatch.setattr(training, "variables", lambda data, variable_set, comps: {"numbers": ["x"], "strings": []})
    calls = []

    def fit(train, y_train, val, y_val, cols):
        calls.append(1)
        return lambda x: np.full(len(x), np.median(y_train))

    first = training.run_grid("Dummy", fit, data, variable_sets=["34 variables"], comps=(False,))
    assert len(first) == 1 and len(calls) == 1
    slug = "dummy-34-variables-no-comps"
    for folder in ["predictions", "validation", "importance"]:
        assert (tmp_path / folder / f"{slug}.csv").exists()
    second = training.run_grid("Dummy", fit, data, variable_sets=["34 variables"], comps=(False,), rerun=False)
    assert len(second) == 1 and len(calls) == 1
