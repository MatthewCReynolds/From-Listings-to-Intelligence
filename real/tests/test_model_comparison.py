import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from libs import model_comparison as mc


def tiny_data():
    n = 30
    frame = pd.DataFrame({
        "listing_id": [f"l{i}" for i in range(n)], "rent_amount": np.linspace(900, 2200, n),
        "bedrooms": np.arange(n) % 4, "full_baths": np.ones(n), "square_feet": 700 + np.arange(n),
        "year_built": 1990 + np.arange(n) % 20, "listing_year": np.full(n, 2025),
        "listing_month": np.arange(n) % 12 + 1, "address_zip": [str(60000+i%3) for i in range(n)],
        "uru_type": ["A" if i%2 else "B" for i in range(n)], "amenity__var": np.arange(n)%2,
        "amenity__constant": 1, "amenity__only_eval": [0]*20+[1]*10, "map_a": np.arange(n, dtype=float),
        "median_hh_income": np.full(n, 80000.),
    })
    train = pd.Series(np.arange(n)<20); cal = pd.Series((np.arange(n)>=20)&(np.arange(n)<25)); test = pd.Series(np.arange(n)>=25)
    return mc.ComparisonData(frame, train, cal, test, ["map_a"], ["amenity__var", "amenity__constant", "amenity__only_eval"],
                            ["amenity__var"], True)


def test_amenity_selection_is_train_only():
    data = tiny_data()
    selected = mc.select_amenities(data.frame, data.train, data.tag_cols)
    assert selected == ["amenity__var"]


@pytest.mark.parametrize("income, expected", [(False, [6, 7]), (True, [7, 8])])
def test_ordinal_positions(income, expected):
    _, _, positions = mc.build_preprocessors(["amenity__var"], ["map_a"], income)
    assert positions == expected


@pytest.mark.parametrize("kind", ["ridge", "tree", "forest", "boost", "nn"])
def test_model_fit_predict_positive(kind, tmp_path):
    data = tiny_data()
    specs = mc.model_specs(data, max_epochs=2, batch_size=8)
    spec = next(s for s in specs if s["kind"] == kind and not s["income"])
    if kind == "forest":
        spec["estimator"].set_params(n_estimators=3, n_jobs=1)
    if kind == "boost":
        spec["estimator"].set_params(max_iter=3, min_samples_leaf=2)
    cal_mdape, pred = mc.run_model(spec, data, use_cache=False, output_dir=tmp_path)
    assert np.isfinite(cal_mdape)
    assert len(pred) == int(data.test.sum())
    assert (pred.predicted_rent > 0).all()


def test_cache_skips_fitting(monkeypatch, tmp_path):
    data = tiny_data()
    spec = next(s for s in mc.model_specs(data) if s["kind"] == "ridge")
    mc.run_model(spec, data, use_cache=False, output_dir=tmp_path)
    monkeypatch.setattr(mc, "_model_frame", lambda *args: (_ for _ in ()).throw(AssertionError("fit called")))
    mdape, predictions = mc.run_model(spec, data, use_cache=True, output_dir=tmp_path)
    assert np.isfinite(mdape) and len(predictions) == int(data.test.sum())


def test_blend_with_comps(monkeypatch, tmp_path):
    monkeypatch.setattr(mc.benchmark, "BENCH", tmp_path)
    pd.DataFrame({"listing_id": ["a"], "comp_baseline": [1000]}).to_csv(tmp_path / mc.benchmark.COMPS_FILE, index=False)
    result = mc.blend_with_comps(pd.DataFrame({"listing_id": ["a", "b"], "predicted_rent": [1200, 1500]}))
    assert result.predicted_rent.tolist() == [1100, 1500]
