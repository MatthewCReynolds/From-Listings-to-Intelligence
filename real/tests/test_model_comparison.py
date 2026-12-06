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


def test_comp_specs_and_predictor_callable(tmp_path):
    data = tiny_data()
    for col in mc.COMP_COLS:
        data.frame[col] = 1.0
    data.has_comps = True
    specs = mc.model_specs(data, max_epochs=2, batch_size=8)
    for name in ["Neural network 256-128-64 (297 features + comps)",
                 "Gradient boosting, tuned (297 features + comps)"]:
        spec = next(s for s in specs if s["name"] == name)
        if spec["kind"] == "nn": spec["max_epochs"] = 2
        else: spec["estimator"].set_params(max_iter=3, min_samples_leaf=2)
        predictor = mc.fit_predictor(spec, data)
        x = mc._model_frame(data, spec).iloc[np.flatnonzero(data.test.to_numpy())]
        expected = predictor(x)
        _, result = mc.run_model(spec, data, use_cache=False, output_dir=tmp_path)
        assert np.allclose(expected, result.predicted_rent.to_numpy(), atol=1e-4)
        assert (result.predicted_rent > 0).all()


def test_grouped_permutation_importance_and_segments():
    from libs.interpret import grouped_permutation_importance, segment_table
    x = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [4., 3., 2., 1.]})
    y = np.array([1., 2., 3., 4.])
    predict = lambda frame: frame.a.to_numpy()
    importance = grouped_permutation_importance(predict, x, y, {"a": ["a"], "b": ["b"]}, n_repeats=8)
    assert importance.set_index("group").loc["a", "mdape_increase_pp"] > 0
    assert importance.set_index("group").loc["b", "mdape_increase_pp"] == 0
    rows = pd.DataFrame({"rent_amount": [100., 100.], "bedrooms": [0, 1],
                         "address_city": ["Chicago", "Evanston"], "address_state": ["IL", "IL"],
                         "has_comps": [1, 0], "community_id": [1, 2], "uru_id": ["a", "b"]})
    table = segment_table(rows, np.array([110., 90.]))
    bedroom = table[table.segment.eq("bedrooms")]
    assert bedroom.listings.sum() == 2
    assert (bedroom.median_signed_error_pct.abs() == 10).all()
    area = table[table.segment.eq("area")].set_index("value").listings
    assert area.to_dict() == {"Chicago": 1, "Illinois suburbs": 1}


def test_bootstrap_difference_sign_and_interval():
    from libs.interpret import bootstrap_mdape_difference
    y = np.full(40, 100.)
    buildings = np.repeat(np.arange(10), 4)
    better, worse = y * 1.05, y * 1.20
    out = bootstrap_mdape_difference(y, better, worse, buildings, n_boot=50)
    assert np.isclose(out["difference_pp"], -15)
    assert out["low_pp"] <= out["difference_pp"] <= out["high_pp"]
