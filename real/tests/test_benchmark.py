"""Synthetic tests for the shared building split and score contract."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from libs import benchmark


def frame(n=10):
    return pd.DataFrame({"community_id": np.arange(n),
                         "creation_time": pd.Timestamp("2026-05-01"),
                         "listing_id": [f"L{i}" for i in range(n)],
                         "bedrooms": [0, 1, 2, 3, 4] * ((n + 4) // 5),
                         "rent_amount": 1000.0})


def test_buildings_are_disjoint_and_60_20_20():
    b = benchmark.assign_buildings(frame(100))
    assert b.community_id.is_unique
    assert b.split.value_counts().to_dict() == {"train": 60, "cal": 20, "test": 20}


def test_split_reproducible():
    d = frame(20)
    pd.testing.assert_frame_equal(benchmark.assign_buildings(d), benchmark.assign_buildings(d))


def test_split_rows_window_and_columns():
    buildings = pd.DataFrame({"community_id": [1, 2, 3], "split": ["train", "cal", "test"]})
    d = pd.DataFrame({"community_id": [1, 1, 2, 2, 3, 3],
                      "created": pd.to_datetime(["2026-03-01", "2026-05-01", "2026-03-01",
                                                  "2026-05-01", "2026-03-01", "2026-05-01"])})
    expect = ["train", "unused", "unused", "cal", "unused", "test"]
    assert benchmark.split_rows(d, buildings).tolist() == expect
    assert benchmark.split_rows(d.rename(columns={"created": "creation_time"}), buildings).tolist() == expect


def scoring_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "BENCH", tmp_path)
    test = pd.DataFrame({"listing_id": ["a", "b", "c"], "rent_amount": [100, 200, 300],
                         "bedrooms": [0, 1, 2]})
    test.to_csv(tmp_path / benchmark.TEST_FILE, index=False)
    pd.DataFrame({"listing_id": ["a", "b"], "comp_baseline": [100, 200]}).to_csv(
        tmp_path / benchmark.COMPS_FILE, index=False)
    pd.DataFrame({"listing_id": ["v1", "v2"], "rent_amount": [100, 200],
                  "bedrooms": [0, 1]}).to_csv(tmp_path / benchmark.CAL_FILE, index=False)
    return test


def test_score_rejects_bad_listing_coverage_and_predictions(tmp_path, monkeypatch):
    scoring_fixture(tmp_path, monkeypatch)
    good = pd.DataFrame({"listing_id": ["a", "b", "c"], "predicted_rent": [100, 200, 300]})
    for bad, message in [
        (good.iloc[:2], "missing"),
        (pd.concat([good, good.iloc[[0]]]), "duplicated"),
        (good.assign(listing_id=["a", "b", "extra"]), "not test"),
        (good.assign(predicted_rent=[100, 0, 300]), "positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            benchmark.score(bad, "bad")


def test_score_metrics_partial_comps_and_replace(tmp_path, monkeypatch):
    scoring_fixture(tmp_path, monkeypatch)
    pred = pd.DataFrame({"listing_id": ["a", "b", "c"], "predicted_rent": [110, 180, 360]})
    row = benchmark.score(pred, "example")
    assert row["mdape"] == pytest.approx(10)
    assert row["within_10"] == pytest.approx(200 / 3)
    assert row["mdape_with_comps"] == pytest.approx(10)
    assert row["n_scored"] == 3 and row["coverage"] == 100
    benchmark.score(pred, "example", notes="updated")
    board = pd.read_csv(tmp_path / "leaderboard.csv")
    assert len(board) == 1 and board.iloc[0].notes == "updated"
    partial = benchmark.score(pred.iloc[:1], "comps partial", allow_partial=True)
    assert partial["n_scored"] == 1 and partial["coverage"] == pytest.approx(100 / 3)


def test_score_validation_metadata_and_ids(tmp_path, monkeypatch):
    scoring_fixture(tmp_path, monkeypatch)
    pred = pd.DataFrame({"listing_id": ["a", "b", "c"], "predicted_rent": [100, 200, 300]})
    val = pd.DataFrame({"listing_id": ["v1", "v2"], "predicted_rent": [110, 180]})
    row = benchmark.score(pred, "validated", family="family", variables="34 variables",
                          comps="yes", val_predictions=val)
    assert row["val_mdape"] == pytest.approx(10)
    board = pd.read_csv(tmp_path / "leaderboard.csv")
    assert not board.columns.str.contains("owner").any()
    assert board.loc[0, ["family", "variables", "comps"]].tolist() == ["family", "34 variables", "yes"]
    assert (tmp_path / "validation" / "validated.csv").exists()
    with pytest.raises(ValueError, match="not validation"):
        benchmark.score(pred, "unknown cal", val_predictions=val.assign(listing_id=["v1", "alien"]))
