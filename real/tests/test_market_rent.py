"""Checks of libs/market_rent.py that need no data files.

Run: python -m pytest real/tests   (or: python real/tests/test_market_rent.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from libs.market_rent import apply_range, fit_range, format_reasons, label, model_version, prepare_X, readable, unit_types


def test_reasons_use_each_rows_own_values():
    X = pd.DataFrame({"square_feet": [750.0, 1200.0], "address_zip": pd.Categorical(["60655", "60614"])})
    values = np.array([[-85.0, 10.0], [5.0, 420.0]])
    first, second = format_reasons(values, X, n=2)
    assert first == "Square feet (750): −$85; ZIP (60655): +$10"
    assert second == "ZIP (60614): +$420; Square feet (1,200): +$5"
    X["listing_year"] = 2026.0
    values = np.array([[-85.0, 10.0, 500.0]])
    assert format_reasons(values, X.iloc[:1], n=1) == ["Square feet (750): −$85"]     # time is skipped


def test_text_variables_ranked_by_rent():
    train = pd.DataFrame({"address_zip": ["60614"] * 25 + ["60655"] * 25 + ["60601"] * 3, "square_feet": 700.0})
    rent = [3000.0] * 25 + [1200.0] * 25 + [5000.0] * 3
    features = {"numbers": ["square_feet"], "strings": ["address_zip"]}
    X, enc = prepare_X(train, features, target=rent)
    assert enc["address_zip"] == ["60655", "60614"]            # cheapest first; 60601 has < 20 rows
    new = pd.DataFrame({"address_zip": ["60614", "60601", None, "99999"], "square_feet": 700.0})
    Xn, _ = prepare_X(new, features, enc)
    assert Xn["address_zip"].tolist()[0] == 1.0
    assert len(set(Xn["address_zip"].tolist()[1:])) == 1 and not Xn["address_zip"].iloc[1].is_integer()
    assert readable(Xn, enc)["address_zip"].tolist() == ["60614", "other", "other", "other"]


def test_labels():
    assert label("restaurants_1000m") == "Restaurants within 1 km"
    assert label("nearest_public_transport_m") == "Nearest transit stop (m)"
    assert label("amenity__Dishwasher") == "Amenity: Dishwasher"


def test_range_ratios_and_fallback():
    actual = np.r_[np.full(300, 1000.0), np.full(10, 2000.0)]
    predicted = np.r_[np.linspace(800, 1250, 300), np.full(10, 1000.0)]
    beds = np.r_[np.ones(300), np.full(10, 3)]
    ratios = fit_range(actual, predicted, beds, 0.1, 0.9)
    assert "1" in ratios and "3" not in ratios               # 3 bedrooms has < 200 rows: pooled
    low, high = apply_range([1000.0, 1000.0], [1, 3], ratios)
    assert np.allclose([low[0], high[0]], np.array(ratios["1"]) * 1000)
    assert np.allclose([low[1], high[1]], np.array(ratios["pooled"]) * 1000)


def test_unit_types_use_window_and_latest_listing():
    listings = pd.DataFrame({
        "community_id": [1, 1, 1, 1], "bedrooms": [1, 1, 1, 1], "full_baths": [1, 1, 1, 1],
        "square_feet": [700, 740, 720, 700], "rent_amount": [1500, 1600, 1700, 9999],
        "n_photos": [5, 6, 7, 8], "listing_year": 2026, "listing_month": 1,
        "created": pd.to_datetime(["2026-01-01", "2026-03-01", "2026-02-01", "2026-10-05"]),
    })
    types = unit_types(listings, "2025-10-01", "2026-10-01", 250, "2026-10")
    assert len(types) == 1
    row = types.iloc[0]
    assert row["sqft_band"] == 500 and row["square_feet"] == 720 and row["n_listings_12m"] == 3
    assert row["n_photos"] == 6 and row["median_asking_12m"] == 1600     # latest = 2026-03-01
    assert (row["listing_year"], row["listing_month"]) == (2026, 10)


def test_model_version_names_the_cutoff():
    v = model_version({"numbers": ["a"]}, {"max_iter": 400}, pd.Timestamp("2026-10-01"))
    assert v.startswith("chicago-gb-202610-") and len(v) == len("chicago-gb-202610-") + 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all market_rent tests passed")
