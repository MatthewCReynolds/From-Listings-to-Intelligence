"""Checks of libs/comps.py on a tiny hand-made table.

Run: python -m pytest real/tests   (or: python real/tests/test_comps.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from libs.comps import (CompFinder, building_profiles, comp_baseline, comp_estimates, floorplan_evidence,
                        similarity_scores)

BEFORE = pd.Timestamp("2026-10-01")
START = pd.Timestamp("2025-10-01")


def listing(cid, lat, lon, rent, sqft=750, beds=1, baths=1, year=2000, created="2026-05-01",
            uru_type="apartment", pool=1.0, gym=0.0):
    return {"community_id": cid, "community_name": f"B{cid}", "latitude": lat, "longitude": lon,
            "uru_id": f"{cid}-{rent}", "year_built": year, "uru_type": uru_type, "bedrooms": beds,
            "full_baths": baths, "square_feet": sqft, "rent_amount": rent, "created": pd.Timestamp(created),
            "n_amenities": 1.0 + gym, "amenity__Pool": pool, "amenity__Gym": gym}


def toy_listings():
    return pd.DataFrame([
        listing(1, 41.880, -87.630, 1500),                          # the subject
        listing(2, 41.881, -87.630, 1800),                          # close, same everything
        listing(3, 41.890, -87.630, 2000, year=1950),               # a bit farther, older
        listing(4, 42.200, -87.630, 2200),                          # 22 miles away: filtered out
        listing(5, 41.882, -87.630, 1700, uru_type="house"),        # other unit category: filtered out
        listing(6, 41.881, -87.631, 2400, sqft=1100),               # floor plan too large: filtered out
        listing(7, 41.881, -87.630, 9999, created="2026-11-01"),    # after the cutoff: never used
    ])


def test_similarity_respreads_missing_weights_and_jaccard():
    subject = pd.Series({"latitude": 41.88, "longitude": -87.63, "units_seen": 100, "year_built": np.nan})
    cands = pd.DataFrame({"latitude": [41.88, 41.88], "longitude": [-87.63, -87.63],
                          "units_seen": [100, 100], "year_built": [2000, 2000]})
    total, parts = similarity_scores(subject, cands, np.array([1, 1.0]), np.array([[1, 0.0], [1, 1]]),
                                     miles=np.zeros(2))
    assert parts["amenities_score"].tolist() == [0.5, 1.0]
    assert np.isnan(parts["vintage_score"]).all()
    # quality and vintage are missing: their weights are spread over location, size, amenities
    assert np.allclose(total, [(0.35 + 0.15 + 0.15 * 0.5) / 0.65, 1.0])


def test_filters_ranking_and_baseline():
    listings = toy_listings()
    profiles = building_profiles(listings, before=BEFORE)
    assert 7 not in profiles.index                                  # created after the cutoff
    evidence = floorplan_evidence(listings, START, BEFORE)
    finder = CompFinder(profiles, evidence, max_miles=5, sqft_band=250, n_comps=10)
    comps = finder.select(1, profiles.loc[1], bedrooms=1, full_baths=1, square_feet=750)
    assert comps["community_id"].tolist() == [2, 3]                 # 4, 5, 6, 7 filtered; 2 is most similar
    assert comps["rank"].tolist() == [1, 2]
    assert comps["similarity"].is_monotonic_decreasing
    estimate, evidence_count, n = comp_baseline(750, comps)
    w = comps["similarity"].to_numpy()
    assert np.isclose(estimate, (w[0] * 1800 / 750 + w[1] * 2000 / 750) / w.sum() * 750)
    assert (evidence_count, n) == (2, 2)
    top1 = CompFinder(profiles, evidence, n_comps=1).select(1, profiles.loc[1], 1, 1, 750)
    assert top1["community_id"].tolist() == [2]


def test_no_match_and_batch_helper():
    listings = toy_listings()
    profiles = building_profiles(listings, before=BEFORE)
    finder = CompFinder(profiles, floorplan_evidence(listings, START, BEFORE))
    assert finder.select(1, profiles.loc[1], bedrooms=3, full_baths=2, square_feet=1400).empty
    rows = pd.DataFrame({"community_id": [1, 1], "bedrooms": [1, 3], "full_baths": [1, 2],
                         "square_feet": [750, 1400]}, index=[10, 11])
    table, long = comp_estimates(finder, profiles, rows, keep_comps=True)
    assert table.loc[10, "n_comps"] == 2 and table.loc[11, "n_comps"] == 0
    assert np.isnan(table.loc[11, "comp_baseline"])
    assert set(long["row"]) == {10}


if __name__ == "__main__":
    test_similarity_respreads_missing_weights_and_jaccard()
    test_filters_ranking_and_baseline()
    test_no_match_and_batch_helper()
    print("all comps tests passed")
