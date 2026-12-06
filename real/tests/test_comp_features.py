import pandas as pd
import numpy as np

from libs.comp_features import assign_snapshot, snapshot_dates, build_comp_features
from libs import benchmark
from libs.comps import CompFinder, building_profiles, floorplan_evidence


def test_snapshot_dates_and_assignment():
    dates = snapshot_dates(pd.Timestamp("2025-09-30"))
    assert dates[-1] == pd.Timestamp("2025-04-01")
    assert assign_snapshot("2025-10-01", dates) == pd.Timestamp("2025-10-01")
    assert assign_snapshot("2026-08-15", dates) == benchmark.CUTOFF
    assert max(dates) == benchmark.CUTOFF


def _feature_rows():
    def row(lid, cid, created, rent, lat):
        return {"listing_id": lid, "community_id": cid, "community_name": f"B{cid}",
                "latitude": lat, "longitude": -87.63, "uru_id": f"u-{lid}", "year_built": 2000,
                "uru_type": "apartment", "bedrooms": 1, "full_baths": 1, "square_feet": 750,
                "rent_amount": rent, "created": pd.Timestamp(created), "n_amenities": 1.,
                "amenity__Pool": 1.}
    return pd.DataFrame([
        row("pool-before", 1, "2026-03-01", 1000, 41.880),
        row("pool-after", 1, "2026-04-15", 9000, 41.880),
        row("cal", 2, "2026-05-01", 1700, 41.881),
        row("test", 3, "2026-05-02", 2100, 41.882),
    ])


def test_pool_and_subject_rents_after_snapshot_never_change_features(monkeypatch, tmp_path):
    buildings = pd.DataFrame({"community_id": [1, 2, 3], "split": ["train", "cal", "test"]})
    buildings.to_csv(tmp_path / benchmark.BUILDINGS_FILE, index=False)
    monkeypatch.setattr(benchmark, "BENCH", tmp_path)
    frame = _feature_rows()
    first = build_comp_features(frame, use_cache=False, snapshots=[benchmark.CUTOFF])
    changed = frame.copy()
    changed.loc[changed.listing_id.eq("pool-after"), "rent_amount"] = 100_000
    changed.loc[changed.listing_id.isin(["cal", "test"]), "rent_amount"] = [50_000, 60_000]
    second = build_comp_features(changed, use_cache=False, snapshots=[benchmark.CUTOFF])
    a = first.set_index("listing_id").loc["test"]
    b = second.set_index("listing_id").loc["test"]
    assert np.isclose(a.comp_baseline, 1000)
    assert a.comp_baseline == b.comp_baseline
    assert a.comp_n == b.comp_n == 1
    assert a.months_since_snapshot == b.months_since_snapshot == 1
    assert a.has_comps == b.has_comps == 1


def test_compfinder_never_returns_its_own_building():
    listings = _feature_rows().iloc[[0]].copy()
    profiles = building_profiles(listings, before="2026-04-01")
    evidence = floorplan_evidence(listings, "2025-04-01", "2026-04-01")
    finder = CompFinder(profiles, evidence)
    assert finder.select(1, profiles.loc[1], 1, 1, 750).empty
