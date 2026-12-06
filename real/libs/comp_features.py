"""Leakage-safe comparable-set features for the frozen Chicago benchmark."""
import time

import numpy as np
import pandas as pd

from libs import benchmark
from libs.comps import CompFinder, building_profiles, comp_estimates, floorplan_evidence
from libs.paths import PROCESSED

WEIGHTS = {"location": 0.35, "quality": 0.25, "size": 0.15, "vintage": 0.10, "amenities": 0.15}
MAX_COMP_MILES, SQFT_BAND, N_COMPS = 5.0, 250, 10
LOOKBACK_MONTHS, SNAPSHOT_MONTHS = 12, 6
COMP_COLS = ["comp_baseline", "comp_rent_per_sqft", "comp_n", "comp_evidence",
             "comp_mean_similarity", "comp_mean_miles", "months_since_snapshot", "has_comps"]
CACHE = PROCESSED / "chicago_comp_features.parquet"


def snapshot_dates(first_created):
    """Six-month dates back from CUTOFF through the first listing's date."""
    first_created = pd.Timestamp(first_created)
    out, d = [], benchmark.CUTOFF
    while d > first_created:
        out.append(d)
        d -= pd.DateOffset(months=SNAPSHOT_MONTHS)
    out.append(d)
    return out


def assign_snapshot(created, snapshots):
    created = pd.Timestamp(created)
    eligible = [d for d in snapshots if d <= created and d <= benchmark.CUTOFF]
    return max(eligible) if eligible else pd.NaT


def _months_since(snapshot, created):
    return int((created.year - snapshot.year) * 12 + created.month - snapshot.month)


def _prepare_rows():
    from libs.listing_features import build_features
    from libs.market_rent import add_created

    frame, *_ = build_features("chicago")
    frame = add_created(frame)
    frame = frame[frame.created.notna() & frame.rent_amount.notna()].copy()
    buildings = pd.read_csv(benchmark.BENCH / benchmark.BUILDINGS_FILE)
    frame["_split"] = benchmark.split_rows(frame, buildings)
    pool_ids = set(buildings.loc[buildings.split.eq("train"), "community_id"])
    return frame, pool_ids


def build_comp_features(df=None, use_cache=True, snapshots=None):
    """Build one row per listing using only train-building rents available at each snapshot."""
    from_source = df is None
    if use_cache and CACHE.exists():
        cached = pd.read_parquet(CACHE)
        return cached
    if from_source:
        df, pool_ids = _prepare_rows()
    else:
        df = df.copy()
        if "_split" not in df:
            buildings = pd.read_csv(benchmark.BENCH / benchmark.BUILDINGS_FILE)
            df["_split"] = benchmark.split_rows(df, buildings)
        pool_ids = set(pd.read_csv(benchmark.BENCH / benchmark.BUILDINGS_FILE)
                       .query("split == 'train'").community_id)
    needed = df[df._split.isin(["train", "cal", "test"])]
    if needed.empty:
        return pd.DataFrame(columns=["listing_id", *COMP_COLS])
    dates = snapshots or snapshot_dates(needed.created.min())
    df["_snapshot"] = df.created.map(lambda d: assign_snapshot(d, dates))
    all_rows = df.copy()
    df = df[df._split.isin(["train", "cal", "test"]) & df._snapshot.notna()].copy()
    output = []
    for d in sorted(df._snapshot.unique()):
        started = time.time()
        d = pd.Timestamp(d)
        cohort = df[df._snapshot.eq(d)]
        pool = all_rows[all_rows.community_id.isin(pool_ids) & all_rows.created.lt(d)]
        profiles = building_profiles(pool, before=d)
        evidence = floorplan_evidence(pool, d - pd.DateOffset(months=LOOKBACK_MONTHS), d)
        active_profiles = profiles.loc[profiles.index.isin({key[0] for key in evidence})] if evidence else profiles.iloc[:0]
        if not len(evidence) or not active_profiles[["latitude", "longitude"]].notna().all(axis=1).any():
            merged = cohort[["listing_id", "created"]].copy()
            for col in ["comp_baseline", "comp_rent_per_sqft", "comp_mean_similarity", "comp_mean_miles"]:
                merged[col] = np.nan
            merged["comp_n"] = 0
            merged["comp_evidence"] = 0
            merged["months_since_snapshot"] = [_months_since(d, x) for x in merged.created]
            merged["has_comps"] = 0
            output.append(merged[["listing_id", *COMP_COLS]])
            print(f"Comp snapshot {d.date()}: no eligible evidence; {time.time()-started:.1f}s")
            continue
        finder = CompFinder(profiles, evidence, WEIGHTS, MAX_COMP_MILES, SQFT_BAND, N_COMPS)
        end = min(d + pd.DateOffset(months=SNAPSHOT_MONTHS), benchmark.END)
        # Profiles use only listing attributes (never rents), so all listings known by block end
        # are valid subject-building evidence, matching the frozen benchmark reference.
        subject_rows = all_rows[all_rows.created.lt(end)]
        subjects = building_profiles(subject_rows, before=end)
        keys = cohort[["community_id", "bedrooms", "full_baths", "square_feet"]].drop_duplicates().reset_index(drop=True)
        estimates, comps = comp_estimates(finder, subjects, keys, keep_comps=True)
        estimates["comp_n"] = estimates.pop("n_comps")
        estimates["comp_evidence"] = estimates.pop("evidence_count")
        if len(comps):
            means = comps.groupby("row").agg(comp_mean_similarity=("similarity", "mean"),
                                                comp_mean_miles=("distance_miles", "mean"))
            estimates = estimates.join(means)
        estimates["comp_rent_per_sqft"] = estimates.comp_baseline / keys.square_feet
        estimates["_key"] = list(map(tuple, keys[["community_id", "bedrooms", "full_baths", "square_feet"]].to_numpy()))
        keyed = cohort.copy()
        keyed["_key"] = list(map(tuple, keyed[["community_id", "bedrooms", "full_baths", "square_feet"]].to_numpy()))
        merged = keyed[["listing_id", "created", "_snapshot", "_key"]].merge(
            estimates.reset_index(drop=True)[["_key", *COMP_COLS[:6]]],
            on="_key", how="left")
        merged["months_since_snapshot"] = [_months_since(d, x) for x in merged.created]
        merged["has_comps"] = merged.comp_baseline.notna().astype(int)
        output.append(merged[["listing_id", *COMP_COLS]])
        print(f"Comp snapshot {d.date()}: {len(keys):,} keys in {time.time()-started:.1f}s")
    result = pd.concat(output, ignore_index=True).drop_duplicates("listing_id", keep="last")
    if use_cache:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(CACHE, index=False)
    return result
