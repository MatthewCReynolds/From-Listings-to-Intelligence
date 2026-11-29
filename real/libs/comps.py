"""Comparable properties (comps) for the Chicago market-rent estimate.

Follows Accolade's plan, steps 1.1 and 1.2 in docs/project_phases.md:

1. **Building profiles**, one row per building (`community_id`), from listings created before a
   cutoff, so nothing after the pricing date is used: location, units seen, year built, unit
   category (`uru_type`) and the set of amenities.
2. **Hard filters**: another building, within `max_miles`, the same unit category, and at least
   one listing in the lookback window with the same bedrooms and full baths and square feet within
   ± half the band of the unit (the floor-plan match).
   Not applied, because the data has no such columns: property class, product type (student,
   senior, affordable), lease-up vs stabilized, building form, rent control.
3. **Similarity**, each score clipped to [0, 1]:
   location `1 − miles / 5`, size `1 − |Δ units seen| / 300`, vintage `1 − |Δ year built| / 50`,
   amenities = Jaccard overlap of the amenity sets. Interior quality has no data. A missing score
   (no year built, no amenity list) has its weight spread over the present ones, pair by pair, so
   with quality always missing the weights are location 0.467, size 0.200, vintage 0.133,
   amenities 0.200.
4. **Top N** by similarity among the candidates that pass the filters, and the **comp baseline**:
   the similarity-weighted mean of the comps' median matched rent per square foot × the unit's
   square feet.

Usage:

    profiles = building_profiles(listings, before=pricing_start)
    evidence = floorplan_evidence(listings, start=window_start, end=pricing_start)
    finder = CompFinder(profiles, evidence)
    comps = finder.select(subject_id, profiles.loc[subject_id], bedrooms=1, full_baths=1, square_feet=750)
    estimate, evidence_count, n_comps = comp_baseline(750, comps)
    table = comp_estimates(finder, profiles, rows)      # the same for many rows at once
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from libs.geo import EARTH_R

DEFAULT_WEIGHTS = {"location": 0.35, "quality": 0.25, "size": 0.15, "vintage": 0.10, "amenities": 0.15}
METERS_PER_MILE = 1609.344
SCALE = {"location_miles": 5.0, "size_units": 300.0, "vintage_years": 50.0}
SCORE_COLUMNS = ["location_score", "size_score", "vintage_score", "amenities_score"]


def building_profiles(listings, before):
    """One row per building from listings created before `before` (index: community_id).

    Columns: community_name, latitude, longitude, units_seen, year_built, n_amenities (median),
    uru_type, has_amenity_info, and one boolean column per `amenity__*` tag (any listing of the building).
    `listings` needs a datetime column `created`.
    """
    past = listings[listings["created"] < pd.Timestamp(before)]
    past = past[past["community_id"].notna()]
    groups = past.groupby("community_id", sort=True)
    profiles = groups.agg(
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        units_seen=("uru_id", "nunique"),
        year_built=("year_built", "median"),
        n_amenities=("n_amenities", "median"),
    )
    profiles["community_name"] = groups["community_name"].last()
    counts = past.groupby(["community_id", "uru_type"], observed=True).size().rename("n").reset_index()
    top_type = counts.sort_values("n", ascending=False).drop_duplicates("community_id")
    profiles["uru_type"] = top_type.set_index("community_id")["uru_type"].astype("string")
    profiles["has_amenity_info"] = groups["n_amenities"].count() > 0
    tags = [c for c in listings.columns if c.startswith("amenity__")]
    if tags:
        flags = past[tags].fillna(0).gt(0).groupby(past["community_id"]).any()
        profiles = profiles.join(flags)
    return profiles


def floorplan_evidence(listings, start, end):
    """Listings created in [start, end) that can serve as floor-plan evidence for comps.

    Returns {(community_id, bedrooms, full_baths): (square_feet sorted, rent per sq ft)}.
    """
    created = listings["created"]
    window = listings[(created >= pd.Timestamp(start)) & (created < pd.Timestamp(end))]
    window = window.dropna(subset=["community_id", "bedrooms", "full_baths", "square_feet", "rent_amount"])
    window = window[window["square_feet"] > 0]
    window = window.assign(rent_per_sqft=window["rent_amount"] / window["square_feet"])
    window = window.sort_values("square_feet")
    evidence = {}
    for key, group in window.groupby(["community_id", "bedrooms", "full_baths"], sort=False):
        evidence[key] = (group["square_feet"].to_numpy(float), group["rent_per_sqft"].to_numpy(float))
    return evidence


def similarity_scores(subject, candidates, subject_amenities=None, candidate_amenities=None,
                      miles=None, weights=DEFAULT_WEIGHTS):
    """Similarity of one subject building to many candidates.

    `subject`: a Series with latitude, longitude, units_seen, year_built.
    `candidates`: a DataFrame with the same columns.
    `subject_amenities`: boolean vector (None = unknown); `candidate_amenities`: boolean matrix,
    one row per candidate, with NaN rows treated as unknown when passed as a float array.
    `miles`: distances in miles (computed with the haversine formula when None).
    Returns (similarity, {"location_score": ..., "size_score": ..., ...}).
    """
    n = len(candidates)
    if miles is None:
        lat1, lon1 = np.radians(subject["latitude"]), np.radians(subject["longitude"])
        lat2, lon2 = np.radians(candidates["latitude"].to_numpy(float)), np.radians(candidates["longitude"].to_numpy(float))
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        miles = 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1))) / METERS_PER_MILE
    miles = np.asarray(miles, float)

    scores = {"location_score": np.clip(1 - miles / SCALE["location_miles"], 0, 1)}
    units = candidates["units_seen"].to_numpy(float)
    scores["size_score"] = np.clip(1 - np.abs(units - float(subject["units_seen"])) / SCALE["size_units"], 0, 1)
    years = candidates["year_built"].to_numpy(float)
    scores["vintage_score"] = np.clip(1 - np.abs(years - float(subject["year_built"])) / SCALE["vintage_years"], 0, 1)

    amenities = np.full(n, np.nan)
    if subject_amenities is not None and candidate_amenities is not None:
        cand = np.asarray(candidate_amenities, float)
        known = ~np.isnan(cand).any(axis=1)
        s = np.asarray(subject_amenities, float)
        inter = np.nan_to_num(cand) @ s
        union = s.sum() + np.nan_to_num(cand).sum(axis=1) - inter
        ok = known & (union > 0)
        amenities[ok] = inter[ok] / union[ok]
    scores["amenities_score"] = amenities

    parts = {"location": scores["location_score"], "size": scores["size_score"],
             "vintage": scores["vintage_score"], "amenities": scores["amenities_score"],
             "quality": np.full(n, np.nan)}
    matrix = np.column_stack([parts[k] for k in weights])
    w = np.array([weights[k] for k in weights], float)
    present = np.isfinite(matrix)
    total_weight = (present * w).sum(axis=1)
    weighted = np.where(present, matrix, 0) @ w
    total = np.divide(weighted, total_weight, out=np.zeros(n), where=total_weight > 0)
    return total, scores


@dataclass
class CompFinder:
    """Selects comps for unit types from a fixed pool of candidate buildings.

    `profiles`: building_profiles() of the candidate buildings.
    `evidence`: floorplan_evidence() of the lookback window.
    Only candidates with at least one evidence listing are kept, since others can never match.
    The ranking of one subject building is cached, so call it with rows sorted by building.
    """
    profiles: pd.DataFrame
    evidence: dict
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    max_miles: float = 5.0
    sqft_band: float = 250.0
    n_comps: int = 10

    def __post_init__(self):
        active = {key[0] for key in self.evidence}
        pool = self.profiles[self.profiles.index.isin(active)]
        self.pool = pool[pool["latitude"].notna() & pool["longitude"].notna()]
        self.ids = self.pool.index.to_numpy()
        self.uru_types = self.pool["uru_type"].to_numpy(object)
        self.tags = [c for c in self.pool.columns if c.startswith("amenity__")]
        amen = self.pool[self.tags].to_numpy(np.float32, copy=True) if self.tags else np.zeros((len(self.pool), 0), np.float32)
        amen[~self.pool["has_amenity_info"].to_numpy(bool)] = np.nan
        self.amenities = amen
        self.tree = BallTree(np.radians(self.pool[["latitude", "longitude"]].to_numpy(float)), metric="haversine")
        plans = {}
        for cid, bedrooms, full_baths in self.evidence:
            plans.setdefault((bedrooms, full_baths), set()).add(cid)
        self.ids_with_plan = {k: np.array(sorted(v), dtype=self.ids.dtype) for k, v in plans.items()}
        self._cached_id, self._cached = None, None

    def ranked_candidates(self, subject_id, subject):
        """Candidates within max_miles with the same unit category, best similarity first.

        Returns a dict of arrays: community_id, distance_miles, similarity and the four scores.
        """
        if subject_id == self._cached_id:
            return self._cached
        ranked = {"community_id": self.ids[:0], "distance_miles": np.zeros(0), "similarity": np.zeros(0),
                  **{c: np.zeros(0) for c in SCORE_COLUMNS}}
        if pd.notna(subject["latitude"]) and pd.notna(subject["longitude"]):
            point = np.radians([[subject["latitude"], subject["longitude"]]])
            idx, dist = self.tree.query_radius(point, r=self.max_miles * METERS_PER_MILE / EARTH_R,
                                               return_distance=True)
            idx, dist = idx[0], dist[0]
            keep = self.ids[idx] != subject_id
            if pd.notna(subject.get("uru_type")):
                keep &= self.uru_types[idx] == subject["uru_type"]
            idx, miles = idx[keep], dist[keep] * EARTH_R / METERS_PER_MILE
            subject_amen = None
            if self.tags and bool(subject.get("has_amenity_info", False)):
                subject_amen = subject[self.tags].to_numpy(np.float32)
            total, scores = similarity_scores(subject, self.pool.iloc[idx], subject_amen, self.amenities[idx],
                                              miles, self.weights)
            order = np.lexsort((self.ids[idx], -total))   # best similarity first, ties by id
            ranked = {"community_id": self.ids[idx][order], "distance_miles": miles[order],
                      "similarity": total[order], **{c: v[order] for c, v in scores.items()}}
        self._cached_id, self._cached = subject_id, ranked
        return ranked

    def select(self, subject_id, subject, bedrooms, full_baths, square_feet):
        """Top comps for one unit type, with their matched floor-plan evidence.

        Returns a DataFrame (rank, community_id, community_name, distance_miles, similarity, the
        four scores, year_built, units_seen, matched_listings, median_rent_per_sqft,
        median_matched_sqft); empty when no candidate has a matching floor plan.
        """
        ranked = self.ranked_candidates(subject_id, subject)
        with_plan = self.ids_with_plan.get((bedrooms, full_baths))
        if with_plan is None or not np.isfinite(square_feet):
            return _empty_comps()
        low, high = square_feet - self.sqft_band / 2, square_feet + self.sqft_band / 2
        picked, extra = [], []
        for pos in np.flatnonzero(np.isin(ranked["community_id"], with_plan)):
            sqft, psf = self.evidence[(ranked["community_id"][pos], bedrooms, full_baths)]
            lo, hi = np.searchsorted(sqft, low, "left"), np.searchsorted(sqft, high, "right")
            if hi <= lo:
                continue
            picked.append(pos)
            extra.append((hi - lo, float(np.median(psf[lo:hi])), float(np.median(sqft[lo:hi]))))
            if len(picked) >= self.n_comps:
                break
        if not picked:
            return _empty_comps()
        comps = pd.DataFrame({k: v[picked] for k, v in ranked.items()})
        info = self.pool.loc[comps["community_id"], ["community_name", "year_built", "units_seen"]]
        for col in info:
            comps[col] = info[col].to_numpy()
        comps["matched_listings"] = [e[0] for e in extra]
        comps["median_rent_per_sqft"] = [e[1] for e in extra]
        comps["median_matched_sqft"] = [e[2] for e in extra]
        comps.insert(0, "rank", np.arange(1, len(comps) + 1))
        return comps[COMP_COLUMNS]


COMP_COLUMNS = ["rank", "community_id", "community_name", "distance_miles", "similarity", *SCORE_COLUMNS,
                "year_built", "units_seen", "matched_listings", "median_rent_per_sqft", "median_matched_sqft"]


def _empty_comps():
    return pd.DataFrame({c: [] for c in COMP_COLUMNS})


def comp_estimates(finder, subjects, rows, keep_comps=False):
    """Comp baseline for many rows (listings or unit types).

    `subjects`: building profiles of the rows' buildings (index: community_id).
    `rows`: DataFrame with community_id, bedrooms, full_baths, square_feet.
    Returns a DataFrame aligned with `rows` (comp_baseline, evidence_count, n_comps) and, when
    `keep_comps`, a long table of the selected comps with a `row` column (the row's index label).
    """
    out = pd.DataFrame(index=rows.index, data={"comp_baseline": np.nan, "evidence_count": 0, "n_comps": 0})
    selected = []
    order = rows.sort_values("community_id", kind="mergesort")
    for label, r in zip(order.index, order[["community_id", "bedrooms", "full_baths", "square_feet"]].itertuples(index=False)):
        if r.community_id not in subjects.index:
            continue
        comps = finder.select(r.community_id, subjects.loc[r.community_id], r.bedrooms, r.full_baths, r.square_feet)
        estimate, evidence, n = comp_baseline(r.square_feet, comps)
        out.loc[label, ["comp_baseline", "evidence_count", "n_comps"]] = [estimate, evidence, n]
        if keep_comps and len(comps):
            selected.append(comps.assign(row=label))
    out[["evidence_count", "n_comps"]] = out[["evidence_count", "n_comps"]].astype(int)
    if keep_comps:
        long = pd.concat(selected, ignore_index=True) if selected else _empty_comps().assign(row=[])
        return out, long
    return out


def comp_baseline(subject_sqft, comps):
    """(estimate, evidence_count, n_comps): similarity-weighted rent per sq ft × square feet."""
    if comps is None or not len(comps) or not np.isfinite(subject_sqft):
        return np.nan, 0, 0
    w = comps["similarity"].to_numpy(float)
    psf = comps["median_rent_per_sqft"].to_numpy(float)
    ok = np.isfinite(psf) & (w > 0)
    if not ok.any():
        return np.nan, int(comps["matched_listings"].sum()), 0
    estimate = float(np.average(psf[ok], weights=w[ok]) * subject_sqft)
    return estimate, int(comps["matched_listings"].sum()), int(ok.sum())
