"""Build listing features and the exclusion funnel used for variable scoring.

Functions: load, clean, derive, map_features, grain_and_ratio, build_funnel, and
build_features. Cleaning and derived variables follow the variable scoring rules.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from libs.real_data import raw_file
from libs.geo import CATEGORY_TAGS, EARTH_R, SEARCH_RADII, load_pois, AREAS

from libs.scoring import log
TARGET, GROUP = "rent_amount", "community_id"
SAMPLE = 300_000
ID_CARDINALITY, MAX_LEVELS, MIN_TAG_ROWS = 0.20, 5_000, 50
DOWNTOWN = {"chicago": (41.8781, -87.6298), "dc": (38.8977, -77.0365)}   # the Loop; the White House

KEYS = ["dwellsy_address_id", "address1_id", "address2_id", "data_source_external_id", "listing_id",
        "community_id", "uru_id"]
STRINGS = ["community_name", "company_name", "address_1", "address_2", "address_city", "address_state",
           "address_zip", "address_country", "address_type", "msa_name", "uru_type"]
NUMBERS = ["top_down_community_count", "top_down_address1_count", "latitude", "longitude", "msa_code",
           "year_built", "bedrooms", "full_baths", "half_baths", "square_feet"]
FIXED = {   # columns excluded by meaning, not by a statistic
    "rent_amount": "target (y)",
    "listing_deposit": "leaks the target: equals the rent on 48.5% of listings with a deposit",
    "property_listing_status": "known only after listing",
    "deactivation_time": "known only after listing (used later for vacancy episodes)",
    "description": "free text: kept for Phase 2 concession extraction",
    "photos": "list of URLs: used as n_photos",
    "amenities": "list of tags: used as one flag per tag and n_amenities",
    "creation_time": "date: used as listing_year and listing_month",
    **{c: "raw copy of the address fields" for c in [
        "ss_raw_primary_number", "ss_raw_street_predirection", "ss_raw_street_name",
        "ss_raw_street_suffix", "ss_raw_street_postdirection", "ss_raw_secondary_designator",
        "ss_raw_secondary_number", "ss_raw_default_city_name", "ss_raw_state_abbreviation",
        "ss_raw_zipcode", "ss_raw_plus4_code"]},
}


def load(market="chicago", nrows=None):
    t = time.time()
    use = KEYS + STRINGS + NUMBERS + ["rent_amount", "listing_deposit", "creation_time",
                                      "deactivation_time", "amenities", "photos"]
    parts, tags = [], []
    reader = pd.read_csv(raw_file(market), usecols=use, chunksize=200_000, low_memory=False, nrows=nrows,
                         dtype={"address_zip": "string", "address_2": "string"})
    for chunk in reader:
        chunk["n_photos"] = chunk["photos"].str.count(";") + 1
        chunk["n_amenities"] = chunk["amenities"].str.count(";") + 1
        dummies = chunk["amenities"].str.get_dummies(sep="; ").astype("float32")
        dummies[chunk["amenities"].isna().to_numpy()] = np.nan
        tags.append(dummies.add_prefix("amenity__"))
        parts.append(chunk.drop(columns=["photos", "amenities"]))
    df = pd.concat(parts, ignore_index=True)
    flags = pd.concat(tags, ignore_index=True)
    known = df["n_amenities"].notna().to_numpy()
    flags.loc[known] = flags.loc[known].fillna(0)
    df = pd.concat([df, flags], axis=1)
    log(f"[{market}] read {len(df):,} listings and {flags.shape[1]} amenity tags in {time.time() - t:.0f}s")
    return df


def clean(df):
    n0 = len(df)
    rules = {}
    df = df[df["uru_id"].notna()]
    rules["no uru_id"] = n0 - len(df)
    before = len(df)
    df = df[~(df["bedrooms"] >= 9)]
    rules["9+ bedrooms (rooms for rent)"] = before - len(df)
    before = len(df)
    df = df[~(df[TARGET] < 300)]
    rules["rent under $300"] = before - len(df)
    df = df.copy()
    bad_sqft = (df["square_feet"] < 150) | (df["square_feet"] > 5000)
    rules["square feet < 150 or > 5,000 set to missing"] = int(bad_sqft.sum())
    df.loc[bad_sqft, "square_feet"] = np.nan
    bad_baths = df["full_baths"] > 10
    rules["full baths > 10 set to missing"] = int(bad_baths.sum())
    df.loc[bad_baths, "full_baths"] = np.nan
    df["half_baths"] = df["half_baths"].fillna(0)
    return df.reset_index(drop=True), {k: int(v) for k, v in rules.items()}


def derive(df, market="chicago"):
    created = pd.to_datetime(df["creation_time"], errors="coerce")
    ended = pd.to_datetime(df["deactivation_time"], errors="coerce")
    df["listing_year"] = created.dt.year
    df["listing_month"] = created.dt.month
    df["days_listed"] = (ended - created).dt.total_seconds() / 86400
    df["year_built"] = pd.to_numeric(df["year_built"], errors="coerce")
    df["year_built_missing"] = df["year_built"].isna().astype("float32")
    lat0, lon0 = np.radians(DOWNTOWN[market])
    lat, lon = np.radians(df["latitude"]), np.radians(df["longitude"])
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    df["dist_downtown_km"] = 2 * EARTH_R * np.arcsin(np.sqrt(a)) / 1000
    return df


def map_features(df, market="chicago"):
    """Notebook 04's definitions, computed with a BallTree on unique coordinates."""
    pois = load_pois(market)
    west, south, east, north = AREAS[market]["bbox"]
    coords = df[["latitude", "longitude"]].drop_duplicates().dropna()
    inside = coords["longitude"].between(west, east) & coords["latitude"].between(south, north)
    coords = coords[inside].reset_index(drop=True)
    points = np.radians(coords.to_numpy())
    feats = pd.DataFrame(index=coords.index)
    for category in CATEGORY_TAGS:
        p = pois.loc[pois["category"].eq(category), ["lat", "lon"]].to_numpy()
        tree = BallTree(np.radians(p), metric="haversine")
        for radius in SEARCH_RADII:
            feats[f"{category}_{radius}m"] = tree.query_radius(points, r=radius / EARTH_R, count_only=True)
        feats[f"nearest_{category}_m"] = tree.query(points, k=1)[0][:, 0] * EARTH_R
    log(f"[{market}] map variables for {len(coords):,} locations from {len(pois):,} POIs "
        f"({(~inside).sum():,} locations outside the map box stay missing)")
    names = feats.columns.tolist()
    merged = df.merge(pd.concat([coords, feats], axis=1), on=["latitude", "longitude"], how="left")
    return merged, names


def grain_and_ratio(df, col):
    present = df[df[col].notna()]
    levels = int(present[col].nunique())
    per_building = present.groupby(GROUP)[col].nunique()
    building_level = bool(per_building.max() <= 1) if len(per_building) else True
    entities = int(present[GROUP].nunique()) if building_level else len(present)
    return levels, building_level, entities


def build_funnel(df, tag_cols, map_cols):
    rows = []

    def add(feature, kind, group, reason="", n_levels=np.nan):
        complete = round(100 * df[feature].notna().mean(), 2) if feature in df else np.nan
        rows.append(dict(feature=feature, type=kind, source_table=group, completeness_pct=complete,
                         n_levels=n_levels, x_status="excluded" if reason else "candidate", reason=reason))

    for c in KEYS:
        add(c, "key", "export", "join key / ID")
    for c, why in FIXED.items():
        add(c, "number" if c in ("rent_amount", "listing_deposit") else "other", "export", why)
    add("days_listed", "number", "derived", "known only after listing")
    for c in NUMBERS:
        s = df[c]
        reason = "empty" if s.notna().sum() == 0 else "constant" if s.nunique() <= 1 else ""
        add(c, "number", "export", reason)
    for c in STRINGS:
        levels, building_level, entities = grain_and_ratio(df, c)
        ratio = levels / entities if entities else 0
        if levels <= 1:
            reason = "constant"
        elif ratio > ID_CARDINALITY or levels > MAX_LEVELS:
            unit = "buildings" if building_level else "rows"
            reason = f"identifier ({levels:,} levels; {ratio:.0%} of {entities:,} {unit} distinct)"
        else:
            reason = ""
        add(c, "string", "export", reason, levels)
    for c in ["listing_year", "listing_month", "n_amenities", "n_photos", "dist_downtown_km"]:
        add(c, "number", "derived")
    add("year_built_missing", "flag", "derived")
    for c in tag_cols:
        n = int(df[c].sum())
        add(c, "flag", "amenity", "" if n >= MIN_TAG_ROWS else f"tag on {n} listings (< {MIN_TAG_ROWS})")
    for c in map_cols:
        add(c, "number", "map (OpenStreetMap)")
    return pd.DataFrame(rows).set_index("feature")



def build_features(market="chicago", nrows=None):
    df = load(market, nrows=nrows)
    df, rules = clean(df)
    log(f"[{market}] cleaning: {rules}; {len(df):,} listings left")
    df = derive(df, market=market)
    df, map_cols = map_features(df, market=market)
    tag_cols = [c for c in df.columns if c.startswith("amenity__")]
    table = build_funnel(df, tag_cols, map_cols)
    return df, table, map_cols, tag_cols, rules
