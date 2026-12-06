"""Model, 80% range and reasons for the Chicago market-rent table (notebook 11).

- **Model**: gradient boosting (`HistGradientBoostingRegressor`) on rent in dollars, with the
  variables marked `strict_keep` by variable scoring (`outputs/feature_selection/`). ZIP and city
  enter as their rank by median training rent (see `prepare_X`).
- **Range**: split-conformal. On buildings the model never saw, take the 10th and 90th percentile
  of actual ÷ predicted rent per bedroom group; the range is the estimate × those two ratios.
- **Unit types**: one row per building × bedrooms × full baths × square-foot band, from the
  listings of the lookback window; features come from the type's most recent listing.
- **Reasons**, two kinds:
  - `shap_reasons`: SHAP values, i.e. how much each variable moves this estimate away from the
    model's average estimate (the base value). Standard and additive: base + all SHAP = estimate.
  - `comps_reasons`: what the plan asks for, the estimate relative to the comps. For each group of
    variables (size, building age, amenities, location), re-predict the unit with each comp's values
    for that group; the effect is the estimate minus the similarity-weighted mean of those
    predictions. "Larger than comps (750 vs 680 sq ft): +$85" means the extra size adds $85.
    The group effects need not add up to the gap with the comp baseline (variables interact).
"""
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

MODEL_PARAMS = {"max_iter": 400, "learning_rate": 0.1}
NEVER_FEATURES = {"rent_amount", "listing_deposit", "days_listed", "community_id", "uru_id", "listing_id",
                  "dwellsy_address_id", "address1_id", "address2_id", "data_source_external_id"}
MIN_LEVEL_ROWS = 20                   # rarer ZIPs / cities share one code
BEDROOM_GROUPS = ["0", "1", "2", "3", "4+"]
MIN_GROUP_ROWS = 200                  # smaller bedroom groups use the pooled range
UNIT_KEYS = ["community_id", "bedrooms", "full_baths", "sqft_band"]


# --- data -----------------------------------------------------------------------------------------

def add_created(df):
    """Add `created` (listing creation time as a datetime) to the listings."""
    df["created"] = pd.to_datetime(df["creation_time"], errors="coerce")
    return df


def model_features(scores_csv):
    """Strict-keep variables from the scoring table: {"numbers": [...], "strings": [...]}."""
    table = pd.read_csv(scores_csv)
    table = table[table["strict_keep"].eq("keep") & ~table["feature"].isin(NEVER_FEATURES)]
    return {"numbers": table.loc[table["type"].ne("string"), "feature"].tolist(),
            "strings": table.loc[table["type"].eq("string"), "feature"].tolist()}


def prepare_X(df, features, encoders=None, target=None):
    """Model matrix, all floats.

    Text variables (ZIP, city) become numbers: each level's rank by median training rent
    (0 = cheapest). Levels with fewer than 20 training listings, missing values and levels unseen in
    training share one code between the middle ranks. Ordering by rent lets the trees group cheaper
    and dearer ZIPs with ordinary splits, and keeps every variable numeric, which SHAP needs for
    exact explanations (SHAP 0.51 misreads scikit-learn's native categorical splits).
    Fit on training rows by passing `target` (their rents); pass the returned `encoders` for
    test or pricing rows.
    """
    fitting = encoders is None
    encoders = {} if fitting else encoders
    columns = {}
    for col in features["numbers"]:
        columns[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in features["strings"]:
        values = df[col].astype("string")
        if fitting:
            if target is None:
                raise ValueError("pass target (training rents) to fit the text encoders")
            stats = (pd.DataFrame({"level": values, "rent": np.asarray(target, float)}).dropna()
                     .groupby("level")["rent"].agg(["median", "size"]))
            stats = stats[stats["size"] >= MIN_LEVEL_ROWS].sort_values("median", kind="mergesort")
            encoders[col] = stats.index.tolist()
        columns[col] = values.map(_codes(encoders[col])).astype(float).fillna(_other_code(encoders[col]))
    return pd.DataFrame(columns, index=df.index), encoders


def _codes(levels):
    return pd.Series(np.arange(len(levels), dtype=float), index=levels)


def _other_code(levels):
    return len(levels) / 2 - 0.25          # never a whole number, so never a real level


def readable(X, encoders):
    """Copy of X with text variables decoded back to their labels ("other" for the shared code)."""
    out = X.astype(object)
    for col, levels in encoders.items():
        if col in out:
            out[col] = [levels[int(c)] if float(c).is_integer() and 0 <= c < len(levels) else "other"
                        for c in X[col].to_numpy()]
    return out


MONOTONE_UP = ("square_feet", "bedrooms", "full_baths", "half_baths")   # more never lowers the estimate


def train_model(X, y, seed=42, monotone=True):
    """Gradient boosting on rent. With `monotone`, the estimate cannot fall as square feet,
    bedrooms or baths rise (all else equal), so size reasons always point the sensible way."""
    cst = {c: 1 for c in MONOTONE_UP if c in X.columns} if monotone else None
    model = HistGradientBoostingRegressor(**MODEL_PARAMS, monotonic_cst=cst, random_state=seed)
    return model.fit(X, np.asarray(y, float))


def unit_types(listings, start, end, band, pricing_month):
    """One row per unit type among listings created in [start, end).

    Unit type = community_id × bedrooms × full_baths × sqft_band (floor(square feet / band) × band).
    Feature values come from the type's most recent listing, except square_feet (the type's median)
    and listing_year / listing_month (the pricing month). Adds n_listings_12m and median_asking_12m
    (the building's own asking rents for that type in the window, for comparison).
    """
    created = listings["created"]
    window = listings[(created >= pd.Timestamp(start)) & (created < pd.Timestamp(end))]
    window = window.dropna(subset=["community_id", "bedrooms", "full_baths", "square_feet"]).copy()
    window["sqft_band"] = (np.floor(window["square_feet"] / band) * band).astype(int)
    stats = window.groupby(UNIT_KEYS).agg(square_feet=("square_feet", "median"),
                                          n_listings_12m=("rent_amount", "size"),
                                          median_asking_12m=("rent_amount", "median"))
    latest = window.sort_values("created", kind="mergesort").drop_duplicates(UNIT_KEYS, keep="last")
    latest = latest.set_index(UNIT_KEYS).drop(columns=["square_feet"])
    types = latest.join(stats).reset_index()
    month = pd.Period(pricing_month, freq="M")
    types["listing_year"], types["listing_month"] = month.year, month.month
    return types


# --- range ----------------------------------------------------------------------------------------

def bedroom_group(bedrooms):
    beds = pd.to_numeric(pd.Series(bedrooms), errors="coerce").fillna(0).clip(lower=0, upper=4).astype(int)
    return beds.astype(str).replace("4", "4+").to_numpy()


def fit_range(actual, predicted, bedrooms, q_low=0.10, q_high=0.90):
    """Ratios actual ÷ predicted at q_low and q_high, per bedroom group and pooled."""
    ratio = np.asarray(actual, float) / np.maximum(np.asarray(predicted, float), 1)
    groups = bedroom_group(bedrooms)
    ratios = {"pooled": [float(x) for x in np.quantile(ratio, [q_low, q_high])], "rows": {"pooled": len(ratio)}}
    for g in BEDROOM_GROUPS:
        r = ratio[groups == g]
        ratios["rows"][g] = len(r)
        if len(r) >= MIN_GROUP_ROWS:
            ratios[g] = [float(x) for x in np.quantile(r, [q_low, q_high])]
    return ratios


def apply_range(predicted, bedrooms, ratios):
    """(range_low, range_high) = estimate × the group's two ratios."""
    groups = bedroom_group(bedrooms)
    pairs = np.array([ratios.get(g, ratios["pooled"]) for g in groups]).reshape(-1, 2)
    p = np.asarray(predicted, float)
    return p * pairs[:, 0], p * pairs[:, 1]


# --- labels ---------------------------------------------------------------------------------------

LABELS = {
    "square_feet": "Square feet", "bedrooms": "Bedrooms", "full_baths": "Full baths", "half_baths": "Half baths",
    "address_zip": "ZIP", "address_city": "City", "year_built": "Year built",
    "year_built_missing": "Year built unknown", "dist_downtown_km": "Distance to downtown (km)",
    "listing_year": "Year (market trend)", "listing_month": "Month (season)", "n_photos": "Photos in listing",
    "n_amenities": "Amenities listed", "top_down_address1_count": "Listings at this address",
    "top_down_community_count": "Listings in this building", "latitude": "Latitude", "longitude": "Longitude",
}
POI_NAMES = {"restaurants": ("Restaurants", "restaurant"), "cafes": ("Cafes", "cafe"), "banks": ("Banks", "bank"),
             "atms": ("ATMs", "ATM"), "parks": ("Parks", "park"), "pharmacies": ("Pharmacies", "pharmacy"),
             "supermarkets": ("Supermarkets", "supermarket"), "hospitals": ("Hospitals", "hospital"),
             "convenience_stores": ("Convenience stores", "convenience store"),
             "public_transport": ("Transit stops", "transit stop")}


def label(name):
    """Readable name of a model variable."""
    if name in LABELS:
        return LABELS[name]
    if name.startswith("amenity__"):
        return "Amenity: " + name[len("amenity__"):]
    if name.startswith("nearest_") and name.endswith("_m"):
        poi = name[len("nearest_"):-2]
        return f"Nearest {POI_NAMES.get(poi, (poi, poi.replace('_', ' ')))[1]} (m)"
    for radius, text in [("_500m", "500 m"), ("_1000m", "1 km"), ("_1500m", "1.5 km")]:
        if name.endswith(radius):
            poi = name[: -len(radius)]
            return f"{POI_NAMES.get(poi, (poi.replace('_', ' ').title(), ''))[0]} within {text}"
    return name.replace("_", " ").capitalize()


def show_value(name, value):
    """Short text for a variable's value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if name.startswith("amenity__") or name == "year_built_missing":
        return "yes" if float(value) > 0 else "no"
    if isinstance(value, (int, float, np.number)):
        value = float(value)
        if name == "dist_downtown_km":
            return f"{value:.1f}"
        if "year" in name:
            return f"{value:.0f}"
        return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:.1f}"
    return str(value)


def money(x):
    return f"{'+' if x >= 0 else '−'}${abs(x):,.0f}"


# --- SHAP reasons ---------------------------------------------------------------------------------

def shap_values(model, X):
    """SHAP values of every row and the base value (the model's average estimate).

    Checks that base + the row's SHAP values = the model's estimate, to the dollar.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer(X, check_additivity=False).values
    base = float(np.ravel(explainer.expected_value)[0])
    gap = np.abs(base + values.sum(axis=1) - model.predict(X))
    if gap.max() > 1.0:
        raise ValueError(f"SHAP values do not add up to the estimate (max gap ${gap.max():,.2f})")
    return values, base


TIME_VARIABLES = ("listing_year", "listing_month")   # the same for every row of one pricing month


def format_reasons(values, X, n=4, skip=TIME_VARIABLES):
    """Text with the n largest SHAP contributions of each row, e.g. "Square feet (750): +$85".

    Pass readable(X, encoders) so ZIP and city show their labels. Variables in `skip` (the pricing
    month) are left out: they are the same for every row, so they only move the starting point.
    """
    reasons = []
    names = list(X.columns)
    usable = np.array([c not in skip for c in names])
    for i, row in enumerate(values):
        top = np.argsort(-np.where(usable, np.abs(row), -1), kind="mergesort")[:n]
        reasons.append("; ".join(f"{label(names[j])} ({show_value(names[j], X.iat[i, j])}): {money(row[j])}"
                                 for j in top))
    return reasons


# --- comps reasons --------------------------------------------------------------------------------

def reason_groups(columns, map_cols=()):
    """Model variables compared with comps, by group (only those present in `columns`)."""
    columns = list(columns)
    groups = {
        "size": ["square_feet"],
        "building age": ["year_built", "year_built_missing"],
        "amenities": [c for c in columns if c.startswith("amenity__")] + ["n_amenities"],
        "location": ["latitude", "longitude", "address_zip", "address_city", "dist_downtown_km", *map_cols],
    }
    return {g: [c for c in cols if c in columns] for g, cols in groups.items() if any(c in columns for c in cols)}


GROUP_KEY = {"building age": "year_built", "amenities": "n_amenities"}   # comps missing it are not compared


def _weighted_median(values, weights, rows):
    frame = pd.DataFrame({"row": rows, "v": values, "w": weights}).dropna()
    frame = frame.sort_values(["row", "v"], kind="mergesort")
    frame["cum"] = frame.groupby("row")["w"].cumsum()
    half = frame.groupby("row")["w"].transform("sum") / 2
    return frame[frame["cum"] >= half].groupby("row")["v"].first()


def comps_reasons(model, X, pairs, comp_X, groups, min_effect=10.0):
    """Effect of each group of variables relative to the comps, and the text for it.

    X: model rows of the unit types (one row per unit type).
    pairs: one row per (unit type, comp): `row` (label in X.index), `community_id` of the comp,
           `similarity`, `distance_miles`, `median_matched_sqft`.
    comp_X: model rows of the comp buildings (index community_id; their most recent listing).
    groups: reason_groups().
    Returns (effects DataFrame indexed like X with one column per group, list of texts).
    """
    estimate = pd.Series(model.predict(X), index=X.index)
    rows = pairs["row"].to_numpy()
    weights = pairs["similarity"].to_numpy(float)
    repeated = X.loc[rows].reset_index(drop=True)
    comp_rows = comp_X.loc[pairs["community_id"].to_numpy()].reset_index(drop=True)
    effects = pd.DataFrame(index=X.index)
    for group, cols in groups.items():
        alt = repeated.copy()
        if group == "size":
            alt["square_feet"] = pairs["median_matched_sqft"].to_numpy(float)
        else:
            key = GROUP_KEY.get(group)
            known = comp_rows[key].notna().to_numpy() if key in comp_rows else np.ones(len(alt), bool)
            for col in cols:
                alt.loc[known, col] = comp_rows.loc[known, col]
        predicted = pd.Series(model.predict(alt) * weights).groupby(rows).sum() / pd.Series(weights).groupby(rows).sum()
        effects[group] = estimate - predicted.reindex(X.index)

    typical = {
        "size": _weighted_median(pairs["median_matched_sqft"].to_numpy(float), weights, rows),
        "building age": _weighted_median(comp_rows["year_built"].to_numpy(float), weights, rows)
        if "year_built" in comp_rows else None,
        "amenities": _weighted_median(comp_rows["n_amenities"].to_numpy(float), weights, rows)
        if "n_amenities" in comp_rows else None,
        "miles": pd.Series(pairs["distance_miles"].to_numpy(float) * weights).groupby(rows).sum()
        / pd.Series(weights).groupby(rows).sum(),
    }
    texts = []
    for label_, effect in effects.iterrows():
        parts = []
        for group in effect.abs().sort_values(ascending=False).index:
            e = effect[group]
            if not np.isfinite(e) or abs(e) < min_effect:
                continue
            parts.append(_reason_text(group, e, X.loc[label_], typical, label_))
        texts.append("; ".join(parts))
    return effects, texts


def _reason_text(group, effect, unit, typical, row):
    def comp_value(key):
        series = typical.get(key)
        return series.get(row, np.nan) if series is not None else np.nan

    if group == "size":
        mine, theirs = unit["square_feet"], comp_value("size")
        word = "Larger than" if mine > theirs else "Smaller than" if mine < theirs else "Size vs"
        return f"{word} comps ({mine:,.0f} vs {theirs:,.0f} sq ft): {money(effect)}"
    if group == "building age":
        mine, theirs = unit.get("year_built", np.nan), comp_value("building age")
        if not np.isfinite(theirs):
            return f"Building age vs comps: {money(effect)}"
        if not np.isfinite(mine):
            return f"Year built unknown (comps {theirs:.0f}): {money(effect)}"
        word = "Newer than" if mine > theirs else "Older than" if mine < theirs else "Age vs"
        if (mine - theirs) * effect < 0:          # older buildings can rent for more in Chicago
            word = "Age vs"
        return f"{word} comps (built {mine:.0f} vs {theirs:.0f}): {money(effect)}"
    if group == "amenities":
        mine, theirs = unit.get("n_amenities", np.nan), comp_value("amenities")
        if np.isfinite(mine) and np.isfinite(theirs):
            word = "More amenities than" if mine > theirs else "Fewer amenities than" if mine < theirs else "Amenities vs"
            if (mine - theirs) * effect < 0:      # e.g. fewer amenities but the more valuable ones
                word = "Amenity mix vs"
            return f"{word} comps ({mine:.0f} vs {theirs:.0f} listed): {money(effect)}"
        if np.isfinite(theirs):
            return f"No amenity list (comps list {theirs:.0f}): {money(effect)}"
        return f"Amenities vs comps: {money(effect)}"
    return f"Location vs comps (comps {comp_value('miles'):.1f} mi away on average): {money(effect)}"


# --- version and model card -----------------------------------------------------------------------

def model_version(features, params, cutoff):
    """chicago-gb-<cutoff YYYYMM>-<hash of features, parameters and cutoff>."""
    raw = json.dumps({"features": features, "params": params, "cutoff": str(cutoff)}, sort_keys=True, default=str)
    return f"chicago-gb-{pd.Timestamp(cutoff):%Y%m}-{hashlib.sha1(raw.encode()).hexdigest()[:8]}"


def model_card(**fields):
    return {"created_date": date.today().isoformat(), **fields}
