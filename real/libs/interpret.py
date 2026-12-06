"""Compact interpretation tables and plots for benchmark model comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from libs.market_rent import bedroom_group
from libs.paths import OUTPUTS
from libs.comp_features import COMP_COLS


def feature_group(column):
    if column in {"bedrooms", "full_baths", "half_baths", "square_feet"}: return "size"
    if column in {"year_built", "uru_type", "n_photos"} or column.startswith("top_down_"): return "building"
    map_prefixes = ("hospitals_", "pharmacies_", "supermarkets_", "convenience_stores_", "restaurants_",
                    "cafes_", "banks_", "atms_", "parks_", "public_transport_", "nearest_")
    if column in {"address_zip", "address_city", "dist_downtown_km", "latitude", "longitude"} or column.startswith("map_") or column.startswith(map_prefixes): return "location"
    if column.startswith("amenity__") or column == "n_amenities": return "amenities"
    if column in {"listing_year", "listing_month"}: return "time"
    if column in COMP_COLS: return "comps"
    if column == "median_hh_income": return "income"
    return "other"


def _mdape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.median(np.abs(p-y) / y) * 100)


def grouped_permutation_importance(predict, X, y, groups, n_repeats=3, seed=710):
    baseline = _mdape(y, predict(X))
    rng = np.random.default_rng(seed)
    rows = []
    for group, cols in groups.items():
        cols = list(cols)
        deltas = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            shuffled = X.copy()
            shuffled.loc[:, cols] = X.iloc[perm][cols].to_numpy()
            deltas.append(_mdape(y, predict(shuffled)) - baseline)
        rows.append({"group": group, "n_columns": len(cols), "mdape_increase_pp": float(np.mean(deltas)), "std": float(np.std(deltas, ddof=1)) if len(deltas)>1 else 0.0})
    return pd.DataFrame(rows).sort_values("mdape_increase_pp", ascending=False).reset_index(drop=True)


def _segments(rows):
    beds = bedroom_group(rows.bedrooms)
    yield "bedrooms", pd.Series(beds, index=rows.index)
    rent = pd.to_numeric(rows.rent_amount)
    yield "asking rent", pd.Series(pd.cut(rent, [-np.inf,1200,1600,2000,2800,np.inf], right=False,
        labels=["under $1,200", "$1,200–1,599", "$1,600–1,999", "$2,000–2,799", "$2,800 and over"]).astype(str), index=rows.index)
    # Dwellsy stores plain city names and two-letter state codes ("Chicago", "IL").
    city = rows.address_city.astype("string").str.strip().str.lower()
    state = rows.address_state.astype("string").str.strip().str.upper()
    area = np.select([(city.eq("chicago") & state.eq("IL")).fillna(False).to_numpy(bool),
                      state.eq("IL").fillna(False).to_numpy(bool), state.eq("IN").fillna(False).to_numpy(bool),
                      state.eq("WI").fillna(False).to_numpy(bool)],
                     ["Chicago", "Illinois suburbs", "Indiana", "Wisconsin"], default="Other")
    yield "area", pd.Series(area, index=rows.index)
    if "has_comps" in rows:
        yield "comps", pd.Series(np.where(rows.has_comps.astype(bool), "with comps", "without comps"), index=rows.index)
    if "building_units" in rows:
        units = pd.to_numeric(rows.building_units, errors="coerce")
    elif "uru_id" in rows and "community_id" in rows:
        units = rows.groupby("community_id").uru_id.transform("nunique")
    else:
        units = pd.Series(np.nan, index=rows.index)
    group = pd.cut(units, [0,5,21,np.inf], right=False, labels=["1–4", "5–20", "21+"]).astype(object)
    yield "building size", pd.Series(group, index=rows.index)


SEGMENT_ORDER = ["0", "1", "2", "3", "4+",
                 "under $1,200", "$1,200–1,599", "$1,600–1,999", "$2,000–2,799", "$2,800 and over",
                 "Chicago", "Illinois suburbs", "Indiana", "Wisconsin", "Other",
                 "with comps", "without comps", "1–4", "5–20", "21+"]


def segment_table(test_rows, predicted):
    p = np.asarray(predicted, float)
    y = test_rows.rent_amount.to_numpy(float)
    err_pct = (p-y)/y*100
    records=[]
    for dimension, labels in _segments(test_rows):
        present = [v for v in pd.unique(labels) if pd.notna(v)]
        for label in sorted(present, key=lambda v: SEGMENT_ORDER.index(v) if v in SEGMENT_ORDER else len(SEGMENT_ORDER)):
            mask = labels.eq(label).to_numpy() & pd.notna(labels).to_numpy()
            if not mask.any(): continue
            records.append({"segment": dimension, "value": label, "listings": int(mask.sum()),
                "mdape": _mdape(y[mask],p[mask]), "within_10": float((np.abs(err_pct[mask])<=10).mean()*100),
                "median_signed_error_pct": float(np.median(err_pct[mask])), "mae": float(mean_absolute_error(y[mask],p[mask]))})
    return pd.DataFrame(records)


def pick_examples(test_rows, predicted):
    rows=test_rows.copy(); rows["predicted"]=np.asarray(predicted,float); rows["actual"]=rows.rent_amount
    rows["error %"]=(rows.predicted-rows.actual)/rows.actual*100
    rows["abs_error"]=abs(rows.predicted-rows.actual)
    rows=rows[rows.has_comps.astype(bool)].copy()
    if rows.empty: return pd.DataFrame(columns=["community_name","address_city","bedrooms","full_baths","square_feet","year_built","comp_baseline","comp_n","comp_mean_miles","predicted","actual","error %"])
    chosen=[rows.iloc[(rows.abs_error-rows.abs_error.median()).abs().argmin()]]
    for q in [.1,.9]:
        target=rows["error %"].quantile(q)
        chosen.append(rows.iloc[(rows["error %"]-target).abs().argmin()])
    return pd.DataFrame(chosen)[["community_name","address_city","bedrooms","full_baths","square_feet","year_built","comp_baseline","comp_n","comp_mean_miles","predicted","actual","error %"]].reset_index(drop=True)


def plot_importance(table, output_dir=None, filename="chicago_feature_groups.png", title=None):
    import matplotlib.pyplot as plt
    dest=Path(output_dir or OUTPUTS/"model_comparison"); dest.mkdir(parents=True,exist_ok=True)
    t=table.sort_values("mdape_increase_pp")
    fig,ax=plt.subplots(figsize=(8,max(3,.45*len(t))))
    bars=ax.barh(t.group,t.mdape_increase_pp,color="#3977a8")
    ax.bar_label(bars,fmt="%.2f",padding=3); ax.set_xlabel("MdAPE increase (percentage points)")
    ax.set_xlim(0, max(t.mdape_increase_pp.max(), 0) * 1.15 or 1)
    ax.set_title(title or "How much the error grows when a feature group is shuffled (validation rows)")
    fig.tight_layout(); path=dest/filename; fig.savefig(path,dpi=200); plt.close(fig); return path


def plot_predicted_vs_actual(actual, predicted, output_dir=None):
    import matplotlib.pyplot as plt
    dest=Path(output_dir or OUTPUTS/"model_comparison"); dest.mkdir(parents=True,exist_ok=True)
    y,p=np.asarray(actual,float),np.asarray(predicted,float); e=(p-y)/y*100
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.5))
    ax1.scatter(y,p,s=8,alpha=.2); lo=max(1,min(y.min(),p.min())); hi=max(y.max(),p.max()); ax1.plot([lo,hi],[lo,hi],color="black",lw=1)
    ax1.set(xscale="log",yscale="log",xlabel="Actual rent ($)",ylabel="Predicted rent ($)")
    ax2.hist(np.clip(e,-60,60),bins=40,color="#3977a8",alpha=.8); ax2.axvline(0,color="black"); ax2.axvline(-10,color="gray",ls="--"); ax2.axvline(10,color="gray",ls="--"); ax2.set(xlabel="Error (%)",ylabel="Listings")
    fig.tight_layout(); path=dest/"chicago_predicted_vs_actual.png"; fig.savefig(path,dpi=200); plt.close(fig); return path


def bootstrap_mdape_difference(actual, pred_a, pred_b, buildings, n_boot=1000, seed=710):
    """MdAPE of A minus MdAPE of B (points) with a 95% interval from resampling whole buildings.

    Listings of one building share errors, so the buildings, not the listings, are resampled.
    Negative values mean A is more accurate.
    """
    y = np.asarray(actual, float)
    ape_a = np.abs(np.asarray(pred_a, float) - y) / y
    ape_b = np.abs(np.asarray(pred_b, float) - y) / y
    codes, uniques = pd.factorize(pd.Series(buildings).to_numpy())
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        idx = np.concatenate([order[starts[k]:starts[k + 1]] for k in pick])
        diffs[i] = 100 * (np.median(ape_a[idx]) - np.median(ape_b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference_pp": 100 * (np.median(ape_a) - np.median(ape_b)), "low_pp": low, "high_pp": high}
