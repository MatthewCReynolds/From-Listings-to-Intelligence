"""Shared Chicago hidden-building benchmark and leaderboard."""
from datetime import date
import re

import numpy as np
import pandas as pd

from libs.market_rent import bedroom_group
from libs.paths import OUTPUTS

SEED = 42
CUTOFF = pd.Timestamp("2026-04-01")
END = pd.Timestamp("2026-10-01")
BENCH = OUTPUTS / "benchmark"
BUILDINGS_FILE = "chicago_split_buildings.csv"
TEST_FILE = "chicago_test_listings.csv"
CAL_FILE = "chicago_cal_listings.csv"
COMPS_FILE = "chicago_test_comps.csv"


def assign_buildings(df):
    ids = np.sort(df["community_id"].dropna().unique())
    ids = np.random.default_rng(SEED).permutation(ids)
    n_train, n_cal = int(0.6 * len(ids)), int(0.2 * len(ids))
    return pd.DataFrame({"community_id": ids,
                         "split": np.select([np.arange(len(ids)) < n_train,
                                              np.arange(len(ids)) < n_train + n_cal],
                                             ["train", "cal"], default="test")})


def _created(df):
    col = "created" if "created" in df else "creation_time"
    return pd.to_datetime(df[col], errors="coerce")


def split_rows(df, buildings):
    created = _created(df)
    labels = df["community_id"].map(buildings.set_index("community_id")["split"])
    out = pd.Series("unused", index=df.index, dtype="object")
    out.loc[labels.eq("train") & created.lt(CUTOFF)] = "train"
    active = created.ge(CUTOFF) & created.lt(END)
    out.loc[labels.eq("cal") & active] = "cal"
    out.loc[labels.eq("test") & active] = "test"
    return out


def train_mask(df):
    buildings = pd.read_csv(BENCH / BUILDINGS_FILE)
    return split_rows(df, buildings).eq("train")


def load_test():
    return pd.read_csv(BENCH / TEST_FILE)


def load_cal():
    return pd.read_csv(BENCH / CAL_FILE)


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "-", str(value).strip().lower()).strip("-") or "model"


def score(predictions, model, owner="", notes="", allow_partial=False):
    if isinstance(predictions, (str, bytes)) or hasattr(predictions, "__fspath__"):
        predictions = pd.read_csv(predictions)
    p = predictions.copy()
    required = {"listing_id", "predicted_rent"}
    if not required.issubset(p):
        raise ValueError("predictions must contain listing_id and predicted_rent columns")
    test = load_test()
    ids = test["listing_id"]
    if p["listing_id"].duplicated().any():
        raise ValueError("predictions contain duplicated listing_id values")
    extras = ~p["listing_id"].isin(ids)
    if extras.any():
        raise ValueError("predictions contain listing IDs that are not test listings")
    missing = ~ids.isin(p["listing_id"])
    if missing.any() and not allow_partial:
        raise ValueError(f"predictions are missing {int(missing.sum())} test listings")
    p["predicted_rent"] = pd.to_numeric(p["predicted_rent"], errors="coerce")
    if p["predicted_rent"].isna().any() or (~np.isfinite(p["predicted_rent"])).any() or (p["predicted_rent"] <= 0).any():
        raise ValueError("every predicted_rent must be a finite positive number")
    actual = test.merge(p, on="listing_id", how="inner", validate="one_to_one")
    if actual.empty:
        raise ValueError("no test listings were provided")
    err = actual["predicted_rent"] - actual["rent_amount"]
    ape = err.abs() / actual["rent_amount"]
    comps_path = BENCH / COMPS_FILE
    comps = pd.read_csv(comps_path) if comps_path.exists() else pd.DataFrame(columns=["listing_id", "comp_baseline"])
    common = actual.merge(comps, on="listing_id", how="inner")
    total_ss = float(np.sum((actual["rent_amount"] - actual["rent_amount"].mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / total_ss) if total_ss > 0 else np.nan
    row = {"model": model, "owner": owner, "notes": notes,
           "n_scored": len(actual), "coverage": 100 * len(actual) / len(test),
           "mdape": 100 * ape.median(), "mae": float(err.abs().mean()),
           "rmse": float(np.sqrt(np.mean(err ** 2))),
           "r2": r2,
           "within_10": 100 * (ape <= .10).mean(),
           "mdape_with_comps": (100 * ((common["predicted_rent"] - common["rent_amount"]).abs() /
                                        common["rent_amount"]).median() if len(common) else np.nan),
           "scored_at": date.today().isoformat()}
    beds = bedroom_group(actual["bedrooms"])
    for group in ["0", "1", "2", "3", "4+"]:
        vals = ape.to_numpy()[beds == group]
        row[f"mdape_{group.replace('+', 'plus')}"] = 100 * float(np.median(vals)) if len(vals) else np.nan
    dest = BENCH / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    p.to_csv(dest / f"{_slug(model)}.csv", index=False)
    BENCH.mkdir(parents=True, exist_ok=True)
    leaderboard = BENCH / "leaderboard.csv"
    old = pd.read_csv(leaderboard) if leaderboard.exists() else pd.DataFrame()
    old = old[old["model"].ne(model)] if "model" in old else old
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).sort_values("mdape").to_csv(leaderboard, index=False)
    return row
