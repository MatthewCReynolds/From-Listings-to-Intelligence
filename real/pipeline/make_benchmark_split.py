"""Build the frozen shared Chicago hidden-building benchmark and reference scores."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from libs.benchmark import (BENCH, BUILDINGS_FILE, CAL_FILE, CUTOFF, COMPS_FILE, END, TEST_FILE,
                           assign_buildings, score, split_rows)
from libs.comps import CompFinder, building_profiles, comp_estimates, floorplan_evidence
from libs.listing_features import build_features
from libs.market_rent import add_created, model_features, prepare_X, train_model
from libs.paths import OUTPUTS, PROCESSED

LOOKBACK_MONTHS = 12
SQFT_BAND = 250
MAX_COMP_MILES = 5.0
N_COMPS = 10
WEIGHTS = {"location": 0.35, "quality": 0.25, "size": 0.15, "vintage": 0.10, "amenities": 0.15}
SEED = 42
SCORES = OUTPUTS / "feature_selection" / "chicago_variable_scores.csv"


def main():
    started = time.time()
    df, _, _, _, _ = build_features("chicago")
    df = add_created(df)
    df = df[df["created"].notna() & df["rent_amount"].notna()].copy()
    buildings = assign_buildings(df)
    labels = split_rows(df, buildings)
    BENCH.mkdir(parents=True, exist_ok=True)
    buildings.to_csv(BENCH / BUILDINGS_FILE, index=False)
    fields = ["listing_id", "community_id", "created", "bedrooms", "full_baths", "square_feet", "rent_amount"]
    test = df.loc[labels.eq("test"), fields].copy()
    cal = df.loc[labels.eq("cal"), fields].copy()
    test.to_csv(BENCH / TEST_FILE, index=False)
    cal.to_csv(BENCH / CAL_FILE, index=False)
    print(f"Train buildings: {int(buildings['split'].eq('train').sum()):,}; calibration buildings: "
          f"{int(buildings['split'].eq('cal').sum()):,}; test buildings: {int(buildings['split'].eq('test').sum()):,}")
    print(f"Test: {len(test):,} listings / {test.community_id.nunique():,} buildings; cal: {len(cal):,}")

    features = model_features(SCORES)
    model_cols = features["numbers"] + features["strings"]
    keep = list(dict.fromkeys(["listing_id", "community_id", "community_name", "uru_id", "uru_type",
        "latitude", "longitude", "year_built", "n_amenities", "bedrooms", "full_baths", "square_feet",
        "rent_amount", "created", "creation_time", *model_cols,
        *[c for c in df.columns if c.startswith("amenity__")]]))
    df = df[[c for c in keep if c in df]].copy()
    train = df.loc[labels.reindex(df.index).eq("train")].copy()
    # Training and comp evidence are strictly pre-cutoff; no calibration or test rents enter fitting.
    train = train[train.created.lt(CUTOFF)]
    X_train, encoders = prepare_X(train, features, target=train.rent_amount)
    model = train_model(X_train, train.rent_amount, SEED)
    # Retrieve the exact feature rows by listing_id to preserve notebook 11's feature engineering.
    test_features = test[["listing_id"]].merge(df, on="listing_id", how="left", validate="one_to_one")
    prediction = model.predict(prepare_X(test_features, features, encoders)[0])
    model_frame = pd.DataFrame({"listing_id": test.listing_id.to_numpy(), "predicted_rent": prediction})

    lookback_start = CUTOFF - pd.DateOffset(months=LOOKBACK_MONTHS)
    comp_pool = df[df.community_id.isin(buildings.loc[buildings.split.eq("train"), "community_id"])].copy()
    profiles = building_profiles(comp_pool, before=CUTOFF)
    evidence = floorplan_evidence(comp_pool, lookback_start, CUTOFF)
    finder = CompFinder(profiles, evidence, WEIGHTS, MAX_COMP_MILES, SQFT_BAND, N_COMPS)
    subjects = building_profiles(df[df.created.lt(END)], before=END)
    test_rows = test[["listing_id", "community_id", "bedrooms", "full_baths", "square_feet"]].set_index("listing_id")
    comps = comp_estimates(finder, subjects, test_rows)
    comps_ref = comps[["comp_baseline"]].reset_index(names="listing_id").dropna()
    comps_ref.to_csv(BENCH / COMPS_FILE, index=False)
    comp_pred = comps_ref.rename(columns={"comp_baseline": "predicted_rent"})
    blend = model_frame.merge(comps_ref, on="listing_id", how="left")
    blend["predicted_rent"] = np.where(blend["comp_baseline"].notna(),
                                        0.5 * (blend["predicted_rent"] + blend["comp_baseline"]),
                                        blend["predicted_rent"])
    score(model_frame, "Phase 1 gradient boosting (34 variables)", "Viviana")
    score(comp_pred, "Comps alone", allow_partial=True)
    score(blend[["listing_id", "predicted_rent"]], "50/50 model and comps")

    full_path = PROCESSED / "chicago_prepared_full.csv"
    full_ids = set(pd.read_csv(full_path, usecols=["listing_id"], low_memory=False)["listing_id"])
    covered = int(test.listing_id.isin(full_ids).sum())
    leaderboard = pd.read_csv(BENCH / "leaderboard.csv")
    readme = f'''# Chicago hidden-building benchmark

The test uses Chicago listings only. Buildings are assigned once with seed 42: sorted unique `community_id` values are shuffled, then split 60% train, 20% calibration, 20% test.
Train rows are train buildings created before 2026-04-01. Calibration and test rows are their respective buildings created from 2026-04-01 through 2026-09-30.
The test contains **{len(test):,} listings in {test.community_id.nunique():,} buildings**; calibration contains {len(cal):,} listings.
There are {len(buildings):,} buildings total. Exactly the notebook 11 backtest date window is used.

## Environment

Run everything with the project environment, `.venv` (scikit-learn 1.9.1), for example
`../.venv/bin/python pipeline/make_benchmark_split.py` from `real/`. The scikit-learn version changes the
gradient boosting result: the same code and data give 9.70% with 1.9.1 and 9.89% with 1.8.0.

## Rules

- Train only on train rows (buildings in `chicago_split_buildings.csv` marked `train`, created before 2026-04-01).
- Never inspect test rents while choosing settings. Tune with grouped cross-validation by `community_id` inside the train rows.

## Use with our code

```python
from libs.benchmark import train_mask, load_test, score

# df is your feature frame and includes community_id plus created or creation_time.
mask = train_mask(df)
test = load_test()
# Fit and tune using df.loc[mask]; predict every test listing.
predictions = ...  # DataFrame with listing_id and predicted_rent
row = score(predictions, "My model", owner="Your name", notes="Settings")
```

## Use without our code

Read `chicago_split_buildings.csv`, join by `community_id`, and train on marked train buildings created before 2026-04-01. Send a CSV with `listing_id,predicted_rent` for the 6,048 test listings to the benchmark scorer.

## Leaderboard columns

`model` and `owner` identify the entry; `notes` records settings. `n_scored` and `coverage` show scored count and share of the full test. `mdape` is median absolute percentage error; `mae` and `rmse` are dollar errors; `r2` is coefficient of determination; `within_10` is the share within 10% error. `mdape_with_comps` evaluates the model on the subset with comp estimates. `mdape_0`, `mdape_1`, `mdape_2`, `mdape_3`, and `mdape_4plus` are MdAPE by bedroom count. `scored_at` is the scoring date. Percent metrics are expressed as percentages.

## Prepared data coverage

The tuning and neural network source file `data/processed/chicago_prepared_full.csv` contains **{covered:,} of {len(test):,} test listing IDs**.
'''
    (BENCH / "README.md").write_text(readme)
    print(leaderboard.to_string(index=False))
    print(f"Finished in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
