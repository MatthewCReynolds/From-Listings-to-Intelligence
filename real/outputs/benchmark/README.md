# Chicago hidden-building benchmark

The test uses Chicago listings only. Buildings are assigned once with seed 42: sorted unique `community_id` values are shuffled, then split 60% train, 20% calibration, 20% test.
Train rows are train buildings created before 2026-04-01. Calibration and test rows are their respective buildings created from 2026-04-01 through 2026-09-30.
The test contains **6,048 listings in 1,831 buildings**; calibration contains 6,459 listings.
There are 41,949 buildings total. Exactly the notebook 11 backtest date window is used.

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
row = score(predictions, "My model", family="Other runs", notes="Settings")
```

## Use without our code

Read `chicago_split_buildings.csv`, join by `community_id`, and train on marked train buildings created before 2026-04-01. Send a CSV with `listing_id,predicted_rent` for the 6,048 test listings to the benchmark scorer.

## Leaderboard columns

`model`, `family`, `variables`, and `comps` identify the entry; `val_mdape` is validation MdAPE. The files and code call validation rows `cal`. `notes` records settings. `n_scored` and `coverage` show scored count and share of the full test. `mdape` is median absolute percentage error; `mae` and `rmse` are dollar errors; `r2` is coefficient of determination; `within_10` is the share within 10% error. `mdape_with_comps` evaluates the model on the subset with comp estimates. `mdape_0`, `mdape_1`, `mdape_2`, `mdape_3`, and `mdape_4plus` are MdAPE by bedroom count. `scored_at` is the scoring date. Percent metrics are expressed as percentages.

## Model notebook outputs

Notebook 13 and its copies use `libs.training.run_grid` to save test predictions under `predictions/`, validation predictions under `validation/`, and grouped permutation importance under `importance/`. The `score` call accepts both test and validation frames:

```python
from libs.training import run_grid

def fit(train, y_train, val, y_val, cols):
    # Fit preprocessing and model using train and y_train only.
    # Validation may be used for early stopping. Return predict(frame).
    ...

results = run_grid(FAMILY, fit, data, rerun=RERUN)
```

`fit` receives DataFrames containing exactly `cols["numbers"] + cols["strings"]`; rent targets are NumPy arrays. Predictions are clipped to $100.

## Prepared data coverage

The tuning and neural network source file `data/processed/chicago_prepared_full.csv` contains **6,048 of 6,048 test listing IDs**.
