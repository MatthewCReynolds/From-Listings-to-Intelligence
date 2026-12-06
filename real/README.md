# Real data

The active track estimates market rent from real Dwellsy listings for Chicago only.
Put the CSV or ZIP export in `data/raw/chicago/`; intermediate files go in `data/processed/` and OSM extracts in `data/osm/`.

```
notebooks/phase_01_market_rent/  analysis in run order
pipeline/                        batch EDA plots
libs/                            data loading, types, categories and geography
outputs/eda/                     committed EDA figures and tables
docs/                            project phases, to-do list, comp selection ideas
data/                            local only: raw/ (Dwellsy exports), processed/, osm/
```

## Phase 1: market rent

Run notebooks in order from `notebooks/phase_01_market_rent/`:

1. `01_data_exploration` counts listings and saves a Chicago sample.
2. `02_data_preparation` cleans Chicago listings and writes `data/processed/chicago_prepared_full.csv`.
3. `03_categorical_analysis` measures how categorical features and amenities relate to rent.
4. `04_geospatial_features` builds points of interest and distances from OpenStreetMap. The first run downloads state extracts to `data/osm/`.
5. `05_baseline_models` trains and compares baseline regression models on Chicago. Needs 02.
6. `06_geospatial_model` fits a Ridge model with spline terms on latitude and longitude. Needs 02.
7. `07_feature_integration` compares the feature sets and writes validation metrics and charts to `outputs/models/`.
8. `08_hyperparameter_optimization` tunes Ridge, decision tree, random forest and gradient boosting on the four feature sets.
9. `09_income_integration` adds ZIP median household income to the Combined feature set (297 variables).
10. `10_feedforward_neural_network` trains a PyTorch neural network on the Combined set, with and without income, and tries weight decay, dropout and a smaller network.
11. `11_market_rent_output` creates the Chicago market-rent table (one row per unit type, with range, comps, evidence count, reasons and model version), its evaluation on unseen buildings and the SHAP figures; see `outputs/market_rent/README.md`. It needs `outputs/feature_selection/chicago_variable_scores.csv` (from `pipeline/variable_scoring.py`) and `data/osm/chicago_pois.parquet`. About 2 minutes and 3.5 GB of memory on all Chicago listings.
12. `12_model_comparison` compares every trained model version and picks the one to use by validation MdAPE (test is reported, never used to choose). It trains nothing: it reads the leaderboard, predictions and importance files that notebooks 13 to 17 write, and saves charts to `outputs/model_comparison/`. About 1 minute.
13. `13_train_gradient_boosting` is the training template. It trains one model family (gradient boosting with Phase 1 settings) in four versions: 34 variables or the 297-feature combined set, with or without comp inputs, all on the same split and comp features (`libs/training.py`). It writes test and validation predictions and feature-group importance to `outputs/benchmark/` and one leaderboard row per version. About 3 minutes; the first run on a new machine also builds the comp cache (`data/processed/chicago_comp_features.parquet`, about 5 minutes).

The other four families are trained by copies of notebook 13 that change only the parameter cell and the model cell: `14_train_gradient_boosting_tuned`, `15_train_random_forest`, `16_train_ridge` and `17_train_neural_network`. The leaderboard records `family`, `variables`, `comps` and `val_mdape` next to the test metrics.

**Two tests, not comparable.** Notebooks 05–10 hide **units** (GroupShuffleSplit by `uru_id`, seed 710): other
units of the same building stay in training, so their errors are optimistic. Notebooks 11 and 12 hide
**whole buildings and later months**, as Accolade's plan asks: the shared benchmark in `outputs/benchmark/`,
built by `pipeline/make_benchmark_split.py`, with its masks and scorer in `libs/benchmark.py`. Report
model accuracy from the benchmark.

Run all tests from `real/` with `../.venv/bin/python -m pytest -q tests`.

## Variable selection

The active workflow is Chicago only, using the real Dwellsy listings. Run `pipeline/variable_scoring.py` first, then `pipeline/correlations.py`; both write their tables and workbook to `outputs/feature_selection/`. Use `--nrows` for a smaller run, or `--report-only` to rebuild the workbook from existing score files. Notebook `notebooks/phase_01_market_rent/07_feature_integration.ipynb` writes model results to `outputs/models/`.
