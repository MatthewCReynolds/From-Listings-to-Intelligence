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
8. `08_market_rent_output` creates the Chicago market-rent table (one row per unit type, with range, comps, evidence count, reasons and model version), its evaluation on unseen buildings and the SHAP figures; see `outputs/market_rent/README.md`. It needs `outputs/feature_selection/chicago_variable_scores.csv` (from `pipeline/variable_scoring.py`) and `data/osm/chicago_pois.parquet`. About 2 minutes and 3.5 GB of memory on all Chicago listings; tests: `python tests/test_comps.py` and `python tests/test_market_rent.py`.

## Variable selection

The active workflow is Chicago only, using the real Dwellsy listings. Run `pipeline/variable_scoring.py` first, then `pipeline/correlations.py`; both write their tables and workbook to `outputs/feature_selection/`. Use `--nrows` for a smaller run, or `--report-only` to rebuild the workbook from existing score files. Notebook `notebooks/phase_01_market_rent/07_feature_integration.ipynb` writes model results to `outputs/models/`.
