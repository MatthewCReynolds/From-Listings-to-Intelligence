# What we still need to do

Updated 2026-11-16. The team now works on the real Dwellsy data only (Chicago and DC); the synthetic
track is closed. The semester ends in early December. Put your name next to an item when you take it,
and tick it when it is merged.

What the final presentation needs at a minimum (`project_phases.md`, section 7): Phase 1 complete
(comp baseline, model, ranges, evaluation), and for Phase 2, concession extraction plus one end-to-end
walk-through of the price recommendation.

## This week (by Nov 21)

**Data foundation**
- [ ] Build vacancy episodes: one row per unit per vacancy, merging the same unit posted by several
      agents (about 32% overlap in Chicago). Today every model and score counts listings, so
      duplicated units weigh more.
- [ ] Run the data preparation (`02_data_preparation`) on DC. Only Chicago is prepared and modeled.
- [ ] Get `04_geospatial_features` running everywhere: `pyrosm` is in `requirements.txt` but missing
      from at least one team environment, where the notebook stops at the import. Either install it,
      or fetch the points of interest from the Overpass API
      (the variable scoring did this; it also covers the Maryland and Virginia parts of the DC market,
      which the current District-only file misses).

**Features**
- [ ] Move the variable scoring into the repo (`real/libs/scoring.py` and a notebook). It scored every
      variable for Chicago and DC with Gini, gradient boosting on unseen buildings, and Lasso; the
      results are in `variable_scoring.xlsx`, but the code is still outside the repo.
- [ ] Agree on the feature list for the models. The scoring suggests 30 variables for Chicago and 29
      for DC (strict keep); ZIP code, square feet, bathrooms, bedrooms, listing year and year built
      lead in both. Drop `listing_deposit`: it leaks the rent.

**Comparable properties (comps), Phase 1**
- [ ] Write `real/libs/comps.py` following Accolade's plan: a community table built only from
      earlier listings, hard filters, the weighted similarity score, the top 10 comps, and floor-plan
      matching. Check it on 3 to 5 Chicago buildings worked out by hand. Ideas and details:
      [comp_selection_ideas.md](comp_selection_ideas.md).
- [ ] Ask Accolade (see the questions below), most urgently for analyst comp sets.

## By Nov 28

- [ ] Comp baseline rent (similarity-weighted rent per sq ft of the comps × the unit's sq ft), and its
      error on held-out buildings and later months. Every model must beat it (plan 4.1).
- [ ] Tune the comp weights on the rent test (`comp_selection_ideas.md`, idea 4.1).
- [ ] Retrain the models on the agreed features for Chicago **and** DC, with cross-validation grouped
      by building, and compare them with the comp baseline on MdAPE.
- [ ] Check the models on the most recent period: train on earlier listings, test on later ones
      (listings fell from about 50,000 to 15,000 per quarter after 2021).
- [ ] Remove look-ahead: building-level features (amenity sets, rent levels, counts) computed only
      from listings before the one being priced.
- [ ] Tune gradient boosting and Random Forest with Optuna; try XGBoost and LightGBM.
- [ ] Prediction ranges (quantile or conformal) with their coverage, and SHAP explanations
      ("reasons") for each estimate.

## By Dec 5 (final)

- [ ] Phase 2, concessions: check whether the Dwellsy descriptions mention specials ("1 month
      free"); if so, adapt the synthetic concession extractor (`synthetic/pipeline/extract_concessions.py`)
      and compute net effective rent.
- [ ] Phase 2, recommendation: one end-to-end walk-through of a demand-based price for one building,
      using time on market (`days_listed`) as the demand signal and the comps and market rent as anchors.
- [ ] Evaluate the final model once on the held-out test set.
- [ ] Worked example for the presentation: one Chicago building with its comps on a map, its estimate,
      range and reasons.
- [ ] Final report and presentation. Update the earlier deck and presenter's guide, which still
      present the synthetic data as the main dataset.

## Questions for Accolade

- Analyst-selected comp sets for 20 to 30 Chicago buildings, including our worked example. Until we
  have them, comps can only be judged by how well they predict rent.
- Is there any source for property class, product type (student, senior, affordable), lease-up status
  or rent control?
- How wide is a unit type's square-footage band?
- Which range do they want: 80% or 90%?
- Should DC comps cross into Maryland and Virginia?

## Housekeeping

- [ ] Everyone: after pulling, move your local `data/` into `real/data/` and `synthetic/data/` and
      rebuild the DuckDB views (see the root README).
- [ ] Maria: delete the merged branch `maria-real-modeling`.
- [ ] Midterm report, only if we revise it again: reconcile 44 vs 108 numerical candidates and 215 vs
      219 boolean predictors; fix the Stang et al. reference (*German Journal of Real Estate Research*,
      vol. 9, issue 2, pp. 81–108); each member confirms their Contributions paragraph; remove the
      `\revised{}` wrappers.

## Done

- [x] MdAPE on the Chicago models, and amenities plus geospatial features added to them (Maria,
      `07_feature_integration`). (Nov 14)
- [x] Variable scoring on the real data, Chicago and DC: numbers, categories, amenity tags and 40 map
      variables (Viviana, `variable_scoring.xlsx`). (Nov 15)
- [x] Comp selection ideas (`comp_selection_ideas.md`). (Nov 15)
- [x] Repository split into `real/` and `synthetic/` (Viviana). (Nov 15)

Closed with the synthetic track (2026-11-15): merging the synthetic numerical and categorical
selections, and the synthetic comp baseline.
