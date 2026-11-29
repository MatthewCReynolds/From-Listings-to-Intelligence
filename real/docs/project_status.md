# Where the project stands: Phase 1, Phase 2 and the December deadline

Written 2026-11-19 from the notebooks on `master`, the variable scoring, Shikha's branch
`shikha-income-enrichment`, Accolade's *Draft Project Plan* and two quick checks on the raw Dwellsy
files (section 5). The final presentation is in the week of Dec 5, so about two and a half weeks
remain, including Thanksgiving.

## 1. The short answer

| | Status | Can we do it with the Dwellsy data? |
|---|---|---|
| **Phase 1: market rent** | About half done. The model works on Chicago and is accurate. The parts the plan treats as the core are not started: comparable properties (comps), the comp baseline, price ranges, reasons, and DC. | **Yes.** Everything Phase 1 needs is in the listings, except a few comp filters (section 3). |
| **Phase 2: price recommendation** | Not started on real data. Only the concession extractor exists, written for the synthetic data. | **Not as the plan describes it.** The plan's method needs the property's own PMS data (leads, applications, leases, occupancy targets), and Accolade's plan says so itself: *"This requires the property's own PMS data."* We have market listings only. Concessions, net effective rent and a simpler demand signal (days on market) are possible (section 4). |

**Are we close to the plan?** For Phase 1, yes, if comps start this week. On the plan's own test
(buildings the model has never seen), the error is about 10%. It is not the 7% in notebook 07; section 2.2
explains why. Phase 2 has to be presented as a smaller demonstration on market data, and we should
tell Accolade that now rather than in December.

## 2. Phase 1: market rent estimate

### 2.1 What the plan asks for, piece by piece

Accolade's deliverable is one row per unit type (property × bedrooms × bathrooms × square-foot band)
per month: an estimate, a range, the comps behind it and 3 to 5 reasons. The minimum baseline every
model must beat is the comps' similarity-weighted rent per square foot × the unit's square feet.

| Piece | Status | Where | Possible with our data? |
|---|---|---|---|
| Clean the Chicago listings | Done | `02_data_preparation` | Yes |
| Clean the DC listings | Not started | | Yes |
| One row per vacancy, not per posting (60% of Chicago units are posted 2+ times) | Not started | | Yes |
| Candidate features: amenities, map distances, income by ZIP | Done for Chicago. Income is on Shikha's branch, not merged. | `03`, `04`, `07`, `variable_scoring.xlsx`, `real/income_enrichment/` (branch) | Yes |
| Agreed feature list | Not done | | Yes |
| **Comp selection** (filters, similarity score, top 10, floor-plan match) | **Not started.** Only the ideas exist. | `comp_selection_ideas.md` | Partly: location, size, vintage and amenities exist. Interior quality, property class, product type (student, senior, affordable), lease-up and rent control have no column. |
| **Comp baseline** (the minimum bar) | **Not started** | | Yes |
| Model | Chicago only, four models, not tuned | `05`, `07` | Yes |
| Test on unseen buildings and later months | Not in the notebooks (they split by unit); quick check in 2.2 | | Yes |
| **Price range** and its coverage | **Not started** | | Yes |
| **Reasons** for each estimate (SHAP) | **Not started** | | Yes |
| Comp-set agreement (our comps vs analysts' comps) | Waiting for Accolade | | Only if Accolade sends analyst comp sets |
| Final test set | Untouched, which is correct until the end | | Yes |
| The output table per unit type per month | Not built | | Yes |

### 2.2 Results so far

**Notebooks 05 and 07 (Chicago, validation set, MdAPE: lower is better)**

| Model | 8 basic features | + 249 amenities | + 40 map features | + both (297) |
|---|---|---|---|---|
| Predict the average rent | 30.6% | | | |
| Linear regression | 13.6% | 12.4% | 14.6% | 12.3% |
| Decision tree | 14.3% | 12.1% | 11.6% | 11.1% |
| Random forest | 11.5% | 9.0% | 7.5% | **7.1%** |
| Gradient boosting | 8.5% | 7.5% | 7.6% | **7.1%** |

Read it as: half of the predictions are within 7% of the asking rent, about $120 on a typical $1,700
Chicago rent. Amenities and map features each help, and both together help most. Gradient boosting and
random forest tie.

**Income by ZIP (Shikha's branch).** It adds nothing to gradient boosting (8.52% → 8.53%), probably
because ZIP code is already a feature. On her held-out-ZIP test every model gets much worse (gradient
boosting 29%), because the model learns location from the ZIP code and has nothing to go on when the
ZIP is new. Latitude and longitude, or comps, fix that.

**Why 7% is too optimistic.** Notebooks 05 and 07 hold out *units*, so other units of the same
building are in the training data. The model has effectively seen the building. The plan asks for
tests on unseen buildings and later months. A quick check, with the same kind of model (gradient
boosting on 11 basic features, including latitude and longitude) on all listings, and with a ZIP ×
bedrooms median rent as a simple stand-in for the comp baseline:

| How the test set is chosen | Chicago: model | Chicago: ZIP × beds median | DC: model | DC: ZIP × beds median |
|---|---|---|---|---|
| Unseen units (what notebooks 05/07 do) | 7.2% | 13.1% | 5.2% | 9.4% |
| **Unseen buildings** (the plan's rule) | **10.3%** | 15.8% | **9.8%** | 13.2% |
| Later listings (from July 2025) | 8.1% | 15.6% | 6.2% | 10.0% |
| Later listings in buildings not seen before | 12.0% | 16.7% | 10.5% | 15.6% |

So the honest numbers to present are about **10% on unseen buildings** in both markets. The model
beats the simple median by 4 to 6 points everywhere, and DC works about as well as Chicago. The real
comp baseline uses the closest similar buildings, so it should do better than the ZIP × bedrooms
median; the model has to beat it. (Quick script, not in the repo yet.)

**Variable scoring** (`variable_scoring.xlsx`). It scores every variable with Gini, gradient boosting
on unseen buildings and Lasso. Gradient boosting reaches R² 0.80 on unseen Chicago buildings and 0.73
in DC. About 30 variables per market pass every test. ZIP, square feet, bathrooms, bedrooms, listing year
and year built lead in both markets.

## 3. What our data cannot give Phase 1

| The plan wants | Why we can't | What to do |
|---|---|---|
| Comp filters on property class, product type, lease-up, rent control | No such columns | Ask Accolade; otherwise filter on what exists and say so |
| Interior quality (weight 0.25 in the similarity score) | No quality scores; photos are links only | Spread its weight over the other features, as the plan allows |
| Comp precision and recall | No analyst comp sets | Ask Accolade for 20–30 buildings; until then judge comps by how well they predict rent |
| Leased rent, not asking rent | No leases | Say it is out of reach without PMS data |

## 4. Phase 2: price recommendation

### 4.1 What the plan asks for, and what we can do instead

| Piece | What it needs | Do we have it? | What we can do |
|---|---|---|---|
| Demand-based price recommendation (leads needed vs leads coming in) | Guest cards, applications, leases, occupancy targets (PMS) | **No** | A simpler version: use **days on market** as the demand signal. Does a unit priced above its Phase 1 estimate stay listed longer? Turn that into "price for a target number of days", shown for one building. |
| Concession extraction | Specials text | **Yes.** 97% of listings have a description. | Adapt `synthetic/pipeline/extract_concessions.py` (93% value accuracy on the synthetic texts). Hand-label about 200 real descriptions to measure accuracy, since real data has no answer key. |
| Net effective rent | Asking rent + concession terms | **Yes**, for listings with a special | Compute it. Flag the listings that already advertise a net effective rent. |
| Guardrails (daily and weekly caps, comp floor) | Property settings | No | Apply the plan's guardrails as fixed rules in the walk-through, for illustration |
| Occupancy forecast at 30 and 60 days | Occupancy, leases | **No** | Out of scope; say so |

### 4.2 What the Dwellsy data has for Phase 2 (quick scan of all listings)

| | Chicago | DC |
|---|---|---|
| Listings / units | 545,312 / 152,233 | 430,605 / 111,455 |
| With a description | 97.3% | 96.5% |
| Mention free weeks or months ("1 month free") | 15,665 (2.9%) | 1,896 (0.4%) |
| Mention waived fees | 38,199 (7.0%) | 4,208 (1.0%) |
| Mention "net effective" | 6,124 (1.1%) | 18 |
| Days on market, median (25th–75th percentile) | 19 days (6–31) | 10 days (3–29) |
| Units posted 2 or more times | 60% | 66% |

These are keyword counts, not yet checked by hand. Real examples: *"Up to TWO MONTHS FREE on Every
Unit! Terms and conditions apply"*, *"One month free on 13- or more month lease FOR NEW TENANTS ONLY"*,
*"FIRST MONTH FREE IN YOUR BRAND NEW APARTMENT HOME!"*.

Three cautions for the days-on-market idea:
1. A listing that ends is not necessarily leased. It may have expired or been reposted by another
   agent. Build the vacancy episodes (one row per unit per vacancy) first.
2. Price and demand are set together: a unit may be priced high *because* it is better. Compare the
   price with the Phase 1 estimate (the premium over market), not the raw price.
3. Some asking rents in Chicago may already be net effective rents.

## 5. How to read the outputs

### 5.1 The EDA pipeline: `real/pipeline/eda_plots.py` → `real/outputs/eda/<market>/`

| File | What it shows | How to read it (Chicago) |
|---|---|---|
| `00_market_comparison.png` | Median asking rent and listing counts per quarter, both markets | Compare the two markets' levels and trends |
| `01_rent_over_time.png` | Top: median asking rent per quarter, with the middle 50% shaded. Bottom: listings per quarter. | The median has stayed near $1,700 since 2022. Listings fell from about 50,000 to 15,000 a quarter after 2021, so recent periods have less data. |
| `02_geography.png` | Median rent per small hexagon on the map (only hexagons with 20+ listings) | Light = expensive, dark = cheap. Rent is highest around downtown and in the western and North Shore suburbs, lowest on the South Side. |
| `03_within_vs_between_sqft.png` | Left: rent vs square feet. Right: the same, but measured as each unit's difference from its building's average. | The relation is stronger inside a building (0.65) than across the city (0.51): size matters most when you compare units of the same building. This supports comps. |
| `04_same_unit_change.png` | % change in asking rent between two postings of the same unit vs the years between them. Red line: median. | About +5% after one year and +25% after four, so roughly 5% a year for the same unit. This is the only price history we have. |
| `05_partial_dependence.png` | How the model's prediction changes when one feature moves and the rest stay as observed. The model was tested on unseen buildings. The tick marks show where the data is (deciles); trust the curve between them. | Square feet: about +$750 from 400 to 1,600 sq ft, then mostly flat. Listing date: about +$500 from 2021 to 2026. Number of amenities: about +$200. Latitude: peaks at downtown (41.9) and the North Shore (42.2). |
| `feature_metrics.csv` | One row per feature | See below |

Columns of `feature_metrics.csv`:
- `pearson`, `spearman`: correlation with rent (straight-line, and by rank).
- `mi_coef`: mutual information on a 0–1 scale; it also catches curved relations.
- `within_r`: correlation with rent *inside* buildings.
- `pct_within`: share of the feature's variation that happens inside buildings. Near 0 means it is a
  building-level feature (year built, location), which only comps or location can capture.
- `perm_dMAE`: **the most useful column.** Dollars added to the average error on unseen buildings
  when the feature is scrambled. In Chicago, latitude adds $209, longitude $136 and square feet $99:
  location matters most.

### 5.2 The model notebooks

- **MAE**: the average error in dollars. **RMSE**: the same, but large errors count more.
  **R²**: the share of rent differences explained (1 = perfect).
- **MdAPE**: the plan's metric. It is the median of |prediction − rent| ÷ rent: half the predictions
  are closer than this.
- Every number so far is on the **validation** set. The **test** set stays untouched until the final
  model is chosen.

### 5.3 `variable_scoring.xlsx`

One sheet per market, one row per variable. `gradient_boosting` is the R² lost on unseen buildings
when the variable is scrambled (about 0 means the model doesn't need it). "Strict keep" marks the
variables that pass every test.

## 6. Against the plan: how close are we?

Accolade lists four ways to judge usefulness, in the order the data allows them:

| Accolade's criterion | Where we are |
|---|---|
| 1. MdAPE on held-out asking rents, by unit type and market, with range coverage | MdAPE: yes for Chicago, quick check for DC. Missing: by unit type, the plan's split in the notebooks, coverage. **Reachable by December.** |
| 2. Our comps vs analysts' comps | Needs comps (not started) and analyst comp sets from Accolade |
| 3. Accuracy against leased rents | Not possible: no PMS or rent-roll data |
| 4. Business results in a pilot | Out of scope for a semester |

The minimum for the final presentation (`project_phases.md`, section 7) is Phase 1 complete (comp
baseline, model, ranges, evaluation) plus, for Phase 2, concession extraction and one end-to-end
walk-through. Phase 1 and the concessions are reachable. The walk-through is reachable only in the
simpler days-on-market form.

## 7. What to do in the time left

**Must have, by Nov 28**
1. `comps.py` and the comp baseline, Chicago first, then DC. This is the center of the plan and is
   not started.
2. Retrain the models with the plan's tests (unseen buildings, later months) on both markets. Report
   them next to the comp baseline.
3. Clean the DC listings.
4. Price ranges (conformal prediction is quick) with their coverage, and SHAP reasons.

**Must have, by Dec 5**
5. Concession extraction on real descriptions, with a hand-labeled sample, plus net effective rent.
6. One worked example: a Chicago building with its comps, estimate, range and reasons.
7. Phase 2 walk-through for one building, using days on market as the demand signal and the
   comps and market rent as anchors.

**Cut or keep small:** extra model tuning (Optuna, XGBoost, LightGBM), the 12-month forecast,
entity resolution, the occupancy forecast.

**Tell Accolade this week:** Phase 2 as planned needs PMS data we don't have. Propose the market-data
version above, and ask whether they can share any PMS sample and analyst comp sets.

The task list with owners is in [TODO.md](TODO.md).
