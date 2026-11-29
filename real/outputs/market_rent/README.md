# Market rent output, Chicago

Written by `notebooks/phase_01_market_rent/08_market_rent_output.ipynb`. `YYYY-MM` is the pricing
month (`PRICING_MONTH` in the notebook). Everything used for a pricing month comes from listings
created before it.

| File | What it is |
|---|---|
| `chicago_market_rent_YYYY-MM.csv` | **The deliverable**: one row per unit type (building × bedrooms × full baths × square-foot band) |
| `chicago_comps_YYYY-MM.csv` | The comps behind each row: one row per unit type × comp, best first |
| `chicago_evaluation.csv` | Accuracy on buildings the model never saw, in the 6 months before the pricing month |
| `chicago_evaluation.png` | The same: model vs comp error, and 80% range coverage, by bedrooms |
| `chicago_model_card.json` | Model version, training cutoff, variables, settings, range ratios, evaluation, known limits |
| `chicago_comps_example_map.png` | The worked example (Midpointe Apartments) and its comps on a map |
| `chicago_shap_waterfall_example.png` | How the worked example's one-bedroom estimate is built, variable by variable |
| `chicago_shap_summary.png` | Which variables move the estimates most, over all unit types |

## Columns of `chicago_market_rent_YYYY-MM.csv`

| Column | Meaning |
|---|---|
| `community_id`, `community_name` | The building |
| `bedrooms`, `full_baths`, `sqft_band` | The unit type; `sqft_band` 750 means 750–999 sq ft (bands of 250) |
| `square_feet` | Median square feet of the type's listings in the last 12 months |
| `market`, `month` | `chicago` and the pricing month |
| `asking_rent_estimate` | Model estimate of the monthly asking rent, dollars |
| `range_low`, `range_high` | 80% range: on unseen buildings, 8 in 10 actual rents fell inside it |
| `comp_baseline` | What the comps alone suggest: similarity-weighted rent per sq ft × `square_feet` |
| `evidence_count` | Comp listings with a matching floor plan (same beds and baths, ±125 sq ft) |
| `n_comps` | Comp buildings used (at most 10). Unit types with none are not in the table |
| `comps` | `community_id:similarity` of each comp, best first, separated by `\|` |
| `reasons` | The 4 variables that move the estimate most (SHAP), in dollars, relative to the model's average estimate for the pricing month |
| `reasons_vs_comps` | What makes this unit worth more or less than its comps, by group: size, building age, amenities, location |
| `model_version` | `chicago-gb-<cutoff YYYYMM>-<hash>`: same version = same variables, settings and cutoff |
| `n_listings_12m`, `median_asking_12m` | The building's own listings of this type in the last 12 months, and their median asking rent (for checking) |

How to read the two kinds of reasons:
- `ZIP (60655): −$420` in `reasons`: being in 60655 lowers this estimate by $420 compared with
  the average Chicago listing. The base value plus every variable's effect equals the estimate.
- `Larger than comps (750 vs 680 sq ft): +$85` in `reasons_vs_comps`: re-pricing this unit at the
  comps' size lowers it by $85, so the extra size is worth $85. Effects under $10 are left out, and
  the effects need not add up to the gap with `comp_baseline` (variables interact).

## Columns of `chicago_evaluation.csv`

One row per bedroom group (`4+` = four or more) and `all`.
- `listings`: test listings; `with_comps_pct`: share that had at least one comp.
- `mdape_model_pct`: median absolute % error of the model on all test listings.
- `mdape_model_same_rows_pct`, `mdape_comps_same_rows_pct`: the model and the comp baseline on the
  same listings (those with comps), so the two are comparable.
- `range_coverage_pct`: share of actual rents inside the 80% range (target 80).
- `median_range_width_pct`: width of the range as a % of the estimate.
