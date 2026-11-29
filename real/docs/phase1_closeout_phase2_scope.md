# Closing Phase 1 and scoping Phase 2 (Chicago)

Written 2026-11-20 from notebook 08 (`notebooks/phase_01_market_rent/08_market_rent_output.ipynb`,
run on all 545,205 Chicago listings) and two checks on the raw Dwellsy data. Final presentation:
week of Dec 5.

## 1. Summary

- **Phase 1 works end to end.** For October 2026, 14,871 Chicago unit types (91% of those listed in
  the last 12 months) have an asking-rent estimate, an 80% range, their 10 comps, the evidence
  count, reasons in dollars and a model version.
- **Tested on buildings it never saw**, half of the model's estimates land within 9.7% of the real
  asking rent (comps alone: 10.4%), and 79% of real rents fall inside the 80% range.
- **To close Phase 1:** answer the comp-set questions in section 6 with Accolade, then add the comps
  to the model as inputs, as the plan asks. A simple 50/50 mix of model and comps already lowers the
  error to about 9.1%.
- **Phase 2 as Accolade planned it needs PMS data we don't have** (leads, applications, leases,
  occupancy targets). With listings alone we can deliver the net effective rent (asking minus
  concessions) and a market-based price recommendation. Section 9 states the outcome.

## 2. What notebook 08 produces

Files in `outputs/market_rent/` (column definitions in its `README.md`):

| File | What it is |
|---|---|
| `chicago_market_rent_2026-10.csv` | The deliverable: one row per unit type (building × bedrooms × full baths × 250 sq ft band) |
| `chicago_comps_2026-10.csv` | The 10 comps behind each row, with their scores (125,265 rows) |
| `chicago_evaluation.csv` / `.png` | Accuracy and range coverage on unseen buildings |
| `chicago_model_card.json` | Version, cutoff, variables, settings, range ratios, results, known limits |
| `chicago_comps_example_map.png`, `chicago_shap_*.png` | The worked example's comps, and the SHAP charts |

Coverage: 16,348 unit types were listed between Oct 2025 and Sep 2026. 14,871 are priced. The other
1,477 had no comp with a matching floor plan within 5 miles, so they are left out (plan rule: no
estimate without evidence).

**Worked example: Midpointe Apartments** (ZIP 60655, built 1970, 269 units seen)

| Unit type | Estimate | 80% range | Comps say | Comp listings | Comps | Its own median asking, last 12 months |
|---|---|---|---|---|---|---|
| Studio, 350 sq ft | $1,240 | $1,012 – $1,464 | $1,242 | 5 | 3 | $1,162 |
| 1 bed / 1 bath, 750 sq ft | $1,483 | $1,221 – $1,756 | $1,376 | 59 | 10 | $1,461 |
| 2 bed / 2 bath, 1,000 sq ft | $1,980 | $1,614 – $2,411 | $1,953 | 47 | 7 | $1,896 |

## 3. How the comparable sets are chosen

The rules follow Accolade's plan (steps 1.1 and 1.2). They are applied to each unit type, using only
listings created before the pricing month.

**Step 1: hard filters.** A building is a candidate comp only if it is
1. a different building;
2. within **5 miles** (straight-line distance);
3. the same **unit category** (`uru_type`: apartment with apartment, house with house);
4. listed the **same bedrooms and full baths, within ±125 sq ft**, at least once in the **last 12
   months** (the floor-plan match). A building that never listed that floor plan cannot be a comp.

**Step 2: similarity score.** Each candidate gets four scores between 0 and 1:

| Score | Formula | Plan weight | Weight we use |
|---|---|---|---|
| Location | 1 − miles ÷ 5 | 0.35 | 0.47 |
| Size | 1 − difference in units seen ÷ 300 | 0.15 | 0.20 |
| Vintage | 1 − difference in year built ÷ 50 | 0.10 | 0.13 |
| Amenities | share of amenities in common (Jaccard) | 0.15 | 0.20 |
| Quality | no data | 0.25 | — |

Quality has no data, so its weight is spread over the other four in proportion. When one score is
missing for a pair (for example, no year built), its weight is spread the same way for that pair.

**Step 3: keep the 10 most similar.**

**Step 4: the comps' price (`comp_baseline`).** For each comp, take the median rent per sq ft of its
matching listings. Average them, weighted by similarity, and multiply by the unit's square feet.

Midpointe's 1 bed: Crestline Villa (0.3 mi, similarity 0.67, $1.67/sq ft), Woodland Courts (0.9 mi,
0.66, $2.07), Orchard Estates (1.2 mi, 0.62, $1.93) and 7 more. The weighted average is $1.835 per sq ft,
× 750 sq ft = **$1,376**. Together they had 59 matching listings: the `evidence_count`.

**Not applied, because Dwellsy has no such columns:** property class, product type (student,
senior, affordable), lease-up vs stabilized, building form, rent control.

**What the comps look like in practice** (all 125,265 selected comps):
- median distance 0.8 miles; 90% are within 3.2 miles;
- **49% are buildings with 4 or fewer units seen**, mostly small landlords; 81% have 20 or fewer;
- 42% have no year built, so the vintage score is missing for them;
- 10% of unit types rest on only 1 or 2 comps, and 11% on fewer than 5 comp listings.

## 4. How the estimate, the range and the reasons are made

**The estimate.** Gradient boosting trained on all 542,952 listings created before October 2026,
with the 34 variables kept by variable scoring:
- size: square feet, bedrooms, full and half baths;
- building: year built, number of listings at the address and in the building;
- location: ZIP, city, distance to downtown, and 15 map variables (restaurants, transit, banks, parks…);
- amenities: in-unit washer & dryer, on-site laundry, dishwasher, elevator, covered parking, stainless
  appliances, plus the amenity count;
- time and listing: the year, and the number of photos.

Two choices worth knowing:
- ZIP and city enter as their rank by median rent (0 = cheapest ZIP).
- The estimate cannot go down when square feet, bedrooms or baths go up, all else equal. This was as
  accurate as the unconstrained model (9.7% vs 9.8%).

**The 80% range.**
1. On 20% of buildings hidden from the model, we divide each actual rent by the estimate.
2. For 1-bed units, 10% of rents came in below 0.82 × the estimate and 10% above 1.18 ×. Each bedroom
   count has its own pair (from 0.79 to 1.24).
3. The range is the estimate × those two numbers. For Midpointe's 1 bed: $1,483 × 0.82 to × 1.18 =
   $1,221 – $1,756.
4. Checked on another 20% of hidden buildings: 79% of real rents fell inside.

**The reasons, part 1: SHAP (`reasons`).** SHAP splits one estimate into the contribution of each
variable, in dollars.
- It starts from the **base value**: the model's average estimate over all listings, **$1,914**.
- Each variable then adds or subtracts.
- The base value plus all contributions equals the estimate exactly. The notebook checks this to
  the dollar.

Midpointe 1 bed, from the waterfall chart (`chicago_shap_waterfall_example.png`):

| Step | Dollars | Running total |
|---|---|---|
| Base value: average estimate | | $1,914 |
| Year 2026 (the market has risen since 2021) | +$221 | $2,135 |
| Only 3 restaurants within 1 km | −$129 | $2,006 |
| 1 full bath | −$114 | $1,892 |
| ZIP 60655 | −$89 | $1,803 |
| 1 bedroom | −$73 | $1,730 |
| 750 sq ft | −$67 | $1,663 |
| Has a dishwasher | +$54 | $1,717 |
| No in-unit washer & dryer | −$48 | $1,669 |
| Built 1970 | −$41 | $1,628 |
| Nearest cafe 1.7 km away | −$36 | $1,592 |
| 9 parks within 1.5 km | −$34 | $1,558 |
| 23 other variables | −$75 | **$1,483** |

The `reasons` column keeps the 4 largest. It leaves out the year, because it is the same for every row
of one pricing month: they only move the starting point, from $1,914 to about $2,182 on
average. Midpointe's 1 bed reads: *"Restaurants within 1 km (3): −$129; Full baths (1): −$114; ZIP
(60655): −$89; Bedrooms (1): −$73"*.

How to read a line: "ZIP (60655): −$89" means being in 60655 lowers this estimate by $89 compared with
the average Chicago listing. SHAP explains the model; it does not prove cause and effect.

**The reasons, part 2: against the comps (`reasons_vs_comps`).** This is the plan's version ("larger
than comps: +$85").
- For each group of variables (size, building age, amenities, location), the model re-prices the unit
  with each comp's values for that group.
- The effect is the estimate minus the similarity-weighted average of those prices.
- Midpointe's 1 bed reads: *"Location vs comps (comps 1.2 mi away on average): −$55; More amenities
  than comps (20 vs 12 listed): +$46"*.
- Groups under $10 are left out. The effects need not add up to the gap with the comps' price,
  because variables interact.

| | `reasons` (SHAP) | `reasons_vs_comps` |
|---|---|---|
| Compared with | The average Chicago listing | This unit's own comps |
| Answers | "Why is this estimate what it is?" | "Why is it above or below its comps?" |
| Adds up to the estimate | Yes, exactly | No |

## 5. How good it is

**The time windows:**

| Window | Dates | Used for |
|---|---|---|
| Pricing month | October 2026 | The month we price (data ends Oct 19) |
| Last 12 months | Oct 2025 – Sep 2026 | Which unit types exist; the comps' evidence |
| Training | Sep 2020 – Sep 2026 | Everything before the pricing month |
| Test (6 months) | Apr – Sep 2026 | The backtest below only |

**The backtest.**
1. Pretend it is April 1, 2026, and train only on data before it.
2. Hide 40% of the buildings: 20% to size the range, and 20% to test.
3. Price the test buildings' 6,048 listings from April to September, and compare with what they
   actually asked.

| Bedrooms | Listings | With comps | Model error | Comps error | Inside the 80% range | Range width |
|---|---|---|---|---|---|---|
| Studio | 692 | 90% | 10.5% | 11.3% | 74% | ±18% |
| 1 | 2,032 | 86% | 8.7% | 10.4% | 79% | ±18% |
| 2 | 2,123 | 83% | 9.4% | 9.4% | 80% | ±20% |
| 3 | 961 | 81% | 12.0% | 11.8% | 78% | ±21% |
| 4+ | 240 | 51% | 9.3% | 12.2% | 81% | ±21% |
| **All** | **6,048** | **83%** | **9.7%** | **10.4%** | **79%** | **±20%** |

"Error" is the median absolute % error: half of the estimates are closer than this. Model and comps
are compared on the same listings (those with comps); on all 6,048 listings the model's error is also 9.7%.

**What we can tell investors:**
> "For every apartment type in every Chicago building, our MVP gives this month's market asking rent
> with a price range, the 10 comparable buildings behind it, and the reasons in dollars. Tested on
> buildings it had never seen, half of its estimates landed within 9.7% of the real asking rent, more
> accurate than pricing from comparables alone, and 8 in 10 real rents fell inside its range."

## 6. Questions for Accolade about the comparable sets

Each question has our current default, so the work can go on while we wait.

1. **Small landlords.** 49% of our comps are buildings with 4 or fewer units seen. Should a
   269-unit complex like Midpointe be compared with 2-unit buildings? *Default: allowed.*
   *Option: only buildings with at least 10 or 20 units, falling back to smaller ones when there are
   too few.*
2. **Radius.** 5 miles everywhere. Downtown, 5 miles crosses very different neighborhoods; in the
   suburbs it may be too small. Should the radius depend on density, or on travel time?
   *Default: 5 miles. (The median comp is 0.8 miles away.)*
3. **Floor-plan match.** Same bedrooms and full baths, ±125 sq ft. Is ±125 right? Should a
   1-bath unit match a 1.5-bath one? *Default: ±125, exact baths.*
4. **Unit type definition.** The square-foot band is 250 sq ft wide (750–999, 1,000–1,249…). What band
   does Accolade use? *Default: 250.*
5. **Weights.** Quality has no data, so location goes to 0.47 and the others scale up. Is that
   acceptable, or would they rather move quality's 0.25 elsewhere? *Default: proportional.*
6. **Size score.** We measure building size by the units seen in Dwellsy listings, not the true
   unit count. Do they have unit counts per building? *Default: units seen.*
7. **Minimum evidence.** Today one comp is enough to publish an estimate, and 10% of unit types rest
   on 1 or 2 comps. What minimum should apply: 3 comps? 5 listings? Or publish with a "low evidence"
   flag? *Default: 1 comp, no flag.*
8. **Recency.** Comp rents from 12 months ago count as much as last month's, with no adjustment for
   the market trend. Should recent listings weigh more, or old rents be moved to today's level?
   *Default: equal weight, no adjustment.*
9. **Buildings to exclude.** Lease-up, affordable, student and senior buildings should not be comps
   (plan), but Dwellsy has no flag for them. Do they have a list for Chicago? *Default: none excluded.*
10. **Checking our comps.** The plan measures comps against analyst-chosen comp sets (precision at 10).
    Can they share their comp sets for 10–20 Chicago buildings? Without them we can only review
    comps by hand.
11. **Range.** Is 80% the range they want, or 90%? *Default: 80%.*

## 7. What is left to close Phase 1

| # | Task | Why | Effort |
|---|---|---|---|
| 1 | Settle section 6 with Accolade, then rerun notebook 08 | Most answers are parameters already in the notebook | 1 call + 2 min run |
| 2 | **Add the comps to the model as inputs** (plan step 1.3): the comps' price, their rent per sq ft, the evidence count and the average similarity | A quick test of a 50/50 mix of model and comps already lowers the error from 9.7% to 9.1%. Each training listing must get its comps only from other buildings and the 12 months before it, or the test is not honest. | 1 day |
| 3 | Check the comps: precision at 10 against Accolade's comp sets (question 10), or a by-hand review of 10 buildings | Plan step 1.5 | ½ day |
| 4 | Break the results down by edge case: new buildings (first listed in the last year), buildings with no year built, small vs large buildings, downtown vs the rest | Plan step 1.5 asks for it | ½ day |
| 5 | Presentation material (plan 4.3): pipeline diagram, the worked example, the results table, limitations | | 1 day |
| 6 | Update `TODO.md` and `project_status.md` to Chicago only, and commit | They still mention DC | 1 hour |

Not doing: the 12-month rent forecast, entity resolution, extra tuning (all optional in the plan).

## 8. Phase 2: what the data allows

**What the plan asks for, and whether we can do it:**

| Plan piece | What it needs | Do we have it? | What we do |
|---|---|---|---|
| Concession extraction | Specials text | **Yes**: 97% of listings have a description | Extract them from the descriptions |
| Net effective rent | Asking rent + concession terms | **Yes** | Compute it per listing and per unit type |
| Demand-based price recommendation: leads needed vs leads coming in | Guest cards, applications, leases, occupancy targets (PMS) | **No** | Replace leads with what listings show: time on market, reposts and price cuts |
| Price sensitivity ("comp price sensitivity", step 5) | Prices and demand over time | **Partly**: price vs time on market | Estimate it from listings, with the caution below |
| Guardrails: daily and weekly caps, comp floor, ceiling | Property settings | **No** | Fixed rules taken from the plan |
| Occupancy forecast at 30 and 60 days | Occupancy, leases, move-ins and move-outs | **No** | Out of scope |
| Renewal and early-termination rates | Renewals, leases | **No** | Out of scope |
| Comparison with a reference recommender | The reference system's prices | **No** | Check direction instead (below) |

**What the listings show (Chicago):**
- Concessions:
  - 15,665 listings (2.9%) mention free weeks or months, e.g. *"Up to TWO MONTHS FREE on Every
    Unit!"*;
  - 38,199 (7.0%) mention waived fees;
  - 6,124 (1.1%) say "net effective", so some asking rents may already have the concession taken off.
- Vacancy episodes:
  - chaining reposts of the same unit (gaps of 14 days or less) turns 545,205 listings into 302,912
    vacancy episodes;
  - 30% of episodes were reposted at least once;
  - the median episode lasts 26 days (half between 12 and 57);
  - 22% of reposted episodes cut the price, by a median of 5%.
- The demand signal, on buildings the model never saw (listings from Jul 2025 to Mar 2026, priced
  against the Phase 1 estimate):

| Price vs the Phase 1 estimate | Listings | Gone within 14 days | 75th percentile, days listed | Episode reposted | Price cut later |
|---|---|---|---|---|---|
| 10% or more below | 4,215 | 34% | 49 | 15% | 3% |
| 3–10% below | 3,055 | 35% | 42 | 19% | 5% |
| Within 3% | 2,438 | 31% | 47 | 18% | 6% |
| 3–10% above | 2,563 | 31% | 46 | 17% | 6% |
| 10% or more above | 4,447 | 25% | 62 | 21% | 9% |

The first three columns count listings; the last two count vacancy episodes (1,900–3,400 per row).
Overpriced units lease more slowly and cut their price three times as often. The effect is real but
modest, and the median time listed barely moves (24 to 30 days).

**Cautions:**
- A listing that ends was not necessarily leased.
- Price and demand are set together: a unit may be priced high because it is better, so we measure
  the price against the Phase 1 estimate, not the raw price.
- With fixed historical data we cannot test whether following our price would have changed anything.

## 9. The Phase 2 outcome

**In one sentence:** for every Chicago unit type, Phase 2 delivers the net effective market rent
(asking rent minus concessions) and a recommended asking price that balances the market rent against
how fast comparable units are leasing, with the reasons and the limits that applied, shown end to end
for Midpointe. The plan's occupancy-target version needs PMS data, and we document it as the next
step.

**Deliverables:**

1. **Concession extraction.** For each listing that mentions a special:
   - type (months free, weeks free, fee waived, reduced rent), amount, lease term;
   - the amortized monthly value, a confidence and the model version.

   We use the plan's rules (weeks become months at 7/30, "up to N" means N, never guess an amount)
   and adapt the existing rules-based extractor from the synthetic track.
   *Accuracy:* hand-label about 200 Chicago descriptions, and report type accuracy and value accuracy
   (a value counts only if the type is also right).
2. **Net effective rent.** Per listing: asking rent − amortized monthly concession (default lease
   12 months). Per unit type: two new columns in the market rent table, `net_effective_estimate` and
   `concession_share` (share of comps offering a special).
3. **Price recommendation**, the market-data version of the plan's method:
   - **Anchor:** the Phase 1 estimate and the comps' price.
   - **Demand signal:**
     - how the building's recent units are doing: time listed, reposts and price cuts, compared with
       its comps;
     - how much a premium over market slows leasing (the price sensitivity from section 8).
   - **Recommendation:** move the price toward the level where units lease in a target time (e.g. 30
     days).
   - **Guardrails**, in the plan's order:
     1. a weekly cap on the change;
     2. a floor at the comps' price minus a margin;
     3. a ceiling at the top of the 80% range;
     4. a nudge toward the market estimate.
   - **Output:** current price, recommended price, the demand gap, the guardrail that applied, and
     reasons in plain language.
4. **The walk-through:** Midpointe end to end, with the number at every step.

**How we evaluate it:**
- **Concessions:** accuracy on the 200 hand labels.
- **Recommendation:** a backtest on held-out months:
  - when we would have said "lower the price", did the unit later sit longer or get a price cut?
  - when we would have said "hold" or "raise", did it lease quickly?
  - We report the direction accuracy and how often each guardrail binds.

**What we say we could not do, and why:**
- the leads-to-lease funnel;
- occupancy targets and the 30/60-day occupancy forecast;
- renewal and early-termination rates;
- per-property guardrail settings;
- comparison with Accolade's reference recommender.

All of these need the property's own PMS data. Accolade's plan says so itself: *"This requires the
property's own PMS data."* The method and code are ready to take that data when it exists.

## 10. Order of work to Dec 5

| When | Phase 1 | Phase 2 |
|---|---|---|
| Nov 20–25 | Send section 6 to Accolade; add comp inputs to the model; edge-case breakdown | Concession extraction + 200 hand labels |
| Nov 26–29 | (Thanksgiving) | Net effective rent; vacancy episodes |
| Nov 30 – Dec 3 | Rerun with Accolade's answers; presentation material | Price recommendation + Midpointe walk-through; backtest |
| Week of Dec 5 | Final presentation | |
