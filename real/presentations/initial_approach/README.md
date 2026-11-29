# Initial approach presentation (10 minutes)

Team 24's class presentation of the initial approach: problem, data, models tried, tuning,
test design, comparable buildings, market rent results, reasons (SHAP) and Phase 2 feasibility.

| File | What it is |
|---|---|
| `team24_initial_approach.pdf` | The deck as a PDF, for viewing |
| `team24_initial_approach.pptx` | The editable deck (PowerPoint, Keynote or Google Slides) |
| `img/` | Charts, rent map and photo backgrounds used in the deck |
| `build.js` | Builds the .pptx with pptxgenjs |
| `visuals.py` | Draws the charts and the rent map, and prepares the photos |
| `PHOTO_CREDITS.txt` | Sources and licenses of the three photos |

Speaker notes on every slide give a suggested speaker and timing; everyone speaks.

The numbers come from notebook `08_market_rent_output` (hidden buildings, April–September 2026),
notebook `08_hyperparameter_optimization` (tuning), the income enrichment branch and the Phase 2
feasibility study. Neural network and foundation model results are not in yet; they appear only
as next steps.

To rebuild: run `visuals.py`, then `node build.js` (needs `pptxgenjs`, `react-icons`, `react`,
`react-dom` and `sharp`). Both scripts use local paths for the photos, the listing points and
the theme helper; adjust them before running elsewhere.
