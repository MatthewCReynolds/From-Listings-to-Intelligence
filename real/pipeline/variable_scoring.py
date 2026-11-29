"""Score Chicago or DC Dwellsy listing variables and build the review workbook.

Run this script before pipeline/correlations.py. Scores and the workbook are written
to outputs/feature_selection/; the GB cache is stored in data/processed/.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from libs.paths import PROCESSED, OUTPUTS
from libs.listing_features import build_features, TARGET, GROUP, SAMPLE
from libs.scoring import (
    GB_MIN,
    GINI_MIN,
    MIN_COMPLETENESS,
    MIN_METHODS,
    REDUNDANT_RHO,
    REDUNDANT_V,
    decide,
    gini_scores,
    score_candidates,
)

OUT = OUTPUTS / "feature_selection"
KEEP = PatternFill("solid", fgColor="DCEFD9")
EXCL = Font(color="8A94A6")
HEAD = PatternFill("solid", fgColor="15233A")
HEAD_FONT = Font(color="FFFFFF", bold=True)


def add_decision_columns(table):
    """Add held out gain and strict keep fields in the required position."""
    if "held_out_gain" not in table:
        candidate = table.x_status.eq("candidate")
        table["held_out_gain"] = (
            (table.gradient_boosting > GB_MIN).map({True: "yes", False: "no"})
            .where(candidate, "")
        )
    if "strict_keep" not in table:
        table["strict_keep"] = (
            (table.suggested.eq("keep") & (table.gradient_boosting > GB_MIN))
            .map({True: "keep", False: ""})
        )
    columns = [name for name in table.columns if name not in ("held_out_gain", "strict_keep")]
    position = columns.index("suggested_reason") + 1
    return table[columns[:position] + ["held_out_gain", "strict_keep"] + columns[position:]]


def summary_table(table, meta):
    """Summarize scoring counts by feature type."""
    rows = []
    for kind, part in table.groupby("type"):
        if kind in ("key", "other"):
            continue
        rows.append({
            "type": kind,
            "variables": len(part),
            "candidates": int(part.x_status.eq("candidate").sum()),
            "|gini| >= 0.10": int((part.gini.abs() >= GINI_MIN).sum()),
            "GB > 0.001": int((part.gradient_boosting > GB_MIN).sum()),
            "lasso != 0": int((part.lasso.fillna(0) != 0).sum()),
            "suggested keep": int(part.suggested.eq("keep").sum()),
            "strict keep": int(part.strict_keep.eq("keep").sum()),
        })
    rows.append({
        "type": "model check",
        "variables": meta.get("gb_r2_unseen_buildings"),
        "candidates": f"{meta.get('rows', 0):,} rows; models on {meta.get('sample', 0):,}",
    })
    return pd.DataFrame(rows)


def readme_rows():
    """Return the workbook README content for Chicago scoring."""
    return [
        ["Variable scoring, real Chicago data: every variable, three methods, one set of rules"],
        [""],
        ["What is scored", "The real Dwellsy export for Chicago."],
        ["Target", "rent_amount, one row per listing (vacancy episodes are not built yet)."],
        ["gini", "Normalized Gini of ordering rent by the variable (libs.stats.gini), on rows where it is present. 1 = ranks rent perfectly, 0 = random, negative = higher value, lower rent. Strings: categories ordered by their mean rent computed out of fold (grouped by building), so a column cannot score by memorizing rows."],
        ["gradient_boosting", "R² lost on unseen buildings when the variable is shuffled (permutation importance, HistGradientBoosting, 3-fold GroupKFold by building). About 0 = the model does not need it beyond the others."],
        ["lasso", "Numbers and flags: signed coefficient, dollars per standard deviation (0 = dropped). Strings: one-hot coded levels with 200+ rows; score is the spread of the string's summed contribution in dollars. lasso_levels_kept says how many levels survived."],
        ["Models", "Gradient boosting and Lasso see candidates, all types together. Leaky columns and identifiers cannot absorb importance, and numbers, strings and flags compete in the same model."],
        ["Suggested keep", f"Candidate, completeness > {MIN_COMPLETENESS}%, kept by at least {MIN_METHODS} of 3 methods (|gini| >= {GINI_MIN}, GB > {GB_MIN}, lasso != 0), then redundancy: Spearman |rho| >= {REDUNDANT_RHO} between numbers/flags and Cramér's V > {REDUNDANT_V} between strings. Of a redundant pair, the one with lower GB importance is dropped. Suggestions are for review."],
        ["Strict keep", f"Suggested keep and gradient boosting > {GB_MIN}; the variable still helps on buildings the model never saw."],
        ["Exclusions", "Keys, target, fields known only after listing, deposit (leaks rent), free text, raw address copies, constants, identifiers (distinct values above 20% of entities or above 5,000 levels), and amenity tags on fewer than 50 listings."],
        ["Cleaning", "Drop 9+ bedrooms and rents under $300; set square feet under 150 or over 5,000 and full baths over 10 to missing; empty half_baths = 0."],
        ["Derived", "listing_year, listing_month, year_built_missing, dist_downtown_km (Chicago Loop), n_amenities, n_photos, and one flag per amenity tag."],
        ["Map variables", "40 variables (10 POI categories x counts within 500/1000/1500 m plus distance to nearest), from libs.geo.load_pois through Overpass, using the same tags and box as notebook 04. Listings outside the box stay missing."],
        ["Caveat", "Gini, GB and Lasso answer different questions: Gini looks at one variable alone; GB and Lasso at what a variable adds beyond all others. A variable that repeats another can have high Gini and low GB/Lasso."],
        ["Status", "Code: real/pipeline/variable_scoring.py and real/pipeline/correlations.py. Real-data scores use listings, not vacancy episodes; rerun once vacancy episodes exist."],
        ["Correlated pairs", "Candidate numeric and flag pairs with |Spearman rho| >= 0.5."],
        ["Spearman (numbers)", "Pairwise Spearman matrix of candidate numeric variables."],
        ["Cramér's V (strings)", "Pairwise association matrix of candidate string variables."],
    ]

def format_sheet(ws, name):
    """Apply consistent formatting to one workbook sheet."""
    if name == "README":
        ws.column_dimensions["A"].width = 25
        ws.column_dimensions["B"].width = 125
        for row in ws.iter_rows(min_row=3):
            row[0].font = Font(bold=True)
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        return
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    headers = [cell.value for cell in ws[1]]
    for cell in ws[1]:
        cell.fill = HEAD
        cell.font = HEAD_FONT
        cell.alignment = Alignment(wrap_text=True)
    for index, header in enumerate(headers, 1):
        width = 42 if header in ("feature", "suggested_reason", "reason") else 14
        ws.column_dimensions[get_column_letter(index)].width = width
    if "suggested" in headers:
        column = get_column_letter(headers.index("suggested") + 1)
        area = f"A2:{get_column_letter(len(headers))}{ws.max_row}"
        ws.conditional_formatting.add(
            area, FormulaRule(formula=[f'${column}2="keep"'], fill=KEEP)
        )
    if "x_status" in headers:
        column = get_column_letter(headers.index("x_status") + 1)
        area = f"A2:{get_column_letter(len(headers))}{ws.max_row}"
        ws.conditional_formatting.add(
            area, FormulaRule(formula=[f'${column}2="excluded"'], font=EXCL)
        )


def build_workbook(market="chicago"):
    """Build the review workbook from existing score and correlation CSVs."""
    table_path = OUT / f"{market}_variable_scores.csv"
    if not table_path.exists():
        raise FileNotFoundError(table_path)
    table = add_decision_columns(pd.read_csv(table_path))
    meta_path = OUT / f"{market}_scoring_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    summary = summary_table(table, meta)
    summary.insert(0, "market", market)
    strings = table[table.type.eq("string")]
    workbook = OUT / "variable_scoring.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame(readme_rows()).to_excel(
            writer, sheet_name="README", index=False, header=False
        )
        summary.to_excel(writer, sheet_name="Summary", index=False)
        table.to_excel(writer, sheet_name="Chicago", index=False)
        strings.to_excel(writer, sheet_name="Strings", index=False)
        sheets = [
            ("correlation_pairs.csv", "Correlated pairs"),
            ("spearman_numbers.csv", "Spearman (numbers)"),
            ("cramers_v_strings.csv", "Cramér's V (strings)"),
        ]
        for suffix, sheet in sheets:
            path = OUT / f"{market}_{suffix}"
            if path.exists():
                pd.read_csv(path).to_excel(writer, sheet_name=sheet, index=False)
        for name, worksheet in writer.sheets.items():
            format_sheet(worksheet, name)
    print("wrote", workbook)

def main():
    """Run scoring or rebuild the workbook from existing CSV results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["chicago", "dc"], default="chicago")
    parser.add_argument("--nrows", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        build_workbook(args.market)
        return

    frame, table, _, _, rules = build_features(args.market, args.nrows)
    kinds = {
        feature: "string" if kind == "string" else "flag" if kind == "flag" else "number"
        for feature, kind in table.type.items()
    }
    candidates = table.index[table.x_status.eq("candidate")].tolist()
    specs = {feature: kinds[feature] for feature in candidates}
    scores, meta, sample = score_candidates(
        frame,
        specs,
        TARGET,
        GROUP,
        SAMPLE,
        cache=PROCESSED / f"{args.market}_gb_cache.csv",
    )
    target_rows = frame[TARGET].notna()
    extra_frame = frame.loc[target_rows].copy()
    extra_frame["listing_deposit"] = extra_frame["listing_deposit"].replace(0, float("nan"))
    extra = gini_scores(
        extra_frame,
        {"listing_deposit": "number", "days_listed": "number"},
        TARGET,
        frame.loc[target_rows, GROUP].to_numpy(),
    )
    table = table.join(pd.concat([scores, extra]), how="left")
    table = decide(table, sample, kinds)
    columns = [
        "type", "source_table", "completeness_pct", "n_levels", "x_status", "reason",
        "gini", "gradient_boosting", "lasso", "lasso_levels_kept", "corr_with_target",
        "n_scored", "n_methods", "redundant_with", "suggested", "suggested_reason",
    ]
    table = table[columns].sort_values(
        ["suggested", "gradient_boosting"],
        ascending=[False, False],
        na_position="last",
    )
    table = add_decision_columns(table)
    table.round(4).to_csv(OUT / f"{args.market}_variable_scores.csv", index_label="feature")
    meta.update(
        market=args.market,
        cleaning=rules,
        counts={
            f"{kind}/{status}": int(count)
            for (kind, status), count in table.groupby(["type", "x_status"]).size().items()
        },
        kept=table.index[table.suggested.eq("keep")].tolist(),
    )
    (OUT / f"{args.market}_scoring_meta.json").write_text(json.dumps(meta, indent=2))
    build_workbook(args.market)


if __name__ == "__main__":
    main()
