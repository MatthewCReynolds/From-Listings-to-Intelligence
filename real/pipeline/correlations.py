"""Build correlations for scored Chicago listing features.

Run variable_scoring.py first, then this script. Outputs are correlation matrices,
qualified pairs, a heatmap, and an updated workbook in outputs/feature_selection/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from libs.listing_features import TARGET, build_features
from libs.stats import cramers_v
from pipeline.variable_scoring import OUT, build_workbook

SEED = 42
PAIR_COLUMNS = [
    "variable_1", "type_1", "variable_2", "type_2", "spearman", "abs_spearman",
    "n_pairs", "suggested_1", "suggested_2", "strength",
]


def correlation_pairs(frame, candidates):
    """Return qualified pairs using whole-column ranks and pairwise-complete correlations.

    With missing values this is Spearman with ranks taken over each whole column, then Pearson
    correlations are computed pairwise on the available ranks.
    """
    names = candidates.index.tolist()
    values = frame[names]
    ranks = values.rank()
    correlations = ranks.corr(min_periods=100)
    observed = values.notna().astype("int64")
    counts = observed.T.dot(observed)
    upper = np.triu(np.ones(correlations.shape, dtype=bool), k=1)
    mask = upper & correlations.abs().ge(0.5).to_numpy()
    rows, cols = np.where(mask)
    records = []
    for row, col in zip(rows, cols):
        first, second = names[row], names[col]
        rho = correlations.iat[row, col]
        magnitude = abs(rho)
        strength = "redundant" if magnitude >= 0.9 else "strong" if magnitude >= 0.7 else "moderate"
        records.append({
            "variable_1": first,
            "type_1": candidates.loc[first, "type"],
            "variable_2": second,
            "type_2": candidates.loc[second, "type"],
            "spearman": rho,
            "abs_spearman": magnitude,
            "n_pairs": int(counts.iat[row, col]),
            "suggested_1": candidates.loc[first, "suggested"],
            "suggested_2": candidates.loc[second, "suggested"],
            "strength": strength,
        })
    return pd.DataFrame(records, columns=PAIR_COLUMNS).sort_values(
        "abs_spearman", ascending=False
    )


def heatmap(matrix, variables, output):
    """Save the candidate number Spearman heatmap."""
    size = max(8, len(variables) * 0.45), max(6, len(variables) * 0.42)
    fig, ax = plt.subplots(figsize=size)
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    positions = range(len(variables))
    ax.set_xticks(list(positions), variables, rotation=90)
    ax.set_yticks(list(positions), variables)
    fig.colorbar(image, ax=ax)
    ax.set_title("Spearman correlation between candidate numeric variables (Chicago)")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def candidate_numbers(candidates):
    """List candidate numbers ordered by absolute target correlation."""
    numbers = candidates[candidates.type.eq("number")].index.tolist()
    return sorted(
        numbers,
        key=lambda name: abs(candidates.loc[name, "corr_with_target"])
        if pd.notna(candidates.loc[name, "corr_with_target"]) else -1,
        reverse=True,
    )


def cramers_matrix(frame, strings):
    """Build the candidate string Cramér's V matrix."""
    result = pd.DataFrame(index=strings, columns=strings, dtype=float)
    for index, first in enumerate(strings):
        result.loc[first, first] = 1.0
        for second in strings[index + 1:]:
            value = cramers_v(frame[first].astype("string"), frame[second].astype("string"))
            result.loc[first, second] = value
            result.loc[second, first] = value
    return result


def run(market, nrows=None):
    """Write correlation artifacts for one market and refresh its workbook."""
    scores = pd.read_csv(OUT / f"{market}_variable_scores.csv").set_index("feature")
    data, _, _, _, _ = build_features(market, nrows)
    target_rows = data[data[TARGET].notna()]
    sample = target_rows.sample(min(300_000, len(target_rows)), random_state=SEED)
    candidates = scores[scores.x_status.eq("candidate")]

    numbers = candidate_numbers(candidates)
    matrix = sample[numbers].corr(method="spearman", min_periods=100).round(4)
    matrix.rename_axis("variable").to_csv(OUT / f"{market}_spearman_numbers.csv")

    mixed = candidates[candidates.type.isin(["number", "flag"])]
    pairs = correlation_pairs(sample, mixed)
    pairs.to_csv(OUT / f"{market}_correlation_pairs.csv", index=False)

    strings = candidates[candidates.type.eq("string")].index.tolist()
    string_matrix = cramers_matrix(sample, strings)
    string_matrix.rename_axis("variable").to_csv(
        OUT / f"{market}_cramers_v_strings.csv", float_format="%.4f"
    )
    heatmap(matrix, numbers, OUT / f"{market}_spearman_heatmap.png")
    build_workbook(market)


def main():
    """Parse command line options and run the correlation pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["chicago", "dc"], default="chicago")
    parser.add_argument("--nrows", type=int)
    args = parser.parse_args()
    run(args.market, args.nrows)


if __name__ == "__main__":
    main()
