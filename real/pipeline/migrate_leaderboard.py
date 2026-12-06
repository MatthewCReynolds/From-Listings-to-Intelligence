"""Migrate saved model-comparison predictions to the shared benchmark schema."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from libs import benchmark
from libs.training import version_name

OLD_PREDICTIONS = ROOT / "outputs" / "model_comparison" / "predictions"

MIGRATIONS = {
    "Gradient boosting, tuned (297 features)": ("Gradient boosting, tuned", "297 features", "no"),
    "Gradient boosting, tuned (297 features + comps)": ("Gradient boosting, tuned", "297 features", "yes"),
    "Neural network 256-128-64 (297 features)": ("Neural network 256-128-64", "297 features", "no"),
    "Neural network 256-128-64 (297 features + comps)": ("Neural network 256-128-64", "297 features", "yes"),
    "Random forest, tuned (297 features)": ("Random forest, tuned", "297 features", "no"),
    "Ridge, tuned (297 features)": ("Ridge, tuned", "297 features", "no"),
}
OTHER = {
    "Decision tree, tuned (297 features)": ("Other runs", "297 features", "no"),
    "Neural network 256-128-64 (297 features) + comps 50/50": ("Other runs", "297 features", "blend"),
    "Phase 1 gradient boosting (34 variables + comps) + comps 50/50": ("Other runs", "34 variables", "blend"),
    "50/50 model and comps": ("Other runs", "34 variables", "blend"),
    "Comps alone": ("Comps alone", "", ""),
}
DELETE = {"Phase 1 gradient boosting (34 variables)",
          "Phase 1 gradient boosting (34 variables + comps)"}


def _slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _source(old_name, suffix):
    return OLD_PREDICTIONS / f"{_slug(old_name)}_{suffix}.csv"


def main():
    board_path = benchmark.BENCH / "leaderboard.csv"
    old = pd.read_csv(board_path)
    original_metrics = dict(zip(old.model, old.mdape))
    rows = []
    target_names = {version_name(family, variables, comps == "yes")
                    for family, variables, comps in MIGRATIONS.values()}
    target_names.update(version_name("Gradient boosting, Phase 1 settings", variables, comps)
                        for variables in ["34 variables", "297 features"] for comps in [False, True])
    for _, oldrow in old.iterrows():
        old_name = oldrow.model
        if old_name in DELETE:
            continue
        if old_name in target_names:
            rows.append(oldrow.drop(labels=[c for c in ["owner"] if c in oldrow.index]).to_dict())
            continue
        row = oldrow.drop(labels=[c for c in ["owner"] if c in oldrow.index]).to_dict()
        if old_name in MIGRATIONS:
            family, variables, comps = MIGRATIONS[old_name]
            use_comps = comps == "yes"
            new_name = version_name(family, variables, use_comps)
            test_path = benchmark.BENCH / "predictions" / f"{_slug(new_name)}.csv"
            val_path = benchmark.BENCH / "validation" / f"{_slug(new_name)}.csv"
            if not test_path.exists():
                test_path = _source(old_name, "test")
            if not val_path.exists():
                val_path = _source(old_name, "cal")
            if not test_path.exists() or not val_path.exists():
                raise FileNotFoundError(f"missing saved prediction for {old_name}")
            scored = benchmark.score(test_path, new_name, family=family, variables=variables,
                                     comps=comps, val_predictions=val_path,
                                     notes="" if pd.isna(row.get("notes")) else row.get("notes", ""))
            assert abs(scored["mdape"] - original_metrics[old_name]) < 1e-9
            rows.append(scored)
            continue
        if old_name in OTHER:
            family, variables, comps = OTHER[old_name]
            row.update(family=family, variables=variables, comps=comps)
            if old_name == "Decision tree, tuned (297 features)":
                test_path, val_path = _source(old_name, "test"), _source(old_name, "cal")
                if not test_path.exists():
                    test_path = benchmark.BENCH / "predictions" / f"{_slug(old_name)}.csv"
                if not val_path.exists():
                    val_path = benchmark.BENCH / "validation" / f"{_slug(old_name)}.csv"
                if not test_path.exists() or not val_path.exists():
                    raise FileNotFoundError(f"missing saved prediction for {old_name}")
                scored = benchmark.score(test_path, old_name, family=family, variables=variables,
                                         comps=comps, val_predictions=val_path,
                                         notes="settings tuned on the units-hidden split (nb 08); not re-tuned on the benchmark")
                assert abs(scored["mdape"] - original_metrics[old_name]) < 1e-9
                rows.append(scored)
                continue
            row.setdefault("val_mdape", np.nan)
        else:
            raise ValueError(f"unmapped leaderboard row: {old_name}")
        rows.append(row)
    scored_board = pd.DataFrame(rows)
    preferred = ["model", "family", "variables", "comps", "val_mdape"]
    scored_board = scored_board.drop(columns=["owner"], errors="ignore")
    scored_board = scored_board[preferred + [c for c in scored_board if c not in preferred]]
    scored_board.sort_values("mdape").to_csv(board_path, index=False)
    # Old prediction names are obsolete after the version rename or deletion.
    old_pred_dir = benchmark.BENCH / "predictions"
    expected = {_slug(name) + ".csv" for name in scored_board.model}
    for path in old_pred_dir.glob("*.csv"):
        if path.name not in expected:
            path.unlink()
    if OLD_PREDICTIONS.exists():
        import shutil
        shutil.rmtree(OLD_PREDICTIONS)
    print(pd.read_csv(board_path)[["model", "family", "variables", "comps", "val_mdape", "mdape"]].to_string(index=False))


if __name__ == "__main__":
    main()
