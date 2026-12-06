"""Shared feature selection and training loop for benchmark model notebooks."""
import re
import time

import numpy as np
import pandas as pd

from libs import benchmark, interpret, model_comparison
from libs.comp_features import COMP_COLS
from libs.market_rent import model_features
from libs.paths import OUTPUTS

FAMILIES = ["Gradient boosting, Phase 1 settings", "Gradient boosting, tuned",
            "Neural network 256-128-64", "Random forest, tuned", "Ridge, tuned"]
VARIABLE_SETS = ["34 variables", "297 features"]
BENCH = benchmark.BENCH


def load_base():
    """The shared base every training notebook uses: benchmark split plus comp features."""
    return model_comparison.build_dataset(with_income=False, with_comps=True)


def variables(data, variable_set, comps):
    """Select one of the two shared feature sets, optionally adding comp columns."""
    if variable_set == "34 variables":
        cols = model_features(OUTPUTS / "feature_selection" / "chicago_variable_scores.csv")
        out = {"numbers": list(cols["numbers"]), "strings": list(cols["strings"])}
        assert len(out["numbers"]) + len(out["strings"]) == 34
    elif variable_set == "297 features":
        out = {"numbers": list(dict.fromkeys(model_comparison.NUMERIC + data.amenities + data.map_cols)),
               "strings": list(model_comparison.CATEGORICAL)}
        # "297 features" is the historical name of the combined set; with the current amenity
        # list it has 298 columns. It is the same column list the saved 297-feature runs used.
        count = len(out["numbers"]) + len(out["strings"])
        expected = len(data.features) - (len(COMP_COLS) if data.has_comps else 0)
        assert count == expected and count in {297, 298}, (
            f"Combined feature set has {count}, while the shared model specifications expect {expected}")
    else:
        raise ValueError(f"unknown variable set: {variable_set}")
    if comps:
        out["numbers"] += list(COMP_COLS)
    return out


def version_name(family, variable_set, comps):
    return f"{family} ({variable_set}, {'comps' if comps else 'no comps'})"


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def run_grid(family, fit, data, variable_sets=VARIABLE_SETS, comps=(False, True), rerun=False, notes=""):
    """Fit, score, and save predictions and validation permutation importance per version."""
    result = []
    for variable_set in variable_sets:
        for use_comps in comps:
            name = version_name(family, variable_set, use_comps)
            cols = variables(data, variable_set, use_comps)
            names = cols["numbers"] + cols["strings"]
            train = data.frame.loc[data.train, names].copy()
            val = data.frame.loc[data.cal, names].copy()
            test = data.frame.loc[data.test, names].copy()
            y_train = data.frame.loc[data.train, "rent_amount"].to_numpy(float)
            y_val = data.frame.loc[data.cal, "rent_amount"].to_numpy(float)
            slug = _slug(name)
            pred_dir = BENCH / "predictions"
            val_dir = BENCH / "validation"
            imp_dir = BENCH / "importance"
            test_path, val_path, imp_path = pred_dir / f"{slug}.csv", val_dir / f"{slug}.csv", imp_dir / f"{slug}.csv"
            started = time.time()
            if not rerun and test_path.exists() and val_path.exists() and imp_path.exists():
                test_pred, val_pred = pd.read_csv(test_path), pd.read_csv(val_path)
                pd.read_csv(imp_path)
                val_mdape = np.nan
            else:
                predict = fit(train, y_train, val, y_val, cols)
                val_predicted = np.maximum(np.asarray(predict(val), float), 100)
                test_predicted = np.maximum(np.asarray(predict(test), float), 100)
                val_pred = pd.DataFrame({"listing_id": data.frame.loc[data.cal, "listing_id"].to_numpy(),
                                         "predicted_rent": val_predicted})
                test_pred = pd.DataFrame({"listing_id": data.frame.loc[data.test, "listing_id"].to_numpy(),
                                          "predicted_rent": test_predicted})
                groups = {}
                for column in names:
                    groups.setdefault(interpret.feature_group(column), []).append(column)
                importance = interpret.grouped_permutation_importance(predict, val, y_val, groups)
                imp_dir.mkdir(parents=True, exist_ok=True)
                importance.to_csv(imp_path, index=False)
                val_mdape = float(np.median(np.abs(val_predicted - y_val) / y_val) * 100)
            row = benchmark.score(test_pred, name, family=family, variables=variable_set,
                                  comps="yes" if use_comps else "no", val_predictions=val_pred, notes=notes)
            val_mdape = row["val_mdape"]
            row_out = {"version": name, "variables": variable_set, "comps": use_comps,
                       "val_mdape": val_mdape, "test_mdape": row["mdape"],
                       "within_10": row["within_10"], "seconds": time.time() - started}
            result.append(row_out)
            print(f"{name}: {row_out['seconds']:.1f}s; validation MdAPE {val_mdape:.2f}%")
    return pd.DataFrame(result)
