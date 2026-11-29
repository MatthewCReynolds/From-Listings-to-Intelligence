"""Scoring for real Chicago Dwellsy listings: one method for every variable type.

The three scores follow synthetic notebook 03 (numerical selection) exactly, extended to strings:

- gini: libs.stats.gini against the target, on rows where the variable is present. A string has no
  natural order, so its categories are ordered by their mean target computed out of fold (GroupKFold
  by building, smoothed toward the training mean); unseen categories get the training mean.
- gradient_boosting: R² lost on unseen buildings when the variable is shuffled (permutation on up to 50,000 validation rows per fold,
  importance of HistGradientBoostingRegressor, GroupKFold by building). A string is one native
  categorical column, so it gets one importance like any other variable.
- lasso: L1 regression on standardized, median-imputed inputs, alpha by the 1-SE rule. For a
  number or flag it is the signed coefficient ($ per standard deviation). A string is one-hot coded
  (levels with at least MIN_LEVEL_ROWS rows), and its score is the standard deviation of its summed
  contribution in $: the same scale as a number's |coefficient|, but unsigned.

Unlike notebook 03, the models only see candidates, all types together, so a leaky column cannot
absorb the importance and strings, flags and numbers compete in the same model.

Decision rules follow notebook 06 for every type: candidate, completeness > 50%, kept by at least 2
of 3 methods, then redundancy (Spearman |rho| >= 0.9 between numbers and flags, Cramér's V > 0.9
between strings, as in notebook 08); of a redundant pair the one with lower gradient boosting goes.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import GroupKFold

from libs.stats import cramers_v, gini

SEED = 42
N_FOLDS = 3
ENCODE_FOLDS = 5
SMOOTHING = 20
MAX_CAT_LEVELS = 254          # HistGradientBoosting accepts at most 255 categories per column
MIN_LEVEL_ROWS = 200
PERM_ROWS = 50_000      # validation rows shuffled per fold
N_REPEATS = 3
GINI_MIN, GB_MIN = 0.10, 0.001
MIN_COMPLETENESS, MIN_METHODS = 50, 2
REDUNDANT_RHO, REDUNDANT_V = 0.9, 0.9


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def oof_encode(codes, y, groups, folds=ENCODE_FOLDS, smoothing=SMOOTHING):
    """Out-of-fold smoothed mean target per category (missing is its own category)."""
    codes = codes.astype("string").fillna("__missing__").to_numpy()
    y = np.asarray(y, float)
    encoded = np.empty(len(y))
    for train, valid in GroupKFold(n_splits=folds).split(codes, y, groups):
        frame = pd.DataFrame({"c": codes[train], "y": y[train]})
        stats = frame.groupby("c")["y"].agg(["sum", "count"])
        prior = y[train].mean()
        means = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)
        encoded[valid] = pd.Series(codes[valid]).map(means).fillna(prior).to_numpy()
    return encoded


def gini_scores(frame, specs, target, groups):
    """Gini (and Spearman with the target) for every variable in specs."""
    y_all = frame[target]
    rows = []
    for name, kind in specs.items():
        if kind == "string":
            ok = y_all.notna()
            x = pd.Series(oof_encode(frame.loc[ok, name], y_all[ok], groups[ok]), index=y_all[ok].index)
        else:
            ok = frame[name].notna() & y_all.notna()
            x = frame.loc[ok, name].astype(float)
        y = y_all[ok]
        row = {"feature": name, "n_scored": int(ok.sum())}
        row["gini"] = gini(x, y) if x.nunique() > 1 else np.nan
        row["corr_with_target"] = x.corr(y, method="spearman") if x.nunique() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")


def model_matrix(frame, specs):
    """Numbers and flags as float, strings as integer codes of their most frequent levels."""
    columns, is_cat = {}, []
    for name, kind in specs.items():
        if kind == "string":
            s = frame[name].astype("string")
            top = s.value_counts().head(MAX_CAT_LEVELS).index
            codes = pd.Categorical(s.where(s.isin(top), "__other__"))
            columns[name] = pd.Series(codes.codes, index=frame.index).replace(-1, np.nan).astype(float)
            is_cat.append(True)
        else:
            columns[name] = frame[name].astype(float)
            is_cat.append(False)
    return pd.DataFrame(columns, index=frame.index), np.array(is_cat)


def gb_importance(X, is_cat, y, groups, folds, max_iter=300):
    """Permutation importance in one process (the model's own threads do the work).

    sklearn's permutation_importance(n_jobs=-1) starts one process per core, each running a
    multithreaded predict on its own copy of the data: on this laptop that oversubscribed the CPU
    and ran out of memory. Shuffling a column in place and restoring it gives the same numbers.
    """
    rng = np.random.RandomState(SEED)
    A = X.to_numpy(dtype=np.float64)
    importances, fold_r2 = [], []
    for i, (train, valid) in enumerate(folds, 1):
        model = HistGradientBoostingRegressor(max_iter=max_iter, random_state=SEED,
                                              categorical_features=is_cat)
        model.fit(A[train], y[train])
        score = r2_score(y[valid], model.predict(A[valid]))
        fold_r2.append(score)
        rows = rng.choice(valid, PERM_ROWS, replace=False) if len(valid) > PERM_ROWS else valid
        Xv, yv = A[rows].copy(), y[rows]
        base = r2_score(yv, model.predict(Xv))
        log(f"  fold {i}/{len(folds)}: R² on unseen buildings = {score:.3f}; shuffling {A.shape[1]} "
            f"variables on {len(rows):,} rows")
        drop = np.zeros(A.shape[1])
        for j in range(A.shape[1]):
            original = Xv[:, j].copy()
            losses = []
            for _ in range(N_REPEATS):
                Xv[:, j] = rng.permutation(original)
                losses.append(base - r2_score(yv, model.predict(Xv)))
            Xv[:, j] = original
            drop[j] = np.mean(losses)
        importances.append(drop)
    return pd.Series(np.mean(importances, axis=0), index=X.columns), float(np.mean(fold_r2))


def lasso_scores(frame, specs, y, folds):
    """Signed coefficient for numbers and flags; contribution spread for one-hot strings."""
    blocks, owners = [], []
    for name, kind in specs.items():
        if kind == "string":
            s = frame[name].astype("string").fillna("__missing__")
            counts = s.value_counts()
            levels = counts[counts >= MIN_LEVEL_ROWS].index[1:]   # the most frequent level is the baseline
            for level in levels:
                blocks.append((s == level).to_numpy(dtype=np.float32))
                owners.append(name)
        else:
            x = frame[name].astype(float)
            blocks.append(x.fillna(x.median()).to_numpy(dtype=np.float32))
            owners.append(name)
    M = np.column_stack(blocks).astype(np.float64)
    del blocks
    sd = M.std(axis=0)
    sd[sd == 0] = 1
    M -= M.mean(axis=0)
    M /= sd
    Ms = M
    cv = LassoCV(alphas=40, cv=folds, max_iter=5000, n_jobs=1).fit(Ms, y)
    mse = cv.mse_path_.mean(axis=1)
    se = cv.mse_path_.std(axis=1) / np.sqrt(len(folds))
    alpha = cv.alphas_[mse <= mse.min() + se[mse.argmin()]].max()
    coef = Lasso(alpha=alpha, max_iter=5000).fit(Ms, y).coef_
    owners = np.array(owners)
    out, levels_kept = {}, {}
    for name, kind in specs.items():
        cols = np.where(owners == name)[0]
        if kind == "string":
            contribution = Ms[:, cols] @ coef[cols] if len(cols) else np.zeros(len(y))
            out[name] = float(contribution.std())
            levels_kept[name] = f"{int((coef[cols] != 0).sum())} of {len(cols)} levels"
        else:
            out[name] = float(coef[cols[0]])
    return pd.Series(out), pd.Series(levels_kept, dtype="object"), float(alpha), int(Ms.shape[1])


def score_candidates(frame, specs, target, group_col, sample_n, cache=None):
    """All three scores for the candidates in specs ({name: 'number'|'flag'|'string'})."""
    data = frame[frame[target].notna()]
    groups_all = data[group_col].to_numpy()
    log(f"Gini on {len(data):,} rows for {len(specs)} variables")
    scores = gini_scores(data, specs, target, groups_all)

    sample = data.sample(min(sample_n, len(data)), random_state=SEED)
    y = sample[target].to_numpy(float)
    groups = sample[group_col].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(sample, y, groups))
    log(f"Gradient boosting on {len(sample):,} sampled rows, {N_FOLDS}-fold GroupKFold by {group_col}")
    cached = pd.read_csv(cache, index_col=0) if cache is not None and Path(cache).exists() else None
    if cached is not None and set(cached.index) == set(specs):
        log(f"  reusing cached gradient boosting scores from {Path(cache).name}")
        scores["gradient_boosting"] = cached["gradient_boosting"]
        gb_r2 = float(cached["gb_r2"].iloc[0])
    else:
        X, is_cat = model_matrix(sample, specs)
        scores["gradient_boosting"], gb_r2 = gb_importance(X, is_cat, y, groups, folds)
        del X
        if cache is not None:
            scores[["gradient_boosting"]].assign(gb_r2=gb_r2).to_csv(cache)
    log("Lasso on the same sample and folds")
    lasso, levels, alpha, width = lasso_scores(sample, specs, y, folds)
    scores["lasso"] = lasso
    scores["lasso_levels_kept"] = levels
    meta = {"rows": len(data), "sample": len(sample), "gb_r2_unseen_buildings": round(gb_r2, 4),
            "lasso_alpha": round(alpha, 3), "lasso_columns": width,
            "lasso_nonzero": int((lasso != 0).sum())}
    log(f"done: GB R² {gb_r2:.3f}; Lasso kept {meta['lasso_nonzero']} of {len(specs)} variables")
    return scores, meta, sample


def decide(table, frame, kinds):
    """Notebook 06's rules for every type, plus notebook 08's Cramér's V check for strings."""
    t = table.copy()
    t["n_methods"] = ((t["gini"].abs() >= GINI_MIN).astype(int)
                      + (t["gradient_boosting"] > GB_MIN).astype(int)
                      + (t["lasso"].fillna(0) != 0).astype(int))
    t["redundant_with"] = ""
    t["suggested"] = "drop"
    t["suggested_reason"] = t["reason"].where(t["reason"].astype(bool), t["x_status"])
    cand = t["x_status"].eq("candidate")
    for name in t.index[cand]:
        row = t.loc[name]
        if row["completeness_pct"] <= MIN_COMPLETENESS:
            t.loc[name, "suggested_reason"] = f"completeness {row['completeness_pct']:.1f}% <= {MIN_COMPLETENESS}%"
        elif row["n_methods"] < MIN_METHODS:
            t.loc[name, "suggested_reason"] = f"kept by {int(row['n_methods'])} of 3 methods"
        else:
            t.loc[name, ["suggested", "suggested_reason"]] = ["keep", "keep"]

    survivors = [n for n in t.index if t.loc[n, "suggested"] == "keep"]
    gb = t["gradient_boosting"]
    num = [n for n in survivors if kinds[n] != "string"]
    pairs = []
    if len(num) > 1:
        corr = frame[num].astype(float).corr(method="spearman", min_periods=100)
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and abs(v) >= REDUNDANT_RHO:
                    pairs.append((abs(v), a, b, f"rho={v:+.2f}"))
    strs = [n for n in survivors if kinds[n] == "string"]
    for i, a in enumerate(strs):
        for b in strs[i + 1:]:
            v = cramers_v(frame[a].astype("string"), frame[b].astype("string"))
            if pd.notna(v) and v > REDUNDANT_V:
                pairs.append((v, a, b, f"Cramér's V={v:.2f}"))
    alive = set(survivors)
    for _, a, b, label in sorted(pairs, reverse=True):
        if a not in alive or b not in alive:
            continue
        loser, keeper = (a, b) if gb[a] < gb[b] else (b, a)
        alive.discard(loser)
        t.loc[loser, ["suggested", "suggested_reason", "redundant_with"]] = [
            "drop", f"redundant with {keeper} ({label}), lower GB importance", keeper]
    return t
