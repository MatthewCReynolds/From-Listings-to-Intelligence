"""Fit the Phase 1 models on one shared hidden-building benchmark."""
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from libs import benchmark
from libs.market_rent import add_created
from libs.paths import OUTPUTS
from libs.comp_features import COMP_COLS

OUTPUT_DIR = OUTPUTS / "model_comparison"
NUMERIC = ["bedrooms", "full_baths", "square_feet", "year_built", "listing_year", "listing_month"]
CATEGORICAL = ["address_zip", "uru_type"]


@dataclass
class ComparisonData:
    frame: pd.DataFrame
    train: pd.Series
    cal: pd.Series
    test: pd.Series
    map_cols: list
    tag_cols: list
    amenities: list
    has_income: bool
    has_comps: bool = False

    @property
    def features(self):
        return NUMERIC + (["median_hh_income"] if self.has_income else []) + CATEGORICAL + self.amenities + self.map_cols + (COMP_COLS if self.has_comps else [])


class FrequentCategoryGrouper(BaseEstimator, TransformerMixin):
    def __init__(self, max_categories=200):
        self.max_categories = max_categories

    def fit(self, X, y=None):
        x = pd.DataFrame(X)
        self.frequent_categories_ = [set(x.iloc[:, i].value_counts().head(self.max_categories).index)
                                     for i in range(x.shape[1])]
        return self

    def transform(self, X):
        x = pd.DataFrame(X).copy()
        for i, cats in enumerate(self.frequent_categories_):
            x.iloc[:, i] = x.iloc[:, i].where(x.iloc[:, i].isin(cats), "__OTHER__")
        return x.to_numpy()


def select_amenities(frame, train_mask, tag_cols):
    return [c for c in tag_cols if c in frame and frame.loc[train_mask, c].nunique(dropna=False) > 1]


def build_dataset(with_income=True, with_comps=False):
    from libs.listing_features import build_features
    from income_enrichment.income import DEFAULT_ACS_FILE, add_income, load_income_by_zip

    df, _, map_cols, tag_cols, _ = build_features("chicago")
    df = add_created(df)
    df = df[df.created.notna() & df.rent_amount.notna()].copy()
    train = benchmark.train_mask(df)
    cal_ids = benchmark.load_cal().listing_id
    test_ids = benchmark.load_test().listing_id
    cal, test = df.listing_id.isin(cal_ids), df.listing_id.isin(test_ids)
    assert int(test.sum()) == 6048, f"expected 6,048 test rows, got {int(test.sum())}"
    assert int(cal.sum()) == 6459, f"expected 6,459 calibration rows, got {int(cal.sum())}"
    for mask, label in [(cal, "calibration"), (test, "test")]:
        assert not df.loc[mask, "listing_id"].duplicated().any(), f"duplicate {label} listing_id"
    has_income = bool(with_income and Path(DEFAULT_ACS_FILE).exists())
    if has_income:
        df = add_income(df, load_income_by_zip())
    elif with_income:
        print("Income runs are skipped because real/data/external/acs_2024_median_income_zcta.json is missing (it needs a free Census key, CENSUS_API_KEY, or the file from a teammate).")
    if with_comps:
        from libs.comp_features import build_comp_features
        df = df.merge(build_comp_features(df, use_cache=True), on="listing_id", how="left", validate="one_to_one")
        df["has_comps"] = df["has_comps"].fillna(0).astype(int)
    for c in CATEGORICAL:
        # Plain strings with NaN kept as NaN: SimpleImputer does not recognise pandas' pd.NA.
        df[c] = df[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    amenities = select_amenities(df, train, tag_cols)
    # A missing amenity flag counts as "not listed" (0) for every model and every version.
    df[amenities] = df[amenities].fillna(0)
    data = ComparisonData(df, train, cal, test, list(map_cols), list(tag_cols), amenities, has_income, with_comps)
    base_count = len(data.features) - (len(COMP_COLS) if with_comps else 0)
    comp_note = f", {len(COMP_COLS)} comp features" if with_comps else ""
    print(f"Features: {base_count} base ({len(amenities)} amenities, {len(map_cols)} map{comp_note}); income available: {has_income}")
    return data


def build_preprocessors(amenities, map_cols, with_income=False, comp_cols=None):
    numbers = NUMERIC + (["median_hh_income"] if with_income else [])
    cats = CATEGORICAL
    comp_cols = list(comp_cols or [])
    ohe = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numbers + list(map_cols) + comp_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cats),
        ("amenities", "passthrough", list(amenities)),
    ], remainder="drop")

    def to_string(x):
        return x.astype(str)

    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("string", FunctionTransformer(to_string)),
                         ("grouper", FrequentCategoryGrouper(200)),
                         ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    ordinal = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numbers),
        ("cat", cat_pipe, cats),
        ("amenities", "passthrough", list(amenities)),
        ("map", SimpleImputer(strategy="median"), list(map_cols)),
        ("comps", "passthrough", comp_cols),
    ], remainder="drop")
    return ohe, ordinal, [len(numbers), len(numbers) + 1]


def model_specs(data, max_epochs=100, batch_size=256):
    specs = []
    ohe, ordinal, positions = build_preprocessors(data.amenities, data.map_cols, False)
    label = "297 features"
    specs.extend([
        {"name": f"Ridge, tuned ({label})", "kind": "ridge", "pre": ohe, "income": False,
         "estimator": Ridge(alpha=27.502534549448693, fit_intercept=True)},
        {"name": f"Decision tree, tuned ({label})", "kind": "tree", "pre": ohe, "income": False,
         "estimator": DecisionTreeRegressor(max_depth=25, max_features=None, min_samples_leaf=6, min_samples_split=2, random_state=710)},
        {"name": f"Random forest, tuned ({label})", "kind": "forest", "pre": ohe, "income": False,
         "estimator": RandomForestRegressor(n_estimators=206, max_depth=20, max_features=.5, min_samples_leaf=4, min_samples_split=11, random_state=710, n_jobs=-1)},
        {"name": f"Gradient boosting, tuned ({label})", "kind": "boost", "pre": ordinal, "income": False,
         "estimator": HistGradientBoostingRegressor(learning_rate=.1098817199798199, max_iter=475, max_leaf_nodes=47,
              min_samples_leaf=55, l2_regularization=.0019513910359888207, random_state=710, categorical_features=positions)},
        {"name": f"Neural network 256-128-64 ({label})", "kind": "nn", "income": False, "max_epochs": max_epochs, "batch_size": batch_size},
    ])
    if data.has_comps:
        cohe, cordinal, cpositions = build_preprocessors(data.amenities, data.map_cols, False, COMP_COLS)
        specs.extend([
            {"name": "Phase 1 gradient boosting (34 variables + comps)", "kind": "phase1", "income": False, "comps": True},
            {"name": "Gradient boosting, tuned (297 features + comps)", "kind": "boost", "pre": cordinal, "income": False, "comps": True,
             "estimator": HistGradientBoostingRegressor(learning_rate=.1098817199798199, max_iter=475, max_leaf_nodes=47, min_samples_leaf=55, l2_regularization=.0019513910359888207, random_state=710, categorical_features=cpositions)},
            {"name": "Neural network 256-128-64 (297 features + comps)", "kind": "nn", "income": False, "comps": True, "max_epochs": max_epochs, "batch_size": batch_size},
        ])
    if data.has_income:
        ohe, ordinal, positions = build_preprocessors(data.amenities, data.map_cols, True)
        label = "297 features + income"
        specs += [
            {"name": f"Random forest, tuned ({label})", "kind": "forest", "pre": ohe, "income": True,
             "estimator": RandomForestRegressor(n_estimators=206, max_depth=20, max_features=.5, min_samples_leaf=4, min_samples_split=11, random_state=710, n_jobs=-1)},
            {"name": f"Gradient boosting, tuned ({label})", "kind": "boost", "pre": ordinal, "income": True,
             "estimator": HistGradientBoostingRegressor(learning_rate=.1098817199798199, max_iter=475, max_leaf_nodes=47,
              min_samples_leaf=55, l2_regularization=.0019513910359888207, random_state=710, categorical_features=positions)},
            {"name": f"Neural network 256-128-64 ({label})", "kind": "nn", "income": True, "max_epochs": max_epochs, "batch_size": batch_size},
        ]
    return specs


def _model_frame(data, spec):
    cols = NUMERIC + CATEGORICAL + list(data.amenities) + list(data.map_cols)
    if spec["income"]:
        cols += ["median_hh_income"]
    if spec.get("comps"):
        cols += COMP_COLS
    if spec.get("kind") == "phase1":
        from libs.market_rent import model_features
        features = model_features(OUTPUTS / "feature_selection" / "chicago_variable_scores.csv")
        cols = list(dict.fromkeys(features["numbers"] + features["strings"] + COMP_COLS))
    return data.frame[cols]


def _fit_predict_nn(spec, data, train_idx, cal_idx):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    nums = NUMERIC + (["median_hh_income"] if spec["income"] else []) + list(data.map_cols) + (COMP_COLS if spec.get("comps") else [])
    cats = CATEGORICAL
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32))]), cats),
        ("amenities", "passthrough", data.amenities),
    ], sparse_threshold=1.0)
    X = _model_frame(data, spec)
    xt = pre.fit_transform(X.iloc[train_idx]).astype(np.float32)
    xc = pre.transform(X.iloc[cal_idx]).astype(np.float32)
    if not sparse.issparse(xt):
        xt, xc = sparse.csr_matrix(xt), sparse.csr_matrix(xc)
    else:
        xt, xc = xt.tocsr(), xc.tocsr()
    y = data.frame.rent_amount.to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(y[train_idx, None])
    yt = scaler.transform(y[train_idx, None]).astype(np.float32)
    yc = scaler.transform(y[cal_idx, None]).astype(np.float32)
    torch.manual_seed(710); np.random.seed(710)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(xt.shape[1], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    loss_fn = nn.MSELoss()

    class SparseDataset(Dataset):
        def __init__(self, matrix, target): self.matrix, self.target = matrix, target
        def __len__(self): return self.matrix.shape[0]
        def __getitem__(self, i): return i
    ds = SparseDataset(xt, yt)
    generator = torch.Generator().manual_seed(710)
    loader = DataLoader(ds, batch_size=spec["batch_size"], shuffle=True, generator=generator,
                        collate_fn=lambda ix: (torch.from_numpy(xt[ix].toarray()), torch.from_numpy(yt[ix])))
    def predict_matrix(matrix):
        model.eval(); out=[]
        with torch.no_grad():
            for start in range(0, matrix.shape[0], spec["batch_size"]):
                batch=torch.from_numpy(matrix[start:start+spec["batch_size"]].toarray()).to(device)
                out.extend(model(batch).cpu().numpy().ravel())
        return scaler.inverse_transform(np.asarray(out).reshape(-1,1)).ravel()
    best, best_loss, stale = None, np.inf, 0
    for _ in range(spec.get("max_epochs",100)):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device); opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            losses=[]
            for start in range(0, len(yc), spec["batch_size"]):
                xb=torch.from_numpy(xc[start:start+spec["batch_size"]].toarray()).to(device)
                yb=torch.from_numpy(yc[start:start+spec["batch_size"]]).to(device)
                losses.append(float(loss_fn(model(xb), yb).item()) * len(yb))
        val=sum(losses)/len(yc)
        if val < best_loss:
            best_loss, best, stale = val, {k:v.detach().clone() for k,v in model.state_dict().items()}, 0
        else: stale += 1
        if stale >= 10: break
    model.load_state_dict(best)
    def predict(frame):
        matrix = pre.transform(frame).astype(np.float32)
        if not sparse.issparse(matrix): matrix = sparse.csr_matrix(matrix)
        else: matrix = matrix.tocsr()
        return predict_matrix(matrix)
    return predict


def fit_predictor(spec, data):
    """Fit on train rows (calibration only controls NN stopping) and return raw-frame predictor."""
    train_idx = np.flatnonzero(data.train.to_numpy())
    cal_idx = np.flatnonzero(data.cal.to_numpy())
    if spec["kind"] == "nn":
        fitted = _fit_predict_nn(spec, data, train_idx, cal_idx)
        return lambda frame: np.maximum(fitted(frame), 100)
    X = _model_frame(data, spec)
    if spec["kind"] == "phase1":
        from libs.market_rent import model_features, prepare_X, train_model
        features = model_features(OUTPUTS / "feature_selection" / "chicago_variable_scores.csv")
        base_train = data.frame.iloc[train_idx]
        encoded, encoders = prepare_X(base_train, features, target=base_train.rent_amount)
        train = pd.concat([encoded.reset_index(drop=True), base_train[COMP_COLS].reset_index(drop=True)], axis=1)
        model = train_model(train, base_train.rent_amount, seed=42)
        def predict(frame):
            encoded_frame, _ = prepare_X(frame, features, encoders=encoders)
            matrix = pd.concat([encoded_frame.reset_index(drop=True), frame[COMP_COLS].reset_index(drop=True)], axis=1)
            return np.maximum(model.predict(matrix), 100)
        return predict
    estimator = Pipeline([("pre", spec["pre"]), ("model", spec["estimator"])])
    estimator.fit(X.iloc[train_idx], data.frame.rent_amount.iloc[train_idx])
    return lambda frame: np.maximum(np.asarray(estimator.predict(frame[ X.columns ])), 100)


def _slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def run_model(spec, data, use_cache=True, output_dir=None):
    dest = Path(output_dir or OUTPUT_DIR) / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    slug = _slug(spec["name"])
    cal_file, test_file = dest / f"{slug}_cal.csv", dest / f"{slug}_test.csv"
    if use_cache and cal_file.exists() and test_file.exists():
        cal_pred, test_pred = pd.read_csv(cal_file), pd.read_csv(test_file)
        actual = data.frame.loc[data.cal, ["listing_id", "rent_amount"]].merge(cal_pred, on="listing_id", validate="one_to_one")
        mdape = float((actual.predicted_rent.sub(actual.rent_amount).abs() / actual.rent_amount).median() * 100)
        return mdape, test_pred
    started = time.time()
    train_idx, cal_idx, test_idx = [np.flatnonzero(m.to_numpy()) for m in (data.train, data.cal, data.test)]
    predictor = fit_predictor(spec, data)
    X = _model_frame(data, spec)
    cal_values = predictor(X.iloc[cal_idx]); test_values = predictor(X.iloc[test_idx])
    cal_values = np.asarray(cal_values); test_values = np.asarray(test_values)
    clipped_cal, clipped_test = int((cal_values < 100).sum()), int((test_values < 100).sum())
    print(f"{spec['name']}: clipped {clipped_cal} cal and {clipped_test} test predictions")
    cal_values, test_values = np.maximum(cal_values, 100), np.maximum(test_values, 100)
    cal_pred = pd.DataFrame({"listing_id": data.frame.listing_id.iloc[cal_idx].to_numpy(), "predicted_rent": cal_values})
    test_pred = pd.DataFrame({"listing_id": data.frame.listing_id.iloc[test_idx].to_numpy(), "predicted_rent": test_values})
    cal_pred.to_csv(cal_file, index=False); test_pred.to_csv(test_file, index=False)
    actual = data.frame.iloc[cal_idx].rent_amount.to_numpy()
    mdape = float(np.median(np.abs(cal_values - actual) / actual) * 100)
    print(f"{spec['name']}: fit and predict {time.time()-started:.1f}s; cal MdAPE {mdape:.2f}%")
    return mdape, test_pred


def blend_with_comps(test_predictions):
    path = benchmark.BENCH / benchmark.COMPS_FILE
    comps = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["listing_id", "comp_baseline"])
    out = test_predictions.merge(comps, on="listing_id", how="left")
    out["predicted_rent"] = np.where(out.comp_baseline.notna(), .5 * (out.predicted_rent + out.comp_baseline), out.predicted_rent)
    return out[["listing_id", "predicted_rent"]]


def score_model(spec, predictions):
    if spec["kind"] == "nn":
        notes = ("settings from nb 10 (AdamW, weight decay 0.001), early stopping on calibration rows; "
                 "not re-tuned on the benchmark")
    else:
        notes = "settings tuned on the units-hidden split (nb 08); not re-tuned on the benchmark"
    if spec.get("comps"):
        notes += "; comp features from 6-month snapshots, train buildings only"
    return benchmark.score(predictions, spec["name"], notes=notes)
