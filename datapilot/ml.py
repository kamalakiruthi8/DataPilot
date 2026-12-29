"""Phase 6: suitability checks, leakage screening, training, evaluation and prediction.

All preprocessing lives inside a scikit-learn Pipeline, so imputation values, scaling
and category lists are learned from training rows only.
"""
import io
import platform
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .understanding import tokens

CLASSIFICATION, REGRESSION = "classification", "regression"
MIN_ROWS, SMALL_ROWS, MIN_PER_CLASS = 30, 200, 5
MAX_CLASSES, MAX_CATEGORIES, MAX_TRAIN_ROWS = 20, 50, 20000
SEED = 42


class UnsuitableData(ValueError):
    """Raised with a user-readable reason when a model should not be trained."""


# ---------------------------------------------------------------- target
def is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def infer_task(s):
    present = s.dropna()
    if not is_numeric(s):
        return CLASSIFICATION
    values = present.to_numpy(dtype=float)
    if present.nunique() <= 2 or (present.nunique() <= 10 and np.all(np.mod(values, 1) == 0)):
        return CLASSIFICATION
    return REGRESSION


def _labels(s):
    """Class labels as readable strings (1.0 -> '1')."""
    if is_numeric(s):
        return s.map(lambda v: str(int(v)) if float(v).is_integer() else str(v)).astype(object)
    return s.astype(str).astype(object)


def check_target(typed, target, task=None):
    """Return (problems, warnings, task). Any problem means: do not train."""
    problems, warnings = [], []
    data = typed.drop_duplicates()
    s = data[target].dropna()
    task = task or infer_task(data[target])
    if pd.api.types.is_datetime64_any_dtype(data[target]):
        return ["A date column cannot be used as the target."], warnings, task
    if len(s) < MIN_ROWS:
        problems.append(f"Only {len(s)} distinct rows have a value for '{target}'; at least {MIN_ROWS} are needed.")
    if s.nunique() < 2:
        problems.append(f"'{target}' has only one value, so there is nothing to predict.")
        return problems, warnings, task
    missing = int(data[target].isna().sum())
    if missing:
        warnings.append(f"{missing:,} rows with a missing target are left out.")
    if task == REGRESSION:
        if not is_numeric(data[target]):
            problems.append("Regression needs a numeric target.")
        elif s.nunique() < 10:
            problems.append("The target has fewer than 10 distinct values; treat it as classification instead.")
    else:
        counts = _labels(s).value_counts()
        rare = counts[counts < MIN_PER_CLASS]
        kept = counts[counts >= MIN_PER_CLASS]
        if len(counts) > MAX_CLASSES:
            problems.append(f"'{target}' has {len(counts):,} classes (limit {MAX_CLASSES}). "
                            "It looks like an identifier, free text or a continuous value.")
        elif len(kept) < 2:
            problems.append(f"Fewer than two classes have at least {MIN_PER_CLASS} rows.")
        elif len(rare):
            share = rare.sum() / counts.sum()
            if share > .1:
                problems.append(f"Rare classes make up {share:.0%} of rows; collect more data or merge them.")
            else:
                warnings.append(f"Classes with fewer than {MIN_PER_CLASS} rows are left out and can never be "
                                f"predicted: {', '.join(map(str, rare.index[:8]))}.")
        if len(kept) >= 2:
            ratio = kept.max() / kept.min()
            if ratio >= 3:
                warnings.append(f"Class imbalance: the largest class is {ratio:.1f}× the smallest. Balanced class "
                                "weights are used; judge the model by macro F1 and per-class recall, not accuracy.")
    if MIN_ROWS <= len(s) < SMALL_ROWS:
        warnings.append(f"Small dataset ({len(s)} rows): scores can change a lot with a different split.")
    return problems, warnings, task


def assess(typed, profile):
    """Dataset-level suitability and ranked target candidates."""
    reasons, targets = [], []
    rows = len(typed.drop_duplicates())
    if rows < MIN_ROWS:
        return {"suitable": False, "targets": [],
                "reasons": [f"Only {rows} distinct rows. At least {MIN_ROWS} are needed to hold out a test set."]}
    usable = [p for p in profile if p["Role"] in ("Numerical measure", "Categorical variable", "Geographic field")]
    if len(usable) < 2 and not (usable and any(p["Role"] == "Date / Time" for p in profile)):
        return {"suitable": False, "targets": [],
                "reasons": ["A model needs a target and at least one other usable column."]}
    for position, p in enumerate(profile):
        if p not in usable or p["Missing %"] > 40:
            continue
        problems, _, task = check_target(typed, p["Column"])
        if problems:
            continue
        score = (2 if p["Target candidate"] else 0) + (1 if position == len(profile) - 1 else 0) \
            + (2 if set(tokens(p["Column"])) & {"target", "label", "outcome", "final", "churn", "attrition"} else 0)
        targets.append({"column": p["Column"], "task": task, "score": score,
                        "why": "Looks like an outcome column." if p["Target candidate"]
                        else "Statistically possible; confirm it is something you want to predict."})
    targets.sort(key=lambda t: -t["score"])
    if targets:
        reasons.append(f"{rows:,} distinct rows and {len(targets)} column(s) that could be predicted.")
        if rows < SMALL_ROWS:
            reasons.append("The dataset is small, so treat any result as exploratory.")
    else:
        reasons.append("No column is usable as a target (too many classes, too few rows per class, "
                       "constant, or mostly missing).")
    return {"suitable": bool(targets), "targets": targets, "reasons": reasons}


# ---------------------------------------------------------------- features and leakage
def _codes(s):
    if is_numeric(s):
        return s.fillna(s.median()).to_numpy(dtype=float)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("int64").to_numpy(dtype=float)
    return pd.factorize(s.astype(object))[0].astype(float)


def _single_column_score(x, y, task):
    X = x.reshape(-1, 1)
    if task == CLASSIFICATION:
        folds = int(min(3, pd.Series(y).value_counts().min()))
        if folds < 2:
            return 0.0
        model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
        cv, scoring = StratifiedKFold(folds, shuffle=True, random_state=SEED), "balanced_accuracy"
    else:
        model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=SEED)
        cv, scoring = KFold(3, shuffle=True, random_state=SEED), "r2"
    return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring=scoring)))


def leakage_reason(typed, feature, target, task):
    """Why a feature looks like it already contains the answer, or None."""
    data = typed[[feature, target]].dropna()
    if len(data) < MIN_ROWS:
        return None
    if len(data) > 5000:
        data = data.sample(5000, random_state=SEED)
    if task == CLASSIFICATION:
        counts = _labels(data[target]).value_counts()
        data = data[_labels(data[target]).isin(counts[counts >= MIN_PER_CLASS].index)]
        if len(data) < MIN_ROWS:
            return None
    f, t = data[feature], data[target]
    if f.astype(str).equals(t.astype(str)):
        return "it is an exact copy of the target"
    y = _labels(t).to_numpy() if task == CLASSIFICATION else t.to_numpy(dtype=float)
    if task == REGRESSION and is_numeric(f) and f.nunique() > 1:
        r = np.corrcoef(f.to_numpy(dtype=float), y)[0, 1]
        if abs(r) >= .98:
            return f"it is almost perfectly correlated with the target (r = {r:.3f})"
    if _single_column_score(_codes(f), y, task) >= (.98 if task == CLASSIFICATION else .97):
        return "it predicts the target almost perfectly on its own"
    # reverse direction: a category that is just a banding of a numeric target
    if task == REGRESSION and not is_numeric(f) and 2 <= f.nunique() <= 20:
        labels = f.astype(str)
        common = labels.isin(labels.value_counts()[lambda c: c >= MIN_PER_CLASS].index).to_numpy()
        if _single_column_score(y[common], labels[common].to_numpy(), CLASSIFICATION) >= .98:
            return "it can be reconstructed from the target (for example a grade or band of it)"
    return None


def feature_plan(typed, profile, target, task):
    """Return (recommended, excluded{column: reason}, warnings)."""
    recommended, excluded, warnings = [], {}, []
    target_tokens = set(tokens(target))
    for p in profile:
        col = p["Column"]
        if col == target:
            continue
        s = typed[col]
        if p["Role"] == "Identifier":
            excluded[col] = "identifier: it labels records and does not generalise"
        elif p["Role"] == "Constant / empty":
            excluded[col] = "constant or empty"
        elif p["Role"] == "Free text / label":
            excluded[col] = "free text with too many distinct values"
        elif p["Missing %"] > 60:
            excluded[col] = f"{p['Missing %']:.0f}% missing"
        elif not is_numeric(s) and not pd.api.types.is_datetime64_any_dtype(s) and s.nunique() > MAX_CATEGORIES:
            excluded[col] = f"more than {MAX_CATEGORIES} categories"
        else:
            reason = leakage_reason(typed, col, target, task)
            if reason:
                excluded[col] = f"possible leakage: {reason}"
            else:
                recommended.append(col)
                if target_tokens and target_tokens <= set(tokens(col)):
                    warnings.append(f"'{col}' has the target's name inside it. Check it is known before the outcome.")
    return recommended, excluded, warnings


# ---------------------------------------------------------------- preprocessing
class Prepare(BaseEstimator, TransformerMixin):
    """Coerce raw inputs to the training types and expand dates into numeric parts."""

    def __init__(self, schema):
        self.schema = schema

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        out = {}
        for col, kind in self.schema.items():
            s = X[col]
            if kind == "numeric":
                out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
            elif kind == "date":
                d = pd.to_datetime(s, errors="coerce")
                out[f"{col}__year"] = d.dt.year.astype("float64")
                out[f"{col}__month"] = d.dt.month.astype("float64")
                out[f"{col}__weekday"] = d.dt.day_of_week.astype("float64")
                out[f"{col}__ordinal"] = (d - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400
            else:
                out[col] = pd.Series([np.nan if pd.isna(v) else str(v) for v in s.to_numpy(dtype=object)],
                                     index=s.index, dtype=object)
        return pd.DataFrame(out, index=X.index)


def build_schema(typed, features):
    schema = {}
    for col in features:
        s = typed[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            schema[col] = "date"
        elif is_numeric(s):
            schema[col] = "numeric"
        else:
            schema[col] = "category"
    return schema


def build_pipeline(schema, model):
    numeric, category = [], []
    for col, kind in schema.items():
        if kind == "numeric":
            numeric.append(col)
        elif kind == "date":
            numeric += [f"{col}__{part}" for part in ("year", "month", "weekday", "ordinal")]
        else:
            category.append(col)
    transforms = []
    if numeric:
        transforms.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler())]), numeric))
    if category:
        transforms.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30,
                                     sparse_output=False))]), category))
    return Pipeline([("prepare", Prepare(schema)), ("columns", ColumnTransformer(transforms)), ("model", model)])


def candidate_models(task, balanced):
    weight = "balanced" if balanced else None
    if task == CLASSIFICATION:
        return {
            "Baseline (most common class)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=3000, class_weight=weight),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, class_weight=weight,
                                                    random_state=SEED),
            "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, class_weight=weight,
                                                    random_state=SEED),
        }
    return {
        "Baseline (predict the average)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=SEED),
    }


# ---------------------------------------------------------------- training
def _split(data, target, task, time_col, group_col, test_size):
    """Return (train, test, cv splitter, groups_for_cv, description)."""
    if time_col:
        data = data.dropna(subset=[time_col]).sort_values(time_col, kind="stable")
        if len(data) < MIN_ROWS:
            raise UnsuitableData("Too few rows have a date for a time-ordered split.")
        cutoff = data[time_col].iloc[int(len(data) * (1 - test_size))]
        train, test = data[data[time_col] < cutoff], data[data[time_col] >= cutoff]
        if len(train) < MIN_ROWS * .7 or len(test) < 5:
            raise UnsuitableData("The dates are too concentrated to split into an earlier and a later period.")
        return (train, test, TimeSeriesSplit(4), None,
                f"Time-ordered: trained on rows before {cutoff:%Y-%m-%d}, tested on that date onwards.")
    if group_col:
        groups = data[group_col].astype(str)
        if groups.nunique() < 10:
            raise UnsuitableData(f"'{group_col}' has fewer than 10 groups, too few for a grouped split.")
        train_i, test_i = next(GroupShuffleSplit(1, test_size=test_size, random_state=SEED).split(data, groups=groups))
        train, test = data.iloc[train_i], data.iloc[test_i]
        return (train, test, GroupKFold(min(5, train[group_col].nunique())), train[group_col].astype(str),
                f"Grouped by '{group_col}': no group appears in both training and test data.")
    stratify = data[target] if task == CLASSIFICATION else None
    if task == CLASSIFICATION:
        classes = data[target].nunique()
        test_size = max(test_size, classes / len(data))
    train, test = train_test_split(data, test_size=test_size, random_state=SEED, stratify=stratify)
    if task == CLASSIFICATION:
        folds = int(max(2, min(5, train[target].value_counts().min())))
        cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    else:
        cv = KFold(5, shuffle=True, random_state=SEED)
    note = "Random " + ("stratified " if task == CLASSIFICATION else "") + \
           f"split: {1 - test_size:.0%} training, {test_size:.0%} test."
    return train, test, cv, None, note


def train(typed, target, features, task=None, time_col=None, group_col=None, test_size=.2, progress=None):
    """Compare models by cross-validation on training rows, then score once on the held-out test rows."""
    problems, warnings, task = check_target(typed, target, task)
    if problems:
        raise UnsuitableData(" ".join(problems))
    features = [f for f in features if f != target and f in typed.columns]
    if not features:
        raise UnsuitableData("Select at least one input feature.")
    if time_col and group_col:
        raise UnsuitableData("Choose either a time-ordered split or a grouped split, not both.")

    data = typed.drop_duplicates()
    removed = len(typed) - len(data)
    if removed:
        warnings.append(f"{removed:,} exact duplicate rows were removed so copies cannot sit in both splits.")
    data = data.dropna(subset=[target]).copy()
    if task == CLASSIFICATION:
        data[target] = _labels(data[target])
        counts = data[target].value_counts()
        data = data[data[target].isin(counts[counts >= MIN_PER_CLASS].index)]
    else:
        data[target] = data[target].astype(float)
    if len(data) > MAX_TRAIN_ROWS:
        warnings.append(f"A random sample of {MAX_TRAIN_ROWS:,} of {len(data):,} rows is used to keep training quick.")
        data = data.sample(MAX_TRAIN_ROWS, random_state=SEED)

    train_df, test_df, cv, groups, split_note = _split(data, target, task, time_col, group_col, test_size)
    y_train, y_test = train_df[target].to_numpy(), test_df[target].to_numpy()
    classes, balanced = [], False
    if task == CLASSIFICATION:
        counts = pd.Series(y_train).value_counts()
        if len(counts) < 2:
            raise UnsuitableData("The training period contains only one class.")
        unseen = sorted(set(y_test) - set(y_train))
        if unseen:
            warnings.append(f"Classes only present in the test period: {', '.join(unseen)}.")
        classes = sorted(set(y_train) | set(y_test))
        balanced = counts.max() / counts.min() >= 3
    schema = build_schema(train_df, features)
    X_train, X_test = train_df[features], test_df[features]
    scoring = "f1_macro" if task == CLASSIFICATION else "neg_root_mean_squared_error"

    fitted, table = {}, []
    models = candidate_models(task, balanced)
    for i, (name, model) in enumerate(models.items()):
        if progress:
            progress(i / len(models), f"Training {name}…")
        pipe = build_pipeline(schema, model)
        scores = cross_val_score(clone(pipe), X_train, y_train, cv=cv, groups=groups, scoring=scoring)
        scores = scores if task == CLASSIFICATION else -scores
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        row = {"Model": name}
        if task == CLASSIFICATION:
            row.update({"CV macro F1": float(np.mean(scores)), "CV spread (±)": float(np.std(scores)),
                        "Accuracy": accuracy_score(y_test, pred),
                        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
                        "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
                        "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
                        "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0)})
        else:
            mse = mean_squared_error(y_test, pred)
            row.update({"CV RMSE": float(np.mean(scores)), "CV spread (±)": float(np.std(scores)),
                        "MAE": mean_absolute_error(y_test, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                        "R²": r2_score(y_test, pred)})
        fitted[name] = pipe
        table.append(row)

    baseline, rest = table[0], table[1:]
    if task == CLASSIFICATION:
        best = max(rest, key=lambda r: r["CV macro F1"])
        beats = (best["CV macro F1"] > baseline["CV macro F1"] + .05
                 and best["F1 (macro)"] > baseline["F1 (macro)"] + .05)
        score = best["F1 (macro)"]
        suspicious = best["F1 (macro)"] >= .995 and best["CV macro F1"] >= .99
        quality = "strong" if score >= .8 else "moderate" if score >= .65 else "weak"
    else:
        best = min(rest, key=lambda r: r["CV RMSE"])
        beats = best["CV RMSE"] < baseline["CV RMSE"] * .95 and best["RMSE"] < baseline["RMSE"] * .95
        score = best["R²"]
        suspicious = score >= .995
        quality = "strong" if score >= .7 else "moderate" if score >= .4 else "weak"
    if not beats:
        quality = "not useful"
        warnings.append("No model is clearly better than the naive baseline. Do not rely on these predictions.")
    if suspicious:
        warnings.append("The score is suspiciously high. Check that no input is calculated from the target "
                        "or recorded after the outcome is known.")
    if len(test_df) < 50:
        warnings.append(f"The test set has only {len(test_df)} rows, so the test scores are imprecise.")

    if progress:
        progress(.9, "Measuring feature importance…")
    best_pipe = fitted[best["Model"]]
    sample = test_df.sample(min(len(test_df), 1000), random_state=SEED)
    importance = permutation_importance(best_pipe, sample[features], sample[target].to_numpy(),
                                        scoring=scoring, n_repeats=8, random_state=SEED)
    importance = pd.DataFrame({"Feature": features, "Importance": importance.importances_mean,
                               "Spread (±)": importance.importances_std}).sort_values("Importance", ascending=False)

    result = {"task": task, "target": target, "features": features, "schema": schema, "table": pd.DataFrame(table),
              "best": best["Model"], "pipelines": fitted, "quality": quality, "warnings": warnings,
              "split": split_note, "train_rows": len(train_df), "test_rows": len(test_df),
              "importance": importance.reset_index(drop=True), "classes": classes,
              "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
              "inputs": _input_summary(train_df, schema)}
    pred = best_pipe.predict(X_test)
    if task == CLASSIFICATION:
        result["confusion"] = pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                                           index=classes, columns=classes)
        report = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
        result["per_class"] = pd.DataFrame([{"Class": c, "Precision": report[c]["precision"],
                                             "Recall": report[c]["recall"], "F1": report[c]["f1-score"],
                                             "Test rows": int(report[c]["support"])} for c in classes])
    else:
        result["test_predictions"] = pd.DataFrame({"Actual": y_test, "Predicted": pred})
    result["explanation"] = explain(result)
    return result


def _input_summary(train_df, schema):
    """Defaults and ranges for the prediction form, taken from training rows."""
    info = {}
    for col, kind in schema.items():
        s = train_df[col].dropna()
        if kind == "numeric":
            info[col] = {"kind": kind, "default": float(s.median()) if len(s) else 0.0,
                         "min": float(s.min()) if len(s) else 0.0, "max": float(s.max()) if len(s) else 0.0,
                         "integer": bool(len(s) and np.all(np.mod(s.to_numpy(dtype=float), 1) == 0))}
        elif kind == "date":
            info[col] = {"kind": kind, "default": s.median() if len(s) else pd.Timestamp("2000-01-01"),
                         "min": s.min() if len(s) else None, "max": s.max() if len(s) else None}
        else:
            values = s.astype(str)
            info[col] = {"kind": kind, "options": sorted(values.unique()),
                         "default": values.mode().iloc[0] if len(values) else None}
    return info


def explain(result):
    """Plain-language summary of performance."""
    table = result["table"].set_index("Model")
    best, base = table.loc[result["best"]], table.iloc[0]
    if result["task"] == CLASSIFICATION:
        text = (f"{result['best']} had the best cross-validated macro F1. On {result['test_rows']} unseen rows it "
                f"was right {best['Accuracy']:.0%} of the time (always guessing the commonest class: "
                f"{base['Accuracy']:.0%}), with macro F1 {best['F1 (macro)']:.2f} "
                f"(baseline {base['F1 (macro)']:.2f}).")
    else:
        text = (f"{result['best']} had the lowest cross-validated error. On {result['test_rows']} unseen rows its "
                f"typical absolute error was {best['MAE']:,.3g} (predicting the average: {base['MAE']:,.3g}) "
                f"and R² was {best['R²']:.2f}.")
    top = [r.Feature for r in result["importance"].itertuples() if r.Importance > 0][:3]
    if top and result["quality"] != "not useful":
        text += f" The model relies most on: {', '.join(top)}. This shows what it uses, not what causes the outcome."
    return text + f" Overall assessment: {result['quality']}."


# ---------------------------------------------------------------- prediction and export
def predict(result, values, model_name=None):
    pipe = result["pipelines"][model_name or result["best"]]
    row = pd.DataFrame([{col: values.get(col) for col in result["features"]}])
    out = {"prediction": pipe.predict(row)[0], "warnings": [], "probabilities": None}
    if result["task"] == CLASSIFICATION and hasattr(pipe, "predict_proba"):
        out["probabilities"] = pd.DataFrame({"Class": pipe.classes_, "Model score": pipe.predict_proba(row)[0]}) \
            .sort_values("Model score", ascending=False)
    for col, info in result["inputs"].items():
        value = values.get(col)
        if value is None or pd.isna(value):
            out["warnings"].append(f"'{col}' was left empty and is filled with a training default.")
        elif info["kind"] == "numeric" and not info["min"] <= float(value) <= info["max"]:
            out["warnings"].append(f"'{col}' is outside the training range ({info['min']:g} to {info['max']:g}); "
                                   "the model is extrapolating.")
        elif info["kind"] == "date" and info["min"] is not None and not info["min"] <= pd.Timestamp(value) <= info["max"]:
            out["warnings"].append(f"'{col}' is outside the training period; the model is extrapolating.")
    return out


def model_bytes(result, model_name=None):
    name = model_name or result["best"]
    buffer = io.BytesIO()
    joblib.dump({"pipeline": result["pipelines"][name], "model_name": name, "task": result["task"],
                 "target": result["target"], "features": result["features"], "schema": result["schema"],
                 "trained_at": result["trained_at"],
                 "metrics": result["table"].set_index("Model").loc[name].to_dict(),
                 "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                              "pandas": pd.__version__}}, buffer)
    return buffer.getvalue()


def evaluation_text(result):
    lines = ["DATAPILOT - MODEL EVALUATION", "=" * 60, f"Trained: {result['trained_at']}",
             f"Target: {result['target']} ({result['task']})", f"Split: {result['split']}",
             f"Training rows: {result['train_rows']:,}; test rows: {result['test_rows']:,}",
             f"Inputs: {', '.join(result['features'])}", "", result["explanation"], "", "MODEL COMPARISON",
             result["table"].round(4).to_string(index=False), ""]
    if result["task"] == CLASSIFICATION:
        lines += [f"CONFUSION MATRIX - {result['best']} (rows = actual, columns = predicted)",
                  result["confusion"].to_string(), "", "PER CLASS",
                  result["per_class"].round(4).to_string(index=False), ""]
    lines += ["PERMUTATION IMPORTANCE (test data)", result["importance"].round(4).to_string(index=False), "",
              "WARNINGS"] + [f"- {w}" for w in result["warnings"] or ["None"]]
    lines += ["", "LIMITATIONS",
              "- Scores describe this dataset only; new data may differ.",
              "- Feature importance and correlation are not evidence of causation.",
              "- Correlated inputs share importance, so each can look less important than it is."]
    return "\n".join(lines)
