"""Train, compare and save the regression and classification models."""
import json
import pickle
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from features import INPUTS, preprocessor

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RES, MODELS = ROOT / "results", ROOT / "models"
CV = GroupKFold(5)

df = pd.read_csv(ROOT / "data/processed/students.csv")
# The same students are held out for every supervised task.
dev_i, test_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df.id_student))
dev, test = df.iloc[dev_i], df.iloc[test_i]
dev_r, test_r = dev.dropna(subset=["future_avg_score"]), test.dropna(subset=["future_avg_score"])
TASKS = {
    "classification": (dev, test, "at_risk", {"f1": "f1", "roc_auc": "roc_auc"}, LogisticRegression(max_iter=3000)),
    "regression": (dev_r, test_r, "future_avg_score",
                   {"rmse": "neg_root_mean_squared_error", "r2": "r2"}, LinearRegression()),
}

# ---------- controlled experiments (5-fold CV on development data only) ----------
EXPERIMENTS = {
    "E01 Missing values": {"median": {}, "mean": {"impute": "mean"}, "median + indicator": {"indicator": True}},
    "E02 Outliers": {"keep all values": {}, "IQR capping": {"outliers": "iqr"}, "Z-score capping": {"outliers": "zscore"}},
    "E03 Scaling": {"none": {"scaler": "none"}, "standardization": {}, "min-max": {"scaler": "minmax"}},
    "E04 Features": {"original": {"engineered": False}, "engineered": {}},
    "E05 PCA": {"without PCA": {}, "PCA 95% variance": {"pca": 0.95}},
    "Extra Encoding": {"one-hot": {}, "ordinal": {"encoding": "ordinal"}},
}
rows = []
done_exp = (RES / "experiments_preprocessing.csv").exists()
for task, (d, _, target, scoring, model) in ({} if done_exp else TASKS).items():
    for exp, variants in EXPERIMENTS.items():
        for name, kw in variants.items():
            pipe = Pipeline([("prep", preprocessor(**kw)), ("model", model)])
            r = cross_validate(pipe, d[INPUTS], d[target], groups=d.id_student, cv=CV, scoring=scoring, n_jobs=4)
            row = {"experiment": exp, "variant": name, "task": task}
            for m in scoring:
                row[m] = abs(r["test_" + m].mean()) if m == "rmse" else r["test_" + m].mean()
                row[m + "_std"] = r["test_" + m].std()
            row["fit_seconds"] = r["fit_time"].mean()
            rows.append(row)
    print("experiments done:", task, flush=True)
if not done_exp:
    pd.DataFrame(rows).to_csv(RES / "experiments_preprocessing.csv", index=False)

# ---------- models: default vs tuned (E06), tree vs AdaBoost (E07) ----------
stump = lambda cls: cls(max_depth=3, random_state=SEED)
SPECS = {
    "classification": {
        "Logistic Regression": (LogisticRegression(max_iter=3000),
                                {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [1, 20, 50],
                           "model__ccp_alpha": [0.0, 0.0005]}),
        "AdaBoost": (AdaBoostClassifier(estimator=stump(DecisionTreeClassifier), random_state=SEED),
                     {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.05, 0.3, 1.0]}),
    },
    "regression": {
        "Linear Regression": (LinearRegression(), {"model__fit_intercept": [True]}),
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                          {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [1, 20, 50],
                           "model__ccp_alpha": [0.0, 0.05]}),
        "AdaBoost": (AdaBoostRegressor(estimator=stump(DecisionTreeRegressor), random_state=SEED),
                     {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.05, 0.3, 1.0]}),
    },
}


# AdaBoost grid is searched in ada_study.py; here we refit its best cross-validated setting.
for task in SPECS:
    st = pd.read_csv(RES / f"ada_study_{task}.csv")
    best_row = st.loc[st.cv_score.idxmax() if task == "classification" else st.cv_score.idxmin()]
    SPECS[task]["AdaBoost"] = (SPECS[task]["AdaBoost"][0], {"model__n_estimators": [int(best_row.n_estimators)],
                                                          "model__learning_rate": [float(best_row.learning_rate)]})


def evaluate(task, model, X, y):
    start = time.perf_counter()
    pred = model.predict(X)
    seconds = time.perf_counter() - start
    if task == "regression":
        mse = mean_squared_error(y, pred)
        m = {"MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": mse ** 0.5, "R2": r2_score(y, pred)}
    else:
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        m = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
             "recall": recall_score(y, pred), "specificity": tn / (tn + fp), "F1": f1_score(y, pred),
             "ROC_AUC": roc_auc_score(y, model.predict_proba(X)[:, 1])}
    return m, seconds


summary, meta = [], {"tasks": {}}
for task, (d, t, target, scoring, _) in TASKS.items():
    main = "f1" if task == "classification" else "rmse"
    scores, best_params = {}, {}
    for name, (estimator, grid) in SPECS[task].items():
        cache = RES / f".cache2_{task}_{name.replace(' ', '_')}.pkl"
        if cache.exists():
            row, best_score, metrics, params = pickle.loads(cache.read_bytes())
        else:
            base = Pipeline([("prep", preprocessor()), ("model", estimator)])
            default = cross_validate(base, d[INPUTS], d[target], groups=d.id_student, cv=CV, scoring=scoring, n_jobs=4)
            search = GridSearchCV(base, grid, cv=CV, scoring=scoring, refit=main, n_jobs=4)
            search.fit(d[INPUTS], d[target], groups=d.id_student)
            cv = pd.DataFrame(search.cv_results_)
            cv[[c for c in cv if c.startswith(("param_", "mean_test", "mean_fit"))]].to_csv(
                RES / f"tuning_{task}_{name.replace(' ', '_')}.csv", index=False)
            best = search.best_estimator_
            fit_start = time.perf_counter(); best.fit(d[INPUTS], d[target]); fit_s = time.perf_counter() - fit_start
            metrics, infer_s = evaluate(task, best, t[INPUTS], t[target])
            train_metrics, _ = evaluate(task, best, d[INPUTS], d[target])
            file = f"{task}_{name.replace(' ', '_')}.joblib"
            joblib.dump(best, MODELS / file, compress=3)
            row = {"task": task, "model": name, "cv_default": abs(default["test_" + main].mean()),
                   "cv_tuned": abs(search.best_score_), "cv_metric": main,
                   "train_" + ("F1" if main == "f1" else "RMSE"): train_metrics["F1" if main == "f1" else "RMSE"]}
            row.update({"test_" + k: v for k, v in metrics.items()})
            row.update({"fit_seconds": fit_s, "inference_seconds": infer_s,
                        "size_kb": (MODELS / file).stat().st_size / 1024,
                        "best_params": json.dumps({k[7:]: v for k, v in search.best_params_.items()})})
            best_score, params = search.best_score_, search.best_params_
            cache.write_bytes(pickle.dumps((row, best_score, metrics, params)))
        summary.append(row)
        scores[name] = best_score
        print(task, name, {k: round(v, 3) for k, v in metrics.items()}, params, flush=True)

    # automatic model selection: chosen on cross-validation, never on the test set
    chosen = max(scores, key=scores.get)
    best = joblib.load(MODELS / f"{task}_{chosen.replace(' ', '_')}.joblib")
    meta["tasks"][task] = {"best": chosen, "models": list(SPECS[task])}
    imp = permutation_importance(best, t[INPUTS], t[target], n_repeats=5, random_state=SEED,
                                 scoring=scoring[main], n_jobs=4)
    pd.DataFrame({"feature": INPUTS, "importance": imp.importances_mean}).sort_values(
        "importance", ascending=False).to_csv(RES / f"importance_{task}.csv", index=False)
    if task == "regression":
        pd.DataFrame({"actual": t[target], "predicted": best.predict(t[INPUTS])}).to_csv(
            RES / "regression_test_predictions.csv", index=False)
        linear = joblib.load(MODELS / "regression_Linear_Regression.joblib")
        pd.DataFrame({"actual": t[target], "predicted": linear.predict(t[INPUTS])}).to_csv(
            RES / "linear_test_predictions.csv", index=False)
    else:
        oof = cross_val_predict(best, d[INPUTS], d[target], groups=d.id_student, cv=CV,
                                method="predict_proba", n_jobs=4)[:, 1]
        grid = np.arange(0.2, 0.81, 0.02)
        meta["threshold"] = float(round(grid[np.argmax([f1_score(d[target], oof >= g) for g in grid])], 2))
        curves = []
        for name in SPECS[task]:
            m = joblib.load(MODELS / f"{task}_{name.replace(' ', '_')}.joblib")
            p = m.predict_proba(t[INPUTS])[:, 1]
            fpr, tpr, _ = roc_curve(t[target], p)
            curves.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))
            if name == chosen:
                pd.DataFrame({"actual": t[target], "probability": p}).to_csv(
                    RES / "classification_test_probabilities.csv", index=False)
        pd.concat(curves).to_csv(RES / "roc_curves.csv", index=False)

pd.DataFrame(summary).to_csv(RES / "model_comparison.csv", index=False)
meta["split"] = {"development_rows": len(dev), "test_rows": len(test),
                 "regression_development_rows": len(dev_r), "regression_test_rows": len(test_r), "seed": SEED}
(MODELS / "meta.json").write_text(json.dumps(meta, indent=2))
test[INPUTS].head(200).to_csv(ROOT / "sample_inputs/sample_batch.csv", index=False)
print(meta)
