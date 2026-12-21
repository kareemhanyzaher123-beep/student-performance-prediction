"""Feature selection experiment: all features vs the K best (5-fold CV, development data only)."""
from pathlib import Path
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from features import INPUTS, preprocessor

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/students.csv")
dev = df.iloc[next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=df.id_student))[0]]
rows = []
for task, target, score, model, scoring in [
        ("classification", "at_risk", f_classif, LogisticRegression(max_iter=3000),
         {"f1": "f1", "roc_auc": "roc_auc"}),
        ("regression", "future_avg_score", f_regression, LinearRegression(),
         {"rmse": "neg_root_mean_squared_error", "r2": "r2"})]:
    d = dev.dropna(subset=[target])
    for k in ["all", 40, 20, 10]:
        pipe = Pipeline([("prep", preprocessor()), ("select", SelectKBest(score, k=k)), ("model", model)])
        r = cross_validate(pipe, d[INPUTS], d[target], groups=d.id_student, cv=GroupKFold(5), scoring=scoring, n_jobs=4)
        row = {"experiment": "E04b Feature selection", "variant": f"best {k}", "task": task,
               "fit_seconds": r["fit_time"].mean()}
        for m in scoring:
            row[m], row[m + "_std"] = abs(r["test_" + m].mean()), r["test_" + m].std()
        rows.append(row)
out = ROOT / "results/experiments_preprocessing.csv"
old = pd.read_csv(out)
pd.concat([old[old.experiment != "E04b Feature selection"], pd.DataFrame(rows)]).to_csv(out, index=False)
print(pd.DataFrame(rows)[["variant", "task"] + [c for c in ["f1", "roc_auc", "rmse", "r2"]]].round(4).to_string())
