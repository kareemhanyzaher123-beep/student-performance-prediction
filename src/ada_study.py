"""AdaBoost: effect of number of estimators and learning rate (5-fold CV). Resumable."""
import sys
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from features import INPUTS, preprocessor
import train_config as cfg

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/students.csv")
dev_i, _ = next(GroupShuffleSplit(1, test_size=0.2, random_state=cfg.SEED).split(df, groups=df.id_student))
dev = df.iloc[dev_i]
start, budget = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 10**9
for task, target, scoring in [("classification", "at_risk", "f1"),
                              ("regression", "future_avg_score", "neg_root_mean_squared_error")]:
    d = dev.dropna(subset=[target])
    out = ROOT / f"results/ada_study_{task}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["n_estimators"], r["learning_rate"]) for r in rows}
    for n in [50, 100, 200]:
        for lr in [0.05, 0.3, 1.0]:
            if (n, lr) in done or time.time() - start > budget:
                continue
            model = cfg.adaboost(task).set_params(n_estimators=n, learning_rate=lr)
            r = cross_validate(Pipeline([("prep", preprocessor()), ("model", model)]), d[INPUTS], d[target],
                               groups=d.id_student, cv=GroupKFold(5), scoring=scoring, n_jobs=4)
            rows.append({"n_estimators": n, "learning_rate": lr, "cv_score": abs(r["test_score"].mean()),
                         "fit_seconds": r["fit_time"].mean()})
            pd.DataFrame(rows).to_csv(out, index=False)
            print(task, rows[-1], flush=True)
