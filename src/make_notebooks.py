from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def save(name, cells):
    nb = nbf.v4.new_notebook(cells=cells)
    NotebookClient(nb, timeout=150, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / name)
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("name") == "stdout":
                print(o["text"])


SETUP = """import sys; sys.path.insert(0, "../src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from features import *
df = pd.read_csv("../data/processed/students.csv")
df["outcome"] = df.at_risk.map({0: "On track", 1: "At risk"})"""

eda = [
    md("""# 1. Data, preprocessing and exploratory analysis
**Problem:** identify on day 60 which students are likely to fail or withdraw, so advisors can help early.

**Source:** Open University Learning Analytics Dataset (OULAD), Kuzilek, Hlosta & Zdrahal (2017), CC BY 4.0.

| Task | Target | Known at prediction time |
|---|---|---|
| Classification | `at_risk` = final result Fail or Withdrawn | demographics, registration, clicks and assessments up to day 60 |
| Regression | `future_avg_score` = mean score of tutor/computer assessments due after day 60 | same |
| Clustering | none (study behaviour only) | same |"""),
    code(SETUP),
    md("## Data audit (raw files)"),
    code("""raw = pd.read_csv("../../studentInfo.csv", na_values="?")
print("Raw shape:", raw.shape, "| duplicate rows:", raw.duplicated().sum(),
      "| duplicate keys:", raw.duplicated(["code_module", "code_presentation", "id_student"]).sum())
print("Missing values:", raw.isna().sum()[lambda x: x > 0].to_dict())
print("imd_band labels:", sorted(raw.imd_band.dropna().unique()), "  <- '10-20' lacks the % sign (inconsistent entry)")
s = pd.read_csv("../../studentAssessment.csv", na_values="?")
print("Assessment scores missing:", s.score.isna().sum(), "| outside 0-100:", ((s.score < 0) | (s.score > 100)).sum())
print(pd.read_csv("../results/dataset_log.csv"))
print("Processed shape:", df.shape)"""),
    md("""Missing `imd_band`: address not matched to a deprivation band (likely cause). Missing early scores: nothing submitted by day 60, so it is informative. Missing future score: the student submitted nothing later, so those rows are excluded from regression only."""),
    code("""miss = df[INPUTS].isna().mean().mul(100)[lambda x: x > 0].sort_values()
miss.plot.barh(title="Missing values before imputation"); plt.xlabel("% of rows"); plt.tight_layout(); plt.show()"""),
    md("## Before and after preprocessing"),
    code("""prep = preprocessor(outliers="iqr", scaler="none").fit(df[INPUTS])
after = prep.transform(df[INPUTS])
j = (NUMERIC + ENGINEERED).index("total_clicks")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(df.total_clicks, bins=50); ax[0].set_title("total_clicks: before")
ax[1].hist(after[:, j], bins=50); ax[1].set_title("after IQR capping (no rows removed)")
for a in ax: a.set_xlabel("clicks"); a.set_ylabel("students")
plt.tight_layout(); plt.show()
q1, q3 = df.total_clicks.quantile([.25, .75]); z = (df.total_clicks - df.total_clicks.mean()) / df.total_clicks.std()
print("IQR outliers:", (df.total_clicks > q3 + 1.5 * (q3 - q1)).sum(), "| |z|>3 outliers:", (z.abs() > 3).sum())
print("Missing before:", int(df[INPUTS].isna().sum().sum()), "| after:", int(np.isnan(after).sum()))
print("Class balance:", df.outcome.value_counts(normalize=True).round(3).to_dict())"""),
    md("## Ten analytical questions"),
    md("### Q1. How is engagement distributed? (histogram)"),
    code("""plt.hist(df.total_clicks.clip(upper=2500), bins=60); plt.title("Clicks up to day 60"); plt.xlabel("clicks (capped at 2500)"); plt.ylabel("students"); plt.show()
print("Median", df.total_clicks.median(), "mean", round(df.total_clicks.mean()))"""),
    md("### Q2. Do at-risk students click less? (box)"),
    code("""df.boxplot("total_clicks", by="outcome", showfliers=False); plt.suptitle(""); plt.title("Clicks by outcome"); plt.ylabel("clicks"); plt.show()
print(df.groupby("outcome").total_clicks.median())"""),
    md("### Q3. What share of students is at risk? (pie)"),
    code("""df.final_result.value_counts().plot.pie(autopct="%1.1f%%", title="Final result (students still enrolled at day 60)"); plt.ylabel(""); plt.show()
print(df.final_result.value_counts(normalize=True).round(3))"""),
    md("### Q4. Does submitting early work matter? (bar)"),
    code("""r = df.assign(rate=pd.cut(df.early_submitted / df.early_due, [-.01, 0, .5, .99, 1], labels=["none", "up to half", "most", "all"])).groupby("rate", observed=True).at_risk.mean()
r.plot.bar(title="At-risk rate by share of early assessments submitted", rot=0); plt.ylabel("at-risk rate"); plt.xlabel("submitted"); plt.show(); print(r.round(3))"""),
    md("### Q5. When do students study? (line)"),
    code("""v = pd.concat([c[c.date <= CUTOFF].groupby("date").sum_click.sum() for c in pd.read_csv("../../studentVle.csv", usecols=["date", "sum_click"], chunksize=1_000_000)]).groupby(level=0).sum()
v.plot(title="Total clicks per course day"); plt.xlabel("day relative to course start"); plt.ylabel("clicks"); plt.show()
print("Peak day", v.idxmax())"""),
    md("### Q6. How does cumulative activity build up? (area)"),
    code("""v.cumsum().plot.area(title="Cumulative clicks up to day 60", alpha=.6); plt.xlabel("course day"); plt.ylabel("clicks"); plt.show()
print("Share of clicks before day 0:", round(v[v.index < 0].sum() / v.sum(), 3))"""),
    md("### Q7. Do early scores relate to later scores? (scatter)"),
    code("""d = df.dropna(subset=["early_avg_score", "future_avg_score"])
p = d.sample(3000, random_state=42)
plt.scatter(p.early_avg_score, p.future_avg_score, s=6, alpha=.3); plt.title("Early vs later average score"); plt.xlabel("early score"); plt.ylabel("later score"); plt.show()
print("Correlation:", round(d.early_avg_score.corr(d.future_avg_score), 3))"""),
    md("### Q8. How do education level, engagement and risk combine? (bubble)"),
    code("""g = df.groupby("highest_education").agg(clicks=("total_clicks", "median"), risk=("at_risk", "mean"), n=("at_risk", "size"))
plt.figure(figsize=(8, 4)); plt.scatter(g.clicks, g.risk, s=g.n / 15, alpha=.5)
for name, r in g.iterrows(): plt.annotate(name, (r.clicks, r.risk), fontsize=8)
plt.title("Bubble size = number of students"); plt.xlabel("median clicks"); plt.ylabel("at-risk rate"); plt.margins(.2); plt.tight_layout(); plt.show(); print(g.round(3))"""),
    md("### Q9. Does deprivation band relate to risk?"),
    code("""r = df.assign(band=df.imd_band.replace("10-20", "10-20%")).groupby("band").at_risk.mean()
r.plot.bar(title="At-risk rate by deprivation band (0-10% = most deprived)"); plt.ylabel("at-risk rate"); plt.show(); print(r.round(3))"""),
    md("### Q10. Do repeated attempts raise risk, and which courses are hardest?"),
    code("""a = df.groupby(df.num_of_prev_attempts.clip(upper=3)).at_risk.mean(); m = df.groupby("code_module").at_risk.mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5)); a.plot.bar(ax=ax[0], title="Previous attempts (3 = 3+)", ylabel="at-risk rate"); m.plot.bar(ax=ax[1], title="Course module", ylabel="at-risk rate"); plt.tight_layout(); plt.show()
print(a.round(3)); print(m.round(3))"""),
    md("## Correlation"),
    code("""cols = ["total_clicks", "active_days", "distinct_materials", "early_submitted", "early_avg_score", "studied_credits", "future_avg_score", "at_risk"]
c = df[cols].corr(); plt.figure(figsize=(7, 6)); plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(cols)), cols, rotation=90); plt.yticks(range(len(cols)), cols); plt.title("Correlation matrix"); plt.tight_layout(); plt.show()
print(c[["at_risk", "future_avg_score"]].round(2))"""),
    md("""## Five actionable insights
1. **No early submission is the clearest alarm:** 98% of those who submitted none of the early assessments ended at risk, against 32% of those who submitted all. Contact them first.
2. **Low engagement:** at-risk students had a median of 234 clicks by day 60, on-track students 490.
3. **Repeaters need support:** the at-risk rate rises from 39% on a first attempt to 57% on a second.
4. **Deprivation gap:** 54% at risk in the most deprived band against 32% in the least deprived. This is a support signal, not a reason to label a student.
5. **Early marks carry information:** early and later average scores have correlation 0.58.

These are associations, not proof of cause."""),
]
import sys
if "models" not in sys.argv:
    save("01_data_and_eda.ipynb", eda)

models = [
    md("""# 2. Modelling, experiments and clustering
Training code: `src/train.py`, `src/ada_study.py`, `src/clustering.py`. This notebook shows their results and checks one model live.

**Protocol:** 20% of students held out as test set (split by student, so nobody is in both sides), 5-fold GroupKFold on the rest, models selected on cross-validation only, seed 42."""),
    code(SETUP + """
import json, joblib
from IPython.display import display, Image"""),
    md("## E01-E05 and encoding comparison (simple model, one factor at a time)"),
    code("""e = pd.read_csv("../results/experiments_preprocessing.csv")
for task, cols in [("classification", ["f1", "roc_auc"]), ("regression", ["rmse", "r2"])]:
    print(task); display(e[e.task == task][["experiment", "variant"] + cols + ["fit_seconds"]].round(4))"""),
    md("## E06 tuning and E07 tree vs AdaBoost"),
    code("""m = pd.read_csv("../results/model_comparison.csv")
for task in ["classification", "regression"]:
    display(m[m.task == task].dropna(axis=1, how="all").round(3))"""),
    md("### AdaBoost: number of estimators and learning rate"),
    code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for a, task, name in [(ax[0], "classification", "CV F1"), (ax[1], "regression", "CV RMSE")]:
    pd.read_csv(f"../results/ada_study_{task}.csv").pivot(index="n_estimators", columns="learning_rate", values="cv_score").plot(ax=a, marker="o", title=name)
plt.tight_layout(); plt.show()"""),
    md("## Decision tree: depth and overfitting"),
    code("""from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import f1_score
dev_i, test_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=df.id_student))
dev = df.iloc[dev_i]
tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.25, random_state=1).split(dev, groups=dev.id_student))
tr, va = dev.iloc[tr_i], dev.iloc[va_i]
p = preprocessor().fit(tr[INPUTS]); A, B = p.transform(tr[INPUTS]), p.transform(va[INPUTS])
rows = []
for depth in [2, 4, 6, 8, 12, 20, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(A, tr.at_risk)
    rows.append((str(depth), f1_score(tr.at_risk, t.predict(A)), f1_score(va.at_risk, t.predict(B))))
r = pd.DataFrame(rows, columns=["max_depth", "train_F1", "validation_F1"]); print(r.round(3))
r.plot(x="max_depth", marker="o", title="Overfitting as depth grows"); plt.show()"""),
    code("""tree = joblib.load("../models/classification_Decision_Tree.joblib")
encoder = tree.named_steps["prep"].named_steps["columns"].named_transformers_["cat"].named_steps["encode"]
names = NUMERIC + ENGINEERED + list(encoder.get_feature_names_out(CATEGORICAL))
plt.figure(figsize=(16, 7)); plot_tree(tree.named_steps["model"], max_depth=3, feature_names=names, class_names=["On track", "At risk"], filled=True, fontsize=8); plt.show()"""),
    md("""## Logistic and linear regression
Logistic regression models P(at risk) = 1 / (1 + exp(-(b0 + b.x))) and is fitted by minimising log-loss with an L2 penalty.
Linear regression chooses coefficients that minimise the sum of squared errors."""),
    code("""from sklearn.metrics import ConfusionMatrixDisplay
p = pd.read_csv("../results/classification_test_probabilities.csv")
thr = json.load(open("../models/meta.json"))["threshold"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(p.probability, bins=40); ax[0].set_title("Predicted probabilities")
ConfusionMatrixDisplay.from_predictions(p.actual, p.probability >= thr, ax=ax[1]); ax[1].set_title(f"Threshold {thr}")
for name, g in pd.read_csv("../results/roc_curves.csv").groupby("model"): ax[2].plot(g.fpr, g.tpr, label=name)
ax[2].plot([0, 1], [0, 1], "k--"); ax[2].legend(); ax[2].set_title("ROC"); plt.tight_layout(); plt.show()"""),
    code("""p = pd.read_csv("../results/linear_test_predictions.csv"); res = p.actual - p.predicted
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(p.actual, p.predicted, s=4, alpha=.3); ax[0].set_title("Predicted vs actual")
ax[1].scatter(p.predicted, res, s=4, alpha=.3); ax[1].axhline(0, color="k"); ax[1].set_title("Residuals vs predicted")
ax[2].hist(res, bins=50); ax[2].set_title("Residual distribution"); plt.tight_layout(); plt.show()
print("Mean residual", round(res.mean(), 2), "| worst error", round(res.abs().max(), 1))"""),
    md("## Clustering (E08, E09)"),
    code("""k = pd.read_csv("../results/kmeans_k_selection.csv"); display(k.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5)); ax[0].plot(k.k, k.inertia, marker="o"); ax[0].set_title("Elbow"); ax[1].plot(k.k, k.silhouette, marker="o"); ax[1].set_title("Silhouette"); plt.show()"""),
    code("""display(pd.read_csv("../results/E08_initialization_runs.csv").groupby("init")[["inertia", "iterations", "seconds"]].agg(["mean", "std"]).round(3))
display(pd.read_csv("../results/E09_clustering_comparison.csv").round(3))
display(Image("../results/dendrogram.png"))
display(pd.read_csv("../results/cluster_profiles.csv").round(2))"""),
    md("## Saved model check"),
    code("""best = json.load(open("../models/meta.json"))["tasks"]["classification"]["best"]
model = joblib.load(f"../models/classification_{best.replace(' ', '_')}.joblib")
test = df.iloc[test_i]; print(best, "test F1 =", round(f1_score(test.at_risk, model.predict(test[INPUTS])), 3))"""),
]
save("02_models_and_experiments.ipynb", models)
