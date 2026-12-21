import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import clustering  # noqa: F401  (needed to load the saved clustering pipeline)
from features import CATEGORICAL, INPUTS, NUMERIC
from validate import validate

st.set_page_config(page_title="Student Performance Prediction", layout="wide")


@st.cache_data
def table(name):
    return pd.read_csv(ROOT / name)


@st.cache_resource
def load_models():
    meta = json.loads((ROOT / "models/meta.json").read_text())
    models = {t: {n: joblib.load(ROOT / f"models/{t}_{n.replace(' ', '_')}.joblib") for n in info["models"]}
              for t, info in meta["tasks"].items()}
    return meta, models, joblib.load(ROOT / "models/clustering_kmeans.joblib")


data = table("data/processed/students.csv")
meta, models, cluster_bundle = load_models()

st.sidebar.title("Student Performance")
page = st.sidebar.radio("Page", ["Overview", "Data exploration", "Predict one student", "Batch prediction (CSV)",
                                 "Model comparison", "Decision threshold", "Clusters"])
chosen = {}
for task, label in [("classification", "Classification model"), ("regression", "Regression model")]:
    names = meta["tasks"][task]["models"]
    best = meta["tasks"][task]["best"]
    chosen[task] = st.sidebar.selectbox(label, names, index=names.index(best), help=f"Auto-selected by CV: {best}")
threshold = st.sidebar.slider("At-risk threshold", 0.05, 0.95, float(meta["threshold"]), 0.01)


def predict(X):
    out = X.copy()
    prob = models["classification"][chosen["classification"]].predict_proba(X)[:, 1]
    out.insert(0, "cluster", cluster_bundle["model"].predict(cluster_bundle["prep"].transform(X[cluster_bundle["features"]])))
    out.insert(0, "predicted_future_score",
               np.clip(models["regression"][chosen["regression"]].predict(X), 0, 100).round(1))
    out.insert(0, "label", np.where(prob >= threshold, "At risk", "On track"))
    out.insert(0, "risk_probability", prob.round(3))
    return out


def explain(row):
    """Local explanation: replace one input with the typical value and measure the change in risk."""
    model = models["classification"][chosen["classification"]]
    base = model.predict_proba(row)[0, 1]
    changed = pd.concat([row] * len(INPUTS), ignore_index=True)
    for i, c in enumerate(INPUTS):
        changed.loc[i, c] = data[c].median() if c in NUMERIC else data[c].mode()[0]
    effect = base - model.predict_proba(changed)[:, 1]
    res = pd.DataFrame({"feature": INPUTS, "effect_on_risk": effect})
    return res.reindex(res.effect_on_risk.abs().sort_values(ascending=False).index).head(8)


if page == "Overview":
    st.title("Student Performance Prediction")
    st.write("Early warning system: using only what is known on **day 60** of a course, it predicts "
             "who is at risk of failing or withdrawing, the average score on later assessments, "
             "and the student's study-behaviour group.")
    st.write("Intended users: tutors and academic advisors. It supports their decision, it does not replace it.")
    a, b, c = st.columns(3)
    a.metric("Student enrolments", f"{len(data):,}")
    b.metric("Input features", len(INPUTS))
    c.metric("At-risk rate", f"{data.at_risk.mean():.1%}")
    st.caption("Data: Open University Learning Analytics Dataset (OULAD), CC BY 4.0.")
    st.subheader("Limitations")
    st.write("One UK distance-learning university, 2013-2014. Gender, disability and deprivation band are "
             "inputs, so fairness must be checked before any real use. Low activity is not proof of low ability.")

elif page == "Data exploration":
    st.title("Data exploration")
    st.dataframe(data.head(50))
    st.dataframe(data[NUMERIC].describe().T)
    col = st.selectbox("Distribution of", NUMERIC, index=NUMERIC.index("total_clicks"))
    st.plotly_chart(px.histogram(data, x=col, color=data.at_risk.map({0: "On track", 1: "At risk"}), nbins=50,
                                 labels={"color": "Outcome"}, title=f"{col} by outcome"))
    cat = st.selectbox("At-risk rate by", CATEGORICAL, index=CATEGORICAL.index("highest_education"))
    rate = data.groupby(cat, as_index=False).at_risk.mean()
    st.plotly_chart(px.bar(rate, x=cat, y="at_risk", title=f"At-risk rate by {cat}", labels={"at_risk": "At-risk rate"}))

elif page == "Predict one student":
    st.title("Predict one student")
    values = {}
    with st.form("one"):
        cols = st.columns(3)
        for i, c in enumerate(CATEGORICAL):
            options = sorted(data[c].dropna().unique())
            values[c] = cols[i % 3].selectbox(c, options, index=options.index(data[c].mode()[0]))
        for i, c in enumerate(NUMERIC):
            values[c] = cols[i % 3].number_input(c, value=float(data[c].median()), step=1.0)
        go = st.form_submit_button("Predict")
    if go:
        X, errors, warnings = validate(pd.DataFrame([values]), data)
        for w in warnings:
            st.warning(w)
        for e in errors:
            st.error(e)
        if not errors:
            r = predict(X).iloc[0]
            a, b, c, d = st.columns(4)
            a.metric("Risk probability", f"{r.risk_probability:.1%}")
            b.metric("Label", r.label)
            c.metric("Predicted later score", r.predicted_future_score)
            d.metric("Behaviour cluster", int(r.cluster))
            e = explain(X)
            if e.effect_on_risk.abs().max() < 0.001:
                st.info("Why? These are the typical values, so there is no difference to explain. "
                        "Change some inputs and predict again.")
            else:
                st.plotly_chart(px.bar(e, x="effect_on_risk", y="feature", orientation="h",
                                       title="Why? Effect on risk compared with a typical value (not causation)"))

elif page == "Batch prediction (CSV)":
    st.title("Batch prediction")
    st.download_button("Download a sample CSV", (ROOT / "sample_inputs/sample_batch.csv").read_bytes(), "sample_batch.csv")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up:
        try:
            raw = pd.read_csv(up)
        except Exception as err:
            st.error(f"Could not read this file as CSV: {err}")
            st.stop()
        X, errors, warnings = validate(raw, data)
        for w in warnings:
            st.warning(w)
        for e in errors:
            st.error(e)
        if not errors:
            out = predict(X)
            st.success(f"Predicted {len(out):,} students")
            st.dataframe(out)
            st.download_button("Export results", out.to_csv(index=False), "predictions.csv", "text/csv")

elif page == "Model comparison":
    st.title("Model comparison")
    m = table("results/model_comparison.csv")
    for task in ["classification", "regression"]:
        st.subheader(task.title())
        st.dataframe(m[m.task == task].dropna(axis=1, how="all"), hide_index=True)
        st.write("Best by cross-validation:", meta["tasks"][task]["best"])
        imp = table(f"results/importance_{task}.csv").head(10)
        st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                               title=f"Global feature effects ({task}, permutation importance)"))
    st.plotly_chart(px.line(table("results/roc_curves.csv"), x="fpr", y="tpr", color="model", title="ROC curves (test set)",
                            labels={"fpr": "False positive rate", "tpr": "True positive rate"}))
    p = table("results/linear_test_predictions.csv")
    st.plotly_chart(px.scatter(p, x="actual", y="predicted", opacity=0.3, title="Linear Regression: predicted vs actual"))
    p["residual"] = p.actual - p.predicted
    st.plotly_chart(px.scatter(p, x="predicted", y="residual", opacity=0.3, title="Linear Regression: residuals"))
    st.subheader("Preprocessing experiments (5-fold CV)")
    st.dataframe(table("results/experiments_preprocessing.csv"), hide_index=True)

elif page == "Decision threshold":
    st.title("Dynamic decision threshold")
    st.write(f"Move the slider in the sidebar. Model on this page: {meta['tasks']['classification']['best']} (test set).")
    p = table("results/classification_test_probabilities.csv")
    pred = (p.probability >= threshold).astype(int)
    a, b, c = st.columns(3)
    a.metric("Precision", f"{precision_score(p.actual, pred, zero_division=0):.3f}")
    b.metric("Recall", f"{recall_score(p.actual, pred):.3f}")
    c.metric("F1", f"{f1_score(p.actual, pred):.3f}")
    st.plotly_chart(px.imshow(confusion_matrix(p.actual, pred), text_auto=True, x=["On track", "At risk"],
                              y=["On track", "At risk"], labels={"x": "Predicted", "y": "Actual"}))

else:
    st.title("Study-behaviour clusters (K-Means++)")
    st.dataframe(table("results/cluster_profiles.csv"), hide_index=True)
    pts = table("results/cluster_points.csv")
    st.plotly_chart(px.scatter(pts, x="pc1", y="pc2", color=pts.cluster.astype(str), opacity=0.6,
                               title="Clusters in 2-D (PCA)", labels={"color": "cluster"}))
    st.subheader("Initialization: random vs K-Means++ (20 runs each)")
    runs = table("results/E08_initialization_runs.csv")
    st.plotly_chart(px.box(runs, x="init", y="inertia", title="Inertia across runs (lower is better)"))
    st.plotly_chart(px.line(table("results/kmeans_k_selection.csv"), x="k", y=["silhouette"], title="Silhouette by k"))
    st.plotly_chart(px.line(table("results/kmeans_k_selection.csv"), x="k", y="inertia", title="Elbow"))
    st.subheader("K-Means++ vs hierarchical (3000 students)")
    st.dataframe(table("results/E09_clustering_comparison.csv"), hide_index=True)
    st.image(str(ROOT / "results/dendrogram.png"))
