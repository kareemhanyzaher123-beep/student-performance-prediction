"""K-Means++ and hierarchical clustering on study behaviour (no outcome columns)."""
import json
import time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from features import CUTOFF

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COUNTS = ["total_clicks", "active_days", "distinct_materials", "pre_course_clicks",
          "clicks_oucontent", "clicks_forumng", "clicks_quiz"]
OTHER = ["last_active_day", "early_submitted", "early_avg_score"]
FEATURES = COUNTS + OTHER


def log_counts(X):
    X = np.array(X, dtype=float)
    X[:, :len(COUNTS)] = np.log1p(X[:, :len(COUNTS)])
    return X


def scores(X, labels):
    return {"silhouette": silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=SEED),
            "davies_bouldin": davies_bouldin_score(X, labels),
            "calinski_harabasz": calinski_harabasz_score(X, labels)}


if __name__ == "__main__":
    import clustering  # so the saved pipeline refers to the module, not __main__
    df = pd.read_csv(ROOT / "data/processed/students.csv")
    prep = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(clustering.log_counts)),
                     ("scale", StandardScaler())])
    X = prep.fit_transform(df[FEATURES])

    elbow = []
    for k in range(2, 11):
        km = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(X)
        elbow.append({"k": k, "inertia": km.inertia_, **scores(X, km.labels_)})
    elbow = pd.DataFrame(elbow); elbow.to_csv(RES / "kmeans_k_selection.csv", index=False)
    # k = 2 only splits active from inactive; pick the best silhouette among k >= 3 for useful profiles.
    k = int(elbow[elbow.k >= 3].sort_values("silhouette", ascending=False).k.iloc[0])

    init = []
    for method in ["random", "k-means++"]:
        for seed in range(20):
            start = time.perf_counter()
            km = KMeans(k, init=method, n_init=1, random_state=seed).fit(X)
            init.append({"init": method, "seed": seed, "inertia": km.inertia_,
                         "iterations": km.n_iter_, "seconds": time.perf_counter() - start})
    init = pd.DataFrame(init); init.to_csv(RES / "E08_initialization_runs.csv", index=False)
    init.groupby("init")[["inertia", "iterations", "seconds"]].agg(["mean", "std"]).to_csv(RES / "E08_summary.csv")

    final = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(X)

    idx = np.random.default_rng(SEED).choice(len(X), 3000, replace=False)
    S = X[idx]
    rows = []
    start = time.perf_counter(); km_s = KMeans(k, n_init=10, random_state=SEED).fit_predict(S)
    rows.append({"method": "K-Means++", **scores(S, km_s), "smallest_cluster": int(np.bincount(km_s).min()),
                 "seconds": time.perf_counter() - start})
    for link in ["ward", "complete", "average", "single"]:
        start = time.perf_counter(); lab = AgglomerativeClustering(k, linkage=link).fit_predict(S)
        rows.append({"method": "Hierarchical (" + link + ")", **scores(S, lab),
                     "smallest_cluster": int(np.bincount(lab).min()), "seconds": time.perf_counter() - start})
    pd.DataFrame(rows).to_csv(RES / "E09_clustering_comparison.csv", index=False)

    plt.figure(figsize=(12, 5))
    dendrogram(linkage(S, "ward"), truncate_mode="lastp", p=30)
    plt.title("Dendrogram (Ward linkage, 3000 students)"); plt.ylabel("Merge distance")
    plt.xlabel("Cluster size"); plt.tight_layout(); plt.savefig(RES / "dendrogram.png", dpi=130); plt.close()

    df["cluster"] = final.labels_
    profile = df.groupby("cluster")[FEATURES].median()
    profile["students"] = df.cluster.value_counts()
    profile["at_risk_rate"] = df.groupby("cluster").at_risk.mean()      # described after, never an input
    profile.to_csv(RES / "cluster_profiles.csv")
    points = PCA(2, random_state=SEED).fit_transform(S)
    pd.DataFrame({"pc1": points[:, 0], "pc2": points[:, 1], "cluster": final.labels_[idx]}).to_csv(
        RES / "cluster_points.csv", index=False)
    joblib.dump({"prep": prep, "model": final, "features": FEATURES}, ROOT / "models/clustering_kmeans.joblib", compress=3)
    (ROOT / "models/clustering_meta.json").write_text(json.dumps({"k": k, **scores(X, final.labels_)}, indent=2))
    print("k =", k); print(elbow.round(3)); print(pd.DataFrame(rows).round(3)); print(profile.round(2).T)
