"""Feature lists and the reusable preprocessing pipeline (used by training AND the app)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

CUTOFF = 60
CATEGORICAL = ["code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability"]
NUMERIC = ["num_of_prev_attempts", "studied_credits", "date_registration", "module_presentation_length",
           "total_clicks", "active_days", "distinct_materials", "last_active_day", "pre_course_clicks",
           "clicks_oucontent", "clicks_forumng", "clicks_quiz", "clicks_resource", "clicks_homepage",
           "clicks_subpage", "clicks_other",
           "early_due", "early_submitted", "early_avg_score", "early_min_score", "early_late"]
INPUTS = CATEGORICAL + NUMERIC
ENGINEERED = ["clicks_per_active_day", "submission_rate", "late_rate", "days_since_active", "forum_share"]


class FeatureBuilder(TransformerMixin, BaseEstimator):
    def __init__(self, engineered=True):
        self.engineered = engineered

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = X[INPUTS].copy()
        if self.engineered:
            X["clicks_per_active_day"] = X.total_clicks / X.active_days.replace(0, np.nan)
            X["submission_rate"] = X.early_submitted / X.early_due.replace(0, np.nan)
            X["late_rate"] = X.early_late / X.early_submitted.replace(0, np.nan)
            X["days_since_active"] = CUTOFF - X.last_active_day
            X["forum_share"] = X.clicks_forumng / X.total_clicks.replace(0, np.nan)
        return X


class OutlierClipper(TransformerMixin, BaseEstimator):
    """Cap extreme values with limits learned on training data. No rows are removed."""
    def __init__(self, method="none"):
        self.method = method

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.percentile(X, [25, 75], axis=0)
            width = np.where(q3 > q1, q3 - q1, np.inf)
            self.low_, self.high_ = q1 - 1.5 * width, q3 + 1.5 * width
        elif self.method == "zscore":
            m, s = X.mean(axis=0), X.std(axis=0)
            self.low_, self.high_ = m - 3 * s, m + 3 * s
        else:
            self.low_, self.high_ = -np.inf, np.inf
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def preprocessor(engineered=True, impute="median", indicator=False, outliers="none",
                 scaler="standard", encoding="onehot", pca=None):
    numeric = NUMERIC + (ENGINEERED if engineered else [])
    num = [("impute", SimpleImputer(strategy=impute, add_indicator=indicator)),
           ("outliers", OutlierClipper(outliers))]
    if scaler != "none":
        num.append(("scale", StandardScaler() if scaler == "standard" else MinMaxScaler()))
    enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if encoding == "onehot"
           else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)])
    steps = [("features", FeatureBuilder(engineered)),
             ("columns", ColumnTransformer([("num", Pipeline(num), numeric), ("cat", cat, CATEGORICAL)]))]
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=42)))
    return Pipeline(steps)
