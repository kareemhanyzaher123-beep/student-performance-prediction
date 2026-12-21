"""Input validation shared by the app and the tests."""
import numpy as np
import pandas as pd
from features import CATEGORICAL, CUTOFF, INPUTS, NUMERIC

MAY_BE_NEGATIVE = ["date_registration", "last_active_day"]


def validate(raw, reference):
    """Return (clean_frame, errors, warnings). Errors block prediction."""
    errors, warnings = [], []
    if raw is None or len(raw) == 0:
        return None, ["The file has no rows."], warnings
    raw = raw.rename(columns=lambda c: str(c).strip())
    missing = [c for c in INPUTS if c not in raw.columns]
    if missing:
        return None, ["Missing required columns: " + ", ".join(missing)], warnings
    extra = [c for c in raw.columns if c not in INPUTS]
    if extra:
        warnings.append("Ignored extra columns: " + ", ".join(map(str, extra)))
    X = raw[INPUTS].copy().reset_index(drop=True)

    for c in NUMERIC:
        values = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        bad = int((values.isna() & X[c].notna()).sum())
        if bad:
            warnings.append(f"{c}: {bad} non-numeric value(s) treated as missing")
        X[c] = values
        if c not in MAY_BE_NEGATIVE and (values < 0).any():
            errors.append(f"{c}: negative values are not possible (rows {list(values[values < 0].index[:5] + 1)})")
    for c in ["early_avg_score", "early_min_score"]:
        if ((X[c] > 100) | (X[c] < 0)).any():
            errors.append(f"{c}: scores must be between 0 and 100")
    if (X.early_submitted > X.early_due).any():
        errors.append("early_submitted cannot be larger than early_due")
    if (X.active_days > 400).any() or (X.last_active_day > CUTOFF).any():
        errors.append(f"Activity must come from before day {CUTOFF} (check active_days / last_active_day)")

    for c in CATEGORICAL:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        unknown = set(X[c].dropna()) - set(reference[c].dropna())
        if unknown:
            warnings.append(f"{c}: unknown categories {sorted(map(str, unknown))[:5]} (ignored by the encoder)")
    n_missing = int(X.isna().sum().sum())
    if n_missing:
        warnings.append(f"{n_missing} missing value(s) will be filled by the saved pipeline")
    for c in NUMERIC:
        high = reference[c].max()
        if (X[c] > high * 1.5).any():
            warnings.append(f"{c}: extreme value(s) far above anything seen in training; treat the result with care")
    return X, errors, warnings
