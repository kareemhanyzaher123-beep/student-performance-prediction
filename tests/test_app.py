"""Run: py -3.12 tests/test_app.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from validate import validate

data = pd.read_csv(ROOT / "data/processed/students.csv")
good = pd.read_csv(ROOT / "sample_inputs/sample_batch.csv")
assert validate(good, data)[1] == []
assert validate(good[good.columns[::-1]], data)[1] == []                       # reordered columns
assert validate(good.drop(columns="gender"), data)[1]                          # missing column
bad = good.head(5).copy(); bad.loc[0, "total_clicks"] = -5
assert validate(bad, data)[1]
odd = good.head(5).astype(object); odd.loc[0, "region"] = "Mars"; odd.loc[1, "total_clicks"] = "abc"; odd.loc[2, "imd_band"] = np.nan
X, errors, warnings = validate(odd, data)
assert not errors and len(warnings) >= 3
good.head(5).to_csv(ROOT / "sample_inputs/test_valid.csv", index=False)
odd.to_csv(ROOT / "sample_inputs/test_unknown_and_missing.csv", index=False)
bad.to_csv(ROOT / "sample_inputs/test_invalid_negative.csv", index=False)
good.head(5).drop(columns="gender").to_csv(ROOT / "sample_inputs/test_missing_column.csv", index=False)

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
for page in at.sidebar.radio[0].options:
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, (page, at.exception)
    if page == "Predict one student":
        at.button[0].click().run()
        assert not at.exception and len(at.metric) == 4, (at.exception, [e.value for e in at.error])
    print("OK", page)
print("All tests passed")
