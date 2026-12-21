"""Build one row per student enrolment from the raw OULAD files.

Prediction time: day 60 of the course. Every input feature uses only events
dated day <= 60. Targets come from what happens afterwards.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

CUTOFF = 60
KEY = ["code_module", "code_presentation", "id_student"]
ROOT = Path(__file__).resolve().parents[1]


def read(raw, name, **kw):
    return pd.read_csv(raw / name, na_values="?", **kw)


def vle_features(raw):
    types = read(raw, "vle.csv")[["id_site", "activity_type"]]
    parts = []
    for chunk in read(raw, "studentVle.csv", chunksize=1_000_000):
        parts.append(chunk[chunk.date <= CUTOFF])
    v = pd.concat(parts, ignore_index=True).merge(types, on="id_site", how="left")
    base = v.groupby(KEY).agg(total_clicks=("sum_click", "sum"),
                              active_days=("date", "nunique"),
                              distinct_materials=("id_site", "nunique"),
                              last_active_day=("date", "max"))
    base["pre_course_clicks"] = v[v.date < 0].groupby(KEY).sum_click.sum()
    main = ["oucontent", "forumng", "quiz", "resource", "homepage", "subpage"]
    v["group"] = np.where(v.activity_type.isin(main), v.activity_type, "other")
    by_type = v.pivot_table(index=KEY, columns="group", values="sum_click", aggfunc="sum", fill_value=0)
    by_type.columns = ["clicks_" + c for c in by_type.columns]
    return base.join(by_type).reset_index()


def assessment_features(raw, students):
    a = read(raw, "assessments.csv")
    a = a[a.assessment_type != "Exam"].dropna(subset=["date"])
    s = read(raw, "studentAssessment.csv")

    early = a[a.date <= CUTOFF]
    due = students[KEY].merge(early, on=["code_module", "code_presentation"])
    due = due.merge(s, on=["id_assessment", "id_student"], how="left")
    seen = due.date_submitted <= CUTOFF          # only what is known on day 60
    due["submitted"] = seen.astype(int)
    due["score"] = due.score.where(seen)
    due["late"] = ((due.date_submitted > due.date) & seen).astype(int)
    f = due.groupby(KEY).agg(early_due=("id_assessment", "size"),
                             early_submitted=("submitted", "sum"),
                             early_avg_score=("score", "mean"),
                             early_min_score=("score", "min"),
                             early_late=("late", "sum")).reset_index()

    later = a[a.date > CUTOFF].merge(s, on="id_assessment")
    later = later[later.is_banked == 0]
    t = later.groupby(KEY).score.mean().rename("future_avg_score").reset_index()
    return f, t


def build(raw_dir):
    raw = Path(raw_dir)
    info = read(raw, "studentInfo.csv")
    reg = read(raw, "studentRegistration.csv")
    courses = read(raw, "courses.csv")
    df = info.merge(reg, on=KEY, how="left").merge(courses, on=["code_module", "code_presentation"])
    info_fix = df.imd_band == "10-20"      # inconsistent label in the raw file
    df.loc[info_fix, "imd_band"] = "10-20%"
    n_all = len(df)
    # A student who already left by day 60 needs no prediction; late joiners have no history.
    left = df.date_unregistration <= CUTOFF
    late_join = df.date_registration > CUTOFF
    df = df[~left & ~late_join].drop(columns=["date_unregistration"])
    f, t = assessment_features(raw, df)
    df = df.merge(vle_features(raw), on=KEY, how="left").merge(f, on=KEY, how="left").merge(t, on=KEY, how="left")
    zero = [c for c in df.columns if c.startswith("clicks_")] + [
        "total_clicks", "active_days", "distinct_materials", "pre_course_clicks"]
    df[zero] = df[zero].fillna(0)                # no log rows means no clicks
    df["at_risk"] = df.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    log = {"enrolments_raw": n_all, "left_by_day_60": int(left.sum()),
           "joined_after_day_60": int((late_join & ~left).sum()), "enrolments_kept": len(df)}
    return df, log


if __name__ == "__main__":
    df, log = build(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent)
    df.to_csv(ROOT / "data/processed/students.csv", index=False)
    pd.Series(log).to_csv(ROOT / "results/dataset_log.csv", header=["value"])
    print(log, df.shape)
    print(df.isna().sum()[lambda x: x > 0])
    print(df.at_risk.mean(), df.future_avg_score.describe())
