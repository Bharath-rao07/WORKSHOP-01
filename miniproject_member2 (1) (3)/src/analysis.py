import numpy as np
import pandas as pd
from scipy import stats


def subject_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("subject")["marks"]
        .agg(mean="mean", variance="var", std="std", count="count")
        .round(2)
        .reset_index()
    )


def student_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("student_id")
        .agg(
            mean_marks=("marks", "mean"),
            var_marks=("marks", "var"),
            mean_attendance=("attendance_pct", "mean"),
        )
        .round(2)
        .reset_index()
    )


def correlation_attendance_marks(df: pd.DataFrame) -> dict:
    d = df[["attendance_pct", "marks"]].dropna()
    n = len(d)
    if n < 4:
        raise ValueError("Need at least 4 complete rows to compute a correlation CI")
    if d["attendance_pct"].nunique() < 2 or d["marks"].nunique() < 2:
        raise ValueError("Correlation undefined: a column is constant")
    r, p = stats.pearsonr(d["attendance_pct"], d["marks"])
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return {
        "r": round(float(r), 3),
        "p_value": float(p),
        "ci_low": round(float(lo), 3),
        "ci_high": round(float(hi), 3),
        "n": int(n),
    }


def student_trends(df: pd.DataFrame, min_exams: int = 3) -> pd.DataFrame:
    valid = df.dropna(subset=["marks"])
    per_exam = valid.groupby(["student_id", "exam_no"])["marks"].mean().reset_index()
    rows = []
    for sid, g in per_exam.groupby("student_id"):
        if len(g) < min_exams or g["exam_no"].nunique() < 2:
            rows.append({"student_id": sid, "slope": np.nan, "r_squared": np.nan})
            continue
        res = stats.linregress(g["exam_no"], g["marks"])
        rows.append(
            {
                "student_id": sid,
                "slope": round(float(res.slope), 2),
                "r_squared": round(float(res.rvalue) ** 2, 3),
            }
        )
    return pd.DataFrame(rows, columns=["student_id", "slope", "r_squared"])


def flag_at_risk(s_stats, trends, marks_cut=40, att_cut=75, slope_cut=-2):
    out = s_stats.merge(trends, on="student_id", how="left")
    out["low_marks"] = out["mean_marks"] < marks_cut
    out["low_attendance"] = out["mean_attendance"] < att_cut
    out["declining"] = out["slope"] < slope_cut
    out["at_risk"] = out[["low_marks", "low_attendance", "declining"]].any(axis=1)
    return out


def compute_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    s_stats = student_stats(df)
    trends = student_trends(df)
    return {
        "subject": subject_stats(df),
        "student": s_stats,
        "correlation": correlation_attendance_marks(df),
        "trends": trends,
        "at_risk": flag_at_risk(s_stats, trends),
    }
