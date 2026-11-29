import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    compute_stats, flag_at_risk, student_stats, student_trends,
    correlation_attendance_marks,
)


def make_df(marks, att, exams=None, sid=1):
    exams = exams or list(range(1, len(marks) + 1))
    return pd.DataFrame({
        "student_id": sid, "student_name": f"S{sid}", "subject": "Math",
        "exam_no": exams, "marks": marks, "attendance_pct": att,
    })


def test_known_slope():
    df = make_df([10, 20, 30], [90, 90, 90])
    assert student_trends(df).loc[0, "slope"] == 10


def test_empty_df():
    with pytest.raises(ValueError):
        compute_stats(pd.DataFrame())


def test_low_attendance_flagged():
    df = make_df([80, 80, 80], [60, 60, 60])
    out = flag_at_risk(student_stats(df), student_trends(df))
    assert out.loc[0, "at_risk"]


def test_declining_flagged():
    df = make_df([90, 80, 70], [90, 90, 90])
    out = flag_at_risk(student_stats(df), student_trends(df))
    assert out.loc[0, "declining"] and out.loc[0, "at_risk"]


def test_good_student_not_flagged():
    df = make_df([70, 72, 75], [92, 92, 92])
    out = flag_at_risk(student_stats(df), student_trends(df))
    assert not out.loc[0, "at_risk"]


def test_fewer_than_3_exams_gives_nan_slope():
    df = make_df([50, 60], [80, 80])
    assert np.isnan(student_trends(df).loc[0, "slope"])


def test_nan_marks_do_not_crash():
    a = make_df([50, np.nan, 60, 70], [80, 85, 90, 88], sid=1)
    b = make_df([70, 65, np.nan, 55], [90, 92, 95, 96], sid=2)
    res = compute_stats(pd.concat([a, b], ignore_index=True))
    assert "at_risk" in res


def test_correlation_ci_contains_r():
    rng = np.random.default_rng(0)
    att = rng.uniform(50, 100, 50)
    df = make_df(list(att + rng.normal(0, 5, 50)), list(att))
    c = correlation_attendance_marks(df)
    assert c["ci_low"] < c["r"] < c["ci_high"]


def test_constant_attendance_raises():
    df = make_df([50, 60, 70, 80], [80, 80, 80, 80])
    with pytest.raises(ValueError):
        correlation_attendance_marks(df)
