import numpy as np
import pandas as pd


def make_sample(n_students=30, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = ["Math", "Physics", "Chemistry", "English", "CS"]
    rows = []
    for sid in range(1, n_students + 1):
        ability = rng.normal(62, 14)
        attendance = float(np.clip(rng.normal(80, 12), 40, 100))
        drift = rng.normal(0, 2)
        if sid % 10 == 0:
            ability -= 20
            attendance -= 20
            drift = -4
        for subj in subjects:
            for exam in range(1, 7):
                marks = ability + drift * exam + rng.normal(0, 5) + 0.15 * (attendance - 75)
                rows.append(
                    {
                        "student_id": sid,
                        "student_name": f"Student_{sid:02d}",
                        "subject": subj,
                        "exam_no": exam,
                        "marks": float(np.clip(marks, 0, 100)),
                        "attendance_pct": float(np.clip(attendance + rng.normal(0, 3), 0, 100)),
                    }
                )
    df = pd.DataFrame(rows)
    nan_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[nan_idx, "marks"] = np.nan
    return df
