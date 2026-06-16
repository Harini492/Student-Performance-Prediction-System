"""
generate_dataset.py
-------------------
Generates a realistic synthetic dataset of 1,200 student records with
correlations between features and the target (Final_Exam_Score).
Introduces ~5% random missing values for preprocessing practice.
"""

import numpy as np
import pandas as pd

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)

N = 1200  # Number of student records


def generate_dataset(n: int = N, seed: int = SEED) -> pd.DataFrame:
    """
    Build a synthetic student-performance dataset.

    Features
    --------
    - Attendance_Percentage        : 30–100  (float)
    - Study_Hours_Per_Week         : 1–40    (float)
    - Assignment_Completion_Rate   : 20–100  (float)
    - Previous_Semester_Marks      : 30–100  (float)
    - Participation_Score          : 1–10    (float)
    - Extracurricular_Activities   : Yes/No  (str)

    Target
    ------
    - Final_Exam_Score             : 0–100   (float, rounded to 1 dp)
    """
    rng = np.random.default_rng(seed)

    # ── Raw features ───────────────────────────────────────────────────────────
    attendance   = rng.normal(loc=75, scale=15, size=n).clip(30, 100)
    study_hours  = rng.normal(loc=15, scale=8,  size=n).clip(1,  40)
    assignment   = rng.normal(loc=70, scale=18, size=n).clip(20, 100)
    prev_marks   = rng.normal(loc=65, scale=15, size=n).clip(30, 100)
    participation= rng.normal(loc=5.5, scale=2, size=n).clip(1,  10)
    extra        = rng.choice(["Yes", "No"], size=n, p=[0.45, 0.55])
    extra_num    = (extra == "Yes").astype(float)  # 1 = Yes, 0 = No

    # ── Composite score with realistic weights + noise ──────────────────────
    score = (
        0.25 * attendance
        + 0.20 * (study_hours / 40 * 100)
        + 0.20 * assignment
        + 0.25 * prev_marks
        + 0.05 * (participation / 10 * 100)
        + 0.03 * extra_num * 10           # slight boost for extra-curriculars
        + rng.normal(0, 5, size=n)        # random noise
    ).clip(0, 100)

    # ── Assemble DataFrame ─────────────────────────────────────────────────────
    df = pd.DataFrame({
        "Student_ID"                  : [f"STU{i:04d}" for i in range(1, n + 1)],
        "Attendance_Percentage"        : attendance.round(2),
        "Study_Hours_Per_Week"         : study_hours.round(2),
        "Assignment_Completion_Rate"   : assignment.round(2),
        "Previous_Semester_Marks"      : prev_marks.round(2),
        "Participation_Score"          : participation.round(2),
        "Extracurricular_Activities"   : extra,
        "Final_Exam_Score"             : score.round(1),
    })

    # ── Introduce ~5% missing values (excluding ID and target) ────────────────
    feature_cols = [
        "Attendance_Percentage", "Study_Hours_Per_Week",
        "Assignment_Completion_Rate", "Previous_Semester_Marks",
        "Participation_Score",
    ]
    for col in feature_cols:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"✅  Dataset saved → {out_path}  ({len(df)} rows, {df.shape[1]} cols)")
    print(f"   Missing values:\n{df.isnull().sum()}")
