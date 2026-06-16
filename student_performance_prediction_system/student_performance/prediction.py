"""
prediction.py
-------------
Importable API and CLI for generating student performance predictions.

Usage (CLI):
    python prediction.py

Import:
    from prediction import load_bundle, predict, categorise
"""

import pickle
import numpy as np
import pandas as pd

MODEL_PATH = "models/best_model.pkl"


# ══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════════════════════════════════════════

def load_bundle(path: str = MODEL_PATH) -> dict:
    """Load the pickled model bundle."""
    with open(path, "rb") as f:
        return pickle.load(f)


def categorise(score: float) -> tuple[str, str]:
    """Return (category_label, emoji) for a given predicted score."""
    if score >= 85:
        return "Excellent",          "🏆"
    elif score >= 70:
        return "Good",               "👍"
    elif score >= 50:
        return "Average",            "📘"
    else:
        return "Needs Improvement",  "⚠️"


def predict(
    attendance: float,
    study_hours: float,
    assignment: float,
    prev_marks: float,
    participation: float,
    extracurricular: str,       # "Yes" or "No"
    bundle: dict | None = None,
) -> dict:
    """
    Predict final exam score for one student.

    Parameters
    ----------
    attendance       : Attendance percentage (30–100)
    study_hours      : Study hours per week  (1–40)
    assignment       : Assignment completion rate (20–100)
    prev_marks       : Previous semester marks   (30–100)
    participation    : Participation score        (1–10)
    extracurricular  : "Yes" or "No"
    bundle           : Pre-loaded model bundle (loaded automatically if None)

    Returns
    -------
    dict with keys: score, category, emoji, input_summary
    """
    if bundle is None:
        bundle = load_bundle()

    model  = bundle["model"]
    scaler = bundle["scaler"]
    le     = bundle["label_encoder"]
    feature_names = bundle["feature_names"]

    # Encode categorical
    extra_encoded = 1 if extracurricular.strip().lower() in ("yes", "y", "1") else 0

    # Build input row in correct feature order
    row = pd.DataFrame([{
        "Attendance_Percentage"       : attendance,
        "Study_Hours_Per_Week"        : study_hours,
        "Assignment_Completion_Rate"  : assignment,
        "Previous_Semester_Marks"     : prev_marks,
        "Participation_Score"         : participation,
        "Extracurricular_Activities"  : extra_encoded,
    }])[feature_names]

    # Scale
    row_scaled = scaler.transform(row)

    # Predict
    score       = float(np.clip(model.predict(row_scaled)[0], 0, 100))
    cat, emoji  = categorise(score)

    return {
        "score"   : round(score, 1),
        "category": cat,
        "emoji"   : emoji,
        "input"   : {
            "Attendance %"          : attendance,
            "Study Hours/Week"      : study_hours,
            "Assignment Completion %": assignment,
            "Previous Marks"        : prev_marks,
            "Participation Score"   : participation,
            "Extracurricular"       : extracurricular,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _prompt_float(msg: str, lo: float, hi: float) -> float:
    while True:
        try:
            val = float(input(msg))
            if lo <= val <= hi:
                return val
            print(f"   ⚠  Please enter a value between {lo} and {hi}.")
        except ValueError:
            print("   ⚠  Invalid input — enter a number.")


def _prompt_yn(msg: str) -> str:
    while True:
        val = input(msg).strip().lower()
        if val in ("yes", "no", "y", "n"):
            return "Yes" if val in ("yes", "y") else "No"
        print("   ⚠  Enter 'Yes' or 'No'.")


def cli():
    print("\n" + "=" * 55)
    print("  🎓  Student Performance Predictor  (CLI Mode)")
    print("=" * 55)

    bundle = load_bundle()
    print(f"  Model loaded : {bundle['best_model_name']}")
    print(f"  R² score     : {bundle['metrics']['R²']}\n")

    attendance    = _prompt_float("  Attendance Percentage      (30–100) : ", 30, 100)
    study_hours   = _prompt_float("  Study Hours Per Week         (1–40) : ",  1,  40)
    assignment    = _prompt_float("  Assignment Completion Rate  (20–100) : ", 20, 100)
    prev_marks    = _prompt_float("  Previous Semester Marks     (30–100) : ", 30, 100)
    participation = _prompt_float("  Participation Score           (1–10) : ",  1,  10)
    extra         = _prompt_yn  ("  Extracurricular Activities (Yes/No) : ")

    result = predict(
        attendance, study_hours, assignment,
        prev_marks, participation, extra, bundle
    )

    print("\n" + "─" * 55)
    print(f"  Predicted Final Exam Score : {result['score']:.1f} / 100")
    print(f"  Performance Category       : {result['emoji']}  {result['category']}")
    print("─" * 55 + "\n")


if __name__ == "__main__":
    cli()
