"""Flask app serving the logistic-regression model in logistic.pkl."""
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

with open(BASE_DIR / "logistic.pkl", "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)

# What class 1 means. The coefficients (final_gpa strongly negative, stress positive)
# suggest class 1 = "at risk". Change these two lines if your target means something else.
POSITIVE_LABEL = "At risk"
NEGATIVE_LABEL = "On track"

# Single source of truth for the form: the page is generated from this list.
# Ranges are sensible guesses - adjust min/max/step to match your training data.
FORM_GROUPS = [
    {
        "title": "Background",
        "note": "Who the student was when they enrolled.",
        "fields": [
            {"name": "scholarship", "label": "Scholarship", "type": "toggle", "default": 0},
            {"name": "high_school_gpa", "label": "High school GPA", "min": 0, "max": 4, "step": 0.01, "default": 3.0, "unit": "/ 4"},
            {"name": "admission_score", "label": "Admission score", "min": 0, "max": 100, "step": 1, "default": 70, "unit": "/ 100"},
        ],
    },
    {
        "title": "Daily habits",
        "note": "How the student spends a typical week.",
        "fields": [
            {"name": "attendance_pct", "label": "Attendance", "min": 0, "max": 100, "step": 1, "default": 80, "unit": "%"},
            {"name": "study_hours_week", "label": "Study time", "min": 0, "max": 60, "step": 1, "default": 12, "unit": "h / week"},
            {"name": "part_time_job_hours", "label": "Part-time job", "min": 0, "max": 60, "step": 1, "default": 0, "unit": "h / week"},
            {"name": "lms_logins_week", "label": "Learning portal logins", "min": 0, "max": 50, "step": 1, "default": 8, "unit": "/ week"},
            {"name": "stress_index", "label": "Stress level", "min": 0, "max": 10, "step": 0.1, "default": 5, "unit": "/ 10"},
        ],
    },
    {
        "title": "Academic record",
        "note": "Results so far.",
        "fields": [
            {"name": "sem1_gpa", "label": "Semester 1 GPA", "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4"},
            {"name": "sem1_credits_passed_pct", "label": "Semester 1 credits passed", "min": 0, "max": 100, "step": 1, "default": 85, "unit": "%"},
            {"name": "sem2_gpa", "label": "Semester 2 GPA", "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4"},
            {"name": "final_gpa", "label": "Final GPA", "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4"},
        ],
    },
]

_ALL_FIELDS = {f["name"]: f for g in FORM_GROUPS for f in g["fields"]}
_missing = set(FEATURES) - set(_ALL_FIELDS)
if _missing:
    raise RuntimeError(f"Form is missing model features: {sorted(_missing)}")


def risk_level(p: float) -> str:
    if p < 0.33:
        return "low"
    if p < 0.66:
        return "moderate"
    return "high"


@app.get("/")
def index():
    return render_template("index.html", groups=FORM_GROUPS)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row, errors = {}, {}

    for name in FEATURES:
        spec = _ALL_FIELDS[name]
        raw = data.get(name)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors[name] = f"{spec['label']} needs a number."
            continue
        if spec.get("type") == "toggle":
            if value not in (0.0, 1.0):
                errors[name] = f"{spec['label']} must be Yes or No."
                continue
        elif not (spec["min"] <= value <= spec["max"]):
            errors[name] = f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            continue
        row[name] = value

    if errors:
        return jsonify(error="Check the highlighted fields.", fields=errors), 400

    X = pd.DataFrame([row], columns=FEATURES)  # keeps feature order + names
    p = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
    level = risk_level(p)
    return jsonify(
        probability=round(p, 4),
        percent=round(p * 100, 1),
        label=POSITIVE_LABEL if p >= 0.5 else NEGATIVE_LABEL,
        level=level,
    )


if __name__ == "__main__":
    app.run(debug=True)
