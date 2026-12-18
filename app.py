"""Flask app serving a scikit-learn LogisticRegression model on Render."""
import pickle
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent


def find_model() -> Path:
    """Find the model file, whatever it was accidentally named."""
    exact = BASE_DIR / "logistic.pkl"
    if exact.exists():
        return exact
    # Look for any file with "logistic" in its name, anywhere in the repo
    for p in sorted(BASE_DIR.rglob("*")):
        if p.is_file() and "logistic" in p.name.lower() and p.suffix.lower() in {".pkl", ".pickle", ""}:
            return p
    listing = sorted(str(p.relative_to(BASE_DIR)) for p in BASE_DIR.rglob("*")
                     if p.is_file() and ".git" not in p.parts)
    raise FileNotFoundError(f"No model file found in {BASE_DIR}. Files present: {listing}")


MODEL_PATH = find_model()

# Edit these if class 1 means something different in your project
APP_TITLE = "Student Risk Report"
POSITIVE_CLASS = 1
POSITIVE_LABEL = "At risk"
NEGATIVE_LABEL = "On track"
THRESHOLD = 0.5

# Single source of truth for the form and the validation
FEATURES = [
    {"name": "scholarship", "label": "Scholarship holder", "group": "Admission",
     "type": "toggle", "min": 0, "max": 1, "step": 1, "default": 0,
     "hint": "Whether the student receives a scholarship."},
    {"name": "high_school_gpa", "label": "High school GPA", "group": "Admission",
     "min": 0, "max": 4, "step": 0.01, "default": 3.2, "unit": "/ 4.0"},
    {"name": "admission_score", "label": "Admission score", "group": "Admission",
     "min": 0, "max": 100, "step": 0.5, "default": 70, "unit": "/ 100"},
    {"name": "attendance_pct", "label": "Attendance", "group": "Habits & engagement",
     "min": 0, "max": 100, "step": 1, "default": 85, "unit": "%"},
    {"name": "study_hours_week", "label": "Study hours per week", "group": "Habits & engagement",
     "min": 0, "max": 60, "step": 0.5, "default": 12, "unit": "h"},
    {"name": "part_time_job_hours", "label": "Part-time job hours per week", "group": "Habits & engagement",
     "min": 0, "max": 40, "step": 0.5, "default": 8, "unit": "h"},
    {"name": "lms_logins_week", "label": "LMS logins per week", "group": "Habits & engagement",
     "min": 0, "max": 60, "step": 1, "default": 10, "unit": ""},
    {"name": "stress_index", "label": "Stress index", "group": "Habits & engagement",
     "min": 0, "max": 10, "step": 0.1, "default": 5, "unit": "/ 10"},
    {"name": "sem1_gpa", "label": "Semester 1 GPA", "group": "Academic record",
     "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4.0"},
    {"name": "sem1_credits_passed_pct", "label": "Semester 1 credits passed", "group": "Academic record",
     "min": 0, "max": 100, "step": 1, "default": 85, "unit": "%"},
    {"name": "sem2_gpa", "label": "Semester 2 GPA", "group": "Academic record",
     "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4.0"},
    {"name": "final_gpa", "label": "Final GPA", "group": "Academic record",
     "min": 0, "max": 4, "step": 0.01, "default": 2.8, "unit": "/ 4.0"},
]
FEATURE_BY_NAME = {f["name"]: f for f in FEATURES}

# Only unpickle files you created yourself - pickle can run code
with open(MODEL_PATH, "rb") as fh:
    model = pickle.load(fh)

FEATURE_ORDER = list(getattr(model, "feature_names_in_", [f["name"] for f in FEATURES]))
missing = [n for n in FEATURE_ORDER if n not in FEATURE_BY_NAME]
if missing:
    raise RuntimeError(f"Model expects features not defined in FEATURES: {missing}")

POSITIVE_INDEX = list(model.classes_).index(POSITIVE_CLASS)
COEF = np.asarray(model.coef_[0], dtype=float)

app = Flask(__name__)


@app.get("/")
def index():
    return render_template(
        "index.html",
        title=APP_TITLE,
        features=[FEATURE_BY_NAME[n] for n in FEATURE_ORDER],
        positive_label=POSITIVE_LABEL,
        negative_label=NEGATIVE_LABEL,
    )


@app.get("/health")
def health():
    return jsonify(status="ok", features=len(FEATURE_ORDER))


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the feature values."), 400

    values, errors = [], {}
    for name in FEATURE_ORDER:
        spec = FEATURE_BY_NAME[name]
        raw = payload.get(name)
        try:
            v = float(raw)
            if not np.isfinite(v):
                raise ValueError
        except (TypeError, ValueError):
            errors[name] = f"{spec['label']} must be a number."
            continue
        if not spec["min"] <= v <= spec["max"]:
            errors[name] = f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            continue
        values.append(v)

    if errors:
        return jsonify(error="Please fix the highlighted fields.", fields=errors), 422

    x = np.asarray([values], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = float(model.predict_proba(x)[0][POSITIVE_INDEX])

    contributions = COEF * x[0]
    factors = sorted(
        ({"name": n, "label": FEATURE_BY_NAME[n]["label"], "value": round(float(c), 3)}
         for n, c in zip(FEATURE_ORDER, contributions)),
        key=lambda f: abs(f["value"]),
        reverse=True,
    )[:6]

    is_positive = proba >= THRESHOLD
    return jsonify(
        probability=round(proba, 4),
        label=POSITIVE_LABEL if is_positive else NEGATIVE_LABEL,
        is_positive=is_positive,
        band="low" if proba < 0.33 else "moderate" if proba < 0.66 else "high",
        factors=factors,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
