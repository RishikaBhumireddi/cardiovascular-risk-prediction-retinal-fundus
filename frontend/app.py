from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import (
    dataset_metrics,
    evaluation_assets,
    gender_label,
    lookup_patient_metadata,
    patient_table,
    predict_pair,
    resolve_patient_inputs,
)
from paths import CLINICAL_STATS_PATH, MODEL_PATH
from reporting import build_prediction_report_pdf

app = Flask(__name__, template_folder="templates", static_folder="static")
REQUIRED_PIPELINE_VERSION = 2


def gender_form_value(gender: float) -> str:
    value = float(gender)
    if value in (0.0, 1.0):
        return str(int(value))
    return f"{value:g}"


def model_artifacts_ready() -> bool:
    if not (MODEL_PATH.exists() and CLINICAL_STATS_PATH.exists()):
        return False

    try:
        with CLINICAL_STATS_PATH.open("r", encoding="utf-8") as handle:
            stats = json.load(handle)
        return stats.get("pipeline_version") == REQUIRED_PIPELINE_VERSION
    except (json.JSONDecodeError, OSError):
        return False


def attach_prediction_context(
    result: dict,
    *,
    used_dataset_values: bool,
    matched_patient_id: str | None,
    data_source_note: str,
) -> dict:
    result["used_dataset_values"] = used_dataset_values
    result["matched_patient_id"] = matched_patient_id
    result["data_source_note"] = data_source_note

    if matched_patient_id:
        df = patient_table()
        row = df[df["patient_id"] == str(matched_patient_id)]
        if not row.empty:
            true_label = int(row.iloc[0]["label"])
            predicted_label = 1 if float(result["risk_probability"]) >= 50.0 else 0
            result["case_accuracy_check"] = {
                "available": True,
                "source": "Dataset label",
                "true_label": "Higher risk" if true_label == 1 else "Lower risk",
                "predicted_label": "Higher risk" if predicted_label == 1 else "Lower risk",
                "is_match": bool(predicted_label == true_label),
                "summary": "Matches known dataset label" if predicted_label == true_label else "Does not match known dataset label",
            }
            return result

    result["case_accuracy_check"] = {
        "available": False,
        "source": "External image",
        "summary": "Accuracy needs a known true label; prediction confidence is shown instead.",
    }
    return result


@app.route("/")
def home():
    metrics = dataset_metrics()
    return render_template(
        "index.html",
        metrics=metrics,
        model_ready=model_artifacts_ready(),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        left_file = request.files.get("left_image")
        right_file = request.files.get("right_image")

        if left_file is None or not left_file.filename:
            raise ValueError("Upload the left retinal image.")
        if right_file is None or not right_file.filename:
            raise ValueError("Upload the right retinal image.")

        left_bytes = left_file.read()
        right_bytes = right_file.read()

        age, gender, used_dataset_values, matched_patient_id = resolve_patient_inputs(
            left_filename=left_file.filename,
            right_filename=right_file.filename,
            age_value=request.form.get("age"),
            gender_value=request.form.get("gender"),
        )

        result = predict_pair(
            left_bytes=left_bytes,
            right_bytes=right_bytes,
            age=age,
            gender=gender,
        )
        return jsonify(
            attach_prediction_context(
                result,
                used_dataset_values=used_dataset_values,
                matched_patient_id=matched_patient_id,
                data_source_note=(
                    "Age and gender were auto-filled from the dataset because the uploaded filenames matched a known patient."
                    if used_dataset_values
                    else "Age and gender came from the intake form."
                ),
            )
        )

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/patient-meta")
def patient_meta():
    try:
        patient = lookup_patient_metadata(
            left_filename=request.args.get("left", ""),
            right_filename=request.args.get("right", ""),
        )
        if patient:
            gender_value = float(patient["gender"])
            return jsonify(
                {
                    "matched": True,
                    "patient_id": str(patient["patient_id"]),
                    "age": int(round(float(patient["age"]))),
                    "gender_value": gender_form_value(gender_value),
                    "gender_label": gender_label(gender_value),
                }
            )

        return jsonify({"matched": False})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/evaluation")
def evaluation():
    try:
        return jsonify(evaluation_assets())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/report", methods=["POST"])
def report():
    try:
        payload = request.get_json(silent=True) or {}
        if not payload:
            raise ValueError("Prediction data is missing. Run an analysis before exporting the report.")

        pdf_bytes = build_prediction_report_pdf(payload, evaluation_assets())
        return send_file(
            BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="cardiovascular-risk-report.pdf",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
