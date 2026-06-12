from __future__ import annotations

import base64
from datetime import datetime
from io import BytesIO
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _decode_base64_png(payload: str):
    return plt.imread(BytesIO(base64.b64decode(payload)), format="png")


def _plan_lines(plan: dict) -> str:
    return "\n".join(f"- {label}: {value}" for label, value in plan.items())


def _wrapped(text: str, width: int = 80) -> str:
    return fill(text, width=width)


def build_prediction_report_pdf(result: dict, evaluation: dict) -> bytes:
    buffer = BytesIO()
    now_label = datetime.now().strftime("%d %b %Y, %I:%M %p")

    left_focus = result["focus_maps"]["left"]
    right_focus = result["focus_maps"]["right"]
    eye_comparison = result.get("eye_comparison", {})
    interpretation = result["clinical_interpretation"]
    metrics = evaluation["metrics"]
    plots = evaluation["plots"]

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("#f7f2ea")

        fig.text(0.07, 0.95, "Cardiovascular Risk Prediction Report", fontsize=20, weight="bold", color="#1f1b24")
        fig.text(0.07, 0.924, f"Generated: {now_label}", fontsize=9.5, color="#6b6470")

        fig.text(0.07, 0.876, f"Risk band: {result['risk_band']}", fontsize=14, weight="bold", color="#1f1b24")
        fig.text(0.36, 0.876, f"Prediction score: {result['risk_probability']}%", fontsize=13, color="#1f1b24")
        fig.text(0.65, 0.876, f"Confidence: {result['confidence_probability']}%", fontsize=13, color="#1f1b24")
        fig.text(
            0.07,
            0.848,
            f"Patient profile: Age {result['patient']['age']} | Gender {result['patient']['gender']}",
            fontsize=10.5,
            color="#4e4755",
        )

        fig.text(0.07, 0.803, "Clinical interpretation", fontsize=13, weight="bold", color="#1f1b24")
        fig.text(0.07, 0.776, _wrapped(interpretation["summary"]), fontsize=10.5, color="#3f3948")
        fig.text(0.07, 0.742, _wrapped(interpretation["profile"]), fontsize=10.2, color="#3f3948")
        fig.text(0.07, 0.705, _wrapped(interpretation["retinal_context"]), fontsize=10.2, color="#3f3948")
        fig.text(0.07, 0.665, _wrapped(f"Next step: {interpretation['next_step']}"), fontsize=10.2, color="#3f3948")
        fig.text(
            0.07,
            0.627,
            _wrapped(f"Lifestyle priority: {interpretation['lifestyle_priority']}"),
            fontsize=10.2,
            color="#3f3948",
        )
        fig.text(0.07, 0.588, _wrapped(interpretation["safety_note"]), fontsize=10.2, color="#6b6470")
        if eye_comparison:
            fig.text(0.07, 0.552, "Left vs right eye signal", fontsize=12, weight="bold", color="#1f1b24")
            fig.text(
                0.07,
                0.526,
                _wrapped(
                    f"{eye_comparison['summary']} Left eye: {eye_comparison['left_signal']}%. "
                    f"Right eye: {eye_comparison['right_signal']}%. {eye_comparison['note']}"
                ),
                fontsize=9.8,
                color="#3f3948",
            )

        left_ax = fig.add_axes([0.08, 0.335, 0.36, 0.2])
        left_ax.imshow(_decode_base64_png(left_focus["image"]))
        left_ax.axis("off")
        left_ax.set_title("Left eye Grad-CAM", fontsize=11, weight="bold")

        right_ax = fig.add_axes([0.56, 0.335, 0.36, 0.2])
        right_ax.imshow(_decode_base64_png(right_focus["image"]))
        right_ax.axis("off")
        right_ax.set_title("Right eye Grad-CAM", fontsize=11, weight="bold")

        fig.text(
            0.08,
            0.298,
            _wrapped(
                f"Left eye: {left_focus.get('description', left_focus['note'])}"
            ),
            fontsize=9.8,
            color="#3f3948",
        )
        fig.text(
            0.56,
            0.298,
            _wrapped(
                f"Right eye: {right_focus.get('description', right_focus['note'])}"
            ),
            fontsize=9.8,
            color="#3f3948",
        )

        fig.text(0.07, 0.235, "Diet plan", fontsize=12, weight="bold", color="#1f1b24")
        fig.text(0.07, 0.112, _plan_lines(result["plans"]["diet"]), fontsize=9.8, color="#3f3948")
        fig.text(0.53, 0.235, "Workout plan", fontsize=12, weight="bold", color="#1f1b24")
        fig.text(0.53, 0.112, _plan_lines(result["plans"]["workout"]), fontsize=9.8, color="#3f3948")

        pdf.savefig(fig)
        plt.close(fig)

        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor("#f7f2ea")

        fig2.text(0.07, 0.95, "Model Evaluation Snapshot", fontsize=20, weight="bold", color="#1f1b24")
        fig2.text(
            0.07,
            0.918,
            "These plots come from the held-out test split used after training the bilateral EfficientNet-B3 model.",
            fontsize=10,
            color="#5d5663",
        )

        fig2.text(
            0.07,
            0.874,
            (
                f"Accuracy {metrics['accuracy']}%   Precision {metrics['precision']}%   "
                f"Recall {metrics['recall']}%   F1 {metrics['f1']}%   ROC-AUC {metrics['roc_auc']}%"
            ),
            fontsize=11,
            weight="bold",
            color="#1f1b24",
        )
        fig2.text(
            0.07,
            0.848,
            f"Test cases: {metrics['negative_cases']} lower-risk labels and {metrics['positive_cases']} higher-risk labels",
            fontsize=10,
            color="#5d5663",
        )
        cm_ax = fig2.add_axes([0.08, 0.45, 0.38, 0.32])
        cm_ax.imshow(_decode_base64_png(plots["confusion_matrix"]))
        cm_ax.axis("off")

        roc_ax = fig2.add_axes([0.54, 0.45, 0.38, 0.32])
        roc_ax.imshow(_decode_base64_png(plots["roc_curve"]))
        roc_ax.axis("off")

        fig2.text(0.07, 0.38, _wrapped(evaluation["notes"]["confusion_matrix"]), fontsize=10.2, color="#3f3948")
        fig2.text(0.07, 0.35, _wrapped(evaluation["notes"]["roc_curve"]), fontsize=10.2, color="#3f3948")
        risk_note_y = 0.32
        caveat_y = 0.265
        fig2.text(0.07, risk_note_y, _wrapped(evaluation["notes"]["risk_band_note"]), fontsize=10.2, color="#3f3948")
        fig2.text(
            0.07,
            caveat_y,
            _wrapped(
                "Interpretation caveat: the PDF summarizes an AI-assisted retinal screening output and should be read alongside real clinical history, examination, and standard cardiovascular workup."
            ),
            fontsize=10.2,
            color="#6b6470",
        )

        pdf.savefig(fig2)
        plt.close(fig2)

    buffer.seek(0)
    return buffer.getvalue()
