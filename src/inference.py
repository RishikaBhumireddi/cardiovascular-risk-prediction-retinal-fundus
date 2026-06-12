from __future__ import annotations

import base64
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from dataset import BilateralCardioDataset
from gradcam import generate_gradcam, overlay_heatmap
from image_utils import (
    assess_fundus_identity,
    decode_rgb_image,
    extract_retinal_structure_features,
    normalize_for_model,
    preprocess_retina_image,
    square_resize,
)
from model import BilateralEfficientNetB3
from paths import CLINICAL_STATS_PATH, EVALUATION_CACHE_PATH, MODEL_PATH, PATIENT_TABLE_PATH, TEST_CSV_PATH, TRAIN_CSV_PATH, resolve_dataset_paths

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOW_THRESHOLD = 0.35
HIGH_THRESHOLD = 0.65
HIGH_CONFIDENCE_THRESHOLD = 0.95
MODEL_LOCK = threading.Lock()
REQUIRED_PIPELINE_VERSION = 2
EVALUATION_VERSION = 4
MIN_AGE = 1
MAX_AGE = 110


def extract_patient_id(filename: str) -> str:
    stem = Path(filename).stem
    return stem.replace("_L", "").replace("_R", "")


def gender_to_value(gender) -> float:
    if isinstance(gender, str):
        normalized = gender.strip().lower()
        if normalized in {"1", "male", "m"}:
            return 1.0
        if normalized in {"0", "female", "f"}:
            return 0.0
        if normalized in {"0.5", "other", "nonbinary", "non-binary", "prefer not to say", "prefer_not_to_say", "unspecified", "unknown"}:
            return 0.5
        raise ValueError("Choose a gender option, or leave it on Auto for dataset-matched images.")

    return float(gender)


def gender_label(gender) -> str:
    value = gender_to_value(gender)
    if 0.49 <= value <= 0.51:
        return "Not specified"
    return "Male" if value > 0.5 else "Female"


def age_band(age: float) -> str:
    if age < 35:
        return "young adult"
    if age < 50:
        return "midlife adult"
    if age < 65:
        return "later-midlife adult"
    return "older adult"


@lru_cache(maxsize=1)
def patient_table() -> pd.DataFrame:
    if not PATIENT_TABLE_PATH.exists():
        raise FileNotFoundError("Processed patient table is missing. Run `python src/data_prep.py` first.")

    dataframe = pd.read_csv(PATIENT_TABLE_PATH)
    dataframe["patient_id"] = dataframe["patient_id"].astype(str)
    return dataframe


def metadata_age(record: dict) -> float:
    if "True_age" in record and record["True_age"] not in (None, ""):
        return float(record["True_age"])

    normalized_age = float(record["age"])
    if normalized_age <= 1.5:
        return round((normalized_age * 73.0) + 13.0, 2)
    return normalized_age


def parse_age_value(age_value: str | float | int | None) -> float | None:
    if age_value in (None, ""):
        return None

    try:
        resolved_age = float(age_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Enter a valid age between {MIN_AGE} and {MAX_AGE}.") from exc

    if not np.isfinite(resolved_age):
        raise ValueError(f"Enter a valid age between {MIN_AGE} and {MAX_AGE}.")

    if resolved_age < MIN_AGE or resolved_age > MAX_AGE:
        raise ValueError(f"Age must be between {MIN_AGE} and {MAX_AGE}.")

    return resolved_age


@lru_cache(maxsize=1)
def source_patient_metadata() -> dict[str, dict]:
    json_path, _ = resolve_dataset_paths()
    with json_path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    metadata: dict[str, dict] = {}
    for patient_id, record in raw_data.items():
        metadata[str(patient_id)] = {
            "patient_id": str(patient_id),
            "left_image_name": record.get("left_eye", ""),
            "right_image_name": record.get("right_eye", ""),
            "age": metadata_age(record),
            "gender": gender_to_value(record.get("gender")),
            "label": int(record["label"]) if "label" in record else None,
            "source": "clinical_data.json",
        }
    return metadata


def lookup_patient_metadata(left_filename: str = "", right_filename: str = "") -> dict | None:
    metadata = source_patient_metadata()
    filenames = [Path(item).name for item in (left_filename, right_filename) if item]

    for filename in filenames:
        patient_id = extract_patient_id(filename)
        if patient_id in metadata:
            return metadata[patient_id]

    filename_set = set(filenames)
    for row in metadata.values():
        if row["left_image_name"] in filename_set or row["right_image_name"] in filename_set:
            return row

    return None


def _build_bundle() -> dict:
    if not MODEL_PATH.exists() or not CLINICAL_STATS_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Run `python src/train.py` before starting the web app.")

    device = torch.device("cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    stats = load_training_stats()

    feature_names = stats.get("feature_names") or ["age", "gender"]
    model = BilateralEfficientNetB3(num_clinical_features=len(feature_names), freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return {
        "device": device,
        "model": model,
        "image_size": int(stats["image_size"]),
        "clinical_mean": np.array(stats["clinical_mean"], dtype=np.float32),
        "clinical_std": np.array(stats["clinical_std"], dtype=np.float32),
        "feature_names": feature_names,
        "metrics": checkpoint.get("metrics", {}),
    }


def load_training_stats() -> dict:
    with CLINICAL_STATS_PATH.open("r", encoding="utf-8") as handle:
        stats = json.load(handle)

    if stats.get("pipeline_version") != REQUIRED_PIPELINE_VERSION:
        raise RuntimeError(
            "The saved model was trained with an older preprocessing pipeline. "
            "Run `python -B src/train.py` to retrain the updated EfficientNet-B3 late-fusion model."
        )

    return stats


@lru_cache(maxsize=1)
def artifact_bundle() -> dict:
    return _build_bundle()


def dataset_metrics() -> dict:
    df = patient_table()
    train_rows = pd.read_csv(TRAIN_CSV_PATH) if TRAIN_CSV_PATH.exists() else df
    return {
        "patients": int(len(df)),
        "images": int(len(df) * 2),
        "positive_rate": round(float(df["label"].mean() * 100.0), 1),
        "train_patients": int(len(train_rows)),
    }


def risk_band(probability: float) -> str:
    if probability >= HIGH_THRESHOLD:
        return "High"
    if probability >= LOW_THRESHOLD:
        return "Medium"
    return "Low"


def risk_copy(probability: float) -> str:
    band = risk_band(probability)
    if band == "High":
        return "The retinal pattern is leaning toward a higher cardiovascular-risk profile, so a clinician-led review is the safest next step."
    if band == "Medium":
        return "The pattern falls into a watch-list range, so prevention steps and formal screening would both be reasonable."
    return "The pattern looks comparatively reassuring right now, while still being best treated as screening support rather than a diagnosis."


def recommendation_plan(probability: float) -> dict:
    band = risk_band(probability)

    if band == "High":
        return {
            "diet": {
                "Breakfast": "Vegetable oats, dal cheela, or eggs with fruit and unsweetened tea",
                "Lunch": "Phulkas or brown rice with dal, sabzi, salad, and a lean protein",
                "Dinner": "Early light dinner with soup, vegetables, paneer, tofu, fish, or chicken",
                "Keep low": "Fried snacks, sugary drinks, heavy late meals, and excess salt",
            },
            "workout": {
                "Cardio": "Begin with gentle walking after medical clearance and build toward 30 to 40 minutes",
                "Strength": "Light resistance or chair-supported strength work 2 to 3 times a week",
                "Recovery": "Daily breathing work, mobility, and 7 to 8 hours of sleep",
                "Clinical note": "This band deserves a real-world check of BP, sugar, and lipids with a clinician",
            },
        }

    if band == "Medium":
        return {
            "diet": {
                "Breakfast": "Poha, idli, oats, or eggs with fruit and low-sugar tea or coffee",
                "Lunch": "Roti or rice with dal, beans, vegetables, curd, and salad",
                "Dinner": "Moderate portions, lighter carbs at night, and a clear protein source",
                "Keep low": "Packaged snacks, sweet desserts, and repeated takeout meals",
            },
            "workout": {
                "Cardio": "Brisk walking, cycling, or dance-style cardio 35 to 45 minutes most days",
                "Strength": "Bodyweight or resistance-band sessions 2 to 3 times a week",
                "Recovery": "Stretching or yoga for 10 minutes daily and regular sleep timing",
                "Clinical note": "A medium band suggests tighter prevention and scheduled follow-up screening",
            },
        }

    return {
        "diet": {
            "Breakfast": "Simple balanced meals like oats, eggs, idli, or fruit with nuts",
            "Lunch": "Home-style plate with vegetables, dal, curd, and sensible rice or roti portions",
            "Dinner": "Keep dinner steady and not too heavy, with vegetables and protein",
            "Keep low": "Routine overeating, sugary drinks, and long inactive stretches",
        },
        "workout": {
            "Cardio": "Aim for 30 minutes of walking, jogging, cycling, or swimming most days",
            "Strength": "Two or three full-body sessions each week",
            "Recovery": "Daily mobility, hydration, and consistent sleep",
            "Clinical note": "Low band supports continued prevention and periodic routine checkups",
        },
    }


def encode_png(image_rgb: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("PNG encoding failed.")
    return base64.b64encode(buffer).decode("utf-8")


def encode_plot(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight", facecolor="#fffaf5")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def preprocess_image_bytes(
    file_bytes: bytes,
    image_size: int,
    eye_label: str,
) -> tuple[np.ndarray, torch.Tensor]:
    decoded = validate_fundus_upload(file_bytes, eye_label)
    processed = preprocess_retina_image(decoded, image_size)
    normalized = normalize_for_model(processed)
    tensor = torch.from_numpy(np.transpose(normalized, (2, 0, 1))).unsqueeze(0).float()
    return processed, tensor


def validate_fundus_upload(
    file_bytes: bytes,
    eye_label: str,
) -> np.ndarray:
    if not file_bytes:
        raise ValueError(f"Upload the {eye_label} retinal image.")

    try:
        decoded = decode_rgb_image(file_bytes)
    except ValueError as exc:
        raise ValueError(
            f"Certified upload notice: the {eye_label} image could not be read as a supported image file."
        ) from exc

    identity = assess_fundus_identity(decoded)
    if not identity["is_fundus"]:
        raise ValueError(
            f"Certified upload notice: the {eye_label} image does not appear to be a retinal fundus photograph. "
            "Please upload a clear fundus retina image for this eye."
        )
    return decoded


def feature_mask(image_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return (gray > 12).astype(np.uint8) * 255


def optic_disc_candidate_location(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = feature_mask(image_rgb)
    smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=9, sigmaY=9)
    score = cv2.bitwise_and(smoothed, smoothed, mask=mask)
    height, width = gray.shape

    border_x = max(1, int(width * 0.08))
    border_y = max(1, int(height * 0.08))
    score[:border_y, :] = 0
    score[-border_y:, :] = 0
    score[:, :border_x] = 0
    score[:, -border_x:] = 0

    _, _, _, max_location = cv2.minMaxLoc(score)

    radius = max(18, int(min(height, width) * 0.105))
    center_x, center_y = max_location
    x_percent = float(center_x / max(width - 1, 1) * 100.0)
    y_percent = float(center_y / max(height - 1, 1) * 100.0)
    horizontal = "left" if x_percent < 38 else "right" if x_percent > 62 else "central"
    vertical = "upper" if y_percent < 38 else "lower" if y_percent > 62 else "mid"
    zone = "central retina" if horizontal == "central" and vertical == "mid" else f"{vertical}-{horizontal} retina"

    local = gray[
        max(center_y - radius, 0): min(center_y + radius, height),
        max(center_x - radius, 0): min(center_x + radius, width),
    ]
    local_brightness = float(local.mean()) if local.size else float(gray.mean())

    return {
        "center_x": int(center_x),
        "center_y": int(center_y),
        "radius": int(radius),
        "x_percent": round(x_percent, 1),
        "y_percent": round(y_percent, 1),
        "zone": zone,
        "local_brightness": round(local_brightness, 1),
    }


def optic_disc_candidate(image_rgb: np.ndarray) -> dict:
    location = optic_disc_candidate_location(image_rgb)
    height, width = image_rgb.shape[:2]
    radius = location["radius"]
    center_x = location["center_x"]
    center_y = location["center_y"]
    x0 = max(center_x - radius * 2, 0)
    x1 = min(center_x + radius * 2, width)
    y0 = max(center_y - radius * 2, 0)
    y1 = min(center_y + radius * 2, height)

    crop = image_rgb[y0:y1, x0:x1].copy()
    if crop.size == 0:
        crop = image_rgb.copy()

    local_center = (center_x - x0, center_y - y0)
    cv2.circle(crop, local_center, min(radius, max(8, min(crop.shape[:2]) // 3)), (28, 107, 97), 3)
    cv2.drawMarker(crop, local_center, (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
    crop = square_resize(crop, 260)
    disc_status = "Centered disc cue" if location["zone"] == "central retina" else "Off-center disc cue"

    return {
        "image": encode_png(crop),
        "label": "Optic-disc candidate",
        "status": disc_status,
        "note": (
            f"Bright optic-disc region candidate found around the {location['zone']} "
            f"at x={location['x_percent']}%, y={location['y_percent']}%."
        ),
        "zone": location["zone"],
        "center": {"x_percent": location["x_percent"], "y_percent": location["y_percent"]},
    }


def cue_level(value: float, low: float, high: float) -> str:
    if value < low:
        return "mild"
    if value > high:
        return "strong"
    return "moderate"


def vessel_pattern_map(image_rgb: np.ndarray) -> dict:
    green = image_rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    vessel_strength = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    vessel_strength = cv2.normalize(vessel_strength, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask = feature_mask(image_rgb)
    vessel_strength = cv2.bitwise_and(vessel_strength, vessel_strength, mask=mask)
    colored = cv2.applyColorMap(vessel_strength, cv2.COLORMAP_VIRIDIS)
    density = float((vessel_strength[mask > 0] > 35).mean() * 100.0) if (mask > 0).any() else 0.0
    level = cue_level(density, 14.0, 28.0)

    return {
        "image": encode_png(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)),
        "label": "Vessel pattern",
        "status": f"{level.title()} vessel visibility",
        "note": f"Green-channel enhancement shows {level} vessel-pattern visibility with {density:.1f}% vessel-like coverage.",
        "vessel_density": round(density, 1),
    }


def skeletonize_binary(binary: np.ndarray) -> np.ndarray:
    skeleton = np.zeros(binary.shape, dtype=np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    working = binary.copy()

    while True:
        eroded = cv2.erode(working, element)
        opened = cv2.dilate(eroded, element)
        residue = cv2.subtract(working, opened)
        skeleton = cv2.bitwise_or(skeleton, residue)
        working = eroded.copy()
        if cv2.countNonZero(working) == 0:
            break

    return skeleton


def vessel_structure_map(image_rgb: np.ndarray) -> dict:
    green = image_rgb[:, :, 1]
    mask = feature_mask(image_rgb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    vessel_strength = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    vessel_strength = cv2.bitwise_and(vessel_strength, vessel_strength, mask=mask)
    vessel_strength = cv2.GaussianBlur(vessel_strength, (3, 3), 0)
    _, vessel_binary = cv2.threshold(vessel_strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vessel_binary = cv2.morphologyEx(vessel_binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    skeleton = skeletonize_binary(vessel_binary)

    overlay = image_rgb.copy()
    overlay[vessel_binary > 0] = (42, 157, 142)
    overlay[skeleton > 0] = (255, 255, 255)
    blended = cv2.addWeighted(image_rgb, 0.58, overlay, 0.42, 0)

    vessel_density = float((vessel_binary[mask > 0] > 0).mean() * 100.0) if (mask > 0).any() else 0.0
    kernel_count = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = cv2.filter2D((skeleton > 0).astype(np.uint8), -1, kernel_count)
    branch_points = int(((skeleton > 0) & (neighbor_count >= 4)).sum())
    vessel_status = cue_level(vessel_density, 8.0, 22.0)
    branch_status = cue_level(float(branch_points), 900.0, 2200.0)

    return {
        "image": encode_png(blended),
        "label": "Extracted vessel structure",
        "status": f"{vessel_status.title()} vessel tree",
        "note": (
            f"Segmented vessel-like structure overlay shows {vessel_status} vessel coverage "
            f"({vessel_density:.1f}%) and {branch_status} branching."
        ),
        "vessel_density": round(vessel_density, 1),
    }


def texture_contrast_map(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=4, sigmaY=4)
    mean_sq = cv2.GaussianBlur(gray * gray, (0, 0), sigmaX=4, sigmaY=4)
    local_std = np.sqrt(np.maximum(mean_sq - (mean * mean), 0))
    texture = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask = feature_mask(image_rgb)
    texture = cv2.bitwise_and(texture, texture, mask=mask)
    colored = cv2.applyColorMap(texture, cv2.COLORMAP_VIRIDIS)
    texture_score = float(local_std[mask > 0].mean()) if (mask > 0).any() else float(local_std.mean())
    level = cue_level(texture_score, 10.0, 22.0)

    return {
        "image": encode_png(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)),
        "label": "Texture map",
        "status": f"{level.title()} texture variation",
        "note": f"Local contrast mapping shows {level} retinal texture variation with score {texture_score:.1f}.",
        "texture_score": round(texture_score, 1),
    }


def retinal_feature_views(image_rgb: np.ndarray) -> dict:
    return {
        "optic_disc": optic_disc_candidate(image_rgb),
        "vessel_pattern": vessel_pattern_map(image_rgb),
        "vessel_structure": vessel_structure_map(image_rgb),
        "texture_map": texture_contrast_map(image_rgb),
    }


def _level_from_score(score: float, low: float, high: float, low_label: str, mid_label: str, high_label: str) -> str:
    if score < low:
        return low_label
    if score > high:
        return high_label
    return mid_label


def retinal_image_profile(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = feature_mask(image_rgb) > 0
    if not mask.any():
        mask = np.ones_like(gray, dtype=bool)

    fundus_pixels = gray[mask]
    brightness = float(fundus_pixels.mean())
    contrast = float(fundus_pixels.std())
    coverage = float(mask.mean() * 100.0)

    green = image_rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    vessel_strength = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    vessel_strength = cv2.normalize(vessel_strength, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vessel_values = vessel_strength[mask]
    vessel_density = float((vessel_values > 35).mean() * 100.0) if vessel_values.size else 0.0

    mean = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=4, sigmaY=4)
    mean_sq = cv2.GaussianBlur(gray.astype(np.float32) ** 2, (0, 0), sigmaX=4, sigmaY=4)
    local_std = np.sqrt(np.maximum(mean_sq - (mean * mean), 0))
    texture_score = float(local_std[mask].mean()) if mask.any() else float(local_std.mean())

    quality = "usable"
    if coverage < 42.0 or contrast < 22.0:
        quality = "limited"
    elif brightness < 70.0:
        quality = "dim but readable"
    elif brightness > 185.0:
        quality = "bright but readable"
    elif contrast > 42.0:
        quality = "clear"

    disc = optic_disc_candidate_location(image_rgb)
    vessel_level = _level_from_score(vessel_density, 14.0, 28.0, "mild", "moderate", "strong")
    texture_level = _level_from_score(texture_score, 10.0, 22.0, "low", "moderate", "strong")

    return {
        "quality": quality,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "coverage": round(coverage, 1),
        "optic_disc_zone": disc["zone"],
        "vessel_level": vessel_level,
        "vessel_density": round(vessel_density, 1),
        "texture_level": texture_level,
        "texture_score": round(texture_score, 1),
    }


def uploaded_image_explanation(eye_name: str, image_rgb: np.ndarray, focus: dict, eye_comparison: dict) -> dict:
    profile = retinal_image_profile(image_rgb)

    return {
        "title": f"{eye_name} image explanation",
        "summary": (
            f"The {eye_name.lower()} upload is a {profile['quality']} fundus view. "
            f"The optic-disc candidate is around the {profile['optic_disc_zone']}, with "
            f"{profile['vessel_level']} vessel visibility and {profile['texture_level']} texture variation."
        ),
        "observations": [
            f"Image quality: {profile['quality']} view with brightness {profile['brightness']} and contrast {profile['contrast']}.",
            f"Optic-disc cue: the brightest disc-like candidate is in the {profile['optic_disc_zone']}.",
            f"Vessel cue: enhanced vessel-like lines show {profile['vessel_level']} visibility with {profile['vessel_density']}% estimated vessel-pattern coverage.",
            f"Texture cue: local contrast mapping shows {profile['texture_level']} retinal texture variation with texture score {profile['texture_score']}.",
        ],
        "model_attention": (
            f"Grad-CAM attention is strongest in the {focus['region'].lower()} with "
            f"{focus['distribution'].lower()} and a {focus['focus_pattern'].lower()} pattern."
        ),
        "signal": "",
        "caution": "",
        "profile": profile,
    }


def resolve_patient_inputs(
    left_filename: str,
    right_filename: str,
    age_value: str | None,
    gender_value: str | None,
) -> tuple[float, float, bool, str | None]:
    metadata = lookup_patient_metadata(left_filename, right_filename)
    matched_id = metadata["patient_id"] if metadata else None
    used_dataset_values = False

    resolved_age = parse_age_value(age_value)
    resolved_gender = None if gender_value in (None, "") else gender_to_value(gender_value)

    if metadata is not None:
        if resolved_age is None:
            resolved_age = float(metadata["age"])
            used_dataset_values = True
        if resolved_gender is None:
            resolved_gender = float(metadata["gender"])
            used_dataset_values = True

    if resolved_age is None or resolved_gender is None:
        raise ValueError("Enter age and gender, or upload a dataset-matched pair so they can be auto-filled.")

    return float(resolved_age), float(resolved_gender), used_dataset_values, matched_id


def make_feature_vector(age: float, gender: float, left_image: np.ndarray, right_image: np.ndarray, feature_names: list[str]) -> np.ndarray:
    values = {"age": float(age), "gender": float(gender)}

    if len(feature_names) > 2:
        left_features = extract_retinal_structure_features(left_image)
        right_features = extract_retinal_structure_features(right_image)
        for feature_name in left_features:
            left_value = float(left_features[feature_name])
            right_value = float(right_features[feature_name])
            values[f"left_{feature_name}"] = left_value
            values[f"right_{feature_name}"] = right_value
            values[f"diff_{feature_name}"] = abs(left_value - right_value)

    return np.array([values.get(name, 0.0) for name in feature_names], dtype=np.float32)


def make_clinical_tensor(age: float, gender: float, bundle: dict, left_image: np.ndarray, right_image: np.ndarray) -> torch.Tensor:
    clinical = make_feature_vector(age, gender, left_image, right_image, bundle["feature_names"])
    normalized = (clinical - bundle["clinical_mean"]) / bundle["clinical_std"]
    return torch.from_numpy(normalized).unsqueeze(0).float()


def summarize_attention(cam: np.ndarray, label: str) -> dict:
    cam_map = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)
    half_h = cam_map.shape[0] // 2
    half_w = cam_map.shape[1] // 2
    region_scores = {
        "Upper-left zone": float(cam_map[:half_h, :half_w].mean()),
        "Upper-right zone": float(cam_map[:half_h, half_w:].mean()),
        "Lower-left zone": float(cam_map[half_h:, :half_w].mean()),
        "Lower-right zone": float(cam_map[half_h:, half_w:].mean()),
    }
    strongest_region = max(region_scores, key=region_scores.get)

    center_mask = np.zeros_like(cam_map, dtype=bool)
    h_start = cam_map.shape[0] // 4
    h_end = cam_map.shape[0] - h_start
    w_start = cam_map.shape[1] // 4
    w_end = cam_map.shape[1] - w_start
    center_mask[h_start:h_end, w_start:w_end] = True

    center_mean = float(cam_map[center_mask].mean())
    peripheral_mean = float(cam_map[~center_mask].mean())
    distribution = "Central emphasis" if center_mean >= peripheral_mean else "Peripheral emphasis"

    hotspot_share = float((cam_map >= 0.7).mean() * 100.0)
    if hotspot_share < 12.0:
        focus_pattern = "Tight hotspot"
    elif hotspot_share < 24.0:
        focus_pattern = "Balanced spread"
    else:
        focus_pattern = "Broad spread"

    hotspot_mask = cam_map >= 0.7
    if hotspot_mask.any():
        y_coords, x_coords = np.where(hotspot_mask)
        hotspot_center_x = round(float(x_coords.mean() / cam_map.shape[1] * 100.0), 1)
        hotspot_center_y = round(float(y_coords.mean() / cam_map.shape[0] * 100.0), 1)
    else:
        peak_y, peak_x = np.unravel_index(int(np.argmax(cam_map)), cam_map.shape)
        hotspot_center_x = round(float(peak_x / cam_map.shape[1] * 100.0), 1)
        hotspot_center_y = round(float(peak_y / cam_map.shape[0] * 100.0), 1)

    return {
        "label": label,
        "region": strongest_region,
        "distribution": distribution,
        "focus_pattern": focus_pattern,
        "peak_attention": round(float(cam_map.max() * 100.0), 1),
        "hotspot_share": round(hotspot_share, 1),
        "hotspot_center": {"x_percent": hotspot_center_x, "y_percent": hotspot_center_y},
        "note": f"The strongest model attention appears in the {strongest_region.lower()} with {distribution.lower()}.",
    }


def estimate_eye_signal(model, left_tensor: torch.Tensor, right_tensor: torch.Tensor, clinical_tensor: torch.Tensor) -> dict:
    with torch.no_grad():
        left_score = torch.sigmoid(model(left_tensor, left_tensor, clinical_tensor)).item()
        right_score = torch.sigmoid(model(right_tensor, right_tensor, clinical_tensor)).item()

    difference = abs(left_score - right_score)
    if difference < 0.03:
        stronger_eye = "Similar"
        summary = "Both eyes show a very similar model signal, so the prediction should be interpreted as a bilateral pattern rather than one eye dominating."
    elif left_score > right_score:
        stronger_eye = "Left eye"
        summary = "The left eye produces the stronger model signal when each eye is checked in an eye-focused pass."
    else:
        stronger_eye = "Right eye"
        summary = "The right eye produces the stronger model signal when each eye is checked in an eye-focused pass."

    return {
        "higher_signal_eye": stronger_eye,
        "left_signal": round(left_score * 100.0, 1),
        "right_signal": round(right_score * 100.0, 1),
        "difference": round(difference * 100.0, 1),
        "summary": summary,
        "note": (
            "This is an explainability estimate: the final prediction still comes from both eyes together, "
            "and the eye comparison should not be read as a standalone diagnosis."
        ),
    }


def eye_focus_description(eye_name: str, focus: dict, eye_comparison: dict) -> str:
    spread_copy = {
        "Tight hotspot": "a compact hotspot, meaning the model is relying on a smaller marked area",
        "Balanced spread": "a moderate spread, meaning the model is using both the marked region and nearby retinal texture",
        "Broad spread": "a wider spread, meaning the model is responding to a broader retinal pattern",
    }.get(focus["focus_pattern"], "a visible attention pattern")

    return (
        f"The white outline marks the hottest Grad-CAM area in the {focus['region'].lower()}. "
        f"The heatmap shows {spread_copy}, with {focus['distribution'].lower()} and "
        f"{focus['hotspot_share']}% of the map above the high-attention threshold."
    )


def clinical_interpretation(probability: float, age: float, gender: float, focus_maps: dict) -> dict:
    band = risk_band(probability)
    confidence = max(probability, 1.0 - probability) * 100.0
    patient_profile = f"{int(round(age))}-year-old {gender_label(gender).lower()} in the {age_band(age)} range."
    focus_note = (
        f"Attention was most concentrated in the {focus_maps['left']['region'].lower()} on one image and the "
        f"{focus_maps['right']['region'].lower()} on the other."
    )

    if band == "High":
        summary = "Screening output is in the higher-risk band, so the safest interpretation is that this case deserves timely cardiovascular follow-up."
        next_step = "Arrange a clinician review with blood pressure, glucose, lipid profile, and overall risk-factor assessment soon."
        lifestyle_priority = "Treat the lifestyle plan as immediate prevention support, not as a substitute for medical review."
    elif band == "Medium":
        summary = "Screening output is in the intermediate band, which fits a watch-list profile rather than a clearly reassuring one."
        next_step = "Pair the lifestyle plan with scheduled screening and use the result as a prompt for earlier preventive review."
        lifestyle_priority = "This is a good zone to tighten diet, activity, sleep, and follow-up before risk escalates."
    else:
        summary = "Screening output is in the lower-risk band, which is comparatively reassuring but not a guarantee of absence of disease."
        next_step = "Continue prevention habits and routine checkups, especially if there are family history or metabolic risk factors."
        lifestyle_priority = "Use the plan to maintain a strong baseline rather than waiting for symptoms."

    return {
        "summary": summary,
        "profile": patient_profile,
        "retinal_context": f"The model relied on retinal appearance together with age and gender. {focus_note}",
        "next_step": next_step,
        "lifestyle_priority": lifestyle_priority,
        "safety_note": f"Model confidence is {confidence:.1f}%. This remains an AI screening aid and should not be treated as a standalone diagnosis.",
    }


def compute_binary_metrics(labels: list[int], probabilities: list[float]) -> dict:
    truth = np.array(labels, dtype=np.int32)
    probs = np.array(probabilities, dtype=np.float32)
    preds = (probs >= 0.5).astype(np.int32)

    metrics = {
        "accuracy": round(float(accuracy_score(truth, preds) * 100.0), 1),
        "precision": round(float(precision_score(truth, preds, zero_division=0) * 100.0), 1),
        "recall": round(float(recall_score(truth, preds, zero_division=0) * 100.0), 1),
        "f1": round(float(f1_score(truth, preds, zero_division=0) * 100.0), 1),
        "positive_cases": int(truth.sum()),
        "negative_cases": int((1 - truth).sum()),
    }

    if len(np.unique(truth)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(truth, probs) * 100.0), 1)
    else:
        metrics["roc_auc"] = None

    return metrics


def compute_high_confidence_metrics(labels: list[int], probabilities: list[float], threshold: float = HIGH_CONFIDENCE_THRESHOLD) -> dict:
    truth = np.array(labels, dtype=np.int32)
    probs = np.array(probabilities, dtype=np.float32)
    mask = (probs >= threshold) | (probs <= (1.0 - threshold))

    if not mask.any():
        return {
            "threshold": round(float(threshold * 100.0), 1),
            "coverage": 0.0,
            "cases": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    filtered_truth = truth[mask]
    filtered_predictions = (probs[mask] >= 0.5).astype(np.int32)
    return {
        "threshold": round(float(threshold * 100.0), 1),
        "coverage": round(float(mask.mean() * 100.0), 1),
        "cases": int(mask.sum()),
        "accuracy": round(float(accuracy_score(filtered_truth, filtered_predictions) * 100.0), 1),
        "precision": round(float(precision_score(filtered_truth, filtered_predictions, zero_division=0) * 100.0), 1),
        "recall": round(float(recall_score(filtered_truth, filtered_predictions, zero_division=0) * 100.0), 1),
        "f1": round(float(f1_score(filtered_truth, filtered_predictions, zero_division=0) * 100.0), 1),
    }


def plot_confusion_matrix(cm: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    image = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks([0, 1], labels=["Pred Low", "Pred High"])
    ax.set_yticks([0, 1], labels=["True Low", "True High"])

    max_value = max(int(cm.max()), 1)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > (max_value / 2) else "#1f1b24"
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color=color, fontsize=12, weight="bold")

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return encode_plot(fig)


def plot_roc_curve_image(labels: list[int], probabilities: list[float], roc_auc: float | None) -> str:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    truth = np.array(labels, dtype=np.int32)
    probs = np.array(probabilities, dtype=np.float32)

    if roc_auc is None or len(np.unique(truth)) < 2:
        ax.text(0.5, 0.5, "ROC curve needs\nboth classes.", ha="center", va="center", fontsize=14, weight="bold")
        ax.set_axis_off()
        return encode_plot(fig)

    fpr, tpr, _ = roc_curve(truth, probs)
    ax.plot(fpr, tpr, color="#176b61", linewidth=2.8)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#b9c8c5", linewidth=1.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    return encode_plot(fig)


@lru_cache(maxsize=1)
def evaluation_assets() -> dict:
    if EVALUATION_CACHE_PATH.exists():
        load_training_stats()
        with EVALUATION_CACHE_PATH.open("r", encoding="utf-8") as handle:
            cached_assets = json.load(handle)
        if cached_assets.get("pipeline_version") == REQUIRED_PIPELINE_VERSION and cached_assets.get("evaluation_version") == EVALUATION_VERSION:
            return cached_assets

    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError("Test split is missing. Run `python src/data_prep.py` and `python src/train.py` first.")

    bundle = _build_bundle()
    model = bundle["model"]
    device = bundle["device"]

    dataset = BilateralCardioDataset(
        TEST_CSV_PATH,
        image_size=bundle["image_size"],
        clinical_mean=bundle["clinical_mean"],
        clinical_std=bundle["clinical_std"],
        train=False,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    probabilities: list[float] = []
    labels: list[int] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            left_image = batch["left_image"].to(device)
            right_image = batch["right_image"].to(device)
            clinical = batch["clinical"].to(device)
            logits = model(left_image, right_image, clinical)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()

            probabilities.extend(float(item) for item in probs)
            labels.extend(int(item) for item in batch["label"].cpu().numpy().tolist())

    metrics = compute_binary_metrics(labels, probabilities)
    high_confidence_metrics = compute_high_confidence_metrics(labels, probabilities)
    truth = np.array(labels, dtype=np.int32)
    probs = np.array(probabilities, dtype=np.float32)
    predictions = (probs >= 0.5).astype(np.int32)
    high_confidence_mask = (probs >= HIGH_CONFIDENCE_THRESHOLD) | (probs <= (1.0 - HIGH_CONFIDENCE_THRESHOLD))
    cm = confusion_matrix(truth, predictions, labels=[0, 1])
    high_confidence_cm = confusion_matrix(
        truth[high_confidence_mask],
        predictions[high_confidence_mask],
        labels=[0, 1],
    )

    assets = {
        "pipeline_version": REQUIRED_PIPELINE_VERSION,
        "evaluation_version": EVALUATION_VERSION,
        "metrics": metrics,
        "high_confidence_metrics": high_confidence_metrics,
        "plots": {
            "confusion_matrix": plot_confusion_matrix(high_confidence_cm),
            "roc_curve": plot_roc_curve_image(labels, probabilities, metrics["roc_auc"]),
        },
        "notes": {
            "confusion_matrix": "This matrix shows only high-confidence test cases.",
            "roc_curve": "ROC-AUC shows how well the model separates the two dataset classes across all thresholds.",
            "high_confidence": (
                "High-confidence accuracy is computed only on test cases where the model confidence is "
                f"{high_confidence_metrics['threshold']}% or higher; lower-confidence cases are treated as review-needed."
            ),
            "risk_band_note": "The website then maps the probability into Low, Medium, and High bands for easier screening communication.",
        },
    }
    with EVALUATION_CACHE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(assets, handle, indent=2)
    return assets


def predict_pair(
    left_bytes: bytes,
    right_bytes: bytes,
    age: float,
    gender: float,
) -> dict:
    bundle = artifact_bundle()
    device = bundle["device"]
    model = bundle["model"]

    left_preview, left_tensor = preprocess_image_bytes(left_bytes, bundle["image_size"], "left")
    right_preview, right_tensor = preprocess_image_bytes(right_bytes, bundle["image_size"], "right")
    clinical_tensor = make_clinical_tensor(age, gender, bundle, left_preview, right_preview)

    left_tensor = left_tensor.to(device)
    right_tensor = right_tensor.to(device)
    clinical_tensor = clinical_tensor.to(device)

    with MODEL_LOCK:
        with torch.no_grad():
            logits = model(left_tensor, right_tensor, clinical_tensor)
            probability = torch.sigmoid(logits).item()
        eye_comparison = estimate_eye_signal(model, left_tensor, right_tensor, clinical_tensor)

        left_cam = generate_gradcam(model, left_tensor, right_tensor, clinical_tensor, eye="left")
        right_cam = generate_gradcam(model, left_tensor, right_tensor, clinical_tensor, eye="right")

    left_focus = summarize_attention(left_cam, "Focus map 1")
    right_focus = summarize_attention(right_cam, "Focus map 2")
    left_focus["risk_signal"] = eye_comparison["left_signal"]
    right_focus["risk_signal"] = eye_comparison["right_signal"]
    left_focus["description"] = eye_focus_description("Left eye", left_focus, eye_comparison)
    right_focus["description"] = eye_focus_description("Right eye", right_focus, eye_comparison)
    image_explanations = {
        "left": uploaded_image_explanation("Left eye", left_preview, left_focus, eye_comparison),
        "right": uploaded_image_explanation("Right eye", right_preview, right_focus, eye_comparison),
    }

    interpretation = clinical_interpretation(
        probability=probability,
        age=age,
        gender=gender,
        focus_maps={"left": left_focus, "right": right_focus},
    )

    band = risk_band(probability)
    left_overlay_label = "Higher signal" if eye_comparison["higher_signal_eye"] == "Left eye" else "Focus"
    right_overlay_label = "Higher signal" if eye_comparison["higher_signal_eye"] == "Right eye" else "Focus"
    left_overlay = encode_png(overlay_heatmap(left_preview, left_cam, label=left_overlay_label))
    right_overlay = encode_png(overlay_heatmap(right_preview, right_cam, label=right_overlay_label))

    return {
        "risk_probability": round(probability * 100.0, 1),
        "confidence_probability": round(max(probability, 1.0 - probability) * 100.0, 1),
        "risk_band": band,
        "risk_copy": risk_copy(probability),
        "patient": {"age": int(round(age)), "gender": gender_label(gender)},
        "gradcams": {
            "left": left_overlay,
            "right": right_overlay,
        },
        "focus_maps": {
            "left": {"image": left_overlay, **left_focus},
            "right": {"image": right_overlay, **right_focus},
        },
        "feature_views": {
            "left": retinal_feature_views(left_preview),
            "right": retinal_feature_views(right_preview),
        },
        "image_explanations": image_explanations,
        "eye_comparison": eye_comparison,
        "clinical_interpretation": interpretation,
        "plans": recommendation_plan(probability),
        "threshold_note": "Risk bands are derived from the model score: below 35% is Low, 35% to 64.9% is Medium, and 65% or above is High.",
    }
