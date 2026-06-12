from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "splits"
ARTIFACT_DIR = BASE_DIR / "artifacts"
LOCAL_JSON_PATH = PROCESSED_DIR / "clinical_data.json"
LOCAL_IMAGE_DIR = PROCESSED_DIR / "images"

PATIENT_TABLE_PATH = PROCESSED_DIR / "patients.csv"
TRAIN_CSV_PATH = SPLIT_DIR / "train.csv"
VAL_CSV_PATH = SPLIT_DIR / "val.csv"
TEST_CSV_PATH = SPLIT_DIR / "test.csv"

MODEL_PATH = ARTIFACT_DIR / "bilateral_efficientnet_b3.pt"
CLINICAL_STATS_PATH = ARTIFACT_DIR / "clinical_stats.json"
TRAINING_SUMMARY_PATH = ARTIFACT_DIR / "training_summary.json"
TRAINING_PROGRESS_PATH = ARTIFACT_DIR / "training_progress.json"
DATASET_SUMMARY_PATH = ARTIFACT_DIR / "dataset_summary.json"
EVALUATION_CACHE_PATH = ARTIFACT_DIR / "evaluation_assets.json"
IMAGE_QUALITY_REPORT_PATH = ARTIFACT_DIR / "image_quality_report.csv"
PATIENT_QUALITY_REPORT_PATH = ARTIFACT_DIR / "patient_quality_report.csv"

DOWNLOAD_JSON_PATH = Path(r"C:\Users\bhumi\Downloads\Fundus_CIMT_2903\clinical_data.json")
DOWNLOAD_IMAGE_DIR = Path(r"C:\Users\bhumi\Downloads\Fundus_CIMT_2903\Fundus_CIMT_2903 Dataset")
DEFAULT_JSON_PATH = LOCAL_JSON_PATH if LOCAL_JSON_PATH.exists() else DOWNLOAD_JSON_PATH
DEFAULT_IMAGE_DIR = LOCAL_IMAGE_DIR if LOCAL_IMAGE_DIR.exists() else DOWNLOAD_IMAGE_DIR


def ensure_project_dirs() -> None:
    for path in (DATA_DIR, PROCESSED_DIR, SPLIT_DIR, ARTIFACT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resolve_dataset_paths() -> tuple[Path, Path]:
    json_path = Path(os.getenv("CARDIO_JSON_PATH", str(DEFAULT_JSON_PATH)))
    image_dir = Path(os.getenv("CARDIO_IMAGE_DIR", str(DEFAULT_IMAGE_DIR)))

    if not json_path.exists():
        raise FileNotFoundError(
            f"Clinical metadata was not found at {json_path}. "
            "Set CARDIO_JSON_PATH if the file moved."
        )

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Fundus image directory was not found at {image_dir}. "
            "Set CARDIO_IMAGE_DIR if the folder moved."
        )

    return json_path, image_dir
