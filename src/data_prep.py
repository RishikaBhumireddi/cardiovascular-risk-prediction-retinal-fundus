from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from image_utils import assess_fundus_quality, extract_retinal_structure_features, read_rgb_image
from paths import (
    DATASET_SUMMARY_PATH,
    IMAGE_QUALITY_REPORT_PATH,
    PATIENT_QUALITY_REPORT_PATH,
    PATIENT_TABLE_PATH,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VAL_CSV_PATH,
    ensure_project_dirs,
    resolve_dataset_paths,
)

RETINAL_FEATURE_NAMES = [
    "brightness",
    "contrast",
    "sharpness",
    "coverage",
    "vessel_density",
    "vessel_strength",
    "skeleton_density",
    "branch_density",
    "texture_score",
    "optic_disc_x",
    "optic_disc_y",
]


def resolve_age(record: dict) -> float:
    if "True_age" in record and record["True_age"] not in (None, ""):
        return float(record["True_age"])

    normalized_age = float(record["age"])
    if normalized_age <= 1.5:
        return round((normalized_age * 73.0) + 13.0, 2)
    return normalized_age


def load_patient_dataframe() -> pd.DataFrame:
    json_path, image_dir = resolve_dataset_paths()

    with json_path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    rows: list[dict] = []
    for patient_id, record in raw_data.items():
        left_name = record["left_eye"]
        right_name = record["right_eye"]
        left_path = image_dir / left_name
        right_path = image_dir / right_name

        if not left_path.exists() or not right_path.exists():
            continue

        rows.append(
            {
                "patient_id": str(patient_id),
                "left_image_name": left_name,
                "right_image_name": right_name,
                "left_image_path": str(left_path),
                "right_image_path": str(right_path),
                "age": resolve_age(record),
                "gender": int(record["gender"]),
                "label": int(record["label"]),
            }
        )

    return pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)


def build_quality_reports(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    quality_cache: dict[str, dict] = {}
    image_rows: list[dict] = []
    patient_rows: list[dict] = []

    def get_quality(image_path: str, patient_id: str, eye_side: str) -> dict:
        if image_path not in quality_cache:
            metrics = assess_fundus_quality(read_rgb_image(image_path))
            quality_cache[image_path] = metrics
            image_rows.append(
                {
                    "patient_id": patient_id,
                    "eye_side": eye_side,
                    "image_path": image_path,
                    **metrics,
                }
            )
        return quality_cache[image_path]

    for row in dataframe.itertuples(index=False):
        left_quality = get_quality(row.left_image_path, row.patient_id, "left")
        right_quality = get_quality(row.right_image_path, row.patient_id, "right")

        pair_keep = bool(left_quality["quality_keep"] and right_quality["quality_keep"])
        quality_notes = []
        if left_quality["quality_notes"] != "pass":
            quality_notes.append(f"left: {left_quality['quality_notes']}")
        if right_quality["quality_notes"] != "pass":
            quality_notes.append(f"right: {right_quality['quality_notes']}")
        if not pair_keep and not quality_notes:
            quality_notes.append("low_quality_score")

        patient_rows.append(
            {
                "patient_id": row.patient_id,
                "left_image_name": row.left_image_name,
                "right_image_name": row.right_image_name,
                "left_image_path": row.left_image_path,
                "right_image_path": row.right_image_path,
                "age": row.age,
                "gender": row.gender,
                "label": row.label,
                "left_quality_score": left_quality["quality_score"],
                "right_quality_score": right_quality["quality_score"],
                "pair_quality_score": min(left_quality["quality_score"], right_quality["quality_score"]),
                "quality_keep": pair_keep,
                "quality_notes": " | ".join(quality_notes) if quality_notes else "pass",
            }
        )

    image_quality_df = pd.DataFrame(image_rows).sort_values(["patient_id", "eye_side"]).reset_index(drop=True)
    patient_quality_df = pd.DataFrame(patient_rows).sort_values("patient_id").reset_index(drop=True)

    image_quality_df.to_csv(IMAGE_QUALITY_REPORT_PATH, index=False)
    patient_quality_df.to_csv(PATIENT_QUALITY_REPORT_PATH, index=False)

    kept_df = patient_quality_df[patient_quality_df["quality_keep"]].copy()
    filtered_df = kept_df[dataframe.columns.tolist()].reset_index(drop=True)

    summary = {
        "patients_before_filter": int(len(dataframe)),
        "patients_after_filter": int(len(filtered_df)),
        "filtered_out_by_quality": int(len(dataframe) - len(filtered_df)),
        "kept_fraction": round(float(len(filtered_df) / max(len(dataframe), 1)), 4),
    }
    return filtered_df, summary


def attach_retinal_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    feature_cache: dict[str, dict] = {}
    rows: list[dict] = []

    def get_features(image_path: str) -> dict:
        if image_path not in feature_cache:
            feature_cache[image_path] = extract_retinal_structure_features(read_rgb_image(image_path))
        return feature_cache[image_path]

    total = len(dataframe)
    for index, row in enumerate(dataframe.itertuples(index=False), start=1):
        left_features = get_features(row.left_image_path)
        right_features = get_features(row.right_image_path)
        payload = row._asdict()

        for feature_name in RETINAL_FEATURE_NAMES:
            left_value = float(left_features[feature_name])
            right_value = float(right_features[feature_name])
            payload[f"left_{feature_name}"] = left_value
            payload[f"right_{feature_name}"] = right_value
            payload[f"diff_{feature_name}"] = abs(left_value - right_value)

        rows.append(payload)
        if index == 1 or index % 250 == 0 or index == total:
            print(f"Extracted retinal structure features for {index}/{total} patient pairs", flush=True)

    return pd.DataFrame(rows)


def save_splits(dataframe: pd.DataFrame, seed: int = 42) -> dict:
    train_df, temp_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=seed,
        stratify=dataframe["label"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )

    train_df.sort_values("patient_id").to_csv(TRAIN_CSV_PATH, index=False)
    val_df.sort_values("patient_id").to_csv(VAL_CSV_PATH, index=False)
    test_df.sort_values("patient_id").to_csv(TEST_CSV_PATH, index=False)

    return {"train": len(train_df), "val": len(val_df), "test": len(test_df)}


def create_dataset_assets(seed: int = 42, apply_quality_filter: bool = False) -> pd.DataFrame:
    ensure_project_dirs()
    source_dataframe = load_patient_dataframe()

    quality_summary = {
        "patients_before_filter": int(len(source_dataframe)),
        "patients_after_filter": int(len(source_dataframe)),
        "filtered_out_by_quality": 0,
        "kept_fraction": 1.0,
    }
    processed_dataframe = source_dataframe

    if apply_quality_filter:
        processed_dataframe, quality_summary = build_quality_reports(source_dataframe)
    else:
        pd.DataFrame(
            [
                {
                    "patient_id": row.patient_id,
                    "eye_side": eye_side,
                    "image_path": image_path,
                    "quality_keep": True,
                    "quality_notes": "quality_filter_skipped",
                }
                for row in source_dataframe.itertuples(index=False)
                for eye_side, image_path in (
                    ("left", row.left_image_path),
                    ("right", row.right_image_path),
                )
            ]
        ).to_csv(IMAGE_QUALITY_REPORT_PATH, index=False)
        placeholder_quality_df = source_dataframe.copy()
        placeholder_quality_df["quality_keep"] = True
        placeholder_quality_df["quality_notes"] = "quality_filter_skipped"
        placeholder_quality_df.to_csv(PATIENT_QUALITY_REPORT_PATH, index=False)

    if processed_dataframe.empty:
        raise ValueError("Quality filtering removed every patient pair. Relax the thresholds before training.")

    if processed_dataframe["label"].nunique() < 2:
        raise ValueError("The filtered dataset no longer contains both classes, so training cannot continue.")

    processed_dataframe = attach_retinal_features(processed_dataframe)
    processed_dataframe.to_csv(PATIENT_TABLE_PATH, index=False)
    split_sizes = save_splits(processed_dataframe, seed=seed)

    positive_labels = int(processed_dataframe["label"].sum())
    summary = {
        "patients": int(len(processed_dataframe)),
        "patients_before_filter": quality_summary["patients_before_filter"],
        "filtered_out_by_quality": quality_summary["filtered_out_by_quality"],
        "quality_filter_applied": bool(apply_quality_filter),
        "positive_labels": positive_labels,
        "negative_labels": int(len(processed_dataframe) - positive_labels),
        "gender_counts": {
            str(key): int(value)
            for key, value in processed_dataframe["gender"].value_counts().to_dict().items()
        },
        "age_min": round(float(processed_dataframe["age"].min()), 2),
        "age_max": round(float(processed_dataframe["age"].max()), 2),
        "splits": split_sizes,
        "quality_reports": {
            "image_level": str(IMAGE_QUALITY_REPORT_PATH),
            "patient_level": str(PATIENT_QUALITY_REPORT_PATH),
        },
    }

    with DATASET_SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return processed_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare bilateral retinal dataset assets.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val/test split generation.")
    parser.add_argument(
        "--quality-filter",
        action="store_true",
        help="Apply automatic image quality filtering before creating train/val/test splits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = create_dataset_assets(seed=args.seed, apply_quality_filter=args.quality_filter)
    print(f"Prepared {len(dataframe)} bilateral patients at {PATIENT_TABLE_PATH}")
    print(f"Image quality report: {IMAGE_QUALITY_REPORT_PATH}")
    print(f"Patient quality report: {PATIENT_QUALITY_REPORT_PATH}")
    print(f"Train split: {TRAIN_CSV_PATH}")
    print(f"Validation split: {VAL_CSV_PATH}")
    print(f"Test split: {TEST_CSV_PATH}")


if __name__ == "__main__":
    main()
