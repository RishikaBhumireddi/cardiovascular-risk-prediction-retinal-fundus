from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from image_utils import augment_retina_pair, normalize_for_model, preprocess_retina_image, read_rgb_image

BASE_FEATURE_COLUMNS = ["age", "gender"]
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
RETINAL_FEATURE_COLUMNS = [
    f"{side}_{name}"
    for name in RETINAL_FEATURE_NAMES
    for side in ("left", "right", "diff")
]


class BilateralCardioDataset(Dataset):
    def __init__(
        self,
        csv_path,
        image_size: int = 224,
        clinical_mean: np.ndarray | None = None,
        clinical_std: np.ndarray | None = None,
        train: bool = False,
    ) -> None:
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.image_size = image_size
        self.train = train

        self.feature_columns = BASE_FEATURE_COLUMNS + [
            column for column in RETINAL_FEATURE_COLUMNS if column in self.df.columns
        ]

        clinical = self.df[self.feature_columns].values.astype(np.float32)
        if clinical_mean is None or clinical_std is None:
            self.clinical_mean = clinical.mean(axis=0)
            self.clinical_std = clinical.std(axis=0) + 1e-8
        else:
            self.clinical_mean = clinical_mean.astype(np.float32)
            self.clinical_std = clinical_std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _augment_pair(self, left_image: np.ndarray, right_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.train:
            return left_image, right_image

        return augment_retina_pair(left_image, right_image)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        left_image = preprocess_retina_image(read_rgb_image(row["left_image_path"]), self.image_size)
        right_image = preprocess_retina_image(read_rgb_image(row["right_image_path"]), self.image_size)
        left_image, right_image = self._augment_pair(left_image, right_image)

        left_tensor = torch.from_numpy(np.transpose(normalize_for_model(left_image), (2, 0, 1))).float()
        right_tensor = torch.from_numpy(np.transpose(normalize_for_model(right_image), (2, 0, 1))).float()

        clinical = row[self.feature_columns].values.astype(np.float32)
        clinical = (clinical - self.clinical_mean) / self.clinical_std
        clinical_tensor = torch.from_numpy(clinical).float()

        label = torch.tensor(float(row["label"]), dtype=torch.float32)

        return {
            "left_image": left_tensor,
            "right_image": right_tensor,
            "clinical": clinical_tensor,
            "label": label,
            "patient_id": str(row["patient_id"]),
            "left_image_name": row["left_image_name"],
            "right_image_name": row["right_image_name"],
        }
