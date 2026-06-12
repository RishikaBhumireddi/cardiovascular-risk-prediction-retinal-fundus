from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3


class BilateralEfficientNetB3(nn.Module):
    def __init__(
        self,
        num_clinical_features: int = 2,
        dropout: float = 0.35,
        freeze_backbone: bool = True,
        fine_tune_stage: int = 0,
    ) -> None:
        super().__init__()

        backbone = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        self.features = backbone.features
        self.feature_blocks = list(self.features.children())
        self.avgpool = backbone.avgpool
        self.feature_dim = backbone.classifier[1].in_features

        self.clinical_branch = nn.Sequential(
            nn.Linear(num_clinical_features, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.GELU(),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear((self.feature_dim * 3) + 16, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

        self.gradcam_activations = None
        self.gradcam_gradients = None

        if freeze_backbone:
            self.set_finetune_stage(fine_tune_stage)
        else:
            self.set_finetune_stage(2)

    def set_finetune_stage(self, stage: int) -> None:
        stage = int(max(0, min(stage, 2)))
        self.fine_tune_stage = stage

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        if stage == 0:
            trainable_blocks = self.feature_blocks[-2:]
        elif stage == 1:
            trainable_blocks = self.feature_blocks[-4:]
        else:
            trainable_blocks = self.feature_blocks

        for block in trainable_blocks:
            for parameter in block.parameters():
                parameter.requires_grad = True

    def _save_gradients(self, gradients: torch.Tensor) -> None:
        self.gradcam_gradients = gradients

    def encode_eye(self, image: torch.Tensor, capture_gradcam: bool = False) -> torch.Tensor:
        features = self.features(image)

        if capture_gradcam:
            self.gradcam_activations = features
            if features.requires_grad:
                features.register_hook(self._save_gradients)

        pooled = self.avgpool(features)
        return torch.flatten(pooled, 1)

    def forward(
        self,
        left_image: torch.Tensor,
        right_image: torch.Tensor,
        clinical: torch.Tensor,
        capture_eye: str | None = None,
    ) -> torch.Tensor:
        self.gradcam_activations = None
        self.gradcam_gradients = None

        left_features = self.encode_eye(left_image, capture_gradcam=capture_eye == "left")
        right_features = self.encode_eye(right_image, capture_gradcam=capture_eye == "right")
        clinical_features = self.clinical_branch(clinical)

        symmetry_features = torch.abs(left_features - right_features)
        fused = torch.cat(
            [left_features, right_features, symmetry_features, clinical_features],
            dim=1,
        )
        logits = self.fusion_head(fused).squeeze(1)
        return logits
