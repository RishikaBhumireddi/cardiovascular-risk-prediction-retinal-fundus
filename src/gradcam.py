from __future__ import annotations

import cv2
import numpy as np
import torch


def generate_gradcam(
    model,
    left_image: torch.Tensor,
    right_image: torch.Tensor,
    clinical: torch.Tensor,
    eye: str,
) -> np.ndarray:
    model.eval()
    model.zero_grad(set_to_none=True)

    logits = model(left_image, right_image, clinical, capture_eye=eye)
    score = logits.sum()
    score.backward()

    activations = model.gradcam_activations
    gradients = model.gradcam_gradients
    if activations is None or gradients is None:
        raise RuntimeError(f"Grad-CAM capture failed for the {eye} eye.")

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1)).squeeze(0)
    cam = cam.detach().cpu().numpy()

    cam -= cam.min()
    cam /= cam.max() + 1e-8
    return cam


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4, label: str | None = None) -> np.ndarray:
    cam_resized = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(cam_resized * 255.0), cv2.COLORMAP_TURBO)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap, alpha, 0)

    hotspot_threshold = np.percentile(cam_resized, 88)
    hotspot_mask = np.uint8(cam_resized >= hotspot_threshold) * 255
    contours, _ = cv2.findContours(hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(main_contour) > 18:
            cv2.drawContours(overlay, [main_contour], -1, (255, 255, 255), 2, cv2.LINE_AA)
            moments = cv2.moments(main_contour)
            if moments["m00"] > 0:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])
                cv2.circle(overlay, (center_x, center_y), 4, (255, 255, 255), -1, cv2.LINE_AA)
                if label:
                    label_x = min(max(center_x + 10, 8), overlay.shape[1] - 120)
                    label_y = min(max(center_y - 10, 24), overlay.shape[0] - 10)
                    cv2.putText(
                        overlay,
                        label,
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

    return overlay
