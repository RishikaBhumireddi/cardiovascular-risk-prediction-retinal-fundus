from __future__ import annotations

from pathlib import Path

import cv2
import math
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_rgb_image(path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def decode_rgb_image(file_bytes: bytes) -> np.ndarray:
    image_bgr = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Uploaded image could not be decoded.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def build_retina_mask(image_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 12, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(gray, dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)
    refined_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(refined_mask, [largest], -1, 255, thickness=-1)
    return refined_mask


def crop_to_retina(image_rgb: np.ndarray, mask: np.ndarray, margin_ratio: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    points = cv2.findNonZero(mask)
    if points is None:
        return image_rgb, np.full(image_rgb.shape[:2], 255, dtype=np.uint8)

    x, y, width, height = cv2.boundingRect(points)
    margin_x = int(width * margin_ratio)
    margin_y = int(height * margin_ratio)

    x0 = max(x - margin_x, 0)
    y0 = max(y - margin_y, 0)
    x1 = min(x + width + margin_x, image_rgb.shape[1])
    y1 = min(y + height + margin_y, image_rgb.shape[0])

    return image_rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def square_resize(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    scale = image_size / max(height, width)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image_rgb, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    offset_y = (image_size - resized_height) // 2
    offset_x = (image_size - resized_width) // 2
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    return canvas


def enhance_retina_image(image_rgb: np.ndarray) -> np.ndarray:
    lab_image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab_image)

    background = cv2.GaussianBlur(lightness, (0, 0), sigmaX=25, sigmaY=25)
    corrected = cv2.addWeighted(lightness, 4.0, background, -4.0, 128)
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    corrected = clahe.apply(corrected)

    enhanced_lab = cv2.merge([corrected, channel_a, channel_b])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    softened = cv2.GaussianBlur(enhanced_rgb, (0, 0), sigmaX=1.1)
    sharpened = cv2.addWeighted(enhanced_rgb, 1.12, softened, -0.12, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def preprocess_retina_image(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    mask = build_retina_mask(image_rgb)
    cropped_image, cropped_mask = crop_to_retina(image_rgb, mask)
    cropped_image = cv2.bitwise_and(cropped_image, cropped_image, mask=cropped_mask)
    enhanced = enhance_retina_image(cropped_image)
    return square_resize(enhanced, image_size)


def assess_fundus_identity(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = build_retina_mask(image_rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {
            "is_fundus": False,
            "identity_score": 0.0,
            "coverage": 0.0,
            "circularity": 0.0,
            "aspect_ratio": 0.0,
            "saturation_mean": 0.0,
            "hue_mean": 0.0,
            "color_order": "unknown",
            "notes": "retina_not_detected",
        }

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

    x, y, width, height = cv2.boundingRect(largest)
    aspect_ratio = float(min(width, height) / max(width, height)) if max(width, height) > 0 else 0.0

    mask_bool = mask > 0
    if not mask_bool.any():
        mask_bool = np.ones_like(gray, dtype=bool)

    coverage = float(mask_bool.mean())
    masked_rgb = image_rgb[mask_bool]
    red_mean, green_mean, blue_mean = [float(value) for value in masked_rgb.mean(axis=0)]

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    hue_mean = float(hsv[:, :, 0][mask_bool].mean())
    saturation_mean = float(hsv[:, :, 1][mask_bool].mean())

    passed_checks = 0
    notes: list[str] = []

    if circularity >= 0.70:
        passed_checks += 1
    else:
        notes.append("non_circular_field")

    if aspect_ratio >= 0.72:
        passed_checks += 1
    else:
        notes.append("unexpected_shape")

    if saturation_mean >= 45.0:
        passed_checks += 1
    else:
        notes.append("low_retinal_color_saturation")

    if 2.0 <= hue_mean <= 25.0:
        passed_checks += 1
    else:
        notes.append("unexpected_color_hue")

    if red_mean > green_mean + 10.0 and green_mean > blue_mean + 5.0:
        passed_checks += 1
        color_order = "warm_retinal_palette"
    else:
        color_order = "non_retinal_palette"
        notes.append("unexpected_color_order")

    identity_score = round(float(passed_checks / 5.0), 3)
    is_fundus = passed_checks >= 4

    return {
        "is_fundus": bool(is_fundus),
        "identity_score": identity_score,
        "coverage": round(coverage, 4),
        "circularity": round(circularity, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "saturation_mean": round(saturation_mean, 2),
        "hue_mean": round(hue_mean, 2),
        "color_order": color_order,
        "notes": ", ".join(notes) if notes else "retina_like",
    }


def normalize_for_model(image_rgb: np.ndarray) -> np.ndarray:
    normalized = image_rgb.astype(np.float32) / 255.0
    return (normalized - IMAGENET_MEAN) / IMAGENET_STD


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


def extract_retinal_structure_features(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = build_retina_mask(image_rgb)
    mask_bool = mask > 0
    if not mask_bool.any():
        mask_bool = np.ones_like(gray, dtype=bool)
        mask = np.full_like(gray, 255, dtype=np.uint8)

    masked_pixels = gray[mask_bool]
    brightness = float(masked_pixels.mean())
    contrast = float(masked_pixels.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    coverage = float(mask_bool.mean() * 100.0)

    green = image_rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    vessel_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    vessel_strength = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, vessel_kernel)
    vessel_strength = cv2.bitwise_and(vessel_strength, vessel_strength, mask=mask)
    vessel_strength = cv2.GaussianBlur(vessel_strength, (3, 3), 0)
    _, vessel_binary = cv2.threshold(vessel_strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vessel_binary = cv2.morphologyEx(vessel_binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    skeleton = skeletonize_binary(vessel_binary)

    vessel_pixels = vessel_binary[mask_bool] > 0
    skeleton_pixels = skeleton[mask_bool] > 0
    vessel_density = float(vessel_pixels.mean() * 100.0) if vessel_pixels.size else 0.0
    skeleton_density = float(skeleton_pixels.mean() * 100.0) if skeleton_pixels.size else 0.0
    vessel_strength_mean = float(vessel_strength[mask_bool].mean()) if mask_bool.any() else 0.0

    neighbor_count = cv2.filter2D((skeleton > 0).astype(np.uint8), -1, np.ones((3, 3), dtype=np.uint8))
    branch_points = int(((skeleton > 0) & (neighbor_count >= 4)).sum())
    branch_density = float(branch_points / max(mask_bool.sum(), 1) * 10000.0)

    gray_float = gray.astype(np.float32)
    mean = cv2.GaussianBlur(gray_float, (0, 0), sigmaX=4, sigmaY=4)
    mean_sq = cv2.GaussianBlur(gray_float * gray_float, (0, 0), sigmaX=4, sigmaY=4)
    local_std = np.sqrt(np.maximum(mean_sq - (mean * mean), 0))
    texture_score = float(local_std[mask_bool].mean()) if mask_bool.any() else float(local_std.mean())

    disc_score = cv2.GaussianBlur(gray, (0, 0), sigmaX=9, sigmaY=9)
    disc_score = cv2.bitwise_and(disc_score, disc_score, mask=mask)
    height, width = gray.shape
    border_x = max(1, int(width * 0.08))
    border_y = max(1, int(height * 0.08))
    disc_score[:border_y, :] = 0
    disc_score[-border_y:, :] = 0
    disc_score[:, :border_x] = 0
    disc_score[:, -border_x:] = 0
    _, _, _, max_location = cv2.minMaxLoc(disc_score)
    disc_x = float(max_location[0] / max(width - 1, 1) * 100.0)
    disc_y = float(max_location[1] / max(height - 1, 1) * 100.0)

    return {
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "sharpness": round(sharpness, 4),
        "coverage": round(coverage, 4),
        "vessel_density": round(vessel_density, 4),
        "vessel_strength": round(vessel_strength_mean, 4),
        "skeleton_density": round(skeleton_density, 4),
        "branch_density": round(branch_density, 4),
        "texture_score": round(texture_score, 4),
        "optic_disc_x": round(disc_x, 4),
        "optic_disc_y": round(disc_y, 4),
    }


def apply_fundus_affine(image_rgb: np.ndarray, angle: float, scale: float, shift_x: float, shift_y: float) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    center = (width / 2.0, height / 2.0)
    transform = cv2.getRotationMatrix2D(center, angle, scale)
    transform[0, 2] += shift_x * width
    transform[1, 2] += shift_y * height

    return cv2.warpAffine(
        image_rgb,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def augment_retina_pair(left_image: np.ndarray, right_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angle = float(np.random.uniform(-8.0, 8.0))
    scale = float(np.random.uniform(0.94, 1.05))
    shift_x = float(np.random.uniform(-0.04, 0.04))
    shift_y = float(np.random.uniform(-0.04, 0.04))

    left_aug = apply_fundus_affine(left_image, angle, scale, shift_x, shift_y)
    right_aug = apply_fundus_affine(right_image, angle, scale, shift_x, shift_y)

    contrast = float(np.random.uniform(0.92, 1.14))
    brightness = float(np.random.uniform(-14.0, 14.0))
    gamma = float(np.random.uniform(0.92, 1.08))

    for image in (left_aug, right_aug):
        image[:] = np.clip((image.astype(np.float32) * contrast) + brightness, 0, 255).astype(np.uint8)

    if np.random.rand() < 0.30:
        kernel = int(np.random.choice([3, 5]))
        left_aug = cv2.GaussianBlur(left_aug, (kernel, kernel), 0)
        right_aug = cv2.GaussianBlur(right_aug, (kernel, kernel), 0)

    gamma_table = np.array(
        [((index / 255.0) ** gamma) * 255.0 for index in range(256)],
        dtype=np.float32,
    ).clip(0, 255).astype(np.uint8)
    left_aug = cv2.LUT(left_aug, gamma_table)
    right_aug = cv2.LUT(right_aug, gamma_table)

    if np.random.rand() < 0.20:
        noise = np.random.normal(0, 4.0, size=left_aug.shape).astype(np.float32)
        left_aug = np.clip(left_aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        right_aug = np.clip(right_aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return left_aug, right_aug


def assess_fundus_quality(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = build_retina_mask(image_rgb) > 0

    if mask.sum() == 0:
        return {
            "sharpness": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "coverage": 0.0,
            "center_offset": 1.0,
            "dark_share": 1.0,
            "bright_share": 0.0,
            "quality_score": 0,
            "quality_keep": False,
            "quality_notes": "retina_not_detected",
        }

    masked_pixels = gray[mask]
    ys, xs = np.where(mask)
    centroid_x = float(xs.mean() / gray.shape[1])
    centroid_y = float(ys.mean() / gray.shape[0])
    center_offset = float(np.sqrt((centroid_x - 0.5) ** 2 + (centroid_y - 0.5) ** 2))

    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    brightness = float(masked_pixels.mean() / 255.0)
    contrast = float(masked_pixels.std() / 255.0)
    coverage = float(mask.mean())
    dark_share = float((masked_pixels < 25).mean())
    bright_share = float((masked_pixels > 235).mean())

    reasons: list[str] = []

    if sharpness < 16:
        reasons.append("blurry")
    if brightness < 0.10:
        reasons.append("too_dark")
    if brightness > 0.88:
        reasons.append("too_bright")
    if contrast < 0.06:
        reasons.append("low_contrast")
    if coverage < 0.14:
        reasons.append("small_retina_area")
    if center_offset > 0.38:
        reasons.append("off_center")
    if dark_share > 0.52:
        reasons.append("underexposed_regions")
    if bright_share > 0.22:
        reasons.append("overexposed_regions")

    sharpness_score = np.clip((sharpness - 20.0) / 100.0, 0.0, 1.0)
    contrast_score = np.clip((contrast - 0.05) / 0.13, 0.0, 1.0)
    coverage_score = np.clip((coverage - 0.14) / 0.66, 0.0, 1.0)
    brightness_score = 1.0 - min(abs(brightness - 0.55) / 0.35, 1.0)
    center_score = 1.0 - min(center_offset / 0.40, 1.0)
    dark_score = 1.0 - min(dark_share / 0.55, 1.0)
    bright_score = 1.0 - min(bright_share / 0.25, 1.0)

    weighted_score = (
        (sharpness_score * 0.28)
        + (contrast_score * 0.18)
        + (coverage_score * 0.18)
        + (brightness_score * 0.16)
        + (center_score * 0.10)
        + (dark_score * 0.05)
        + (bright_score * 0.05)
    )
    quality_score = int(round(float(np.clip(weighted_score, 0.0, 1.0) * 100.0)))
    quality_keep = quality_score >= 60 and not reasons

    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "coverage": round(coverage, 4),
        "center_offset": round(center_offset, 4),
        "dark_share": round(dark_share, 4),
        "bright_share": round(bright_share, 4),
        "quality_score": int(quality_score),
        "quality_keep": bool(quality_keep),
        "quality_notes": ", ".join(reasons) if reasons else "pass",
    }
