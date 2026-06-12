from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from data_prep import create_dataset_assets
from dataset import BilateralCardioDataset
from model import BilateralEfficientNetB3
from paths import (
    CLINICAL_STATS_PATH,
    MODEL_PATH,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    TRAINING_PROGRESS_PATH,
    TRAINING_SUMMARY_PATH,
    VAL_CSV_PATH,
    ensure_project_dirs,
)

DEFAULT_BATCH_SIZE = 4
DEFAULT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_IMAGE_SIZE = 300
DEFAULT_PATIENCE = 5
MIN_EPOCHS_BEFORE_EARLY_STOP = 14
SCHEDULER_PATIENCE = 2
PIPELINE_VERSION = 2


def log(message: str) -> None:
    print(message, flush=True)


def write_training_progress(payload: dict) -> None:
    with TRAINING_PROGRESS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the bilateral retinal cardiovascular screening model.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Maximum number of epochs to run.")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early-stopping patience on validation F1.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="Base learning rate.")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE, help="Fundus resize target for EfficientNet-B3.")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip running data preparation before training.")
    parser.add_argument(
        "--quality-filter",
        action="store_true",
        help="Apply automatic image quality filtering before training. By default the full local dataset is used.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible retraining.")
    parser.add_argument(
        "--disable-early-stop",
        action="store_true",
        help="Run through every requested epoch instead of stopping early on validation plateau.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest saved training checkpoint when available, otherwise warm-start from the best candidate checkpoint.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, shuffle: bool, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def build_optimizer(model: nn.Module, learning_rate: float) -> AdamW:
    return AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=1e-4,
    )


def resolve_stage(epoch: int, base_learning_rate: float) -> tuple[int, float]:
    if epoch >= 13:
        return 2, base_learning_rate * 0.2
    if epoch >= 7:
        return 1, base_learning_rate * 0.5
    return 0, base_learning_rate


def compute_metrics(logits: list[float], labels: list[float], loss_value: float) -> dict:
    probabilities = torch.sigmoid(torch.tensor(logits)).numpy()
    predictions = (probabilities >= 0.5).astype(np.float32)
    truth = np.array(labels, dtype=np.float32)

    metrics = {
        "loss": round(float(loss_value), 4),
        "accuracy": round(float(accuracy_score(truth, predictions)), 4),
        "precision": round(float(precision_score(truth, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(truth, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(truth, predictions, zero_division=0)), 4),
    }

    if len(np.unique(truth)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(truth, probabilities)), 4)
    else:
        metrics["roc_auc"] = None

    return metrics


def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    logits: list[float] = []
    labels: list[float] = []

    with torch.no_grad():
        for batch in loader:
            left_image = batch["left_image"].to(device)
            right_image = batch["right_image"].to(device)
            clinical = batch["clinical"].to(device)
            targets = batch["label"].to(device)

            batch_logits = model(left_image, right_image, clinical)
            loss = criterion(batch_logits, targets)
            total_loss += loss.item() * left_image.size(0)

            logits.extend(batch_logits.cpu().tolist())
            labels.extend(targets.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    return compute_metrics(logits, labels, average_loss)


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    set_seed(args.seed)
    run_started_at = datetime.now().isoformat(timespec="seconds")
    log(f"BilatFusion training started at {run_started_at}")
    log(f"Seed: {args.seed}")
    log(
        "Config: "
        f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}, "
        f"image_size={args.image_size}, quality_filter={args.quality_filter}, disable_early_stop={args.disable_early_stop}, "
        f"resume={args.resume}"
    )

    write_training_progress(
        {
            "status": "starting",
            "started_at": run_started_at,
            "epochs_requested": args.epochs,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "quality_filter": bool(args.quality_filter),
            "seed": args.seed,
            "pipeline_version": PIPELINE_VERSION,
        }
    )

    if not args.skip_data_prep:
        create_dataset_assets(apply_quality_filter=args.quality_filter, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = BilateralCardioDataset(TRAIN_CSV_PATH, image_size=args.image_size, train=True)
    val_ds = BilateralCardioDataset(
        VAL_CSV_PATH,
        image_size=args.image_size,
        clinical_mean=train_ds.clinical_mean,
        clinical_std=train_ds.clinical_std,
        train=False,
    )
    test_ds = BilateralCardioDataset(
        TEST_CSV_PATH,
        image_size=args.image_size,
        clinical_mean=train_ds.clinical_mean,
        clinical_std=train_ds.clinical_std,
        train=False,
    )

    train_loader = make_loader(train_ds, shuffle=True, batch_size=args.batch_size)
    val_loader = make_loader(val_ds, shuffle=False, batch_size=args.batch_size)
    test_loader = make_loader(test_ds, shuffle=False, batch_size=args.batch_size)

    stats_payload = {
        "clinical_mean": train_ds.clinical_mean.tolist(),
        "clinical_std": train_ds.clinical_std.tolist(),
        "feature_names": train_ds.feature_columns,
        "image_size": args.image_size,
        "pipeline_version": PIPELINE_VERSION,
    }
    candidate_model_path = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_candidate{MODEL_PATH.suffix}")
    resume_checkpoint_path = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_resume{MODEL_PATH.suffix}")

    model = BilateralEfficientNetB3(
        num_clinical_features=len(train_ds.feature_columns),
        freeze_backbone=True,
        fine_tune_stage=0,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    best_metrics = {}
    stale_epochs = 0
    current_stage = None
    optimizer = None
    scheduler = None
    start_epoch = 1
    resume_source = None

    if args.resume:
        if resume_checkpoint_path.exists():
            resume_source = resume_checkpoint_path
        elif candidate_model_path.exists():
            resume_source = candidate_model_path
        elif MODEL_PATH.exists():
            resume_source = MODEL_PATH

        if resume_source is not None:
            checkpoint = torch.load(resume_source, map_location=device)
            model.load_state_dict(checkpoint["model_state"])

            best_metrics = checkpoint.get("best_metrics") or checkpoint.get("metrics") or {}
            if best_metrics.get("val", {}).get("f1") is not None:
                best_f1 = float(best_metrics["val"]["f1"])

            run_started_at = checkpoint.get("run_started_at", run_started_at)
            stale_epochs = int(checkpoint.get("stale_epochs", 0))

            if checkpoint.get("optimizer_state") and checkpoint.get("epoch"):
                start_epoch = int(checkpoint["epoch"]) + 1
                current_stage = checkpoint.get("current_stage")
                stage_for_resume = current_stage
                if stage_for_resume is None:
                    stage_for_resume, _ = resolve_stage(max(1, start_epoch - 1), args.learning_rate)
                current_stage = stage_for_resume
                current_learning_rate = float(checkpoint.get("current_learning_rate", args.learning_rate))
                model.set_finetune_stage(current_stage)
                optimizer = build_optimizer(model, current_learning_rate)
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                scheduler = ReduceLROnPlateau(
                    optimizer,
                    mode="max",
                    factor=0.5,
                    patience=SCHEDULER_PATIENCE,
                )
                if checkpoint.get("scheduler_state"):
                    scheduler.load_state_dict(checkpoint["scheduler_state"])
                log(
                    f"Resuming exact training state from {resume_source} "
                    f"at epoch {checkpoint['epoch']} -> continuing with epoch {start_epoch}"
                )
            else:
                warm_epoch = int((checkpoint.get("metrics") or {}).get("epoch", 0))
                start_epoch = warm_epoch + 1 if warm_epoch else 1
                stale_epochs = 0
                current_stage = None
                optimizer = None
                scheduler = None
                log(
                    f"Warm-starting from saved weights at {resume_source}. "
                    f"Optimizer state was not available, so training restarts from epoch {start_epoch}."
                )
        else:
            log("Resume requested, but no saved checkpoint was found. Starting a fresh run.")

    def save_resume_checkpoint(epoch: int, learning_rate: float, train_metrics: dict, val_metrics: dict) -> None:
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "current_stage": current_stage,
                "current_learning_rate": learning_rate,
                "stale_epochs": stale_epochs,
                "best_f1": best_f1,
                "best_metrics": best_metrics,
                "metrics": {"epoch": epoch, "stage": current_stage, "train": train_metrics, "val": val_metrics},
                "run_started_at": run_started_at,
                "epochs_requested": args.epochs,
                "seed": args.seed,
                "pipeline_version": PIPELINE_VERSION,
            },
            resume_checkpoint_path,
        )

    if start_epoch > args.epochs:
        log(
            f"Requested resume would start at epoch {start_epoch}, which is beyond the requested {args.epochs} epochs. "
            "Skipping additional training and evaluating the saved best candidate."
        )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        stage, stage_learning_rate = resolve_stage(epoch, args.learning_rate)
        if stage != current_stage:
            model.set_finetune_stage(stage)
            optimizer = build_optimizer(model, stage_learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=SCHEDULER_PATIENCE)
            current_stage = stage
            stale_epochs = 0
            log(f"Switching to fine-tuning stage {stage} at epoch {epoch} with lr={stage_learning_rate:.6f}")

        model.train()
        total_loss = 0.0
        train_logits: list[float] = []
        train_labels: list[float] = []
        num_train_batches = len(train_loader)
        seen_samples = 0
        batch_log_interval = max(1, num_train_batches // 8)
        log(f"Epoch {epoch}/{args.epochs} | training batches: {num_train_batches}")

        for batch_index, batch in enumerate(train_loader, start=1):
            left_image = batch["left_image"].to(device)
            right_image = batch["right_image"].to(device)
            clinical = batch["clinical"].to(device)
            targets = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(left_image, right_image, clinical)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * left_image.size(0)
            seen_samples += left_image.size(0)
            train_logits.extend(logits.detach().cpu().tolist())
            train_labels.extend(targets.detach().cpu().tolist())

            if batch_index == 1 or batch_index % batch_log_interval == 0 or batch_index == num_train_batches:
                average_so_far = total_loss / max(seen_samples, 1)
                log(
                    f"  Batch {batch_index}/{num_train_batches} | "
                    f"samples {seen_samples}/{len(train_loader.dataset)} | avg_loss {average_so_far:.4f}"
                )

        train_metrics = compute_metrics(train_logits, train_labels, total_loss / len(train_loader.dataset))
        log(f"Epoch {epoch}/{args.epochs} | running validation...")
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["f1"])
        epoch_seconds = round(time.perf_counter() - epoch_started, 1)
        log(f"Epoch {epoch}/{args.epochs} complete in {epoch_seconds}s")
        log(f"Train metrics: {train_metrics}")
        log(f"Val metrics:   {val_metrics}")
        save_resume_checkpoint(epoch, stage_learning_rate, train_metrics, val_metrics)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            stale_epochs = 0
            best_metrics = {"epoch": epoch, "stage": current_stage, "train": train_metrics, "val": val_metrics}
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch,
                    "current_stage": current_stage,
                    "current_learning_rate": stage_learning_rate,
                    "stale_epochs": stale_epochs,
                    "best_f1": best_f1,
                    "best_metrics": best_metrics,
                    "metrics": best_metrics,
                    "run_started_at": run_started_at,
                    "epochs_requested": args.epochs,
                    "seed": args.seed,
                    "pipeline_version": PIPELINE_VERSION,
                },
                candidate_model_path,
            )
            write_training_progress(
                {
                    "status": "running",
                    "started_at": run_started_at,
                    "epoch": epoch,
                    "epochs_requested": args.epochs,
                    "current_stage": current_stage,
                    "learning_rate": stage_learning_rate,
                    "train": train_metrics,
                    "val": val_metrics,
                    "best_f1_so_far": best_f1,
                    "best_checkpoint_epoch": epoch,
                    "resume_source": str(resume_source) if resume_source else None,
                    "seed": args.seed,
                    "pipeline_version": PIPELINE_VERSION,
                }
            )
            log(f"Saved candidate checkpoint to {candidate_model_path}")
        else:
            stale_epochs += 1
            if not args.disable_early_stop and epoch >= MIN_EPOCHS_BEFORE_EARLY_STOP and stale_epochs >= args.patience:
                log("Stopping early because validation F1 stopped improving.")
                break

        write_training_progress(
            {
                "status": "running",
                "started_at": run_started_at,
                "epoch": epoch,
                "epochs_requested": args.epochs,
                "current_stage": current_stage,
                "learning_rate": stage_learning_rate,
                "train": train_metrics,
                "val": val_metrics,
                "best_f1_so_far": best_f1,
                "resume_source": str(resume_source) if resume_source else None,
                "seed": args.seed,
                "pipeline_version": PIPELINE_VERSION,
            }
        )

    checkpoint = torch.load(candidate_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    torch.save(checkpoint, MODEL_PATH)

    with CLINICAL_STATS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, indent=2)

    summary = {
        "device": str(device),
        "best": best_metrics,
        "test": test_metrics,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "image_size": args.image_size,
        "feature_names": train_ds.feature_columns,
        "patience": args.patience,
        "min_epochs_before_early_stop": MIN_EPOCHS_BEFORE_EARLY_STOP,
        "seed": args.seed,
        "quality_filter": bool(args.quality_filter),
        "disable_early_stop": bool(args.disable_early_stop),
        "resume": bool(args.resume),
        "resume_source": str(resume_source) if resume_source else None,
        "pipeline_version": PIPELINE_VERSION,
        "fine_tune_schedule": {
            "stage_0": "epochs 1-6: last 2 EfficientNet-B3 blocks trainable",
            "stage_1": "epochs 7-12: last 4 EfficientNet-B3 blocks trainable",
            "stage_2": "epochs 13+: full EfficientNet-B3 backbone trainable at lower lr",
        },
    }

    with TRAINING_SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_training_progress(
        {
            "status": "finished",
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "best": best_metrics,
            "test": test_metrics,
            "epochs_requested": args.epochs,
            "seed": args.seed,
            "pipeline_version": PIPELINE_VERSION,
        }
    )

    log(f"Final test metrics: {test_metrics}")
    log(f"Training summary saved to {TRAINING_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
