"""
LUCENT CNN — Training Pipeline
Person 4 Deliverable (train.py)

Trains LucentCNN from scratch (no pretrained weights).
Features:
- AdamW Optimizer + Cosine Annealing Learning Rate Scheduler
- CrossEntropyLoss
- Automatic Mixed Precision (AMP) support for RTX GPUs
- Data augmentation (RandomHorizontalFlip, ColorJitter, RandomAffine)
- Early stopping & best checkpoint saving (models/best_lucent_cnn.pt)
- Metric tracking: Train Loss, Val Loss, Train F1, Val F1, Val AUROC
- Synthetic fallback dataset generation for immediate end-to-end verification.
"""

import os
import sys
import time
import json
import random
import argparse
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Import Person 3 Model Architecture
from models.lucent_cnn import LucentCNN, build_lucent_cnn


class SyntheticDeepfakeDataset(Dataset):
    """
    Fallback dataset generator for immediate training verification when real video frames are not yet staged.
    Generates synthetic 224x224 RGB tensor samples.
    """
    def __init__(self, num_samples: int = 200, is_train: bool = True, transform=None):
        self.num_samples = num_samples
        self.transform = transform
        # Seed for reproducible synthetic samples
        np.random.seed(42 if is_train else 99)
        self.labels = np.random.randint(0, 2, size=num_samples)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        label = int(self.labels[idx])
        # Generate synthetic image tensor [3, 224, 224]
        # Fake images have subtle high-frequency spatial noise added
        img_data = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        if label == 1:
            noise = np.random.randint(0, 40, (224, 224, 3), dtype=np.uint8)
            img_data = np.clip(img_data + noise, 0, 255).astype(np.uint8)

        img = Image.fromarray(img_data)
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, label


class ManifestDataset(Dataset):
    """
    PyTorch Dataset loading processed frame crops specified in manifest.csv.
    Supports canonical 'image_path' and legacy 'frame_path' with automatic path resolution.
    """
    def __init__(self, manifest_csv: str, split: Optional[str] = "train", root_dir: Optional[str] = None, transform=None):
        import csv
        from pathlib import Path
        self.samples = []
        self.transform = transform
        
        manifest_path = Path(manifest_csv)
        base_dir = Path(root_dir) if root_dir else manifest_path.parent

        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Filter by split if split is specified and 'split' column exists
                    if split and "split" in row and row["split"] != split:
                        continue
                    
                    # 1. Support both canonical 'image_path' and legacy 'frame_path'
                    path_str = row.get("image_path") or row.get("frame_path") or row.get("path")
                    if not path_str:
                        continue
                    
                    # 2. Resolve relative path against manifest/dataset root directory
                    p = Path(path_str)
                    if not p.is_absolute():
                        p = base_dir / p

                    label_val = int(row["label"]) if row.get("label") is not None else 0
                    self.samples.append((str(p), label_val))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Fallback black image if corrupt
            img = Image.new("RGB", (224, 224))

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, label


def calculate_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, float]:
    """
    Computes Accuracy, Precision, Recall, F1-score, and approximate AUROC.
    """
    y_pred = (y_probs >= 0.5).astype(int)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-6)

    # Simplified AUROC calculation (Mann-Whitney U statistic)
    n1 = np.sum(y_true == 1)
    n0 = np.sum(y_true == 0)
    if n1 > 0 and n0 > 0:
        ranks = np.argsort(np.argsort(y_probs))
        u = np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0
        auroc = u / (n1 * n0)
    else:
        auroc = 0.5

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "auroc": round(float(auroc), 4)
    }


def train_model(
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 7,
    device_str: str = "auto",
    manifest_csv: str = "datasets/cnn_ready_224/manifest.csv",
    save_dir: str = "person3_cnn/models"
):
    print("=" * 60)
    print("LUCENT CNN TRAINING PIPELINE (PERSON 3 ARCHITECTURE)")
    print("=" * 60)

    # Select hardware device (RTX 5070 / CUDA if available, CPU fallback)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[*] Hardware Accelerator: {device} ({dev_name})")

    # Data Transforms
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset loading
    manifest_path = Path(manifest_csv)
    dataset_dir = manifest_path.parent

    # Check for split-specific manifests or master manifest
    train_manifest_path = dataset_dir / "train_manifest.csv"
    val_manifest_path = dataset_dir / "val_manifest.csv"

    if train_manifest_path.exists() and val_manifest_path.exists():
        print(f"[*] Loading datasets from split manifests in: {dataset_dir}")
        train_dataset = ManifestDataset(str(train_manifest_path), split="train", root_dir=str(dataset_dir), transform=train_transform)
        val_dataset = ManifestDataset(str(val_manifest_path), split="val", root_dir=str(dataset_dir), transform=val_transform)
    elif manifest_path.exists():
        print(f"[*] Loading datasets from master manifest: {manifest_path}")
        train_dataset = ManifestDataset(str(manifest_path), split="train", root_dir=str(dataset_dir), transform=train_transform)
        val_dataset = ManifestDataset(str(manifest_path), split="val", root_dir=str(dataset_dir), transform=val_transform)
    else:
        print("[*] No dataset manifest found. Falling back to Synthetic Dataset for dry-run verification.")
        train_dataset = SyntheticDeepfakeDataset(num_samples=160, is_train=True, transform=train_transform)
        val_dataset = SyntheticDeepfakeDataset(num_samples=40, is_train=False, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"[*] Train Samples: {len(train_dataset)} | Val Samples: {len(val_dataset)}")

    # Instantiate Person 3 LucentCNN Architecture (No pretrained weights)
    config_path = os.path.join(save_dir, "model_config.json")
    model = build_lucent_cnn(config_path if os.path.exists(config_path) else None)
    model.to(device)

    # Optimizer, Loss, AMP Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    use_amp = (device.type == "cuda")
    device_type = "cuda" if use_amp else "cpu"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_lucent_cnn.pt")
    final_model_path = os.path.join(save_dir, "final_lucent_cnn.pt")

    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        
        # --- Training Loop ---
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast(device_type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * len(labels)
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            train_preds.extend(probs)
            train_targets.extend(labels.cpu().numpy())

        scheduler.step()
        train_loss /= max(len(train_dataset), 1)
        train_metrics = calculate_metrics(np.array(train_targets), np.array(train_preds))

        # --- Validation Loop ---
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                with torch.amp.autocast(device_type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)

                val_loss += loss.item() * len(labels)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        val_loss /= max(len(val_dataset), 1)
        val_metrics = calculate_metrics(np.array(val_targets), np.array(val_preds))

        elapsed = time.time() - t0

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | LR: {current_lr:.2e} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_metrics['accuracy']:.4f} F1: {train_metrics['f1']:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1']:.4f} AUROC: {val_metrics['auroc']:.4f}")

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 4),
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_auroc": val_metrics["auroc"],
            "duration_seconds": round(elapsed, 2)
        }
        history.append(record)

        # Checkpoint Best Model (Validation-only selection)
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": best_val_f1,
                "val_auroc": val_metrics["auroc"],
                "model_config": model.get_config()
            }, best_model_path)
            print(f"  [+] Saved new best model checkpoint to {best_model_path} (Val F1: {best_val_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[!] Early stopping triggered: No validation improvement for {patience} consecutive epochs.")
                break

    # Save Final Model Checkpoint
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_f1": val_metrics["f1"],
        "val_auroc": val_metrics["auroc"],
        "model_config": model.get_config()
    }, final_model_path)

    # Save Training History JSON & CSV
    history_json_path = os.path.join(save_dir, "training_history.json")
    with open(history_json_path, "w") as f:
        json.dump(history, f, indent=2)

    try:
        import pandas as pd
        pd.DataFrame(history).to_csv(os.path.join(save_dir, "training_history.csv"), index=False)
    except Exception:
        pass

    print("-" * 60)
    print(f"[SUCCESS] Training complete. Best model checkpoint (Epoch {best_epoch}, Val F1 {best_val_f1:.4f}): {best_model_path}")
    print("=" * 60)
    return best_model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LucentCNN model")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--manifest-csv", type=str, default="datasets/cnn_ready_224/manifest.csv", help="Path to manifest.csv")
    parser.add_argument("--save-dir", type=str, default="person3_cnn/models", help="Directory to save checkpoints")
    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        manifest_csv=args.manifest_csv,
        save_dir=args.save_dir
    )
