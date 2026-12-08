"""Phase 3: Person 3 Small Training Smoke Test.

Executes a 3-epoch training experiment strictly using TRAIN and VAL splits from:
datasets/cnn_ready_224/train_manifest.csv
datasets/cnn_ready_224/val_manifest.csv
"""

import os
import sys
import time
import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.lucent_cnn import LucentCNN


class ManifestDataset(Dataset):
    """Dataset loader resolving image paths relative to datasets/cnn_ready_224/."""
    def __init__(self, manifest_csv: Path, root_dir: Path, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        df = pd.read_csv(manifest_csv)
        path_col = "image_path" if "image_path" in df.columns else "frame_path"
        self.samples = []
        for _, row in df.iterrows():
            img_path = self.root_dir / row[path_col]
            self.samples.append((str(img_path), int(row["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, label


def calculate_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, float]:
    y_pred = (y_probs >= 0.5).astype(int)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-6)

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


def run_training_experiment(epochs: int = 3, batch_size: int = 8, lr: float = 5e-4) -> Dict[str, Any]:
    print("=" * 60)
    print("PHASE 3: SMALL TRAINING EXPERIMENT (TRAIN + VAL ONLY)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[*] Hardware Accelerator: {device} ({dev_name})")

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

    dataset_root = Path("datasets/cnn_ready_224")
    train_manifest = dataset_root / "train_manifest.csv"
    val_manifest = dataset_root / "val_manifest.csv"

    train_dataset = ManifestDataset(train_manifest, dataset_root, transform=train_transform)
    val_dataset = ManifestDataset(val_manifest, dataset_root, transform=val_transform)

    print(f"[*] Train Samples: {len(train_dataset)} | Val Samples: {len(val_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LucentCNN()
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    checkpoint_path = Path("person3_cnn/models/training_smoke_best.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    epoch_logs = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Training
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []
        grad_norms = []

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()

            # Record gradient norm
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            grad_norms.append(total_norm)

            optimizer.step()

            train_loss += loss.item() * len(labels)
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            train_preds.extend(probs)
            train_targets.extend(labels.cpu().numpy())

        scheduler.step()
        train_loss /= len(train_dataset)
        train_metrics = calculate_metrics(np.array(train_targets), np.array(train_preds))

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)

                val_loss += loss.item() * len(labels)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_dataset)
        val_metrics = calculate_metrics(np.array(val_targets), np.array(val_preds))
        elapsed = time.time() - t0

        avg_grad_norm = float(np.mean(grad_norms)) if grad_norms else 0.0

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.2f}s) | "
              f"Train Loss: {train_loss:.4f}, F1: {train_metrics['f1']:.4f} | "
              f"Val Loss: {val_loss:.4f}, F1: {val_metrics['f1']:.4f}, AUROC: {val_metrics['auroc']:.4f} | "
              f"Grad Norm: {avg_grad_norm:.4f}")

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_f1": train_metrics["f1"],
            "val_loss": round(val_loss, 4),
            "val_f1": val_metrics["f1"],
            "val_auroc": val_metrics["auroc"],
            "avg_grad_norm": round(avg_grad_norm, 4)
        })

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": best_val_f1,
                "val_auroc": val_metrics["auroc"],
                "model_config": model.get_config()
            }, checkpoint_path)

    # Verify Checkpoint Reload
    assert checkpoint_path.exists(), "Checkpoint file was not saved"
    ckpt = torch.load(checkpoint_path, map_location=device)
    reload_model = LucentCNN.from_config(ckpt["model_config"])
    reload_model.load_state_dict(ckpt["model_state_dict"])
    reload_model.to(device)
    reload_model.eval()

    print(f"[*] Best checkpoint successfully verified: Epoch {ckpt['epoch']}, Val F1: {ckpt['val_f1']}")
    print("-" * 60)
    print("[SUCCESS] PHASE 3 TRAINING EXPERIMENT COMPLETED")
    print("=" * 60)

    return {
        "status": "PASSED",
        "epochs_run": epochs,
        "device": f"{device} ({dev_name})",
        "epoch_logs": epoch_logs,
        "best_val_f1": best_val_f1,
        "checkpoint_path": str(checkpoint_path)
    }


if __name__ == "__main__":
    run_training_experiment(epochs=3, batch_size=8, lr=5e-4)
