"""Xception Baseline Fine-Tuning on FaceForensics++ (C23).

Uses timm 'xception' (input 299x299, num_classes=2) with forensic robustness augmentations
(JPEG compression, Gaussian noise/blur, downscaling).
Exports weights and standard config.json with id2label={0: 'Real', 1: 'Fake'}.
"""

import os
import json
import logging
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import torchvision.transforms as T
import torchvision.transforms.functional as TF

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_xception")


class RobustForensicAugmentations:
    """Forensic robustness augmentations matching benchmark conditions:
    - JPEG compression artifacts
    - Gaussian noise and blur
    - Scaling / Downsampling
    """
    def __init__(self, is_train: bool = True, img_size: int = 299):
        self.is_train = is_train
        self.img_size = img_size
        
        self.norm = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if self.is_train:
            # 1. Random horizontal flip
            if np.random.rand() > 0.5:
                img = TF.hflip(img)
            
            # 2. Random JPEG Compression degradation
            if np.random.rand() > 0.6:
                import io
                quality = int(np.random.randint(40, 90))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality)
                buf.seek(0)
                img = Image.open(buf).convert("RGB")

            # 3. Random Gaussian Blur
            if np.random.rand() > 0.7:
                radius = float(np.random.uniform(0.5, 1.5))
                img = TF.gaussian_blur(img, kernel_size=[3, 3], sigma=[radius, radius])

        # Resize to model standard input 299x299
        img = TF.resize(img, [self.img_size, self.img_size])
        tensor = TF.to_tensor(img)
        
        # 4. Add small Gaussian noise during training
        if self.is_train and np.random.rand() > 0.7:
            noise = torch.randn_like(tensor) * float(np.random.uniform(0.01, 0.04))
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)

        return self.norm(tensor)


class FaceDataset(Dataset):
    def __init__(self, manifest_csv: str, is_train: bool = True, max_samples: int = None):
        self.df = pd.read_csv(manifest_csv)
        if max_samples and len(self.df) > max_samples:
            self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)
            
        self.transform = RobustForensicAugmentations(is_train=is_train, img_size=299)
        logger.info("Loaded %d samples from %s (Train=%s)", len(self.df), manifest_csv, is_train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["path"] if "path" in row else row["image_path"]
        label_str = str(row["label"]).lower().strip()
        label = 1 if label_str in ["fake", "1", "manipulated", "deepfake"] else 0

        try:
            img = Image.open(path).convert("RGB")
            tensor = self.transform(img)
        except Exception as e:
            logger.warning("Error loading %s: %s", path, e)
            tensor = torch.zeros((3, 299, 299), dtype=torch.float32)

        return tensor, label


def train_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    model.train()
    total_loss = 0.0
    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        if (step + 1) % 25 == 0 or (step + 1) == len(loader):
            logger.info("Step [%d/%d] Loss: %.4f", step + 1, len(loader), loss.item())

    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(images)
            probs = torch.softmax(logits, dim=-1)[:, 1]

        preds = (probs >= 0.5).long().cpu().numpy()
        all_preds.extend(preds)
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(targets.numpy())

    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    try:
        auroc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auroc = 0.5

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auroc": auroc}


def train_xception(
    train_manifest: str,
    val_manifest: str,
    output_dir: str = "models",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2e-4,
    max_train_samples: int = None,
    max_val_samples: int = None
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training Xception on device: %s", device)

    train_ds = FaceDataset(train_manifest, is_train=True, max_samples=max_train_samples)
    val_ds = FaceDataset(val_manifest, is_train=False, max_samples=max_val_samples)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Create Xception model
    logger.info("Initializing timm 'xception' (num_classes=2, input=299x299)")
    model = timm.create_model("xception", pretrained=True, num_classes=2)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    best_f1 = 0.0
    best_weights_path = out_path / "xception_ffpp_best.pth"

    for epoch in range(1, epochs + 1):
        logger.info("--- Starting Epoch %d/%d (LR: %.6f) ---", epoch, epochs, optimizer.param_groups[0]['lr'])
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        scheduler.step()

        metrics = evaluate(model, val_loader, device)
        logger.info("Epoch %d Val Metrics: Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | AUROC=%.4f",
                    epoch, metrics['accuracy'], metrics['precision'], metrics['recall'], metrics['f1'], metrics['auroc'])

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), str(best_weights_path))
            logger.info("=> New best validation F1 (%.4f)! Saved weights to %s", best_f1, best_weights_path)

    # Save metadata & config
    config = {
        "model_type": "xception",
        "num_classes": 2,
        "id2label": {"0": "Real", "1": "Fake"},
        "label2id": {"Real": 0, "Fake": 1},
        "input_size": [3, 299, 299],
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "best_val_f1": float(best_f1)
    }
    with open(out_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    logger.info("Saved config.json to %s", out_path / "config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Xception on FaceForensics++")
    parser.add_argument("--train", type=str, required=True, help="Path to manifest_train.csv")
    parser.add_argument("--val", type=str, required=True, help="Path to manifest_val.csv")
    parser.add_argument("--out", type=str, default="models", help="Output directory for weights/config")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max-train", type=int, default=None, help="Max train samples")
    parser.add_argument("--max-val", type=int, default=None, help="Max val samples")
    args = parser.parse_args()

    train_xception(
        train_manifest=args.train,
        val_manifest=args.val,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train_samples=args.max_train,
        max_val_samples=args.max_val
    )
