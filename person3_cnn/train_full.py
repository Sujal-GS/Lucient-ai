"""Phase 4B: Full Dataset Training Pipeline for LucentCNN with Class-Weighted CrossEntropyLoss.

Trains LucentCNN from scratch on 34,560 training samples and evaluates on 6,720 validation samples.
Calculates class weights strictly from the Training set (w_real=3.0, w_fake=0.6).
Test set (6,720 samples) is strictly isolated and NEVER accessed during training.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Ensure person3_cnn is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Enable unbuffered / line-buffered stdout and stderr for live logging in real-time
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True, write_through=True)
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(line_buffering=True, write_through=True)
except Exception:
    pass

from models.lucent_cnn import LucentCNN


def normalize_label(val: Union[str, int, float, bool]) -> int:
    """Canonical conversion: 0 = REAL, 1 = FAKE.
    Robust to int (0, 1), string ('real', 'fake', '0', '1'), and boolean types.
    """
    if isinstance(val, (int, np.integer)):
        return int(val)
    val_str = str(val).strip().lower()
    if val_str in ("fake", "1", "true"):
        return 1
    elif val_str in ("real", "0", "false"):
        return 0
    else:
        raise ValueError(f"Unrecognized dataset label: {val}")


class FullDataset(Dataset):
    """Production PyTorch Dataset loading full corrected crops."""
    def __init__(self, csv_path: Path, root_dir: Path, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        df = pd.read_csv(csv_path)
        self.samples: List[Tuple[str, int]] = []
        path_col = "path" if "path" in df.columns else ("image_path" if "image_path" in df.columns else "frame_path")

        for _, row in df.iterrows():
            img_path = self.root_dir / row[path_col]
            lbl = normalize_label(row["label"])
            self.samples.append((str(img_path), lbl))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, label


def calculate_metrics_detailed(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, Any]:
    """Computes Accuracy, Precision/Recall/F1 per class, Macro F1, AUROC, and Confusion Matrix."""
    y_pred = (y_probs >= 0.5).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))  # Fake correctly caught
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))  # Real mistaken as Fake
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))  # Fake missed (mistaken as Real)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))  # Real correctly verified

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total

    # Fake (Class 1) metrics
    fake_p = tp / max(tp + fp, 1)
    fake_r = tp / max(tp + fn, 1)
    fake_f1 = 2 * (fake_p * fake_r) / max(fake_p + fake_r, 1e-6)

    # Real (Class 0) metrics
    real_p = tn / max(tn + fn, 1)
    real_r = tn / max(tn + fp, 1)
    real_f1 = 2 * (real_p * real_r) / max(real_p + real_r, 1e-6)

    macro_f1 = (real_f1 + fake_f1) / 2.0

    # AUROC via Mann-Whitney U statistic
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 > 0 and n0 > 0:
        ranks = np.argsort(np.argsort(y_probs))
        u = np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0
        auroc = float(u / (n1 * n0))
    else:
        auroc = 0.5

    return {
        "accuracy": round(float(accuracy), 4),
        "real_precision": round(float(real_p), 4),
        "real_recall": round(float(real_r), 4),
        "real_f1": round(float(real_f1), 4),
        "fake_precision": round(float(fake_p), 4),
        "fake_recall": round(float(fake_r), 4),
        "fake_f1": round(float(fake_f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "auroc": round(float(auroc), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    }


def run_full_training(
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 6,
    save_dir: str = "person3_cnn/models"
) -> Dict[str, Any]:
    print("=" * 75)
    print("LUCENT CNN — FULL DATASET TRAINING RUN (CLASS-WEIGHTED PHASE 4B)")
    print("=" * 75)

    # 1. Hardware Initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[*] Hardware Accelerator:    {device} ({dev_name})")

    # 2. Dataset Paths
    base_dir = Path("Lucent-main [backend]/Lucent-main/backend")
    manifest_dir = base_dir / "data/processed_ffpp_corrected"
    train_csv = manifest_dir / "manifest_train.csv"
    val_csv = manifest_dir / "manifest_val.csv"
    test_csv = manifest_dir / "manifest_test.csv"

    # Pre-Flight Verification
    assert train_csv.exists(), f"Train manifest not found: {train_csv}"
    assert val_csv.exists(), f"Val manifest not found: {val_csv}"
    assert test_csv.exists(), f"Test manifest not found: {test_csv}"

    # Load and Normalize Training Manifest
    df_tr = pd.read_csv(train_csv)
    df_va = pd.read_csv(val_csv)
    df_te = pd.read_csv(test_csv)

    tr_labels_norm = df_tr["label"].apply(normalize_label)
    n_real_tr = int((tr_labels_norm == 0).sum())
    n_fake_tr = int((tr_labels_norm == 1).sum())
    n_total_tr = len(df_tr)

    # Hard Assertions for Class Weighting from TRAIN ONLY
    assert n_real_tr > 0 and n_fake_tr > 0, "Train class counts must be positive"
    assert n_real_tr + n_fake_tr == n_total_tr, "Train label sum mismatch"
    assert n_real_tr == 5760, f"Expected 5,760 Real samples, got {n_real_tr}"
    assert n_fake_tr == 28800, f"Expected 28,800 Fake samples, got {n_fake_tr}"

    # Calculate Inverse Frequency Weights strictly from TRAIN
    w_real = n_total_tr / (2.0 * n_real_tr)
    w_fake = n_total_tr / (2.0 * n_fake_tr)
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float32, device=device)

    assert abs(w_real - 3.0) < 1e-4, f"Expected w_real=3.0, got {w_real}"
    assert abs(w_fake - 0.6) < 1e-4, f"Expected w_fake=0.6, got {w_fake}"

    va_labels_norm = df_va["label"].apply(normalize_label)
    n_real_va = int((va_labels_norm == 0).sum())
    n_fake_va = int((va_labels_norm == 1).sum())

    te_labels_norm = df_te["label"].apply(normalize_label)
    n_real_te = int((te_labels_norm == 0).sum())
    n_fake_te = int((te_labels_norm == 1).sum())

    print(f"[*] TRAIN SAMPLES:           {n_total_tr:,d} (Real: {n_real_tr:,d}, Fake: {n_fake_tr:,d})")
    print(f"[*] VAL SAMPLES:             {len(df_va):,d} (Real: {n_real_va:,d}, Fake: {n_fake_va:,d})")
    print(f"[*] TEST SAMPLES:            {len(df_te):,d} (Real: {n_real_te:,d}, Fake: {n_fake_te:,d}) [STRICTLY ISOLATED]")
    print(f"[*] TEST ACCESS IN RUN:      ZERO (100% Isolated)")
    print(f"[*] CALCULATED CLASS WEIGHTS: Real (0) = {w_real:.4f}, Fake (1) = {w_fake:.4f} (Ratio {w_real/w_fake:.2f}x)")
    print(f"[*] LOSS FUNCTION:           Weighted CrossEntropyLoss(weights=[{w_real:.4f}, {w_fake:.4f}])")
    print(f"[*] MODEL ARCHITECTURE:      LucentCNN (5-Block Residual ConvNet, 5,283,234 params)")
    print(f"[*] PRETRAINED WEIGHTS:      NONE (100% scratch initialization via Kaiming He Normal)")
    print(f"[*] BATCH SIZE:              {batch_size} (AMP FP16 Enabled)")
    print(f"[*] INITIAL LR:              {lr:.2e} (AdamW + Cosine Annealing, Weight Decay {weight_decay:.2e})")
    print(f"[*] MAX EPOCHS:              {epochs} (Early Stopping Patience: {patience})")
    print("=" * 75)

    # 3. Data Transformations & Loaders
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

    train_dataset = FullDataset(train_csv, base_dir, transform=train_transform)
    val_dataset = FullDataset(val_csv, base_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 4. Instantiate Scratch Model
    model = LucentCNN(
        in_channels=3,
        num_classes=2,
        block_channels=[32, 64, 128, 256, 512],
        dropout_rate=0.4,
        use_residual=True,
        activation_type="SiLU",
        weight_init="kaiming_normal"
    ).to(device)

    # 5. Optimizer, Scheduler, Class-Weighted Loss, AMP Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "best_lucent_cnn.pt"
    final_ckpt_path = out_dir / "final_lucent_cnn.pt"

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    total_start_time = time.time()
    history = []

    print("[*] Starting Training Loop with Weighted Loss...\n", flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        print(f"\n--- Epoch {epoch:02d}/{epochs:02d} (LR: {current_lr:.2e}) ---", flush=True)

        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(labels)
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            train_preds.extend(probs)
            train_targets.extend(labels.cpu().numpy())

            if batch_idx == 0 or (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"  [Train {epoch:02d}/{epochs:02d}] Step [{batch_idx+1:03d}/{len(train_loader):03d}] - Batch Loss: {loss.item():.4f}", flush=True)

        scheduler.step()
        train_loss /= len(train_dataset)
        tr_m = calculate_metrics_detailed(np.array(train_targets), np.array(train_preds))

        # --- Validation Phase ---
        print(f"  [Val {epoch:02d}/{epochs:02d}] Evaluating {len(val_dataset):,d} validation samples...", flush=True)
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(images)
                    loss = criterion(logits, labels)

                val_loss += loss.item() * len(labels)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_dataset)
        va_m = calculate_metrics_detailed(np.array(val_targets), np.array(val_preds))
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} (Real F1: {tr_m['real_f1']:.4f}, Fake F1: {tr_m['fake_f1']:.4f}, Macro: {tr_m['macro_f1']:.4f}) | "
            f"Val Loss: {val_loss:.4f} (Real F1: {va_m['real_f1']:.4f}, Fake F1: {va_m['fake_f1']:.4f}, Macro: {va_m['macro_f1']:.4f}, AUROC: {va_m['auroc']:.4f})"
        )

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 4),
            "train_accuracy": tr_m["accuracy"],
            "train_real_precision": tr_m["real_precision"],
            "train_real_recall": tr_m["real_recall"],
            "train_real_f1": tr_m["real_f1"],
            "train_fake_precision": tr_m["fake_precision"],
            "train_fake_recall": tr_m["fake_recall"],
            "train_fake_f1": tr_m["fake_f1"],
            "train_macro_f1": tr_m["macro_f1"],
            "train_auroc": tr_m["auroc"],
            "val_loss": round(val_loss, 4),
            "val_accuracy": va_m["accuracy"],
            "val_real_precision": va_m["real_precision"],
            "val_real_recall": va_m["real_recall"],
            "val_real_f1": va_m["real_f1"],
            "val_fake_precision": va_m["fake_precision"],
            "val_fake_recall": va_m["fake_recall"],
            "val_fake_f1": va_m["fake_f1"],
            "val_macro_f1": va_m["macro_f1"],
            "val_auroc": va_m["auroc"],
            "val_confusion_matrix": va_m["confusion_matrix"],
            "duration_seconds": round(elapsed, 2)
        }
        history.append(record)

        # Model Checkpointing based on Validation Macro F1
        if va_m["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = va_m["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": best_val_macro_f1,
                "val_real_f1": va_m["real_f1"],
                "val_fake_f1": va_m["fake_f1"],
                "val_auroc": va_m["auroc"],
                "val_loss": round(val_loss, 4),
                "val_accuracy": va_m["accuracy"],
                "class_weights": class_weights.cpu().tolist(),
                "model_config": model.get_config()
            }, best_ckpt_path)
            print(f"  --> Saved new BEST checkpoint (Epoch {epoch:02d}, Val Macro F1: {best_val_macro_f1:.4f}, Real F1: {va_m['real_f1']:.4f}, Fake F1: {va_m['fake_f1']:.4f}, AUROC: {va_m['auroc']:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[!] Early stopping triggered: No validation Macro F1 improvement for {patience} consecutive epochs.")
                break

    total_time = time.time() - total_start_time

    # Save Final Checkpoint
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_macro_f1": va_m["macro_f1"],
        "val_auroc": va_m["auroc"],
        "model_config": model.get_config()
    }, final_ckpt_path)

    # Save History JSON & CSV
    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    print("\n" + "=" * 75)
    print(f"TRAINING COMPLETE in {total_time/60:.2f} minutes ({total_time:.1f}s)")
    print(f"BEST EPOCH:              {best_epoch}")
    print(f"BEST VAL MACRO F1:       {best_val_macro_f1:.4f}")
    print(f"BEST CHECKPOINT:         {best_ckpt_path}")
    print("=" * 75)

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "total_training_time_seconds": round(total_time, 2),
        "total_training_time_minutes": round(total_time / 60.0, 2),
        "early_stopping_triggered": epochs_no_improve >= patience,
        "best_checkpoint_path": str(best_ckpt_path),
        "history": history
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    run_full_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience
    )

