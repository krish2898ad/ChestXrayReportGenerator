"""
train_classifier.py
-------------------
Fine-tunes DenseNet-121 (TorchXRayVision) on MIMIC-CXR data.

Labels are extracted from radiology report text using negation-aware
keyword rules. The final FC layer is replaced and only the last
DenseBlock + FC are trained (frozen backbone = faster, less overfitting).

Usage:
    python src/train_classifier.py \
        --metadata_csv index/mimic_metadata_found.csv \
        --output_dir models \
        --epochs 10 \
        --batch_size 16 \
        --lr 0.0001
"""

import argparse
import os
import json
import re
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import torchxrayvision as xrv

class ScaleToXRV:
    """Scale [0,1] tensor to [-1024, 1024] for TorchXRayVision."""
    def __call__(self, x):
        return x * 2048.0 - 1024.0



# ──────────────────────────────────────────────────────────────────────────────
# Disease labels and negation-aware extraction rules
# ──────────────────────────────────────────────────────────────────────────────

LABELS = [
    "Pneumonia",
    "Effusion",
    "Pneumothorax",
    "Cardiomegaly",
    "Atelectasis",
    "Edema",
    "No Finding",
]

# Each rule: (positive_pattern, negation_pattern)
# A label is POSITIVE if positive_pattern matches AND negation_pattern does NOT match nearby
LABEL_RULES = {
    "Pneumonia": (
        r'pneumonia|consolidat(?:ion|ed)',
        r'no\s+(?:pneumonia|consolidat)|without\s+pneumonia|'
        r'cannot\s+exclude|not\s+exclude|no\s+evidence\s+of\s+pneumonia'
    ),
    "Effusion": (
        r'pleural\s+effusion|effusion',
        r'no\s+(?:pleural\s+)?effusion|without\s+effusion|'
        r'no\s+evidence\s+of\s+effusion'
    ),
    "Pneumothorax": (
        r'pneumothorax',
        r'no\s+pneumothorax|without\s+pneumothorax|'
        r'no\s+evidence\s+of\s+pneumothorax'
    ),
    "Cardiomegaly": (
        r'cardiomegaly|enlarged\s+(?:cardiac|heart)|cardiac\s+enlarg|'
        r'heart\s+(?:is\s+)?(?:mildly\s+)?enlarg',
        r'no\s+cardiomegaly|normal\s+(?:cardiac|heart)\s+size|'
        r'heart\s+(?:is\s+)?normal'
    ),
    "Atelectasis": (
        r'atelectasis|atelectatic',
        r'no\s+atelectasis|without\s+atelectasis'
    ),
    "Edema": (
        r'(?:pulmonary\s+)?(?:edema|oedema)|vascular\s+congestion|'
        r'interstitial\s+(?:edema|oedema)',
        r'no\s+(?:pulmonary\s+)?(?:edema|oedema)|without\s+edema|'
        r'no\s+evidence\s+of\s+edema'
    ),
    "No Finding": (
        r'no\s+acute|no\s+active|unremarkable|within\s+normal\s+limits|'
        r'normal\s+(?:chest|cardiac|cardio)|no\s+acute\s+cardiopulmonary',
        r'(?!x)x'  # never negated — always match if positive found
    ),
}


def extract_labels(report: str) -> np.ndarray:
    """
    Extract multi-label binary vector from a radiology report string.
    Uses negation-aware regex: positive match AND no negation nearby.

    Returns np.ndarray of shape (7,), dtype float32, values 0 or 1.
    """
    if not isinstance(report, str) or not report.strip():
        return np.zeros(len(LABELS), dtype=np.float32)

    text = report.lower()
    vec = np.zeros(len(LABELS), dtype=np.float32)

    for i, label in enumerate(LABELS):
        pos_pat, neg_pat = LABEL_RULES[label]
        pos_match = bool(re.search(pos_pat, text))
        neg_match = bool(re.search(neg_pat, text))
        vec[i] = float(pos_match and not neg_match)

    # If nothing found at all, mark as No Finding
    if vec.sum() == 0:
        vec[LABELS.index("No Finding")] = 1.0

    return vec


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class MIMICFineTuneDataset(Dataset):

    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.augment = augment

        base = [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
        ]
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ] if augment else []

        self.transform = transforms.Compose(
            base + aug + [
                transforms.ToTensor(),
                ScaleToXRV(),
            ]
        )

        # Pre-extract labels for all rows
        print("[DATA] Extracting labels from reports …")
        self.labels = np.stack(
            self.df["report"].apply(extract_labels).values
        ).astype(np.float32)
        print(f"[DATA] Label distribution (positive rate):")
        for i, lbl in enumerate(LABELS):
            rate = self.labels[:, i].mean()
            print(f"       {lbl:<20} {rate:.1%}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.loc[idx, "image_path"]
        label = self.labels[idx]
        try:
            img = Image.open(path).convert("L")
            tensor = self.transform(img)
        except Exception:
            tensor = torch.zeros(1, 224, 224)
        return tensor, torch.tensor(label, dtype=torch.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Model — fine-tune last DenseBlock + new FC head
# ──────────────────────────────────────────────────────────────────────────────

class FineTunedDenseNet(nn.Module):

    def __init__(self, num_classes: int = 7, weights: str = "densenet121-res224-all"):
        super().__init__()
        base = xrv.models.DenseNet(weights=weights)

        # Keep full feature extractor
        self.features = base.features

        # Freeze all layers first
        for param in self.features.parameters():
            param.requires_grad = False

        # Unfreeze only the last DenseBlock (denseblock4) and norm5
        for name, param in self.features.named_parameters():
            if "denseblock4" in name or "norm5" in name:
                param.requires_grad = True

        # New classification head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)   # (B, 1024)
        return self.classifier(feat)        # (B, num_classes) — raw logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalised 1024-d embedding (for FAISS)."""
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)
        return nn.functional.normalize(feat, p=2, dim=1)


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def compute_auc(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    aucs = {}
    for i, lbl in enumerate(LABELS):
        try:
            if y_true[:, i].sum() > 0 and y_true[:, i].sum() < len(y_true):
                aucs[lbl] = roc_auc_score(y_true[:, i], y_pred[:, i])
            else:
                aucs[lbl] = float("nan")
        except Exception:
            aucs[lbl] = float("nan")
    valid = [v for v in aucs.values() if not np.isnan(v)]
    aucs["mean"] = float(np.mean(valid)) if valid else float("nan")
    return aucs


def train(
    metadata_csv: str,
    output_dir: str,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    val_split: float = 0.1,
    weights: str = "densenet121-res224-all",
    num_workers: int = 0,
    pa_only: bool = True,
) -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device : {device}")
    os.makedirs(output_dir, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_csv(metadata_csv)
    if pa_only and "view" in df.columns:
        df = df[df["view"] == "PA"].reset_index(drop=True)
        print(f"[TRAIN] PA-only: {len(df)} images")

    # Train / val split
    val_n  = int(len(df) * val_split)
    df     = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df_val = df.iloc[:val_n].reset_index(drop=True)
    df_tr  = df.iloc[val_n:].reset_index(drop=True)
    print(f"[TRAIN] Train: {len(df_tr)} | Val: {len(df_val)}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = MIMICFineTuneDataset(df_tr, augment=True)
    val_ds   = MIMICFineTuneDataset(df_val, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"[TRAIN] Loading DenseNet-121 ({weights}) …")
    model = FineTunedDenseNet(num_classes=len(LABELS), weights=weights).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # ── Loss + optimiser ──────────────────────────────────────────────────────
    # Weighted BCE to handle class imbalance
    pos_weight = torch.tensor(
        [(1 - train_ds.labels[:, i].mean()) / (train_ds.labels[:, i].mean() + 1e-6)
         for i in range(len(LABELS))],
        dtype=torch.float32,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Training ──────────────────────────────────────────────────────────────
    best_auc  = 0.0
    history   = []

    for epoch in range(1, epochs + 1):
        # — Train —
        model.train()
        train_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(imgs)

        train_loss /= len(train_ds)

        # — Validate —
        model.eval()
        val_loss  = 0.0
        all_preds = []
        all_true  = []

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]  "):
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss   = criterion(logits, labels)
                val_loss += loss.item() * len(imgs)
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(preds)
                all_true.append(labels.cpu().numpy())

        val_loss  /= len(val_ds)
        all_preds  = np.concatenate(all_preds)
        all_true   = np.concatenate(all_true)
        aucs       = compute_auc(all_true, all_preds)
        mean_auc   = aucs["mean"]

        scheduler.step()

        print(f"\n[Epoch {epoch:>2}] train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | mean_AUC={mean_auc:.4f}")
        for lbl, auc in aucs.items():
            if lbl != "mean":
                print(f"         {lbl:<20} AUC={auc:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "mean_auc": round(mean_auc, 4),
            "per_class_auc": {k: round(v, 4) for k, v in aucs.items() if k != "mean"},
        })

        # Save best model
        if mean_auc > best_auc:
            best_auc = mean_auc
            ckpt_path = os.path.join(output_dir, "densenet121_mimic_finetuned.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "mean_auc": mean_auc,
                "labels": LABELS,
            }, ckpt_path)
            print(f"  ✅ Best model saved (AUC={best_auc:.4f}) → {ckpt_path}")

    # Save training history
    hist_path = os.path.join(output_dir, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[TRAIN] Done. Best mean AUC: {best_auc:.4f}")
    print(f"[TRAIN] History saved → {hist_path}")
    print(f"[TRAIN] Model saved  → {os.path.join(output_dir, 'densenet121_mimic_finetuned.pt')}")
    print(f"\nNext step: use the fine-tuned model in the pipeline:")
    print(f"  python src/pipeline.py --model models/densenet121_mimic_finetuned.pt ...")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune DenseNet-121 on MIMIC-CXR")
    p.add_argument("--metadata_csv", default="index/mimic_metadata_found.csv")
    p.add_argument("--output_dir",   default="models")
    p.add_argument("--epochs",       type=int,   default=10)
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--val_split",    type=float, default=0.1)
    p.add_argument("--weights",      default="densenet121-res224-all")
    p.add_argument("--workers",      type=int,   default=0)
    p.add_argument("--pa_only",      action="store_true", default=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        weights=args.weights,
        num_workers=args.workers,
        pa_only=args.pa_only,
    )
