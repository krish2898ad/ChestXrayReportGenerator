"""
retrain_cnn_advanced.py
-----------------------
Retrains DenseNet-121 from the existing checkpoint with 5 improvements
over train_classifier.py:

IMPROVEMENT 1 — Progressive Unfreezing
    Phase 1 (epochs 1-3):  Train only classifier head (same as before)
    Phase 2 (epochs 4-6):  Unfreeze DenseBlock4 + norm5
    Phase 3 (epochs 7-10): Unfreeze DenseBlock3 too (more backbone)
    Each phase uses a lower LR for older layers (discriminative LR)

IMPROVEMENT 2 — Focal Loss
    Replaces BCE — focuses training on hard/uncertain examples
    Reduces influence of easy negatives (e.g. obvious No Finding cases)
    Particularly helps weak classes: Pneumonia, Effusion

IMPROVEMENT 3 — Class-Specific Loss Weighting
    Pneumonia and Effusion get 2x more weight in the loss
    Based on their poor AUC (0.61-0.62) from first training run

IMPROVEMENT 4 — Cosine Annealing with Warm Restarts (SGDR)
    LR restarts every N epochs — helps escape local minima
    Previous training just used plain cosine decay

IMPROVEMENT 5 — Mixup Augmentation
    Blends two training images + their labels
    Forces model to learn smoother decision boundaries
    Particularly useful for multi-label classification

Usage:
    # Resume from existing checkpoint and retrain
    python src/retrain_cnn_advanced.py \
        --metadata_csv index/mimic_metadata_found.csv \
        --checkpoint   models/densenet121_mimic_finetuned.pt \
        --output_dir   models \
        --epochs       15 \
        --batch_size   32

    # Train from scratch with all improvements (no checkpoint)
    python src/retrain_cnn_advanced.py \
        --metadata_csv index/mimic_metadata_found.csv \
        --output_dir   models \
        --epochs       15 \
        --batch_size   32
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
import torchxrayvision as xrv
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# LABELS + EXTRACTION (same as before)
# ══════════════════════════════════════════════════════════════════════════════

LABELS = [
    "Pneumonia", "Effusion", "Pneumothorax",
    "Cardiomegaly", "Atelectasis", "Edema", "No Finding"
]

# Classes that need extra attention based on previous training
WEAK_CLASSES    = ["Pneumonia", "Effusion"]         # AUC ~0.61-0.62
STRONG_CLASSES  = ["Cardiomegaly", "Atelectasis"]   # AUC ~0.90

LABEL_RULES = {
    "Pneumonia": (
        r"pneumonia|consolidat(?:ion|ed)",
        r"no\s+(?:pneumonia|consolidat)|without\s+pneumonia|"
        r"no\s+evidence\s+of\s+pneumonia|no\s+focal\s+consolidation",
    ),
    "Effusion": (
        r"pleural\s+effusion|(?:small|moderate|large)\s+effusion|"
        r"blunting.*costophrenic",
        r"no\s+(?:pleural\s+)?effusion|without\s+effusion|"
        r"no\s+evidence\s+of\s+effusion",
    ),
    "Pneumothorax": (
        r"pneumothorax",
        r"no\s+pneumothorax|without\s+pneumothorax|"
        r"no\s+evidence\s+of\s+pneumothorax",
    ),
    "Cardiomegaly": (
        r"cardiomegaly|enlarged\s+(?:cardiac|heart)|"
        r"cardiac\s+silhouette\s+is\s+(?:mildly\s+)?enlarg|"
        r"heart\s+(?:size\s+is\s+)?(?:mildly\s+)?enlarg",
        r"no\s+cardiomegaly|normal\s+(?:cardiac|heart)\s+size|"
        r"heart\s+(?:is\s+)?(?:normal|unremarkable)|"
        r"cardiomediastinal\s+silhouette\s+is\s+(?:normal|unremarkable|"
        r"within\s+normal)",
    ),
    "Atelectasis": (
        r"atelectasis|atelectatic|volume\s+loss|subsegmental\s+opac",
        r"no\s+atelectasis|without\s+atelectasis",
    ),
    "Edema": (
        r"pulmonary\s+(?:edema|oedema)|interstitial\s+(?:edema|oedema)|"
        r"vascular\s+congestion|perihilar\s+haziness|(?:edema|oedema)",
        r"no\s+(?:pulmonary\s+)?(?:edema|oedema)|without\s+(?:edema|oedema)",
    ),
    "No Finding": (
        r"no\s+acute\s+cardiopulmonary|no\s+acute\s+(?:finding|process)|"
        r"unremarkable|within\s+normal\s+limits|clear\s+lungs",
        r"(?!x)x",
    ),
}


def extract_label_vector(report: str) -> np.ndarray:
    if not isinstance(report, str) or not report.strip():
        return np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    text = report.lower()
    vec  = np.zeros(len(LABELS), dtype=np.float32)
    for i, lbl in enumerate(LABELS):
        pos, neg = LABEL_RULES[lbl]
        if re.search(pos, text) and not re.search(neg, text):
            vec[i] = 1.0
    if vec.sum() == 0:
        vec[LABELS.index("No Finding")] = 1.0
    return vec


# ══════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 2 — FOCAL LOSS
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Binary Focal Loss for multi-label classification.

    gamma: focusing parameter (higher = more focus on hard examples)
           gamma=0 → standard BCE
           gamma=2 → standard focal loss (recommended)

    alpha: per-class weight tensor (shape: num_classes)
           used to up-weight weak classes
    """

    def __init__(
        self,
        gamma:      float = 2.0,
        alpha:      Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        reduction:  str = "mean",
    ):
        super().__init__()
        self.gamma      = gamma
        self.alpha      = alpha
        self.pos_weight = pos_weight
        self.reduction  = reduction

    def forward(
        self,
        logits: torch.Tensor,   # (B, C) raw logits
        targets: torch.Tensor,  # (B, C) binary targets
    ) -> torch.Tensor:

        # Standard BCE probability
        probs    = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        # Focal weight: (1 - p_t)^gamma
        p_t          = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma
        focal_loss   = focal_weight * bce_loss

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha_t    = self.alpha.unsqueeze(0).expand_as(focal_loss)
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ══════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 5 — MIXUP AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def mixup_batch(
    images:  torch.Tensor,
    labels:  torch.Tensor,
    alpha:   float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies Mixup to a batch: blends pairs of images and their labels.
    lambda ~ Beta(alpha, alpha)
    mixed_x = lambda * x_i + (1-lambda) * x_j
    mixed_y = lambda * y_i + (1-lambda) * y_j
    """
    if alpha <= 0:
        return images, labels

    lam   = float(np.random.beta(alpha, alpha))
    B     = images.size(0)
    idx   = torch.randperm(B, device=images.device)

    mixed_images = lam * images + (1 - lam) * images[idx]
    mixed_labels = lam * labels + (1 - lam) * labels[idx]
    return mixed_images, mixed_labels


# ══════════════════════════════════════════════════════════════════════════════
# MODEL — with progressive unfreezing support
# ══════════════════════════════════════════════════════════════════════════════

class AdvancedDenseNet(nn.Module):
    """
    DenseNet-121 with:
    - Larger classifier head (better capacity)
    - Batch normalisation in head (more stable training)
    - Progressive unfreezing API
    """

    def __init__(
        self,
        num_classes: int = 7,
        weights:     str = "densenet121-res224-all",
        dropout:     float = 0.4,
    ):
        super().__init__()
        base = xrv.models.DenseNet(weights=weights)
        self.features = base.features

        # Freeze entire backbone initially
        for param in self.features.parameters():
            param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Improved classifier head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(1024),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

        # Initialise new layers with kaiming normal
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Progressive unfreezing ────────────────────────────────────────────────

    def freeze_all_backbone(self) -> None:
        """Phase 1: only classifier trains."""
        for param in self.features.parameters():
            param.requires_grad = False
        self._print_trainable()

    def unfreeze_phase2(self) -> None:
        """Phase 2: unfreeze DenseBlock4 + norm5."""
        for name, param in self.features.named_parameters():
            if "denseblock4" in name or "norm5" in name:
                param.requires_grad = True
        self._print_trainable()

    def unfreeze_phase3(self) -> None:
        """Phase 3: also unfreeze DenseBlock3 + transition3."""
        for name, param in self.features.named_parameters():
            if any(k in name for k in ["denseblock3", "transition3",
                                        "denseblock4", "norm5"]):
                param.requires_grad = True
        self._print_trainable()

    def unfreeze_all(self) -> None:
        """Unfreeze entire backbone (use only with very low LR)."""
        for param in self.features.parameters():
            param.requires_grad = True
        self._print_trainable()

    def _print_trainable(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print("[MODEL] Trainable:", str(trainable) + "/" + str(total),
              "(" + str(round(100 * trainable / total, 1)) + "%)")

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)
        return self.classifier(feat)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)
        return F.normalize(feat, p=2, dim=1)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD CHECKPOINT — supports both old and new model format
# ══════════════════════════════════════════════════════════════════════════════

def load_checkpoint(
    model:      AdvancedDenseNet,
    ckpt_path:  str,
    device:     torch.device,
    strict:     bool = False,
) -> int:
    """
    Load weights from checkpoint into the new model.
    strict=False allows loading even if head architecture changed.
    Returns starting epoch.
    """
    print("[CKPT] Loading checkpoint:", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device)

    state_dict = ckpt.get("model_state_dict", ckpt)

    # Try strict load first
    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        print("[CKPT] Loaded (strict=True)")
    except RuntimeError:
        # Keys don't match exactly — load backbone only
        print("[CKPT] Strict load failed — loading backbone weights only")
        backbone_state = {
            k: v for k, v in state_dict.items()
            if k.startswith("features")
        }
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)
        print("[CKPT] Backbone loaded. Classifier will train from scratch.")

    if missing:
        print("[CKPT] Missing keys:", len(missing),
              "(will be randomly initialised)")
    if unexpected:
        print("[CKPT] Unexpected keys:", len(unexpected), "(ignored)")

    start_epoch = ckpt.get("epoch", 0)
    prev_auc    = ckpt.get("mean_auc", 0.0)
    print("[CKPT] Previous best AUC:", prev_auc,
          "| Resuming from epoch", start_epoch)
    return start_epoch


# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════

class ScaleToXRV:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2048.0 - 1024.0


class CXRDataset(Dataset):

    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df = df.reset_index(drop=True)

        base = [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
        ]
        aug = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ] if augment else []

        self.transform = transforms.Compose(
            base + aug + [transforms.ToTensor(), ScaleToXRV()]
        )

        print("[DATA] Extracting labels ...")
        self.labels = np.stack(
            self.df["report"].apply(extract_label_vector).values
        ).astype(np.float32)

        print("[DATA] Label distribution:")
        for i, lbl in enumerate(LABELS):
            rate = self.labels[:, i].mean()
            bar  = chr(9608) * int(rate * 20)
            print("       " + lbl.ljust(20) + str(round(rate * 100, 1)).rjust(6) + "%  " + bar)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.df.loc[idx, "image_path"]
        try:
            img    = Image.open(path).convert("L")
            tensor = self.transform(img)
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            tensor = torch.zeros(1, 224, 224)
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


# ══════════════════════════════════════════════════════════════════════════════
# DISCRIMINATIVE LEARNING RATES
# ══════════════════════════════════════════════════════════════════════════════

def get_optimizer(
    model:       AdvancedDenseNet,
    base_lr:     float,
    phase:       int,
) -> optim.Optimizer:
    """
    Discriminative LRs: older layers get lower LR to avoid catastrophic forgetting.
    Phase 1: only classifier
    Phase 2: classifier (base_lr) + DenseBlock4 (base_lr * 0.1)
    Phase 3: classifier (base_lr) + DB4 (base_lr * 0.1) + DB3 (base_lr * 0.01)
    """
    param_groups = [
        {
            "params": [p for n, p in model.classifier.named_parameters()
                       if p.requires_grad],
            "lr":     base_lr,
            "name":   "classifier",
        }
    ]

    if phase >= 2:
        db4_params = [
            p for n, p in model.features.named_parameters()
            if p.requires_grad and ("denseblock4" in n or "norm5" in n)
        ]
        if db4_params:
            param_groups.append({
                "params": db4_params,
                "lr":     base_lr * 0.1,
                "name":   "denseblock4",
            })

    if phase >= 3:
        db3_params = [
            p for n, p in model.features.named_parameters()
            if p.requires_grad and ("denseblock3" in n or "transition3" in n)
        ]
        if db3_params:
            param_groups.append({
                "params": db3_params,
                "lr":     base_lr * 0.01,
                "name":   "denseblock3",
            })

    print("[OPT] Param groups:")
    for g in param_groups:
        n_params = sum(p.numel() for p in g["params"])
        print("      " + g["name"].ljust(15) + " lr=" + str(g["lr"]) +
              "  params=" + str(n_params))

    return optim.AdamW(param_groups, weight_decay=1e-4)


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_auc(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    aucs = {}
    for i, lbl in enumerate(LABELS):
        try:
            if 0 < y_true[:, i].sum() < len(y_true):
                aucs[lbl] = roc_auc_score(y_true[:, i], y_pred[:, i])
            else:
                aucs[lbl] = float("nan")
        except Exception:
            aucs[lbl] = float("nan")
    valid        = [v for v in aucs.values() if not np.isnan(v)]
    aucs["mean"] = float(np.mean(valid)) if valid else float("nan")
    return aucs


def print_epoch_summary(
    epoch:    int,
    epochs:   int,
    phase:    int,
    tr_loss:  float,
    val_loss: float,
    aucs:     Dict[str, float],
    prev_auc: float,
) -> None:
    mean = aucs["mean"]
    delta = mean - prev_auc
    arrow = "+" if delta >= 0 else ""
    print("\n[Epoch " + str(epoch).rjust(2) + "/" + str(epochs) + "]"
          " Phase=" + str(phase) +
          "  train_loss=" + str(round(tr_loss, 4)) +
          "  val_loss=" + str(round(val_loss, 4)) +
          "  mean_AUC=" + str(round(mean, 4)) +
          "  (" + arrow + str(round(delta, 4)) + ")")
    print("  " + "-" * 54)
    for lbl, auc in aucs.items():
        if lbl == "mean":
            continue
        bar      = chr(9608) * int(auc * 20) if not np.isnan(auc) else ""
        weak_tag = " <-- WEAK" if lbl in WEAK_CLASSES else ""
        print("  " + lbl.ljust(20) + " AUC=" + str(round(auc, 4)) +
              "  " + bar + weak_tag)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train(
    metadata_csv:  str,
    output_dir:    str,
    checkpoint:    Optional[str] = None,
    epochs:        int   = 15,
    batch_size:    int   = 32,
    base_lr:       float = 5e-4,
    val_split:     float = 0.1,
    weights:       str   = "densenet121-res224-all",
    num_workers:   int   = 0,
    pa_only:       bool  = True,
    mixup_alpha:   float = 0.2,
    focal_gamma:   float = 2.0,
    dropout:       float = 0.4,
    # Progressive unfreezing schedule (epoch numbers)
    phase2_epoch:  int   = 4,    # unfreeze DenseBlock4 at this epoch
    phase3_epoch:  int   = 8,    # unfreeze DenseBlock3 at this epoch
    # Warm restart schedule
    restart_every: int   = 5,    # cosine restart every N epochs
    weak_class_weight: float = 2.0,  # extra weight for weak classes
) -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[TRAIN] Device:", device)
    os.makedirs(output_dir, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_csv(metadata_csv)
    if pa_only and "view" in df.columns:
        df = df[df["view"] == "PA"].reset_index(drop=True)
        print("[TRAIN] PA-only:", len(df), "images")

    df     = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n_val  = int(len(df) * val_split)
    df_val = df.iloc[:n_val].reset_index(drop=True)
    df_tr  = df.iloc[n_val:].reset_index(drop=True)
    print("[TRAIN] Train:", len(df_tr), "| Val:", len(df_val))

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("\n[TRAIN] Building training dataset ...")
    train_ds = CXRDataset(df_tr, augment=True)
    print("\n[TRAIN] Building validation dataset ...")
    val_ds   = CXRDataset(df_val, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\n[TRAIN] Loading model ...")
    model      = AdvancedDenseNet(
        num_classes=len(LABELS), weights=weights, dropout=dropout
    ).to(device)
    start_epoch = 0

    if checkpoint and os.path.exists(checkpoint):
        start_epoch = load_checkpoint(model, checkpoint, device)
    else:
        print("[TRAIN] No checkpoint — training from pretrained ImageNet weights")

    # Start in Phase 1
    current_phase = 1
    model.freeze_all_backbone()

    # ── IMPROVEMENT 2+3: Focal Loss with class-specific alpha ─────────────────
    # Compute pos_weight for class imbalance
    pos_weight = torch.tensor([
        (1 - train_ds.labels[:, i].mean()) / (train_ds.labels[:, i].mean() + 1e-6)
        for i in range(len(LABELS))
    ], dtype=torch.float32).to(device)

    # Alpha: extra weight for weak classes
    alpha = torch.ones(len(LABELS), dtype=torch.float32)
    for i, lbl in enumerate(LABELS):
        if lbl in WEAK_CLASSES:
            alpha[i] = weak_class_weight
    alpha = alpha.to(device)

    criterion = FocalLoss(
        gamma=focal_gamma,
        alpha=alpha,
        pos_weight=pos_weight,
    )
    print("[TRAIN] Using Focal Loss (gamma=" + str(focal_gamma) + ")")
    print("[TRAIN] Weak class boost: " + str(WEAK_CLASSES) +
          " x" + str(weak_class_weight))

    # ── IMPROVEMENT 4: Cosine Annealing with Warm Restarts ───────────────────
    optimizer = get_optimizer(model, base_lr, phase=1)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=restart_every, T_mult=1, eta_min=1e-6
    )

    # ── Training ──────────────────────────────────────────────────────────────
    best_auc  = 0.0
    prev_auc  = 0.0
    history   = []

    for epoch in range(1, epochs + 1):

        # ── IMPROVEMENT 1: Progressive unfreezing ────────────────────────────
        if epoch == phase2_epoch and current_phase < 2:
            print("\n[PHASE 2] Unfreezing DenseBlock4 + norm5 ...")
            model.unfreeze_phase2()
            current_phase = 2
            # Rebuild optimizer with discriminative LRs
            optimizer = get_optimizer(model, base_lr, phase=2)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=restart_every, T_mult=1, eta_min=1e-6
            )

        if epoch == phase3_epoch and current_phase < 3:
            print("\n[PHASE 3] Unfreezing DenseBlock3 + transition3 ...")
            model.unfreeze_phase3()
            current_phase = 3
            optimizer = get_optimizer(model, base_lr, phase=3)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=restart_every, T_mult=1, eta_min=1e-6
            )

        # ── Train epoch ───────────────────────────────────────────────────────
        model.train()
        tr_loss = 0.0
        n_tr    = 0

        for imgs, labels in tqdm(
            train_loader,
            desc="Epoch " + str(epoch) + "/" + str(epochs) +
                 " [P" + str(current_phase) + "]",
        ):
            imgs   = imgs.to(device)
            labels = labels.to(device)

            # IMPROVEMENT 5: Mixup augmentation
            imgs, labels = mixup_batch(imgs, labels, alpha=mixup_alpha)

            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            B        = imgs.size(0)
            tr_loss += loss.item() * B
            n_tr    += B

        scheduler.step(epoch)
        tr_loss /= n_tr

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss  = 0.0
        all_preds = []
        all_true  = []
        n_val_b   = 0

        with torch.no_grad():
            for imgs, labels in tqdm(
                val_loader, desc="Epoch " + str(epoch) + " [val]"
            ):
                imgs   = imgs.to(device)
                labels = labels.to(device)
                logits = model(imgs)
                loss   = criterion(logits, labels)
                val_loss  += loss.item() * imgs.size(0)
                n_val_b   += imgs.size(0)
                all_preds.append(torch.sigmoid(logits).cpu().numpy())
                all_true.append(labels.cpu().numpy())

        val_loss  /= n_val_b
        all_preds  = np.concatenate(all_preds)
        all_true   = np.concatenate(all_true)
        aucs       = compute_auc(all_true, all_preds)
        mean_auc   = aucs["mean"]

        print_epoch_summary(epoch, epochs, current_phase,
                            tr_loss, val_loss, aucs, prev_auc)

        history.append({
            "epoch":      epoch,
            "phase":      current_phase,
            "train_loss": round(tr_loss, 4),
            "val_loss":   round(val_loss, 4),
            "mean_auc":   round(mean_auc, 4),
            "per_class":  {k: round(v, 4) for k, v in aucs.items()
                           if k != "mean" and not np.isnan(v)},
            "lr":         round(optimizer.param_groups[0]["lr"], 7),
        })

        # ── Save best ─────────────────────────────────────────────────────────
        if mean_auc > best_auc:
            best_auc  = mean_auc
            ckpt_path = os.path.join(output_dir, "densenet121_advanced.pt")
            torch.save({
                "epoch":            epoch,
                "phase":            current_phase,
                "model_state_dict": model.state_dict(),
                "mean_auc":         mean_auc,
                "labels":           LABELS,
                "per_class_auc":    {k: round(v, 4) for k, v in aucs.items()},
            }, ckpt_path)
            print("  BEST model saved (AUC=" + str(round(best_auc, 4)) +
                  ") -> " + ckpt_path)

        prev_auc = mean_auc

    # ── Save history ──────────────────────────────────────────────────────────
    hist_path = os.path.join(output_dir, "advanced_training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("  RETRAINING COMPLETE")
    print("=" * 58)
    print("  Best mean AUC  :", round(best_auc, 4))
    print("  Previous AUC   : 0.7307  (train_classifier.py)")
    print("  Improvement    : +" + str(round(best_auc - 0.7307, 4)))
    print("  Model saved    ->", os.path.join(output_dir, "densenet121_advanced.pt"))
    print("  History saved  ->", hist_path)
    print("\n  To use in pipeline, update MODEL_PATH to:")
    print("  models/densenet121_advanced.pt")
    print("=" * 58)

    # Print final AUC table
    best_ckpt = torch.load(
        os.path.join(output_dir, "densenet121_advanced.pt"),
        map_location="cpu"
    )
    best_aucs  = best_ckpt.get("per_class_auc", {})
    old_aucs   = {
        "Pneumonia": 0.6175, "Effusion": 0.6257,
        "Pneumothorax": 0.7154, "Cardiomegaly": 0.9023,
        "Atelectasis": 0.8108, "Edema": 0.6605,
        "No Finding": 0.7828,
    }
    print("\n  Per-class AUC comparison:")
    print("  " + "Label".ljust(20) + "Old".rjust(8) +
          "New".rjust(8) + "Change".rjust(10))
    print("  " + "-" * 48)
    for lbl in LABELS:
        old = old_aucs.get(lbl, 0)
        new = best_aucs.get(lbl, 0)
        if np.isnan(new):
            continue
        diff  = new - old
        arrow = "+" if diff >= 0 else ""
        print("  " + lbl.ljust(20) +
              str(round(old, 4)).rjust(8) +
              str(round(new, 4)).rjust(8) +
              (arrow + str(round(diff, 4))).rjust(10))


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Retrain DenseNet-121 with progressive unfreezing + focal loss",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  # Resume from existing checkpoint (recommended):
  python src/retrain_cnn_advanced.py \\
      --metadata_csv index/mimic_metadata_found.csv \\
      --checkpoint   models/densenet121_mimic_finetuned.pt \\
      --output_dir   models \\
      --epochs 15 --batch_size 32

  # Train from scratch with all improvements:
  python src/retrain_cnn_advanced.py \\
      --metadata_csv index/mimic_metadata_found.csv \\
      --output_dir   models \\
      --epochs 15 --batch_size 32

  # Aggressive unfreezing (if you have 8+ GB VRAM):
  python src/retrain_cnn_advanced.py \\
      --metadata_csv index/mimic_metadata_found.csv \\
      --checkpoint   models/densenet121_mimic_finetuned.pt \\
      --output_dir   models \\
      --epochs 15 --batch_size 16 \\
      --phase2_epoch 3 --phase3_epoch 6
        """
    )
    p.add_argument("--metadata_csv",  default="index/mimic_metadata_found.csv")
    p.add_argument("--checkpoint",    default=None,
                   help="Path to existing .pt checkpoint to resume from")
    p.add_argument("--output_dir",    default="models")
    p.add_argument("--epochs",        type=int,   default=15)
    p.add_argument("--batch_size",    type=int,   default=32)
    p.add_argument("--base_lr",       type=float, default=5e-4)
    p.add_argument("--val_split",     type=float, default=0.1)
    p.add_argument("--weights",       default="densenet121-res224-all")
    p.add_argument("--workers",       type=int,   default=0)
    p.add_argument("--mixup_alpha",   type=float, default=0.2,
                   help="Mixup alpha (0 = disabled, 0.2 = standard)")
    p.add_argument("--focal_gamma",   type=float, default=2.0,
                   help="Focal loss gamma (0 = standard BCE, 2 = standard focal)")
    p.add_argument("--dropout",       type=float, default=0.4)
    p.add_argument("--phase2_epoch",  type=int,   default=4,
                   help="Epoch to unfreeze DenseBlock4")
    p.add_argument("--phase3_epoch",  type=int,   default=8,
                   help="Epoch to unfreeze DenseBlock3")
    p.add_argument("--restart_every", type=int,   default=5,
                   help="Cosine annealing restart period (epochs)")
    p.add_argument("--weak_boost",    type=float, default=2.0,
                   help="Loss weight multiplier for weak classes (Pneumonia, Effusion)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_lr=args.base_lr,
        val_split=args.val_split,
        weights=args.weights,
        num_workers=args.workers,
        mixup_alpha=args.mixup_alpha,
        focal_gamma=args.focal_gamma,
        dropout=args.dropout,
        phase2_epoch=args.phase2_epoch,
        phase3_epoch=args.phase3_epoch,
        restart_every=args.restart_every,
        weak_class_weight=args.weak_boost,
    )
