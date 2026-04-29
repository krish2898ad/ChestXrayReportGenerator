"""
embed_images.py
---------------
Extracts 1024-d DenseNet-121 feature embeddings from chest X-ray images
using TorchXRayVision (CheXNet weights).

Usage:
    python src/embed_images.py \
        --image_dir data/images \
        --output_dir index \
        --batch_size 32
"""

import os
import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchxrayvision as xrv
from PIL import Image


# ──────────────────────────────────────────────────────────────────────────────
# Model wrapper — strips classifier head, returns 1024-d global average pool
# ──────────────────────────────────────────────────────────────────────────────

class DenseNetEmbedder(nn.Module):
    """
    DenseNet-121 (CheXNet / TorchXRayVision) with the final FC layer removed.
    Returns a 1024-dimensional L2-normalised feature vector.
    """

    def __init__(self, weights: str = "densenet121-res224-all"):
        super().__init__()
        model = xrv.models.DenseNet(weights=weights)
        # Keep everything up to the global average pool
        self.features = model.features          # DenseBlock sequence
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)                 # (B, 1024, H, W)
        feat = torch.relu(feat)
        feat = self.pool(feat)                  # (B, 1024, 1, 1)
        feat = feat.flatten(1)                  # (B, 1024)
        feat = nn.functional.normalize(feat, p=2, dim=1)  # L2 norm
        return feat


# ──────────────────────────────────────────────────────────────────────────────
# Image preprocessing (TorchXRayVision expects [-1024, 1024] range)
# ──────────────────────────────────────────────────────────────────────────────

def get_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2048.0 - 1024.0),  # [0,1] → [-1024, 1024]
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Dataset helper
# ──────────────────────────────────────────────────────────────────────────────

class ChestXRayDataset(torch.utils.data.Dataset):
    """
    Reads JPEG/PNG images from a flat directory or a CSV manifest.

    CSV format (optional):
        image_path, report_path, split, ...
    """

    SUPPORTED = {".jpg", ".jpeg", ".png", ".dcm"}

    def __init__(self, image_dir: str, transform, csv_path: str | None = None):
        self.transform = transform
        if csv_path:
            import pandas as pd
            df = pd.read_csv(csv_path)
            self.paths = df["image_path"].tolist()
            self.meta  = df.to_dict("records")
        else:
            root = Path(image_dir)
            self.paths = sorted(
                str(p) for p in root.rglob("*")
                if p.suffix.lower() in self.SUPPORTED
            )
            self.meta = [{"image_path": p} for p in self.paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert("L")
            tensor = self.transform(img)
        except Exception as e:
            print(f"[WARN] Skipping {path}: {e}")
            tensor = torch.zeros(1, 224, 224)
        return tensor, idx


# ──────────────────────────────────────────────────────────────────────────────
# Main embedding loop
# ──────────────────────────────────────────────────────────────────────────────

def embed_images(
    image_dir: str,
    output_dir: str,
    batch_size: int = 32,
    img_size: int = 224,
    weights: str = "densenet121-res224-all",
    csv_path: str | None = None,
    num_workers: int = 4,
) -> None:
    """
    Iterates over all chest X-ray images, extracts embeddings with DenseNet-121,
    and saves:
        index/embeddings.npy   — shape (N, 1024), float32, L2-normalised
        index/metadata.json    — list of dicts with image_path and any extra meta
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Model
    print(f"[INFO] Loading DenseNet-121 ({weights}) …")
    model = DenseNetEmbedder(weights=weights).to(device)
    model.eval()

    # Dataset / loader
    tfm = get_transform(img_size)
    dataset = ChestXRayDataset(image_dir, tfm, csv_path)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"[INFO] Found {len(dataset)} images.")

    all_embeddings = []
    all_indices    = []

    with torch.no_grad():
        for batch_tensors, batch_idx in tqdm(loader, desc="Embedding"):
            batch_tensors = batch_tensors.to(device)
            embs = model(batch_tensors)          # (B, 1024)
            all_embeddings.append(embs.cpu().numpy())
            all_indices.extend(batch_idx.tolist())

    embeddings = np.concatenate(all_embeddings, axis=0).astype("float32")
    metadata   = [dataset.meta[i] for i in all_indices]

    # Save
    os.makedirs(output_dir, exist_ok=True)
    emb_path  = os.path.join(output_dir, "embeddings.npy")
    meta_path = os.path.join(output_dir, "metadata.json")
    np.save(emb_path, embeddings)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[INFO] Saved {embeddings.shape[0]} embeddings → {emb_path}")
    print(f"[INFO] Saved metadata → {meta_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Embed chest X-ray images with DenseNet-121")
    p.add_argument("--image_dir",  default="data/images", help="Root dir of X-ray images")
    p.add_argument("--output_dir", default="index",       help="Where to save embeddings & metadata")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size",   type=int, default=224)
    p.add_argument("--weights",    default="densenet121-res224-all")
    p.add_argument("--csv",        default=None, help="Optional CSV manifest")
    p.add_argument("--workers",    type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    embed_images(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        weights=args.weights,
        csv_path=args.csv,
        num_workers=args.workers,
    )
