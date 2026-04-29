"""
prepare_mimic_data.py
---------------------
Converts the MIMIC-CXR augmented CSV (mimic_cxr_aug_validate.csv) into a
flat, one-row-per-image metadata CSV that all downstream scripts consume.

CSV columns understood:
    subject_id   — patient ID
    image        — Python-list string of relative image paths
                   e.g. "['files/p10/p10003502/s50414267/abc.jpg', ...]"
    text         — Python-list string of radiology reports (one per study)
    text_augment — augmented/translated report list (optional, ignored)
    AP / PA / Lateral — view-specific image path sub-lists

Output columns (index/mimic_metadata.csv):
    image_path    — absolute path on disk
    relative_path — as stored in CSV (files/p10/...)
    subject_id
    study_id      — extracted from path (e.g. s50414267)
    report        — radiology report text for that study
    view          — best-guess view (AP / PA / Lateral / Unknown)

Usage:
    python src/prepare_mimic_data.py \
        --csv       data/mimic_cxr_aug_validate.csv \
        --data_root C:/Users/kiran/OneDrive/Desktop/chest-rag/data/official_data_iccv_final \
        --output    index/mimic_metadata.csv \
        --verify

Then run embed_images_mimic.py which consumes index/mimic_metadata.csv.
"""

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import List, Dict, Tuple, Optional

import pandas as pd
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def safe_parse_list(value) -> List[str]:
    """
    Safely parse a Python-list-as-string column value.
    Returns an empty list on failure.
    """
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        result = ast.literal_eval(value)
        if isinstance(result, list):
            return [str(x) for x in result]
    except Exception:
        pass
    # Fallback: extract quoted strings manually
    return re.findall(r"'([^']+)'", value)


def extract_study_id(image_path: str) -> str:
    """Extract study ID (sXXXXXXXX) from a MIMIC path like files/p10/.../s50414267/img.jpg"""
    parts = PurePosixPath(image_path).parts
    for part in parts:
        if re.match(r"^s\d{8}$", part):
            return part
    return "unknown"


def resolve_path(relative_path: str, data_root: str) -> str:
    """
    Convert a CSV relative path like 'files/p10/p10003502/s50414267/abc.jpg'
    to an absolute OS path under data_root.
    """
    # Normalise separators for the current OS
    rel = relative_path.replace("/", os.sep)
    return str(Path(data_root) / rel)


def assign_view(image_path: str, ap_list: List[str], pa_list: List[str], lat_list: List[str]) -> str:
    """Determine view label by checking which sub-list the image appears in."""
    if image_path in pa_list:
        return "PA"
    if image_path in ap_list:
        return "AP"
    if image_path in lat_list:
        return "Lateral"
    return "Unknown"


def match_report_to_image(image_path: str, reports: List[str]) -> str:
    """
    Match a report to an image by study ID position.
    MIMIC-CXR CSV stores one report per study in order.
    We try to find the study index among all studies for this patient.
    Falls back to joining all reports if study order is ambiguous.
    """
    study_id = extract_study_id(image_path)
    # The text list has one entry per study visit; we can't always align perfectly
    # so we return the full concatenated report for this patient as context
    if not reports:
        return "[Report not available]"
    return " | ".join(r.strip() for r in reports if r.strip())


# ──────────────────────────────────────────────────────────────────────────────
# Per-patient processor
# ──────────────────────────────────────────────────────────────────────────────

def process_patient_row(row: pd.Series, data_root: str) -> List[Dict]:
    """
    Expand one CSV row (one patient) into a list of per-image metadata dicts.
    """
    subject_id = str(row.get("subject_id", ""))
    images     = safe_parse_list(row.get("image", ""))
    reports    = safe_parse_list(row.get("text",  ""))
    ap_images  = safe_parse_list(row.get("AP",      ""))
    pa_images  = safe_parse_list(row.get("PA",      ""))
    lat_images = safe_parse_list(row.get("Lateral", ""))

    records = []
    for img_rel in images:
        study_id   = extract_study_id(img_rel)
        abs_path   = resolve_path(img_rel, data_root)
        view       = assign_view(img_rel, ap_images, pa_images, lat_images)
        report_txt = match_report_to_image(img_rel, reports)

        records.append({
            "image_path":    abs_path,
            "relative_path": img_rel,
            "subject_id":    subject_id,
            "study_id":      study_id,
            "report":        report_txt,
            "view":          view,
        })

    return records


# ──────────────────────────────────────────────────────────────────────────────
# Per-study report alignment (better accuracy)
# ──────────────────────────────────────────────────────────────────────────────

def align_reports_to_studies(images: List[str], reports: List[str]) -> Dict[str, str]:
    """
    MIMIC-CXR has one report per study visit (s-folder).
    Group images by study, then assign reports by study order.

    Returns dict: study_id → report text
    """
    # Get unique studies preserving order
    seen = {}
    for img in images:
        sid = extract_study_id(img)
        if sid not in seen:
            seen[sid] = []
        seen[sid].append(img)

    study_ids = list(seen.keys())

    # Align: zip studies with reports (may not be perfectly aligned in all splits)
    study_report_map = {}
    for i, sid in enumerate(study_ids):
        if i < len(reports):
            study_report_map[sid] = reports[i].strip()
        else:
            # Repeat last report or mark unavailable
            study_report_map[sid] = reports[-1].strip() if reports else "[Report not available]"

    return study_report_map


def process_patient_row_aligned(row: pd.Series, data_root: str) -> List[Dict]:
    """
    Improved version: aligns reports to studies then assigns per-image.
    """
    subject_id = str(row.get("subject_id", ""))
    images     = safe_parse_list(row.get("image", ""))
    reports    = safe_parse_list(row.get("text",  ""))
    ap_images  = safe_parse_list(row.get("AP",      ""))
    pa_images  = safe_parse_list(row.get("PA",      ""))
    lat_images = safe_parse_list(row.get("Lateral", ""))

    study_report_map = align_reports_to_studies(images, reports)

    records = []
    for img_rel in images:
        study_id   = extract_study_id(img_rel)
        abs_path   = resolve_path(img_rel, data_root)
        view       = assign_view(img_rel, ap_images, pa_images, lat_images)
        report_txt = study_report_map.get(study_id, "[Report not available]")

        records.append({
            "image_path":    abs_path,
            "relative_path": img_rel,
            "subject_id":    subject_id,
            "study_id":      study_id,
            "report":        report_txt,
            "view":          view,
        })

    return records


# ──────────────────────────────────────────────────────────────────────────────
# Verification
# ──────────────────────────────────────────────────────────────────────────────

def verify_paths(df: pd.DataFrame, sample_n: int = 20) -> None:
    """Check that a sample of image_path values actually exist on disk."""
    sample = df.sample(min(sample_n, len(df)), random_state=42)
    found = 0
    missing_examples = []
    for _, row in sample.iterrows():
        p = Path(row["image_path"])
        if p.exists():
            found += 1
        else:
            missing_examples.append(str(p))

    print(f"\n[VERIFY] Checked {len(sample)} sampled paths:")
    print(f"         ✅ Found  : {found}")
    print(f"         ❌ Missing: {len(sample) - found}")
    if missing_examples:
        print(f"\n  First missing path:")
        print(f"  {missing_examples[0]}")
        print(f"\n  ⚠️  If all paths are missing, your --data_root may be wrong.")
        print(f"     Current data_root is used to prefix: files/p10/.../img.jpg")
        print(f"     Check that this folder exists: <data_root>/files/p10/...")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def prepare_metadata(
    csv_path: str,
    data_root: str,
    output_csv: str,
    output_json: str,
    verify: bool = False,
    pa_only: bool = False,
) -> pd.DataFrame:
    """
    Parse MIMIC-CXR augmented CSV and produce a flat per-image metadata table.
    """
    print(f"[INFO] Reading CSV: {csv_path}")
    df_raw = pd.read_csv(csv_path)
    print(f"[INFO] {len(df_raw)} patient rows found.")

    # Normalise column names (strip whitespace)
    df_raw.columns = [c.strip() for c in df_raw.columns]

    all_records = []
    for _, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Processing patients"):
        records = process_patient_row_aligned(row, data_root)
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    print(f"[INFO] Total image records: {len(df)}")

    # Optional: keep only PA (frontal) views for cleaner embedding
    if pa_only:
        df_pa = df[df["view"] == "PA"]
        print(f"[INFO] PA-only filter: {len(df_pa)} images (was {len(df)})")
        df = df_pa

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["image_path"])
    print(f"[INFO] Removed {before - len(df)} duplicate paths. Final: {len(df)} images.")

    # Save CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[INFO] Metadata CSV saved → {output_csv}")

    # Save JSON (used by FAISS retriever)
    records_json = df.to_dict("records")
    with open(output_json, "w") as f:
        json.dump(records_json, f, indent=2)
    print(f"[INFO] Metadata JSON saved → {output_json}")

    # Stats
    print(f"\n[STATS] View distribution:")
    print(df["view"].value_counts().to_string())
    print(f"\n[STATS] Unique patients  : {df['subject_id'].nunique()}")
    print(f"[STATS] Unique studies   : {df['study_id'].nunique()}")
    print(f"[STATS] Total images     : {len(df)}")

    if verify:
        verify_paths(df)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare MIMIC-CXR metadata from augmented CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/prepare_mimic_data.py \\
      --csv data/mimic_cxr_aug_validate.csv \\
      --data_root "C:/Users/kiran/OneDrive/Desktop/chest-rag/data/official_data_iccv_final" \\
      --output_csv index/mimic_metadata.csv \\
      --output_json index/metadata.json \\
      --verify

  # PA-only (recommended for embedding quality)
  python src/prepare_mimic_data.py \\
      --csv data/mimic_cxr_aug_validate.csv \\
      --data_root "C:/Users/kiran/OneDrive/Desktop/chest-rag/data/official_data_iccv_final" \\
      --output_csv index/mimic_metadata.csv \\
      --output_json index/metadata.json \\
      --pa_only
        """
    )
    p.add_argument("--csv",         required=True,  help="Path to mimic_cxr_aug_validate.csv")
    p.add_argument("--data_root",   required=True,
                   help="Root folder containing the 'files/' directory. "
                        "E.g. C:/Users/kiran/.../official_data_iccv_final")
    p.add_argument("--output_csv",  default="index/mimic_metadata.csv")
    p.add_argument("--output_json", default="index/metadata.json",
                   help="JSON file consumed by the FAISS retriever (metadata.json)")
    p.add_argument("--verify",  action="store_true", help="Spot-check that image files exist")
    p.add_argument("--pa_only", action="store_true", help="Keep only PA (frontal) view images")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_metadata(
        csv_path=args.csv,
        data_root=args.data_root,
        output_csv=args.output_csv,
        output_json=args.output_json,
        verify=args.verify,
        pa_only=args.pa_only,
    )
