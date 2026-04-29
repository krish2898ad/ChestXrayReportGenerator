"""
reliable_pipeline.py
--------------------
Advanced chest X-ray report generation pipeline with:

1. OOD Detection          — rejects non-chest X-ray images (cosine sim < threshold)
2. Evidence-Weighted Voting — neighbours weighted by cosine similarity
3. Disagreement Detection  — flags findings where retrieved reports conflict
4. Template Report         — uncertain findings marked with (?)

Usage:
    python src/reliable_pipeline.py
"""

import os
import json
import random
import re
import torch
import torch.nn as nn
import torchxrayvision as xrv
import load_faiss
import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import List, Dict
from collections import defaultdict
import torchvision.transforms as transforms
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

MODEL_PATH      = "models/densenet121_mimic_finetuned.pt"
FAISS_INDEX     = "index/faiss.index"
RETRIEVAL_META  = "index/metadata.json"
VAL_META        = "index/metadata_val.json"
OUTPUT_DIR      = "outputs"

NUM_SAMPLES     = 1000
TOP_K           = 8

CNN_THRESHOLD   = 0.20   # reject if CNN confidence below this
FAISS_SIM_MIN   = 0.60   # neighbours below this similarity don't vote
OOD_THRESHOLD   = 0.40   # top neighbour below this → OOD (not a chest X-ray)
VOTE_CONFIRM    = 0.55   # weighted ratio >= this → finding confirmed
VOTE_DENY       = 0.55   # weighted ratio <= (1 - this) → finding denied
                          # between the two thresholds → uncertain / disagreement

LABELS = [
    "Pneumonia", "Effusion", "Pneumothorax",
    "Cardiomegaly", "Atelectasis", "Edema", "No Finding"
]


# ══════════════════════════════════════════════════════════════════════════════
# FINDING DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

FINDINGS_DEF = {
    "Pneumonia": {
        "positive": [
            r"pneumonia",
            r"consolidat(?:ion|ed)",
            r"lobar\s+opacity",
        ],
        "negative": [
            r"no\s+(?:pneumonia|consolidat)",
            r"without\s+pneumonia",
            r"no\s+evidence\s+of\s+pneumonia",
            r"no\s+focal\s+consolidation",
        ],
    },
    "Effusion": {
        "positive": [
            r"pleural\s+effusion",
            r"(?:small|moderate|large)\s+effusion",
            r"blunting.*costophrenic",
        ],
        "negative": [
            r"no\s+(?:pleural\s+)?effusion",
            r"without\s+effusion",
            r"no\s+evidence\s+of\s+effusion",
            r"effusion\s+(?:has\s+)?resolved",
        ],
    },
    "Pneumothorax": {
        "positive": [r"pneumothorax"],
        "negative": [
            r"no\s+pneumothorax",
            r"without\s+pneumothorax",
            r"no\s+evidence\s+of\s+pneumothorax",
        ],
    },
    "Cardiomegaly": {
        "positive": [
            r"cardiomegaly",
            r"enlarged\s+(?:cardiac|heart)",
            r"cardiac\s+silhouette\s+is\s+(?:mildly\s+)?enlarg",
            r"heart\s+(?:size\s+is\s+)?(?:mildly\s+)?enlarg",
        ],
        "negative": [
            r"no\s+cardiomegaly",
            r"normal\s+(?:cardiac|heart)\s+size",
            r"heart\s+(?:is\s+)?(?:normal|unremarkable)",
            r"cardiomediastinal\s+silhouette\s+is\s+(?:normal|unremarkable|within\s+normal)",
        ],
    },
    "Atelectasis": {
        "positive": [
            r"atelectasis",
            r"atelectatic",
            r"volume\s+loss",
            r"subsegmental\s+opac",
        ],
        "negative": [
            r"no\s+atelectasis",
            r"without\s+atelectasis",
        ],
    },
    "Edema": {
        "positive": [
            r"pulmonary\s+(?:edema|oedema)",
            r"interstitial\s+(?:edema|oedema)",
            r"vascular\s+congestion",
            r"perihilar\s+haziness",
            r"(?:edema|oedema)",
        ],
        "negative": [
            r"no\s+(?:pulmonary\s+)?(?:edema|oedema)",
            r"without\s+(?:edema|oedema)",
            r"no\s+(?:interstitial|vascular)\s+(?:edema|congestion)",
        ],
    },
    "No Finding": {
        "positive": [
            r"no\s+acute\s+cardiopulmonary",
            r"no\s+acute\s+(?:finding|process)",
            r"unremarkable",
            r"within\s+normal\s+limits",
            r"clear\s+lungs",
        ],
        "negative": [r"(?!x)x"],  # never negated
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# EVIDENCE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FindingEvidence:
    finding:  str
    vote:     str    # "positive" | "negative" | "absent"
    weight:   float  # cosine similarity of source report
    matched:  str    # which pattern matched


def extract_evidence(report: str, similarity: float) -> List[FindingEvidence]:
    """
    Extract negation-aware evidence for each finding from one report,
    weighted by its cosine similarity to the query.
    """
    text = report.lower()
    evidences = []

    for finding, patterns in FINDINGS_DEF.items():
        pos_match = any(re.search(p, text) for p in patterns["positive"])
        neg_match = any(re.search(p, text) for p in patterns["negative"])

        if pos_match and not neg_match:
            vote    = "positive"
            matched = next(p for p in patterns["positive"] if re.search(p, text))
        elif neg_match:
            vote    = "negative"
            matched = next(p for p in patterns["negative"] if re.search(p, text))
        else:
            vote    = "absent"
            matched = ""

        evidences.append(FindingEvidence(
            finding=finding,
            vote=vote,
            weight=similarity,
            matched=matched,
        ))

    return evidences


# ══════════════════════════════════════════════════════════════════════════════
# WEIGHTED VOTING WITH DISAGREEMENT DETECTION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VotingResult:
    finding:         str
    decision:        str    # "confirmed" | "denied" | "uncertain"
    pos_weight:      float
    neg_weight:      float
    total_weight:    float
    agreement_ratio: float  # pos / total  (1.0 = fully positive, 0.0 = fully negative)
    disagreement:    bool
    num_positive:    int
    num_negative:    int
    num_absent:      int


def weighted_vote(
    all_evidence: List[List[FindingEvidence]],
) -> Dict[str, VotingResult]:
    """
    Aggregate evidence from all retrieved reports using cosine-similarity weights.
    Detects disagreement when neither confirm nor deny threshold is met.
    """
    pos_weights = defaultdict(float)
    neg_weights = defaultdict(float)
    pos_counts  = defaultdict(int)
    neg_counts  = defaultdict(int)
    abs_counts  = defaultdict(int)

    for report_evidences in all_evidence:
        for ev in report_evidences:
            if ev.vote == "positive":
                pos_weights[ev.finding] += ev.weight
                pos_counts[ev.finding]  += 1
            elif ev.vote == "negative":
                neg_weights[ev.finding] += ev.weight
                neg_counts[ev.finding]  += 1
            else:
                abs_counts[ev.finding]  += 1

    results = {}
    for finding in FINDINGS_DEF.keys():
        pw    = pos_weights[finding]
        nw    = neg_weights[finding]
        total = pw + nw

        if total == 0:
            # No evidence either way
            results[finding] = VotingResult(
                finding=finding, decision="denied",
                pos_weight=0.0, neg_weight=0.0, total_weight=0.0,
                agreement_ratio=0.0, disagreement=False,
                num_positive=0, num_negative=0,
                num_absent=abs_counts[finding],
            )
            continue

        ratio = pw / total

        if ratio >= VOTE_CONFIRM:
            decision = "confirmed"
            disagree = False
        elif ratio <= (1.0 - VOTE_DENY):
            decision = "denied"
            disagree = False
        else:
            # Genuine disagreement — neither side reaches threshold
            decision = "uncertain"
            disagree = True

        results[finding] = VotingResult(
            finding=finding,
            decision=decision,
            pos_weight=round(pw, 3),
            neg_weight=round(nw, 3),
            total_weight=round(total, 3),
            agreement_ratio=round(ratio, 3),
            disagreement=disagree,
            num_positive=pos_counts[finding],
            num_negative=neg_counts[finding],
            num_absent=abs_counts[finding],
        )

    return results


# ══════════════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

# Confirmed finding texts
CONFIRMED_TEXT = {
    "Pneumonia":    "Focal consolidation/opacity consistent with pneumonia.",
    "Effusion":     "Pleural effusion is present.",
    "Pneumothorax": "Pneumothorax is identified.",
    "Cardiomegaly": "Cardiac silhouette is enlarged (cardiomegaly).",
    "Atelectasis":  "Atelectasis / volume loss is present.",
    "Edema":        "Pulmonary vascular congestion / edema is present.",
    "No Finding":   "Lungs are clear. No acute cardiopulmonary process.",
}

# Uncertain finding texts
UNCERTAIN_TEXT = {
    "Pneumonia":    "Possible consolidation — pneumonia cannot be excluded (?).",
    "Effusion":     "Possible pleural effusion — evaluation limited (?).",
    "Pneumothorax": "Possible pneumothorax — clinical correlation required (?).",
    "Cardiomegaly": "Cardiac silhouette borderline — possible mild cardiomegaly (?).",
    "Atelectasis":  "Possible atelectasis / subsegmental opacity (?).",
    "Edema":        "Possible mild pulmonary edema — vascular markings prominent (?).",
}

LUNG_FINDINGS   = {"Pneumonia", "Atelectasis", "Edema"}
PLEURA_FINDINGS = {"Effusion", "Pneumothorax"}
HEART_FINDINGS  = {"Cardiomegaly"}


def generate_report(
    votes:    Dict[str, VotingResult],
    cnn_pred: str,
    cnn_conf: float,
) -> str:
    """
    Build structured FINDINGS + IMPRESSION report from voting results.
    Uncertain findings are flagged with (?).
    Disagreements are noted explicitly.
    """
    confirmed = [f for f, v in votes.items() if v.decision == "confirmed" and f != "No Finding"]
    uncertain = [f for f, v in votes.items() if v.decision == "uncertain" and f != "No Finding"]
    no_finding_vote = votes.get("No Finding")

    lines_lungs  = []
    lines_pleura = []
    lines_heart  = []
    uncertain_notes = []

    # Build per-section finding lines
    for finding in confirmed:
        text = CONFIRMED_TEXT.get(finding, finding + " present.")
        if finding in LUNG_FINDINGS:
            lines_lungs.append("  - " + text)
        elif finding in PLEURA_FINDINGS:
            lines_pleura.append("  - " + text)
        elif finding in HEART_FINDINGS:
            lines_heart.append("  - " + text)

    for finding in uncertain:
        text = UNCERTAIN_TEXT.get(finding, "Possible " + finding + " (?).")
        uncertain_notes.append(finding)
        if finding in LUNG_FINDINGS:
            lines_lungs.append("  - " + text)
        elif finding in PLEURA_FINDINGS:
            lines_pleura.append("  - " + text)
        elif finding in HEART_FINDINGS:
            lines_heart.append("  - " + text)

    # Defaults when nothing found for a section
    if not lines_lungs:
        if no_finding_vote and no_finding_vote.decision == "confirmed":
            lines_lungs = ["  - Lungs are clear. No focal consolidation or opacity."]
        else:
            lines_lungs = ["  - No definitive acute parenchymal abnormality identified."]

    if not lines_pleura:
        lines_pleura = ["  - No pleural effusion or pneumothorax."]

    if not lines_heart:
        lines_heart = ["  - Cardiomediastinal silhouette within normal limits."]

    # Impression
    if confirmed:
        imp_parts = [f.lower() for f in confirmed]
        impression = "Findings consistent with: " + ", ".join(imp_parts) + "."
    else:
        impression = "No acute cardiopulmonary abnormality identified."

    if uncertain_notes:
        imp_uncertain = ", ".join(f.lower() for f in uncertain_notes)
        impression += (
            " Note: " + imp_uncertain +
            " cannot be excluded — clinical correlation recommended."
        )

    # Disagreement warning
    disagreed = [f for f, v in votes.items() if v.disagreement]
    disagree_block = ""
    if disagreed:
        disagree_block = (
            "\n  WARNING: Disagreement detected among retrieved reports for: "
            + ", ".join(disagreed)
            + ".\n  Findings marked (?) reflect unresolved evidence conflict.\n"
        )

    # Assemble report — no f-string expressions that Python < 3.12 can't handle
    lungs_str  = "\n".join(lines_lungs)
    pleura_str = "\n".join(lines_pleura)
    heart_str  = "\n".join(lines_heart)

    report = (
        "FINDINGS:\n"
        "  Lungs:\n"
        + lungs_str + "\n\n"
        "  Pleura:\n"
        + pleura_str + "\n\n"
        "  Cardiomediastinal Silhouette:\n"
        + heart_str + "\n\n"
        "  Other:\n"
        "  - Bones and soft tissues: No acute osseous abnormality.\n"
        "  - CNN prediction: " + cnn_pred + " (confidence: " + str(round(cnn_conf, 2)) + ")\n"
        + disagree_block +
        "\nIMPRESSION:\n"
        "  " + impression
    )

    return report


# ══════════════════════════════════════════════════════════════════════════════
# MODEL + TRANSFORM
# ══════════════════════════════════════════════════════════════════════════════

class FineTunedDenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.features   = base.features
        self.pool       = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 7),
        )

    def forward(self, x):
        f = torch.relu(self.features(x))
        return self.classifier(self.pool(f).flatten(1))

    def get_embedding(self, x):
        f = torch.relu(self.features(x))
        return nn.functional.normalize(self.pool(f).flatten(1), p=2, dim=1)


class ScaleToXRV:
    def __call__(self, x):
        return x * 2048.0 - 1024.0


transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    ScaleToXRV(),
])


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT PATH HELPER
# ══════════════════════════════════════════════════════════════════════════════

def get_output_path():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = "reliable_results_voted"
    i = 1
    while True:
        path = os.path.join(OUTPUT_DIR, base + "_" + str(i) + ".json")
        if not os.path.exists(path):
            return path
        i += 1


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    # ── Load model ────────────────────────────────────────────────────────────
    print("[INFO] Loading DenseNet-121 ...")
    model = FineTunedDenseNet()
    ckpt  = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    # ── Load FAISS index ──────────────────────────────────────────────────────
    print("[INFO] Loading FAISS index ...")
    faiss_index = load_faiss.read_index(FAISS_INDEX)

    with open(RETRIEVAL_META, "r") as f:
        retrieval_db = json.load(f)

    with open(VAL_META, "r") as f:
        val_data = json.load(f)

    random.seed(42)
    val_data = random.sample(val_data, min(NUM_SAMPLES, len(val_data)))
    print("[INFO] Evaluating", len(val_data), "validation samples\n")

    # ── Counters ──────────────────────────────────────────────────────────────
    n_ood       = 0
    n_rejected  = 0
    n_generated = 0
    n_skipped   = 0
    n_disagree  = 0

    results = []

    for item in tqdm(val_data, desc="Pipeline"):
        img_path     = item["image_path"]
        ground_truth = item.get("report", "")

        if not os.path.exists(img_path):
            n_skipped += 1
            continue

        # ── Step 1: Load image + CNN forward pass ─────────────────────────────
        try:
            img    = Image.open(img_path).convert("L")
            tensor = transform(img).unsqueeze(0).to(device)
        except Exception as e:
            print("[WARN] Could not open image:", img_path, str(e))
            n_skipped += 1
            continue

        with torch.no_grad():
            logits = model(tensor)
            emb    = model.get_embedding(tensor).cpu().numpy().astype("float32")

        probs    = torch.softmax(logits, dim=1)
        cnn_conf = float(probs.max())
        cnn_pred = LABELS[int(probs.argmax())]

        # ── Step 2: FAISS retrieval ───────────────────────────────────────────
        distances, indices = faiss_index.search(emb, TOP_K)
        similarities = distances[0]   # cosine similarities (L2-normalised vectors)
        top_sim      = float(similarities[0])

        # ── Step 3: OOD check — no report for non-chest-X-ray images ─────────
        if top_sim < OOD_THRESHOLD:
            n_ood += 1
            results.append({
                "image_path":       img_path,
                "status":           "OOD",
                "reason":           (
                    "Not a chest X-ray — top cosine similarity "
                    + str(round(top_sim, 3))
                    + " < threshold "
                    + str(OOD_THRESHOLD)
                ),
                "cnn_prediction":   cnn_pred,
                "cnn_confidence":   round(cnn_conf, 3),
                "generated_report": None,
                "ground_truth":     ground_truth,
                "voting_summary":   None,
            })
            continue

        # ── Step 4: CNN confidence check ──────────────────────────────────────
        if cnn_conf < CNN_THRESHOLD:
            n_rejected += 1
            results.append({
                "image_path":       img_path,
                "status":           "Rejected",
                "reason":           (
                    "Low CNN confidence "
                    + str(round(cnn_conf, 3))
                    + " < "
                    + str(CNN_THRESHOLD)
                ),
                "cnn_prediction":   cnn_pred,
                "cnn_confidence":   round(cnn_conf, 3),
                "generated_report": None,
                "ground_truth":     ground_truth,
                "voting_summary":   None,
            })
            continue

        # ── Step 5: Collect evidence from valid neighbours ────────────────────
        all_evidence = []
        retrieved_reports = []

        for rank in range(len(indices[0])):
            idx = int(indices[0][rank])
            sim = float(similarities[rank])

            if idx < 0 or idx >= len(retrieval_db):
                continue
            if sim < FAISS_SIM_MIN:
                # Neighbour too dissimilar — exclude from voting
                continue

            report_text = retrieval_db[idx].get("report", "")
            if not report_text.strip():
                continue

            evidence = extract_evidence(report_text, similarity=sim)
            all_evidence.append(evidence)
            retrieved_reports.append({
                "rank":       rank,
                "similarity": round(sim, 4),
                "report":     report_text[:300],
            })

        if not all_evidence:
            n_rejected += 1
            results.append({
                "image_path":       img_path,
                "status":           "Rejected",
                "reason":           (
                    "All neighbours below similarity threshold "
                    + str(FAISS_SIM_MIN)
                ),
                "cnn_prediction":   cnn_pred,
                "cnn_confidence":   round(cnn_conf, 3),
                "generated_report": None,
                "ground_truth":     ground_truth,
                "voting_summary":   None,
            })
            continue

        # ── Step 6: Weighted voting with disagreement detection ───────────────
        votes = weighted_vote(all_evidence)

        # Build compact voting summary
        voting_summary   = {}
        has_disagreement = False
        for finding, vr in votes.items():
            voting_summary[finding] = {
                "decision":        vr.decision,
                "agreement_ratio": vr.agreement_ratio,
                "pos_weight":      vr.pos_weight,
                "neg_weight":      vr.neg_weight,
                "votes_positive":  vr.num_positive,
                "votes_negative":  vr.num_negative,
                "disagreement":    vr.disagreement,
            }
            if vr.disagreement:
                has_disagreement = True

        if has_disagreement:
            n_disagree += 1

        # ── Step 7: Generate structured report ────────────────────────────────
        report = generate_report(votes, cnn_pred, cnn_conf)
        n_generated += 1

        results.append({
            "image_path":        img_path,
            "status":            "Generated",
            "reason":            (
                "Confident (CNN="
                + str(round(cnn_conf, 3))
                + ", top_sim="
                + str(round(top_sim, 3))
                + ")"
            ),
            "cnn_prediction":    cnn_pred,
            "cnn_confidence":    round(cnn_conf, 3),
            "has_disagreement":  has_disagreement,
            "generated_report":  report,
            "ground_truth":      ground_truth,
            "voting_summary":    voting_summary,
            "retrieved_reports": retrieved_reports,
        })

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path = get_output_path()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(results)
    print("\n" + "=" * 58)
    print("  PIPELINE SUMMARY")
    print("=" * 58)
    print("  Processed   :", total + n_skipped)
    print("  Skipped     :", n_skipped, "(image file not found)")
    print("  OOD rejected:", n_ood, "(not a chest X-ray)")
    print("  Rejected    :", n_rejected, "(low CNN or FAISS confidence)")
    print("  Generated   :", n_generated,
          "(" + str(round(100 * n_generated / max(total, 1), 1)) + "%)")
    print("  Disagreement:", n_disagree, "(uncertain findings flagged)")
    print("\n  Output saved ->", output_path)
    print("=" * 58)

    # Print one example
    example = next((r for r in results if r["status"] == "Generated"), None)
    if example:
        print("\n" + "-" * 58)
        print("  EXAMPLE OUTPUT")
        print("-" * 58)
        print("  Image :", os.path.basename(example["image_path"]))
        print("  CNN   :", example["cnn_prediction"],
              "(" + str(example["cnn_confidence"]) + ")")
        print("\n  Voting Results:")
        for finding, vs in example["voting_summary"].items():
            if vs["decision"] == "confirmed":
                icon = "YES"
            elif vs["decision"] == "uncertain":
                icon = "???"
            else:
                icon = " NO"
            disagree_flag = "  <- DISAGREEMENT" if vs["disagreement"] else ""
            print(
                "    [" + icon + "] "
                + finding.ljust(20)
                + " ratio=" + str(vs["agreement_ratio"])
                + " (+" + str(vs["votes_positive"])
                + "/-" + str(vs["votes_negative"]) + ")"
                + disagree_flag
            )
        print("\n" + example["generated_report"])


if __name__ == "__main__":
    main()