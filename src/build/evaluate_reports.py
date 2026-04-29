import argparse
import json
import os
import re
import time
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

# NLP Metrics
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

nltk.download("punkt", quiet=True)

# ==============================
# Clinical Labels
# ==============================
LABELS = [
    "Pneumonia", "Effusion", "Pneumothorax",
    "Cardiomegaly", "Atelectasis", "Edema", "No Finding",
]

LABEL_RULES = {
    "Pneumonia": (r'pneumonia|consolidat', r'no\s+pneumonia|without\s+pneumonia'),
    "Effusion": (r'effusion', r'no\s+effusion|without\s+effusion'),
    "Pneumothorax": (r'pneumothorax', r'no\s+pneumothorax'),
    "Cardiomegaly": (r'cardiomegaly|enlarged heart', r'no\s+cardiomegaly'),
    "Atelectasis": (r'atelectasis', r'no\s+atelectasis'),
    "Edema": (r'edema', r'no\s+edema'),
    "No Finding": (r'normal|no acute', r'(?!x)x'),
}

def extract_label_vector(text: str):
    if not isinstance(text, str):
        return np.zeros(len(LABELS))
    t = text.lower()
    vec = np.zeros(len(LABELS))
    for i, lbl in enumerate(LABELS):
        pos, neg = LABEL_RULES[lbl]
        if re.search(pos, t) and not re.search(neg, t):
            vec[i] = 1
    if vec.sum() == 0:
        vec[LABELS.index("No Finding")] = 1
    return vec

# ==============================
# Text Metrics
# ==============================
def compute_bleu(reference, hypothesis):
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    smooth = SmoothingFunction().method1
    return {
        "bleu1": sentence_bleu([ref_tokens], hyp_tokens, weights=(1,0,0,0), smoothing_function=smooth),
        "bleu4": sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25,0.25,0.25,0.25), smoothing_function=smooth)
    }

def compute_rouge(reference, hypothesis):
    scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {
        "rouge1_f": scores["rouge1"].fmeasure,
        "rouge2_f": scores["rouge2"].fmeasure,
        "rougeL_f": scores["rougeL"].fmeasure
    }

# ==============================
# Load Model + FAISS
# ==============================
def load_pipeline(model_path, index_path, device):
    import load_faiss
    import torch.nn as nn
    import torchxrayvision as xrv

    class ScaleToXRV:
        def __call__(self, x): return x * 2048.0 - 1024.0

    class FineTunedDenseNet(nn.Module):
        def __init__(self):
            super().__init__()
            base = xrv.models.DenseNet(weights="densenet121-res224-all")
            self.features = base.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(1024, 256),
                nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 7),
            )

        def forward(self, x):
            f = torch.relu(self.features(x))
            return self.classifier(self.pool(f).flatten(1))

        def get_embedding(self, x):
            f = torch.relu(self.features(x))
            return nn.functional.normalize(self.pool(f).flatten(1), p=2, dim=1)

    model = FineTunedDenseNet()
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        ScaleToXRV(),
    ])

    index = load_faiss.read_index(index_path)
    return model, tfm, index

# ==============================
# Retrieve Reports
# ==============================
def retrieve_reports(image_path, model, tfm, index, metadata, device, k=7):
    img = Image.open(image_path).convert("L")
    tens = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.get_embedding(tens).cpu().numpy().astype("float32")
    _, idxs = index.search(emb, k)
    return [metadata.iloc[i]["report"] for i in idxs[0]]

# ==============================
# Gemini Report Generation (RATE LIMITED SAFE)
# ==============================
def generate_report_gemini(reports, api_key):
    from google import genai as google_genai
    client = google_genai.Client(api_key=api_key)

    prompt = (
        "You are a radiologist. Write a chest X-ray report.\n\n"
        "Format:\nFINDINGS:\n- Lungs\n- Pleura\n- Heart\n\nIMPRESSION:\n- Diagnosis\n\n"
        "Similar Reports:\n"
    )
    for i, r in enumerate(reports):
        prompt += f"\nReport {i+1}:\n{r}\n"

    while True:
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            time.sleep(12)  # Free tier safe delay
            return resp.text

        except Exception as e:
            msg = str(e)
            print("[API ERROR]", msg)

            # Auto wait if retry delay provided
            match = re.search(r"retryDelay': '(\d+)s'", msg)
            if match:
                wait = int(match.group(1)) + 2
                print(f"[WAIT] Sleeping {wait} seconds...")
                time.sleep(wait)
            else:
                print("[WAIT] Sleeping 60 seconds...")
                time.sleep(60)

# ==============================
# Evaluation Loop
# ==============================
def evaluate(metadata_csv, model_path, index_path, api_key, num_samples=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[EVAL] Device:", device)

    model, tfm, index = load_pipeline(model_path, index_path, device)
    metadata = pd.read_csv(metadata_csv)

    df = metadata.sample(num_samples, random_state=42).reset_index(drop=True)

    refs, hyps = [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_path = row["image_path"]
        ref = row["report"]

        if not os.path.exists(img_path):
            continue

        retrieved = retrieve_reports(img_path, model, tfm, index, metadata, device)
        gen = generate_report_gemini(retrieved, api_key)

        refs.append(ref)
        hyps.append(gen)

        bleu = compute_bleu(ref, gen)
        rouge = compute_rouge(ref, gen)

        print(f"BLEU1={bleu['bleu1']:.3f} ROUGE-L={rouge['rougeL_f']:.3f}")

    # BERTScore
    P, R, F = bert_score_fn(hyps, refs, lang="en", model_type="distilbert-base-uncased")
    print("\nAverage BERTScore F1:", float(F.mean()))

# ==============================
# Main
# ==============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", default="index/mimic_metadata_found.csv")
    parser.add_argument("--model_path", default="models/densenet121_mimic_finetuned.pt")
    parser.add_argument("--index_path", default="index/faiss.index")
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--num_samples", type=int, default=30)
    args = parser.parse_args()

    evaluate(
        args.metadata_csv,
        args.model_path,
        args.index_path,
        args.api_key,
        args.num_samples
    )