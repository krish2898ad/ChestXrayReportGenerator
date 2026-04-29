# =========================
# IMPORTS
# =========================
from collections import Counter

import streamlit as st
import torch
from .load_faiss import load_faiss
import json
import numpy as np
from PIL import Image
from .transform import transform
from google import genai
from dotenv import load_dotenv
import os

from .model_architecture import load_model
load_dotenv('.env')

# =========================
# CONSTANTS
# =========================
MODEL_PATH = os.getenv('MODEL_PATH')
FAISS_INDEX_PATH =os.getenv('FAISS_INDEX_PATH')
RETRIEVAL_METADATA_JSON = os.getenv('RETRIEVAL_METADATA_JSON')
GEMINI_API_KEY =os.getenv('GEMINI_API_KEY')
TOP_K =  int(os.getenv('TOP_K'))
CNN_THRESHOLD =  float(os.getenv('CNN_THRESHOLD'))
LABELS = eval(os.getenv('LABELS'))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



#===============================
# LOADING MODELS
#===============================

#loading cnn model densenet model 121
model = load_model(MODEL_PATH,device)

#loading faiss index
index, retrieval_metadata = load_faiss(FAISS_INDEX_PATH,RETRIEVAL_METADATA_JSON)

# loading geminin client
client = genai.Client(api_key=GEMINI_API_KEY)


# =========================
# PIPELINE
# =========================
def process_image(image):
    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs = torch.sigmoid(output)[0].cpu().numpy()
        emb = model.get_embedding(img).cpu().numpy().astype("float32")

    pred = LABELS[np.argmax(probs)]
    conf = float(np.max(probs))

    D, I = index.search(emb, TOP_K)
    distances = D[0]
    # OOD_THRESHOLD = 0.8
    # # ================= OOD CHECK =================
    # print(distances[0])
    # if distances[0] > OOD_THRESHOLD:
    #     return None, f"OOD: Not a chest X-ray {distances[0]}"

    # ================= RETRIEVE REPORTS =================
    reports = []
    weights = []
    for i, idx in enumerate(I[0]):
        if idx < len(retrieval_metadata):
            reports.append(retrieval_metadata[idx]["report"])
            weights.append(1 / (distances[i] + 1e-6))

    # ================= VOTING =================
    keywords = ["pneumonia", "effusion", "pneumothorax", "cardiomegaly", "atelectasis", "edema"]
    votes = []

    for r in reports:
        r = r.lower()
        for k in keywords:
            if k in r:
                votes.append(k)

    vote_counts = Counter(votes)
    common = vote_counts.most_common(2)

    # ================= DISAGREEMENT =================
    disagreement = False
    if len(common) > 1 and common[0][1] - common[1][1] <= 1:
        disagreement = True

    # ================= CONFIDENCE CHECK =================
    if conf < CNN_THRESHOLD:
        return None, f"Low CNN confidence ({conf:.2f})"

    # FAISS_THRESHOLD = 0.8
    # if distances[0] > FAISS_THRESHOLD:
    #     return None, f"Low similarity to known cases {distances[0]}"

    return {
        "prediction": pred,
        "confidence": conf,
        "reports": reports,
        "disagreement": disagreement,
        "keywords": [c[0] for c in common]
    }, None
