import torch
import torch.nn as nn
import torchxrayvision as xrv
import load_faiss
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from google import genai

# ==============================
# Gemini API
# ==============================
client = genai.Client(api_key="AIzaSyA9HdtcPT70V8oLuq4TQfi-kh_6i_QFryk")

# ==============================
# Load FAISS
# ==============================
index = load_faiss.read_index("index/faiss.index")

# ==============================
# Load Metadata
# ==============================
metadata = pd.read_csv("index/mimic_metadata_found.csv")

# ==============================
# SAME MODEL CLASS AS TRAINING
# ==============================
class FineTunedDenseNet(nn.Module):
    def __init__(self, num_classes=7, weights="densenet121-res224-all"):
        super().__init__()
        base = xrv.models.DenseNet(weights=weights)
        self.features = base.features

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)
        return self.classifier(feat)

    def get_embedding(self, x):
        feat = torch.relu(self.features(x))
        feat = self.pool(feat).flatten(1)
        return torch.nn.functional.normalize(feat, p=2, dim=1)


# ==============================
# Load Model
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FineTunedDenseNet()

checkpoint = torch.load("models/densenet121_mimic_finetuned.pt", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

# ==============================
# Transform (IMPORTANT — same as training)
# ==============================
class ScaleToXRV:
    def __call__(self, x):
        return x * 2048.0 - 1024.0

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    ScaleToXRV(),
])

# ==============================
# Retrieve Similar Reports
# ==============================
def retrieve_reports(image_path, k=5):
    image = Image.open(image_path).convert("L")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = model.get_embedding(image)
        feat = feat.cpu().numpy().astype("float32")

    distances, indices = index.search(feat, k)

    retrieved_reports = []
    for idx in indices[0]:
        report = metadata.iloc[idx]["report"]
        retrieved_reports.append(report)

    return retrieved_reports

# ==============================
# Generate Report with Gemini
# ==============================
def generate_report(image_path):
    reports = retrieve_reports(image_path, k=5)

    prompt = """
You are a board-certified radiologist.

Write a chest X-ray report based on similar past reports.

Format:

FINDINGS:
- Lungs
- Pleura
- Heart
- Other findings

IMPRESSION:
- Diagnosis

Similar Reports:
"""

    for i, rep in enumerate(reports):
        prompt += f"\nReport {i+1}:\n{rep}\n"

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# ==============================
# Test
# ==============================
if __name__ == "__main__":
    test_image = r"C:\Users\kiran\OneDrive\Desktop\normal.jpg"
    final_report = generate_report(test_image)

    print("\n=========== GENERATED REPORT ===========\n")
    print(final_report)