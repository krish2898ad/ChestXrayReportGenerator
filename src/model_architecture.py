import torchxrayvision as xrv
import torch.nn as nn
import torch
import streamlit as st
# =========================
# MODEL
# =========================
class FineTunedDenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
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

# Load model
@st.cache_resource
def load_model(model_path:str,device:str):
    model = FineTunedDenseNet()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model
