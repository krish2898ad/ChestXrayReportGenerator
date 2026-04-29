import faiss
import json
import streamlit as st
# =========================
# LOAD FAISS
# =========================
@st.cache_resource
def load_faiss(FAISS_INDEX_PATH,RETRIEVAL_METADATA_JSON):
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(RETRIEVAL_METADATA_JSON, "r") as f:
        metadata = json.load(f)
    return index, metadata
