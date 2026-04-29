# Reliable Chest X-ray Report Generator

A Streamlit application for chest X-ray report generation using a fine-tuned
DenseNet-121 classifier, FAISS similarity retrieval, and Gemini 2.5 Flash.

The current implementation is centered on `src/main.py`: it loads the CNN
checkpoint, FAISS index, retrieval metadata, preprocessing transform, and Gemini
client from `.env`, then exposes `process_image()` for the Streamlit UI.

> For research and educational use only. This project is not a medical device,
> and generated reports must not be used as a substitute for a qualified
> radiologist.

## Pipeline

```text
Uploaded chest X-ray
        |
        v
PIL + TorchVision preprocessing
        |
        v
Fine-tuned DenseNet-121
  - 7-label disease prediction
  - 1024-d normalized embedding
        |
        v
FAISS retrieval over indexed cases
        |
        v
Keyword voting + disagreement check
        |
        v
Gemini 2.5 Flash structured report
        |
        v
Optional report Q&A chat
```

## Current Project Structure

```text
cxr/
|-- app.py                         # Main Streamlit app entrypoint
|-- streamlit_demo/
|   `-- app.py                     # Streamlit app copy/alternate entrypoint
|-- src/
|   |-- main.py                    # Runtime pipeline and process_image()
|   |-- model_architecture.py      # FineTunedDenseNet and checkpoint loading
|   |-- transform.py               # Image preprocessing for TorchXRayVision
|   |-- load_faiss.py              # Cached FAISS index + metadata loader
|   |-- report.py                  # Gemini report generation and report chat
|   `-- build/
|       |-- prepare_mimic_data.py  # Build flat metadata from MIMIC-CXR CSV
|       |-- embed_images.py        # Extract DenseNet embeddings
|       |-- build_faiss.py         # Build FAISS index from embeddings
|       |-- train_classifier.py    # Fine-tune DenseNet classifier
|       |-- retrain_cnn.py         # Additional CNN retraining workflow
|       |-- report_generator.py    # Report generation experiments
|       |-- reliable_report_generator.py
|       `-- evaluate_reports.py    # BLEU/ROUGE/BERTScore evaluation
|-- index/                         # Generated retrieval artifacts
|   |-- faiss.index
|   |-- embeddings.npy
|   |-- metadata.json
|   `-- mimic_metadata*.csv/json
|-- models/                        # Model checkpoints and model assets
|-- outputs/                       # Generated report experiment outputs
|-- results/                       # Evaluation and sample result files
|-- .env.example                   # Example runtime configuration
|-- requirements.txt
`-- README.md
```

Large generated artifacts are ignored by git through `.gitignore`. The working
tree currently also contains `index.zip` and `models.zip`, which appear to be
portable copies of the generated `index/` and `models/` directories.

## Runtime Configuration

Create a `.env` file in the project root. Use `.env.example` as the template and
update the paths for your local artifacts:

```env
MODEL_PATH="models/densenet121_mimic_finetuned.pt"
FAISS_INDEX_PATH="index/faiss.index"
RETRIEVAL_METADATA_JSON="index/metadata.json"
GEMINI_API_KEY="your_gemini_api_key"
TOP_K=5
CNN_THRESHOLD=0.2
LABELS=["Atelectasis", "Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax", "Edema", "No Finding"]
```

The runtime code expects:

- `MODEL_PATH` to point to a PyTorch checkpoint containing `model_state_dict`.
- `FAISS_INDEX_PATH` to point to a FAISS index built from 1024-dimensional
  normalized DenseNet embeddings.
- `RETRIEVAL_METADATA_JSON` to be a JSON list whose entries include a `report`
  field.
- `GEMINI_API_KEY` to be valid for the Google GenAI SDK.
- `LABELS` to contain the same 7 labels used by the classifier head.

## Installation

Python 3.11 is recommended by the app comments.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The pinned requirements include PyTorch CUDA 11.8 wheels. If your machine does
not use CUDA 11.8, install the PyTorch build appropriate for your environment.

## Run the App

From the project root:

```powershell
streamlit run app.py
```

You can also run the alternate app copy:

```powershell
streamlit run streamlit_demo/app.py
```

Workflow in the UI:

1. Upload a chest X-ray image (`.jpg` or `.png`).
2. Click **Generate Report**.
3. Review the CNN prediction and confidence.
4. If retrieved reports disagree, the app shows a warning.
5. Read the generated `FINDINGS` and `IMPRESSION`.
6. Ask follow-up questions in the report chat section.

## How Inference Works

`process_image(image)` in `src/main.py` performs the main runtime logic:

1. Converts the image to the TorchXRayVision input format: grayscale, 224 x 224,
   tensor, scaled from `[0, 1]` to `[-1024, 1024]`.
2. Runs the fine-tuned DenseNet-121 model.
3. Applies sigmoid activation and selects the highest-probability label.
4. Extracts a normalized 1024-dimensional embedding from the CNN feature trunk.
5. Searches FAISS for the top `TOP_K` similar indexed cases.
6. Collects retrieved radiology reports from `metadata.json`.
7. Uses simple keyword voting over common findings:
   `pneumonia`, `effusion`, `pneumothorax`, `cardiomegaly`, `atelectasis`,
   and `edema`.
8. Flags disagreement when the top two keyword votes are close.
9. Rejects low-confidence CNN predictions below `CNN_THRESHOLD`.
10. Sends retrieved reports and keyword findings to Gemini 2.5 Flash to produce
    the final structured report.

## Model

The deployed classifier is defined in `src/model_architecture.py`.

- Base model: TorchXRayVision DenseNet-121 with `densenet121-res224-all`
  weights.
- Feature output: 1024-dimensional embedding.
- Classifier head: dropout, linear 1024 -> 256, ReLU, dropout, linear 256 -> 7.
- Runtime labels:
  - Atelectasis
  - Cardiomegaly
  - Effusion
  - Pneumonia
  - Pneumothorax
  - Edema
  - No Finding

## Rebuilding Artifacts

The app can run directly if `models/` and `index/` already contain compatible
artifacts. Use the scripts below when rebuilding from MIMIC-CXR data.

### 1. Prepare Metadata

```powershell
python src/build/prepare_mimic_data.py `
  --csv data/mimic_cxr_aug_validate.csv `
  --data_root "C:/path/to/official_data_iccv_final" `
  --output_csv index/mimic_metadata.csv `
  --output_json index/metadata.json `
  --verify
```

`--data_root` must be the folder that contains the `files/` directory.

### 2. Train or Reuse the Classifier

```powershell
python src/build/train_classifier.py `
  --metadata_csv index/mimic_metadata_found.csv `
  --output_dir models `
  --epochs 10 `
  --batch_size 16 `
  --lr 0.0001
```

The training script saves the best checkpoint as:

```text
models/densenet121_mimic_finetuned.pt
```

### 3. Generate Embeddings

```powershell
python src/build/embed_images.py `
  --image_dir data/images `
  --csv index/mimic_metadata.csv `
  --output_dir index `
  --batch_size 32 `
  --workers 0
```

When a CSV is supplied, the script reads image paths from the `image_path`
column and writes:

```text
index/embeddings.npy
index/metadata.json
```

### 4. Build FAISS

```powershell
python src/build/build_faiss.py `
  --embeddings_path index/embeddings.npy `
  --index_path index/faiss.index `
  --verify
```

The default index is `IndexFlatIP`, which performs cosine similarity search when
embeddings are L2-normalized.

## Evaluation

Report-generation evaluation is available through:

```powershell
python src/build/evaluate_reports.py `
  --metadata_csv index/mimic_metadata_found.csv `
  --model_path models/densenet121_mimic_finetuned.pt `
  --index_path index/faiss.index `
  --api_key "your_gemini_api_key" `
  --num_samples 30
```

The evaluator computes BLEU, ROUGE, and BERTScore-style metrics over sampled
generated reports.

## Troubleshooting

| Problem | Likely fix |
| --- | --- |
| `KeyError: 'MODEL_PATH'` or env values are `None` | Check that `.env` exists in the project root and variable names match `.env.example`. |
| Model checkpoint fails to load | Ensure `MODEL_PATH` points to a checkpoint created for the current `FineTunedDenseNet` architecture. |
| FAISS load fails | Ensure `FAISS_INDEX_PATH` points to an existing `.index` file and `faiss-cpu` is installed. |
| Retrieved metadata has no reports | Ensure `RETRIEVAL_METADATA_JSON` points to JSON records with a `report` field. |
| Low CNN confidence | Lower `CNN_THRESHOLD` for testing or use a clearer frontal chest X-ray. |
| CUDA/PyTorch install issues | Install the PyTorch build matching your GPU, CUDA version, or CPU-only environment. |
| Streamlit import errors from `src` | Run Streamlit from the project root: `streamlit run app.py`. |

## Notes

- The current app imports `client` and `process_image` from `src.main`, so model,
  FAISS, and Gemini initialization happen when the Streamlit app starts.
- `app.py` and `streamlit_demo/app.py` currently contain the same UI code.
- `.env` is ignored by git and should contain private local secrets only.
- Generated folders such as `models/`, `index/`, `outputs/`, and `results/` are
  ignored by git because they can be large and environment-specific.
