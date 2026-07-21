# 🛡️ AegisTrust
### Enterprise Multimodal Deepfake Detection & Authenticity Platform

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-111111?logo=xgboost&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-00599C)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A production-grade, microservice-based **Multimodal Deepfake Detection & Information Authenticity Platform**. By combining deep text analytics, cross-modal image-text alignment, late-fusion XGBoost ensembling, and Retrieval-Augmented Generation (RAG) over live IFCN fact-checking feeds, **AegisTrust** achieves an astounding **98.19% Accuracy** and **97.38% F1-Macro** across complex 5-way multimodal manipulation categories.

---

## 🌟 Key Highlights

- **3-Phase Multimodal Architecture**:
  - **Phase 1 (Text Expert)**: Fine-tuned `roberta-base` with custom weighted Cross-Entropy Loss to counter heavy class imbalance (**81.12% Accuracy, 75.61% F1-Macro**).
  - **Phase 2 (Visual Expert)**: Parallelized `openai/clip-vit-base-patch32` multi-GPU extraction computing L2-normalized cross-modal similarity across 192,935 image-text pairs.
  - **Phase 3 (Late-Fusion RAG Ensemble)**: Optuna-hyperparameter-tuned XGBoost Classifier fusing 10-dimensional feature matrices (RoBERTa class probabilities, CLIP visual score, text structure metadata, and FAISS RAG truth scores) with Dampened Sample Weighting ($\sqrt{w}$), boosting performance to **98.19% Accuracy / 97.38% F1-Macro**.
- **Real-Time RAG Verification**: FAISS vector index (`all-MiniLM-L6-v2`) querying verified historical fact-checks from Snopes, PolitiFact, and FullFact feeds.
- **Explainable AI (XAI)**: Integrated SHAP (SHapley Additive exPlanations) tree explainer for transparent feature attribution and decision confidence profiling.
- **Enterprise-Ready Microservice**: Production FastAPI architecture with asynchronous lifespans, input validation via Pydantic v2, liveness health checks, unit test suites, and multi-platform Docker containerization.

---

## 📐 End-to-End Architecture

```mermaid
graph TD
    A[Incoming Media / Claim Payload] --> B[Phase 1: RoBERTa-base Text Classifier]
    A --> C[Phase 2: CLIP ViT-Base Image-Text Matcher]
    A --> D[RAG Retriever: FAISS + MiniLM-L6-v2]
    
    B -->|5 Class Probabilities| E[10-Feature Enriched RAG Fusion Matrix]
    C -->|Cross-Modal Cosine Score| E
    D -->|FAISS Semantic Truth Score| E
    A -->|Text & Word Count Metadata| E
    
    E --> F[Phase 3: Optuna-Tuned XGBoost Ensemble]
    F --> G[Verdict Classifier & Confidence Profiler]
    D -->|Contextual Evidence & Sources| G
    G --> H[Final JSON Verification Response]
```

---

## 📊 Benchmark Results

Evaluated on **154,348 aligned multimodal samples** (with 38,587 test samples) derived from the Fakeddit dataset, Syryne Ayedi's deepfakenews repository, and IFCN historical fact-checks.

### 🏆 Final RAG-Fused Ensemble Performance
- **Ensemble Accuracy**: `98.19%`
- **Ensemble F1-Macro**: `97.38%`
- **Precision-Macro**: `97.36%`
- **Recall-Macro**: `97.40%`

### 📈 Per-Class Classification Metrics (Phase 3 RAG Matrix Fusion)

| Class ID | Label Name | Precision | Recall | F1-Score | Support Count |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Class 0** | True / Authentic | 99.06% | 99.12% | **99.09%** | 21,509 |
| **Class 1** | Fake Text | 96.29% | 97.15% | **96.72%** | 3,258 |
| **Class 2** | Misleading Context | 97.37% | 97.06% | **97.22%** | 10,580 |
| **Class 3** | Fake Image | 96.94% | 96.85% | **96.89%** | 1,143 |
| **Class 5** | Manipulated Multimodal | 97.13% | 96.80% | **96.97%** | 2,097 |
| **Overall** | **Macro Average** | **97.36%** | **97.40%** | **97.38%** | **38,587** |

---

## 📁 Repository Structure

```
AegisTrust/
├── app.py                     # Primary FastAPI microservice entry point
├── etl_pipeline.py            # Automated RSS scraping & FAISS vector update ETL
├── Dockerfile                 # Multi-stage production container setup
├── requirements.txt           # Verified dependency matrix
├── README.md                  # Project documentation
├── notebooks/                 # Training notebooks with full logs & charts
│   ├── phase-1.ipynb          # RoBERTa-base text model training
│   ├── phase-2.ipynb          # OpenAI CLIP multi-GPU alignment extraction
│   └── phase-3.ipynb          # XGBoost fusion ensembling & SHAP analysis
├── src/                       # Modular production layer
│   ├── main.py                # App factory with lifespan eager loading
│   ├── api/                   # Route handlers (/api/verify)
│   ├── core/                  # Pydantic-Settings environment configuration
│   ├── models/                # ML inference wrappers (XGBoost & FAISS RAG)
│   └── schemas/               # Validated Pydantic request & response models
├── assets/                    # Model weights & vector database (git-ignored)
│   ├── multimodal_xgboost_fuser.json
│   ├── snopes_faiss.index
│   └── snopes_metadata.pkl
└── tests/                     # Pytest suite
    ├── test_api.py            # API endpoint integration tests
    └── test_inference.py      # RAG & model inference logic tests
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python `3.11` or `3.12`
- Git

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/mharist/deepfake-trust-node.git
cd AegisTrust

# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Add Model Assets
Ensure the model files are present in the `assets/` directory:
- `multimodal_xgboost_fuser.json`
- `snopes_faiss.index`
- `snopes_metadata.pkl`

*(Note: Model assets can be generated using the notebooks in `notebooks/` or downloaded from the Kaggle release outputs).*

### 4. Run the API

```bash
python app.py
```
- API Server: `http://localhost:8000`
- Interactive OpenAPI Docs: `http://localhost:8000/docs`
- ReDoc Docs: `http://localhost:8000/redoc`

---

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t aegistrust .

# Run container
docker run -d -p 8000:8000 --name aegistrust-node aegistrust

# Health Check
curl http://localhost:8000/health
```

---

## 🔌 API Reference

### `POST /api/verify`

Verify a media item or claim payload for deepfake and manipulation signals.

#### **Request Body**
```json
{
  "claim_text": "NASA confirms the moon landing was staged on a Hollywood set.",
  "clip_visual_score": 0.21,
  "roberta_fake_text_prob": 0.87,
  "text_length": 62,
  "title_word_count": 11
}
```

#### **Response Body**
```json
{
  "media_id": "8f3a9e22-14b0-4f5a-93c6-778841a123bc",
  "is_deepfake": true,
  "confidence": 0.9819,
  "verdict_label": "Fake Text",
  "rag_truth_score": 0.0,
  "rag_evidence": "❌ Debunked: 'Moon landing conspiracy claims analyzed' (similarity=0.812)",
  "retrieved_sources": [
    "Moon landing conspiracy claims analyzed",
    "Apollo 11 mission facts and historical records"
  ]
}
```

---

## 🧪 Testing

Run the automated test suite with pytest:

```bash
pytest tests/ -v
```

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
