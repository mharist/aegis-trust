# 🛡️ Deepfake Trust Node

A production-ready FastAPI microservice that performs multimodal deepfake verification using late-fusion XGBoost and Retrieval-Augmented Generation (RAG) with FAISS.

---

## 📐 Architecture

```
POST /api/verify
      │
      ▼
 ┌──────────────────────────────────────────┐
 │  Feature Extraction (client-side or      │
 │  upstream pipeline)                      │
 └──────────────┬───────────────────────────┘
                │  feature vector payload
                ▼
 ┌──────────────────────────────────────────┐
 │  XGBoost Fusion Model                    │
 │  multimodal_xgboost_fuser.json           │
 └──────────────┬───────────────────────────┘
                │  probability score
                ▼
 ┌──────────────────────────────────────────┐
 │  RAG Retriever (FAISS + LLM)             │
 │  snopes_faiss.index / snopes_metadata    │
 └──────────────┬───────────────────────────┘
                │  contextual explanation
                ▼
         JSON Response
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- pip

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd Deepfake_Trust_Node

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env .env.local   # or just edit .env directly
# Fill in your API keys and model paths
```

### 3. Add Model Assets

Place the following files in the `assets/` directory:
- `multimodal_xgboost_fuser.json`
- `snopes_faiss.index`
- `snopes_metadata.pkl`

### 4. Run

```bash
python app.py
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

---

## 🐳 Docker

```bash
# Build
docker build -t deepfake-trust-node .

# Run
docker run -p 8000:8000 --env-file .env deepfake-trust-node
```

---

## 🔌 API Reference

### `POST /api/verify`

Verify whether a media sample is a deepfake.

**Request Body**
```json
{
  "features": [0.12, 0.87, ...],   // Flattened multimodal feature vector
  "media_id": "optional-uuid",
  "enable_rag": true
}
```

**Response**
```json
{
  "media_id": "optional-uuid",
  "is_deepfake": true,
  "confidence": 0.94,
  "explanation": "...",
  "retrieved_evidence": [...]
}
```

### `GET /health`

Returns `200 OK` when the service is healthy.

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```
Deepfake_Trust_Node/
├── app.py               # Entry point
├── src/
│   ├── main.py          # FastAPI app factory
│   ├── api/             # Route handlers
│   ├── core/            # Config & settings
│   ├── models/          # ML inference wrappers
│   └── schemas/         # Pydantic schemas
├── assets/              # Model weights (not committed)
└── tests/               # Test suite
```

---

## 📄 License

MIT — see `LICENSE` for details.
