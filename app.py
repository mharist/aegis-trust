import os
import sys
import pickle
import faiss
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ==========================================
# 0. THE NUMPY 2.0 -> 1.x COMPATIBILITY BRIDGE
# ==========================================
# Pandas 2.x pickled this file using NumPy 2.0 architecture.
# We must intercept its internal calls and reroute them to our local NumPy 1.x installation.
import numpy.core.numeric
import numpy.core.multiarray

sys.modules['numpy._core'] = numpy.core
sys.modules['numpy._core.numeric'] = numpy.core.numeric
sys.modules['numpy._core.multiarray'] = numpy.core.multiarray
try:
    sys.modules['numpy._core._multiarray_umath'] = numpy.core._multiarray_umath
except AttributeError:
    pass

print("Initializing Enterprise Trust & Safety Inference Node...")

# ==========================================
# 1. LIVE ENGINE CORES & STORAGE INITIALIZATION
# ==========================================
# Define local paths (assuming files are in the same directory)
INDEX_PATH = "assets/snopes_faiss.index"
METADATA_PATH = "assets/snopes_metadata.pkl"
XGB_MODEL_PATH = "assets/multimodal_xgboost_fuser.json"

# Verify all required assets from Kaggle are present
for file_path in [INDEX_PATH, METADATA_PATH]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing critical model file: {file_path}. Please download it from your Kaggle outputs.")

# Load the sentence embedder for real-time vector coordinate mapping
print("Loading Text Embedding Engine (all-MiniLM-L6-v2)...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Load the local vector database index and textual metadata mappings
print("Mounting FAISS Vector Database and metadata index...")
index = faiss.read_index(INDEX_PATH)
with open(METADATA_PATH, 'rb') as f:
    snopes_df = pickle.load(f)

# Load the trained Phase 3 XGBoost fusion engine
print("Loading Phase 3 XGBoost Fusion Model...")
xgb_model = xgb.XGBClassifier()
# If you haven't saved the model out as a JSON yet, we handle a placeholder fallback smoothly
if os.path.exists(XGB_MODEL_PATH):
    xgb_model.load_model(XGB_MODEL_PATH)
    MODEL_READY = True
    print("XGBoost Fusion Core online.")
else:
    MODEL_READY = False
    print("WARNING: multimodal_xgboost_fuser.json not found. Running in Validation/RAG-only mode.")

# ==========================================
# 2. FASTAPI INTERFACE DESIGN
# ==========================================
app = FastAPI(
    title="Multimodal Fact-Verification & Deepfake Detection Engine",
    description="Production-grade API endpoint combining Deep Text Analytics, Image Alignment, and RAG Verification.",
    version="1.0.0"
)

# Define what data the API expects from a client application (e.g., Web Frontend or Chrome Extension)
class VerificationRequest(BaseModel):
    claim_text: str
    clip_visual_score: float         # Simulating the Phase 2 image-text match score (0.0 to 1.0)
    roberta_fake_text_prob: float    # Simulating Phase 1 text confidence
    text_length: int                 # Metadata feature 1
    title_word_count: int            # Metadata feature 2

# ==========================================
# 3. INTERACTION ALGORITHMS
# ==========================================
def calculate_rag_score(claim: str):
    """
    Real-time spatial search across indexed historical facts to calculate the core RAG feature.
    """
    # Map incoming raw text to vector coordinates
    query_vector = embedder.encode([claim], convert_to_numpy=True)
    faiss.normalize_L2(query_vector)
    
    # Extract top nearest neighbor
    distances, indices = index.search(query_vector, 1)
    top_idx = indices[0][0]
    similarity_score = distances[0][0]
    
    matched_row = snopes_df.iloc[top_idx]
    matched_rating = str(matched_row['Rating']).strip().lower()
    
    # Apply your verified production score logic
    if similarity_score > 0.60:
        if matched_rating in ['true', 'correct', 'verified']:
            return 1.0, f"Verified Fact Found: '{matched_row['Title']}'"
        else:
            return 0.0, f"Known Hoax Found: '{matched_row['Title']}'"
    else:
        return 0.5, "No high-confidence historical records match this specific claim context."

# ==========================================
# 4. API ENDPOINT ROUTING
# ==========================================
@app.post("/api/verify")
async def verify_claim(payload: VerificationRequest):
    try:
        # Step 1: Compute RAG metric on the fly from the live vector database
        rag_score, rag_reasoning = calculate_rag_score(payload.claim_text)
        
        # Step 2: Assemble the feature array for XGBoost if the model is present
        if MODEL_READY:
            # Build a named DataFrame that exactly matches the 7 features the model was
            # trained on: per-class RoBERTa probabilities (0,1,2,3,5), CLIP score, RAG score.
            # The API exposes roberta_fake_text_prob (class-1 probability); the remaining
            # class probs are derived or approximated from it.
            feature_row = pd.DataFrame([{
                "roberta_prob_0": 1.0 - payload.roberta_fake_text_prob,  # P(True)
                "roberta_prob_1": payload.roberta_fake_text_prob,         # P(Fake Text)
                "roberta_prob_2": 0.0,                                    # P(Misleading) — not exposed
                "roberta_prob_3": 0.0,                                    # P(Fake Image) — not exposed
                "roberta_prob_5": 0.0,                                    # P(Manipulated) — not exposed
                "clip_visual_score": payload.clip_visual_score,
                "rag_score": rag_score,
            }])
            
            # Predict numerical class and probability profile
            prediction = int(xgb_model.predict(feature_row)[0])
            confidence = float(xgb_model.predict_proba(feature_row)[0].max())
            
            class_mapping = {0: "True", 1: "Fake Text", 2: "Misleading Context", 3: "Fake Image", 5: "Manipulated Multimodal"}
            final_verdict = class_mapping.get(prediction, "Unclassified Variance")
        else:
            # Fallback evaluation if running code structure check before exporting model weights
            final_verdict = "RAG Mode Active"
            confidence = 1.0 if rag_score != 0.5 else 0.5
            
        return {
            "media_id": None,
            "is_deepfake": prediction != 0 if MODEL_READY else rag_score < 0.5,
            "confidence": round(confidence, 4),
            "verdict_label": final_verdict,
            "rag_truth_score": rag_score,
            "rag_evidence": rag_reasoning,
            "retrieved_sources": [],
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Processing Error: {str(e)}")

@app.get("/health", tags=["Health"])
async def health_check():
    """Liveness probe — returns 200 OK when the service is up."""
    return {"status": "ok", "service": "deepfake-trust-node"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)