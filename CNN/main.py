import io
import json
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

IMG_SIZE = (100, 100)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "fruits_cnn.h5"
DEFAULT_MAPPING_PATH = BASE_DIR / "models" / "class_indices.json"

app = FastAPI(title="Fruits CNN Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_idx_to_class: dict[int, str] | None = None


def load_artifacts(
    model_path: Path | None = None,
    mapping_path: Path | None = None,
):
    """Load the Keras fruits CNN model and its class_indices.json label mapping."""
    global _model, _idx_to_class
    m_path = Path(os.getenv("MODEL_PATH", model_path or DEFAULT_MODEL_PATH))
    c_path = Path(os.getenv("CLASS_INDICES_PATH", mapping_path or DEFAULT_MAPPING_PATH))

    if not m_path.exists():
        raise FileNotFoundError(f"Model file not found at {m_path}")
    if not c_path.exists():
        raise FileNotFoundError(
            f"Class index mapping not found at {c_path}. "
            "Refusing to serve predictions without class_indices.json."
        )

    from tensorflow.keras.models import load_model

    model = load_model(m_path)
    with open(c_path, "r", encoding="utf-8") as f:
        class_indices = json.load(f)

    idx_to_class = {int(idx): label for label, idx in class_indices.items()}
    num_outputs = int(model.output_shape[-1])
    if len(idx_to_class) != num_outputs:
        raise ValueError(
            f"Mapping size ({len(idx_to_class)}) does not match model outputs ({num_outputs})."
        )

    _model = model
    _idx_to_class = idx_to_class
    return _model, _idx_to_class


def get_artifacts():
    """Return cached model and label mapping, loading them on first request if needed."""
    if _model is None or _idx_to_class is None:
        return load_artifacts()
    return _model, _idx_to_class


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes, resize to 100x100 RGB, and rescale to [0, 1]."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.get("/")
def home():
    return {"message": "Fruits CNN Classifier API is running. Open /docs to test /predict."}


@app.get("/health")
def health():
    try:
        _, idx_to_class = get_artifacts()
        return {
            "status": "ok",
            "model_loaded": True,
            "classes": [idx_to_class[i] for i in sorted(idx_to_class)],
        }
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        model, idx_to_class = get_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    batch = preprocess_image(image_bytes)
    probs = model.predict(batch, verbose=0)[0]

    ordered_indices = sorted(idx_to_class.keys())
    prob_vector = {idx_to_class[i]: round(float(probs[i]), 6) for i in ordered_indices}

    ranked = sorted(ordered_indices, key=lambda i: float(probs[i]), reverse=True)
    top_2 = [
        {"class": idx_to_class[i], "probability": round(float(probs[i]), 6)}
        for i in ranked[:2]
    ]

    return {
        "filename": file.filename,
        "predicted_class": top_2[0]["class"],
        "confidence": top_2[0]["probability"],
        "probabilities": prob_vector,
        "top_2": top_2,
    }


# Run locally from lab08/:
#   ..\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
