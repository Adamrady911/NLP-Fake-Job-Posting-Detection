"""FastAPI backend for Fake Job Posting Detection.
Run from the repo root:  uvicorn api.app:app --reload   then open http://127.0.0.1:8000/docs
"""
import html
import os
import re
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "distilbert")
MAX_LEN = 256  # same as training
MIN_WORDS = 5


class ModelName(str, Enum):
    baseline = "baseline"
    distilbert = "distilbert"
    bert_base = "bert_base"
    roberta_base = "roberta_base"
    albert_base = "albert_base"
    electra_small = "electra_small"
    deberta_v3_small = "deberta_v3_small"


models = {}  # filled once at startup


def clean(text: str) -> str:
    """Same cleaning as the preprocessing notebook."""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>|http\S+|www\.\S+|#(URL|EMAIL|PHONE)_\w+#", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_baseline(path: Path):
    import joblib
    import numpy as np

    pipe = joblib.load(path)

    def predict(text: str) -> float:  # returns P(fake)
        if hasattr(pipe, "predict_proba"):
            return float(pipe.predict_proba([text])[0, 1])
        # LinearSVC has no probabilities: sigmoid of the margin is only an approximate score
        return float(1 / (1 + np.exp(-pipe.decision_function([text])[0])))

    return predict


def load_transformer(path: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(text: str) -> float:
        inputs = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        return float(torch.softmax(logits, dim=-1)[0, 1])

    return predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in ModelName:
        is_baseline = name is ModelName.baseline
        path = MODELS_DIR / ("baseline.joblib" if is_baseline else name.value)
        if not path.exists():
            print(f"[skip] {name.value}: {path} not found")
            continue
        try:
            models[name.value] = load_baseline(path) if is_baseline else load_transformer(path)
            print(f"[ok]   {name.value}")
        except Exception as error:  # one broken model must not stop the others
            print(f"[fail] {name.value}: {error}")
    yield
    models.clear()


app = FastAPI(title="Fake Job Posting Detection API", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=20000, description="Job posting text (English)",
                      examples=["Data entry clerk needed. Work from home, earn $500 per day, no experience required."])
    model: ModelName | None = Field(None, description="Leave empty to use the default model")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    fake_probability: float
    model: str


FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND)


@app.get("/health")
def health():
    return {"status": "ok" if models else "no models loaded",
            "loaded_models": list(models), "default_model": DEFAULT_MODEL}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    text = clean(request.text)
    if len(text.split()) < MIN_WORDS:
        raise HTTPException(422, f"Text must contain at least {MIN_WORDS} words after cleaning.")
    name = request.model.value if request.model else DEFAULT_MODEL
    if name not in models:
        raise HTTPException(503, f"Model '{name}' is not loaded. Available: {list(models)}")
    p_fake = models[name](text)
    fake = p_fake >= 0.5
    return PredictResponse(label="fake" if fake else "real",
                           confidence=round(p_fake if fake else 1 - p_fake, 4),
                           fake_probability=round(p_fake, 4), model=name)
