# Fake Job Posting Detection API

## Setup
1. Download the saved models into `models/` at the repo root:
   `models/baseline.joblib`, `models/distilbert/`, `models/albert_base/`, ... (only the ones present are loaded).
2. `pip install -r api/requirements.txt`
3. `uvicorn api.app:app --reload`
4. Open http://127.0.0.1:8000/docs

## Endpoints
- `GET /health`: loaded models and the default model.
- `POST /predict`: body `{"text": "...", "model": "distilbert"}` (`model` is optional).
  Returns `label`, `confidence`, `fake_probability`, `model`.

Errors: 422 for invalid input or an unknown model name, 503 if the model is not loaded.
The baseline SVM score is not a calibrated probability.
Set `MODELS_DIR` or `DEFAULT_MODEL` to change the defaults.
