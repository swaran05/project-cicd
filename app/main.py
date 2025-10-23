from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import os
import pickle

app = FastAPI(title="IPL Score Predictor (placeholder)")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.h5")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

class PredictRequest(BaseModel):
    features: list  # expected: [decoded_venue, decoded_batting_team, decoded_bowling_team, decoded_striker, decoded_bowler]

def load_resources():
    model = None
    scaler = None
    try:
        # Lazy imports for speed
        from tensorflow import keras
        model = keras.models.load_model(MODEL_PATH)
    except Exception as e:
        model = None
    try:
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
    except Exception:
        scaler = None
    return model, scaler

model, scaler = load_resources()

@app.get("/")
def home():
    msg = {"message": "IPL Score Predictor API (placeholder)."}
    if model is None or scaler is None:
        msg["note"] = "Model or scaler not found. Run 'python train_placeholder.py' locally (see README) to create them."
    return msg

@app.post("/predict")
def predict(req: PredictRequest):
    global model, scaler
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not available. Run training script to create them.")
    features = req.features
    if not isinstance(features, list) or len(features) != 5:
        raise HTTPException(status_code=400, detail="Expecting a list of 5 numeric features: [venue, batting_team, bowling_team, striker, bowler]")
    try:
        x = np.array(features).reshape(1, -1)
        x = scaler.transform(x)
        pred = model.predict(x)
        # handle keras shape (1,1)
        pred_val = float(pred.ravel()[0])
        return {"predicted_score": round(pred_val)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
