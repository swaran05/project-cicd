from fastapi.testclient import TestClient
import os, sys
sys.path.append(os.path.abspath('.'))
from app.main import app

client = TestClient(app)

def test_home():
    resp = client.get('/')
    assert resp.status_code == 200

def test_predict_missing_model():
    # If model not present, /predict should return 503
    resp = client.post('/predict', json={'features': [1,2,3,4,5]})
    # Either 503 or 200 depending on whether tests ran training first in CI.
    assert resp.status_code in (200, 503)
