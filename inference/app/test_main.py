import sys
from unittest.mock import MagicMock

# ==================================================================================
# INSTRUCTOR NOTE: MLOps Best Practice - CI/CD Model Management
# ==================================================================================
# In a production CI/CD pipeline (GitHub Actions), we do NOT load the actual heavy 
# machine learning model (500MB+) for Unit Testing. 
#
# Reasons:
# 1. The model artifacts are stored in a Model Registry (MLflow), not in Git.
# 2. Loading heavy models consumes excessive memory/CPU, crashing CI runners.
# 3. Unit tests focus on testing the API logic (endpoints, validation), not the model predictions.
#
# Therefore, we Mock the MLflow and Model components below to simulate 
# a successful model load. Real model inference is validated via Integration Tests.
# ==================================================================================

# --- MOCK SETUP START ---
# We mock 'mlflow' globally to bypass the connection to the missing SQLite DB in CI/CD
mock_mlflow = MagicMock()
sys.modules["mlflow"] = mock_mlflow
sys.modules["mlflow.pytorch"] = MagicMock()
# --- MOCK SETUP END ---

from fastapi.testclient import TestClient
# Now we import the app (it will use the fake mlflow safely)
from app.main import app

def test_health_check_success():
    """
    Verifies that the /health endpoint correctly reports the system status.
    Simulates a 'Model Loaded' state using mocks.
    """
    # 1. Mock the load_model function to return a dummy object (simulating a loaded model)
    mock_mlflow.pytorch.load_model.return_value = MagicMock()
    
    # 2. Mock the Tokenizer to avoid downloading files from HuggingFace during test
    with unittest.mock.patch("app.main.GPT2Tokenizer.from_pretrained") as mock_tok:
        mock_tok.return_value = MagicMock()
        
        # 3. Initialize the TestClient
        with TestClient(app) as client:
            response = client.get("/health")
            
            # 4. Verify API Logic
            assert response.status_code == 200
            # This confirms our API logic correctly interprets a loaded model as "True"
            assert response.json() == {"status": "healthy", "model_loaded": True}

def test_generate_endpoint_validation():
    """
    Verifies that the /generate endpoint correctly handles invalid input (e.g. missing prompt).
    """
    with TestClient(app) as client:
        # Send a request with NO data
        response = client.post("/generate", json={}) 
        # API should reject it (Validation Error)
        assert response.status_code == 422 

import unittest.mock