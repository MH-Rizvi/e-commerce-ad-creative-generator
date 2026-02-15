import mlflow
import mlflow.pytorch
import os
import torch
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict
from transformers import GPT2Tokenizer
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app

torch.set_num_threads(1)

app = FastAPI(title="Ad Creative Generator API")

# Metrics
REQUEST_COUNT = Counter("inference_requests_total", "Total requests")
INFERENCE_LATENCY = Histogram("inference_latency_seconds", "Inference time")
AD_QUALITY_SCORE = Gauge("ad_quality_score", "Ad quality score")
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Config
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-service:5000")
MODEL_NAME = "AdCreativeGenerator"
STAGE = "Production"

print(f"🚀 API Configuration: Tracking URI={MLFLOW_URI}")
mlflow.set_tracking_uri(MLFLOW_URI)

model = None
tokenizer = None

@app.on_event("startup")
def load_model():
    global model, tokenizer
    try:
        print(f"📥 Connecting to MLflow at {MLFLOW_URI}...")
        model_uri = f"models:/{MODEL_NAME}/{STAGE}"
        
        print("⚙️  Loading model with map_location='cpu'...")
        model = mlflow.pytorch.load_model(model_uri, map_location=torch.device('cpu')) # type: ignore
        model.eval()

        model.generation_config.forced_decoder_ids = None
        model.generation_config.forced_bos_token_id = None
        
        tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        tokenizer.pad_token = tokenizer.eos_token
        print("✅ Model Loaded Successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

class AdRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prompt: str
    max_length: int = 60

@app.post("/generate")
def generate_ad(request: AdRequest):
    if not model: 
        raise HTTPException(503, "Model not loaded. Check server logs.")
    
    REQUEST_COUNT.inc()
    start = time.time()
    
    try:
        full_prompt = f"Product Description:\n{request.prompt}\n\nAd:\n"
        inputs = tokenizer(full_prompt, return_tensors="pt") # type: ignore
        
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=request.max_length, do_sample=True,
                pad_token_id=tokenizer.eos_token_id # type: ignore
            )
            
        duration = time.time() - start
        INFERENCE_LATENCY.observe(duration)
        
        text = tokenizer.decode(output[0], skip_special_tokens=True) # type: ignore
        parts = text.split("Ad:\n")
        ad = parts[-1].strip() if len(parts) > 1 else text.strip()
        
        AD_QUALITY_SCORE.set(1.0 if len(ad) > 20 else 0.5)
        return {"generated_ad": ad, "latency": f"{duration:.2f}s"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/health")
def health(): return {"status": "healthy", "model_loaded": model is not None}
@app.get("/")
def root(): return RedirectResponse(url="/docs")