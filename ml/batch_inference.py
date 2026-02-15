import os
import torch
import mlflow
import mlflow.pytorch
from transformers import GPT2Tokenizer

# --- CONFIGURATION ---
# We just need to know where MLflow is
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-service:5000")
MODEL_NAME = "AdCreativeGenerator"
STAGE = "Production"

def run_inference():
    print(f"🚀 Connecting to MLflow: {MLFLOW_URI}")
    mlflow.set_tracking_uri(MLFLOW_URI)
    
    try:
        # 1. Get Model URI from Registry
        model_uri = f"models:/{MODEL_NAME}/{STAGE}"
        print(f"🔍 Requesting model: {model_uri}")
        
        # 2. Load the Model
        # NOTE: This only works if the model path in MLflow is reachable (S3)
        print(f"📥 Downloading model...")
        model = mlflow.pytorch.load_model(model_uri, map_location=torch.device('cpu')) # type: ignore
        model.eval()
        
        # 3. Load Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        tokenizer.pad_token = tokenizer.eos_token
        
        # 4. Generate Ads
        prompts = [
            "High-performance running shoes with breathable mesh.",
            "Organic dark chocolate with sea salt and almonds.",
            "Wireless noise-canceling headphones for deep focus."
        ]
        
        print("⚡ Starting inference...")
        for p in prompts:
            formatted = f"Product Description: {p}\n\nAd:\n"
            inputs = tokenizer(formatted, return_tensors="pt")
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=40, do_sample=True, top_p=0.92,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            ad = text.split("Ad:\n")[-1].strip()
            
            # --- PRINT RESULTS TO LOGS ---
            print("=" * 40)
            print(f"🛍️  INPUT: {p}")
            print(f"✨ OUTPUT: {ad}")
            print("=" * 40)

        print("✅ Batch Inference Finished Successfully.")

    except Exception as e:
        print(f"❌ Critical Failure: {e}")
        raise

if __name__ == "__main__":
    run_inference()