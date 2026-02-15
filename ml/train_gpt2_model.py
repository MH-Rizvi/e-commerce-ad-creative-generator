import os
import io
import boto3
import pandas as pd
import torch
import mlflow
import mlflow.pytorch
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    TrainerCallback
)
from mlflow.tracking import MlflowClient

torch.set_num_threads(1)

# --- CONFIGURATION ---
S3_BUCKET_FEATURES = os.getenv("S3_BUCKET", "mlops-adgen-features-mhrizvi")
TRAINING_KEY = "training/products_training.csv"
EXPERIMENT_NAME = "Ad_Creative_Production"  # Ensure this is a NEW name or delete the old one
MODEL_NAME = "AdCreativeGenerator" 
BASE_MODEL = "distilgpt2"
OUTPUT_DIR = "./outputs"
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-service:5000")

# --- CRITICAL: DEFINE S3 ARTIFACT PATH ---
ARTIFACT_PATH = f"s3://{S3_BUCKET_FEATURES}/mlflow-artifacts"
LOSS_THRESHOLD = 4.0 

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_training_data():
    print(f"Loading data from s3://{S3_BUCKET_FEATURES}/{TRAINING_KEY}")
    s3 = boto3.client("s3")
    obj = s3.get_object(Bucket=S3_BUCKET_FEATURES, Key=TRAINING_KEY)
    df = pd.read_csv(io.BytesIO(obj["Body"].read()))
    df["input_text"] = df["input_text"].astype(str)
    df["target_text"] = df["target_text"].astype(str)
    return df

class GPT2AdDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.examples = []
        for _, row in dataframe.iterrows():
            prefix = "Product Description:\n"
            middle = f"\n\nAd:\n{row['target_text']}"
            
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            target_ids = tokenizer.encode(middle, add_special_tokens=False, truncation=True, max_length=max_length//2)
            
            reserved_space = len(prefix_ids) + len(target_ids) + 1
            allowed_desc_len = max_length - reserved_space
            
            if allowed_desc_len < 1: continue
                
            desc_ids = tokenizer.encode(row['input_text'], add_special_tokens=False, truncation=True, max_length=allowed_desc_len)
            full_input_ids = prefix_ids + desc_ids + target_ids + [tokenizer.eos_token_id]
            
            padding_len = max_length - len(full_input_ids)
            if padding_len < 0: 
                full_input_ids = full_input_ids[:max_length]
                padding_len = 0
                
            attention_mask = [1] * len(full_input_ids)
            full_input_ids += [tokenizer.pad_token_id] * padding_len
            attention_mask += [0] * padding_len
            
            self.examples.append({
                "input_ids": torch.tensor(full_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(full_input_ids, dtype=torch.long)
            })
            
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]

class LossLoggerCallback(TrainerCallback):
    def __init__(self): self.train_losses = []
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(logs["loss"])
            mlflow.log_metric("train_loss", logs["loss"], step=state.global_step)

def train_and_evaluate():
    print(f"🚀 Connecting to MLflow: {MLFLOW_URI}")
    mlflow.set_tracking_uri(MLFLOW_URI)

    # --- THE FIX: FORCE S3 CREATION ---
    print(f"⚙️  Setting Experiment: {EXPERIMENT_NAME}")
    print(f"📦 Artifact Location: {ARTIFACT_PATH}")
    
    try:
        # Create experiment with explicit S3 path
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_PATH)
    except:
        # If it already exists, just ignore the error
        pass
    
    mlflow.set_experiment(EXPERIMENT_NAME)
    # ----------------------------------

    df = load_training_data()
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token 

    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    train_dataset = GPT2AdDataset(train_df, tokenizer)
    loss_callback = LossLoggerCallback()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        num_train_epochs=1,
        logging_steps=1,  
        evaluation_strategy="no",  # type: ignore
        save_strategy="no",
        report_to="none",
        optim="adamw_torch"
    )

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"Started MLflow run: {run_id}")
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer, # type: ignore
            callbacks=[loss_callback]
        )

        print("Starting training on CPU...")
        trainer.train()

        # Log Metrics & Artifacts
        final_loss = loss_callback.train_losses[-1] if loss_callback.train_losses else 10.0
        mlflow.log_metric("final_loss", final_loss)
        
        # Log the model artifacts to S3
        mlflow.pytorch.log_model( # type: ignore
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME, 
            input_example=train_dataset[0]["input_ids"].unsqueeze(0).numpy()
        )
        
        # --- CONDITIONAL PROMOTION LOGIC ---
        client = MlflowClient()
        latest_version = client.get_latest_versions(MODEL_NAME, stages=["None"])[0]
        
        print(f"📉 Final Loss: {final_loss}")
        
        if final_loss < LOSS_THRESHOLD:
            print(f"✅ Model meets quality threshold ({final_loss} < {LOSS_THRESHOLD}). Promoting to Production...")
            
            # 1. Archive old Production models
            existing_prod = client.get_latest_versions(MODEL_NAME, stages=["Production"])
            for mv in existing_prod:
                client.transition_model_version_stage(
                    name=MODEL_NAME,
                    version=mv.version,
                    stage="Archived"
                )
            
            # 2. Promote New Model
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=latest_version.version,
                stage="Production"
            )
            print(f"🚀 Version {latest_version.version} is now PRODUCTION!")
        else:
            print(f"⚠️ Model loss ({final_loss}) is too high. Staying in Staging.")

        return run_id

if __name__ == "__main__":
    train_and_evaluate()