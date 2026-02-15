from airflow import DAG # type: ignore
from airflow.operators.python import PythonOperator # type: ignore
from datetime import datetime
import boto3 # type: ignore
import pandas as pd # type: ignore
import io
from airflow.operators.trigger_dagrun import TriggerDagRunOperator # type: ignore

RAW_BUCKET = "mlops-adgen-data-mhrizvi"
FEATURES_BUCKET = "mlops-adgen-features-mhrizvi"
CSV_KEY = "raw/products.csv"
FEATURES_KEY = "features/products_features.csv"
TRAINING_KEY = "training/products_training.csv"  # new training CSV path

def ingest_and_process():
    s3 = boto3.client("s3")
    
    # Download CSV from S3
    obj = s3.get_object(Bucket=RAW_BUCKET, Key=CSV_KEY)
    df = pd.read_csv(io.BytesIO(obj['Body'].read()))
    
    # Create features
    df['ad_text'] = df['title'] + " - Buy now!"  # type: ignore # placeholder
    
    # Save features CSV
    features_buffer = io.StringIO()
    df.to_csv(features_buffer, index=False)
    s3.put_object(Bucket=FEATURES_BUCKET, Key=FEATURES_KEY, Body=features_buffer.getvalue())
    print(f"Features CSV uploaded to s3://{FEATURES_BUCKET}/{FEATURES_KEY}")
    
    # Prepare training data
    df['input_text'] = df['title'] + " " + df['description'] # type: ignore
    df['target_text'] = df['ad_text']  # placeholder, will be replaced by model-generated ads later
    
    training_buffer = io.StringIO()
    df[['input_text', 'target_text']].to_csv(training_buffer, index=False)
    s3.put_object(Bucket=FEATURES_BUCKET, Key=TRAINING_KEY, Body=training_buffer.getvalue())
    print(f"Training CSV uploaded to s3://{FEATURES_BUCKET}/{TRAINING_KEY}")

with DAG(
    dag_id="data_ingestion_dag",
    start_date=datetime(2025, 12, 13),
    schedule_interval="@daily", # type: ignore
    catchup=False,
) as dag:
    
    ingest_task = PythonOperator(
        task_id="ingest_products",
        python_callable=ingest_and_process
    )

    # NEW: Trigger the Training DAG
    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retrain_gpt2",
        trigger_dag_id="retrain_gpt2_model", # Must match retrain DAG ID
        wait_for_completion=False
    )

    ingest_task >> trigger_retrain # type: ignore
