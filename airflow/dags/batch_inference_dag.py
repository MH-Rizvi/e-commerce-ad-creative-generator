from airflow import DAG
from airflow.providers.cncf.kubernetes.operators.kubernetes_pod import KubernetesPodOperator # type: ignore
from datetime import datetime
import os

# --- CONFIGURATION ---
TRAINING_IMAGE = "mhrizvi28/ad-training:latest" 
MLFLOW_URI = "http://mlflow-service:5000" 

# We minimal env vars needed to talk to MLflow and S3 (to download the model)
POD_ENV_VARS = {
    "MLFLOW_TRACKING_URI": MLFLOW_URI,
    "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
    "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
    "AWS_DEFAULT_REGION": "us-east-1",
    "S3_BUCKET": "mlops-adgen-features-mhrizvi" 
}

with DAG(
    dag_id="batch_inference_dag",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["k8s", "inference"],
) as dag:

    inference_task = KubernetesPodOperator(
        task_id="run_batch_inference_pod",
        name="gpt2-batch-inference",
        namespace="default",
        image=TRAINING_IMAGE,
        image_pull_policy="Always",
        cmds=["python", "/app/batch_inference.py"], 
        env_vars=POD_ENV_VARS,
        get_logs=True,
        is_delete_operator_pod=True,
        container_resources={
            'requests': {'memory': '1Gi', 'cpu': '500m'},
            'limits': {'memory': '2Gi', 'cpu': '1000m'},
        }
    )

    inference_task # type: ignore