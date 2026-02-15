from airflow import DAG
from airflow.providers.cncf.kubernetes.operators.kubernetes_pod import KubernetesPodOperator # type: ignore
from airflow.operators.trigger_dagrun import TriggerDagRunOperator # type: ignore
from datetime import datetime
import os

# --- CONFIGURATION ---
TRAINING_IMAGE = "mhrizvi28/ad-training:latest" 
MLFLOW_URI = "http://mlflow-service:5000" 

# Common Environment Variables
POD_ENV_VARS = {
    "MLFLOW_TRACKING_URI": MLFLOW_URI,
    "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
    "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
    "AWS_DEFAULT_REGION": "us-east-1",
    "S3_BUCKET": "mlops-adgen-features-mhrizvi"
}

with DAG(
    dag_id="retrain_gpt2_model",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["k8s", "mlops"],
) as dag:

    # TASK 1: Training Pod
    # (This now handles training, logging to S3, AND conditional promotion)
    train_task = KubernetesPodOperator(
        task_id="train_gpt2_pod",
        name="gpt2-training-job",
        namespace="default",
        image=TRAINING_IMAGE,
        image_pull_policy="Always",
        cmds=["python", "/app/train_gpt2_model.py"],
        env_vars=POD_ENV_VARS,
        get_logs=True,
        is_delete_operator_pod=True,
        container_resources={
            'requests': {'memory': '2Gi', 'cpu': '500m'},
            'limits': {'memory': '4Gi', 'cpu': '1000m'},
        }
    )

    # TASK 2: Trigger Batch Inference (Immediately after successful training)
    trigger_inference = TriggerDagRunOperator(
        task_id="trigger_inference",
        trigger_dag_id="batch_inference_dag"
    )

    # Simplified Workflow
    train_task >> trigger_inference # type: ignore