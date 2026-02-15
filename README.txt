# 🚀 End-to-End MLOps Pipeline: Ad Creative Generator

This project implements a complete **MLOps pipeline** for fine-tuning a GPT-2 model to generate creative ad copy. It uses **Airflow** for orchestration, **Kubernetes** for scalable execution, **MLflow** for experiment tracking/model registry, and **S3** for artifact storage. The system also includes real-time observability using **Prometheus** and **Grafana**.

---

## 🏗️ Architecture

The system is designed as a hybrid architecture:
* **Local Management:** Airflow, Prometheus, and Grafana run via Docker Compose.
* **Compute Cluster:** Training, Batch Inference, and the Real-time API run as Pods inside a local Kubernetes cluster (Docker Desktop).
* **Storage:** AWS S3 is used for datasets, model artifacts, and batch output results.

![Architecture Diagram](https://via.placeholder.com/800x400.png?text=Place+Your+Generated+Architecture+Diagram+Here)

---

## 🛠️ Tech Stack

* **Model:** Hugging Face `distilgpt2` (PyTorch)
* **Orchestration:** Apache Airflow
* **Compute:** Kubernetes (K8s)
* **Tracking & Registry:** MLflow (Running in K8s)
* **Containerization:** Docker & Docker Hub
* **Storage:** AWS S3
* **API:** FastAPI
* **Monitoring:** Prometheus & Grafana

---

## 📂 Project Structure

```bash
├── airflow/
│   ├── dags/                  # Airflow DAGs (Training & Inference)
│   └── Dockerfile             # Custom Airflow image
├── k8s/                       # Kubernetes manifests
│   ├── deployment.yaml        # Inference API Deployment
│   ├── service.yaml           # Services for API & MLflow
│   └── mlflow.yaml            # MLflow Server Deployment
├── ml/                        # Machine Learning Source Code
│   ├── train_gpt2_model.py    # Training + Conditional Promotion Logic
│   └── batch_inference.py     # Batch Inference Logic
├── inference/                 # Real-time API Source Code
│   └── app/main.py            # FastAPI Application
├── Dockerfile.train           # Image for Training & Batch Jobs
├── Dockerfile.inference       # Image for Real-time API
├── docker-compose.yaml        # Local services (Airflow, Prometheus, Grafana)
├── prometheus.yaml            # Metrics configuration
└── requirements.txt           # Python dependencies


🚀 Setup & Deployment
1. Prerequisites
Docker Desktop (with Kubernetes enabled)

AWS Credentials (Access Key & Secret Key)

Python 3.10+

2. Environment Configuration
Create a .env file or export these variables:

Bash

export AWS_ACCESS_KEY_ID="your_key"
export AWS_SECRET_ACCESS_KEY="your_secret"
export AWS_DEFAULT_REGION="us-east-1"
export S3_BUCKET="mlops-adgen-features-mhrizvi"
3. Build & Push Docker Images
We use two images: one for heavy training jobs and one for the lightweight API.

Bash

# Build Training Image (CPU Optimized)
docker build -t mhrizvi28/ad-training:latest -f Dockerfile.train .
docker push mhrizvi28/ad-training:latest

# Build Inference API Image
docker build -t mhrizvi28/ad-inference:latest -f Dockerfile.inference .
docker push mhrizvi28/ad-inference:latest
4. Start Local Services (Airflow & Monitoring)
Bash

docker-compose up -d --build
Airflow: http://localhost:8080 (User/Pass: admin/admin)

Grafana: http://localhost:3000 (User/Pass: admin/admin)

Prometheus: http://localhost:9090

5. Deploy Kubernetes Components
Deploy MLflow and the Inference API to the cluster.

Bash

kubectl apply -f k8s/mlflow.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/deployment.yaml
🏃‍♂️ Usage
🧪 1. Training Pipeline (Airflow)
Trigger the retrain_gpt2_model DAG in Airflow.

What happens:

Launches a K8s Pod.

Downloads training data from S3.

Fine-tunes GPT-2.

Logs metrics to MLflow.

Conditional Promotion: If loss < 2.0, the model is automatically tagged as Production in the MLflow Registry.

🔮 2. Batch Inference (Airflow)
Trigger the batch_inference_dag DAG.

What happens:

Launches a K8s Pod.

Resolves the current Production model from MLflow.

Generates ads for a list of products.

Uploads results CSV to s3://.../inference_outputs/.

⚡ 3. Real-time Inference API
To access the API running in K8s, open a tunnel:

Bash

kubectl port-forward svc/ad-inference-service 8000:80
Then visit the Swagger UI: http://localhost:8000/docs

Sample Request:

JSON

{
  "prompt": "A futuristic coffee machine that brews in 3 seconds",
  "max_length": 50
}
📊 4. Observability
Ensure the port-forward is running (kubectl port-forward ...).

Open Grafana (http://localhost:3000).

Visualize inference_requests_total and inference_latency_seconds to track API performance.

🛡️ Troubleshooting
Common Issues:

"No such file or directory /mlflow/artifacts/...":

Cause: The model registry is pointing to a local file instead of S3.

Fix: In MLflow UI, archive the local version. Ensure the Production version has a source starting with s3://.

API cannot connect to MLflow:

Fix: Ensure mlflow-service is running in K8s (kubectl get svc).

Docker Push is slow:

Fix: Check .dockerignore to ensure mlops-env is excluded. Use CPU-only PyTorch in Dockerfiles.

👥 Contributors
M.H. Rizvi - MLOps Engineer