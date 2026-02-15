# Change from 2.7.1 (which uses Python 3.8) to 2.7.1-python3.10
FROM apache/airflow:2.7.1-python3.10

USER root
RUN apt-get update && apt-get install -y git wget curl build-essential

USER airflow
COPY requirements.txt /tmp/requirements.txt

# This will now work because Python is 3.10+
RUN pip install --no-cache-dir mlflow==2.10.0
RUN pip install --no-cache-dir -r /tmp/requirements.txt