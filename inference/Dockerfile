FROM python:3.10-slim

WORKDIR /app

# 1. Install Torch CPU (Optimized)
RUN pip install --no-cache-dir torch==2.1.1 --index-url https://download.pytorch.org/whl/cpu

# 2. THE FIX: Create a symbolic link so the old Airflow paths work here
# This maps /opt/airflow/mlruns to our local /mlruns folder
RUN mkdir -p /opt/airflow && ln -s /mlruns /opt/airflow/mlruns

# 3. Install remaining libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy code
COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]