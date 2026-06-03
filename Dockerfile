FROM python:3.9.7-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HF_HUB_OFFLINE=1

WORKDIR /app

# 1. Copy just requirements first and install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Copy EVERYTHING else recursively from your host folder to /app
COPY . .

CMD ["python", "full_evaluation.py"]