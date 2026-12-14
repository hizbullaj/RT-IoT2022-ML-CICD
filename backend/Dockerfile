FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade pip --default-timeout=180 --retries=15 && pip install --resume-retries=50 --default-timeout=180 --retries=15 -r requirements.txt
COPY backend/app.py .
COPY backend/models ./models
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]