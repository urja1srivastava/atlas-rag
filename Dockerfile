# Optional container image for the API + UI. Ollama runs as a separate service (see docker-compose.yml).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 ATLAS_STORAGE=/data

# CPU-only torch keeps the image small; sentence-transformers then reuses it.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000 8501
CMD ["python", "scripts/run_all.py"]
