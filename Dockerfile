FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FACE_DATA_DIR=/app/data \
    FACE_MODELS_DIR=/app/models \
    FACE_MODEL_PACK=buffalo_l \
    FACE_DET_SIZE=640 \
    FACE_RECOGNITION_BACKBONE=arcface_r50 \
    PORT=8000

WORKDIR /app

# Runtime shared libs for OpenCV headless & ONNX Runtime OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY face_engine/ ./face_engine/
COPY scripts/ ./scripts/
COPY static/ ./static/
COPY app.py .

RUN mkdir -p /app/data /app/models /app/research/results

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
