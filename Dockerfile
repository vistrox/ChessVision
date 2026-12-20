FROM python:3.11-slim

WORKDIR /app

# OpenCV headless system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-edge.txt .
RUN pip install --no-cache-dir -r requirements-edge.txt

COPY chessvision ./chessvision
COPY api ./api
COPY models ./models

ENV CHESSVISION_MODEL=models/chessvision_yolov8n.onnx

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
