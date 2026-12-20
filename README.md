# ChessVision — Over-the-Board Chess Piece Detector & Game Recorder

An end-to-end **Computer Vision & Edge AI** project that detects 12 chess piece classes on a physical chessboard using **YOLOv8 + ONNX Runtime + OpenCV**, computes real-time **material balance**, maps pieces onto an **8×8 FEN board state**, and serves predictions through a containerized **FastAPI Model API**.

> **Why I built this:** As Co-Head of the KKU Faculty Chess Club, casual over-the-board games and club tournaments rarely have access to \$500+ DGT electronic chessboards. **ChessVision** explores an affordable edge-camera alternative that detects pieces locally and logs FEN board snapshots and moves automatically.

---

## Architecture

```text
Camera / Board Photo
        │
        ▼
  OpenCV Letterbox (640×640)
        │
        ▼
  YOLOv8n Inference ──► ONNX Runtime (Edge CPU / Jetson / Pi) or PyTorch (.pt)
        │
        ▼
  Vectorized Decode + NMS (cv2.dnn.NMSBoxes)
        │
        ├──► Annotated Frame + Material Balance Banner (OpenCV)
        ├──► 8×8 Bottom-Center Grid Mapper → FEN + Inferred Move (e.g., e2e4)
        └──► FastAPI Model API (/predict, /predict/image, /record/snapshot)
```

---

## Key Features

- **Dual Inference Backends:** Supports both **ONNX Runtime** (lightweight edge deployment with zero PyTorch dependency) and **Ultralytics PyTorch (`.pt`)**.
- **Over-the-Board Game Recorder (`chessvision/recorder.py`):** Maps each piece’s bottom-center bounding-box anchor onto `a1–h8`, exports **FEN piece placement**, tracks **White vs. Black material balance**, and infers moves across snapshots.
- **FastAPI Model API (`api/main.py`):**
  - `GET /health` — liveness & loaded backend status
  - `POST /predict` — returns JSON bounding boxes, confidences, counts, material balance, and inference latency (`ms`)
  - `POST /predict/image` — returns an OpenCV-annotated JPEG
  - `POST /record/snapshot` & `GET /record/session` — records a sequence of board states (FEN + inferred moves)
- **Colab GPU Training Pipeline (`notebooks/train_chessvision_colab.ipynb`):** Fine-tunes YOLOv8n on the public **Roboflow Chess Pieces** dataset (12 classes), logs **mAP@50, Precision, Recall, Confusion Matrix**, and exports simplified **ONNX**.
- **Edge-Ready Docker Container:** Uses `requirements-edge.txt` (`onnxruntime` + `opencv-python-headless` + `fastapi`) for a compact production image.

---

## Training & Evaluation Results (YOLOv8n, 50 Epochs, T4 GPU)

Trained on the Roboflow Chess Pieces dataset (202 train / 58 val images, 386 validation instances across 12 active piece classes) at `640×640`:

| Metric | Value |
|---|---|
| **mAP@50** | **99.2%** (`0.9924`) |
| **mAP@50-95** | **81.0%** (`0.8104`) |
| **Precision** | **96.7%** (`0.9671`) |
| **Recall** | **98.7%** (`0.9871`) |
| **Exported ONNX Size** | **12.2 MB** (`opset 12`, simplified via `onnxslim`, output `(1, 17, 8400)`) |
| **GPU Inference Speed (T4)** | **5.1–9.3 ms/image** |
| **Edge ONNX Runtime (Apple Silicon CoreML, no PyTorch)** | **72.4 ms/frame (13.8 FPS)** · P95 `90.8 ms` (30-run benchmark) |

### Validation Predictions
![Validation Predictions](docs/val_batch0_pred.jpg)

### Training Curves & Confusion Matrix
![Training Results](docs/results.svg)

![Normalized Confusion Matrix](docs/confusion_matrix_normalized.svg)

![Precision-Recall Curve](docs/BoxPR_curve.svg)

---

## Error Analysis: Domain Shift & v2 Iteration

Although **v1 (`YOLOv8n`)** achieved **99.2% mAP@50** on the held-out Roboflow validation split, testing the exported ONNX model on unseen real-world boards/angles revealed clear **single-setup domain shift**:
- **Root Cause:** All 202 training images in the baseline dataset (`chess-pieces-new`) came from a single green-and-white vinyl board, identical plastic Staunton pieces, and one fixed overhead angle/lighting setup.
- **v2 Fix (in progress in `notebooks/train_chessvision_colab.ipynb`):**
  1. Switch to a **multi-angle chess dataset** (`myroboflowprojects/chess-pieces-hq`) to add viewpoint and board diversity.
  2. Upgrade backbone from **`yolov8n` (3M)** → **`yolov8s` (11M)** for finer distinction between similar pieces (bishops/pawns/queens).
  3. Add stronger **domain-randomization augmentations** (`degrees=20`, `perspective=0.0005`, `hsv_h/s/v`, `scale=0.6`, `mixup=0.1`).
  4. Auto-load class names directly from ONNX model metadata in `chessvision/detector.py` so any trained dataset drops into the API cleanly.

---

## Project Structure

```text
ChessVision/
├── api/
│   └── main.py                         # FastAPI Model API & game recording endpoints
├── chessvision/
│   ├── config.py                       # 12 chess classes, material values, thresholds
│   ├── detector.py                     # Letterbox, ONNX/PyTorch inference, NMS, drawing
│   └── recorder.py                     # 8x8 square mapper, FEN generator, move diffing
├── scripts/
│   ├── infer.py                        # Image / live webcam CLI + FPS latency benchmark
│   └── export_onnx.py                  # Export .pt -> simplified .onnx + graph smoke test
├── notebooks/
│   └── train_chessvision_colab.ipynb   # Ready-to-run Colab T4 GPU training notebook
├── tests/
│   └── test_chessvision.py             # Pytest suite for CV math, FEN recorder, & API
├── models/                             # Drop trained chessvision_yolov8n.onnx here
├── Dockerfile                          # Lightweight ONNX Runtime Model API container
├── requirements.txt                    # Full dev + training dependencies
└── requirements-edge.txt               # Edge/Docker inference-only dependencies
```

---

## Quick Start

### 1. Train & Export Your Model (Free Colab T4 GPU, ~3–5 min)
1. Upload `notebooks/train_chessvision_colab.ipynb` to [Google Colab](https://colab.research.google.com/) and select **Runtime → T4 GPU**.
2. Run all cells to download the Roboflow Chess Pieces dataset, train **YOLOv8n**, evaluate `mAP@50` / Precision / Recall, and download `chessvision_yolov8n.onnx`.
3. Place `chessvision_yolov8n.onnx` inside `models/`.

### 2. Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-edge.txt

# Start the FastAPI Model API
uvicorn api.main:app --reload --port 8000
# Interactive Swagger docs: http://127.0.0.1:8000/docs

# Run CLI inference or latency benchmark on an image
python scripts/infer.py --model models/chessvision_yolov8n.onnx --source board.jpg --save out.jpg
python scripts/infer.py --model models/chessvision_yolov8n.onnx --source board.jpg --benchmark 30
```

### 3. Run with Docker
```bash
docker build -t chessvision-api .
docker run -p 8000:8000 chessvision-api
```

### 4. Run Unit Tests
```bash
pytest -v
```
