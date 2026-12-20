"""FastAPI Model API for ChessVision chess piece object detection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from chessvision.config import DetectorConfig
from chessvision.detector import ChessDetector, FallbackChessDetector, draw_detections
from chessvision.recorder import BoardRecorder

DEFAULT_MODEL_PATH = os.getenv("CHESSVISION_MODEL", "models/chessvision_yolov8n.onnx")
DEFAULT_FALLBACK_MODEL_PATH = os.getenv(
    "CHESSVISION_FALLBACK_MODEL", "models/chessvision_yolov8s.onnx"
)
FALLBACK_MIN_DETECTIONS = int(os.getenv("CHESSVISION_FALLBACK_MIN_DET", "6"))

app = FastAPI(
    title="ChessVision Object Detection & Game Recorder API",
    description=(
        "YOLOv8 + ONNX Runtime Model API for detecting 12 chess piece classes, "
        "tracking material balance, and recording over-the-board games as FEN snapshots."
    ),
    version="1.0.0",
)

_detector: Optional[ChessDetector] = None
_recorder = BoardRecorder()


class DetectionOut(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2] in pixels")


class BoardSummaryOut(BaseModel):
    counts: Dict[str, int]
    white_material: int
    black_material: int
    material_advantage: str


class PredictResponse(BaseModel):
    backend: str
    fallback_used: bool = False
    image_size: Dict[str, int]
    inference_ms: float
    total_detections: int
    board_summary: BoardSummaryOut
    detections: List[DetectionOut]


def set_detector(detector: Optional[object]) -> None:
    """Inject a detector instance (used for startup loading and unit tests)."""
    global _detector
    _detector = detector  # type: ignore[assignment]


def get_detector() -> object:
    """Lazy-load the primary 12-class model and attach multi-angle v2 fallback if present."""
    global _detector
    if _detector is None:
        model_file = Path(DEFAULT_MODEL_PATH)
        if not model_file.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model file not found at '{model_file}'. "
                    "Train/export a model using notebooks/train_chessvision_colab.ipynb "
                    "or set CHESSVISION_MODEL to a valid .onnx or .pt path."
                ),
            )
        primary = ChessDetector(model_file, config=DetectorConfig())
        fallback_file = Path(DEFAULT_FALLBACK_MODEL_PATH)
        if fallback_file.exists() and fallback_file.resolve() != model_file.resolve():
            fallback = ChessDetector(fallback_file, config=DetectorConfig())
            _detector = FallbackChessDetector(
                primary=primary,
                fallback=fallback,
                min_primary_detections=FALLBACK_MIN_DETECTIONS,
            )  # type: ignore[assignment]
        else:
            _detector = primary
    return _detector


def _decode_upload(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")
    return image


@app.get("/health")
def health() -> Dict[str, object]:
    """Liveness and model readiness endpoint."""
    model_path = Path(DEFAULT_MODEL_PATH)
    loaded = _detector is not None
    return {
        "status": "ok",
        "model_loaded": loaded,
        "backend": _detector.backend if loaded else None,
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="Chessboard image (JPEG/PNG)"),
    conf: float = Query(0.35, ge=0.05, le=0.95, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.1, le=0.95, description="NMS IoU threshold"),
) -> Dict[str, object]:
    """Run object detection and return JSON bounding boxes + material balance."""
    detector = get_detector()
    image = _decode_upload(await file.read())
    result = detector.predict(image, conf_threshold=conf, iou_threshold=iou)
    return result.to_dict()


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(..., description="Chessboard image (JPEG/PNG)"),
    conf: float = Query(0.35, ge=0.05, le=0.95, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.1, le=0.95, description="NMS IoU threshold"),
) -> Response:
    """Run object detection and return the OpenCV-annotated JPEG image."""
    detector = get_detector()
    image = _decode_upload(await file.read())
    result = detector.predict(image, conf_threshold=conf, iou_threshold=iou)
    annotated = draw_detections(image, result.detections)

    ok, encoded = cv2.imencode(".jpg", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.post("/record/snapshot")
async def record_snapshot(
    file: UploadFile = File(..., description="Board-cropped chessboard image (JPEG/PNG)"),
    conf: float = Query(0.35, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.1, le=0.95),
) -> Dict[str, object]:
    """Detect pieces, map onto 8x8 grid, record FEN snapshot, and infer move from last state."""
    detector = get_detector()
    image = _decode_upload(await file.read())
    result = detector.predict(image, conf_threshold=conf, iou_threshold=iou)
    snapshot = _recorder.record(result.detections, result.image_width, result.image_height)
    return snapshot.to_dict()


@app.get("/record/session")
def get_record_session() -> Dict[str, object]:
    """Return all recorded FEN snapshots and inferred moves for the current game."""
    return {
        "total_snapshots": len(_recorder.snapshots),
        "moves": [s.inferred_move for s in _recorder.snapshots if s.inferred_move],
        "snapshots": [s.to_dict() for s in _recorder.snapshots],
    }


@app.post("/record/reset")
def reset_record_session() -> Dict[str, str]:
    """Clear the current game recording session."""
    _recorder.reset()
    return {"status": "reset"}
