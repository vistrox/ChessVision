"""Unit tests for ChessVision preprocessing, postprocessing, FEN game recorder, and FastAPI."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import _recorder, app, set_detector
from chessvision.config import CHESS_CLASSES
from chessvision.detector import (
    Detection,
    FallbackChessDetector,
    PredictionResult,
    letterbox,
    postprocess_yolov8_output,
    summarize_board,
)
from chessvision.recorder import BoardRecorder, grid_to_fen, map_detections_to_grid


class DummyDetector:
    """Deterministic stub detector so API endpoints can be tested without model weights."""

    backend = "mock-onnxruntime"

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> PredictionResult:
        h, w = image_bgr.shape[:2]
        # Place a white pawn on e2 and a black king on e8
        detections = [
            Detection(
                class_id=10,
                label="white-pawn",
                confidence=0.92,
                bbox=(w * 0.52, h * 0.78, w * 0.58, h * 0.86),
            ),
            Detection(
                class_id=2,
                label="black-king",
                confidence=0.96,
                bbox=(w * 0.52, h * 0.02, w * 0.58, h * 0.11),
            ),
        ]
        return PredictionResult(
            detections=detections,
            inference_ms=12.5,
            backend=self.backend,
            image_width=w,
            image_height=h,
            board_summary=summarize_board(detections),
        )


def test_letterbox_preserves_square_output() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, scale, (pad_w, pad_h) = letterbox(img, new_shape=640)
    assert padded.shape == (640, 640, 3)
    assert scale == 1.0
    assert pad_w == 0.0
    assert pad_h == 80.0


def test_postprocess_yolov8_decodes_and_filters_nms() -> None:
    num_classes = len(CHESS_CLASSES)
    raw = np.zeros((1, 4 + num_classes, 2), dtype=np.float32)

    # Anchor 0: white-queen (index 11) with high confidence
    raw[0, 0:4, 0] = [320, 320, 60, 80]
    raw[0, 4 + 11, 0] = 0.91

    # Anchor 1: overlapping duplicate with lower confidence -> should be suppressed by NMS
    raw[0, 0:4, 1] = [322, 319, 60, 80]
    raw[0, 4 + 11, 1] = 0.60

    dets = postprocess_yolov8_output(
        raw_output=raw,
        orig_shape=(640, 640),
        scale=1.0,
        pad=(0.0, 0.0),
        class_names=CHESS_CLASSES,
        conf_threshold=0.35,
        iou_threshold=0.45,
    )
    assert len(dets) == 1
    assert dets[0].label == "white-queen"
    assert dets[0].confidence > 0.90


def test_summarize_board_material_balance() -> None:
    dets = [
        Detection(11, "white-queen", 0.95, (0, 0, 10, 10)),  # 9
        Detection(10, "white-pawn", 0.90, (0, 0, 10, 10)),   # 1
        Detection(6, "black-rook", 0.91, (0, 0, 10, 10)),    # 5
    ]
    summary = summarize_board(dets)
    assert summary["white_material"] == 10
    assert summary["black_material"] == 5
    assert summary["material_advantage"] == "White +5"


def test_board_recorder_generates_fen_and_infers_move() -> None:
    recorder = BoardRecorder()
    # Snapshot 0: White pawn on e2 (col 4 -> x~450, rank 2 -> row 6 -> y~650 on 800x800)
    snap0 = recorder.record(
        [Detection(10, "white-pawn", 0.95, (420, 610, 480, 690))],
        image_width=800,
        image_height=800,
    )
    assert snap0.fen_placement == "8/8/8/8/8/8/4P3/8"
    assert snap0.inferred_move is None

    # Snapshot 1: White pawn moves e2 -> e4 (col 4 -> x~450, rank 4 -> row 4 -> y~450)
    snap1 = recorder.record(
        [Detection(10, "white-pawn", 0.95, (420, 410, 480, 490))],
        image_width=800,
        image_height=800,
    )
    assert snap1.fen_placement == "8/8/8/8/4P3/8/8/8"
    assert snap1.inferred_move == "e2e4"


def test_fastapi_endpoints() -> None:
    set_detector(DummyDetector())  # type: ignore[arg-type]
    _recorder.reset()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    dummy_img = np.full((320, 320, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy_img)
    assert ok

    resp = client.post(
        "/predict", files={"file": ("board.jpg", buf.tobytes(), "image/jpeg")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_detections"] == 2
    assert body["board_summary"]["material_advantage"] == "White +1"

    img_resp = client.post(
        "/predict/image", files={"file": ("board.jpg", buf.tobytes(), "image/jpeg")}
    )
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/jpeg"

    rec_resp = client.post(
        "/record/snapshot", files={"file": ("board.jpg", buf.tobytes(), "image/jpeg")}
    )
    assert rec_resp.status_code == 200
    assert rec_resp.json()["fen_placement"] == "4k3/8/8/8/8/8/4P3/8"

    sess_resp = client.get("/record/session")
    assert sess_resp.status_code == 200
    assert sess_resp.json()["total_snapshots"] == 1


def test_fallback_detector_triggers_only_on_low_primary_counts() -> None:
    class StubModel:
        def __init__(self, label: str, count: int) -> None:
            self.backend = f"stub-{label}"
            self.label = label
            self.count = count
            self.calls = 0

        def predict(self, image_bgr: np.ndarray, conf_threshold=None, iou_threshold=None):
            self.calls += 1
            dets = [
                Detection(0, self.label, 0.85, (10, 10, 50, 50))
                for _ in range(self.count)
            ]
            return PredictionResult(
                detections=dets,
                inference_ms=10.0,
                backend=self.backend,
                image_width=image_bgr.shape[1],
                image_height=image_bgr.shape[0],
                board_summary=summarize_board(dets),
            )

    img = np.zeros((200, 200, 3), dtype=np.uint8)

    # Case 1: Primary finds only 2 pieces (< 6) -> automatically falls back to v2 (15 pieces)
    v1_low = StubModel("white-pawn", 2)
    v2_high = StubModel("chess_piece", 15)
    wrapper = FallbackChessDetector(v1_low, v2_high, min_primary_detections=6)  # type: ignore[arg-type]
    res = wrapper.predict(img)
    assert res.fallback_used is True
    assert len(res.detections) == 15
    assert v2_high.calls == 1

    # Case 2: Primary finds 12 pieces (>= 6) -> keeps v1 12-class output, skips v2 completely
    v1_good = StubModel("white-pawn", 12)
    v2_unused = StubModel("chess_piece", 15)
    wrapper_fast = FallbackChessDetector(v1_good, v2_unused, min_primary_detections=6)  # type: ignore[arg-type]
    res_fast = wrapper_fast.predict(img)
    assert res_fast.fallback_used is False
    assert len(res_fast.detections) == 12
    assert v2_unused.calls == 0
