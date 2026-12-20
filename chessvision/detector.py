"""Unified ChessVision detector supporting ONNX Runtime (Edge) and PyTorch (Ultralytics)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import (
    CHESS_CLASSES,
    COLOR_BLACK_PIECE,
    COLOR_UNKNOWN_PIECE,
    COLOR_WHITE_PIECE,
    PIECE_VALUES,
    DetectorConfig,
)


@dataclass
class Detection:
    """Single detected chess piece with pixel bounding box [x1, y1, x2, y2]."""

    class_id: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2

    def to_dict(self) -> Dict[str, object]:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 2) for v in self.bbox],
        }


@dataclass
class PredictionResult:
    """Full prediction response including chess board material analysis."""

    detections: List[Detection]
    inference_ms: float
    backend: str
    image_width: int
    image_height: int
    board_summary: Dict[str, object]
    fallback_used: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "backend": self.backend,
            "fallback_used": self.fallback_used,
            "image_size": {"width": self.image_width, "height": self.image_height},
            "inference_ms": round(self.inference_ms, 2),
            "total_detections": len(self.detections),
            "board_summary": self.board_summary,
            "detections": [d.to_dict() for d in self.detections],
        }


def letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize image with unchanged aspect ratio using padding (standard YOLO preprocessing)."""
    orig_h, orig_w = image.shape[:2]
    scale = min(new_shape / orig_h, new_shape / orig_w)
    unpad_w, unpad_h = int(round(orig_w * scale)), int(round(orig_h * scale))

    pad_w = (new_shape - unpad_w) / 2.0
    pad_h = (new_shape - unpad_h) / 2.0

    resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_w, pad_h)


def postprocess_yolov8_output(
    raw_output: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    class_names: Sequence[str],
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    max_detections: int = 40,
) -> List[Detection]:
    """Decode raw YOLOv8 ONNX output tensor of shape (1, 4 + num_classes, num_anchors)."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D squeezed output, got shape {preds.shape}")

    # YOLOv8 ONNX exports (1, 4 + C, N) -> transpose to (N, 4 + C)
    if preds.shape[0] == 4 + len(class_names) or (
        preds.shape[1] != 4 + len(class_names) and preds.shape[0] < preds.shape[1]
    ):
        preds = preds.T

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(preds)), class_ids]

    keep = confidences >= conf_threshold
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep]

    # Convert center (cx, cy, w, h) -> top-left (x, y, w, h) for cv2.dnn.NMSBoxes
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape

    x1 = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / scale, 0, orig_w)
    y1 = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / scale, 0, orig_h)
    x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_w) / scale, 0, orig_w)
    y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_h) / scale, 0, orig_h)

    nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(
        bboxes=nms_boxes,
        scores=confidences.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=iou_threshold,
    )

    if len(indices) == 0:
        return []

    flat_indices = np.array(indices).reshape(-1).tolist()
    detections: List[Detection] = []
    for idx in flat_indices[:max_detections]:
        cid = int(class_ids[idx])
        label = class_names[cid] if cid < len(class_names) else f"class_{cid}"
        detections.append(
            Detection(
                class_id=cid,
                label=label,
                confidence=float(confidences[idx]),
                bbox=(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def summarize_board(detections: Sequence[Detection]) -> Dict[str, object]:
    """Compute chess piece counts and material balance from detected pieces."""
    counts: Dict[str, int] = {}
    white_material = 0
    black_material = 0

    for det in detections:
        label = det.label.lower()
        counts[label] = counts.get(label, 0) + 1

        if "-" in label:
            side, piece = label.split("-", 1)
            value = PIECE_VALUES.get(piece, 0)
            if side == "white":
                white_material += value
            elif side == "black":
                black_material += value

    diff = white_material - black_material
    if diff > 0:
        advantage = f"White +{diff}"
    elif diff < 0:
        advantage = f"Black +{abs(diff)}"
    else:
        advantage = "Equal"

    return {
        "counts": counts,
        "white_material": white_material,
        "black_material": black_material,
        "material_advantage": advantage,
    }


def draw_detections(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Render bounding boxes, labels, and a material summary banner onto a copy of image."""
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        label_lower = det.label.lower()
        if label_lower.startswith("white"):
            color = COLOR_WHITE_PIECE
        elif label_lower.startswith("black"):
            color = COLOR_BLACK_PIECE
        else:
            color = COLOR_UNKNOWN_PIECE

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        caption = f"{det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 6, th + 6)
        cv2.rectangle(
            annotated, (x1, label_y - th - 6), (x1 + tw + 6, label_y + 2), color, -1
        )
        cv2.putText(
            annotated,
            caption,
            (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    summary = summarize_board(detections)
    banner = (
        f"Pieces: {len(detections)} | "
        f"W: {summary['white_material']}  B: {summary['black_material']} | "
        f"{summary['material_advantage']}"
    )
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 32), (27, 42, 74), -1)
    cv2.putText(
        annotated,
        banner,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


class ChessDetector:
    """Inference wrapper supporting both `.onnx` (ONNX Runtime) and `.pt` (Ultralytics)."""

    def __init__(
        self,
        model_path: str | Path,
        config: Optional[DetectorConfig] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config = config or DetectorConfig()
        self.class_names: List[str] = list(class_names or CHESS_CLASSES)
        self.backend: str = ""
        self._ort_session = None
        self._ort_input_name: str = ""
        self._yolo_model = None

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self._load_onnx()
        elif suffix == ".pt":
            self._load_ultralytics()
        else:
            raise ValueError(
                f"Unsupported model extension '{suffix}'. Expected '.onnx' or '.pt'."
            )

    def _load_onnx(self) -> None:
        import ast
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        elif "CoreMLExecutionProvider" in available:
            providers.insert(0, "CoreMLExecutionProvider")

        self._ort_session = ort.InferenceSession(
            str(self.model_path), providers=providers
        )
        self._ort_input_name = self._ort_session.get_inputs()[0].name

        # Auto-load class names embedded by Ultralytics in ONNX metadata so any dataset works
        meta = self._ort_session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            try:
                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict):
                    self.class_names = [parsed[i] for i in sorted(parsed.keys())]
            except (ValueError, SyntaxError):
                pass

        self.backend = f"onnxruntime ({self._ort_session.get_providers()[0]})"

    def _load_ultralytics(self) -> None:
        from ultralytics import YOLO

        self._yolo_model = YOLO(str(self.model_path))
        if isinstance(self._yolo_model.names, dict):
            self.class_names = [
                self._yolo_model.names[i] for i in sorted(self._yolo_model.names.keys())
            ]
        self.backend = "ultralytics-pytorch"

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> PredictionResult:
        """Run object detection on a BGR OpenCV image."""
        conf = conf_threshold if conf_threshold is not None else self.config.conf_threshold
        iou = iou_threshold if iou_threshold is not None else self.config.iou_threshold
        orig_h, orig_w = image_bgr.shape[:2]

        start = time.perf_counter()
        if self._ort_session is not None:
            detections = self._predict_onnx(image_bgr, conf, iou)
        else:
            detections = self._predict_ultralytics(image_bgr, conf, iou)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return PredictionResult(
            detections=detections,
            inference_ms=elapsed_ms,
            backend=self.backend,
            image_width=orig_w,
            image_height=orig_h,
            board_summary=summarize_board(detections),
        )

    def _predict_onnx(
        self, image_bgr: np.ndarray, conf: float, iou: float
    ) -> List[Detection]:
        padded, scale, pad = letterbox(image_bgr, new_shape=self.config.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]  # NCHW

        outputs = self._ort_session.run(None, {self._ort_input_name: blob})
        return postprocess_yolov8_output(
            raw_output=outputs[0],
            orig_shape=image_bgr.shape[:2],
            scale=scale,
            pad=pad,
            class_names=self.class_names,
            conf_threshold=conf,
            iou_threshold=iou,
            max_detections=self.config.max_detections,
        )

    def _predict_ultralytics(
        self, image_bgr: np.ndarray, conf: float, iou: float
    ) -> List[Detection]:
        results = self._yolo_model.predict(
            source=image_bgr,
            imgsz=self.config.imgsz,
            conf=conf,
            iou=iou,
            max_det=self.config.max_detections,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            cid = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            label = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            detections.append(
                Detection(
                    class_id=cid,
                    label=label,
                    confidence=score,
                    bbox=(x1, y1, x2, y2),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


class FallbackChessDetector:
    """Runs primary 12-class detector first and falls back to multi-angle localizer on low counts."""

    def __init__(
        self,
        primary: ChessDetector,
        fallback: ChessDetector,
        min_primary_detections: int = 6,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.min_primary_detections = min_primary_detections
        self.backend = f"{primary.backend} + fallback({fallback.backend})"

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> PredictionResult:
        primary_res = self.primary.predict(
            image_bgr, conf_threshold=conf_threshold, iou_threshold=iou_threshold
        )
        if len(primary_res.detections) >= self.min_primary_detections:
            return primary_res

        fallback_res = self.fallback.predict(
            image_bgr, conf_threshold=conf_threshold, iou_threshold=iou_threshold
        )
        if len(fallback_res.detections) > len(primary_res.detections):
            return PredictionResult(
                detections=fallback_res.detections,
                inference_ms=primary_res.inference_ms + fallback_res.inference_ms,
                backend=f"{fallback_res.backend} [fallback from v1]",
                image_width=fallback_res.image_width,
                image_height=fallback_res.image_height,
                board_summary=fallback_res.board_summary,
                fallback_used=True,
            )
        return primary_res
