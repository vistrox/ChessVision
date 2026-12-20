"""ChessVision package: YOLOv8 + ONNX Runtime chess piece detection & game recorder."""

from .config import CHESS_CLASSES, PIECE_VALUES, DetectorConfig
from .detector import (
    ChessDetector,
    Detection,
    FallbackChessDetector,
    PredictionResult,
    summarize_board,
)
from .recorder import BoardRecorder, BoardSnapshot, grid_to_fen, map_detections_to_grid

__all__ = [
    "CHESS_CLASSES",
    "PIECE_VALUES",
    "DetectorConfig",
    "ChessDetector",
    "FallbackChessDetector",
    "Detection",
    "PredictionResult",
    "summarize_board",
    "BoardRecorder",
    "BoardSnapshot",
    "grid_to_fen",
    "map_detections_to_grid",
]
