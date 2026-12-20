"""Configuration and domain constants for ChessVision object detection."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Standard 12 chess piece classes (matching Roboflow Chess Pieces dataset order)
CHESS_CLASSES: List[str] = [
    "bishop",          # generic fallback if 13-class Roboflow export includes parent class
    "black-bishop",
    "black-king",
    "black-knight",
    "black-pawn",
    "black-queen",
    "black-rook",
    "white-bishop",
    "white-king",
    "white-knight",
    "white-pawn",
    "white-queen",
    "white-rook",
]

# Standard chess material values (King = 0 as it is never captured)
PIECE_VALUES: Dict[str, int] = {
    "pawn": 1,
    "knight": 3,
    "bishop": 3,
    "rook": 5,
    "queen": 9,
    "king": 0,
}

# BGR colors for OpenCV bounding-box annotations
COLOR_WHITE_PIECE: Tuple[int, int, int] = (235, 99, 37)   # Royal Blue (BGR)
COLOR_BLACK_PIECE: Tuple[int, int, int] = (74, 42, 27)    # Deep Navy (BGR)
COLOR_UNKNOWN_PIECE: Tuple[int, int, int] = (136, 148, 13)  # Teal (BGR)


@dataclass(frozen=True)
class DetectorConfig:
    """Inference hyperparameters for YOLOv8 PyTorch / ONNX Runtime."""

    imgsz: int = 640
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_detections: int = 40  # Max 32 pieces on a board + small buffer
