"""Over-the-board chess game recorder: maps piece detections to 8x8 squares, FEN, and move diffs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from .detector import Detection, summarize_board

FILES = "abcdefgh"

# Map Roboflow/ChessVision labels to standard FEN piece symbols
LABEL_TO_FEN: Dict[str, str] = {
    "white-pawn": "P",
    "white-knight": "N",
    "white-bishop": "B",
    "white-rook": "R",
    "white-queen": "Q",
    "white-king": "K",
    "black-pawn": "p",
    "black-knight": "n",
    "black-bishop": "b",
    "black-rook": "r",
    "black-queen": "q",
    "black-king": "k",
}


@dataclass
class SquareOccupancy:
    square: str  # e.g., "e4"
    fen_symbol: str  # e.g., "P"
    label: str
    confidence: float


@dataclass
class BoardSnapshot:
    ply: int
    timestamp_utc: str
    fen_placement: str
    material_advantage: str
    white_material: int
    black_material: int
    changed_squares: List[str]
    inferred_move: Optional[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "ply": self.ply,
            "timestamp_utc": self.timestamp_utc,
            "fen_placement": self.fen_placement,
            "white_material": self.white_material,
            "black_material": self.black_material,
            "material_advantage": self.material_advantage,
            "changed_squares": self.changed_squares,
            "inferred_move": self.inferred_move,
        }


def map_detections_to_grid(
    detections: Sequence[Detection],
    image_width: int,
    image_height: int,
) -> Dict[str, SquareOccupancy]:
    """Map detected pieces onto an 8x8 chessboard (a1..h8) using bottom-center anchors.

    Using the bottom-center of each bounding box (cx, y2) anchors a 3D standing chess
    piece to the square its base rests on rather than where its tall head leans.
    Assumes top-down / board-cropped image with White on ranks 1-2 (bottom) and Black on 7-8 (top).
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive")

    grid: Dict[str, SquareOccupancy] = {}
    for det in detections:
        fen_sym = LABEL_TO_FEN.get(det.label.lower())
        if fen_sym is None:
            continue

        x1, y1, x2, y2 = det.bbox
        cx = (x1 + x2) / 2.0
        # Slight upward offset (10% of box height) from bottom edge hits the piece base center
        base_y = y2 - 0.10 * max(y2 - y1, 0.0)

        col = min(max(int((cx / image_width) * 8), 0), 7)
        row = min(max(int((base_y / image_height) * 8), 0), 7)
        rank = 8 - row  # row 0 = rank 8 (top), row 7 = rank 1 (bottom)
        square = f"{FILES[col]}{rank}"

        existing = grid.get(square)
        if existing is None or det.confidence > existing.confidence:
            grid[square] = SquareOccupancy(
                square=square,
                fen_symbol=fen_sym,
                label=det.label,
                confidence=det.confidence,
            )
    return grid


def grid_to_fen(grid: Dict[str, SquareOccupancy]) -> str:
    """Convert an 8x8 square occupancy map into a standard FEN piece-placement string."""
    ranks: List[str] = []
    for rank in range(8, 0, -1):
        empty = 0
        row_parts: List[str] = []
        for file_char in FILES:
            occ = grid.get(f"{file_char}{rank}")
            if occ is None:
                empty += 1
            else:
                if empty > 0:
                    row_parts.append(str(empty))
                    empty = 0
                row_parts.append(occ.fen_symbol)
        if empty > 0:
            row_parts.append(str(empty))
        ranks.append("".join(row_parts))
    return "/".join(ranks)


def infer_move(
    prev_grid: Dict[str, SquareOccupancy],
    curr_grid: Dict[str, SquareOccupancy],
) -> Tuple[List[str], Optional[str]]:
    """Compare two consecutive board states and infer a simple UCI-style move (e.g., e2e4)."""
    all_squares = sorted(set(prev_grid.keys()) | set(curr_grid.keys()))
    changed: List[str] = []
    vacated: List[str] = []
    occupied_new: List[str] = []

    for sq in all_squares:
        prev_sym = prev_grid[sq].fen_symbol if sq in prev_grid else None
        curr_sym = curr_grid[sq].fen_symbol if sq in curr_grid else None
        if prev_sym != curr_sym:
            changed.append(sq)
            if prev_sym is not None and curr_sym is None:
                vacated.append(sq)
            elif curr_sym is not None:
                occupied_new.append(sq)

    if len(vacated) == 1 and len(occupied_new) == 1:
        return changed, f"{vacated[0]}{occupied_new[0]}"
    return changed, None


@dataclass
class BoardRecorder:
    """Stateful session recorder that logs FEN snapshots and inferred moves over time."""

    snapshots: List[BoardSnapshot] = field(default_factory=list)
    _last_grid: Optional[Dict[str, SquareOccupancy]] = field(default=None, repr=False)

    def reset(self) -> None:
        self.snapshots.clear()
        self._last_grid = None

    def record(
        self,
        detections: Sequence[Detection],
        image_width: int,
        image_height: int,
    ) -> BoardSnapshot:
        grid = map_detections_to_grid(detections, image_width, image_height)
        fen = grid_to_fen(grid)
        summary = summarize_board(detections)

        if self._last_grid is None:
            changed: List[str] = []
            move: Optional[str] = None
        else:
            changed, move = infer_move(self._last_grid, grid)

        snapshot = BoardSnapshot(
            ply=len(self.snapshots),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            fen_placement=fen,
            white_material=int(summary["white_material"]),
            black_material=int(summary["black_material"]),
            material_advantage=str(summary["material_advantage"]),
            changed_squares=changed,
            inferred_move=move,
        )
        self.snapshots.append(snapshot)
        self._last_grid = grid
        return snapshot
