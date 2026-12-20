"""CLI script for running ChessVision inference on images, webcam, or latency benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

# Allow running directly via `python scripts/infer.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chessvision.config import DetectorConfig
from chessvision.detector import ChessDetector, draw_detections


def run_benchmark(detector: ChessDetector, image: np.ndarray, runs: int = 30) -> None:
    """Measure warm-up + steady-state inference latency (ms/frame and FPS)."""
    # Warm-up passes
    for _ in range(3):
        detector.predict(image)

    times: List[float] = []
    for _ in range(runs):
        res = detector.predict(image)
        times.append(res.inference_ms)

    avg_ms = float(np.mean(times))
    p95_ms = float(np.percentile(times, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(f"Backend: {detector.backend}")
    print(f"Runs:    {runs} (after 3 warm-up passes)")
    print(f"Mean:    {avg_ms:.2f} ms/frame ({fps:.1f} FPS)")
    print(f"P95:     {p95_ms:.2f} ms/frame")


def run_webcam(detector: ChessDetector, camera_index: int = 0) -> None:
    """Run real-time chess piece detection from a webcam stream (press 'q' to quit)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    print("Press 'q' to quit webcam inference.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = detector.predict(frame)
            annotated = draw_detections(frame, res.detections)
            cv2.putText(
                annotated,
                f"{res.inference_ms:.1f} ms ({1000.0 / max(res.inference_ms, 0.1):.1f} FPS)",
                (10, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 180),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("ChessVision Live", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="ChessVision CLI Inference & Benchmark")
    parser.add_argument("--model", required=True, help="Path to .onnx or .pt model")
    parser.add_argument(
        "--source",
        default="0",
        help="Path to image file, or camera index (e.g., '0' for webcam)",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--save", help="Optional path to save annotated output image")
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Run N latency benchmark iterations on the input image",
    )
    args = parser.parse_args()

    config = DetectorConfig(conf_threshold=args.conf, iou_threshold=args.iou)
    detector = ChessDetector(args.model, config=config)

    if args.source.isdigit():
        run_webcam(detector, camera_index=int(args.source))
        return

    image = cv2.imread(args.source)
    if image is None:
        raise FileNotFoundError(f"Could not read image at '{args.source}'.")

    if args.benchmark > 0:
        run_benchmark(detector, image, runs=args.benchmark)
        return

    res = detector.predict(image)
    print(json.dumps(res.to_dict(), indent=2))

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = draw_detections(image, res.detections)
        cv2.imwrite(str(out_path), annotated)
        print(f"Saved annotated image to {out_path}")


if __name__ == "__main__":
    main()
