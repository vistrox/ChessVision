"""Export a trained YOLOv8 .pt model to ONNX and verify the exported graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def export_to_onnx(pt_path: Path, imgsz: int = 640, opset: int = 12) -> Path:
    if not pt_path.exists():
        raise FileNotFoundError(f"PyTorch weights not found: {pt_path}")

    model = YOLO(str(pt_path))
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=True)
    onnx_path = Path(exported)

    # Smoke-test the exported ONNX graph with a dummy input tensor
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = session.run(None, {input_meta.name: dummy})

    print(f"Exported & verified ONNX model: {onnx_path}")
    print(f"  Input:  {input_meta.name} {input_meta.shape}")
    print(f"  Output: {session.get_outputs()[0].name} {outputs[0].shape}")
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8 .pt to verified .onnx")
    parser.add_argument("--weights", required=True, help="Path to trained best.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    args = parser.parse_args()
    export_to_onnx(Path(args.weights), imgsz=args.imgsz, opset=args.opset)


if __name__ == "__main__":
    main()
