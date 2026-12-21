"""Export the models the server needs to ONNX, so it can run them on OpenCV
without PyTorch. Used by the Docker build; needs torch, torchvision, ultralytics.

    python tools/export_models.py [out_dir]
"""
import sys
from pathlib import Path

import torch
import torchvision.models as models
from ultralytics import YOLO

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)

# Detectors: YOLOv8n for the live camera (fast), YOLOv8s for uploaded videos (more accurate).
# dynamic=True: the server feeds rectangular inputs (e.g. 640x480), like Ultralytics does.
for name in ("yolov8n", "yolov8s"):
    onnx = YOLO(f"{name}.pt").export(format="onnx", imgsz=640, opset=12, dynamic=True, simplify=False)
    Path(onnx).replace(out / f"{name}.onnx")

# Appearance embedder: MobileNetV3-small without its classifier (576 features per object crop).
net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
net.classifier = torch.nn.Identity()
net.eval()
torch.onnx.export(
    net, torch.zeros(1, 3, 128, 128), str(out / "mobilenet_v3_small.onnx"), opset_version=17,
    input_names=["image"], output_names=["features"],
    dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}}, dynamo=False,
)
print("exported:", *sorted(p.name for p in out.glob("*.onnx")))
