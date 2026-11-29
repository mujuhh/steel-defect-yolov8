"""Run detection on images and save the visualised results.

Example:
    python tools/predict.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt --source data/samples
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import steeldet  # noqa: F401
from steeldet.utils import ROOT
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default=str(ROOT / "data/samples"), help="image, folder, video or glob")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=str(ROOT / "runs/predict"),
        name=args.name or Path(args.weights).stem,
        exist_ok=True,
    )
    for r in results:
        names = [r.names[int(c)] for c in r.boxes.cls]
        print(f"{Path(r.path).name}: {len(names)} defects {names}")


if __name__ == "__main__":
    main()
