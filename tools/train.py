"""Train one model configuration.

Defaults reproduce the paper's setting: 150 epochs, batch 32, 640x640, trained from
scratch (no COCO-pretrained weights), seed 0, optimizer 'auto', early-stop patience 30.

Examples:
    # proposed model
    python tools/train.py --cfg configs/models/yolov8n-CCA-AIFI-CARAFE.yaml
    # baseline
    python tools/train.py --cfg configs/models/yolov8n.yaml
    # all 8 ablation runs
    bash scripts/run_ablation.sh
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import steeldet  # noqa: F401  (registers CCA / C2f_CCA / CARAFE with ultralytics)
from steeldet.utils import ROOT, resolve_data_yaml
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="model YAML in configs/models/")
    ap.add_argument("--data", default=str(ROOT / "configs/data/neu-det.yaml"))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="'0' for the first GPU, 'cpu' for CPU")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--pretrained", default="", help="optional .pt to transfer weights from, e.g. yolov8n.pt")
    ap.add_argument("--name", default="", help="run name (defaults to the YAML name)")
    args = ap.parse_args()

    model = YOLO(args.cfg)
    if args.pretrained:
        model.load(args.pretrained)  # transfers every layer whose name and shape match

    model.train(
        data=resolve_data_yaml(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        optimizer="auto",
        seed=0,
        deterministic=True,
        close_mosaic=10,
        project=str(ROOT / "runs/train"),
        name=args.name or Path(args.cfg).stem,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
