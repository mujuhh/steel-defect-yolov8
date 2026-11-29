"""Evaluate a trained model with the ultralytics metrics and, optionally, the COCO protocol.

The paper's Table 1 (AP, AP50, AP75, APs, APm, APl) comes from the COCO evaluation.

Examples:
    python tools/val.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt --coco
    python tools/val.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt --split test --coco
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import steeldet  # noqa: F401
import yaml
from steeldet.utils import ROOT, resolve_data_yaml
from ultralytics import YOLO

COCO_NAMES = ["AP@[.5:.95]", "AP@.5", "AP@.75", "AP_small", "AP_medium", "AP_large"]


def coco_eval(anno_json, pred_json):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(anno_json))
    dt = gt.loadRes(str(pred_json))
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev.stats[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "configs/data/neu-det.yaml"))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--coco", action="store_true", help="also run pycocotools on predictions.json")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    data = resolve_data_yaml(args.data)
    model = YOLO(args.weights)
    metrics = model.val(
        data=data,
        split=args.split,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        save_json=args.coco,
        project=str(ROOT / "runs/val"),
        name=args.name or f"{Path(args.weights).stem}_{args.split}",
        exist_ok=True,
    )

    if args.coco:
        root = Path(yaml.safe_load(open(data))["path"])
        anno = root / "annotations" / f"{args.split}.json"
        pred = Path(metrics.save_dir) / "predictions.json"
        stats = coco_eval(anno, pred)
        print("\nCOCO bbox metrics:")
        print(" | ".join(f"{n} {v:.3f}" for n, v in zip(COCO_NAMES, stats)))


if __name__ == "__main__":
    main()
