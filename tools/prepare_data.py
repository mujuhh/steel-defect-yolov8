"""Convert the raw NEU-DET dataset into YOLO and COCO formats using the fixed split.

Input  (raw NEU-DET, Pascal VOC style):
    <src>/Annotations/*.xml
    <src>/JPEGImages/*.jpg     (some releases use IMAGES/ instead)

Output:
    <dst>/images/{train,val,test}/*.jpg
    <dst>/labels/{train,val,test}/*.txt         YOLO: "cls cx cy w h", normalised to 0-1
    <dst>/annotations/{train,val,test}.json     COCO: used by tools/val.py --coco

The split is read from data/splits/{train,val,test}.txt (1260 / 360 / 180 images),
which is exactly the split used in the paper's experiments.

Usage:
    python tools/prepare_data.py --src /path/to/NEU-DET --dst datasets/NEU-DET
    # exact reproduction of the paper's numbers (re-encoded images used in training):
    python tools/prepare_data.py --src /path/to/NEU-DET --images /path/to/neu_gt/NEU-DET-yolov8/images
"""

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    boxes = []
    for obj in root.iter("object"):
        name = obj.find("name").text.strip()
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        box = (CLASSES.index(name), x1, y1, x2, y2)
        if box not in boxes:  # a few NEU-DET XML files list the same box twice
            boxes.append(box)
    return w, h, boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="raw NEU-DET folder containing Annotations/ and JPEGImages/")
    ap.add_argument("--dst", default=str(ROOT / "datasets" / "NEU-DET"))
    ap.add_argument("--splits", default=str(ROOT / "data" / "splits"))
    ap.add_argument(
        "--images",
        default="",
        help="optional folder to take the .jpg files from instead of <src>/JPEGImages (searched recursively). "
        "Use the images of the paper's experiments to reproduce its numbers exactly (see docs/03_数据集.md)",
    )
    args = ap.parse_args()

    src, dst, splits = Path(args.src), Path(args.dst), Path(args.splits)
    ann_dir = src / "Annotations"
    img_dir = next((src / d for d in ("JPEGImages", "IMAGES", "images") if (src / d).is_dir()), None)
    if not ann_dir.is_dir() or img_dir is None:
        sys.exit(f"Expected {src}/Annotations and {src}/JPEGImages")

    if args.images:
        found = {p.name: p for p in Path(args.images).rglob("*.jpg") if ".ipynb_checkpoints" not in p.parts}
        image_of = lambda stem: found[f"{stem}.jpg"]  # noqa: E731
    else:
        image_of = lambda stem: img_dir / f"{stem}.jpg"  # noqa: E731

    (dst / "annotations").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        stems = (splits / f"{split}.txt").read_text().split()
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": i, "name": n, "supercategory": "defect"} for i, n in enumerate(CLASSES)],
        }
        n_boxes = 0
        for stem in stems:
            w, h, boxes = parse_voc(ann_dir / f"{stem}.xml")
            shutil.copy2(image_of(stem), dst / "images" / split / f"{stem}.jpg")

            lines = []
            for c, x1, y1, x2, y2 in boxes:
                lines.append(f"{c} {(x1 + x2) / 2 / w:.6g} {(y1 + y2) / 2 / h:.6g} {(x2 - x1) / w:.6g} {(y2 - y1) / h:.6g}")
                # COCO ids follow ultralytics' predictions.json: image_id = file stem, category_id = class index
                coco["annotations"].append(
                    {
                        "id": n_boxes,
                        "image_id": stem,
                        "category_id": c,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    }
                )
                n_boxes += 1
            (dst / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            coco["images"].append({"id": stem, "file_name": f"{stem}.jpg", "width": int(w), "height": int(h)})

        (dst / "annotations" / f"{split}.json").write_text(json.dumps(coco))
        print(f"{split:5s}: {len(stems)} images, {n_boxes} boxes")
    print(f"Done -> {dst}")


if __name__ == "__main__":
    main()
