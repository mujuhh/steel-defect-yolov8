"""Grad-CAM heat maps: which image regions drive the model's detections.

For one image, the gradients of the top-k class scores (after the model's raw output,
before NMS) are taken with respect to a chosen layer's activations; the channel-averaged
gradients weight the activations to form the heat map, which is overlaid on the image
together with the final detections.

Example:
    python tools/heatmap.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt \
        --image data/samples/scratches_266.jpg --layer 21
Layers 15 / 18 / 21 are the P3 / P4 / P5 outputs of the neck (see configs/models/*.yaml).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import steeldet  # noqa: F401
import torch
from steeldet.utils import ROOT
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--layer", type=int, default=21, help="index of the layer to visualise")
    ap.add_argument("--topk", type=int, default=10, help="number of highest-scoring anchors to back-propagate")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    yolo = YOLO(args.weights)
    net = yolo.model.float().eval()
    for p in net.parameters():
        p.requires_grad_(True)

    img0 = cv2.imread(args.image)
    img = LetterBox((args.imgsz, args.imgsz), auto=False)(image=img0)
    x = torch.from_numpy(img[:, :, ::-1].transpose(2, 0, 1).copy()).float()[None] / 255.0

    acts, grads = {}, {}
    layer = net.model[args.layer]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))

    out = net(x)
    pred = out[0] if isinstance(out, (list, tuple)) else out  # (1, 4 + nc, anchors)
    scores = pred[0, 4:].max(0).values  # best class score per anchor
    scores.topk(args.topk).values.sum().backward()
    h1.remove()
    h2.remove()

    a, g = acts["a"][0].detach(), grads["g"][0].detach()  # (C, H, W)
    cam = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0)).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    vis = cv2.addWeighted(img, 0.5, cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), 0.5, 0)

    # draw final detections on the same letterboxed image
    for b in yolo.predict(img, imgsz=args.imgsz, verbose=False)[0].boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        label = f"{yolo.names[int(b.cls)]} {float(b.conf):.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(vis, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out_path = Path(args.out or ROOT / "runs/heatmap" / f"{Path(args.image).stem}_L{args.layer}.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
