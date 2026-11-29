#!/usr/bin/env bash
# Train all 8 configurations of the ablation study (Table 1) one after another,
# then evaluate each best.pt with the COCO protocol on the validation set.
# Each run takes about 0.5-1 h on an RTX 2080 Ti.
set -e
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-0}
for cfg in yolov8n yolov8n-AIFI yolov8n-CCA yolov8n-CARAFE \
           yolov8n-CCA-AIFI yolov8n-AIFI-CARAFE yolov8n-CCA-CARAFE yolov8n-CCA-AIFI-CARAFE; do
  python tools/train.py --cfg configs/models/$cfg.yaml --device "$DEVICE"
  python tools/val.py --weights runs/train/$cfg/weights/best.pt --device "$DEVICE" --coco
done
python tools/benchmark.py configs/models/*.yaml --device "$DEVICE"
