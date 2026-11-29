"""Report parameters, GFLOPs and inference speed (FPS) for model configs or weights.

FPS is measured with batch size 1 on random 640x640 input after a warm-up, timing the
network forward pass only (no pre/post-processing). Numbers depend on the GPU.

Examples:
    python tools/benchmark.py configs/models/*.yaml
    python tools/benchmark.py weights/*.pt --device 0
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import steeldet  # noqa: F401
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, select_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help=".yaml configs and/or .pt weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--no-fps", action="store_true", help="only count params and GFLOPs")
    args = ap.parse_args()

    device = select_device(args.device, verbose=False)
    print(f"{'model':32s} {'params':>10s} {'GFLOPs':>7s} {'FPS':>7s}")
    for m in args.models:
        net = YOLO(m, verbose=False).model.float().eval()
        net.fuse(verbose=False)
        params = sum(p.numel() for p in net.parameters())
        flops = get_flops(net, args.imgsz)
        fps = float("nan")
        if not args.no_fps:
            net = net.to(device)
            x = torch.zeros(1, 3, args.imgsz, args.imgsz, device=device)
            with torch.no_grad():
                for _ in range(args.warmup):
                    net(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(args.iters):
                    net(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                fps = args.iters / (time.perf_counter() - t)
        print(f"{Path(m).stem:32s} {params:>10,d} {flops:>7.1f} {fps:>7.1f}")


if __name__ == "__main__":
    main()
