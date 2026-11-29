"""Plug the custom modules into an unmodified `pip install ultralytics==8.1.29`.

ultralytics builds a network from YAML in `ultralytics.nn.tasks.parse_model()`. That
function only computes channel numbers (and width/depth scaling) for modules it lists
explicitly, so new modules have to be taught to it. Instead of shipping a fork of
ultralytics, `register()`:

1. exposes CCA / C2f_CCA / CARAFE to the YAML parser (tasks' global namespace);
2. rebuilds `parse_model` from its own source with two small additions:
   - C2f_CCA is treated exactly like C2f (channel scaling + repeats);
   - CARAFE gets c1 from the previous layer and a width-scaled c2;
3. patches `C2f.forward` to apply `self.ca` when the block has one;
4. aliases the classes under `ultralytics.nn.modules.block` (names `CA`, `CARAFE`),
   which is where the original experiment's checkpoints expect them, so the trained
   `best.pt` files in `weights/` load with plain ultralytics.

Call it once before building or loading a model: `import steeldet` does it for you.
"""

import inspect
import textwrap

import torch
import ultralytics
from ultralytics.nn import tasks
from ultralytics.nn.modules import block

from .modules import CARAFE, CCA, C2f_CCA

_REGISTERED = False


def _patched_parse_model_source():
    src = textwrap.dedent(inspect.getsource(tasks.parse_model))

    # 1) the "standard conv-like" tuple: add C2f_CCA next to C2f
    old = "            C2f,\n"
    assert src.count(old) == 1, "unexpected parse_model source; use ultralytics==8.1.29"
    src = src.replace(old, "            C2f,\n            C2f_CCA,\n")

    # 2) the "insert repeats n" tuple
    old = "C2f, C2fAttn,"
    assert src.count(old) == 1, "unexpected parse_model source; use ultralytics==8.1.29"
    src = src.replace(old, "C2f, C2f_CCA, C2fAttn,")

    # 3) CARAFE branch, placed before the AIFI branch
    old = "        elif m is AIFI:\n"
    assert src.count(old) == 1, "unexpected parse_model source; use ultralytics==8.1.29"
    carafe = (
        "        elif m is CARAFE:\n"
        "            c1 = ch[f]\n"
        "            c2 = make_divisible(min(args[0], max_channels) * width, 8)\n"
        "            args = [c1, c2, *args[1:]]\n"
    )
    src = src.replace(old, carafe + old)
    return src


def _c2f_forward(self, x):
    y = list(self.cv1(x).chunk(2, 1))
    y.extend(m(y[-1]) for m in self.m)
    out = self.cv2(torch.cat(y, 1))
    return self.ca(out) if hasattr(self, "ca") else out


def _c2f_forward_split(self, x):
    y = list(self.cv1(x).split((self.c, self.c), 1))
    y.extend(m(y[-1]) for m in self.m)
    out = self.cv2(torch.cat(y, 1))
    return self.ca(out) if hasattr(self, "ca") else out


def register():
    """Idempotently register the custom modules with ultralytics."""
    global _REGISTERED
    if _REGISTERED:
        return
    if not ultralytics.__version__.startswith("8.1."):
        print(f"[steeldet] WARNING: tested with ultralytics 8.1.29, found {ultralytics.__version__}")

    # names visible to the YAML parser
    for name, obj in {"CCA": CCA, "C2f_CCA": C2f_CCA, "CARAFE": CARAFE}.items():
        setattr(tasks, name, obj)

    # rebuild parse_model inside the tasks module namespace
    namespace = vars(tasks)
    exec(compile(_patched_parse_model_source(), tasks.__file__, "exec"), namespace)

    # C2f applies CCA when present (covers C2f_CCA and the original checkpoints)
    block.C2f.forward = _c2f_forward
    block.C2f.forward_split = _c2f_forward_split

    # aliases expected by the original checkpoints
    block.CA = CCA
    block.CARAFE = CARAFE

    _REGISTERED = True
