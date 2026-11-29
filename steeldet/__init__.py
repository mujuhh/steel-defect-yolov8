"""steeldet: improved YOLOv8n (CCA + AIFI + CARAFE) for steel surface defect detection.

Importing this package registers the custom modules with ultralytics, so
`YOLO("configs/models/yolov8n-CCA-AIFI-CARAFE.yaml")` and the checkpoints in
`weights/` work with a plain `pip install ultralytics==8.1.29`.
"""

from .modules import CARAFE, CCA, C2f_CCA
from .register import register

register()

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

__all__ = ("CCA", "C2f_CCA", "CARAFE", "register", "CLASSES")
