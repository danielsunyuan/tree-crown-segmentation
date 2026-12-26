"""Machine-specific locations, set through environment variables. See docs/TRAINING.md."""

import os, pathlib

PACKAGE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(os.environ.get("CROWN_DATA", "data"))  # coco/annotations/*.json and data/{training,evaluation,test}/images
DINO = pathlib.Path(os.environ.get("CROWN_DINO", "dinov3"))  # DINOv3 source checkout, with weights in models/
WORK = pathlib.Path(os.environ.get("CROWN_WORK", "work"))  # raster_index.json, oam/, runs/, queue/
