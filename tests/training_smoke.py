"""python -m tests.training_smoke DIR. Runs both training stages on made-up images with random DINOv3 weights, on CPU."""

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import torch

from crown_training import paths

tmp = Path(sys.argv[1])
source, paths.DINO, paths.DATA, paths.WORK = paths.DINO.resolve(), tmp / "dino", tmp / "data", tmp / "work"
(paths.DINO / "models").mkdir(parents=True)
(paths.DINO / "dinov3").symlink_to(source / "dinov3")
paths.WORK.mkdir()

from crown_training import data, evaluate, model, train  # noqa: E402
from tests.test_training import oam_tile, square  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
data.split = lambda: dict(train=[1, 2], val=[1], test=[1])

# random backbone weights, saved where the model expects the released ones
sys.path.insert(0, str(paths.DINO))
from dinov3.hub import backbones  # noqa: E402

for arch in ("vits16", "vits16plus"):
    net = getattr(backbones, f"dinov3_{arch}")(pretrained=False)
    torch.save(net.state_dict(), paths.DINO / "models" / model.WEIGHT[arch])

# main data set: georeferenced tiles with two square crowns each
index = {}
for part, folder, ids in (("train", "training", [1, 2]), ("eval", "evaluation", [1])):
    (paths.DATA / "data" / folder / "images").mkdir(parents=True)
    (paths.DATA / "coco/annotations").mkdir(parents=True, exist_ok=True)
    coco = dict(images=[], annotations=[], categories=[dict(id=1, name="tree")])
    index[part] = []
    for i in ids:
        image = np.random.randint(80, 120, (3, 256, 256), np.uint8)
        for x, y in ((30, 40), (150, 120)):
            image[1, y : y + 60, x : x + 60] = 220
            box = dict(bbox=[x, y, 60, 60], area=3600, segmentation=square(x, y, 60))
            coco["annotations"].append(dict(id=len(coco["annotations"]) + 1, image_id=i, category_id=1, iscrowd=0, **box))
        file = paths.DATA / "data" / folder / "images" / f"{i}.tif"
        with rasterio.open(file, "w", driver="GTiff", width=256, height=256, count=3, dtype="uint8") as r:
            r.write(image)
        coco["images"].append(dict(id=i, file_name=file.name, width=256, height=256))
        index[part].append(dict(id=i, transform=[0.06, 0, 0, 0, -0.06, 0], bounds_7855=[i * 1000, 0, i * 1000 + 15, 15]))
    (paths.DATA / f"coco/annotations/{part}.json").write_text(json.dumps(coco))
(paths.WORK / "raster_index.json").write_text(json.dumps(index))

# OAM-TCD through the real converter
(tmp / "parquet").mkdir()
pq.write_table(pa.Table.from_pylist([oam_tile()]), tmp / "parquet/train-0.parquet")
subprocess.run([sys.executable, "-m", "crown_training.prepare_oam", tmp / "parquet", paths.WORK / "oam"], check=True)

pilot = tmp / "pilot.pth"
torch.save(dict(model=model.build_model(model.configuration("vits16")).state_dict()), pilot)


def run(name, *args):
    small = "--arch vits16plus --unfreeze 1 --gsd 0.04 0.12 --size 128 --batch 2 --workers 0 --color --eval-scale g0.06".split()
    sys.argv = ["train", name, *small, *map(str, args)]
    train.main()


def saved(name):
    return torch.load(paths.WORK / "runs" / name / "last.pth", weights_only=False)


run("oam", "--data", "oam", "--init", pilot, "--iters", 2)
before = saved("oam")["model"]

# stage 2 must start from every stage 1 weight, tuned backbone included: a zero learning rate leaves them all unchanged
run("oam_ygg", "--init", paths.WORK / "runs/oam/last.pth", "--iters", 1, "--lr", 0, "--blr", 0)
after = saved("oam_ygg")["model"]
assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)

# stop part-way, then resume
threading.Timer(3, os.kill, (os.getpid(), signal.SIGTERM)).start()
run("stopped", "--init", pilot, "--iters", 100000)
step = saved("stopped")["iteration"]
assert 0 < step < 100000
run("stopped", "--init", pilot, "--iters", step + 1, "--resume")
assert saved("stopped")["iteration"] == step + 1

for flags in ([], ["--flip"], ["--flip", "--compare", "oam"]):
    sys.argv = ["evaluate", "oam", *flags]
    evaluate.main()
print("smoke passed, stopped at step", step)
