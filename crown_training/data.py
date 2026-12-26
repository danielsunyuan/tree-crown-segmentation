"""Image records for the frozen split, and training crops at a sampled ground resolution."""

import copy, json, math, pathlib, random
import numpy as np, rasterio, torch
from detectron2.data import detection_utils as U, transforms as T
from detectron2.structures import BoxMode
from .paths import DATA, PACKAGE, WORK

FOLDER = {"train": "training", "test": "test", "eval": "evaluation"}


def split():
    return json.load(open(PACKAGE / "split.json"))


def index():
    return {s: {r["id"]: r for r in rows} for s, rows in json.load(open(WORK / "raster_index.json")).items()}


def gsd(row):
    return abs(row["transform"][0])


def records(part):
    """part: train | val | test. The locked test needs an explicit unlock file written at release time."""
    src = {"train": "train", "val": "eval", "test": "test"}[part]
    if part == "test" and not (WORK / "TEST_UNLOCKED").exists():
        raise RuntimeError("Held-out test is locked")
    ids = set(split()[part])
    ds = json.load(open(DATA / "coco/annotations" / f"{src}.json"))
    ix = index()[src]
    by = {
        i["id"]: dict(
            image_id=i["id"],
            file_name=str(DATA / "data" / FOLDER[src] / "images" / pathlib.Path(i["file_name"]).name),
            height=i["height"],
            width=i["width"],
            gsd=gsd(ix[i["id"]]),
            bounds=ix[i["id"]]["bounds_7855"],
            annotations=[],
        )
        for i in ds["images"]
        if i["id"] in ids
    }
    for a in ds["annotations"]:
        if a["image_id"] in by:
            by[a["image_id"]]["annotations"].append({**a, "category_id": 0, "bbox_mode": BoxMode.XYWH_ABS})
    assert len(by) == len(ids)
    return list(by.values())


def read_rgb(p):
    with rasterio.open(p) as r:
        return r.read([1, 2, 3]).transpose(1, 2, 0)


def oam_records():
    """OAM-TCD crops written by prepare_oam.py."""
    recs = json.load(open(WORK / "oam/train.json"))
    for r in recs:
        for a in r["annotations"]:
            a["bbox_mode"] = BoxMode.XYWH_ABS
    return recs


def scale_for(rec, mode):
    """'x1.5' is a fixed factor; 'g0.05' resamples to a target ground sampling distance."""
    return float(mode[1:]) if mode[0] == "x" else rec["gsd"] / float(mode[1:])


class Mapper:
    """Samples a ground resolution, crops the matching native footprint, then resamples it to a fixed network size."""

    def __init__(s, lo, hi, size, color):
        s.lo, s.hi, s.size, s.color = lo, hi, size, color

    def __call__(s, rec):
        d = copy.deepcopy(rec)
        im = read_rgb(d["file_name"])
        h, w = im.shape[:2]
        z = d["gsd"] / math.exp(random.uniform(math.log(s.lo), math.log(s.hi))) if s.lo else 1.0
        c = min(round(s.size / z), h, w)
        n = min(s.size, round(c * z))
        A = [
            T.RandomCrop("absolute", (c, c)),
            T.Resize((n, n)),
            T.RandomFlip(prob=0.5, horizontal=True),
            T.RandomFlip(prob=0.5, horizontal=False, vertical=True),
        ]
        if s.color:
            A += [T.RandomBrightness(0.75, 1.25), T.RandomContrast(0.75, 1.25), T.RandomSaturation(0.7, 1.3)]
        i = T.AugInput(im)
        t = T.AugmentationList(A)(i)
        im = i.image
        an = [U.transform_instance_annotations(a, t, im.shape[:2]) for a in d.pop("annotations")]
        x = U.annotations_to_instances(an, im.shape[:2], mask_format="bitmask")
        x.gt_boxes = x.gt_masks.get_bounding_boxes()
        d["instances"] = U.filter_empty_instances(x)
        d["image"] = torch.as_tensor(np.ascontiguousarray(im.transpose(2, 0, 1)))
        d["height"], d["width"] = im.shape[:2]
        return d
