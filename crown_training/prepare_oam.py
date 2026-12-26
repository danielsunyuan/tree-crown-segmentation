"""python -m crown_training.prepare_oam PARQUET_DIR OUT_DIR

Turns OAM-TCD train tiles into 1024 px crops with individually labelled trees.

OAM-TCD outlines touching trees as one 'canopy' group. Training on those areas would teach the model that the trees
inside are background, so a crop is kept only if almost none of it is grouped canopy. Victoria is excluded because our
validation and test images are there."""

import collections, json, math, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pyarrow.parquet as pq
from pycocotools import mask as mu

CANOPY, TREE = 1, 2
SIZE = 1024
MAX_GROUP = 0.02
MAX_BLACK = 0.05
VICTORIA = (-39.3, -33.9, 140.9, 150.1)  # lat min, lat max, lon min, lon max


def polygons(a):
    return [p for p in a["segmentation"] if len(p) >= 6] if isinstance(a["segmentation"], list) else []


def region(a, h, w):
    s = a["segmentation"]
    if isinstance(s, dict):
        return mu.decode(mu.frPyObjects(s, h, w) if isinstance(s["counts"], list) else s).astype(bool)
    p = polygons(a)
    return mu.decode(mu.merge(mu.frPyObjects(p, h, w))).astype(bool) if p else np.zeros((h, w), bool)


def crops(row, out):
    """Yields (reason, record). reason is 'kept' or why the crop was dropped."""
    lat, lon = row["lon"], row["lat"]  # the published columns are swapped; the check below uses the tile's own map bounds
    x0, y0 = row["bounds"][:2]
    assert abs(math.degrees(x0 / 6378137) - lon) < 0.01 and abs(math.degrees(math.atan(math.sinh(y0 / 6378137))) - lat) < 0.25, (
        lat,
        lon,
        row["bounds"],
    )
    if VICTORIA[0] <= lat <= VICTORIA[1] and VICTORIA[2] <= lon <= VICTORIA[3]:
        yield "in Victoria", None
        return
    im = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    ann = [{**a, "category_id": int(a["category_id"]), "iscrowd": int(a.get("iscrowd", 0))} for a in json.loads(row["coco_annotations"])]
    group = np.zeros((h, w), bool)
    trees = []
    for a in ann:
        p = polygons(a)
        if a["category_id"] == TREE and not a["iscrowd"] and p:
            trees.append((p, np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in p])))
        else:
            group |= region(a, h, w)
    black = (im == 0).all(2)
    for y in range(0, h - SIZE + 1, SIZE):
        for x in range(0, w - SIZE + 1, SIZE):
            win = np.s_[y : y + SIZE, x : x + SIZE]
            if black[win].mean() > MAX_BLACK:
                yield "black edge", None
                continue
            if group[win].mean() > MAX_GROUP:
                yield "grouped canopy", None
                continue
            an = []
            for p, c in trees:
                x0, y0 = c.min(0) - [x, y]
                x1, y1 = c.max(0) - [x, y]
                if min(x1, SIZE) - max(x0, 0) < 2 or min(y1, SIZE) - max(y0, 0) < 2:
                    continue
                q = [(np.asarray(s, float).reshape(-1, 2) - [x, y]).ravel().round(2).tolist() for s in p]
                if mu.area(mu.merge(mu.frPyObjects(q, SIZE, SIZE))) < 16:
                    continue  # bounding box overlaps, tree does not
                an.append(
                    dict(
                        bbox=[float(max(x0, 0)), float(max(y0, 0)), float(min(x1, SIZE) - max(x0, 0)), float(min(y1, SIZE) - max(y0, 0))],
                        segmentation=q,
                        category_id=0,
                    )
                )
            if not an:
                yield "no single trees", None
                continue
            f = out / "images" / f"{row['image_id']}_{y}_{x}.png"
            cv2.imwrite(str(f), im[win])
            # tiles are 0.1 m in World Mercator, which stretches with latitude
            yield (
                "kept",
                dict(
                    image_id=f.stem,
                    file_name=str(f),
                    height=SIZE,
                    width=SIZE,
                    gsd=0.1 * math.cos(math.radians(lat)),
                    lat=lat,
                    lon=lon,
                    oam_id=row["oam_id"],
                    license=row["license"],
                    annotations=an,
                ),
            )


def shard(job):
    path, out = job
    cv2.setNumThreads(1)
    n = collections.Counter()
    recs = []
    for b in pq.ParquetFile(path).iter_batches(
        8, columns=["image_id", "image", "lat", "lon", "bounds", "oam_id", "license", "coco_annotations"]
    ):
        for row in b.to_pylist():
            for why, r in crops(row, out):
                n[why] += 1
                recs += [r] if r else []
    return n, recs


def main(src, out):
    out = pathlib.Path(out).resolve()
    (out / "images").mkdir(parents=True)
    files = sorted(pathlib.Path(src).rglob("train-*.parquet"))
    assert files, "no train parquet files"
    n = collections.Counter()
    recs = []
    with ProcessPoolExecutor(4) as ex:
        for a, b in ex.map(shard, [(f, out) for f in files]):
            n += a
            recs += b
    json.dump(recs, open(out / "train.json", "w"))
    s = dict(
        crops=dict(n),
        trees=sum(len(r["annotations"]) for r in recs),
        surveys=len({r["oam_id"] for r in recs}),
        max_group=MAX_GROUP,
        licences=sorted({r["license"] for r in recs}),
    )
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
