"""python -m crown_training.evaluate RUN [--flip] [--compare OTHER_RUN]

Scores a run's best checkpoint on validation. --flip averages the normal and mirrored view.
--compare reports the F1 difference from another evaluated run with a 1 km block bootstrap.
"""

import argparse, json
from pycocotools import mask as mu
from .data import read_rgb, records, scale_for
from .metrics import paired_bootstrap, rle, score
from .model import infer, load
from .paths import WORK
from .postprocess import consensus


def predict(net, im, scale, flip):
    out = infer(net, im, scale)
    if not flip:
        return out
    mirrored = infer(net, im[:, ::-1].copy(), scale)
    for p in mirrored:
        p["segmentation"] = rle(mu.decode(p["segmentation"])[:, ::-1])
    return consensus([out, mirrored], 0.4, 0.0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--scale", default="g0.06")
    a.add_argument("--conf", type=float, default=0.5)
    a.add_argument("--flip", action="store_true")
    a.add_argument("--compare")
    a = a.parse_args()
    run = WORK / "runs" / a.run
    val = records("val")
    net = load(run / "best.pth")
    name = "eval_flip.json" if a.flip else "eval.json"
    preds = {r["image_id"]: predict(net, read_rgb(r["file_name"]), scale_for(r, a.scale), a.flip) for r in val}
    result, rows = score("val", val, preds, a.conf)
    json.dump(dict(settings=vars(a), result=result, rows=rows), open(run / name, "w"))
    print(json.dumps(result, indent=1))
    if a.compare:
        print("F1 difference", paired_bootstrap(json.load(open(WORK / "runs" / a.compare / name))["rows"], rows))


if __name__ == "__main__":
    main()
