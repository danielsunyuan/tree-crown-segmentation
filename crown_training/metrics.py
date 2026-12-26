"""Mask AP, matched precision and recall, merges and splits, and a spatial block bootstrap."""

import contextlib, io
import cv2, numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .paths import DATA


def rle(m):
    r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


def _gt(part):
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(str(DATA / "coco/annotations" / f"{dict(val='eval', test='test')[part]}.json"))
    g.dataset.setdefault("info", {})
    return g


def boundary_iou(a, b, px):
    k = np.ones((3, 3), np.uint8)
    f = lambda m: m - cv2.erode(np.pad(m, 1), k, iterations=px)[1:-1, 1:-1]
    A, B = f(a), f(b)
    return float((A & B).sum() / max(1, (A | B).sum()))


def image_stats(preds, gts, g, thr=0.5):
    """Greedy score-ordered 1:1 matching at mask IoU>=thr, plus merge and split counts."""
    preds = sorted(preds, key=lambda p: -p["score"])
    P = [p["segmentation"] for p in preds]
    out = dict(gt=len(gts), pred=len(P), tp=0, merge=0, split=0, iou=[], biou=[], gt_hit=[0] * len(gts), pred_hit=[0] * len(P))
    if not P or not gts:
        return out
    I = np.asarray(mu.iou(P, gts, [0] * len(gts))).reshape(len(P), len(gts))
    J = I.copy()
    px = max(1, round(0.3 / g))
    for p in range(len(P)):
        q = int(J[p].argmax())
        if J[p, q] >= thr:
            out["tp"] += 1
            out["gt_hit"][q] = out["pred_hit"][p] = 1
            J[:, q] = -1
            out["iou"].append(float(I[p, q]))
            out["biou"].append(boundary_iou(mu.decode(P[p]), mu.decode(gts[q]), px))
    ing = np.asarray(mu.iou(gts, P, [1] * len(P))).reshape(len(gts), len(P))  # inter / GT area
    inp = np.asarray(mu.iou(P, gts, [1] * len(gts))).reshape(len(P), len(gts))  # inter / prediction area
    out["merge"] = int(((ing >= 0.5).sum(0) >= 2).sum())
    out["split"] = int(((inp >= 0.5).sum(0) >= 2).sum())
    return out


BINS = [0, 2, 5, 10, 25, 60, 1e9]


def score(part, recs, preds, conf=0.5, coco=True, boot=0, cap=300):
    gt = _gt(part)
    rows = []
    hits = []
    for r in recs:
        an = gt.loadAnns(gt.getAnnIds(imgIds=[r["image_id"]]))
        G = [gt.annToRLE(a) for a in an]
        s = image_stats([p for p in preds[r["image_id"]] if p["score"] >= conf], G, r["gsd"])
        ar = [float(mu.area(x)) * r["gsd"] ** 2 for x in G]
        hits += list(zip(ar, s["gt_hit"]))
        rows.append(
            dict(image_id=r["image_id"], gsd=round(r["gsd"], 4), block=[int(r["bounds"][0] // 1000), int(r["bounds"][1] // 1000)], **s)
        )

    def agg(rs):
        tp, n, m = (sum(x[k] for x in rs) for k in ("tp", "pred", "gt"))
        p, q = tp / max(1, n), tp / max(1, m)
        return dict(P=p, R=q, F1=2 * p * q / max(1e-9, p + q))

    o = dict(
        conf=conf,
        images=len(rows),
        **agg(rows),
        gt=sum(x["gt"] for x in rows),
        pred=sum(x["pred"] for x in rows),
        count_mae=float(np.mean([abs(x["pred"] - x["gt"]) for x in rows])),
        matched_iou=float(np.mean(sum([x["iou"] for x in rows], []) or [0])),
        boundary_iou_30cm=float(np.mean(sum([x["biou"] for x in rows], []) or [0])),
        merges=sum(x["merge"] for x in rows),
        splits=sum(x["split"] for x in rows),
    )
    o["recall_by_m2"] = {
        f"{a}-{b if b < 1e8 else 'inf'}": [
            round(float(np.mean([h for v, h in hits if a <= v < b] or [0])), 3),
            sum(a <= v < b for v, _ in hits),
        ]
        for a, b in zip(BINS, BINS[1:])
    }
    o["F1_by_gsd"] = {k: round(agg([x for x in rows if (x["gsd"] > 0.08) == (k == "0.10m")])["F1"], 3) for k in ("0.06m", "0.10m")}
    if coco:
        dt = [
            dict(image_id=r["image_id"], category_id=1, segmentation=dict(p["segmentation"]), score=p["score"])
            for r in recs
            for p in preds[r["image_id"]]
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            e = COCOeval(gt, gt.loadRes(dt), "segm")
            e.params.imgIds = [r["image_id"] for r in recs]
            e.params.maxDets = [1, 100, cap]
            e.evaluate()
            e.accumulate()
        pr = e.eval["precision"][:, :, :, 0, 2]
        f = lambda a: 100 * float(a[a > -1].mean())
        o.update(AP=f(pr), AP50=f(pr[0]), AP75=f(pr[5]), AR=100 * float(e.eval["recall"][:, 0, 0, 2].mean()))
    return o, rows


def paired_bootstrap(a, b, n=2000, seed=0):
    """F1(b)-F1(a) with 1 km blocks resampled together. a,b: per-image rows in the same order."""
    assert [x["image_id"] for x in a] == [x["image_id"] for x in b]
    keys = sorted({tuple(x["block"]) for x in a})
    at = {k: i for i, k in enumerate(keys)}
    S = np.zeros((2, len(keys), 3))
    for j, rs in enumerate((a, b)):
        for x in rs:
            S[j, at[tuple(x["block"])]] += [x["tp"], x["pred"], x["gt"]]
    w = np.random.default_rng(seed).multinomial(len(keys), [1 / len(keys)] * len(keys), size=n)
    f = lambda s: 2 * s[..., 0] / np.maximum(1, s[..., 1] + s[..., 2])
    d = f(w @ S[1]) - f(w @ S[0])
    return dict(delta=float(f(S[1].sum(0)) - f(S[0].sum(0))), lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)))
