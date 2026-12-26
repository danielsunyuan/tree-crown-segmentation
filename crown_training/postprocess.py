"""Flip averaging, and cross-fitting so that settings are never scored on the tiles that chose them."""

import numpy as np
from pycocotools import mask as mu


def consensus(sources, iou, w):
    """Greedy clusters across views. Score = w*max + (1-w)*mean over views, an unseen view counting 0. The top-scored mask is kept."""
    L = [(p["score"], v, p["segmentation"]) for v, P in enumerate(sources) for p in P]
    L.sort(key=lambda t: -t[0])
    if not L:
        return []
    S = [t[2] for t in L]
    I = np.asarray(mu.iou(S, S, [0] * len(S))).reshape(len(S), len(S))
    free = np.ones(len(L), bool)
    out = []
    for i in range(len(L)):
        if not free[i]:
            continue
        m = np.where(free & (I[i] >= iou))[0]
        free[m] = False
        free[i] = False
        b = {}
        for j in m:
            b[L[j][1]] = max(b.get(L[j][1], 0), L[j][0])
        b[L[i][1]] = max(b.get(L[i][1], 0), L[i][0])
        out.append(dict(score=w * L[i][0] + (1 - w) * sum(b.values()) / len(sources), segmentation=S[i]))
    return sorted(out, key=lambda p: -p["score"])


def folds(recs, k=5):
    o = sorted(recs, key=lambda r: r["bounds"][0])
    return {r["image_id"]: i * k // len(o) for i, r in enumerate(o)}


def crossfit(table, recs):
    """table: {setting: rows}. Pick the best F1 on the other folds, score the held-out fold."""
    fo = folds(recs)
    f = lambda rs: 2 * sum(r["tp"] for r in rs) / max(1, sum(r["pred"] + r["gt"] for r in rs))
    out = []
    pick = []
    for k in range(5):
        b = max(table, key=lambda s: f([r for r in table[s] if fo[r["image_id"]] != k]))
        pick.append(b)
        out += [r for r in table[b] if fo[r["image_id"]] == k]
    order = [r["image_id"] for r in recs]
    return sorted(out, key=lambda r: order.index(r["image_id"])), pick, f(out)
