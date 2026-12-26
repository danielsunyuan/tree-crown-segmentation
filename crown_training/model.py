"""DINOv3 backbone, feature pyramid and Mask R-CNN heads, plus single-image inference."""

import contextlib, sys
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from detectron2.config import get_cfg
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec, build_model
from .metrics import rle
from .paths import DINO

WEIGHT = {
    "vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    "vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "vitl16sat": "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
}


@BACKBONE_REGISTRY.register()
class DinoPyramid(Backbone):
    """Same parameter names as the pilot pyramid, with optional tuning of the last blocks."""

    def __init__(self, cfg, input_shape):
        super().__init__()
        sys.path.insert(0, str(DINO))
        from dinov3.hub import backbones

        o = cfg.CROWN
        self.unfreeze = o.UNFREEZE
        sat = dict(weights=backbones.Weights.SAT493M) if o.ARCH.endswith("sat") else {}  # satellite weights use an extra norm layer
        self.dino = getattr(backbones, "dinov3_" + o.ARCH.removesuffix("sat"))(pretrained=False, **sat)
        self.dino.load_state_dict(torch.load(DINO / "models" / WEIGHT[o.ARCH], map_location="cpu", weights_only=True), strict=True)
        self.dino.requires_grad_(False)
        if self.unfreeze:
            for m in [*self.dino.blocks[-self.unfreeze :], self.dino.norm]:
                m.requires_grad_(True)
        d = self.dino.embed_dim
        self.proj = nn.ModuleDict(
            {
                f"p{k}": nn.Sequential(nn.Conv2d(d, 128, 1), nn.GroupNorm(16, 128), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1))
                for k in range(2, 6)
            }
        )

    @property
    def size_divisibility(self):
        return 32

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self  # no drop-path etc.

    def forward(self, x):
        with contextlib.nullcontext() if self.unfreeze and self.training else torch.no_grad():
            f = self.dino.get_intermediate_layers(x, n=1, reshape=True)[0]
        return {
            f"p{k}": self.proj[f"p{k}"](
                F.interpolate(f, size=(x.shape[-2] // 2**k, x.shape[-1] // 2**k), mode="bilinear", align_corners=False)
            )
            for k in range(2, 6)
        }

    def output_shape(self):
        return {f"p{k}": ShapeSpec(channels=128, stride=2**k) for k in range(2, 6)}


def configuration(arch="vits16", unfreeze=0, mask_pool=14, dets=300, score=0.01, nms=0.5, device=None):
    from detectron2.config import CfgNode as CN

    c = get_cfg()
    c.CROWN = CN(dict(ARCH=arch, UNFREEZE=unfreeze))
    m = c.MODEL
    m.DEVICE = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m.META_ARCHITECTURE = "GeneralizedRCNN"
    m.BACKBONE.NAME = "DinoPyramid"
    m.MASK_ON = True
    m.PIXEL_MEAN = [123.675, 116.28, 103.53]
    m.PIXEL_STD = [58.395, 57.12, 57.375]
    if arch.endswith("sat"):
        m.PIXEL_MEAN = [109.65, 104.805, 75.48]
        m.PIXEL_STD = [54.315, 39.78, 36.465]  # SAT-493M statistics from the DINOv3 README
    L = ["p2", "p3", "p4", "p5"]
    m.RPN.IN_FEATURES = L
    m.ANCHOR_GENERATOR.SIZES = [[16], [32], [64], [128]]
    m.RPN.PRE_NMS_TOPK_TRAIN = 2000
    m.RPN.POST_NMS_TOPK_TRAIN = 1000
    m.RPN.PRE_NMS_TOPK_TEST = 1500
    m.RPN.POST_NMS_TOPK_TEST = 1000
    r = m.ROI_HEADS
    r.NAME = "StandardROIHeads"
    r.IN_FEATURES = L
    r.NUM_CLASSES = 1
    r.BATCH_SIZE_PER_IMAGE = 256
    r.SCORE_THRESH_TEST = score
    r.NMS_THRESH_TEST = nms
    b = m.ROI_BOX_HEAD
    b.NAME = "FastRCNNConvFCHead"
    b.NUM_FC = 2
    b.FC_DIM = 512
    b.POOLER_RESOLUTION = 7
    k = m.ROI_MASK_HEAD
    k.NAME = "MaskRCNNConvUpsampleHead"
    k.CONV_DIM = 128
    k.NUM_CONV = 4
    k.POOLER_RESOLUTION = mask_pool
    c.TEST.DETECTIONS_PER_IMAGE = dets
    c.INPUT.FORMAT = "RGB"
    c.INPUT.MASK_FORMAT = "bitmask"
    return c


def checkpoint_arch(s):
    """Pilot checkpoints carry no argument dict; they are all ViT-S."""
    return s["args"].get("arch", "vits16") if isinstance(s.get("args"), dict) else "vits16"


def load(ckpt, **kw):
    s = torch.load(ckpt, map_location="cpu", weights_only=False)  # local trusted checkpoints
    kw.setdefault("arch", checkpoint_arch(s))
    net = build_model(configuration(**kw))
    net.load_state_dict(s["model"], strict=True)
    return net.eval()


def resize(im, s):
    return im if abs(s - 1) < 0.02 else cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


@torch.no_grad()
def infer(net, im, scale=1.0):
    """Boxes and masks come back on the original pixel grid, whatever the network input scale."""
    x = torch.as_tensor(np.ascontiguousarray(resize(im, scale).transpose(2, 0, 1)))
    with torch.autocast("cuda", dtype=torch.float16):
        o = net([{"image": x, "height": im.shape[0], "width": im.shape[1]}])[0]["instances"]
    o = o[o.pred_masks.flatten(1).any(1)].to("cpu")
    return [dict(score=float(s), segmentation=rle(m)) for s, m in zip(o.scores, o.pred_masks.numpy())]
