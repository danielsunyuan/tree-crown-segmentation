import os
import sys
import torch
from torch import nn
from torch.nn import functional as F
from detectron2.config import get_cfg
from detectron2.modeling import Backbone, BACKBONE_REGISTRY, ShapeSpec, build_model

DINO=os.environ['CROWN_DINO']
WEIGHTS=DINO+'/models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
sys.path.insert(0,DINO)
from dinov3.hub.backbones import dinov3_vits16

@BACKBONE_REGISTRY.register()
class FrozenDinoPyramid(Backbone):
    def __init__(self,cfg,input_shape):
        super().__init__()
        self.dino=dinov3_vits16(pretrained=False)
        self.dino.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True),strict=True)
        self.dino.requires_grad_(False); self.dino.eval()
        self.proj=nn.ModuleDict({f'p{k}':nn.Sequential(nn.Conv2d(384,128,1),nn.GroupNorm(16,128),nn.GELU(),nn.Conv2d(128,128,3,padding=1)) for k in range(2,6)})
    @property
    def size_divisibility(self): return 32
    def train(self,mode=True):
        super().train(mode); self.dino.eval(); return self
    def forward(self,x):
        with torch.no_grad(): feat=self.dino.get_intermediate_layers(x,n=1,reshape=True)[0]
        assert feat.shape[-2:]==(x.shape[-2]//16,x.shape[-1]//16)
        return {f'p{k}':self.proj[f'p{k}'](F.interpolate(feat,size=(x.shape[-2]//2**k,x.shape[-1]//2**k),mode='bilinear',align_corners=False)) for k in range(2,6)}
    def output_shape(self): return {f'p{k}':ShapeSpec(channels=128,stride=2**k) for k in range(2,6)}

def configuration():
    cfg=get_cfg(); cfg.MODEL.META_ARCHITECTURE='GeneralizedRCNN'; cfg.MODEL.BACKBONE.NAME='FrozenDinoPyramid'
    cfg.MODEL.MASK_ON=True; cfg.MODEL.PIXEL_MEAN=[123.675,116.28,103.53]; cfg.MODEL.PIXEL_STD=[58.395,57.12,57.375]
    cfg.MODEL.RPN.IN_FEATURES=['p2','p3','p4','p5']; cfg.MODEL.ANCHOR_GENERATOR.SIZES=[[16],[32],[64],[128]]
    cfg.MODEL.RPN.PRE_NMS_TOPK_TRAIN=2000; cfg.MODEL.RPN.POST_NMS_TOPK_TRAIN=1000
    cfg.MODEL.RPN.PRE_NMS_TOPK_TEST=1500; cfg.MODEL.RPN.POST_NMS_TOPK_TEST=1000
    cfg.MODEL.ROI_HEADS.NAME='StandardROIHeads'; cfg.MODEL.ROI_HEADS.IN_FEATURES=['p2','p3','p4','p5']
    cfg.MODEL.ROI_HEADS.NUM_CLASSES=1; cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE=256; cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.01
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST=.5; cfg.MODEL.ROI_BOX_HEAD.NAME='FastRCNNConvFCHead'; cfg.MODEL.ROI_BOX_HEAD.NUM_FC=2
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM=512; cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION=7
    cfg.MODEL.ROI_MASK_HEAD.NAME='MaskRCNNConvUpsampleHead'; cfg.MODEL.ROI_MASK_HEAD.CONV_DIM=128
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV=4; cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION=14
    cfg.TEST.DETECTIONS_PER_IMAGE=300; cfg.INPUT.FORMAT='RGB'; cfg.INPUT.MASK_FORMAT='bitmask'
    return cfg

def make_model(): return build_model(configuration())
