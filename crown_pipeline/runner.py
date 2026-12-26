import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
from affine import Affine
from shapely.geometry import shape
from shapely.ops import unary_union
from pyproj import CRS
from .geometry import Grid
from .store import Store, RunLock, canonical


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


class FileGuard:
    """Cheap change detection during work; full content identity is rehashed at publication."""
    def __init__(self,paths):
        self.snapshot={Path(p):self.stat(Path(p)) for p in paths}
    @staticmethod
    def stat(p):
        s=p.stat(); return s.st_size,s.st_mtime_ns,s.st_ino
    def check(self):
        for p,before in self.snapshot.items():
            if self.stat(p)!=before: raise ValueError('Input or source changed during run: '+str(p))


def identity_paths(args):
    paths=[args.raster,args.checkpoint,args.dino_weights]
    if args.source_ecw: paths.append(args.source_ecw)
    for root in (Path(__file__).parent,args.model_source_dir,args.dino_source_dir): paths.extend(root.rglob('*.py'))
    return paths


def atomic_json(path,value):
    p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f: json.dump(value,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)


def validate_raster(ds,bands):
    main=Path(ds.name).resolve()
    dependencies={Path(name).resolve() for name in ds.files}
    if dependencies!={main}:
        raise ValueError('Standalone raster required; external raster dependencies or sidecars are not fingerprinted: '+str(sorted(map(str,dependencies-{main}))))
    crs=CRS.from_user_input(ds.crs) if ds.crs else None
    if not crs or not crs.is_projected or any(abs(a.unit_conversion_factor-1)>1e-9 for a in crs.axis_info[:2]):
        raise ValueError('Explicit projected metre-based CRS required; correct only a verified derivative before inference')
    a=ds.transform
    if not all(np.isfinite(tuple(a))) or a.a<=0 or a.e>=0 or a.b!=0 or a.d!=0:
        raise ValueError('Only finite north-up rasters supported; rotated/sheared rasters are rejected')
    if len(bands)!=3 or len(set(bands))!=3 or min(bands)<1 or max(bands)>ds.count: raise ValueError('Three distinct valid RGB bands required')
    if any(ds.dtypes[b-1]!='uint8' for b in bands): raise ValueError('Native uint8 RGB required; no implicit normalization')


def mask_candidates(masks,scores,valid,tile,grid):
    x,y,x1,y1=grid.window(tile); rows=[]
    for k,(mask,score) in enumerate(zip(masks,scores)):
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=valid.shape: raise ValueError('Mask dimensions differ from source window')
        # Explicit validity policy: discard any predicted instance intersecting nodata.
        # Black RGB with valid dataset masks is valid imagery, never inferred nodata.
        if not mask.any() or np.any(mask & ~valid): continue
        g=unary_union([shape(a) for a,v in shapes(mask.astype('uint8'),mask=mask,transform=Affine.translation(x,y))])
        yy,xx=np.where(mask); height,width=mask.shape; edges=[]
        for name,hit,internal in [('left',xx.min()==0,x>0),('right',xx.max()==width-1,x1<grid.width),('top',yy.min()==0,y>0),('bottom',yy.max()==height-1,y1<grid.height)]:
            if hit and internal: edges.append(name)
        rows.append(dict(candidate_id=f'tile_{tile:09d}_{k:03d}',source_tile=tile,confidence=float(score),geometry=g,
                         owned=grid.owner(g.centroid.x,g.centroid.y)==tile,clipped_edges=edges,
                         area_edge=bool((xx.min()==0 and x==0) or (xx.max()==width-1 and x1==grid.width) or (yy.min()==0 and y==0) or (yy.max()==height-1 and y1==grid.height))))
    return rows


class BudgetStop(Exception): pass


def parser():
    p=argparse.ArgumentParser(description='Resumable native-pixel individual crown inference')
    for flag in ('raster','run-dir','checkpoint','model-source-dir','dino-source-dir','dino-weights'): p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--source-ecw',type=Path); p.add_argument('--bands',type=int,nargs=3,default=[1,2,3])
    p.add_argument('--tile-size',type=int,default=1024); p.add_argument('--stride',type=int,default=512)
    p.add_argument('--score',type=float,default=.5); p.add_argument('--iou',type=float,default=.5)
    p.add_argument('--seed',type=int,default=20261007); p.add_argument('--limit-tiles',type=int)
    p.add_argument('--time-budget-seconds',type=float); p.add_argument('--min-free-gib',type=float,default=2)
    p.add_argument('--preflight',action='store_true')
    return p


def identity_for(args,ds):
    paths={k:str(getattr(args,k).resolve()) for k in ('raster','checkpoint','model_source_dir','dino_source_dir','dino_weights')}
    if args.source_ecw: paths['source_ecw']=str(args.source_ecw.resolve())
    hashes={k+'_sha256':sha(v) for k,v in paths.items() if k not in ('model_source_dir','dino_source_dir')}
    code={}
    for label,root in [('pipeline',Path(__file__).parent),('model',args.model_source_dir),('dino',args.dino_source_dir)]:
        files=sorted(root.rglob('*.py'))
        if not files: raise ValueError('No Python source under '+str(root))
        for f in files: code[label+'/'+str(f.relative_to(root))]=sha(f)
    versions={}
    for name in ('torch','torchvision','detectron2','numpy','rasterio','shapely','pyproj','pyogrio','geopandas'):
        versions[name]=importlib.metadata.version(name)
    return {**paths,**hashes,'code_sha256':code,'software':versions,'python':sys.version,'gdal':rasterio.__gdal_version__,
            'configuration':{k:getattr(args,k) for k in ('bands','tile_size','stride','score','iou','seed')},
            'nodata_policy':'all selected band masks valid; reject any instance intersecting invalid pixels',
            'width':ds.width,'height':ds.height,'crs_wkt':ds.crs.to_wkt(),'transform':list(ds.transform),'schema':1}


def load_model(args):
    import torch
    # External trusted source is retained untouched; override its legacy location constants.
    sys.path.insert(0,str(args.dino_source_dir)); sys.path.insert(0,str(args.model_source_dir))
    import dinov3.hub.backbones
    if not Path(dinov3.hub.backbones.__file__).resolve().is_relative_to(args.dino_source_dir.resolve()):
        raise ValueError('DINO import resolved outside the fingerprinted source tree')
    import model
    if not Path(model.__file__).resolve().is_relative_to(args.model_source_dir.resolve()):
        raise ValueError('Model import resolved outside the fingerprinted source tree')
    model.DINO=str(args.dino_source_dir); model.WEIGHTS=str(args.dino_weights)
    m=model.make_model()
    m.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
    m.eval(); m.roi_heads.box_predictor.test_score_thresh=args.score
    return m


def main(argv=None):
    args=parser().parse_args(argv)
    if not 0<=args.score<=1 or not 0<args.iou<=1: raise ValueError('Invalid score or IoU')
    if args.limit_tiles is not None and args.limit_tiles<0: raise ValueError('Negative tile budget')
    if args.time_budget_seconds is not None and args.time_budget_seconds<=0: raise ValueError('Non-positive time budget')
    if not np.isfinite(args.min_free_gib) or args.min_free_gib<0: raise ValueError('Minimum free disk reserve must be finite and nonnegative')
    root=args.run_dir.resolve(); root.mkdir(parents=True,exist_ok=True); started=time.monotonic()
    with RunLock(root),rasterio.open(args.raster) as ds:
        validate_raster(ds,args.bands); grid=Grid(ds.width,ds.height,args.tile_size,args.stride)
        guard=FileGuard(identity_paths(args))
        identity=identity_for(args,ds)
        guard.check()
        manifest=root/'manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text())!=identity: raise ValueError('Run identity mismatch; use a new run directory')
        else:
            if (root/'state.sqlite').exists(): raise ValueError('State exists without identity manifest')
            atomic_json(manifest,identity)
        preflight={'windows':len(grid),'dimensions':[ds.width,ds.height],'area_hectares':ds.width*ds.height*abs(ds.transform.a*ds.transform.e)/10000,
                   'source_crs':str(ds.crs),'estimated_raw_pixel_bytes':ds.width*ds.height*3,'free_disk_bytes':shutil.disk_usage(root).free,
                   'nodata_policy':identity['nodata_policy']}
        atomic_json(root/'preflight.json',preflight)
        if args.preflight: print(json.dumps(preflight)); return 0
        state={'complete':False,'phase':'starting','total_tiles':len(grid),'new_tiles_this_invocation':0}
        def status(**kwargs):
            state.update(kwargs); state['invocation_seconds']=time.monotonic()-started
            atomic_json(root/'status.json',state)
        def check():
            guard.check()
            if shutil.disk_usage(root).free<args.min_free_gib*2**30: raise BudgetStop('Minimum free disk reserve reached')
            if args.time_budget_seconds and time.monotonic()-started>=args.time_budget_seconds: raise BudgetStop('Wall-time budget reached')
        def publication_check():
            check()
            if identity_for(args,ds)!=identity: raise ValueError('Content identity changed during run; refusing to publish')
            check()
        try:
            check()
            with Store(root/'state.sqlite',identity,len(grid)) as store:
                done=store.completed(); status(completed_tiles=len(done),remaining_tiles=len(grid)-len(done),phase='inference')
                if (root/'exports').exists():
                    verification=json.loads((root/'exports/verification.json').read_text())
                    if len(done)!=len(grid) or not verification['complete']: raise ValueError('Published exports inconsistent with raw state')
                    if not verification.get('file_sha256') or any(sha(root/'exports'/name)!=digest for name,digest in verification['file_sha256'].items()):
                        raise ValueError('Published export checksum mismatch')
                    status(complete=True,phase='complete',verification=verification); return 0
                if len(done)<len(grid):
                    if args.limit_tiles==0: raise BudgetStop('Tile budget reached')
                    import torch
                    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
                    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(4)
                    torch.cuda.reset_peak_memory_stats(); m=load_model(args)
                    for i in range(len(grid)):
                        if i in done: continue
                        check()
                        if args.limit_tiles is not None and state['new_tiles_this_invocation']>=args.limit_tiles: raise BudgetStop('Tile budget reached')
                        t=time.monotonic(); x,y,x1,y1=grid.window(i); window=Window(x,y,x1-x,y1-y)
                        valid=np.all(ds.read_masks(args.bands,window=window)>0,axis=0)
                        rows=[]
                        if valid.any():
                            image=ds.read(args.bands,window=window).transpose(1,2,0)
                            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                                tensor=torch.as_tensor(np.ascontiguousarray(image.transpose(2,0,1)))
                                ins=m([{'image':tensor,'height':image.shape[0],'width':image.shape[1]}])[0]['instances'].to('cpu')
                            ins=ins[ins.scores>=args.score]
                            rows=mask_candidates(ins.pred_masks.numpy(),ins.scores.numpy(),valid,i,grid)
                        store.commit_tile(i,rows,time.monotonic()-t); done.add(i)
                        status(completed_tiles=len(done),remaining_tiles=len(grid)-len(done),new_tiles_this_invocation=state['new_tiles_this_invocation']+1,
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                        print(json.dumps(state),flush=True)
                status(phase='stitching'); store.stitch(args.iou,check)
                status(phase='export',raw_candidates=store.count('candidates'),retained=store.count('kept'),suppressed=store.count('suppression'))
                from .export import export
                result=export(store,ds,grid,root,identity,check,publication_check)
                status(complete=True,phase='complete',verification=result)
                return 0
        except BaseException as e:
            status(complete=False,phase='incomplete',error_type=type(e).__name__,error=str(e))
            if isinstance(e,BudgetStop): print(json.dumps(state)); return 2
            raise
