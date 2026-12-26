"""Explicit CPU-only reference validation. Never adopts cache as an inference run."""
import argparse
import json
import tempfile
from pathlib import Path
import geopandas as gpd
from shapely.geometry import shape
from shapely.affinity import affine_transform
import rasterio
from .geometry import Grid
from .store import Store
from .runner import sha, atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True); p.add_argument('--reference-gpkg',type=Path,required=True)
    p.add_argument('--reference-config',type=Path,required=True); p.add_argument('--reference-code',type=Path,nargs='+',required=True)
    p.add_argument('--raster',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); hashes={str(x):sha(x) for x in [a.reference_gpkg,a.reference_config,*a.reference_code]}
    with rasterio.open(a.raster) as ds,tempfile.TemporaryDirectory() as tmp:
        grid=Grid(ds.width,ds.height,1024,512)
        with Store(Path(tmp)/'replay.sqlite',{'purpose':'reference-validation-only'},len(grid)) as store:
            for i,w in enumerate(grid.windows()):
                path=a.cache/f'{i:04d}.json'; hashes[str(path)]=sha(path); d=json.loads(path.read_text())
                if tuple(d['window'])!=w: raise ValueError('Reference grid mismatch')
                rows=[]
                for r in d['candidates']:
                    g=shape(r['geometry']); owned=grid.owner(g.centroid.x,g.centroid.y)==i
                    if owned!=r['owned']: raise ValueError('Ownership parity failed')
                    rows.append({**r,'geometry':g,'owned':owned})
                store.commit_tile(i,rows,d['seconds'])
            store.stitch(.5)
            reference=gpd.read_file(a.reference_gpkg).set_index('candidate_id')
            count=0; affine=ds.transform; matrix=[affine.a,affine.b,affine.d,affine.e,affine.c,affine.f]
            for r in store.records():
                if r['candidate_id'] not in reference.index: raise ValueError('Candidate selection parity failed')
                expected=reference.loc[r['candidate_id']]
                # GeoPackage may promote Polygon to MultiPolygon or reverse rings.
                # Topological equality requires the same exact occupied geometry.
                if not affine_transform(r['geometry'],matrix).equals(expected.geometry): raise ValueError('Geometry parity failed: '+r['candidate_id'])
                if abs(r['confidence']-expected.confidence)>1e-12: raise ValueError('Confidence parity failed')
                count+=1
            if count!=len(reference): raise ValueError('Count parity failed')
            result={'passed':True,'retained':count,'windows':len(grid),'candidate_ids_masks_scores_equal':True,'reference_hashes':hashes}
            atomic_json(a.output,result); print(json.dumps({k:v for k,v in result.items() if k!='reference_hashes'}))


if __name__=='__main__': main()
