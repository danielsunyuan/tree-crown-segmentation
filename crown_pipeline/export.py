"""Bounded-batch GIS export; a completed generation appears only after verification."""
import csv
import hashlib
import json
import os
import uuid
from pathlib import Path
import geopandas as gpd
import pandas as pd
import pyogrio
from pyproj import Transformer
from shapely.geometry import box, mapping, shape
from shapely.affinity import affine_transform
from shapely.ops import transform

FIELDS=['tree_id','candidate_id','confidence','source_raster','source_ecw','source_tile','source_tiles',
        'suppressed_candidates','internal_tile_edge','area_edge','area_m2','checkpoint_sha256']


def export(store,ds,grid,root,identity,check=None,publication_check=None):
    root=Path(root); stage=root/('exports.partial-'+uuid.uuid4().hex); stage.mkdir()
    a=ds.transform; matrix=[a.a,a.b,a.d,a.e,a.c,a.f]
    native=lambda g: affine_transform(g,matrix)
    to_wgs=Transformer.from_crs(ds.crs,4326,always_xy=True).transform
    footprint=native(box(0,0,ds.width,ds.height))
    # Densify projected edges before geographic transformation to follow projection curvature.
    geo_footprint=transform(to_wgs,footprint.segmentize(10)).buffer(1e-8)
    gpkg=stage/'crowns.gpkg'; batch=[]; n=0; digest=hashlib.sha256()
    def flush():
        if batch:
            frame=gpd.GeoDataFrame(batch,crs=ds.crs)
            pyogrio.write_dataframe(frame,gpkg,layer='crowns',driver='GPKG',append=gpkg.exists(),promote_to_multi=True)
            batch.clear()
    with (stage/'crowns.geojson').open('w') as gj,(stage/'trees.csv').open('w',newline='') as cf:
        gj.write('{"type":"FeatureCollection","features":[\n')
        writer=csv.DictWriter(cf,fieldnames=FIELDS+['geometry_wgs84']); writer.writeheader()
        for r in store.records():
            if check and n%128==0: check()
            g=native(r['geometry']); geo=transform(to_wgs,g)
            if not g.is_valid or g.is_empty or not footprint.buffer(1e-7).covers(g) or not geo.is_valid or not geo_footprint.covers(geo): raise ValueError('Invalid or out-of-bounds export geometry')
            p=dict(tree_id=f'tree_{r["rank"]+1:09d}',candidate_id=r['candidate_id'],confidence=r['confidence'],
                   source_raster=identity['raster'],source_ecw=identity.get('source_ecw',''),source_tile=r['source_tile'],
                   source_tiles=json.dumps(r['source_tiles']),suppressed_candidates=json.dumps(r['suppressed_candidates']),
                   internal_tile_edge=int(bool(r.get('clipped_edges'))),area_edge=int(r.get('area_edge',False)),
                   area_m2=g.area,checkpoint_sha256=identity['checkpoint_sha256'])
            if n: gj.write(',\n')
            gj.write(json.dumps({'type':'Feature','properties':p,'geometry':mapping(geo)},separators=(',',':'),allow_nan=False))
            writer.writerow({**p,'geometry_wgs84':geo.wkt}); batch.append({**p,'geometry':g})
            digest.update((p['tree_id']+'\n').encode()); n+=1
            if len(batch)>=256: flush()
        gj.write('\n]}\n'); flush()
        if n==0:
            types={k:'object' for k in FIELDS}
            types.update(confidence='float64',area_m2='float64',source_tile='int64',internal_tile_edge='int64',area_edge='int64')
            frame=gpd.GeoDataFrame({k:pd.Series(dtype=t) for k,t in types.items()},geometry=gpd.GeoSeries([],crs=ds.crs),crs=ds.crs)
            pyogrio.write_dataframe(frame,gpkg,layer='crowns',driver='GPKG',geometry_type='MultiPolygon')
    # Streaming read-back checks preserve bounded geometry memory.
    expected=digest.hexdigest(); counts={}; hashes={}
    h=hashlib.sha256(); total=0
    with (stage/'trees.csv').open() as f:
        for row in csv.DictReader(f): h.update((row['tree_id']+'\n').encode()); total+=1
    counts['csv']=total; hashes['csv']=h.hexdigest()
    h=hashlib.sha256(); total=0
    with (stage/'crowns.geojson').open() as f:
        next(f)
        for line in f:
            line=line.strip().rstrip(',')
            if not line or line==']}': continue
            feature=json.loads(line); geo=shape(feature['geometry'])
            if not geo.is_valid or geo.is_empty or not geo_footprint.covers(geo): raise ValueError('Serialized geographic geometry invalid')
            h.update((feature['properties']['tree_id']+'\n').encode()); total+=1
    counts['geojson']=total; hashes['geojson']=h.hexdigest()
    h=hashlib.sha256(); total=0
    info=pyogrio.read_info(gpkg,layer='crowns')
    if raster_crs(info['crs'])!=raster_crs(ds.crs): raise ValueError('Serialized CRS mismatch')
    last_fid=0
    while total<n:
        if check: check()
        frame=pyogrio.read_dataframe(gpkg,sql=f'SELECT * FROM crowns WHERE fid > {last_fid} ORDER BY fid LIMIT 256',sql_dialect='SQLITE',fid_as_index=True)
        if frame.empty: raise ValueError('Serialized GeoPackage ended before expected count')
        last_fid=int(frame.index[-1])
        for row in frame.itertuples():
            if not row.geometry.is_valid or row.geometry.is_empty or not footprint.buffer(1e-7).covers(row.geometry): raise ValueError('Serialized projected geometry invalid')
            h.update((row.tree_id+'\n').encode()); total+=1
    counts['gpkg']=total; hashes['gpkg']=h.hexdigest()
    if any(v!=n for v in counts.values()) or any(v!=expected for v in hashes.values()): raise ValueError('Serialized records do not match')
    # Bounded processing and ownership grids, useful for QGIS seam inspection.
    for layer,geom_fn in [('processing_windows',grid.window),('ownership_cells',grid.cell)]:
        for start in range(0,len(grid),256):
            if check: check()
            rows=[dict(tile_id=i,geometry=native(box(*geom_fn(i)))) for i in range(start,min(start+256,len(grid)))]
            pyogrio.write_dataframe(gpd.GeoDataFrame(rows,crs=ds.crs),stage/'grids.gpkg',layer=layer,driver='GPKG',append=start>0)
    verification={'records':n,'counts':counts,'ids_match':True,'valid_geometries':True,'within_source':True,'native_crs':str(ds.crs),'complete':True}
    from .runner import sha
    verification['file_sha256']={p.name:sha(p) for p in stage.iterdir() if p.is_file()}
    (stage/'verification.json').write_text(json.dumps(verification,indent=2))
    if publication_check: publication_check()
    if (root/'exports').exists(): raise FileExistsError('Published exports already exist; inspect status rather than overwrite')
    os.rename(stage,root/'exports')
    return verification


def raster_crs(value):
    from pyproj import CRS
    return CRS.from_user_input(value)
