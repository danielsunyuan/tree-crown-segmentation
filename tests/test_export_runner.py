import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from crown_pipeline.runner import validate_raster, mask_candidates, FileGuard
from crown_pipeline.geometry import Grid
from crown_pipeline.store import Store
from crown_pipeline.export import export
from shapely.geometry import box,MultiPolygon


class ExportRunnerTests(unittest.TestCase):
    def test_external_mask_sidecar_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'rgb.tif'
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False):
                with rasterio.open(p,'w',driver='GTiff',width=16,height=16,count=3,dtype='uint8',crs='EPSG:3157',transform=from_origin(490000,5460000,.075,.075)) as ds:
                    ds.write(np.zeros((3,16,16),dtype='uint8'));ds.write_mask(np.full((16,16),255,dtype='uint8'))
            self.assertTrue(Path(str(p)+'.msk').exists())
            with rasterio.open(p) as ds:
                with self.assertRaisesRegex(ValueError,'external raster dependencies'):
                    validate_raster(ds,[1,2,3])

    def test_inflight_change_prevents_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint'; path.write_bytes(b'abc')
            guard=FileGuard([path]); guard.check()
            path.write_bytes(b'abcd')
            with self.assertRaises(ValueError): guard.check()

    def test_nonempty_export_readback(self):
        import pyogrio
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); raster=p/'rgb.tif'
            with rasterio.open(raster,'w',driver='GTiff',width=16,height=16,count=3,dtype='uint8',crs='EPSG:3157',transform=from_origin(490000,5460000,.075,.075)) as ds:
                ds.write(np.zeros((3,16,16),dtype='uint8'))
            with rasterio.open(raster) as ds,Store(p/'state.sqlite',{},1) as store:
                store.commit_tile(0,[dict(candidate_id=f'fixture_{i:03d}',source_tile=0,confidence=.9,geometry=(box(1,1,9,9) if i%2 else MultiPolygon([box(1,1,9,9)])),owned=True,clipped_edges=[],area_edge=False) for i in range(300)],.01)
                store.stitch(.5)
                result=export(store,ds,Grid(16,16,16,8),p,{'checkpoint_sha256':'abc','raster':str(raster)},None)
                self.assertEqual(result['records'],300)
                frame=pyogrio.read_dataframe(p/'exports/crowns.gpkg')
                self.assertAlmostEqual(frame.geometry.iloc[0].area,64*.075**2,places=6)
                self.assertEqual(frame.candidate_id.iloc[0],'fixture_000')
                self.assertEqual(set(frame.geom_type),{'MultiPolygon'})
                self.assertEqual(json.loads((p/'exports/crowns.geojson').read_text())['features'][0]['properties']['tree_id'],frame.tree_id.iloc[0])
    def test_masks_nodata_not_black(self):
        g=Grid(16,16,16,8); masks=np.zeros((2,16,16),dtype=bool)
        masks[0,1:4,1:4]=True; masks[1,8:12,8:12]=True
        valid=np.ones((16,16),bool); valid[9,9]=False
        rows=mask_candidates(masks,[.9,.8],valid,0,g)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['geometry'].area,9)

    def test_raster_validation_and_empty_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); raster=p/'rgb.tif'
            with rasterio.open(raster,'w',driver='GTiff',width=16,height=16,count=3,dtype='uint8',crs='EPSG:3157',transform=from_origin(490000,5460000,.075,.075)) as ds:
                ds.write(np.zeros((3,16,16),dtype='uint8'))
            with rasterio.open(raster) as ds:
                validate_raster(ds,[1,2,3])
                with Store(p/'state.sqlite',{},1) as store:
                    store.commit_tile(0,[],.01); store.stitch(.5)
                    result=export(store,ds,Grid(16,16,16,8),p,{'checkpoint_sha256':'abc','raster':str(raster)},None)
                self.assertEqual(result['records'],0)
                self.assertEqual(json.loads((p/'exports/crowns.geojson').read_text())['features'],[])
                self.assertTrue((p/'exports/crowns.gpkg').exists())
            with rasterio.open(raster,'r+') as ds: ds.crs='EPSG:4326'
            with rasterio.open(raster) as ds:
                with self.assertRaises(ValueError): validate_raster(ds,[1,2,3])


if __name__=='__main__': unittest.main()
