# Crown inference pipeline

Windowed DINOv3 instance-mask inference with centroid ownership, disk-backed stitching and verified GIS exports. This packages the improved Vancouver experiment; it does not establish accuracy on unlabelled Vancouver trees or certify unseen city-scale rasters.

Run from this repository with `python -m crown_pipeline`, in the environment described in [TRAINING.md](TRAINING.md) plus `geopandas pyogrio pyproj`. Set `CROWN_DINO` to the DINOv3 checkout. The pipeline currently loads the frozen ViT-S pilot model, not the ViT-L models in the results table. Model architecture/source and pretrained DINO initialization weights are external read-only dependencies; the trained full checkpoint remains required.

```bash
python -m crown_pipeline \
  --raster /path/to/verified_rgb_uint8.tif \
  --source-ecw /path/to/original.ecw \
  --run-dir /path/to/new_run \
  --checkpoint /path/to/checkpoint_002400.pth \
  --model-source-dir pilot_model \
  --dino-source-dir /path/to/dinov3 \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --preflight
```

Remove `--preflight` to infer. Add `--limit-tiles 3` for an explicitly incomplete smoke or `--time-budget-seconds 3600` for a bounded invocation. Repeat the same command without the limit to resume: committed windows do not repeat. Limits and disk reserve are invocation controls; changing inference settings, input bytes, checkpoint bytes, source code or software versions requires a new run directory. Budget stops return exit code 2. Other errors return nonzero and preserve committed tiles. Interrupts retain incomplete status; Linux kernel flock on a persistent lock file prevents concurrent writers and releases automatically when a process exits or is killed. Never unlink or replace run.lock. Remote-host, legacy or malformed metadata requires manual inspection; no automatic cross-host takeover is supported.

Defaults: native 1024-pixel windows, maximum stride 512, early mask-generation score threshold 0.5, cross-window mask IoU 0.5, seed 20261007. There is no resizing or implicit radiometric normalization. Window starts are balanced to cover the full raster, including images smaller than one window. Whole crown masks are assigned by nearest window centre at their centroids; ties go to the earlier row-major window. No clipping to ownership cells and no polygon unions. Greedy suppression compares each candidate to earlier retained masks, exempting only the same original source window. Suppressed source references are preserved.

Input must be a standalone raster with three selected uint8 RGB bands and a verified projected metre CRS. External `.msk`, `.aux.xml`, VRT/source or other dependencies are rejected so the run hash covers every pixel/validity input. Use `--bands R G B` to select another band order. North-up affine transforms only; rotated/sheared/geographic rasters are rejected. CRS is retained, never guessed. Validity comes from dataset masks for all three bands, **not black RGB values**. Entirely invalid windows are skipped. An instance touching any invalid pixel is discarded instead of exporting an invented cut crown; this conservative nodata policy can miss valid crowns near gaps. Nodata handling is part of run identity. Review gap boundaries on a new source.

State lives in `state.sqlite`: completed windows and raw WKB masks are atomic, checksummed transactions. Resume verifies SQLite integrity and each tile checksum. Derived stitching can restart without repeating inference. Geometries are held for the current window/local neighborhood; no whole-raster geometry dataframe is built. GeoPackage batches are limited to 256 records. Disk storage and window-index lists still grow with the run. The default 2 GiB free-space reserve is a stop threshold, not a promise of sufficient disk capacity.

Only a fully processed and verified run publishes `exports/`:

- `crowns.gpkg`: original projected CRS, one row per retained crown.
- `crowns.geojson` and `trees.csv`: WGS84 geometry with matching stable IDs.
- `grids.gpkg`: processing windows and ownership cells for seam review.
- `verification.json`: record/ID/geometry/bounds checks and output checksums.

Confidence, original source tile, contributing tile IDs, suppressed candidate IDs, source paths, checkpoint hash and edge flags accompany each tree. `manifest.json`, `preflight.json` and `status.json` capture identity, coverage estimates, elapsed invocation time and CUDA allocator peaks. An interrupted export remains in an `exports.partial-*` directory and is not a complete deliverable. Resume creates a fresh generation; clean abandoned partial directories only after review. A complete run rechecks published file hashes before returning success.

## Validation

```bash
python -m unittest discover -s tests -v
python -m crown_pipeline.replay --help
```

The replay command is explicit CPU-only validation against immutable experimental JSON windows and the reference GeoPackage. It checks ownership, retained candidate IDs, confidence and exact occupied geometries; it never silently imports old caches into a production run. Reference hashes are written with the result. Real CUDA smoke/resume and full-run validation are separate release checks.

Large new ECWs require verified CRS/band/validity metadata, lossless bounded-memory conversion, a small geographically representative smoke, disk/time estimates, and seam/edge review. Model box-shaped outlines, touching-crown errors and false positives remain model-quality limitations. A cleaner seam does not prove crown accuracy or true tree count.
