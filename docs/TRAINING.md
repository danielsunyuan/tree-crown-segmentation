# Training

Needs Python 3.11+, PyTorch, [Detectron2](https://github.com/facebookresearch/detectron2), a [DINOv3](https://github.com/facebookresearch/dinov3) checkout with its weights in `models/`, and `opencv-python rasterio pycocotools pyarrow shapely`.

## Set up

| Variable | Contents |
|---|---|
| `CROWN_DATA` | `coco/annotations/{train,eval,test}.json` and `data/{training,evaluation,test}/images/` |
| `CROWN_DINO` | DINOv3 checkout |
| `CROWN_WORK` | Everything written by training, plus `raster_index.json` (each tile's transform and bounds) |
| `CROWN_GPU_RUNNER` | Optional. A script that holds a machine-wide GPU lock while it runs a job file |

The split is frozen in `crown_training/split.json`. `records('test')` refuses to load until `TEST_UNLOCKED` exists in `CROWN_WORK`.

## Train and evaluate

The recipe behind the best result:

```bash
python -m crown_training.train vitl_web --init pilot.pth --arch vitl16 --unfreeze 4 \
  --gsd 0.04 0.12 --size 768 --batch 4 --color --eval-scale g0.06 --workers 6 --iters 10000
python -m crown_training.evaluate vitl_web --flip
```

- `--init` is the checkpoint to start from. If its backbone differs from `--arch`, only the matching pyramid and head weights are reused. If it is the same, everything is.
- `pilot.pth` is the 20,000-step ViT-S model from the October comparison. It is not in this repository.
- `--gsd LO HI` picks a random ground resolution for each crop, in metres per pixel.
- Validation runs every 2,000 steps and keeps `best.pth` and `last.pth`. `kill -TERM $(cat RUN/pid)` saves and exits; `--resume` continues. The order of training images is reseeded on resume, so a resumed run is not bit-identical.
- ViT-L at batch 4 peaked at about 9.2 GB and took about 2.5 hours for 10,000 steps on an RTX 2080 Ti.

## Queue

Copy the jobs you want from `crown_training/jobs/` into `CROWN_WORK/queue/`, then:

```bash
python -m crown_training.queue go      # also: stop, status
```

Jobs run in filename order. Finished jobs are skipped, stopped jobs resume, and a failure stops the queue.

## OAM-TCD pretraining

```bash
hf download restor/tcd --repo-type dataset --include "data/train-*" --local-dir oam_parquet
python -m crown_training.prepare_oam oam_parquet "$CROWN_WORK/oam"
```

- OAM-TCD outlines touching trees as one group. Crops with more than 2% grouped canopy are dropped, so the model is not taught that those trees are background.
- Its `lat` and `lon` columns are swapped. The converter corrects this and checks every tile against its map bounds.
- Tiles in Victoria, Australia are left out, because the validation and test tiles are there.
- Jobs 40 and 50 pretrain and then continue on the main data. Job 60 is the control.

## Tests

```bash
CROWN_DINO=/path/to/dinov3 python -m unittest tests.test_training -v
```

They run on CPU in about a minute with made-up images and random weights, and cover both training stages, stop and resume, evaluation, the queue and the converter. They do not reproduce the scores.

## Differences from the original runs

The results came from a working folder on the training machine. `crown_training` is that code with paths moved into settings, automatic formatting, and a rewritten queue. The published scores have not been re-run from this package.
