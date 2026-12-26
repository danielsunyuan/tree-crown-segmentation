# Tree crown segmentation

Finds and outlines individual tree crowns in aerial imagery. A DINOv3 backbone feeds a Mask R-CNN, trained on one RTX 2080 Ti (11 GB) and run over whole city areas to produce GIS layers.

![Predicted crowns over Vancouver](visuals/vancouver_m6/crown_overview.png)

*Predicted crowns from the October pilot model. This area has no independent labels, so the picture shows output, not accuracy. Imagery: City of Vancouver, 2022. Contains information licensed under the [Open Government Licence – Vancouver](https://opendata.vancouver.ca/pages/licence/).*

## Results

Validation: 213 tiles, 3,566 labelled crowns. Every run uses the same data, split, seed and training recipe.

| Backbone | DINOv3 weights | Tuned blocks | Steps | Mask AP | AP50 | F1 |
|---|---|---|---|---|---|---|
| ViT-S | web | none | 4,000 | 22.25 | 49.86 | .511 |
| ViT-S | web | last 4 | 10,000 | 24.89 | 54.22 | .552 |
| ViT-B | web | last 4 | 2,000 | 23.83 | 52.43 | .540 |
| ViT-L | satellite | last 4 | 10,000 | 24.71 | 54.68 | .544 |
| **ViT-L** | **web** | **last 4** | **10,000** | **26.09** | **56.90** | **.569** |

- **Web weights beat satellite weights** on the same ViT-L: F1 +.025, 95% interval [.013, .039].
- **ViT-L beats ViT-S:** F1 +.017 [.004, .032].
- **Tuning the last four blocks beats a frozen backbone:** F1 +.019 [.009, .030] at step 4,000.

Intervals come from resampling 1 km blocks, because neighbouring tiles are not independent. The frozen and ViT-B runs were stopped early, so compare them only at matching steps.

**Limits.** Each result is one seed. Models were chosen on validation, so these scores are optimistic. The 146-tile test set stays locked in code until release. Some shrubs and hedges are labelled inconsistently, which lowers measured precision.

All scores are in [results.json](reports/training/results.json), and every experiment, including the rejected ones, is in the [ledger](reports/training/LEDGER.md).

## How it works

```mermaid
flowchart LR
  A[Aerial tile] --> B[Crop at a random<br/>4 to 12 cm resolution]
  B --> C[DINOv3<br/>last 4 blocks tuned]
  C --> D[Feature pyramid<br/>4 scales]
  D --> E[Mask R-CNN<br/>boxes and masks]
  E --> F[Windowed inference<br/>and stitching]
  F --> G[GeoPackage, GeoJSON, CSV]
```

| Part | What it does |
|---|---|
| [`crown_training/`](crown_training) | Training, evaluation, OAM-TCD conversion and a resumable GPU queue. Start with [docs/TRAINING.md](docs/TRAINING.md) |
| [`crown_pipeline/`](crown_pipeline) | Resumable tiled inference with verified GIS exports. See [docs/INFERENCE.md](docs/INFERENCE.md) |
| [`pilot_model/`](pilot_model) | Model definition of the October pilot, which the inference pipeline loads |
| [`reports/`](reports/training) | Scores and the experiment ledger behind the claims above |

## Next experiment

Does pretraining on [OAM-TCD](https://huggingface.co/datasets/restor/tcd), a worldwide CC BY 4.0 data set, help? An earlier 300-step pilot gained 1.11 mask AP over a matched control on eight Ontario crops (37 crowns), short of the 2-point bar set for adopting it. The full-length version is prepared, with a control that gets the same number of extra steps without the new data. It has not been run.

Source imagery, labels and model weights are not in this repository. All pictures in `visuals/` use City of Vancouver 2022 imagery under the licence credited above.
