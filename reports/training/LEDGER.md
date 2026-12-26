# DINOv3 crown improvement: experiment ledger

Started 2026-12-24. Numbers are validation (213 tiles, 3,566 crowns) unless stated. AP uses a 300-detection cap; P/R/F1 at IoU 0.5, score 0.5.

## Rules
- Train 3,407 / validation 213 / locked test 146 tiles, frozen in `split.json`. Smallest gaps: train-val 57 m, train-test 500 m, val-test 30 m.
- The other 206 supplied test tiles are unused because they lie within 20 m of validation.
- Test aggregates for the three earlier checkpoints were already seen before this program. `lib.records('test')` refuses to load until release.
- Existing checkpoints, labels and imagery are read-only. New files stay in this directory.
- Compare with 1 km block bootstrap. Validation is reused for selection, so its gains are optimistic.

## Results
| ID | Change | AP | AP50 | AP75 | P | R | F1 | Decision |
|---|---|---|---|---|---|---|---|---|
| base_x1 | single_layer_long 020000 at native scale | 20.84 | 47.00 | 15.67 | .510 | .523 | .516 | Baseline, matches the earlier report |
| base_x1.5 | Same weights, 1.5x input | 18.45 | 43.75 | 12.61 | .454 | .520 | .485 | Worse alone. Recall for 2-5 m2 rises .268 to .439, 60+ m2 falls .832 to .667 |
| base_x2 | 2x input | 13.88 | 35.18 | 8.26 | | | | Rejected |
| base_x2_d600 | 2x input, 600 detections | 13.88 | 35.18 | 8.26 | | | | Same as base_x2 under the 300-cap AP |
| base_x3 | 3x input | 5.50 | 16.80 | 1.82 | | | | Rejected |
| base_g0.05 | Resample to 0.05 m | 17.68 | 42.15 | 12.12 | | | | Rejected |
| snap lasso (4 settings) | Closed min-cost contour | 18.97-20.63 | 45.87-46.88 | 12.47-15.62 | | | .506-.515 | Rejected, below untouched masks |
| snap watershed (2) | Gradient watershed in a band | 19.03-19.95 | 45.90-46.37 | 11.52-14.17 | | | .507-.510 | Rejected |
| smooth 0.3 m | Gaussian outline smoothing (snapping control) | 20.90 | 47.04 | 15.99 | | | .517 | Candidate, tiny gain, not significance-tested |
| fuse all2 | x1 + x1.5 union, mask IoU .5 | 21.54 | 48.67 | | | | .536 at score .7 | Candidate, unproven: cross-fitted F1 .5350 vs .5239, +.011 [-.001, +.024] |
| containment .6/.75 | Drop nested masks, any fusion | lower in all 14 pairs | | | | | | Not used for AP. Cuts splits |
| smoke_u4 | 200 steps, last 4 blocks tuned, GSD jitter, colour; eval at 0.06 m | 21.02 | 47.77 | 15.73 | .475 | .555 | .512 | Smoke test only |
| u4_jit step 2000 | Same recipe, batch 4; eval at 0.06 m | 23.30 | 52.59 | 17.19 | .475 | .610 | .534 | Best so far, kept as `runs/u4_jit/step_002000.pth`. Best-threshold F1 .556 at .6 |
| u4_jit step 4000 | Same run | 24.30 | 53.24 | 18.64 | .465 | .617 | .531 | Highest AP so far, kept as `step_004000.pth`. F1 at .5 is flat against step 2000; merges 316, splits 398 |
| u4_jit step 6000 | Same run, resumed at 4,522 | 24.88 | 54.60 | 19.37 | .501 | .617 | .553 | Best so far, kept as `step_006000.pth`. Merges 274, splits 375 |
| u4_jit step 8000 | Same run, resumed at 6,593 | 24.75 | 54.30 | 19.51 | .495 | .624 | .552 | Level with step 6000, kept as `step_008000.pth`. Merges 252, splits 357 |
| u4_jit step 10000 | Same run, finished | 24.89 | 54.22 | 19.59 | .499 | .618 | .552 | Level with step 6000: F1 -.001 [-.008, +.005]. Kept as `step_010000.pth`. Merges 277, splits 342 |
| u0_jit step 2000 | Frozen DINO, otherwise the same recipe | 22.03 | 50.41 | 16.23 | .479 | .586 | .527 | Tuned minus frozen at step 2000: F1 +.007 [-.003, +.017], AP +1.27. Merges 235, splits 427 |
| u0_jit step 4000 | Same run | 22.25 | 49.86 | 16.75 | .450 | .592 | .511 | Rejected. Tuned minus frozen: F1 +.019 [.009, .030], AP +2.05. Step 4000 vs 2000: -.016 [-.022, -.010]. Merges 255, splits 476. Stopped early, just after step 4000 (planned 6000) |

## Findings
- Mask grid oracle: ground truth through 28x28 scores AP 98.97 and 30 cm boundary IoU .878. The model scores .237 on matched crowns, so grid size is not the limit.
- Baseline recall by crown area: under 2 m2 .049, 2-5 .268, 5-10 .544, 10-25 .637, 25-60 .717, over 60 .832.
- Overlays opened: 145, 160, 123, 59, 152, 103, 54, 44. Seen: missed saplings and shrub rows, nested masks in dense canopy, square-cornered masks (44), missed open woodland (145).
- Validation labels mix detailed outlines and coarse polygons, so boundary scores have a label-noise ceiling.
- Cross-fitted F1 uses 5 easting bands: settings are picked on four and scored on the fifth. Base with threshold only is .5239.
- Running GPU mining beside training roughly doubled step time, so mining now runs on CPU.
- u4_jit step 2000 vs baseline F1: +.018 [.002, .034] at score .5; +.032 [.016, .048] at each model's best threshold (picked on validation, so optimistic). Recall 2-5 m2 .268 to .520, 5-10 m2 .544 to .649. Merges 327 to 239, but splits 301 to 419 and count error 6.18 to 7.63.
- Step-2000 overlays: 152 and 123 clearly better, 145 still poor (2 of 36). On 62, 61, 107 many unmatched small predictions sit on visible garden shrubs, so some may be unlabelled vegetation.
- Missed-label mining, 100 training tiles, score >= .75, label overlap < .1 (smoke_u4): 68 candidates. Visual review by Claude: 25 provisional, 38 review, 5 rejected. Files: `labels/provisional_r1/`. **Not human verified, not used in training.**
- Those tiles hold 9,279 labels, so the 25 clear misses are about 0.3%. More mining at this confidence is not worthwhile; lower-confidence misses were not measured.
- Errors at score .6 (`errors.py`), base to u4_jit step 2000: labels with no candidate (<.1 IoU) 1,237 to 1,035; off-label predictions (<10% overlap) 536 to 799. At score .3, step 2000 has only 496 labels with no candidate, so many crowns are found but scored low.
- Audit of 48 random off-label predictions of 799 (step 2000, validation, `labels/audit_offlabel_val.json`): 16 tree-like, 27 shrub or unclear, 5 wrong or poor. One visual reviewer (Claude), not human verified. Precision is probably understated, and shrub labelling is ambiguous. Validation labels and official scores stay unchanged; the audit is not used for training.
- Flip consensus (step 2000, `views.py`, `logs/views_s2_flip.log`): score = mean over the normal and flipped view, an unseen view counting 0, IoU .5. Cross-fitted F1 .5688 vs .5526 for one view, +.016 [.008, .023]. All five folds chose pure averaging and score .6. Costs two inferences per window. Leading postprocessing candidate; repeat on the final checkpoint.
- Scale views (step 2000, `logs/views_s2.log`), cross-fitted F1 against one 0.06 m view (.5526): + flip .5688 [+.008, +.023]; + 0.09 m .5628 [.000, +.020]; + 0.04 m .5535 [-.009, +.011]; all four .5654 [+.002, +.022]. Decision: keep the flip pair. Averaging in 0.09 m gave higher AP (up to 24.25 vs 23.71 for the flip pair) but not higher cross-fitted F1. 0.04 m rejected.
- `u4_jit` paused at 6,593 and resumed. `u0_jit` is requeued behind it. Flip averaging on step 6000: `logs/views_s6.log`.
- Flip averaging repeated on u4_jit step 6000 (`logs/views_s6.log`): cross-fitted F1 .5829 vs .5645 for one view, +.018 [.011, .026]. All folds chose averaging, IoU .4, score .6. Adopted as the working postprocessing. `headline.py` compares it with the original model.
- `u4_jit` has plateaued: step 8000 vs 6000 F1 -.001 [-.009, +.006].
- Seam test (`tiled.py`, 1024 px windows, stride 512, step 6000) running on CPU: `logs/tiled_s6.log`, then `logs/seams_s6.log`.
- **Working setup vs original model, both at score .6** (step 6000, flip average, IoU .4): F1 .583 vs .524, +.059 [.043, .073]. P .597 vs .581, R .570 vs .477, merges 194 vs 259, splits 154 vs 180, count error 5.76 vs 6.33, boundary IoU .274 vs .239. Checkpoint and settings were chosen on validation, so this is optimistic until the locked test.
- **Seam test at 1024 px is INVALID** (`logs/seams_s6.log`): every validation tile is one window at 0.06 m, so no seam existed and all policies tie. Do not cite it as seam evidence. Rerun with 512 px windows.
- `u4_jit` finished. Steps 6000, 8000 and 10000 cannot be told apart on F1, so step 6000 stays the working checkpoint. `u0_jit` started 2026-12-24 21:46 to separate DINO tuning from resolution jitter.
- Habitat clusters (`habitat.py`, k-means 8 on frozen DINO features, training tiles only; `habitat_k8.npz`), step 6000 flip average at .6. Cluster 7 (mixed: sparse woodland, orchards, water, crop rows): 4.9% of training tiles, validation F1 .359 (P .524, R .273; 11 tiles, 161 crowns). Cluster 4: 9.9%, F1 .500. Others with more than one validation tile: .572-.652. Cluster 2 is 19.4% of training but has one validation tile, so validation says almost nothing about that habitat.
- Cutoff tests on the flip average, cross-fitted: separate cutoff for crowns under 5 m2 .5844 vs .5808, +.004 [.0004, .007], **not adopted** (tiny, many settings tried, and it depends on the unresolved shrub question). Tile-relative cutoff .5809, no gain.
- Viewed 9 random training tiles each from clusters 7 and 4 (`overlays/train_cluster{7,4}.png`): labels look usable, but cluster 7 mixes several land covers, so oversampling it is not a clean woodland test. Not run.
- `train.py` and `lib.load` accept `--arch vitb16` (local weights). Heads and pyramid carry over except the four first projections.
- Resource lesson: after its first validation, training holds about 10 GB of GPU memory, and a second GPU job then slowed both several-fold (likely driver paging). No side jobs on the GPU during training. `train.py` now empties the cache after validation (applies to runs started later). Windowed inference was slowed mainly by masks scoring under .3, so `tiled.py` drops them; its AP is therefore not comparable.
- Tuning the last 4 DINO blocks helps under this recipe: at step 4000 it beats the frozen version on F1 and AP. One seed each. Next: ViT-B/16 with the last 4 blocks tuned.
- `b4_jit` started: ViT-B/16, last 4 blocks tuned, 10,000 steps. Pyramid input projections start fresh; the rest warm-starts from the same checkpoint as `u4_jit`. Memory check: peak 3.7 GB on the most crowded tiles at batch 4.
- User pause: `b4_jit` stopped at step 29 (no validation), and the 512 px seam test lost its progress because it saved only at the end. After the resume, `b4_jit` restarted from step 0 and `tiled.py` now saves after every tile.
- `b4_jit` second launch exited with code 1 within about a minute, before step 100, with no traceback (`logs/b4_jit_failed0.log`, `runs/b4_jit_failed0`). Cause unknown. A CUDA test passed, and the same command then ran past 100 steps (`b4_diag`, ended by a 90 s timeout; .78 s per step including startup, peak 3.7 GB). Relaunched from step 0 with `-X faulthandler`, and the exit code is now logged.
- Vancouver M6 qualitative check started on CPU (`run_vanc.sh`, `logs/vanc.log`): original model at 0.075 m, and step 6000 with flip averaging at 0.06 m. `vancouver/*.json` caches all candidates; `vanc_merge.py` applies the seam policy later and `vanc_view.py` draws the comparison. No independent labels, so no accuracy numbers will come from it.
- Vancouver M6 overlays opened (`overlays/vanc_{a,b,z1,z2,z3,z4}.png`; left raw, red original, cyan step 6000 with flip averaging; both score .6, owned windows, IoU .5). Counts 94 vs 146, under 5 m2 6 vs 33: **counts are not accuracy; no independent labels.** Seen: a street tree the original cut off square is outlined whole (z2), hedge outline follows the edge better (z3), more shrub-row detections (z4, unresolved shrub question). Worse: irregular fragments over a large crown (z1).
- Source of those overlaps: 7 pairs with >=25% of the smaller mask covered; 5 come from the same window, 2 from different windows. The large z1 fragment is a different-window pair (61% covered, IoU .23), which IoU .5 suppression misses. Candidate rule: cross-window containment (`seams_cross.py`), to be judged on the labelled 512 px seam cache.
- `b4_jit` (ViT-B) step 2000, score .5, one view: AP 23.83, AP50 52.43, AP75 18.45, P/R/F1 .496/.593/.540, merges 367, splits 302. Against `u4_jit` step 2000: F1 +.006 [-.005, +.015], **not separable**; more merges (367 vs 239), fewer splits (302 vs 419), slightly lower recall in every size class from 2 to 60 m2. Against the working checkpoint (`u4_jit` 6000): -.013 [-.024, -.004]. Decision: continue; the matching-step comparison at 4000 and 6000 decides. Kept as `runs/b4_jit/step_002000.pth`. One seed.
- `l4_sat` (ViT-L, SAT-493M weights) step 10,000: AP 24.71, F1 .544. Against `u4_jit`: F1 -.008 [-.019, +.002], not separable.
- `l4_web` (ViT-L, LVD-1689M weights) step 10,000: AP 26.09, F1 .569. Against `u4_jit`: F1 +.017 [.004, .032]. Against `l4_sat`: +.025 [.013, .039]. **New best single-view model.** One seed each, selected on validation.
- OAM-TCD: the published `lat` and `lon` columns are swapped in all 4,608 tiles (checked against each tile's map bounds). With at most 2% grouped canopy, 2,929 train crops and about 45,200 trees remain before the black-edge filter. Not trained on yet.
