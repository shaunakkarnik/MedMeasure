# Continuity

- **V1 fixed-query ablation completed on ICE.** User-provided summary for
  `7411768` shows 10 epochs (selected epoch 3), 1h 46m elapsed, and all 3,179
  test slices scored against saved contextual V1. Fixed-query gained 3.93
  percentage points below 10% error and had higher mean relative error on the
  full set. Fixed-query GPU smoke confirmed V1 feature-cache reuse.
- **V1 prompt-swap completed on ICE.** User-provided summary for `7411769`
  shows 44m 45s elapsed and ten epochs (selected epoch 5). Both prompts
  favored their requested target on 185/377 test slices across 41 patients
  (49.1% slice-weighted, 29.3% patient-weighted) and 17/62 historical-disjoint
  slices. Both full runs and Slurm logs are downloaded under `runs/` and
  `logs/`. Prediction rows, mask paths, and best checkpoint hashes match
  local metadata. The completed prompt-swap recomputed both queries. Cache
  reuse for future submissions was checked locally with
  synthetic features and a real paired slice. [PACE runbook](docs/version1-experiments.md).
- **Final V2 evaluation completed.** ICE array `7162509` merged and produced
  the four-method comparison for 3,179 test slices and the 825-slice
  historical-disjoint subset. [Saved ICE summary](results/v2-aligned-test-7162509/summary.json).
  The reported evaluator, adapter, V1 predictions, and test manifest hashes
  match local files. V2 row-level predictions remain on ICE.
- Selected epoch-3 checkpoints are `runs/v2-7087274/best.pt` (text) and
  `runs/v2-7087275/best.pt` (joint). CPU setup job `7140637` prepared the
  pinned benchmark environment and model exports. Training checkpoint contracts
  depend on the runtime sources from `14e92dd`. The final evaluation records
  the execution script and adapter hashes for all shards.
- On ICE, the checkout lives at `$WORK/MedMeasure` beside `data/medvision`,
  `audit`, `hf-cache`, `models`, and `runs`. The merged comparison is at
  `$WORK/runs/final-comparison-7162509/`. [Evaluation runbook](docs/version2-aligned.md).
- The [results index](results/README.md) links the historical baseline, saved
  V1 predictions and paired analysis, and earlier V2 runs to their evaluators.
  [Project plan](docs/project-plan.md).
