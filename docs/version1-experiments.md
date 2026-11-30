# V1 fixed-query ablation and prompt swap

Run these from the MedMeasure checkout on PACE ICE. Both jobs use the existing
`.venv-v1`, audited manifests, KiTS23 volumes, and pinned MedVision-V0 weights in
`$WORK/hf-cache`. The launcher assumes `$WORK` is the checkout's parent. Set
`MEDMEASURE_WORK` if your data and model cache live elsewhere.

```bash
mkdir -p logs
sbatch --time=01:00:00 cluster/ice-v1-experiments.sbatch fixed-query smoke
sbatch --time=01:00:00 cluster/ice-v1-experiments.sbatch prompt-swap smoke
```

Each smoke job uses four slices per split and one epoch. It validates the
pipeline. Submit full jobs after checking that both smokes produce summaries.

```bash
sbatch cluster/ice-v1-experiments.sbatch fixed-query full
sbatch cluster/ice-v1-experiments.sbatch prompt-swap full
```

Both full jobs default to ten epochs, select a checkpoint by validation loss,
then evaluate on held-out patients. Outputs are in
`$WORK/runs/v1-EXPERIMENT-PROFILE-JOB_ID/`. Start with `summary.json`.
`predictions.jsonl` contains per-slice results, `masks/` contains the binary
predictions, and `overlays/` shows up to eight slices. Green is the reference
contour and magenta is the prediction. The prompt experiment saves a separate
prediction and overlay for each prompt on each selected slice.

## Fixed-query ablation

The experiment supplies zeros to the existing query LayerNorm, making its
learned bias the shared tumor embedding. It preserves the decoder layers and
parameter count. Training uses the original seed, train and validation rows,
BCE plus Dice loss, optimizer, and checkpoint selection. Evaluation uses the
same predicted-mask ellipse fitting and all 3,179 official test slices. The
historical-disjoint slice subset is also reported.

The launcher uses `$WORK/v1-features` if the original cache is complete.
Set `MEDMEASURE_V1_FEATURE_CACHE` for a different cache location. If no complete
cache is available, the job extracts frozen features on demand each epoch,
which can substantially increase wall time. For a complete but incompatible
cache, use the correct cache or set `MEDMEASURE_V1_FEATURE_CACHE=none` to
explicitly run without a cache. The original V1 extraction sources are unchanged.

A full ten-epoch run automatically pairs fixed-query results with the saved
contextual-query V1 predictions. It reports MAE and MRE on each model's
successful fits and on the common-success rows, as well as the strict <10% MRE
rate across all slices, including failures. This measures the contribution of the
VLM-derived query, which can contain scan-specific information.

## Same-image prompt swap

One shared mask decoder trains on the tumor and cyst mask for each paired
training slice. The CT image and the decoder's visual feature maps are shared
between prompt variants. The frozen VLM provides a separate query for each
prompt, and the decoder optimizes the mean of the two segmentation losses.
No tumor-vs-cyst labels enter the backbone. When the original V1 cache is
complete, the launcher reads its image maps and tumor queries for the paired
training and validation slices and computes only the cyst queries. The cache
covers training and validation, so evaluation still computes both queries.
Paired features are held in CPU RAM for the duration of the job and reused
across epochs. Without a complete V1 cache, the launcher computes both queries.

The local pinned manifests and masks yield 1,010 training slices across 98
patients, 100 validation slices across 22 patients, and 377 test slices across
41 patients with both labels present on the same slice. The jobs derive these
subsets from the official audited splits. This is a target selection experiment
on co-present lesions in KiTS23.

The primary measure is the fraction of slices where **both** predictions have
higher Dice with their requested reference mask than with the other reference
mask. Ties and empty predictions fail this criterion. The report includes a
patient-weighted version, all four prompt/reference mean Dice scores, and how
often any predicted pixel changed. Any pixel change alone can include changes
unrelated to the requested target.

## Recover an interrupted job

Resume from the last completed epoch with a new job. Use the same smoke/full
profile and training feature source. The paired prompt job rebuilds its
in-memory features on restart, reading tumor features from the V1 cache if
the run used it.

```bash
sbatch cluster/ice-v1-experiments.sbatch fixed-query full \
  --resume "$WORK/runs/v1-fixed-query-full-TRAIN_JOB_ID/last.pt"
```

If training completed and evaluation was interrupted, rerun evaluation using
the saved `best.pt` beside `last.pt`.

```bash
sbatch cluster/ice-v1-experiments.sbatch prompt-swap full \
  --checkpoint "$WORK/runs/v1-prompt-swap-full-TRAIN_JOB_ID/best.pt"
```
