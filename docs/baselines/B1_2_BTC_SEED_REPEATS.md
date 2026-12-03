# B1.2: Paired BTC batch-size seed confirmation

Prespecified on 3 December 2026 after [B1.1](B1_1_BTC_OPTIMIZATION.md), before observing full-data results for seeds 20261120/20261121. The first seed improved from 17.89% to 24.08% validation Tetrads when global batch changed from 128 to 16. This experiment checks whether that direction repeats; it does not tune another hyperparameter or establish corpus generalization.

The returned GPU matrix is now independently verified. Both additional seeds favor batch 16: mean validation Tetrads **25.00% versus 17.32%**, a paired gain of **7.68 percentage points**. Including the historical pair gives **24.70% versus 17.51%** across three seeds. Retain batch 16 as the current BTC recipe for subsequent Stage B experiments. See [verified results](#verified-gpu-repeat-results).

## Fixed four-job matrix

| Execution order | Seed | Recipe | Global batch / microbatch | Train monitoring |
|---|---:|---|---|---|
| 1 | 20261120 | BTC batch 128 | 128 / 16 | Off, matching B1 |
| 2 | 20261120 | BTC batch 16 | 16 / 16 | Each epoch, matching B1.1 |
| 3 | 20261121 | BTC batch 128 | 128 / 16 | Off, matching B1 |
| 4 | 20261121 | BTC batch 16 | 16 / 16 | Each epoch, matching B1.1 |

The plan is [btc-b12-seeds.json](../../configs/baselines/btc-b12-seeds.json). It references the original [batch-128 config](../../configs/baselines/btc-b1-guitarset.json) and [batch-16 config](../../configs/baselines/btc-b11-guitarset-batch16.json). Per-job configs are generated under the run folder, changing only seed; no four additional permanent recipe files are needed. The coordinator rejects duplicate/invalid seeds, reusing seed 20261119 as a new job, and undeclared differences between the two templates.

Both recipes retain their 100-epoch maximum, patience 10, initial LR 0.0001, Adam settings, eight-layer BTC, flat 170 outputs, dropout, natural shuffling, 108-frame windows and validation-only strict-best Tetrads selection/LR rule. Global batches 128/16 still imply 6/47 updates per full epoch, with the final partial batch included. Every job starts fresh; the second recipe of a seed must have the same initial-weight hash as its partner. A seed's two conditions have the same source/cache/runtime/device identity.

Reuse the frozen GuitarSet player split and CQT: 240 training recordings from players 00–03, 60 development-validation recordings from player 05, no player 04, and training-only normalization. There is no new corpus, augmentation, weighting, vocabulary, smoothing, optimizer rule or model substitution. Keep supported-label supervision and raw-reference duration scoring as declared in B1/B1.1.

## Confirmation versus historical description

The coordinator writes two summaries:

- **additional_only** uses only the two new matched seeds. This is the prospective confirmation set and the first summary to interpret.
- **including_historical** includes the verified seed-20261119 pair plus the new pair for each seed. That first seed informed recipe selection, so this three-seed summary is descriptive rather than three independent confirmatory repeats.

The historical pair is read from committed verified reports; its checkpoints are not downloaded or retrained. Report hashes normalized to LF are retained in the group identity. Original runtime/source provenance remains in those reports; the group manifest records the current runtime for the new pairs. If these differ, do not present the historical mixture as one uniform execution environment.

For each recipe and metric, report the mean and sample standard deviation using the n−1 denominator. For each seed, subtract batch-128 from batch-16, then report the mean/sample standard deviation and positive/tied/negative counts of those paired deltas. Values in JSON/CSV are proportions; multiply scores and deltas by 100 for percentages/percentage points. Never report only the best seed.

Primary remains pooled-duration Tetrads. Root/MajMin/Triads and supported gold-interval pooled complete-chord accuracy are secondary diagnostics. The latter is explicitly oracle-boundary classification, not event-boundary prediction or teacher E. Per-quality results and raw per-song predictions stay in each sealed job. Do not replace these with a mean of per-song scores.

Two new seeds quantify initialization/optimization variation on the same exposed validation player; they do not create independent songs, a clean test set, published-benchmark parity or statistical significance. The two recipes differ in update frequency and stopping/exposure, so this is a training-recipe comparison rather than a matched-compute architecture ablation.

## Execution, ownership and interruption behavior

The entry point is [b03_btc_guitarset_seed_repeat.ipynb](../../notebooks/baselines/b03_btc_guitarset_seed_repeat.ipynb), backed by `python -m acr.experiments.baselines.btc_repeat`. It calls the existing BTC trainer CLI for every profile and training stage in separate processes. Each job has its own config, profile and checkpoint; no updated profile weights are used as training initialization.

The repeat-group manifest binds the plan, recipe templates, code revision/source hashes, cache identity, runtime/device and historical report hashes. Completed child stages are reused only after their identities and every sealed artifact pass validation. The completed group seals its configs, summaries and all child artifacts as well. A changed or damaged file is rejected.

An interruption between completed stages can continue with those stages reused. An incomplete profile/training stage is preserved and rejected: no model-checkpoint resume is implemented. The trainer does not save a restorable optimizer/RNG continuation state. Preserve evidence and choose a fresh run tag if a model stage was interrupted or source/config/cache/device changed. Do not delete an incomplete stage to disguise a fresh run as resumed training.

Train monitoring is deliberately unchanged. Its measured overhead was 69.7% of B1.1 elapsed time; the new candidate repeats retain that diagnostic for comparability. Per-job metrics.json contains total elapsed time, while candidate histories and selected training_metrics.json retain monitor time. CSV/summary rows expose selected/total optimizer updates, epochs and window presentations; inspect raw job timings before comparing cost. Total elapsed time is not pure GPU optimizer throughput. These four jobs run sequentially on one CUDA device.

## Kaggle steps

1. Import b03 as a new notebook, enable Internet, select a CUDA GPU and start at setup. Keep the plan and both recipe templates unchanged. Existing b01/b02 notebooks remain their original conditions.
2. Keep a fresh RUN_TAG, default b12-btc-guitarset-seed-repeat. The notebook reuses/downloads pinned GuitarSet archives and validates existing feature caches.
3. Run CPU orchestration smoke. It executes four profiles and four short model runs on the four-recording cache, with two epochs and the trainer's batch-5/microbatch-2 overrides. Its aggregate includes only the two smoke seeds, never historical full-data scores; it is pipeline evidence rather than a batch-size result.
4. Run the full repeat cell once. It executes the four-job matrix and preserves per-job configs/histories/checkpoints plus completed progress before later jobs finish. Read additional_only first and including_historical second.
5. Save the executed notebook version and run export. It refuses an incomplete group, revalidates current provenance and every sealed artifact, then writes **b12-btc-guitarset-seed-repeat-results.zip**. Download it into local `runs/imports/` for verification. Audio and feature caches are excluded.

```text
runs/b12-btc-guitarset-seed-repeat/
  smoke/                         # Complete four-job CPU subset group
  repeats/
    run.json                     # Group identity and sealed artifact hashes
    plan.json
    configs/                     # Four generated per-seed recipe files
    batch128-seed20261120/
      profile/
      screening/                 # Checkpoint, raw validation predictions, history
    batch16-seed20261120/
      profile/
      screening/                 # Also clean train histories/selected train metrics
    batch128-seed20261121/
    batch16-seed20261121/
    completed.json
    per_seed.csv
    summary.json                 # New-only n=2 and descriptive all-three n=3
```

Executed the actual b03 config/data/smoke cells locally, redirecting only the project scope and run tag. All four real BTC profiles and four two-epoch CPU model runs completed. Profile/training initializations match, both batch conditions share initial weights within each seed, and the two seeds produce distinct initializations. Reusing the completed group leaves every file's modification time unchanged. Group/child artifact and temporary ZIP integrity checks pass; no audio/cache is included. Smoke explicitly omits historical full-data results and uses the trainer's 5/2 batch overrides, so its equal paired scores are not a batch-size finding.

Full-mode fixture checks cover four profile/training launches, historical/new-only aggregation, completed-job reuse, corrupt-artifact rejection, paired-initialization mismatch and incomplete-stage rejection. The export cell rejects an incomplete group before any coordinator invocation. Local proof and exact limits are recorded in [verification](../../reports/baselines/b12-btc-repeat-local-check/verification.json).

The full 94-test suite passes. After strengthening export to revalidate both smoke and full groups, the four focused repeat tests also pass. Static checks compile 20 notebooks, resolve 306 local documentation links and validate 23 configs. All 58 source hashes in the real smoke group match the final implementation; the trainer, model, original recipe configs and b01/b02 files are unchanged.

That implementation proof did not execute remote installation or full GPU training. The subsequently returned Kaggle matrix and export are verified below. A successful returned run does not guarantee session-duration fit for another environment. Event-model/crop admission and second-audio-corpus admission remain separate Stage B work.

## Verified GPU repeat results

Verified on 3 December 2026 from `runs/imports/b12-btc-guitarset-seed-repeat-results.zip`, SHA-256 `af4dab9ba41c49ec2ccda9fa1bd0fee96a913135cf09fa30af21ade14d84b39a`. The archive is retained under `runs/b12-btc-guitarset-seed-repeat/`. All new GPU jobs record revision `8191057f5090e4066b23d9bb2e8afc24875e88cb` and the same Tesla T4/PyTorch 2.11.0+cu130 runtime.

Both group manifests and all 16 child profile/training stages pass artifact verification: 78 sealed files in the smoke group and 542 in the full repeat group, plus their two root manifests. All 58 source hashes, generated configs, original report hashes, profile linkage, fresh initialization and selected-checkpoint metadata pass. Histories reproduce every LR/strict-best/patience/update decision. Each new seed's recipes share initial weights; the two seeds have distinct initializations. New full-cache metadata, raw references and recorded feature-file hashes match the historical control semantically.

### Primary paired comparison

| Seed | Role | Batch-128 Tetrads | Batch-16 Tetrads | Paired gain |
|---|---|---:|---:|---:|
| 20261119 | Historical, hypothesis-generating | 17.88697% | 24.08463% | +6.20 points |
| 20261120 | New confirmation | 18.03188% | 25.00285% | +6.97 points |
| 20261121 | New confirmation | 16.60392% | 25.00254% | +8.40 points |

On **the two new seeds**, batch 128 averages 17.31790% with sample SD 1.00972 percentage points; batch 16 averages 25.00269% with sample SD 0.000216 percentage points. The paired gain averages **7.68479 points**, with sample SD 1.00950 points, and is positive for both seeds. The two batch-16 scores are close but not identical; their Root and other scores differ, and their selected model-state hashes are distinct. An extremely small sample SD from two results is not an established uncertainty bound or evidence of universal stability.

Including the historical pair, batch 128 averages **17.51% ± 0.79 points** and batch 16 **24.70% ± 0.53 points**, where ± denotes sample SD rather than a confidence interval. All three paired gains are positive, with a descriptive mean gain of 7.19 points. This three-seed summary retains the hypothesis-generating seed and is not substituted for the new-only confirmation result. All summary rows, CSV values, means, n−1 sample SDs, paired deltas and sign counts were independently recomputed.

### Secondary metrics and historical TCN context

| Metric | New-only batch 128 mean | New-only batch 16 mean | New-only paired gain |
|---|---:|---:|---:|
| Root | 31.39% | 42.95% | +11.56 points |
| MajMin | 34.68% | 48.48% | +13.80 points |
| Triads | 22.24% | 31.81% | +9.57 points |
| Tetrads, primary | 17.32% | 25.00% | +7.68 points |
| Gold-interval complete-chord diagnostic | 20.28% | 35.37% | +15.09 points |

The complete-chord diagnostic pools flat-label probabilities on gold intervals; it is not predicted event-boundary recognition or teacher E. Root/Triads/Tetrads use approximately 1,828.073 eligible validation seconds; MajMin uses 1,172.520 seconds and excludes 655.553. Denominators match across conditions.

The historical unaugmented GuitarSet TCN on the same three seeds has mean Tetrads **24.67% ± 0.31 points**, compared with BTC batch 16 **24.70% ± 0.53 points**. The mean difference is only +0.03 points. This is descriptive near-parity on the shared development split, with different architecture, loss, context, optimizer and budgets. It does not establish BTC superiority. Root remains lower for BTC: 43.34% versus 49.11% for TCN across three seeds. Keep the TCN control as well as the BTC literature anchor; this is not a comparison with Billboard P1 accuracy.

### Selection, fitting and compute

| Seed / recipe | Best epoch | Stopped epoch | Selected / total updates | Total window presentations |
|---|---:|---:|---:|---:|
| 20261120 / batch 128 | 36 | 46 | 216 / 276 | 34,040 |
| 20261120 / batch 16 | 66 | 76 | 3,102 / 3,572 | 56,240 |
| 20261121 / batch 128 | 38 | 48 | 228 / 288 | 35,520 |
| 20261121 / batch 16 | 67 | 77 | 3,149 / 3,619 | 56,980 |

Every full job stops after ten epochs without a new validation Tetrads best. Smaller batches alter update frequency and the stopping trajectory: the candidate also receives more window presentations before stopping. The repeated gain supports the declared training recipe in this setting; it does not isolate batch size at matched updates, exposure or compute.

Selected batch-16 train Tetrads is 43.81% and 43.75%, leaving train–validation gaps of 18.80 and 18.74 points. Post-hoc CPU inference gives approximately 23.45% and 21.77% train Tetrads for the selected batch-128 checkpoints, whose original monitoring-off jobs did not export train metrics. These are fitting diagnostics, not additional training or checkpoint selection. Generalization remains limited despite the repeated improvement.

The sum of reported full-job elapsed times is approximately 99.31 minutes, excluding setup, profiles and smoke. Candidate train monitoring accounts for 58.60 minutes. Batch-128 jobs report approximately 7.28/7.70 minutes and batch-16 jobs 43.21/41.12 minutes. Timing includes differing exposure, validation, monitoring and I/O, so it is not an architecture/optimizer throughput comparison. Preserve the measured monitoring policy in the reported experiment; a future logging-cost amendment must be explicit.

### Quality and numerical checks

Independent scoring checks all **240 validation timelines / 78,856 frame predictions**, including NPZ argmax/ID mapping, LAB labels/times, raw references, per-song durations and oracle CSV/quality counts. These are four predictions of the same 60 recordings, not 240 independent songs. Oracle complete-chord successes are 90→152 for seed 20261120 and 86→155 for 20261121.

| Quality | Reference events per run | Batch-16 successes, seed 20 | Batch-16 successes, seed 21 |
|---|---:|---:|---:|
| maj | 194 | 106 | 103 |
| min | 58 | 31 | 28 |
| maj6 | 22 | 0 | 0 |
| min6 | 12 | 0 | 0 |
| 7 | 26 | 0 | 0 |
| min7 | 36 | 4 | 8 |
| maj7 | 52 | 5 | 11 |
| hdim7 | 32 | 6 | 5 |
| dim7 | 2 | 0 | 0 |

The corresponding batch-128 runs have no correct min7/hdim7 events and only one correct maj7 event across the new pair. Candidate predictions are less concentrated on maj, but sixth chords, dominant sevenths and dim7 remain unresolved in this complete-event diagnostic. More class predictions alone do not certify calibrated confidence or useful precision/coverage.

All four selected checkpoints replay on CPU with identical validation argmax labels and all four duration scores matching the saved CUDA results. Candidate train scores also match their exports; post-hoc baseline train scores are explicitly CPU diagnostics. Model-state hashes remain unchanged and the four selected states are distinct. Logits are not bitwise identical across environments: the maximum absolute difference is approximately 3.31e-4 using local CQT normalized with recorded Kaggle statistics and different PyTorch/NumPy versions. Official results retain independently rescored CUDA exports.

Machine evidence is grouped under `reports/baselines/b12-btc-seed-repeat/`: [verification](../../reports/baselines/b12-btc-seed-repeat/verification.json), [prediction diagnostics](../../reports/baselines/b12-btc-seed-repeat/diagnostics.json) and [checkpoint replay](../../reports/baselines/b12-btc-seed-repeat/checkpoint-replay.json). The matching-source 94-test implementation proof is reused; no product code, config, notebook or new training condition was changed during verification.

## Decision after confirmation

Use **batch 16 as the current BTC training recipe** for subsequent Stage B comparisons. Preserve batch 128 as the measured control and keep the historical TCN reference. This closes the batch-size confirmation question on this GuitarSet development setting; further batch/seed tuning on this same validation player is not the next priority.

The next work is TE-DS full-corpus crop/OOV/time-grid admission and its first event-baseline screening, alongside admission of a second matched audio corpus before the single-source/cross-source/multi-source matrix. The remaining generalization, vocabulary, event-boundary and precision/coverage limitations prevent treating this as a final teacher qualification, published-benchmark result or guaranteed cross-corpus improvement.
