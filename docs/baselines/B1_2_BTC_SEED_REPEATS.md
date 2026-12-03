# B1.2: Paired BTC batch-size seed confirmation

Prespecified on 3 December 2026 after [B1.1](B1_1_BTC_OPTIMIZATION.md), before observing full-data results for seeds 20261120/20261121. The first seed improved from 17.89% to 24.08% validation Tetrads when global batch changed from 128 to 16. This experiment checks whether that direction repeats; it does not tune another hyperparameter or establish corpus generalization.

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

No new full-data GPU seed result is available at implementation time. Remote installation, the complete Kaggle GPU matrix, session-duration fit and full GPU export have not been exercised locally. Only after returned artifacts are independently checked should the recipe decision be updated. Event-model/crop admission and second-audio-corpus admission remain separate Stage B work.
