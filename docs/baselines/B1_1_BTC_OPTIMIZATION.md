# B1.1: BTC global-batch diagnostic on GuitarSet

Prespecified on 3 December 2026 after the [first BTC screening](B1_BTC_RESULTS.md), before observing a batch-16 validation result. This is a single-seed development experiment within Stage B1. It does not admit another corpus or complete event-model B1.

The returned Kaggle run is now independently verified: **24.08% validation Tetrads and 39.22% train Tetrads**, selected at epoch 49. This improves on the batch-128 control by 6.20 validation percentage points for seed 20261119. See [verified results](#verified-kaggle-result-seed-20261119) below; the prespecified recipe is unchanged.

## Question and controlled change

The first BTC condition obtained 24.41% train and 17.89% validation duration Tetrads. Its selected checkpoint followed 270 optimizer updates, while the historical GuitarSet TCN followed 940 under a different architecture/loss/optimizer. Those observations motivate a BTC optimization diagnostic; they do not identify batch size as the cause or prove that a Transformer needs a particular update count.

Compare the returned BTC B1 control against one new recipe. The only intended training-setting change is global batch 128 to 16. Keep microbatch 16, seed 20261119, fresh initialization, architecture, natural windows, features, labels, data split, optimizer initial values and validation selection rules unchanged. Additional clean train evaluation is diagnostic instrumentation, not another training objective.

| Setting | Verified B1 control | B1.1 candidate |
|---|---|---|
| Config | configs/baselines/btc-b1-guitarset.json | configs/baselines/btc-b11-guitarset-batch16.json |
| Global batch / microbatch | 128 / 16 | **16 / 16** |
| Natural train windows per epoch | 740 | 740 |
| Supervised train frames per epoch | 53,702 | 53,702 |
| Optimizer updates per full epoch | 6 | **47**, including the final four-window batch |
| Forward/backward microbatches per full epoch | 47 | 47 |
| Maximum epochs / patience | 100 / 10 | 100 / 10 |
| Maximum optimizer updates | 600 before early stopping | 4,700 before early stopping |
| Initial LR / Adam betas / epsilon | 0.0001 / (0.9, 0.98) / 1e-9 | Same |
| LR rule | Previous-epoch validation Tetrads decline: multiply by 0.95, floor 5e-6 | Same |
| Selection | Earliest strict-best full-validation duration Tetrads | Same |
| Train metrics each epoch | Not recorded; selected checkpoint scored post hoc | Clean full-train evaluation after validation |

Both conditions present the same windows per complete epoch, but smaller global batches change update frequency and the optimization trajectory. Early stopping can also change total exposure, LR history and final compute. This is a recipe comparison, not a matched-update/compute architecture ablation or a comparison with the Billboard TCN. Report actual epochs, selected/total updates, cumulative window presentations and environment/initialization differences rather than equating epochs or updates with a fair architecture budget.

## Fixed data, architecture and scoring

Reuse `splits/guitarset-player-v1.csv`, `configs/p2/p2-guitarset-cqt-player.json` and `data/processed/guitarset-cqt-player/`. Players 00–03 supply 240 training recordings; player 05 supplies 60 development-validation recordings. Player 04 is not loaded. Fit normalization on training recordings only and retain the cache identity checks. This historically exposed development pool does not become an untouched test set through a new experiment name.

Keep the pinned eight-layer, width-128, four-head BTC and all 170 outputs, with the explicit project/BTC ID conversion. Keep 144-bin log-CQT, 108-frame windows, natural shuffling and full-track prediction tiling. There is no augmentation, reweighting, new vocabulary, pretrained checkpoint, added corpus or decoder smoothing. Reference -100 and padding remain ignored in CE; predicted X still counts as an error on eligible raw reference intervals. The supervision-coverage limitations measured in B1 are unchanged.

Keep pooled-duration Root/MajMin/Triads/Tetrads with metric-specific reference exclusions. Only validation Tetrads selects the checkpoint and controls LR/early stopping. Gold-interval pooled complete-chord accuracy and per-quality results remain separate oracle diagnostics.

## Training diagnostics

The optional top-level `track_training_metrics` flag defaults to false, preserving the old notebook's training path. The B1.1 config sets it to true. After validation and the selection-policy decision, score all training recordings with the current weights in eval mode and without gradients. Store the results under `training` in each history row, alongside `validation`, and record train-evaluation time separately. No training score enters the checkpoint/LR policy.

After reloading the best validation checkpoint, write `screening/training_metrics.json` with evaluation_partition=training, the selected epoch and its optimizer-update count. This update count differs from metrics.json's total completed updates when early stopping runs beyond the selected epoch. Smoke uses the explicitly named training_subset_smoke partition instead.

The online CE is measured during stochastic optimizer updates; clean train recognition uses frozen eval-mode weights. These are different measurements. A regression compares otherwise identical monitored/unmonitored training and checks losses, validation histories, selected weights and Python/NumPy/PyTorch RNG states. It must show that the extra diagnostic does not change the learning trajectory. It is CPU regression evidence, not a universal bitwise CUDA guarantee.

Train evaluation adds work, so total elapsed time cannot be compared directly with the old control as GPU training throughput. The notebook records train-monitor time and plots train/validation Tetrads against both epoch and optimizer updates.

## Kaggle execution

Use [b02_btc_guitarset_batch16.ipynb](../../notebooks/baselines/b02_btc_guitarset_batch16.ipynb), not a rerun of b01 with hidden cell edits.

1. Import the new notebook into Kaggle, start a fresh kernel, enable Internet and select a CUDA GPU. Execute setup first; it pulls current main, installs the package/audio dependencies, activates src in the current kernel and runs tests.
2. Keep the candidate config unchanged. The default fresh tag is b11-btc-guitarset-batch16-seed20261119. The notebook asserts that only global batch, the monitoring flag and protocol metadata differ from the B1 config.
3. Run data/cache checks and CPU smoke. Smoke uses four recordings, global batch 5, microbatch 2 and at most two updates per epoch for two epochs. It exercises the implementation, not full-source learning or candidate performance.
4. Run a new matching GPU profile on 16 real full-cache training windows. The old profile has a different configuration and cannot authorize this run. The later training process must start with fresh weights matching the new profile's pre-update initialization.
5. Run screening once. Read train/validation curves and selected/total optimizer-update counts. Keep every outcome, including a regression. Completed stages require matching source/config/cache/device/artifact identity; partial stages are not resumed. An existing old run under the same tag is preserved and rejected if source changed.
6. Run the comparison and export cells. Download **b11-btc-guitarset-batch16-results.zip** and place it in local `runs/imports/` for verification. Save the executed notebook version as well.

The historical comparison reads committed summaries in `reports/baselines/b1-btc-guitarset/`. It does not require downloading the old checkpoint. It records the control archive/report identity, current revision, initialization/environment agreement, score deltas, train fit, updates and example exposure. If environment or initialization differs, disclose that limitation; a strict isolated batch-size claim would require a fresh paired control in the same environment.

## Artifacts and decisions

All stages live under the new run tag, leaving the original result intact:

```text
config.json
smoke/                     # CPU subset; train/validation diagnostic path
profile/                   # Fresh matching device/config evidence
screening/
  run.json
  history.json             # Online CE, clean train/validation metrics, updates/LR
  best.pt
  metrics.json             # Validation of the selected checkpoint; total updates
  training_metrics.json    # Train fit of that checkpoint; selected updates
  predictions/             # Raw validation logits, LAB, per-song and event evidence
comparison.json            # Historical BTC comparison and budget caveats
learning_curves.png        # Optional derived plot
```

Completed-stage hashes include the new train metrics. The old notebook/config remain usable for fresh runs with monitoring disabled by default. Reusing a sealed stage from older source is intentionally rejected; do not delete its evidence to bypass identity checks.

Interpret the candidate in this order: verify artifacts/protocol, inspect train fit and validation jointly, inspect quality support and prediction distribution, then compare budgets and primary Tetrads with the historical control. No minimum gain or significance claim is invented from one seed. Improved train and validation scores can justify matched seed repeats; improved train fit alone motivates a generalization diagnosis; persistently weak train fit motivates further optimization/supervision investigation. Do not change LR, batch, vocabulary, augmentation and corpus together in the next comparison.

Executed the actual b02 configuration/data/CPU-smoke cells locally with only the project location and run tag redirected. The full model completed two short smoke epochs, wrote clean train/validation histories, reloaded the earliest tied checkpoint and sealed its selected train metrics. A separate full-cache CPU profile exercised one real 16-window update with 955 supervised frames and finite loss/gradients. Its pre-update weight hash matches the fresh smoke initialization. Temporary archive integrity checks passed without including audio or caches.

All 90 tests pass, including matched monitored/unmonitored learning trajectories and RNG states, config-difference checks, both notebooks' launch/profile wiring, historical-comparison arithmetic and isolated live-kernel setup fixtures. Static validation compiles 19 notebooks, checks 22 configs and resolves 284 local documentation links. Formatting the new notebook preserved the ASTs of its executed code cells.

That implementation proof did not execute remote installation or CUDA training. The smoke's batch-5/microbatch-2 overrides are not full-condition performance evidence, and the CPU profile is not a VRAM or GPU-throughput measurement. See [local verification](../../reports/baselines/b11-btc-batch16-local-check/verification.json). Subsequent returned Kaggle evidence is documented below. TE-DS corpus/crop admission and admission of a second audio corpus remain separate Stage B work.

## Verified Kaggle result: seed 20261119

Verified on 3 December 2026 from `runs/imports/b11-btc-guitarset-batch16-results.zip`, SHA-256 `ad18b53253e04df02c79ff5415d7e216abb54fe6e45fefb81d1769f5547fbefa`. The experiment is retained under `runs/b11-btc-guitarset-batch16-seed20261119/`, with its sealed stages unchanged. Recorded revision: `31ca3a49567c8d5f9bc39c5dbebe8f3b46f8e904`.

All 145 sealed artifacts pass verification: 3 profile, 129 screening and 13 smoke files. All 57 source hashes match the recorded checkout after LF normalization. The config matches the declared batch-16 condition; the profile and fresh training initialization agree. Replaying the entire history reproduces validation-only strict-best selection, LR decay, update counts and patience. The selected train and validation reports match their epoch-49 history entries exactly.

The two Kaggle recipes have identical initial weights, runtime/GPU identity, train/validation recording IDs, raw references, normalization and recorded cache-file hashes. Their metadata JSON objects are semantically equal even though their serialized file hashes differ. The source difference is the documented trainer instrumentation. The historical control-summary hash also matches its Git/LF representation; local Windows line endings are not treated as a changed control result.

| Observation | BTC batch 128 | BTC batch 16 |
|---|---:|---:|
| Selected epoch | 45 | 49 |
| Epochs completed | 55 | 59 |
| Selected-checkpoint optimizer updates | 270 | 2,303 |
| Total optimizer updates | 330 | 2,773 |
| Total window presentations | 40,700 | 43,660 |
| Selected-checkpoint train Tetrads | 24.41% | **39.22%** |
| Selected-checkpoint validation Tetrads | 17.89% | **24.08%** |

The candidate stopped after ten epochs without a new best validation Tetrads, as prescribed. It ran on one Tesla T4, with approximately 29.06 minutes reported screening elapsed time and 428.89 MiB peak allocated CUDA memory. Clean train monitoring, including selected-checkpoint scoring, accounts for approximately 20.25 minutes or 69.7% of that elapsed time. The remaining time includes training, validation, checkpoint and other overhead; it is not a pure optimizer-throughput measurement. Total elapsed time is not directly comparable with the old control's 7.50 minutes, which lacked per-epoch train monitoring.

### Recognition metrics

Every exported validation NPZ argmax/project-ID conversion, LAB symbol/timestamp sequence, raw reference array and per-song metric denominator was checked. Independent scoring of the 60 validation timelines reproduces the reported correct/eligible/excluded seconds and pooled metrics exactly.

| Duration-weighted metric | BTC batch 128 | BTC batch 16 | Batch-16 gain | Historical GuitarSet TCN |
|---|---:|---:|---:|---:|
| Root | 32.89% | 44.13% | +11.23 points | 48.31% |
| MajMin | 36.29% | 49.50% | +13.21 points | 47.88% |
| Triads | 23.28% | 31.93% | +8.66 points | 30.83% |
| Tetrads, primary | 17.89% | **24.08%** | **+6.20 points** | 24.45% |

The candidate is 0.36 Tetrads percentage points below the historical same-seed GuitarSet frame TCN. It exceeds that TCN on MajMin/Triads but remains lower on Root. These are descriptive comparisons on matching recording roles/references, not proof of architecture superiority: the TCN has different loss, context, optimizer and update budgets. This is not a comparison with the Billboard P1 TCN.

Root/Triads/Tetrads each score approximately 1,828.073 seconds; MajMin scores 1,172.520 seconds and excludes 655.553 seconds. The metric-specific denominators and complete-label supervision coverage remain unchanged. Per-recording Tetrads improves on 29 recordings, ties on 24 and falls on 7 versus batch 128. These recordings share players/progressions and are not independent replicates for a significance claim.

### Fitting and quality diagnostics

The selected train-versus-validation Tetrads gap is 15.14 percentage points, versus 6.52 for batch 128. Training fit improves materially, but validation does not improve proportionally. After epoch 49, train Tetrads reaches approximately 40.24% while validation ends at 22.88%; the learning curve supports investigating generalization and late-epoch instability rather than merely extending epochs. It does not identify one cause or guarantee that a larger corpus, regularization or another architecture will fix it.

Gold-interval pooled complete-chord accuracy improves from 90/434 (20.74%) to **141/434 (32.49%)**. This remains an oracle-boundary diagnostic. Its CSV and all per-quality complete-chord recall/precision counts were independently recomputed.

| Reference quality | Supported events | Batch-128 complete successes | Batch-16 complete successes |
|---|---:|---:|---:|
| maj | 194 | 83 | 111 |
| min | 58 | 7 | 23 |
| maj6 | 22 | 0 | 0 |
| min6 | 12 | 0 | 0 |
| 7 | 26 | 0 | 0 |
| min7 | 36 | 0 | 5 |
| maj7 | 52 | 0 | 1 |
| hdim7 | 32 | 0 | 1 |
| dim7 | 2 | 0 | 0 |

Maj predictions fall from 86.72% to 66.06% of all frames, so the earlier concentration on major chords is reduced. Extension/rare recognition is still weak. For example, hdim7 precision is 100% only because exactly one such event is predicted and correct, covering 1/32 reference events; this is not stable high-precision coverage evidence.

### Checkpoint replay and interpretation

Read-only CPU replay strictly loads the epoch-49 state dict and leaves its parameter/buffer hash unchanged. It reproduces all four selected-checkpoint train scores and validation MajMin/Triads/Tetrads exactly. One of 19,714 validation argmax predictions changes across environments, increasing Root by approximately 0.00508 percentage points. The affected frame has a CUDA top-two logit margin of about 3.58e-6; maximum absolute validation logit difference is about 2.47e-4. This is consistent with a numerical near-tie in cross-environment replay, not bitwise reproduction. Local PyTorch/NumPy and raw cached feature bytes differ from Kaggle, while normalization uses the recorded Kaggle statistics. Official results above retain the independently rescored exported CUDA predictions.

Evidence is grouped under `reports/baselines/b11-btc-batch16/`: [verification](../../reports/baselines/b11-btc-batch16/verification.json), [prediction diagnostics](../../reports/baselines/b11-btc-batch16/diagnostics.json) and [checkpoint replay](../../reports/baselines/b11-btc-batch16/checkpoint-replay.json). The implementation's matching-source 90-test proof is reused; no new model/config/notebook or training change was made during this verification.

Decision: retain batch 16 as the promising BTC recipe for confirmation. The result supports investigating optimization as a material factor in this adaptation, but one seed does not establish a reliable upgrade or superiority over TCN. The next confirmation gate is matched seeds 20261120/20261121 for both BTC batch recipes, with actual updates/exposure and monitoring cost reported. Those repeats are not implemented or run by this result verification. Keep event-model and second-corpus admission work separate; neither is completed by this archive.

The subsequent [B1.2 confirmation](B1_2_BTC_SEED_REPEATS.md) now verifies all four GPU jobs. Both new seeds favor batch 16, with mean Tetrads 25.00% versus 17.32%; retain batch 16 as the current BTC recipe for subsequent Stage B comparisons.
