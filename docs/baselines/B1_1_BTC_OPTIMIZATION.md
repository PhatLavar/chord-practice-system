# B1.1: BTC global-batch diagnostic on GuitarSet

Prespecified on 3 December 2026 after the [first BTC screening](B1_BTC_RESULTS.md), before observing a batch-16 validation result. This is a single-seed development experiment within Stage B1. It does not admit another corpus or complete event-model B1.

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

GPU B1.1 profiling/training and the new notebook's remote installation were not run locally. The smoke's batch-5/microbatch-2 overrides are not full-condition performance evidence, and the CPU profile is not a VRAM or GPU-throughput measurement. See [local verification](../../reports/baselines/b11-btc-batch16-local-check/verification.json). TE-DS corpus/crop admission and admission of a second audio corpus remain separate Stage B work.
