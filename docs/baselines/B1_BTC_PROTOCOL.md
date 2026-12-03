# B1 BTC on GuitarSet: first screening protocol

Prespecified on 3 December 2026, before observing a BTC validation score. The first Kaggle T4 profile and single-seed screening have now been returned and independently verified: validation Tetrads 17.89%, selected epoch 45. See [verified results and limitations](B1_BTC_RESULTS.md) and [B1 BTC instructions](B1_BTC_INSTRUCTION.md). The frozen experiment rules below are unchanged. This condition is a **GuitarSet adaptation of the author BTC architecture**, not a reproduction of the published commercial-audio benchmark.

## Scientific question and fixed inputs

Can the pinned 170-output BTC learn a useful complete-chord frame timeline on the existing GuitarSet development split? Overall duration-weighted Tetrads is primary. Rare-quality behavior is a diagnostic; the first run does not add sampling/reweighting, pitch augmentation, a structural head, HMM, CRF, pretraining or a second corpus.

Use configs/p2/p2-guitarset-cqt-player.json, splits/guitarset-player-v1.csv and data/processed/guitarset-cqt-player. Training players 00–03 alone fit normalization. Only the frozen train/validation roles are loaded; no outer-test role is loaded. Verify raw/archive/cache/manifest hashes with the current loader. The historical player/progression exposure described in the [Stage B plan](BASELINE_AND_CORPUS_PLAN.md) remains: this validation is development evidence, not an untouched benchmark.

The cache has 144-bin log-CQT at 22,050 Hz with hop 2,048, followed by training-only scalar normalization. Keep its exact timestamps and feature values. Matching dimensions do not make it equivalent to original BTC audio-window preprocessing or to TE-DS's 0.1-second front end. Keep architecture/input comparisons distinct from full author-recipe comparisons.

## Architecture, targets and decoding

Keep the pinned eight-layer, width-128, four-head BTC with original 0.2 dropout values and 170 raw outputs. Use explicit project/BTC ID conversion; do not reorder qualities implicitly. Retain N=169 and unknown=168 on the BTC side.

Supported labels and annotated N are supervised. Project −100 labels and padded frames are ignored in cross entropy. This first adaptation does not create unknown-positive targets from −100, which also represents padding/unlabeled data. Consequently, the unknown output is not claimed to be a trained unknown detector. A future native-unknown supervision condition is a separate experiment.

At inference, export unknown predictions as X and keep them as errors on eligible reference regions. Never use a prediction of −100 to delete a reference frame or alter a denominator. The metric regression test verifies this. Score raw reference labels with metric-specific exclusions and report eligible/excluded duration per metric; retain the source label vocabulary as well as reduced complete IDs.

Training windows are natural consecutive 108-frame slices, zero-normalized right padding only, no extra TCN context. Skip windows with no supervised target. Shuffle windows per epoch using the recorded seed; include the final partial batch. Inference uses the existing consecutive non-overlapping 108-frame tiling, trims only padded outputs and retains the original full-track timestamps/count. The author's architecture has no key-padding mask, so tail padding can influence real predictions in the final window; report this policy instead of hiding it.

## Optimization and checkpoint selection

The source anchor is [run_config.yaml](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/run_config.yaml) and [train.py](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/train.py). Architecture and initial optimizer values follow that source. Project selection/aggregation rules below are explicit adaptations.

| Setting | First screening |
|---|---|
| Initialization | Fresh weights, seed 20261119 |
| Optimizer | Adam, initial LR 0.0001, betas (0.9, 0.98), eps 1e-9, weight decay 0 |
| Global batch | 128 windows; planned microbatch 16 with up to 8 accumulation passes |
| Accumulation | Sum valid-frame CE and divide by the total scored frames in that global batch; not an unweighted mean of unequal microbatch losses |
| Budget | At most 100 epochs; record actual windows, supervised frames and optimizer updates |
| Primary selection | Highest full-validation duration Tetrads; strict improvement only, retain earliest tied checkpoint |
| Early stop | 10 consecutive validation epochs without primary improvement |
| LR decay | If primary Tetrads declines from the preceding epoch, multiply LR by 0.95 with floor 5e-6 |
| Validation | One clean full-timeline pass per epoch, eval mode, no smoothing |

The author's scheduler monitors frame accuracy; this adaptation monitors the declared primary Tetrads. The historical TCN's 30 epochs, batch 16 and different learning rate are not transplanted and called faithful BTC training. The final short global batch uses its actual number of scored frames, without rescaling it as though 128 full windows were present.

Before a full run, profile one real training microbatch forward/backward on the selected Kaggle GPU and check finite gradients/loss plus peak memory. No GPU measurements existed at protocol freeze; the first returned T4 measurements are recorded in the results report. Reset model, optimizer and RNG after profiling so those updates cannot leak into the recorded initialization. If microbatch size must change, retain global-batch semantics and record the amendment before validation screening; do not silently change the recipe after seeing scores.

## Evaluation and comparisons

Produce full-track raw predictions without reference boundaries. Report Root, MajMin, Triads and Tetrads by summing correct/eligible seconds across tracks. Preserve per-song results, raw logits, decoded labels, timestamps, reference masks, environment, commit, source/config/data hashes, learning curves, runtime, parameters and GPU memory. Add common-supported-label event recall/precision and per-quality support as diagnostics, clearly labeled when reference boundaries are used for probability pooling.

Reference-pooling diagnostics must not be presented as free-running event recognition. BTC flat-label probabilities are not four independently trained component heads; a future component-confidence interface requires its own specification. TE-DS token probabilities likewise cannot be substituted into the former F/E25 confidence audit unchanged.

The verified F-natural TCN results are historical context on this input/split, not a matched-compute causal comparison. Record the recipe/update differences. If BTC screening warrants an architecture ablation, prespecify and rerun matched-budget TCN/BTC conditions and matched seeds 20261120/20261121. Neither a favorable first seed nor a lower score settles the architecture family. Reserve more experiments until failure analysis identifies a useful next change.

## Launch and multi-corpus boundary

The implemented path uses src/acr/training/btc.py and [b01_btc_guitarset.ipynb](../../notebooks/baselines/b01_btc_guitarset.ipynb), with data validation, CPU smoke, a required matching profile, one-seed screening and artifact export. Local CPU checks and the returned Kaggle CUDA screening are verified. The first screening stopped at epoch 55 by the declared patience rule; matched repeats and an amended optimization condition have not run. Do not reuse or overwrite the P2 notebooks/runs for this experiment.

GuitarSet remains the only admitted raw-audio corpus. Keep auditing a second matched audio/annotation source alongside B1, then execute the per-source/cross-source/A+B matrix already specified in Stage B. Do not reshape the existing Billboard/JAAH chroma into CQT or silently mix incompatible feature recipes. No second raw-audio source is claimed to have been admitted by this protocol.
