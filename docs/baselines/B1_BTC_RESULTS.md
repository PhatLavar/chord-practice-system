# B1 BTC GuitarSet screening results

Verified on 3 December 2026. The returned Kaggle experiment completed successfully, but this first BTC condition does not improve on the historical GuitarSet frame TCN. The comparator is the P2 GuitarSet player-split run, not the earlier Billboard/chroma TCN. Retain it as a negative development result, not an upgraded teacher or a reproduction of the published commercial-audio benchmark.

## Run and execution evidence

The input archive is `runs/imports/b1-btc-guitarset-results.zip`, SHA-256 `af0bb3d2c0af58c3355e6e9b0bfeb1e07dcc260f9908b88678844b4dc4bf7b20`. It was imported into `runs/b1-btc-guitarset-seed20261119/` without altering its sealed stages. The recorded code revision is `ce1c0d3971a6263aa729ca43a4873d90d62174b1`; all 57 Python source hashes matched that checkout during verification after LF normalization. Subsequent B1.1 instrumentation has its own source identity; it does not rewrite this completed run.

Verified all 143 sealed artifacts: 3 profile, 128 screening and 12 smoke files. Configuration, profile/screening identity, fresh initialization, profile linkage, checkpoint metadata and the complete learning-rate/checkpoint/early-stop history agree with the [prespecified protocol](B1_BTC_PROTOCOL.md). No smoke scores are included below.

| Setting or observation | Verified value |
|---|---|
| Seed | 20261119 |
| Training / validation recordings | 240 / 60 |
| Players | Train 00–03; validation 05; no player-04 outer-test recordings loaded |
| Architecture | Pinned BTC, 170 outputs, 3,036,842 parameters |
| GPU / environment | Tesla T4; PyTorch 2.11.0+cu130; Python 3.13.16; NumPy 2.1.3; mir_eval 0.8.2 |
| Global batch / microbatch | 128 / 16 |
| Training windows / supervised frames per epoch | 740 / 53,702 |
| Optimizer updates per epoch | 6 |
| Stopping point | Epoch 55, after 10 epochs without primary improvement |
| Selected checkpoint | Epoch 45, after 270 optimizer updates |
| Total optimizer updates | 330 |
| Reported screening elapsed time | 450.005 seconds, approximately 7.50 minutes |
| Screening peak CUDA allocated / reserved | 442.35 / 480 MiB, PyTorch process measurements |

The GPU microbatch profile passed with finite loss/gradients and the recorded initialization matches the fresh screening initialization. The maximum 100-epoch budget was not exhausted; early stopping ended this run.

## Validation results

The raw frame timeline covers all 60 validation recordings and 19,714 frames. Independent scoring from the exported LAB/NPZ files reproduces every per-song correct/eligible/excluded duration and the pooled metrics exactly.

| Duration-weighted metric | BTC B1, GuitarSet | P2 F-natural TCN, GuitarSet | BTC minus TCN |
|---|---:|---:|---:|
| Root | 32.89% | 48.31% | −15.42 percentage points |
| MajMin | 36.29% | 47.88% | −11.59 percentage points |
| Triads | 23.28% | 30.83% | −7.55 percentage points |
| Tetrads, primary | **17.89%** | **24.45%** | **−6.56 percentage points** |

The TCN comparator is `runs/p2-guitarset-cqt-player/F/`, whose validation Tetrads is 24.45%. It is not `runs/p1-baseline-kaggle/` on Billboard, whose reported whole-chord frame accuracy is a different measurement. BTC and this GuitarSet TCN have identical lists of 240 training and 60 validation recording IDs, matching raw-audio hashes, the same seed, CQT recipe and raw validation annotations. Their metric denominators also match. The comparison is descriptive, not a controlled architecture comparison: the models have different losses, temporal context, capacity and optimization settings. TCN used batch 16, initial LR 0.001 and 47 updates per epoch; its selected epoch-20 checkpoint had 940 updates and its full 30 epochs had 1,410. BTC used initial LR 0.0001 and selected after 270 updates. An optimizer-update count alone does not equalize example exposure or compute.

Root/Triads/Tetrads each score approximately 1,828.073 seconds. MajMin scores approximately 1,172.520 seconds and excludes 655.553 seconds under its reference-vocabulary rule; its higher percentage does not mean the more specific task is easier on an identical denominator. These are development-validation scores on a historically exposed pool, not untouched benchmark results.

## Error and label diagnostics

Mean flat-label probability pooling inside supported gold intervals gives **90/434 correct complete chords, 20.74%**. This is a reference-boundary classification diagnostic, not predicted-boundary event recognition. Its CSV, complete-chord per-quality recall/precision and no-frame counts were independently recomputed.

| Reference quality | Supported events | Correct complete chords |
|---|---:|---:|
| maj | 194 | 83 |
| min | 58 | 7 |
| maj6 | 22 | 0 |
| min6 | 12 | 0 |
| 7 | 26 | 0 |
| min7 | 36 | 0 |
| maj7 | 52 | 0 |
| hdim7 | 32 | 0 |
| dim7 | 2 | 0 |

The frame predictions are dominated by maj: 17,096/19,714 frames, approximately 86.7%. The gold-interval predictions are 388 maj, 40 min, 2 dominant-seventh and 4 major-seventh events. None of the supported sixth/seventh/diminished-family events is completely correct at the selected checkpoint. This weakness concerns overall recognition and common extensions as well as rare qualities.

The current complete-label mapper supplies training targets for 53,702/78,856 train frames (68.10%) and 12,578/19,714 validation frames (63.80%). Unsupported reference frames are ignored during cross entropy, but raw reference intervals remain in the duration-based evaluation wherever mir_eval supports them. Unsupported is not a no-chord label. Examples include incomplete voicings, added tones and altered extensions.

An optimistic reference-informed ceiling, allowing any of the 170 output symbols to be selected independently at every annotated interval, is approximately 71.27% train and 67.21% validation Tetrads. This is a vocabulary-capacity diagnostic, not model performance or an achievable prediction result. Some labels rejected by the complete mapper still reduce to a representable Tetrads symbol. The coverage limitation affects the historical control as well; it does not explain the BTC-versus-TCN gap by itself.

## Independent replay and evidence

The saved epoch-45 weights were loaded on CPU with strict state-dict matching. Validation argmax predictions agree with the saved CUDA predictions at every frame. Local raw source/audio hashes, roles, annotations and validation timestamps match; cached feature bytes are not claimed identical across platforms. Local normalization differs by about 2.20e-8 in mean and 1.24e-7 in standard deviation. Replaying with the recorded Kaggle normalization gives a maximum absolute logit difference of approximately 8.98e-5 while preserving every validation argmax and duration metric.

Post-hoc inference on all 240 training recordings gives Root 37.12%, MajMin 41.17%, Triads 28.21% and Tetrads **24.41%**. This uses the selected epoch-45 checkpoint in eval mode, not new training or checkpoint reselection. Validation Tetrads is 17.89%, a 6.52-point gap; fitting on the observed training pool is also weak. For descriptive context, the historical TCN's selected checkpoint had 36.58% train Tetrads. These observations motivate an optimization/source-fit diagnostic; they do not isolate the effects of batch size, learning rate, supervision, capacity or generalization. The CPU replay took approximately 158.39 seconds, including loading, validation logit comparison, validation scoring and train scoring; this is not GPU throughput.

Fourteen focused BTC tests pass. The exported learning curve was inspected: training CE falls from 5.0238 to 2.6307, while validation Tetrads fluctuates after its early rise. A falling training loss alone does not establish adequate fitting, a generalization diagnosis or an optimal stopping budget.

Machine-readable evidence is grouped under `reports/baselines/b1-btc-guitarset/`:

- [verification.json](../../reports/baselines/b1-btc-guitarset/verification.json): archive identity, artifact/source checks, protocol replay and execution measurements.
- [diagnostics.json](../../reports/baselines/b1-btc-guitarset/diagnostics.json): independent scoring, prediction distribution and historical comparison.
- [label-coverage.json](../../reports/baselines/b1-btc-guitarset/label-coverage.json): supervision coverage, unsupported labels, vocabulary ceiling and TCN update budget.
- [checkpoint-replay.json](../../reports/baselines/b1-btc-guitarset/checkpoint-replay.json): CPU checkpoint replay and post-hoc in-sample fitting diagnostics.

## Decision and next experiment boundary

Retain the historical TCN control and this BTC result. This condition does not justify promoting BTC, concluding that Transformers are inferior, or automatically spending two more seeds on the unchanged recipe.

The next BTC experiment should first specify an optimization/source-fit diagnostic with fixed data, vocabulary and architecture, explicit update/example budgets and a declared development selection rule. Diagnose the label-coverage constraint separately; do not silently reduce raw references, turn OOV into N, or add reweighting, augmentation and another corpus in the same comparison. No amended training condition was run during this verification.

Following that decision, [B1.1](B1_1_BTC_OPTIMIZATION.md) tested global batch 16 with clean train monitoring. The returned single-seed result is now verified: 24.08% validation and 39.22% train Tetrads. Its config, b02 notebook and sealed run remain separate from this batch-128 control; matched seed confirmation is pending.

Continue TE-DS full-corpus event admission and admission of a second matched audio corpus alongside this diagnosis. The single-source/cross-source/A+B matrix in the [Stage B plan](BASELINE_AND_CORPUS_PLAN.md) remains applicable, but neither a second audio corpus nor a successful event B1 is established by this archive.
