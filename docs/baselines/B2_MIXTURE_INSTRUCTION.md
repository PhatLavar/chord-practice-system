# B2: Matched-update GuitarSet + SWD training

Prepared 4 December 2026, after [frozen transfer](B2_CROSS_CORPUS.md). This is a new training experiment for **both BTC/F and free-running TE-DS/E**. Full GPU results are not available yet. Use [b09_fe_multicorpus.ipynb](../../notebooks/baselines/b09_fe_multicorpus.ipynb); the old notebooks and checkpoints retain their original conditions.

## Questions and controls

Does replacing half a source's training examples with another corpus help at fixed compute? Does a mixed model improve when it receives more optimization and roughly restores each source's example exposure? These are separate questions.

| Arm, per family | Allowed training sources | Global-batch source allocation | BTC updates | TE-DS updates |
|---|---|---|---:|---:|
| guitarset | GuitarSet only | All examples from GuitarSet | 2,000 | 1,800 |
| swd | SWD only | All examples from SWD | 2,000 | 1,800 |
| mixture | Both | Exactly half GuitarSet, half SWD | 2,000 | 1,800 |
| mixture_double | Both | Exactly half GuitarSet, half SWD | 4,000 | 3,600 |

There are **eight full training runs**, one seed 20261119; smoke/profile stages are not extra seeds. Every arm starts from fresh weights and Adam state. Within a family, all four initial model state hashes must agree. No checkpoint from B1, the four-crop fitting experiment, B2 inference, or another arm is continued.

F draws 32,000 examples in a source-only arm, 16,000 per source in mixture, and 32,000 per source in mixture-double. E draws 57,600, 28,800 per source, and 57,600 per source respectively. These counts include repeats.

The first three arms compare source replacement with equal global batches/optimizer updates. A fixed-budget mixture receives half as many draws from each source as its corresponding source-only control. The fourth arm doubles updates and per-source draws; it does not isolate diversity at unchanged compute. The two mixture arms share the same initialization, source normalizer, sampling sequence and **absolute** learning-rate milestones throughout their first B updates. The summary checks that prefix, including histories and states. If numerical trajectories differ, preserve all results and report the failure of exact nested reproduction; do not call it an exact continuation.

Updates and numbers of examples are matched, not unique examples, supervised frames/tokens, audio seconds or wall time. Source corpora have different label density and sequence lengths. The run records cumulative examples, supervised units, unique sampled units and a sampling-stream hash at every selection check. For F, units are supported real frames; for E, non-PAD targets include X and EOS. A 50/50 source batch is not a rare-quality-balanced batch or equal-token-weighted loss.

## Data and front ends

Reuse the four admitted full caches; no merged copies of raw data or feature arrays are created. Configuration is centralized in [mixture.json](../../configs/baselines/mixture.json), referencing the existing source configs.

- GuitarSet: players 00–03 train, player 05 development validation; player 04 is protected. The caches contain 240 train / 60 validation recordings. E uses 394 encodable train crops and all 100 validation audio crops.
- SWD: composition fold 0; 19 works/38 recordings train, five works/ten recordings validation. E uses 259 encodable train crops and **all 66 validation audio crops**. Only 64 crops have encodable validation CE targets; the other two remain in recognition scoring.
- Neither validation pool enters training examples or normalization. Grouping, canonical raw labels, X gaps and source attribution follow the existing [GuitarSet admission](B0_1_TE_DS_ADMISSION.md) and [SWD admission](SWD_CORPUS_ADMISSION.md). Exact cross-corpus WAV-hash collisions are rejected; this is not a near-duplicate or musical-similarity audit.
- F retains the 144-bin full-record CQT at 22,050 Hz/hop 2,048. Read raw cached log magnitudes, then fit **one pooled scalar mean/std over all raw training values of the arm's allowed sources**. Apply that same scalar to both validation corpora. Mixture arms have one common front end/normalizer at inference; no target-specific normalization or source-ID adapter is supplied. This input-normalization change is part of the added-source recipe, not an isolated sampler-only ablation. Namespaced training IDs prevent accidental ID collisions.
- E retains native 44.1-kHz/hop-4,410 log-CQT, 257×144 crops, unknown-289 vocabulary and **no scalar normalization**. Feature routing reads the existing source memory maps. Free-running decoding receives SOS/audio geometry only; token targets and gold chord boundaries are removed from its input.

Billboard's Chordino features remain a separate historical pathway. This experiment does not fabricate CQT/audio from 12/24-bin chroma or claim that Billboard is an audio source for these models. No transposition, rare-quality resampling, new dataset or architecture change is included.

## Optimization, selection and evaluation

The optimizer kernels, model wrappers and pinned upstream sources are reused, rather than introducing a new trainer implementation for the model mathematics. F uses BTC batch 16/microbatch 16, initial LR 1e-4; E uses TE-DS batch 32/microbatch 4, initial LR **1e-5**. Source config model/optimizer/front-end compatibility is checked. The failed SWD 3e-5 candidate is not promoted.

Training is an update stream with replacement, not an epoch pass. Within each allowed corpus, draw uniformly from supervised F windows (108 frames) or encodable native E crops. Mixed global batches are interleaved equally by source. Existing loss kernels divide the summed loss by the actual supported frames/non-PAD tokens in the whole global batch before accumulating gradients across microbatches.

For base budget B, use the initial LR through update B/2, half LR through 3B/4, then quarter LR. The doubled arm keeps the same absolute milestones and continues at quarter LR. There is **no early stopping** or adaptive validation-driven LR decay. A complete run reaches its declared update count even if its best checkpoint appeared earlier. Interrupted or changed stages cannot resume; only completed stages with matching identities/hashes can be reused.

Every 100 updates, observe **both** validation corpora for **every** arm:

- F selects the earliest strict maximum of the equal-corpus mean duration-weighted Tetrads.
- E selects the earliest strict minimum of the equal-corpus mean token CE, computed separately per corpus before averaging. CE excludes unencodable targets; free-running scoring retains their audio.

These newly trained source-only controls also use joint-development selection. They are not untouched cross-source controls, and the historical source-validation-selected scores are context rather than matched causal controls. Changing the selection/schedule recipe is why fresh controls are necessary. F/E keep different selection criteria; this remains a system comparison, not an equal-input architecture ablation. E's known CE/recognition mismatch is retained explicitly and assessed through endpoint recognition rather than silently reselecting by Tetrads.

The doubled budget also doubles the number of checkpoint-selection opportunities. Its selected-score difference includes that effect; report terminal-checkpoint differences alongside it rather than attributing every selected-score gain solely to more optimization.

Save `best.pt` and `last.pt`. Evaluate both on full raw-reference timelines, separately for GuitarSet and SWD, with Root/MajMin/Triads/Tetrads and metric-specific eligible/excluded seconds. E uses strict greedy decoding, at most 512 tokens per crop, and reports forced stops and duration-weighted segmentation. Restore model mode and all training RNG streams after observation. Selection checks and endpoint scoring must not modify weights or alter the mixed B-update prefix.

Keep per-song LABs, F logits and E generated tokens so the imported ZIP can be independently rescored, including common duration-based per-quality scores. F's existing supported-gold-interval quality diagnostic is not the same as E's duration-weighted quality scores; do not compare those as though they shared a denominator. Inspect quality support and failures after overall recognition; no confidence threshold or component-distillation decision is selected here.

## Kaggle steps

1. Import **b09_fe_multicorpus.ipynb**, enable Internet and a GPU, then run cells in order. Setup installs the package and activates `src` in the live kernel to prevent the earlier missing-`acr` error. The pinned author TE-DS checkout is verified locally; its source is not redistributed.
2. Download/verify GuitarSet and SWD through the existing readers. Prepare or validate four full caches. Preprocessing is shared by smoke and full training; a source/config/runtime mismatch must be investigated using a fresh cache path, not overwritten.
3. Run the CPU smoke matrix: full model topologies, global batch four/microbatch two, B=2 and 2B=4 updates. F keeps two complete train recordings per corpus because their first 108 frames may all be OOV; validation uses 108-frame prefixes. E uses the first native crop from two train/two validation recordings per corpus. Short E decoding (eight tokens) and forced stops are diagnostics, not performance results.
4. Run the full GPU matrix. It executes sequential profile/train subprocesses for each arm/family; profiling allocates real gradients/Adam state, then training starts fresh. No full-run wall-time estimate is established yet; the notebook prints exact update progress. GPU memory failures require preserving the failed stage and investigating the microbatch policy, not silently shrinking the global batch.
5. Run verify/export. It checks 32 stages across smoke/full modes, profile links, initialization, budgets, prefix sampling, raw frame/event reference equality and artifact inventories. Export checkpoints, source metadata/index/reference/config/split snapshots, histories and predictions; exclude audio, native features and upstream code.
6. Download **`b2-fe-mixture-seed20261119-results.zip`** and place it in local `runs/imports/`. Independent verification must precede any claim of improvement.

From an installed local environment, a single smoke arm can also be exercised through `python -m acr.experiments.baselines.mixture --help`. New code lives in [the input adapter](../../src/acr/data/multicorpus.py) and [one experiment controller](../../src/acr/experiments/baselines/mixture.py); historical training/data modules are unchanged.

## Decision and limits

Local setup proof passes 143 tests, static checks for 26 notebooks/34 configs, and the actual notebook's cache-validation/CPU-smoke cells for all eight arms (16 isolated stages). Both mixed B-update prefixes match exactly. One production-size global-batch optimizer step also passes on CPU for each family (F 16/16; E 32/4). Checkpoint state hashes and sealed artifacts are independently checked. A final spacing-only readability pass preserves both Python ASTs; its hashes and final-source tests are retained in [the setup proof](../../reports/baselines/b2-mixture/setup-verification.json). CPU timings are not CUDA throughput or memory evidence. Clone/install/network setup, full CUDA trajectories and the complete real-result export remain unexecuted locally; export ZIP behavior is exercised with test fixtures.

Compare mixture versus the corresponding fresh source-only control **within each target corpus**, for both selected and terminal checkpoints. Compare mixture-double versus mixture separately as added compute/exposure. Do not hide a target regression inside a pooled-duration score or treat eight conditions as eight seeds. Retain negative outcomes.

A promising single-seed result justifies matched additional seeds, not final teacher promotion. A corpus tradeoff must remain explicit; no post-hoc sampling-ratio, learning-rate or checkpoint sweep is authorized by this screen. Full confidence/calibration, rare-quality reliability, F/E complementarity, untouched evaluation and student distillation remain later work. Historical validation exposure, corpus/split differences, label support and absent near-duplicate auditing limit conclusions.
