# B2: Frozen GuitarSet/SWD transfer

4 December 2026. Inference is complete for eight fixed-checkpoint source/target cells. No training, checkpoint reselection, calibration, threshold tuning or normalization fitting occurs. These are repeatedly used development validation pools, not untouched test or published benchmark results.

## Frozen choices and input contract

[The plan](../../configs/baselines/cross-corpus.json) binds archive and checkpoint SHA-256 before transfer scoring. All four models use seed 20261119. GuitarSet F is BTC batch 16, selected epoch 49; GuitarSet E is unknown-289 TE-DS budget 300, selected epoch 128. SWD F is BTC epoch 37; SWD E is the original LR 1e-5 TE-DS control, epoch 93. The unsuccessful full-SWD 3e-5 candidate is preserved separately and excluded. The four-crop fitting checkpoints and historical oracle-boundary TCN E are also excluded.

Source optimization budgets and selection rules differ: BTC selects validation Tetrads, TE-DS selects token CE. This is each frozen recipe's transfer behavior, not a matched-compute architecture ablation. The GuitarSet BTC diagonal below is the selected seed's 24.08%, not its three-seed mean of 24.70%.

| Target pool | Validation recordings | Independent grouping | E audio crops | Raw audio seconds | Tetrads-eligible seconds |
|---|---:|---|---:|---:|---:|
| GuitarSet | 60 | Player 05; train players 00–03 | 100 | 1,828.072698 | 1,828.072620 |
| SWD | 10 | Five held-out compositions, two recordings each; train 19 works/38 recordings | 66 | 1,583.336780 | 1,554.748980 |

Player 04 remains protected and is not loaded. Every validation recording and audio crop is included, including SWD's two unencodable target crops. E inference receives feature indices, crop start/duration and SOS, with reference target tokens removed. Raw frame/event reference dictionaries agree exactly within each corpus. Each target's metric eligibility masks agree across all four models; predicted X remains an error on eligible references.

F consumes raw full-record log-CQT at 22,050 Hz, hop 2,048, 144 bins, 24 bins/octave, fmin 32.70319566257483 Hz. Apply the checkpoint's exported **source-training** scalar mean/std on both target corpora: GuitarSet -4.714263647763013 / 2.043066473780713; SWD -5.023375636580356 / 1.9604975579115809. Never use a target cache's fitted statistics or duplicate a 12-bin representation. Source training IDs, cache recipes, source hashes, folds and artifact inventories are checked.

E uses its matching native 44.1-kHz/hop-4,410 CQT front end and 257×144 crops, with unknown-289 vocabulary, no scalar normalization and strict free-running greedy decoding capped at 512 tokens. It receives no gold event boundaries. Both source models in each family have identical model topology, and E front ends match. Pretrained weights are not introduced.

## Verified results

All values below are percentages of pooled eligible duration on the named target. Compare rows within a target column; corpus instrumentation, label support and split questions differ.

| Frozen model / training corpus | Target | Root | MajMin | Triads | Tetrads |
|---|---|---:|---:|---:|---:|
| BTC/F · GuitarSet | GuitarSet | 44.13 | 49.50 | 31.93 | 24.08 |
| BTC/F · SWD | GuitarSet | 35.70 | 35.51 | 22.81 | 17.42 |
| TE-DS/E · GuitarSet | GuitarSet | 34.96 | 41.27 | 26.47 | 23.04 |
| TE-DS/E · SWD | GuitarSet | 6.05 | 4.49 | 2.88 | 1.95 |
| BTC/F · GuitarSet | SWD | 41.00 | 33.85 | 30.40 | 22.29 |
| BTC/F · SWD | SWD | 63.24 | 60.03 | 53.92 | 47.32 |
| TE-DS/E · GuitarSet | SWD | 6.16 | 5.87 | 5.27 | 4.46 |
| TE-DS/E · SWD | SWD | 40.80 | 25.77 | 23.14 | 19.51 |

On GuitarSet, the foreign BTC checkpoint is 6.66 Tetrads points below the native one; foreign E is 21.09 points below native E. On SWD, the corresponding gaps are 25.03 and 15.04 points. Transfer weakness is particularly severe for E; it is not explained solely by unknown-reference exclusion because all models use the same target masks and all four recognition metrics fall.

| E source → target | Merged predicted/reference segments | Duration-weighted over/under scores |
|---|---:|---|
| GuitarSet → GuitarSet | 435 / 736 | 0.92350 / 0.58213 |
| GuitarSet → SWD | 49 / 812 | 0.98243 / 0.13653 |
| SWD → SWD | 242 / 812 | 0.89828 / 0.35595 |
| SWD → GuitarSet | 110 / 736 | 0.97862 / 0.20402 |

Both segmentation scores are better near one, but high oversegmentation scores alone can accompany almost no predicted changes. Cross-source E exhibits severe undersegmentation and poor chord recognition, with zero forced token-limit stops. Complete-duration minor Tetrads recall for GuitarSet E on SWD is zero; SWD E on GuitarSet reaches only 4.71%. Major recall is 12.59% and 4.46%, respectively. [The audit](../../reports/baselines/cross-corpus/verification.json) retains duration support and every quality, including zero-support cases; these are duration recalls, not the historical rare macro event recall.

## Verification and replay limits

[The matrix](../../reports/baselines/cross-corpus/matrix.json) records all scores, denominators, source configs/normalizers, original revisions, checkpoint states, runtime, cache hashes and elapsed times. Local CPU runtime is Torch 2.15.0+cpu / NumPy 2.5.5, whereas original training used Kaggle Torch 2.11.0+cu130 / NumPy 2.1.3. All four state hashes remain unchanged after both target evaluations, and original archive hashes remain intact.

The separate audit verifies 446 sealed artifacts, full LAB coverage and continuity, BTC logit argmax/LAB roundtrips, all generated E token/LAB roundtrips, metric-specific masks, per-quality duration scores and merged segmentation. It recomputes the four metrics directly through mir_eval rather than accepting the saved aggregate. No new inference is performed by the audit.

Both E diagonals reproduce all original tokens (100 and 66 crops) and all four GPU scores exactly. BTC/SWD reproduces every one of 17,051 original frame decisions and every score. BTC/GuitarSet differs at **one of 19,714 frames**: player-05 BN1-147-Gb solo at 9.195102 seconds, BTC ID 112→155. Root rises by 0.005080751 points; MajMin/Triads/Tetrads remain exact. Local feature numerics and CPU/library runtime differ from the export; this check does not isolate which causes the argmax change. Do not describe this diagonal as bit-exact GPU replay.

An operational status-check mistake caused a second complete inference execution into a distinct directory. All eight metric dictionaries and saved LAB/NPZ/token files agree exactly between these local executions. This is deterministic inference reproduction, not a second seed or an independent experiment. Original evidence is retained. The 137-test suite and repository static/notebook checks pass; no notebook or training code changes are needed for this inference-only task.

## Reproduction

From the repository root, with the existing admitted raw sources, caches, pinned external TE-DS checkout and original ZIPs available locally:

```powershell
.venv/Scripts/python.exe -m acr.experiments.baselines.transfer --plan configs/baselines/cross-corpus.json --output runs/b2-cross-corpus-reproduction
.venv/Scripts/python.exe tools/verify_transfer.py --run runs/b2-cross-corpus-reproduction --report runs/b2-cross-corpus-reproduction-audit.json
```

Output must be fresh; partial resume/overwrite is rejected. Keep runs outside docs; version compact evidence under reports. This command does not download raw datasets or redistribute the external TE-DS source. Timing recorded while local verification jobs overlap is not an isolated throughput benchmark.

## Decision

Keep the native single-corpus controls and the failed LR result. Neither E is qualified as a corpus-independent teacher. BTC transfers more successfully in these two directions, but this one-seed result does not establish universal architectural superiority or validate component-wise distillation.

The next useful training comparison is a **prespecified source-mixture control for both families**, measured separately on the same held-out targets against these native baselines. Declare source sampling, train-only normalization, fixed-update versus added-data/compute budgets, and per-source exposure before running; keep held-out player/composition groups out of every mixture. First inspect E crop predictions, silence/X and feature distributions on training data to inform a bounded hypothesis, rather than tuning on transfer scores. The mixture protocol is not implemented or run by this inference task. Poor frozen transfer does not prove that mixed training will fail, and extra data alone is not a demonstrated remedy.

These validation pools have historical exposure. Exact WAV hashes found no collisions between admitted corpora, but no near-duplicate/composition-similarity audit across corpora has been established. Additional seeds, grouped folds, genuinely untouched data and F/E confidence/complementarity checks remain separate requirements before final teacher/student claims.


Subsequent work: the [mixed-source protocol and b09 notebook](B2_MIXTURE_INSTRUCTION.md) are now implemented with fresh matched-update controls for both families. The [returned GPU mixture results are now verified](B2_MIXTURE_INSTRUCTION.md#verified-gpu-results), with a modest F signal and an E tradeoff/negative result. They remain a separate training experiment from the frozen-inference result above.
