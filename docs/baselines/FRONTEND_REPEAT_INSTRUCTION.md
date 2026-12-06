# B4: paired frontend seed confirmation

[Tiếng Việt](FRONTEND_REPEAT_INSTRUCTION-VIE.md) · [Kaggle notebook b12](../../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb)

## Question and status

Prepared on 7 December 2026 after the [verified b11 screen](FRONTEND_COMPARISON_INSTRUCTION.md). Does the positive CQT → NNLS-24 recognition change repeat under new random initializations and sampling streams? **Full GPU results are pending.** Local checks establish execution contracts, not recognition accuracy.

Keep the original teacher presentation snapshot and historical seed **20261119**. The new study trains seeds **20261120 and 20261121** from scratch. There are **eight full training runs**, plus eight isolated GPU profiles, eight CPU profiles and eight two-update CPU smokes. Profiles/smokes are execution checks, not extra accuracy seeds.

## Frozen comparison

| Family | Each seed's conditions | Updates per condition | Global / microbatch | Selection |
|---|---|---:|---:|---|
| F: BTC | native 144D CQT; adapted NNLS-24 | 2,000 | 16 / 16 | Earliest strict maximum equal-corpus validation Tetrads |
| E: TE-DS | native 144D CQT; adapted NNLS-24 | 1,800 | 32 / 4 | Earliest strict minimum equal-corpus validation token CE |

No early stopping: 15,200 full optimizer updates overall. Validation is monitored every 100 updates. Report selected and terminal checkpoints; keep E's CE/recognition mismatch visible.

[frontend-repeats.json](../../configs/baselines/frontend-repeats.json) inherits the reviewed [frontend-comparison.json](../../configs/baselines/frontend-comparison.json). The only training change is seed. Reuse the b11 feature contract, normalization, contexts, vocabulary, optimizer and absolute LR schedule. Seeds reach both model initialization and the source sampler. Within each seed, CQT/chroma share common backbone/decoder initial tensors, sample draws, LR and exposure; between seeds initial states and draws change. Dropout/CUDA trajectories need not be identical between representations.

Training remains the **50/50 GuitarSet/SWD mixture**, with per-corpus reporting. GuitarSet players 00–03 train, 05 development validation; player 04 stays protected. SWD fold 0 is composition-grouped, 38 train / 10 validation recordings. This is not a single-corpus training ablation or five-fold evaluation. No augmentation, new corpus, Billboard admission, auxiliary clip dataset or student is added.

## Run on Kaggle

1. Import **b12**, enable Internet and a GPU, then run cells in order. Use the current notebook from GitHub; leave b11 as the historical one-seed entry point.
2. Setup pulls source, installs dependencies and activates `project/src` in the running kernel. NNLS host/plugin and TE-DS source remain pinned to the b11 versions.
3. Native CQT caches and NNLS caches are prepared once and validated before reuse. Both seeds use the same caches. A fresh Kaggle session must download audio and compute these caches again; no feature-cache upload is required.
4. Finish CPU smoke for both seeds before full GPU training. Its eight-token decode cap is intentionally short; its metrics are not screening results.
5. Run the full cell: four runs per seed, each in an isolated subprocess. Keep the session outputs until review. A completed stage is reused only when its identity and artifact hashes match. An interrupted stage is preserved and cannot resume optimizer state: use a fresh `RUN_TAG` to restart. Do not pull changed source midway through training.
6. Export and download **both** files:
   - `b4-cqt-chroma-fe-paired-seeds-results.zip`
   - `b4-cqt-chroma-fe-paired-seeds-results-checkpoints.zip`

Place both ZIPs in `runs/imports/`. The first contains source/config snapshots, stage records, predictions, selected/terminal diagnostics, per-seed comparisons, the two-seed aggregate and historical report. The second contains **eight selected full checkpoints**. Audio/features, plugin binaries, external E source, and terminal/smoke weights are excluded. Downloading results first is useful if the connection is slow; retain the checkpoint ZIP for verification.

Existing b11 result ZIPs are not required as Kaggle inputs. Existing b11 training folders must not be renamed into this experiment: changed source/seed identities will be rejected.

## Reading the output

The aggregate at `inputs/repeat-summary.json` reports each seed's CQT/chroma score, mean, sample standard deviation, paired delta in **percentage points**, and positive-seed count for Root/MajMin/Triads/Tetrads. It covers both selected/terminal checkpoints and each corpus/equal-corpus mean. The automatic aggregate contains **only the two new seeds**. Historical seed 20261119 is printed and snapshotted separately with its audited archive hashes; it is not rerun or silently added to the mean. After importing the new artifacts, review protocol compatibility before producing a clearly labeled combined three-seed table.

Review per-quality/recording metrics, segmentation, predicted X duration, forced stops and runtime alongside Tetrads. A positive mean with a negative seed or corpus needs discussion. Two-seed sample spread is descriptive, not a significance test, formal non-inferiority result or evidence of generalization to unseen corpora. Repeated development-set use limits every conclusion. No frontend or teacher is promoted automatically.

The author NNLS defaults still use roll-on 0; official Billboard features document 1% rolloff. This repeat does not resolve that future compatibility issue. SECD/isolated-guitar remain [documentation only](F_AUXILIARY_DATA_PLAN.md), and student supervision stays deferred.

## Local acceptance evidence

[Setup verification](../../reports/baselines/frontend-comparison/repeat-setup-verification.json) records **170 passing unit/regression tests**, including full-model BTC/TE-DS chroma backward/decode, repeat seed/sampler/initialization checks, paired statistics, mismatch rejection, export inventory/hash checks and existing-kernel package activation. The b12 routing test executes its actual `run_matrix` function with subprocesses mocked; ZIP tests use fixture weight files. Static checks cover **29 notebooks and 38 configs**. The actual-corpus b12 smoke/profile/export matrix and full GPU repeats have not been executed locally; they are the next Kaggle action.
