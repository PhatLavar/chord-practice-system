# B4: paired frontend seed confirmation

[Tiếng Việt](FRONTEND_REPEAT_INSTRUCTION-VIE.md) · [Kaggle notebook b12](../../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb)

## Question and status

Prepared on 7 December 2026 after the [verified b11 screen](FRONTEND_COMPARISON_INSTRUCTION.md). Does the positive CQT → NNLS-24 recognition change repeat under new random initializations and sampling streams? **Imported GPU artifacts and independent scoring passed on 7 December 2026; selected-checkpoint forward replay is recorded separately below.** The preparation checks remain historical execution evidence.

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

[Setup verification](../../reports/baselines/frontend-comparison/repeat-setup-verification.json) records **170 passing unit/regression tests**, including full-model BTC/TE-DS chroma backward/decode, repeat seed/sampler/initialization checks, paired statistics, mismatch rejection, export inventory/hash checks and existing-kernel package activation. The b12 routing test executes its actual `run_matrix` function with subprocesses mocked; ZIP tests use fixture weight files. Static checks cover **29 notebooks and 38 configs**. This was the setup gate before the now-imported Kaggle run. Local work does not rerun training; the imported full matrix is audited below.

## Imported GPU result — 7 December 2026

Both b12 ZIPs are present: 191,221,588 bytes of results and 365,984,797 bytes of selected weights. The results ZIP has 2,161 members (2,160 manifest files); the checkpoint ZIP contains exactly eight selected full checkpoints. Executed revision: `3507e7d8d8c9d57986b8cdd80942c3a0850bfbf1`. This review adds no training, new selection, corpus or student.

### Paired selected Tetrads deltas

Values are chroma minus CQT in **percentage points**. Seed 20261119 is explicitly reused from the audited b11 run, not retrained.

| Family / corpus | 20261119 historical | 20261120 new | 20261121 new | Three-seed mean ± sample std | Positive seeds |
|---|---:|---:|---:|---:|---:|
| F / GuitarSet | +2.674 | +3.382 | +2.048 | +2.701 ± 0.668 | 3/3 |
| F / SWD | +4.482 | +7.987 | +6.623 | +6.364 ± 1.767 | 3/3 |
| E / GuitarSet | +2.590 | −0.097 | +2.429 | +1.641 ± 1.507 | 2/3 |
| E / SWD | +2.242 | +1.513 | −0.778 | +0.992 ± 1.576 | 2/3 |

Combined three-seed mean selected Tetrads is **23.01 → 25.71%** for F/GuitarSet, **46.97 → 53.33%** for F/SWD, **8.68 → 10.32%** for E/GuitarSet and **16.14 → 17.14%** for E/SWD. Equal-corpus mean paired deltas are **F +4.533 ± 1.067**, **E +1.317 ± 0.954** points. Each family's equal-corpus delta is positive in all three seeds; this does not mean every corpus improves in every seed.

The two **new** seeds alone give F +2.715/+7.305 points and E +1.166/+0.367 points on GuitarSet/SWD. The small new E changes matter: the historical seed's larger benefit should not dominate interpretation. The exported two-seed summary was recomputed from independently rescored endpoints and matches. [Combined evidence](../../reports/baselines/frontend-comparison/repeat-comparison.json) keeps new-only and historical-plus-new aggregates separate and records Root/MajMin/Triads as well.

F selects update 1,800 in both conditions at seed 20261120 and update 2,000 at seed 20261121. Both E conditions select the terminal update 1,800 at both seeds. Terminal F chroma-minus-CQT remains positive for each corpus/seed; combined means are +2.558 GuitarSet / +6.860 SWD points. E selected and terminal scores coincide.

### Limits retained after the repeat

- **F's recognition benefit repeats across seeds on this mixture/split.** Fragmentation remains: GuitarSet predictions increase from 1,589 to 1,783 segments at seed 20261120 and 1,687 to 1,777 at seed 20261121, versus 736 reference segments. GuitarSet overseg scores decline while underseg scores improve. SWD overseg changes vary by seed. Do not claim universally improved segmentation.
- **E's corpus-specific benefit is inconsistent, and absolute recognition remains low.** On GuitarSet its predicted-X duration changes 78.15 → 67.15% and 70.33 → 51.03%; on SWD it rises 10.86 → 15.60% and 10.69 → 17.44%. GuitarSet E predicts only 234/281 chroma segments versus 736 references; SWD predicts 351/347 versus 812. All new full selected E crops finish without forced stops. Natural EOS does not establish correct boundaries or chords.
- Rare/non-triad learning is not established. For example, chroma min7 duration-conditioned Tetrads remains zero in the new F and E runs on both corpora. Keep duration-based quality diagnostics distinct from event macro recall or precision/coverage measures.
- Three seeds describe initialization/sampling sensitivity on repeatedly reused development data. Recordings share players/progressions/compositions; recording wins and seed spread are not independent-test significance, formal non-inferiority or a literature-matched benchmark. Joint mixture training still lacks single-source controls for a multicorpus benefit claim. The NNLS/Billboard rolloff compatibility issue remains open.

**Decision:** strengthen the case for chroma as F's frontend candidate on the current two-corpus recipe. Keep E's frontend decision conditional: the repeat supports a small positive equal-corpus average, not consistent per-corpus superiority or a strong event teacher. Do not promote the final teacher pair, add auxiliary datasets or start KD automatically. A later bounded E investigation should focus on its low recognition/undersegmentation under the current budget; this review does not diagnose a causal architecture or optimizer failure.

### Verification and reproduction

[Seed 20261120 audit](../../reports/baselines/frontend-comparison/repeat-seed20261120-verification.json) and [seed 20261121 audit](../../reports/baselines/frontend-comparison/repeat-seed20261121-verification.json) pass CRC/manifest/weight checks, executed Git source/config snapshots, **32 total profile/train stages** and **64 independently rescored endpoints**. They verify earliest-best selection, checkpoint state hashes/input dimensions, shared paired initial backbones, references, LR, sampling hashes and exposure. Twenty-four intentionally omitted terminal/smoke weights are accounted for. No protected player-04 test data is scored.

Across the new seeds, full runtime/inputs match and initial backbones differ. Parsed input metadata, train normalization, frame targets, crop rosters, references and feature artifact hashes match the historical anchor. GuitarSet F's native metadata file has different serialization bytes (therefore a different SHA and corresponding NNLS identity field), while parsed metadata and feature hashes are identical. The verifier checks each archive's own declared digest; it does not require unequal JSON encodings to hash identically. The sole changed production source since b11 is frontend seed orchestration; model, extractor and optimizer implementations are unchanged.

Reproduce each audit with `python tools/verify_frontends.py --seed 20261120 --results runs/imports/b4-cqt-chroma-fe-paired-seeds-results.zip --checkpoints runs/imports/b4-cqt-chroma-fe-paired-seeds-results-checkpoints.zip --output reports/baselines/frontend-comparison/repeat-seed20261120-verification.json`, then repeat for 20261121. Rebuild the independently checked new-only and combined tables with `python tools/summarize_frontend_repeats.py`. These helpers contain no training or reselection path. Selected forward replay uses the existing reviewed validation feature reconstruction, with its own provenance checks; it does not refit normalization or re-extract training data.

Selected forward replay is now complete for [seed 20261120](../../reports/baselines/frontend-comparison/repeat-seed20261120-checkpoint-replay.json) and [seed 20261121](../../reports/baselines/frontend-comparison/repeat-seed20261121-checkpoint-replay.json). All **eight selected weights** reproduce **147,060 frame decisions** and **664 event-crop token sequences/forced-stop flags**, with **zero changed decisions**. All F metric deltas are zero and model states remain unchanged. Maximum absolute F logit differences are 0.000353 for CQT and 0.00000954 for chroma; do not claim bitwise numerical/feature replay across runtimes. Both new CQT-E checkpoints are actually decoded; historical B2 replay is not substituted for these seeds.

Reproduce forward replay after the reviewed `runs/b4-frontend-review` validation reconstruction exists: `python tools/replay_frontends.py score --seed 20261120 --results runs/imports/b4-cqt-chroma-fe-paired-seeds-results.zip --checkpoints runs/imports/b4-cqt-chroma-fe-paired-seeds-results-checkpoints.zip --output reports/baselines/frontend-comparison/repeat-seed20261120-checkpoint-replay.json`, then repeat for 20261121. This requires the admitted local validation CQT caches and pinned external E source from the original replay workflow. The summarizer checks and links both replay reports when present. Production source/config/notebooks are unchanged by this review, so the existing 170-test setup result remains applicable; no unrelated training/regression run is added.

Follow-up authorized on 7 December 2026: [B5 Billboard admission](BILLBOARD_ADMISSION_INSTRUCTION.md) audits both teacher interfaces and probes a separate rollon-1 whole-recording recipe. It preserves this historical study, does not reuse its scores as the new data-study control, and starts no model training.
