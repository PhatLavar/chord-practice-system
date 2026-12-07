# B6: E-only paired waveform augmentation screen

[Tiếng Việt](E_AUGMENTATION_INSTRUCTION-VIE.md) · [b14 notebook](../../notebooks/baselines/b14_e_waveform_augmentation.ipynb) · [Plan](../../configs/baselines/ted-augmentation.json)

## Question and frozen scope

Does a bounded waveform pitch/random-crop augmentation package improve the fitted TE-DS teacher, and does that benefit survive a CQT-to-chroma input change? This follows [B5's frozen E diagnosis](BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-e-diagnosis-and-paper-alignment--7-december-2026). It is not a new architecture, label policy, source corpus or student study. Full Kaggle GPU results are pending.

| Condition | E input | Training view |
|---|---|---|
| `cqt_control` | 257 × 144 log-CQT | Original admitted crop |
| `cqt_augmented` | 257 × 144 log-CQT | Frozen waveform augmentation |
| `chroma_control` | 257 × 24 raw NNLS | Original admitted crop |
| `chroma_augmented` | 257 × 24 raw NNLS | The same frozen augmented waveform as CQT |

Only GuitarSet and SWD audio are used. Preserve the player/composition manifests: GuitarSet players 00–03 train, 05 development; player 04 protected. SWD has 38 train/10 development recordings. No Billboard, SECD, isolated-guitar, hidden/test data, target reduction, pretraining, new seed or student is added. Raw detailed references, explicit N/X and conservative pitch-set mapping remain unchanged. Do not call this the full author benchmark or pTE-DS.

Each of four full jobs starts fresh at seed **20261119**, with **1,800 updates, global batch 32/microbatch 4**, Adam/LR milestones from the existing mixture protocol, 50/50 source examples and no early stopping. There are four GPU profiles, four full training runs (7,200 training updates total), plus four isolated CPU profiles/two-update smokes. Within a representation, control/augmentation start from identical weights; across representations, same-shaped non-input backbone/decoder weights match using the existing frontend initializer.

## What augmentation means here

The [paper](https://arxiv.org/html/2604.24386v1) motivates waveform pitch shifting and random cropping; the pinned author implementation also exposes those operations. This screen uses already-installed librosa rather than the author's SoX backend, so matching the augmentation concept does not establish an identical transform recipe. This first screen makes a deliberately limited, reproducible **frozen bank**, rather than resampling augmentation at every update/epoch:

1. Derive original nonoverlapping crops up to 25.6 seconds and strict unknown-289 targets. Keep original target-ineligible train slots excluded. Keep every original validation crop for recognition, including target-ineligible crops.
2. For each admitted train slot, derive a separate RNG from the fixed seed/corpus/recording/crop. Select one pitch from **−2, 0, +2 semitones** and a new start on a 0.1-second grid within the same recording. Preserve that slot's original duration; even a short tail remains short, so the number of source slots and their durations do not expand.
3. Rebuild training events from the shifted crop position, using the same strict mapper/grid. Retry at most 16 starts if tokens are invalid or exceed 512. If all fail, explicitly fall back to the original admitted start with the sampled pitch. Store retry/fallback status. Never repair collapsed times, simplify a chord, or turn unknown into N.
4. Crop the actual mono waveform, resample to 44.1 kHz, pitch shift using librosa's time-preserving waveform transform, and transpose known root tokens modulo 12. Quality, N/X and onset times remain unchanged by pitch alone. This is not CQT-bin shifting or circular chroma rotation.
5. Right-pad the same resulting waveform to 25.6 seconds and feed it to both the pinned author CQT extractor and the reviewed rollon-1 NNLS plugin. Store a waveform hash shared by the two feature views. E samples the 257-position 0.1-second grid; feature positions at/after original duration are explicitly zero for both representations.

Original/augmented banks retain equal **logical slot counts** and identical source-slot draw streams, not equal target-token counts or label distributions. Random cropping can change target event density and X support. Root/quality/time coverage, actual token exposure, shifts, starts and fallbacks remain visible. A zero-pitch draw is a valid part of the package; it may still change crop position. Frozen single-view augmentation does not establish the effect of online augmentation, the author's full shift range or an individual pitch-versus-crop contribution.

Both representations use **crop-first waveform context** and the same endpoint/padding policy. This differs from B13 whole-record NNLS/global-tuning context and historical native-CQT tail handling. Therefore all four controls are fresh; old b11/b12/b13 scores or checkpoints cannot substitute for a new control. Across CQT/chroma the input layers have different widths/parameter counts, so this is a practical frontend comparison, not a pure information-loss ablation.

## Cache, integrity and recovery

`data/processed/e-augmentation/{smoke,full}/{guitarset,swd}/` stores one NPZ per recording with both representations and its view geometry/targets/waveform hashes. Separate JSON artifacts retain the index, original references, audio hashes and metadata. Raw archive checksums, LF-normalized split/source hashes, pinned E source, NNLS tools and numerical-library identities are checked.

Preparation commits each finished recording through an atomic `.part` replacement and checksum seal. A matching interrupted preparation can reuse sealed records; an unsealed recording is recomputed. Unexpected files, changed recipe/runtime/source, corrupted sealed files or changed geometry stop reuse. This is **preprocessing recovery**, not optimizer resume. Never change code/dependencies mid-session.

Full model training has no optimizer-state resume. Preserve a failed/incomplete stage, inspect the error and use a fresh `RUN_TAG`. A completed stage is reusable only under matching identity/artifact/profile linkage. GPU profile must precede a fresh training initialization.

## Selection and diagnostics

Every 100 updates, select the earliest strict minimum equal-source validation **token CE** on unchanged target-encodable original crops. No diagnostic or free-running score reselects weights. Report selected and terminal raw-reference Root/MajMin/Triads/Tetrads on all original development audio; metric-specific exclusions are reference-derived, never prediction-derived.

After each complete condition, load the selected weights on CPU and run the existing gold-prefix token diagnostic on original eligible validation crops. Save phase CE/accuracy, first-root errors, premature EOS counts and continuation probabilities alongside full-validation generated single-X counts and X duration. Verify model-state hash before/after. Gold-prefix quantities are conditional diagnostics, not free-running recognition or calibrated confidence. Invalid validation targets remain in recognition even though they cannot enter token CE/probes.

Judge augmentation within each representation and inspect each corpus separately. A Tetrads gain accompanied by worse X-on-known/root/EOS/segmentation behavior is not an automatic E promotion. One seed on repeatedly used development pools is screening only. A positive screen can motivate matched-seed confirmation; a failed screen should be preserved and interpreted before another sweep. This task does not promise augmentation will fix E.

## Running b14 on Kaggle

1. Import the current b14 notebook, enable Internet + GPU, and run cells in order. The first cell pulls main, installs/activates `acr` in the live kernel and runs regression tests. On a fresh session the external-E test may skip before the author checkout is downloaded; actual-model smoke later uses the pinned source.
2. Install compiler/SDK tools, bootstrap pinned NNLS, derive the separate rollon-1 transform, clone/verify pinned TE-DS and download the original hash-pinned GuitarSet/SWD releases. This notebook needs audio only from these two already admitted sources.
3. Prepare smoke banks from the first crop of two train/two validation recordings per corpus. Run the four actual-transform CPU profiles/two-update smokes and frozen diagnostics. An eight-token smoke cap tests execution, not accuracy.
4. Prepare full paired banks for 300 GuitarSet + 48 SWD recordings, then the four isolated GPU profile/train jobs. Waveform/NNLS/CQT preparation adds CPU cost; per-record progress and checksum recovery are available. No exact wall time or VRAM is promised before returned GPU artifacts.
5. Download **both** `b6-e-augmentation-seed20261119-results.zip` and `b6-e-augmentation-seed20261119-results-checkpoints.zip` into `runs/imports/`. Retain Kaggle output/version until review.

Results include selected/terminal event timelines, histories, phase/EOS diagnostics, exposure, original references, transformation/index metadata and source/config snapshots. The separate checkpoint ZIP contains four selected full weights. Raw audio, feature arrays, external source/binaries and terminal/smoke weights are excluded.

Local preparation/proof is recorded separately from pending full GPU results. SECD/isolated-guitar remain in the [future F auxiliary-data plan](F_AUXILIARY_DATA_PLAN.md).

## Local validation before GPU execution

[Setup verification](../../reports/baselines/e-augmentation/setup-verification.json) records **194 passing regression tests**, including ten new recipe/identity/smoke-domain/cache/export tests. A tracked-files-plus-patch snapshot with no ignored runs/raw/cache passes the ten recipe and three repository-layout tests. Actual source audio creates two complete smoke caches: eight recordings, twelve paired waveform views and 24 finite CQT/NNLS feature arrays. Four isolated full-topology CPU profiles/two-update training runs complete; paired initialization/backbone, original validation, logical slot sampling, source exposure, selected reload and frozen phase diagnostics pass. Smoke accuracy is not a performance result.

[The exhaustive full-source/transform plan](../../reports/baselines/e-augmentation/full-source-plan.json) checks 300/48 source recordings, 394/260 admitted train slots and 100/66 raw validation crops (100/64 CE-eligible). All 654 augmented slots have valid bounded waveform geometry/targets; no fallback is needed in that plan. **Full paired feature extraction is deferred to Kaggle**, as is full GPU training/export. There is no local full-run accuracy or measured full GPU memory claim.
