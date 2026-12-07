# B6: E-only paired waveform augmentation screen

[Tiếng Việt](E_AUGMENTATION_INSTRUCTION-VIE.md) · [b14 notebook](../../notebooks/baselines/b14_e_waveform_augmentation.ipynb) · [Plan](../../configs/baselines/ted-augmentation.json)

## Question and frozen scope

Does a bounded waveform pitch/random-crop augmentation package improve the fitted TE-DS teacher, and does that benefit survive a CQT-to-chroma input change? This follows [B5's frozen E diagnosis](BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-e-diagnosis-and-paper-alignment--7-december-2026). It is not a new architecture, label policy, source corpus or student study. The returned Kaggle runs are verified below; this augmentation package is not promoted as a general E improvement.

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

Local preparation/proof is recorded separately from the returned full GPU results below. SECD/isolated-guitar remain in the [future F auxiliary-data plan](F_AUXILIARY_DATA_PLAN.md).

## Local validation before GPU execution

[Setup verification](../../reports/baselines/e-augmentation/setup-verification.json) records **194 passing regression tests**, including ten new recipe/identity/smoke-domain/cache/export tests. A tracked-files-plus-patch snapshot with no ignored runs/raw/cache passes the ten recipe and three repository-layout tests. Actual source audio creates two complete smoke caches: eight recordings, twelve paired waveform views and 24 finite CQT/NNLS feature arrays. Four isolated full-topology CPU profiles/two-update training runs complete; paired initialization/backbone, original validation, logical slot sampling, source exposure, selected reload and frozen phase diagnostics pass. Smoke accuracy is not a performance result.

[The exhaustive full-source/transform plan](../../reports/baselines/e-augmentation/full-source-plan.json) checks 300/48 source recordings, 394/260 admitted train slots and 100/66 raw validation crops (100/64 CE-eligible). All 654 augmented slots have valid bounded waveform geometry/targets; no fallback is needed in that plan. Full paired feature extraction and GPU training were subsequently executed on Kaggle; the preceding local proof did not establish full-run accuracy or GPU memory usage.

## Verified b14 GPU result — 7 December 2026

Follow-up: the [read-only target-policy audit and proposed paired control](E_TARGET_POLICY_PLAN.md) are complete. Production targets remain unchanged; the design handles explicit SWD degrees and newly invalid crop geometry before a future GPU run.

Both uploaded ZIPs execute revision `17605f0ba1b7c5e492f8f3bd6e42a26a37a4e1cf`. The [artifact audit](../../reports/baselines/e-augmentation/result-verification.json) passes safe-path/CRC/manifest/source/config checks, rederives all control/augmented target rows and deterministic sampling histories, and verifies all four selected checkpoint states. All **32 smoke/full × selected/terminal × corpus endpoints** independently rescore, including explicit X intervals, raw-reference denominators and segmentation. Full feature arrays are intentionally absent from the ZIPs, so their metadata hashes alone do not establish a numerical reconstruction of every array.

All four full runs complete 1,800 updates. The earliest minimum validation token CE occurs at update 1,800 in each, so selected and terminal states/results are identical. This is the budget limit, not early stopping or evidence of convergence. Actual training takes 736.98–745.50 seconds per condition (49.37 minutes total), with peak allocated CUDA memory 668,742,656–671,669,760 bytes; preprocessing/profile/diagnostic time is additional.

Selected raw-reference duration-weighted Tetrads, percent; delta is augmented minus its fresh matched control in percentage points:

| Input | Corpus | Control | Augmented | Delta |
|---|---|---:|---:|---:|
| CQT | GuitarSet | 8.629 | 8.094 | −0.535 |
| CQT | SWD | 16.925 | 16.942 | +0.016 |
| Chroma | GuitarSet | 11.826 | 8.338 | −3.488 |
| Chroma | SWD | 20.594 | 23.474 | +2.881 |

The equal-corpus mean delta is −0.260 points for CQT and −0.304 for chroma; these means do not pool seconds across corpora. Equal-source validation CE worsens from 2.3963 to 2.5732 for CQT and 2.3749 to 2.5679 for chroma. Chroma exceeds CQT in both corpora within either bank in this seed, but neither the old whole-record controls nor a universal frontend claim follows from this screen.

### E failure modes remain

The original eligible development targets are identical in all four runs. Gold-prefix premature EOS counts below use the same **502 GuitarSet / 750 SWD required continuation positions**. EOS means the decoder ends a sequence where another reference event should follow; it is conditional on correct preceding tokens, not a count of free-running crop failures.

| Condition | GuitarSet EOS | SWD EOS | GuitarSet predicted X duration | SWD predicted X duration |
|---|---:|---:|---:|---:|
| CQT control | 292/502 | 332/750 | 72.52% | 2.84% |
| CQT augmented | 372/502 | 375/750 | 69.27% | 1.23% |
| Chroma control | 227/502 | 338/750 | 49.72% | 8.17% |
| Chroma augmented | 300/502 | 437/750 | 56.11% | 3.55% |

Augmentation increases premature EOS on both corpora with both representations. Chroma's GuitarSet single-X crops rise from 38/100 to 51/100. Its complete-chord minor recall drops from 26.37% to 2.84%; SWD major/minor recall rises, while dominant-7 recall falls from 10.55% to 6.26%. Supported complex qualities such as min7/dim7/hdim7 still have zero complete-chord correct duration. The SWD Tetrads gain is a real local tradeoff, not evidence that E's continuation or rare-chord problem is solved. Frozen diagnostic weights remain unchanged; the audit checks their binding/counts, not numerical replay of all gold-prefix probabilities.

### Exposure, replay and decision

Each source supplies exactly 28,800 examples per condition with matched logical slot draws and paired initialization. Recropping changes cumulative supervised token units: GuitarSet 578,175→603,576 and SWD 1,168,644→1,188,627. There are 654 augmented slots, no fallback, and 232/207 nonzero-pitch views for GuitarSet/SWD. Thus this compares the declared package, not pitch alone or equal token exposure.

[Selected CPU sample replay](../../reports/baselines/e-augmentation/selected-sample-replay.json) reconstructs the lexically first validation recording per corpus and one nonzero-pitch training waveform per corpus from local source audio. All **24/24 validation crop sequences** (six per checkpoint) match the exported GPU tokens/stop flags exactly. The GuitarSet validation waveform hash matches; the five SWD validation waveforms and both pitch-shifted training waveforms have different byte hashes across runtimes. Source archives match, but byte-identical resampling/pitch transformation is therefore not established. The matching sampled predictions do not establish complete-corpus forward or all-crop probability equivalence.

Keep the fresh **chroma control** as the B6 E reference, retaining all four conditions and the SWD-specific augmented result. Do not promote this frozen augmentation package universally or launch unchanged seed/data sweeps from this review. One seed, reused development pools, a narrow pitch range, librosa backend and one frozen view limit the inference: this does not reject online augmentation, the author's complete recipe, or pitch/crop separately. A next bounded design should first specify a paper-aligned target/base-quality policy comparison with retained detailed raw-reference evaluation; it remains a proposal, not an implemented label change or new run. F auxiliary datasets and student/KD remain deferred.

Reproduce the artifact audit and optional selected sample replay from the repository root with the original ZIPs in `runs/imports/`:

```console
python tools/verify_teacher_recipes.py
python tools/verify_teacher_recipes.py --phase replay
```

Replay requires the pinned external E/NNLS tools and original audio archives. On Windows, WSL must be able to access its temporary audio files. Completed replay output/work paths are protected from overwrite; preserve them before another run. The audit uses assertions, so run Python without `-O`.
