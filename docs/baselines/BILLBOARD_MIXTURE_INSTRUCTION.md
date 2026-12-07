# B5: shared-chroma F/E controls with Billboard

[Tiếng Việt](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) · [Kaggle b13](../../notebooks/baselines/b13_billboard_chroma_fe.ipynb) · [Plan](../../configs/baselines/billboard-mixture.json)

## Question and status

Does adding the admitted labeled Billboard representatives improve BTC/F and TE-DS/E under a fixed compute allocation? This implements the next slice after [Billboard admission](BILLBOARD_ADMISSION_INSTRUCTION.md). **Full Kaggle GPU results are pending.** Local preparation, tests and CPU smoke establish execution, not model accuracy.

Every condition starts fresh from seed **20261119**. Neither historical rollon-0 b12 scores nor old selected checkpoints substitute for the new control. The input recipe changes for both arms together; only the data allocation changes between the two new arms.

| Family | Control | Candidate | Updates | Global / microbatch |
|---|---|---|---:|---:|
| BTC/F, 24D input, 170 outputs | GuitarSet/SWD 50/50 | GuitarSet/SWD/Billboard 25/25/50 | 2,000 each | 16 / 16 |
| TE-DS/E, 24D input, unknown-289 decoder | GuitarSet/SWD 50/50 | GuitarSet/SWD/Billboard 25/25/50 | 1,800 each | 32 / 4 |

There are **four full training runs and four isolated GPU profiles**, plus four two-update CPU smokes and four CPU profiles. No early stopping: 7,600 full optimizer updates overall. Validation monitoring is every 100 updates, with the unchanged absolute LR milestones. F selects earliest strict maximum equal-GuitarSet/SWD Tetrads; E selects earliest strict minimum equal-GuitarSet/SWD token CE. Billboard validation is always secondary and never selects a checkpoint. Report selected and terminal results for all three corpora.

The candidate halves the old-source exposure at fixed global batch/update count. It tests a practical allocation recipe, not extra data at identical old-source exposure, equal supervised-token budget or equal wall time. The runner records examples, scored frames/tokens and unique examples by source. The two architecture families retain their different temporal contexts and capacities; this is not an isolated F-versus-E architecture ablation.

## Data and input contract

- GuitarSet: players 00–03 train, 05 development validation; protected player 04 is excluded. SWD: frozen composition fold 0, 38 train/10 validation recordings. Billboard: only 367 `train_labeled` representatives and 110 development representatives, preserving duplicate groups. Hidden/test Billboard annotations remain unused.
- The cache builder validates pinned source archives and LF-normalized split hashes. It never interprets CRLF-versus-LF bytes as a changed grouping. Exact waveform overlap between GuitarSet/SWD and exact whole-feature sequence collisions across corpora/partitions are rejected. Billboard lacks audio, so absence of all acoustic/work overlap is still not certified.
- Reuse pinned NNLS binaries with a **separate rollon-1 transform**. Extract whole GuitarSet/SWD recordings once; read official whole-record Billboard chroma as supplied. Preserve raw normalization none, A-first bass/treble order, global tuning, whitening 1, shape 0.7. Historical Billboard binary/sample-rate/block provenance remains incomplete; this is documented feature compatibility, not exact numerical extractor reproduction.
- One raw cache serves both families. F takes every second native frame to preserve 2048/22050-s spacing and its 108-frame window. E samples 257×24 values on the 0.1-s grid. N stays N, OOV/gaps stay ignored for F or X in E; unsupported chords are not simplified into supported targets.
- F's scalar mean/std fits **only GuitarSet/SWD train values**, then is shared across both arms and applied to all three corpora. Neither Billboard nor validation values influence it. E uses raw chroma and the original input LayerNorm.

New cache layout: `data/processed/whole-record-nnls1/{smoke,full}/{guitarset,swd,billboard}/`. Each record NPZ stores native times, raw chroma and project labels. References, event index and source audio hashes are separate sealed JSON artifacts. No native CQT cache needs to be built for b13. Historical b11/b12 cache paths and NNLS implementation stay unchanged.

## Stable crop duration and revised admission counts

The initial admission used absolute `end - start`. For some full crops, floating-point cancellation produced 25.60000000000002 s, causing the strict codec to reject a mathematically 25.6-s crop. Runtime preparation now constructs relative intervals with an explicit **25.6-s full-crop duration**, matching native sample-aligned geometry. It changes no raw chord symbol or annotation onset. A long-recording regression test prevents recurrence.

Billboard's prepared index has **3,276 train / 985 validation crops**. With stable geometry, **2,870 train / 877 validation crops** have both usable features and encodable targets, retaining **20.1051 / 6.1260 hours**. These supersede the initial audit's conservative 2,389/753 counts. The new index admits 481/124 additional crops; it loses none of the previously accepted crops, and every previously accepted token sequence has the same hash. True grid/endpoint-invalid targets remain invalid: 135 train/33 validation; feature-uncovered cases are 277/80, with overlapping rejection reasons.

Do not call this annotation repair or a measured accuracy improvement. The original admission report remains a historical snapshot; the prepared cache/index and setup verification describe the executed protocol.

## Full-reference evaluation, including missing observations

All raw validation reference duration is retained. Invalid E target sequences are excluded from CE/training, but their feature-bearing audio crops are still decoded from SOS. For a partially observed final crop, E decodes only the feature-observed duration, then emits an explicit X tail. A fully unobserved crop emits X throughout, without pretending a model decoded a sequence.

Billboard has **98 partially/fully unobserved validation crops**, including **two entirely unobserved** final crops; the corresponding train counts are 330 and one. These are continuous-duration coverage counts, distinct from the 80/277 crops whose required input grid fails feature coverage. The index records both. E's supported feature domain ends at the last native frame plus one native hop, capped to the published annotation extent. F's final frame cell is capped at its last sampled frame plus the F hop; any remaining reference tail is explicitly X. No missing tail is dropped from a recognition denominator or silently labeled N.

This preserves the original model-specific time-grid conventions; it does not certify waveform duration/alignment for feature-only Billboard. Ground-truth duration establishes the published reference domain, not a supplied chord prefix or boundary sequence. NNLS nearest-grid tolerance is at most one native hop. Full recording context is offline; no causal/streaming claim follows.

## Run b13 on Kaggle

1. Import the current b13 file, enable Internet and a GPU, then run cells in order. Setup pulls GitHub, installs/activates `acr` in the live kernel and runs regression checks. On a fresh session, external-E tests may skip until its pinned source is cloned; subsequent actual-model CPU smoke exercises that source.
2. Build/reuse pinned NNLS tools and derive the separate rollon-1 transform. Download hash-verified GuitarSet/SWD audio and official Billboard archives. No Billboard audio is requested or downloaded.
3. Prepare smoke caches from two train/two development recordings per corpus. Full recordings are extracted even for smoke, so context is consistent; validation scoring is shortened for this pipeline check. Run four CPU profiles and four fresh two-update smokes with E decode cap eight. Their metrics are not accuracy results.
4. Prepare full common caches for **300 GuitarSet + 48 SWD + 477 Billboard** representatives, then run the four isolated GPU profiles/training conditions. Preprocessing can resume sealed per-record work under the same source/recipe; it re-extracts unsealed work rather than trusting it. Unexpected files, changed source/recipe, corrupt sealed artifacts or changed split stop reuse. Do not change source/dependencies mid-session.
5. Model training has **no optimizer-state resume**. Preserve an incomplete/failed stage and use a fresh `RUN_TAG`; complete stages are reused only after identity/artifact/profile-link checks. Preparation recovery is not optimizer recovery.
6. Export and download both:
   - `b5-billboard-fe-seed20261119-results.zip`
   - `b5-billboard-fe-seed20261119-results-checkpoints.zip`

Place both in `runs/imports/` and retain the Kaggle version/output until review. The checkpoint ZIP holds four selected full weights. The results ZIP keeps full selected/terminal timelines, compact frame decisions, event CSV/quality diagnostics, references, source/config snapshots, training histories and exposure. **170-way frame logits are omitted in this protocol** to reduce downloads; event probability diagnostics require selected-checkpoint replay for independent numerical confirmation. Raw audio, feature caches, plugin binaries and terminal/smoke weights are excluded. Argmax decisions suffice for independent full-timeline recognition rescoring; do not claim saved probability evidence that was deliberately omitted.

Inspect per-corpus Root/MajMin/Triads/Tetrads, class support/N behavior, segmentation and X coverage alongside the unchanged two-corpus selection objective. One seed and repeatedly used development splits support screening only. A gain does not establish rare-chord reliability, a single-corpus/five-fold benchmark, universal multicorpus superiority or student/KD benefit.

## Local validation

New tests exercise weighted and historical sampler traces, normalization exclusion, target/feature masking, fully unobserved crops, compact output, atomic per-record recovery, hash corruption and stable long-record duration. Existing runner/evaluator/notebook contracts remain covered. [Setup verification](../../reports/baselines/billboard-mixture/setup-verification.json) records **184 passing tests**, all six real smoke/full caches, and eight isolated CPU profile/train stages. Full raw caches contain 300 GuitarSet, 48 SWD and 477 Billboard records. All 4,675 train/validation E feature views have finite 257×24 geometry. Control F training has 740 GuitarSet/655 SWD windows; Billboard adds 7,837. The full shared scalar is mean 0.4142470885/std 0.7744170709 from 278 control-train recordings only. Four actual two-update CPU runs pass shared-initial-state, normalization, source-exposure, selected reload and complete-timeline checks. Notebook command routing and two-ZIP packaging are tested with fixtures; full GPU export remains pending. GPU VRAM, full training curves and recognition improvements remain unmeasured until Kaggle returns artifacts.

GuitarSet retains the native 394 train/100 validation encodable E crops. SWD now has 260 train/64 validation encodable targets, versus the earlier native cache's 259/64: one additional crop passes stable relative geometry, with no loss or token change among previously accepted crops. All 66 SWD validation audio crops remain in recognition. This is disclosed alongside the Billboard duration correction; old admission/cache artifacts are not rewritten.

## Kaggle setup correction — 7 December 2026

The first fresh Kaggle clone stopped during setup tests, before feature extraction or training. The ZIP-export fixture used `TemporaryDirectory(dir=runs)`, but `runs/` is ignored by Git and absent in a fresh clone. Existing local caches had masked this dependency. The fixture now creates its isolated temporary workspace under the existing project root and still removes its own files automatically. Model code, notebook cells, budgets and cache identities are unchanged. Fresh-checkout reproduction and regression evidence are recorded in [the setup fix report](../../reports/baselines/billboard-mixture/kaggle-setup-fix.json).

For this exact setup error, rerun the notebook's **first code cell**. Its existing `git pull --ff-only origin main` fetches the test correction, then reruns setup tests. No notebook re-import or GPU training restart is needed for this failure, because training had not started. Continue with the remaining cells after setup succeeds.
