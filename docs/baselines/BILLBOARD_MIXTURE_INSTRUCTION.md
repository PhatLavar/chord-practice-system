# B5: shared-chroma F/E controls with Billboard

[Tiếng Việt](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) · [Kaggle b13](../../notebooks/baselines/b13_billboard_chroma_fe.ipynb) · [Plan](../../configs/baselines/billboard-mixture.json)

## Question and status

Does adding the admitted labeled Billboard representatives improve BTC/F and TE-DS/E under a fixed compute allocation? This implements the next slice after [Billboard admission](BILLBOARD_ADMISSION_INSTRUCTION.md). **The one-seed Kaggle GPU screen is complete and audited; see the verified results below.** Local preparation, tests and CPU smoke were execution checks, not accuracy evidence.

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

## Local validation before GPU execution

New tests exercise weighted and historical sampler traces, normalization exclusion, target/feature masking, fully unobserved crops, compact output, atomic per-record recovery, hash corruption and stable long-record duration. Existing runner/evaluator/notebook contracts remain covered. [Setup verification](../../reports/baselines/billboard-mixture/setup-verification.json) records **184 passing tests**, all six real smoke/full caches, and eight isolated CPU profile/train stages. Full raw caches contain 300 GuitarSet, 48 SWD and 477 Billboard records. All 4,675 train/validation E feature views have finite 257×24 geometry. Control F training has 740 GuitarSet/655 SWD windows; Billboard adds 7,837. The full shared scalar is mean 0.4142470885/std 0.7744170709 from 278 control-train recordings only. Four actual two-update CPU runs pass shared-initial-state, normalization, source-exposure, selected reload and complete-timeline checks. Notebook command routing and two-ZIP packaging are tested with fixtures; full GPU export was still pending at that preparation milestone. GPU measurements and recognition results are now recorded in the verified import section below.

GuitarSet retains the native 394 train/100 validation encodable E crops. SWD now has 260 train/64 validation encodable targets, versus the earlier native cache's 259/64: one additional crop passes stable relative geometry, with no loss or token change among previously accepted crops. All 66 SWD validation audio crops remain in recognition. This is disclosed alongside the Billboard duration correction; old admission/cache artifacts are not rewritten.

## Kaggle setup correction — 7 December 2026

The first fresh Kaggle clone stopped during setup tests, before feature extraction or training. The ZIP-export fixture used `TemporaryDirectory(dir=runs)`, but `runs/` is ignored by Git and absent in a fresh clone. Existing local caches had masked this dependency. The fixture now creates its isolated temporary workspace under the existing project root and still removes its own files automatically. Model code, notebook cells, budgets and cache identities are unchanged. Fresh-checkout reproduction and regression evidence are recorded in [the setup fix report](../../reports/baselines/billboard-mixture/kaggle-setup-fix.json).

For this exact setup error, rerun the notebook's **first code cell**. Its existing `git pull --ff-only origin main` fetches the test correction, then reruns setup tests. No notebook re-import or GPU training restart is needed for this failure, because training had not started. Continue with the remaining cells after setup succeeds.

## Verified b13 GPU result — 7 December 2026

Both imported ZIPs pass CRC, complete export/stage manifests, source/config snapshots and all four selected state-dict hashes. Every run used commit `d46707d`, seed 20261119 and the declared fixed budget. [Artifact audit and independent scoring](../../reports/baselines/billboard-mixture/result-verification.json) checks 16 profile/train stages and independently reconstructs/rescores **48 endpoints** (smoke/full × control/candidate × F/E × selected/terminal × three corpora). Compact BTC decisions reconstruct the frame timelines; E tokens reconstruct timelines using observed duration plus explicit X tails. Saved corpus/per-song Root/MajMin/Triads/Tetrads and E quality/segmentation numbers match. No missing feature region is silently removed.

Selected full-run duration-weighted Tetrads (%); delta is percentage points. These are reused development scores, not publication benchmark scores.

| Teacher | Corpus | G/S control | +Billboard | Delta |
|---|---|---:|---:|---:|
| F / BTC | GuitarSet | 25.42 | 24.96 | -0.46 |
| F / BTC | SWD | 53.96 | 49.16 | -4.80 |
| F / BTC | Billboard | 42.34 | 49.80 | +7.46 |
| E / TE-DS | GuitarSet | 9.58 | 7.01 | -2.56 |
| E / TE-DS | SWD | 18.98 | 26.07 | +7.10 |
| E / TE-DS | Billboard | 17.94 | 25.13 | +7.19 |

F selected update is 1,600/2,000 for control/candidate; E selects update 1,800 for both. F's equal-source G/S Tetrads selection value falls **39.69% → 37.06%**. E's equal-source G/S Tetrads rises **14.28% → 16.54%**, but this is a recognition diagnostic: E was selected by **token CE**, which worsens **2.3693 → 2.4642**. Never reinterpret the E checkpoint as Tetrads-selected. Terminal F has the same direction (-0.15/-3.79/+8.74 points on G/S/B); selected and terminal E are identical. Four training stages took approximately 49.1 minutes in total on the reported GPU (excluding feature preparation/setup); measured peak allocation is about 0.42 GiB for F and 0.62–0.63 GiB for E, not total device/process memory.

The fixed-compute tradeoff is material. F control saw 16,000 G + 16,000 S examples; candidate saw 8,000 G + 8,000 S + 16,000 B. E control saw 28,800 + 28,800; candidate saw 14,400 + 14,400 + 28,800. F windows and E crops are different units. This screen cannot separate source-domain interference from reduced old-source exposure, and does not show what additional training at matched old-source exposure would do. Do not compare these numbers directly to historical rollon-0 b12 results.

### Failure modes and chord quality

[Full-duration diagnostics](../../reports/baselines/billboard-mixture/result-analysis.json) retain failures rather than averaging them away. E predicts X on **58.59% → 80.05%** of GuitarSet duration (control → candidate). Its 100 GuitarSet validation crops include **43 → 79** crops emitting exactly one X event. No GuitarSet crop is entirely unobserved: those generated X events are model behavior, not a missing-feature explanation. GuitarSet merged predicted segments fall 264 → 86 against 736 reference segments. On SWD they fall 383 → 114 against 812, and on Billboard 3,888 → 1,560 against 11,232. Undersegmentation scores worsen on all three; a high oversegmentation score alone does not establish good segmentation. Forced-stop count is zero, which establishes decoder completion, not correct chords.

F's Billboard gain includes duration-weighted N recall **0 → 53.57%**, major-chord recall **69.05% → 77.74%**, and minor **42.61% → 50.43%**. However, exact dominant-7 duration recall falls **12.73% → 2.84%** on Billboard and **21.16% → 7.05%** on SWD. Minor-7/major-7 duration recall remains zero. E's Billboard major recall rises 30.80% → 45.30%, while dominant-7 falls 5.52% → 0.70%. These duration statistics use full timelines and metric-specific reference eligibility; they are not the earlier gold-boundary event recall or confidence/coverage measure. The run does not establish a solution for rare/non-triad chords.

### Selected checkpoint forward samples

[CPU sample replay](../../reports/baselines/billboard-mixture/selected-sample-replay.json) chooses the lexicographically first validation recording per corpus before inference: `05_BN1-129-Eb_comp`, `Schubert_D911-08_HU33`, `0022`. Both arms/families are loaded strictly from their selected weights, with frozen exported F normalization and no optimizer or gold decoder prefix. **8,262 F frame decisions, 32 E crop token sequences and 392 F event winners match**, with maximum event-probability error 5.96e-7. Model weights remain unchanged. This is three recordings per model, not all-recording forward/probability replay.

Local feature containers differ in hash from Kaggle containers; raw source/producer/split provenance matches, and sampled decisions agree, but byte-identical feature arrays are not certified. The local transform raw SHA differs solely because of CRLF/LF serialization: its LF-normalized SHA is exactly the exported transform SHA. This was checked without modifying either cache or silently accepting arbitrary tool changes. The all-endpoint audit independently verifies saved decisions; omitted frame logits still prevent all-event probability confirmation from the results ZIP alone.

Reproduce the artifact check with `python tools/verify_billboard_mixture.py --output runs/b5-recheck.json`. Sample replay uses `python tools/replay_billboard_samples.py --output runs/b5-sample-recheck.json` and requires the validated local whole-record NNLS-1 caches plus pinned TE-DS source. Both commands preserve existing evidence by refusing an occupied output path.

### Decision after this screen

Keep the fresh two-corpus F control as the reference for GuitarSet/SWD. Retain the +Billboard candidate as an auditable corpus-specific result; do not promote it universally. E's X collapse and undersegmentation require a bounded diagnostic of train target/X distribution, loss and free-running behavior before more corpus/seed expansion or teacher freeze. Those are hypotheses to test, not identified implementation bugs. If a later experiment tests added data at matched old-source exposure, it also needs a matched extra-compute control. No new run, architecture, label simplification, teacher promotion, student supervision or KD is started by this import review.

## Frozen E diagnosis and paper alignment — 7 December 2026

The reference is [Kim and Park, arXiv:2604.24386v1](https://arxiv.org/html/2604.24386v1). Table 2 reports TE-DS Tetrads **72.0%** and encoder-pretrained pTE-DS **73.2%**, averaged over five folds of 471 pop songs. The unpretrained TE-DS row is already strong; absence of pretraining alone cannot explain this project's large deficit. E remains the author-code Transformer encoder–decoder with SPLIT time/root/quality tokens, not an unrelated invented architecture. Our 289-token N/X contract matches the paper's specification; the pinned public template has only 288 tokens, requiring the separately documented X binding.

The [author template](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/hparams.yaml) and [label loader](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py) are primary implementation references, not proof that every published benchmark setting is released. Important differences from B13 include native 144-bin CQT versus whole-record NNLS 24D, pitch/random-crop augmentation versus none, plateau/epoch scheduling versus fixed updates/milestones, and base-quality label reduction versus conservative exact pitch-set targets. Our greedy grammar also enforces stricter initial/monotone times and N/X pairings than the pinned native decoder. Paper and public-template details are not identical in every field (for example the template's log-scaling flag); do not call B13 a faithful benchmark reproduction merely because model classes are loaded from that repository.

### What was run, without training

[The diagnostic](../../reports/baselines/billboard-mixture/e-diagnostic/diagnosis.json), [frozen sample plan](../../reports/baselines/billboard-mixture/e-diagnostic/plan.json), [target-policy analysis](../../reports/baselines/billboard-mixture/e-diagnostic/target-policy.json) and [verification](../../reports/baselines/billboard-mixture/e-diagnostic/verification.json) retain the full evidence. The [diagnostic command](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/diagnose_billboard_ted.py) reuses existing tested `ted_unknown` helpers. All 825 native caches and **5,101** full/raw crop feature views pass archive hashes, reference/index identity, finite/nonnegative 24D layout, native hop, frame-label lookup, crop reconstruction and zero-padding-domain checks. The count includes target-ineligible train crops, unlike the 4,675 train-eligible/all-validation views reported at setup. These are contract checks, not certification of true acoustic alignment for feature-only Billboard.

Before inference, choose the first two recording/crop IDs per first-target class X/N/chord × single/multiple target events × full/tail duration, separately in each corpus/partition. This yields **79 crops per checkpoint, 158 frozen decodes** across control/candidate: G train/validation 14/12, S 11/8, B 18/16. The sample deliberately covers failure strata and is not population-weighted. Both checkpoint hashes/states remain unchanged; no optimizer, training, normalization fit or checkpoint reselection occurs. Every selected validation sequence matches the saved GPU output. Six existing diagnostic tests and three focused selection/error/tail checks pass. Causal-prefix/trailing-PAD probes pass: maximum prefix difference is 5.72e-6; trailing-PAD difference 2.86e-6 (threshold 1e-4). No future-token leakage or trailing-PAD interference is identified by these probes.

### Target policy contributes, but does not explain the whole failure

CE-eligible, quantized target X duration is G **32.05% train / 36.18% validation**, S 9.89/8.56%, B 12.54/11.64%. These denominators exclude target-ineligible crops and are not interchangeable with all-reference duration. On all annotated GuitarSet validation duration, strict unknown targets occupy **36.24%**; **91.77% of that unknown duration** has a base quality that belongs to the 14-class vocabulary if additions/omissions are discarded. Examples include `D:maj6(2,*5)/1` and `C:7(*5)/1`. The author loader derives base quality using `split(..., reduce_extended_chords=True)`; our mapper preserves pitch additions/omissions and may produce X with the shared special root even when the raw root is known. This is a deliberate task difference, not a demonstrated parser bug. The eligibility calculation is not a complete reimplementation of the author's loader.

As a read-only counterfactual, emit each conservatively mapped reference label on its original interval, without a model or quantization. Tetrads reconstruction is G **63.76%**, S 91.50%, B 86.18%. This demonstrates objective/evaluation mismatch but **is not a theoretical architecture upper bound**, paper-reproduction score, or learned recognition result. Actual E is far below this reconstruction; target strictness alone does not explain its performance. Changing that mapping would define a new declared experiment, not an invisible label fix.

### Failure starts before autoregressive feedback and persists with gold history

All 100 GuitarSet validation crops have encodable targets. Among the 70 whose first target is a known chord, saved E control predicts special-root/X first in **42**, candidate in **55**. At this point the decoder sees only `[SOS, time=0]`, so no previous chord prediction can be responsible. On the balanced frozen validation sample, candidate chooses the special root for 5/6 known-first cases; teacher-forced first-root decisions exactly match free-running first-root decisions. This localizes an initial input/root classification failure; it does not identify its ultimate learning cause.

At positions where the gold sequence must continue, teacher forcing still shows the following premature EOS choices. Conditioning on a gold prefix is diagnostic, not deployable inference or calibrated confidence.

| Corpus / partition | Sample crops | Control premature EOS | Candidate premature EOS | Candidate exact next-time accuracy |
|---|---:|---:|---:|---:|
| GuitarSet train | 14 | 23/42 | 38/42 | 0.00% |
| GuitarSet validation | 12 | 16/28 | 21/28 | 3.57% |
| SWD train | 11 | 48/114 | 82/114 | 3.51% |
| SWD validation | 8 | 77/115 | 91/115 | 0.87% |
| Billboard train | 18 | 18/56 | 35/56 | 0.00% |
| Billboard validation | 16 | 23/51 | 35/51 | 1.96% |

For candidate GuitarSet train, EOS is top-1 at 38/42 required continuations, while summed continuation probability exceeds EOS probability at 37/42 positions; mean masked EOS probability is only 0.223. Probability spread across many time bins can let one EOS token win without large total stop mass. This identifies a failure mechanism of the fitted time/EOS distribution plus greedy argmax, not proof that the paper's greedy decoder is inherently wrong. Time-token CE is high (4.876 train/4.981 validation on this sample), while the forced initial-time token is easy. Quality accuracy uses a **gold root** and must not be mistaken for complete-chord/free-running quality accuracy. Errors exist even on train/gold histories, so exposure bias or validation domain shift alone is insufficient.

The population failure also occurs on full inputs: candidate emits one X event on 27/42 full-length GuitarSet crops and 52/58 tails (control 6/42 and 37/58). The model does not receive a source padding attention mask in the original author architecture; tail behavior is a candidate factor, but full-crop failures rule out a tail-only explanation. Correct PAD handling in decoder loss/probes does not establish that audio padding has no learning effect.

### Decision and remaining causal questions

These mechanisms agree with the earlier [B3 frozen-E diagnosis](TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md), now reproduced after frontend changes and added Billboard. This is not a newly discovered implementation bug. Existing tests/micro-fit successes establish execution, not adequate full-source learning. More data, changing validation selection, or a generic learning-rate increase has not been shown to repair this behavior; preserve the earlier negative controls.

Keep B13 weights/results frozen. The next design should be an E-only **controlled recipe-reproduction study** based on the author's documented preprocessing/augmentation, with explicit label-policy conditions if reduction is tested. First specify which task is being reproduced and retain both original raw-reference evaluation and any new target-view diagnostics. Separate target-policy, augmentation and budget changes rather than bundling them into an apparent architecture improvement. The present evidence does not select a working remedy or justify a new architecture/student launch; a faithful benchmark needs compatible audio, labels, split and training/inference, not just the architecture name.


## B13 coverage audit and next experiment design — 8 December 2026

At the design milestone, this was **analysis only**; B19 implementation and instructions are recorded below. This corrects the recent suggestion to admit Billboard as a new experiment: [B13 already trained all three corpora](#verified-b13-gpu-result--7-december-2026). B16–B18 deliberately returned to GuitarSet/SWD for target/decoder/component diagnosis. Do not repeat admission or call the B18 checkpoints three-corpus models.

### What “all training data” means

Every eligible training window/crop was available to B13's sampler. The 25/25/50 weights allocate draws, not retained fractions of the original datasets. Within each source sampling is uniform with replacement. Train/validation roles, feature coverage and target eligibility still apply; 100% of the eligible pool does not mean 100% of all audio or all detailed chord types.

[Replay evidence](../../reports/baselines/billboard-mixture/exposure-analysis.json), generated by [the analysis command](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/analyze_billboard_exposure.py), binds the original ZIP to its prior audit, replays every source/index draw and checks every logged cumulative draw hash and unique count. Event token totals also recount from the archived target index. Frame pool sizes reuse the audited setup counts; frame-unit totals are the saved logs, not an independent reconstruction of original train frame labels. Local cached NPZ bytes differ from the original GPU export hashes and were not substituted as identical feature inputs. No model is forwarded or updated.

Final exposure; “mean draws” is draws / eligible pool, not a guaranteed number of visits to each example:

| Arm / teacher | Corpus | Eligible pool | Unique seen | Coverage | Draws | Mean draws |
|---|---|---:|---:|---:|---:|---:|
| G/S F | GuitarSet | 740 | 740 | 100% | 16,000 | 21.62 |
| G/S F | SWD | 655 | 655 | 100% | 16,000 | 24.43 |
| +Billboard F | GuitarSet | 740 | 740 | 100% | 8,000 | 10.81 |
| +Billboard F | SWD | 655 | 655 | 100% | 8,000 | 12.21 |
| +Billboard F | Billboard | 7,837 | 6,813 | 86.93% | 16,000 | 2.04 |
| G/S E | GuitarSet | 394 | 394 | 100% | 28,800 | 73.10 |
| G/S E | SWD | 260 | 260 | 100% | 28,800 | 110.77 |
| +Billboard E | GuitarSet | 394 | 394 | 100% | 14,400 | 36.55 |
| +Billboard E | SWD | 260 | 260 | 100% | 14,400 | 55.38 |
| +Billboard E | Billboard | 2,870 | 2,870 | 100% | 28,800 | 10.03 |

F pools are 108-frame windows; E pools are encodable event crops. They are not interchangeable denominators. E +Billboard minimum visit counts are 21/34/1 for G/S/B, maximum 55/81/23. Its Billboard pool first reaches full coverage at the 1,800-update logged check; G/S reach it by checks 400/200. These are first logged checks, not exact first-coverage steps. All E control G/S crops were already seen by checks 200/100. F +Billboard leaves 1,024 windows unseen; the sampler alone does not identify whether these contain decisive chord classes.

Concatenating the pools and shuffling once per epoch is valid. It would give Billboard about 84.89% of F examples or 81.44% of E examples under uniform pooled-example draws, rather than the declared 50%. That changes source weighting as well as replacement/order. Full coverage could be isolated using shuffled per-source queues at unchanged quotas/budget, but E already has full observed coverage, so that is not the priority remedy. Coverage is distinct from adequate optimization, diversity, or per-class competence.

### Learning curves and limits

At checks 1,600/1,700/1,800, E G/S token CE decreases 2.38527 → 2.37689 → 2.36931; E +Billboard decreases 2.47608 → 2.47275 → 2.46424. Both select the final update. This supports residual improvement under the measured CE objective, not a promise of recognition gains with more time. Training-loss logs average the preceding 100 updates over changing random batches; they are not a fixed training evaluation. For example E +Billboard loss is 2.4527 → 2.4356 → 2.4372 over these checks, so do not claim every training metric is monotonic.

F G/S selects update 1,600 (39.69% equal-G/S Tetrads), then ends at 39.03%; +Billboard selects 2,000, but 1,900 → 2,000 changes only 37.057% → 37.059%. The two families do not justify the same blanket budget extension. Token CE cannot stand in for free-running Tetrads or boundaries.

Keep the negative controls: [full-SWD CQT LR 3e-5](TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) reduced selected Tetrads 19.51% → 17.20% despite slightly lower CE; [B2 double-budget E](B2_MIXTURE_INSTRUCTION.md#verified-gpu-results) improved selected GuitarSet Tetrads 8.33% → 12.13% but not SWD (16.46% → 16.39%). Different frontend/target/context means these do not disprove a new chroma experiment, but they do rule out presenting higher LR or a doubled cap as an established fix.

### Proposed bounded E fitting experiment

The prioritized design is **one source-normalized loss comparison**, using the [B16 backoff recipe](E_TARGET_POLICY_PLAN.md) and [B18 findings](E_COMPONENT_PROBE_PLAN.md#verified-b18-result--8-december-2026). This is an objective-weighting adaptation of the existing token CE implementation in `src/acr/training/ted.py`, not a new published architecture or a proven cure. No literature-performance claim is needed or implied.

Equal source draw counts do not imply equal token contributions under the current pooled-token mean: B13 G/S E contributes 33.10% G / 66.90% S tokens; +Billboard contributes 15.22/30.57/54.21%. The audited B16 backoff history also has 649,722 G versus 1,168,644 S tokens (about 35.73/64.27%) from equal 28,800 crop draws. A source contributes according to token count in each global batch; these cumulative fractions are descriptive, not exact aggregate gradient weights. Longer targets and chord density can change the objective. This is measurable and separable from missing data, but not established as the cause of weak SWD performance; downweighting SWD could hurt it.

| Condition | Training objective per global batch |
|---|---|
| Fresh unchanged control | Sum of all non-PAD token CE / all non-PAD target tokens |
| Candidate | 0.5 × G token-mean CE + 0.5 × S token-mean CE |

Freeze both runs before implementation: seed 20261119; identical full initial weights, common 392 G / 260 S train roster, 98/64 CE-development IDs, all 100/66 development audio crops for recognition, B16 crop-first original NNLS24 features, exact-first/backoff targets, TE-DS unknown289 architecture, Adam and LR milestones. Use 1,800 updates each, global/microbatch 32/4, 50/50 source draws, monitoring every 100 updates, no early stopping, no optimizer resume. Preserve 1e-5 initial LR with half at B/2 and quarter at 3B/4. The two 1,800-update runs are the entire proposed full-training budget, not an expandable sweep. No new corpus, augmentation, tokenizer, class/quality balancing, EOS penalty, decoder or student enters this pair. Historical B16 is a provenance reference, not a replacement for the fresh paired control.

Compute each source denominator over the **whole global batch**, accumulate microbatch gradients with that fixed denominator, and step once. PAD is excluded; known N, X, time/root/quality and EOS targets retain their current treatment. SOS is input only. Keep the same draws/token counts and model initialization between arms; save sampler/state hashes. Candidate optimizes source means; always log ordinary unweighted token CE separately so the changed loss cannot win simply by changing its numeric scale. Unit checks must compare accumulated microbatch gradients with a whole-batch calculation, including unequal token lengths and PAD.

Checkpoint selection remains earliest strict minimum **equal-G/S ordinary validation token CE**, identical across arms; do not retrospectively select by Tetrads or the new training loss. Report selected and terminal raw-reference Root/MajMin/Triads/Tetrads per corpus, segmentation, X duration, EOS, quality support and precision/coverage. Run the same frozen B18 conditional probe after training, explicitly retaining gold-root and shared-strict-prefix limitations; it does not select checkpoints. Also report fixed native-policy training/validation CE by source so random training batches cannot be confused with fitting evaluation.

A provisional screening success requires selected equal-G/S mean Tetrads to rise by at least 1 percentage point while neither corpus regresses (numerical tolerance 1e-6 in score). Preserve terminal and component tradeoffs; one seed on reused development splits establishes no significance or teacher qualification. If only CE improves, recognition falls on either corpus, or conditional train errors remain, record that limitation rather than extending the budget or silently changing sampling. No automatic seed sweep follows.

Billboard remains an existing B13 reference. Revisit three-corpus weighting only after this bounded E pair; use a new, explicitly matched comparison if the recipe changes. F's incomplete Billboard window coverage is a separate future sampler question, not a reason to bundle F training into the E objective experiment. **Next implementation step**, if proceeding: add the isolated loss option and gradient checks, then a fresh-session notebook with the two runs. None of those training changes is implemented in this review.


## Implemented B19 — 8 December 2026

Use [B19 E source loss](../../notebooks/baselines/b19_e_source_loss.ipynb) in a **fresh Kaggle Linux GPU session with Internet**. No B16 ZIP Input or retained session directory is required. Import the new notebook rather than expecting git pull to replace cells in an older notebook. [Frozen config](../../configs/baselines/e-source-loss.json) and [runner](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/experiments/baselines/source_loss.py) implement the two-condition design above.

Run cells in order. The notebook activates the editable package in the live kernel, installs the existing audio/evaluation requirements, verifies the pinned author source, downloads GuitarSet/SWD waveforms and builds pinned NNLS tools. It prepares the unchanged B16 banks (including historical paired CQT/augmented artifacts required by that bank contract); **only original chroma views** enter B19 training. Preparation can take time; it does not train a model. Matching sealed per-record preparation can be reused; changed source/runtime/cache identities stop reuse rather than being silently overwritten.

Two separate CPU profiles and two-update smoke runs precede two separate full GPU profiles/runs. Full training is **one seed, 1,800 updates per condition, 3,600 updates total, no early stopping**; profiles/smokes are extra execution checks, not accuracy results. Both conditions start fresh. The fixed global batch is 32, microbatch 4 and source draw quota 16/16. Ordinary pooled-token CE stays in `training_loss`; candidate's source-normalized optimization value is separately logged as `training_objective`. Both branches use the same ordinary validation CE for selection. No optimizer resume is supported; preserve an incomplete training run and use a fresh RUN_TAG if it fails. Complete stages are reused only after manifest/source/runtime/profile checks.

After selected and terminal recognition, fixed-set ordinary train/validation CE and native gold-prefix root/quality/time/EOS diagnostics run on CPU, without reselection. The notebook then invokes [the B19 component tool](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/probe_source_loss.py), reusing the unchanged B18 `probe_event` implementation and sealed 486-event selection. This is 972 model-event probes across two newly selected models and 316 crop features; it is not a new matched sample. The raw B18 producer tool remains unchanged so its historical audit can still bind its source hash.

Selected free-running timelines also yield per-quality duration precision and coverage. Precision counts correct full Tetrads duration among scored emissions of that quality, including false positives on reference N. Coverage divides those scored known-chord emissions by all Tetrads-eligible reference time, including N; it is **hard-label coverage without a confidence threshold**, not confidence calibration. Emissions on unscorable reference time are reported separately, as are predicted X/N seconds. Detailed raw-reference recognition and quality recall remain in the ordinary metrics.

Download **both** files before ending the session:

- `b19-e-source-loss-seed20261119-results.zip`
- `b19-e-source-loss-seed20261119-results-checkpoints.zip`

Place both in `runs/imports/` for review. Results contain histories, sampled/exposure hashes, selected/terminal raw-reference predictions, fixed-set CE/conditional/precision diagnostics, `matched-components.json`, source/config/split/selection/notebook snapshots and a content-hash manifest. The checkpoint archive contains only the two selected full weights, omitting smoke/terminal weights, raw audio and feature banks. Export refuses missing or checkpoint-mismatched component results and existing archives. A false `screen_pass` is a valid negative result, not a runtime failure or permission to extend the budget.

The optional source-weight argument lives in `acr.training.ted.token_loss`; historical calls default to the original pooled-token calculation and output fields. Source loss divides each microbatch's token sums by fixed **global-batch source denominators** before accumulation. The experiment adapter supplies copied source-tagged rows, preserving cached targets. Export reuses the existing target-policy exporter with explicit B19 condition names; historical strict/backoff defaults remain intact. [Tests](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tests/test_source_loss.py) cover gradients for microbatches 1/2/3/4 against a whole-batch reference, legacy pooled gradients, unequal lengths/PAD/N/X/EOS, missing-source/invalid-weight rejection, source tagging, notebook routing, changed-budget rejection, hard-label precision semantics and two-ZIP manifest/weight separation.

At setup, full GPU results and the complete 972-probe study on new B19 weights were pending; the returned results are now audited below. Local smoke/fixture validation cannot prove Kaggle GPU numerical behavior, performance, download availability or teacher qualification.


### B19 local verification

[Setup proof](../../reports/baselines/e-augmentation/source-loss-setup.json): 209 regression tests pass; eight source-loss tests also pass in a tracked-files-style checkout without `runs/`, raw data or caches. Two isolated actual-model CPU profiles and two two-update runs pass paired initialization/roster/draw/schedule checks, fixed CE/precision/conditional evaluation and eight real component probes. Current source hashes match those actual stages. The stale historical local feature cache was preserved and a separate smoke bank prepared; a precision interval-type failure caught by the new test was corrected before final verification. The old B18 producer LF hash remains unchanged. The full GPU pair, complete matched probe and real full-size Kaggle export/download are still pending.


## Verified B19 GPU result — 8 December 2026

Both uploaded archives pass the [B19 audit](../../reports/baselines/e-augmentation/b19-result.json), produced by [the verifier](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/verify_source_loss.py). Revision `a0d4101`, seed 20261119, source/config/notebook/test snapshots, export inventory/CRC/hashes, all eight smoke/full profile/train stages, raw-source/cache/reference identities, exact-first/backoff common eligibility, source quotas/draw hashes/token exposure, LR and ordinary-CE checkpoint selection are verified. Both selected full checkpoint state hashes match their serialized weights. All **16 smoke/full × condition × selected/terminal × corpus recognition endpoints** independently rescore from saved tokens/LAB timelines against unchanged raw references, including target-ineligible development audio. No training or reselection occurs in this review.

Per-quality duration precision/coverage independently recount from the timelines. Every conditional-probe event matches the sealed manifest, target hash, prefix position and grammar; every overall/stratified correctness, confusion and CE average recounts. There are **972 model-event probes**, **316 crop-feature identities**, and **124 saved first-root probe decisions** consistent with saved free-running predictions. Full native-policy diagnostics report 98/64 first-root validation checks per condition (324 total) with zero mismatches; these are producer-reported full checks, not 324 new local forward replays. The 124 probe decisions overlap that set and must not be added as independent evidence.

[Local CPU replay](../../reports/baselines/e-augmentation/b19-replay.json) loads both selected full weights and exactly reproduces four complete GuitarSet crop sequences (two predetermined recordings per model), with unchanged state/no gradients. The two predetermined SWD local crops have matching raw-source, token and geometry identities but different processed-waveform hashes from Kaggle; they are explicitly excluded from numerical replay. The precise preprocessing difference is not isolated here. This does not invalidate rescoring saved SWD predictions, but it prevents a claim of byte-identical local SWD input or local full-logit reproduction. Neither of the two replayed GuitarSet feature addresses belongs to the matched 316-crop subset, so no new local component-logit CE replay is claimed. No complete numerical replay or fresh accuracy estimate is inferred from this compatibility sample.

### Recognition and the prespecified decision

Selected full-run duration-weighted scores (%):

| Corpus | Condition | Root | MajMin | Triads | Tetrads |
|---|---|---:|---:|---:|---:|
| GuitarSet | Pooled tokens | 29.84 | 34.27 | 21.98 | 15.95 |
| GuitarSet | Source mean | 31.79 | 37.43 | 24.01 | 18.77 |
| SWD | Pooled tokens | 32.21 | 25.40 | 22.81 | 18.24 |
| SWD | Source mean | 29.74 | 21.81 | 19.59 | 16.85 |

Tetrads changes **+2.82 points GuitarSet / −1.39 SWD**. Equal-corpus G/S mean rises **17.09% → 17.81% (+0.72 points)**; this is an arithmetic mean of the two corpus scores, not duration-pooled accuracy. The candidate fails **both** parts of the declared screen: mean improvement is below +1 point, and SWD regresses. `screen_pass=false` is an audited negative result, not a broken cell or a reason to train longer. No post-hoc GuitarSet-only criterion replaces the original joint criterion.

Both conditions select update 1,800; selected/terminal states and scores coincide. Ordinary equal-G/S validation CE improves 2.35144 → 2.24221, but per-source CE is GuitarSet 1.94838 → 1.68688 and SWD 2.75450 → 2.79754. The mean hides the SWD regression; lower joint CE does not establish a joint recognition upgrade. Both monitored curves continue declining at the fixed cap, but earlier negative LR/budget controls and this declared cap remain binding; no budget extension is performed.

The pooled control reproduces **exactly the selected B16 backoff state**, as well as its recognition scores. B19 therefore supplies a fresh same-seed control and an isolated objective intervention, not another independent seed supporting the old recipe. The two full training stages took about 26.13 minutes total on the reported Kaggle GPU, excluding preprocessing, profiles and frozen diagnosis/export.

### What changed in fitting and conditional labels?

Fixed native-policy ordinary token CE, train / development:

| Corpus | Pooled tokens | Source mean |
|---|---:|---:|
| GuitarSet | 1.57003 / 1.94838 | 1.27276 / 1.68688 |
| SWD | 2.14834 / 2.75450 | 2.29078 / 2.79754 |

Matched B18-supported-event root and gold-root quality accuracy (%) retain the same sample and prefixes:

| Corpus | Condition | Root train / development | Quality train / development |
|---|---|---:|---:|
| GuitarSet | Pooled tokens | 72.73 / 63.64 | 64.39 / 56.06 |
| GuitarSet | Source mean | 81.06 / 71.97 | 67.42 / 59.85 |
| SWD | Pooled tokens | 46.85 / 29.73 | 62.16 / 43.24 |
| SWD | Source mean | 41.44 / 26.13 | 50.45 / 37.84 |

The direction is visible in training and development, not merely validation noise in one aggregate metric. Within this single controlled run, changing source normalization benefits GuitarSet fitting/recognition and sacrifices SWD fitting/recognition. It does not show a universal optimizer fix, sufficient model capacity, improved representation across domains, or a causal diagnosis of all E weaknesses. Equal source coefficients also do not imply equal gradient norms. Conditional quality is given the correct root; conditional joint scores are not deployable complete-chord accuracy.

Native-policy premature EOS on required continuation positions changes **234/658 → 178/658** GuitarSet and **326/750 → 315/750** SWD. SWD can improve this EOS count slightly while root/quality and recognition worsen. Both corpora's undersegmentation score improves but oversegmentation score worsens (mir_eval segmentation scores: higher is better). Continue reporting both sides instead of treating fewer stops as sufficient.

### Precision, coverage and rare-quality limits

Micro duration precision here pools correct/scored emitted known chords across qualities; hard-label coverage is scored known-chord duration / Tetrads-eligible reference duration, including N. There is no confidence threshold:

| Corpus | Condition | Micro precision | Hard-label coverage |
|---|---|---:|---:|
| GuitarSet | Pooled tokens | 17.37% | 91.83% |
| GuitarSet | Source mean | 20.66% | 90.84% |
| SWD | Pooled tokens | 19.15% | 95.22% |
| SWD | Source mean | 17.46% | 96.54% |

More SWD labeled duration comes with less precision. GuitarSet predicted X increases 149.36 → 167.44 seconds; SWD X decreases 79.33 → 58.63 seconds. Neither condition emits N on these validation timelines. These are descriptive hard-label outcomes, not confidence calibration or safe KD acceptance rates.

GuitarSet major/minor Tetrads recall increases 36.70→42.97% / 36.75→44.56%; dominant-7 recall stays 3.84%, with precision below 1% in both models. Min7/maj7/dim7 are not emitted; hdim7 gains only a 0.2-second wrong emission. In SWD, dominant-7 recall falls 10.16→8.87%; min7/hdim7/dim7 remain unrecognized, while maj7 has no eligible reference duration in this split and must not be reported as zero recall. The apparent overall GuitarSet benefit is not evidence of a rare-chord solution.

### Decision and next work

Retain **pooled_tokens as the common two-corpus reference**. Preserve source_mean as a **GuitarSet-specific candidate**, without silently replacing E for all corpora or declaring teacher qualification. Do not automatically repeat seeds, extend the budget, search interpolation weights or retrain F after this failed joint screen. Keep Billboard B13 as the existing multi-corpus reference; B19 does not test a new Billboard mixture.

Next work should consolidate the teacher architecture/data/metric/control evidence and declare which corpus/application score is primary before another training condition. A GuitarSet-specific direction can be considered explicitly for the practice application, but it must be a newly stated objective rather than a retroactive B19 success. No new notebook, model training, dataset, architecture, decoder or student/KD is started by this import review. All findings are one seed on repeatedly used development splits, not significance or publication-benchmark superiority.

Reproduce the artifact audit with `python tools/verify_source_loss.py`; use `--replay` only when the sealed local smoke bank and pinned author checkout are available. Both commands refuse existing completed output. Preserve the ZIPs/checkpoints and completed reports rather than rerunning B19 to obtain the same result.


## Frozen B13 teacher reliability audit — completed 8 December 2026

This completes the read-only task proposed in the [current teacher report](teacher-review/TEACHER_F_E_REPORT.md). [Protocol](../../configs/baselines/billboard-teacher-audit.json), [summary](../../reports/baselines/billboard-mixture/teacher-audit/summary.json), [independent verification](../../reports/baselines/billboard-mixture/teacher-audit/verification.json). No weights, decoder, dataset, normalization, selection rule or training notebook changed.

Both originally selected pairs are fixed: control F update 1,600 / E 1,800; +Billboard F 2,000 / E 1,800. All 110 Billboard development representatives are included, covering 23,919.27 seconds. Checkpoint/result ZIP hashes match the prior passed audit; selected states, export-member hashes, cohort and references match the evidence ledger. This is exposed development, not preregistered untouched evaluation.

### Method and verification

The union of F/E predicted boundaries defines operational decision intervals. Reference boundaries are used only to intersect/scoring durations, never to select agreement. Reuse B3 Gate/Root/Triad/Extension/complete decomposition and missing-target rules: X/X never accepted; N has no chord Root/Triad/Extension; OOV retains valid Root/gate but masks unsupported components. Precision includes accepted chord-component predictions on known N as errors. Eligible coverage and audio coverage differ; selected-unscorable duration is reported. No per-component confidence is fabricated from hard labels.

Four policies: F-only, E-only, complete-label agreement, component agreement. Complete agreement is identical under the last two policies. Rare means positive Billboard-train quality duration below 1% of supported-chord duration; zero support is unseen. This descriptive definition differs from old P1 event rarity. Reference quality is used only for reporting, never as an operational selector.

Fifteen focused checks pass (agreement, interval scoring and new audit cases). Independent reference-by-reference intersections reproduce **840 metric rows, 210 complementarity rows and 45,114 decision intervals over 220 arm/recording pairs**. Boundary counts are independently matched with `mir_eval.util.match_events`. Full raw-reference Root/MajMin/Triads/Tetrads correct/eligible/excluded duration and scores reproduce the four original selected exports. The verifier checks source/input/output identities and prediction-only masks/edges. No model forward replay or soft-probability calibration was run.

### Recognition and timing

| Arm | Teacher | Raw Tetrads | Boundary P / R / F1 at ±0.2 s |
|---|---|---:|---:|
| control | F | 42.34% | 29.42% / 53.70% / 38.02% |
| control | E | 17.94% | 18.63% / 6.33% / 9.45% |
| billboard | F | 49.80% | 34.32% / 59.77% / 43.60% |
| billboard | E | 25.13% | 20.21% / 2.63% / 4.66% |

Internal boundaries exclude recording endpoints, merge identical holds, include raw N/X/OOV transitions and ignore chord identity. Matching is one-to-one, maximum cardinality at the declared tolerance; its error sum is not minimum-total-distance matching. All ±0.1/0.2/0.5-s counts are in the summary. Billboard's interpolated timestamps limit fine acoustic-boundary claims.

The +Billboard E has only **1,450** internal predicted boundaries against **11,122** reference boundaries; its high oversegmentation score (94.67%) coexists with a poor undersegmentation score (24.52%). Improved recognition did not produce a useful timing teacher. The corresponding F count is 19,370: it still oversegments. Keep both failure modes.

### Partial-supervision tradeoff for the +Billboard pair

P = precision over selected scoreable seconds, including known-N errors; C = eligible component coverage. Triad means root-independent type, Extension a category, and complete a supported root/quality mapping without bass; these are not raw Tetrads.

| Component | F-only P / C | Whole agreement P / C | Component agreement P / C |
|---|---:|---:|---:|
| root | 71.51% / 97.59% | 74.73% / 40.68% | 75.04% / 43.53% |
| triad | 80.41% / 98.28% | 85.93% / 42.68% | 84.90% / 75.76% |
| extension | 75.84% / 98.28% | 80.62% / 42.68% | 77.40% / 87.75% |
| complete | 55.37% / 99.93% | 61.67% / 41.42% | 61.67% / 41.42% |
Triad component agreement gains **33.08 coverage points** over whole agreement while losing **1.02 precision points**. Against F-only it gains 4.49 precision points but rejects about one quarter of eligible duration. Root precision gains 3.53 points over F-only with much lower coverage. These are filtering candidates, not student gains or calibrated targets. Complete agreement adds no complete-label coverage, and 61.67% precision is insufficient to call it verified gold.

The component policy also selects 3.23 Root / 1,472.83 Triad / 1,901.38 Extension seconds with unavailable component truth; complete agreement selects 703.84 unscoreable seconds. Do not extrapolate scored precision into these regions. [All policies/scopes](../../reports/baselines/billboard-mixture/teacher-audit/metrics.csv).

### Complementarity, defaults and rare qualities

E-correct/F-wrong shares of eligible duration are Root **3.83%**, Triad **4.82%**, Extension **1.15%**, supported complete **2.79%** (the latter includes N). Control shares are 4.89/6.39/5.37/4.14%. Added Billboard improves individual accuracy but reduces these unique-correct shares. An oracle selector could identify them with ground truth; agreement does not recover disagreeing E-only corrections. The oracle union is not a deployable policy or an upper bound on a trained student. [Four-cell table](../../reports/baselines/billboard-mixture/teacher-audit/complementarity.csv).

**93.05% of accepted Triad values are major; 99.9878% of accepted Extension values are none.** Derived default checks on the exact same component-selected subsets are: constant major-triad precision 80.31% versus actual 84.90%; constant none-extension 77.41% versus actual 77.40%. Derivation sums `selected_eligible_seconds` over quality rows with the fixed default component, divided by the ALL `scored_selected_seconds`; it uses references only to score the fixed comparator, not to choose a label or mask. The small Triad advantage over that default is real in this descriptive table; Extension supplies no measured advantage over always-none. [Accepted values](../../reports/baselines/billboard-mixture/teacher-audit/agreement_values.csv).

Rare qualities under this rule are dim/aug/sus2/sus4/min6/minmaj7/hdim7/dim7. Rare complete agreement has **zero correct seconds**, with 38.94% eligible coverage. Rare Triad agreement precision is only **0.0864%**, despite 74.82% coverage; its 92.64% Extension precision mainly reflects none categories, not recognition of rare chord identities. On dominant-7 references, +Billboard F/E complete recall is 2.84%/0.70%; both have zero min7/maj7 complete recall. F's N recall is 53.57%, E's zero (E predicts no N). [Quality precision/recall](../../reports/baselines/billboard-mixture/teacher-audit/quality_metrics.csv), [train/development support](../../reports/baselines/billboard-mixture/teacher-audit/quality_support.csv), [recording summaries](../../reports/baselines/billboard-mixture/teacher-audit/recordings.csv).

### Decision and next bounded task

Keep F frozen as a research reference and E as an **unqualified Root/Triad-filter candidate**, not a qualified general-purpose/rare/timing teacher. The measured partial-label tradeoff motivates a small supervised student experiment; it does not establish that hard labels are sufficiently reliable for large unlabeled-data expansion. Extension and timing contributions cannot be advertised from this pair. Do not initiate another broad E architecture/data search or promote an EOS/loss variant across recipes.

Next work is to freeze a train-only Root/Triad KD pilot protocol: supervised-only, F-only, E-only, ordinary F/E and selective F/E with identical student/data/update/loss definitions. Specify any F-confidence comparator separately using frozen logits and a declared calibration/selection budget; this audit provides no confidence threshold. A teacher-side intervention remains optional only when it targets a measured mechanism and has a matched bounded control. No student targets, student training or new notebook is generated by this audit. Current development exposure and the separate need for new mixed-song audio validation remain explicit.

### Reproduction

Run locally from repository root, using fresh paths to preserve the published report:

```powershell
.venv/Scripts/python.exe tools/analyze_billboard_teachers.py --output runs/b13-teacher-audit/recheck --decisions runs/b13-teacher-audit/recheck-decisions.csv
.venv/Scripts/python.exe tools/verify_billboard_teachers.py --folder runs/b13-teacher-audit/recheck
```

Detailed decisions stay under ignored `runs/`; tables/provenance stay under `reports/`, readable documentation under `docs/`. No Kaggle session is required.


## B20 follow-up — one bounded E intervention, 8 December 2026

At the user's request, [B20](E_ENCODER_WARMUP.md) precedes student implementation. Reuse the three-corpus B13 whole-record NNLS24 data, with two fresh E runs: 400 sequence-CE versus encoder-only frame-CE prefix updates, then the same 1,800 sequence updates. Both select on Billboard dev CE, so the fresh sequence-prefix run is the matched control; historical B13 is context. This released-code-inspired frame warmup is not paper MSE pretraining. F stays frozen. Failure of the fixed recognition/transfer/boundary screen ends this branch and returns to student; a pass needs seed confirmation. No full GPU result yet. The earlier audit and its negative findings stay unchanged.


## B20 verified completion — 9 December 2026

The [returned B20 study](E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026) fails its original screen: Billboard/SWD Tetrads +1.13/+1.33 points, GuitarSet −1.08, Billboard boundary F1 8.00% → 4.41%. Both selected states equal their update-1,800 terminal states. Archive/weight/source/draw/selection checks and independent token/timeline rescoring pass. Preserve the negative result and frozen B13 pair; no B20 promotion or more warmup seeds. Next is the student protocol with supervised/F/E/ordinary-FE/selective-FE controls.
