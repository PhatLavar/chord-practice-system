# Stage B: Literature baselines and corpus generalization

Established: 21 November 2026, following the user's request to separate the new direction from P2. Updated 4 December 2026: local source/interface and small-set learning checks pass for author BTC and the TE-DS template. The first BTC B1 Kaggle T4 screening is independently verified: validation Tetrads 17.89%, below the historical TCN's 24.45% under different optimization budgets. See [B1 results](B1_BTC_RESULTS.md), [B0 BTC instructions](B0_BTC_INSTRUCTION.md), [B0 TE-DS instructions](B0_TE_DS_INSTRUCTION.md), the prespecified [BTC B1 protocol](B1_BTC_PROTOCOL.md) and [B1 execution guide](B1_BTC_INSTRUCTION.md). The subsequent event-data admission and BTC confirmation are summarized below.

The [B1.1 batch-16 result](B1_1_BTC_OPTIMIZATION.md) is also verified: 24.08% validation and 39.22% train Tetrads, versus 17.89/24.41% for batch 128 on the same seed, inputs and initialization. This result motivated the B1.2 matched-seed confirmation below; it did not establish a qualified final teacher.

[B1.2 confirmation](B1_2_BTC_SEED_REPEATS.md) now passes independent verification: both additional seeds favor batch 16, with new-only mean Tetrads 25.00% versus 17.32%. Use batch 16 as the current BTC recipe for subsequent experiments. The descriptive three-seed 24.70% result is near the historical GuitarSet TCN's 24.67%; keep both references and avoid an architecture-superiority claim.

[B0.1 TE-DS admission](B0_1_TE_DS_ADMISSION.md) now covers all 240/60 development recordings and 500 crops. Use the explicit unknown-289 adaptation: it retains 99.70% of train duration versus 20.44% under template-288, with six unresolved train grid collisions and no validation crop exclusions. Native real-audio/full-model forward/backward passes and the old template checkpoint still replays exactly. The subsequent fitting and B1 execution gates below now provide this path; the first GPU result is verified below.

[B0.2 unknown-aware fitting](B0_2_TE_DS_UNKNOWN_FIT.md) now passes both full free-running training sequences at update 70, with fresh-process replay and original-template regression checks. The first [event B1 recipe](../../configs/baselines/ted-b1-guitarset.json) is prespecified; its cache, trainer, evaluator and [Kaggle notebook](../../notebooks/baselines/b04_ted_guitarset.ipynb) are now implemented. The first GPU screen is verified below.

[TE-DS B1 result](B1_TE_DS_RESULTS.md) is now independently verified: 19.53% validation Tetrads, below same-seed BTC batch 16 at 24.08%. The selected epoch is the 100-epoch cap with still-decreasing token CE and zero forced stops. Keep the negative result; investigate source-fit/budget and undersegmentation before unchanged seed repeats or final teacher qualification.

## Research scope

Develop credible frame-based and event-based audio baselines, establish their behavior within each admitted corpus, then test cross-corpus transfer and multi-corpus training. Overall recognition quality is primary; rare-quality recall, precision, component reliability and segmentation remain necessary diagnostics.

This is a reset of research organization and experiment contracts, not deletion of data, checkpoints, failed experiments or provenance. Preserve P0/P1/P2 as historical exploratory evidence and reusable infrastructure. Their results do not certify production-ready teachers or a final benchmark. Do not append subsequent baseline/corpus experiments to P2.

Use stage IDs B0–B3 rather than renaming the existing P3, which originally denotes predicted boundaries. Event-sequence baselines touch that subject, but do not automatically complete the original P3 or student milestones. A later architecture-plan revision must reconcile those deliverables explicitly.

## Milestones and exit conditions

| Milestone | Question | Required evidence before advancing |
|---|---|---|
| B0: Protocol and compatibility | What exactly are the inputs, targets, splits and model interfaces? | Pinned source revisions, source/label admission audit, vocabulary/time contract, forward/backward and known-answer I/O checks |
| B1: Single-corpus baselines | Can each baseline learn and generalize within each admitted source? | Source fit, full-timeline recognition, event segmentation where applicable, per-quality support, reproducible screening and matched repeats for promising setups |
| B2: Transfer and multi-corpus | Does adding another source help, and on which evaluation domain? | Fixed per-corpus evaluation sets, overlap checks, source ratios, matched budgets, per-source and pooled results, negative-transfer analysis |
| B3: Consolidation | Which teacher policies and representations deserve further system integration? | Consolidated ablations, justified F/E policies, confidence/coverage evaluation under the chosen boundary protocol and documented remaining limitations |

Baseline choices carried forward from [the source review](FRAME_EVENT_BASELINE_REVIEW.md): BTC large-vocabulary as the initial frame reproduction anchor; TE-DS as the initial genuine event-sequence baseline, then pTE-DS. ChordFormer is a modern structural frame follow-up. These are candidates, not demonstrated improvements on our data. Keep current TCN controls, including F-natural/E-transposition GuitarSet results, as controls rather than new-baseline checkpoints.

## Corpus admission and current feasibility

The table records local project status, not fresh claims that other sources are unavailable publicly. A dataset is admitted to a training condition only after matching input/annotation semantics and recording identities have been checked.

| Source | Currently usable project inputs | Stage B role / dependency |
|---|---|---|
| GuitarSet | Pinned microphone audio and performed labels; known errata exclusions | Immediate audio compatibility and single-corpus development source; limited repertoire and historical exposure |
| McGill Billboard | Official detailed labels and 24-dimensional Chordino features | Existing feature-based control; matching audio is required before treating it as a common-CQT audio source |
| JAAH | Audited labels and 12-dimensional NNLS features, with exclusions | Existing jazz feature-based diagnostic; audio-to-label version matching needed for the common audio baseline |
| Isophonics / USPOP / Robbie Williams | Literature and annotation leads; user has no matching audio | Conditional pop/rock expansion; no usable audio tracks assumed |
| SWD | Pinned v2.1 downloaded; 48 audio/annotation pairs covering 24 compositions | [SWD-only result verified](SWD_CORPUS_ADMISSION.md#verified-swd-result): BTC 47.32%, TE-DS 19.51% Tetrads on composition fold 0; weak event segmentation remains |
| Other sources, including synthetic candidates | Prior literature leads only | Audit separately before admission; synthetic-to-real transfer must be an explicit condition |

Do not manufacture 144-bin CQT by duplicating or reshaping 12/24-dimensional chroma. Multiple front ends or source-specific adapters are legitimate experiments, but add architectural changes and must be distinguished from a common-front-end corpus comparison. F and E need not ultimately use the same training mixture; first compare each architecture on a declared common source so architecture and data effects can be separated.

GuitarSet and SWD now have explicit paired-audio input contracts for both model families. B2 cross-source/mixture implementation follows review of the SWD-only B1 screen and its source-fit/coverage limits. The two models retain their own declared front ends; this is not an identical-feature architecture ablation. A chroma-only multi-source study can proceed under its own input contract, not as an author audio-baseline reproduction.

## Required experiment matrix

For each baseline, define A and B as independently audited sources. Use separate, fixed train/development/evaluation manifests per source, with matching task vocabulary and explicitly reported excluded labels.

| Training source | Evaluate on A | Evaluate on B | Interpretation |
|---|---|---|---|
| A only | Within-source generalization | Zero-shot cross-source transfer | Source A baseline and domain sensitivity |
| B only | Zero-shot cross-source transfer | Within-source generalization | Source B baseline and domain sensitivity |
| A + B | Evaluate held-out A | Evaluate held-out B | Added-source benefit or harm on each domain |

Zero-shot means no training/checkpoint/threshold tuning on the named evaluation source. Any tuning there creates an adapted condition and must be relabeled. Train A+B never includes the held-out A/B recordings. Freeze mixture selection rules using development data and do not optimize one pooled score using final evaluation sets.

Run the matrix independently for frame and event systems, keeping oracle-event classification separate from free-running event prediction. Only after those controls, consider different optimal corpus mixtures for F and E and measure complementarity on the same evaluation recordings. Different training corpora may improve individual teachers but also make architecture comparisons ambiguous.

## Controls that make the comparisons interpretable

- Group duplicate recordings, editions and related composition/lead-sheet versions according to the stated generalization question before assigning partitions, including across corpora. Keep every augmented derivative with its original recording. Fit normalization and sampling weights on training only.
- Existing GuitarSet player validation has been used repeatedly, and old progression holdouts have entered later training. A new phase name, seed, split or five-fold rotation cannot make that historical pool pristine again. Retain it as development evidence; reserve a genuinely new evaluation source/recordings for later untouched claims when available. Preserve historical exposure records instead of silently replacing them.
- Report both fixed-update source replacement and added-data/added-compute conditions when relevant. More songs with more optimization steps does not isolate a corpus-diversity effect. Prespecify natural/proportional or source-balanced sampling and record per-source exposure; tune mixture on development data.
- Produce per-source duration-weighted Root/MajMin/Triads/Tetrads and common-label event diagnostics, support and OOV/eligible-duration counts. Show both pooled-duration results and equal-corpus summaries; neither alone describes all domains. Do not hide a small corpus regression behind a large corpus's weight.
- For event systems, evaluate free-running boundaries and segmentation as well as chord recognition. Oracle-boundary and teacher-forced results are separate diagnostics. Different output decompositions must be reconciled by explicit symbol-level mapping, not equal integer IDs.
- Separate a common-input architecture ablation from an author-recipe adaptation. Record parameters, updates, runtime, memory, feature recipe and pretrained-data overlap. More capacity or a modern architecture is not guaranteed to improve a small dataset.
- Establish a primary metric/selection criterion before each experiment, retain negative results and use matched seeds for promising comparisons. Seeds measure optimization variation; grouped folds measure a different source of variation and create no new training recordings.

## Organization and next action

| Location | Purpose |
|---|---|
| docs/baselines/ | Stage B human-readable plans, instructions and research log |
| reports/baselines/ | Machine-readable source audits and future experiment evidence |
| Existing src/acr/ | Shared implementations; no bulk code relocation required |
| Existing data/, runs/, splits/ | Preserve current versioned sources and run history; new manifests/outputs get distinct stage names |
| Future B notebooks/configs | Use a B-specific prefix rather than extending 02/P2 numbering |

Do not create empty placeholder trees or rename historical run folders merely for cosmetic consistency. Future B artifacts should carry stage, model family, corpus condition, split version and seed in metadata. New notebooks can use b01_, b02_, etc.; names will follow actual implemented experiments.

The [TE-DS B1.1 result](B1_1_TE_DS_BUDGET.md#verified-gpu-result) is now verified: 23.04% Tetrads at selected epoch 128, patience stop 138, exact repeat of the original first-100 control and no 200/300 observations. Preserve the higher-cap recipe as a provisional event candidate; the effect is single-seed and does not justify another cap increase after valid patience stopping. The [b06 SWD-only screen](SWD_CORPUS_ADMISSION.md#verified-swd-result) is now verified: BTC 47.32% versus TE-DS 19.51% Tetrads, with exact validation decision/token CPU replay. Preserve both outcomes and diagnose event source fit/undersegmentation before an unchanged repeat or expensive mixture sweep; frozen cross-source inference is now complete for both models (see B2 below); mixture training remains unrun. Matched-seed confirmation remains necessary before presenting the event budget gain as stable. BTC's paired batch-size confirmation is complete on this development setting; retain batch 16 and the measured batch-128/TCN controls rather than continuing batch/seed tuning on player 05. Keep architecture/data effects separate, preserve complete-label coverage and report updates/exposure/monitoring cost. The author TE-DS source remains an ignored external checkout with pinned hashes; the project does not redistribute its unlicensed source. Launch the B2 per-source/cross-source/multi-source matrix only after two corpus input contracts and clean grouping rules exist. Repeated development gains do not establish final teacher qualification or untouched benchmark performance.


[Subsequent SWD event diagnosis](TE_DS_SWD_DIAGNOSTIC.md) finds that oracle onsets increase same-subset Tetrads only 19.79→20.39%; weak root/quality classification coexists with poor timing. The fresh four-crop long-fit gate stops at 300 updates with 3/4 exact sequences and remains failed. The bounded train-only [b07 comparison is now verified](TE_DS_SWD_DIAGNOSTIC.md#verified-paired-gpu-result): LR 1e-5 fails at 3/4 by 300, while 3e-5 passes 4/4 at observed update 125 with matched initialization and exact checkpoint replay. Preserve both outcomes. Next test the candidate in a separately declared full-corpus validation-controlled LR comparison before a new corpus sweep. Fitting global batch 4 differs from full-corpus batch 32; this is not a demonstrated validation gain or teacher promotion. At this diagnostic stage, B2/student work had not run; the subsequent frozen-transfer result is recorded below.


The [full-SWD LR comparison](TE_DS_SWD_FULL_LR.md) is now implemented in [b08](../../notebooks/baselines/b08_ted_swd_full_lr3e5.ipynb): candidate LR 3e-5, otherwise the original global-32/micro-4/300-epoch/patience-10 recipe. Reuse the verified historical control only after runtime/cache/source/effective-policy/initialization checks; otherwise profile/train a fresh matched LR 1e-5 control automatically. The [returned matched GPU result](TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) is now verified: LR 3e-5 selects epoch 40 / stops 50 and gives 17.20% Tetrads, below the matched 1e-5 control at 19.51%. Preserve this negative result and retain the original control. No teacher promotion, broad LR sweep, mixture or student run follows automatically.


## B2 frozen transfer — 4 December 2026

[The complete eight-cell inference matrix](B2_CROSS_CORPUS.md) is now verified. GuitarSet→SWD Tetrads is BTC/F 22.29%, TE-DS/E 4.46%; SWD→GuitarSet is 17.42% and 1.95%. Native single-seed diagonals are 24.08/23.04% on GuitarSet and 47.32/19.51% on SWD. Checkpoints, source normalization and validation pools are frozen; all audio is scored, including unencodable event targets. E shows severe foreign-domain undersegmentation. No training or checkpoint reselection occurs. The original SWD event LR 1e-5 remains the control; the failed 3e-5 candidate is excluded.

Next declare a bounded source-mixture experiment for both families, with per-target scores, source exposure and fixed-update versus added-compute controls. Use training-only diagnostics to inform an event hypothesis; do not tune on the observed transfer matrix. Mixture training, student distillation, new seeds/folds and final teacher qualification remain unrun. Poor transfer does not prove mixing cannot help, and these reused development pools cannot establish untouched zero-shot benchmark performance.


## B2 mixture implementation — 4 December 2026

[The mixed-source protocol](B2_MIXTURE_INSTRUCTION.md) and [b09 notebook](../../notebooks/baselines/b09_fe_multicorpus.ipynb) now implement eight fresh conditions: GuitarSet-only, SWD-only, 50/50 mixture and doubled-budget mixture per family, seed 20261119. All arms use identical family initialization and fixed update counts (BTC B=2,000; TE-DS B=1,800), with no early stopping. Sampling is uniform within source, balanced by examples in mixed batches; per-source supervised units and unique-unit exposure remain visible. The doubled arm uses the same absolute LR milestones and verifies the first-B mixed prefix.

Every arm monitors both reused validation corpora under one family-specific joint-selection rule; these controls differ from historical source-selected early-stop runs and must be rerun. One train-only pooled F normalizer is fitted on the allowed sources; E retains native CQT/no scalar normalization. Complete validation audio, including invalid event targets, remains in free-running scoring. Selected and terminal predictions are separate. Preserve corpus tradeoffs and negative outcomes; added-compute gains are not isolated diversity gains. Full GPU results, seed confirmation, calibrated teacher qualification and student training remain pending.


## B2 mixture result — 4 December 2026

[The returned eight-condition GPU matrix is verified](B2_MIXTURE_INSTRUCTION.md#verified-gpu-results). Fixed-budget F mixture improves native-target GuitarSet by +1.24 Tetrads points with SWD -0.04; terminal deltas are +0.59/-1.68, so selected near-parity is not uniform through training. F at double budget gives 24.50/48.71%, with additional examples/compute/selection and a failed exact first-budget reproduction despite matched initialization, source normalizer, draws/exposure and schedule. Keep it as a larger-budget independent execution, not exact continuation. E mixture B falls -1.90/-0.80 points versus native controls; double budget trades +1.90/-0.87. E's exact mixed prefix passes, yet improving joint CE does not establish better recognition. No teacher/student promotion or automatic seed/weighting sweep follows.

The verification retains all eight conditions, source-specific metrics and common duration-based quality/segmentation diagnostics. E example-balanced mixing is not token-balanced: SWD provides 66.80% of supervised tokens. Rare-quality reliability and usable F/E complementarity remain unproven. Existing predictions can support the next bounded analysis; full optimization, architecture and export changes are outside this review. Historical development exposure and one seed limit conclusions.


## B3 component agreement — 4 December 2026

[The frozen-pair analysis](B3_COMPONENT_AGREEMENT.md) is complete. Plan ac53658 fixes selected mix-B F/E before inspecting agreement; historical development exposure remains explicit. Align free-running predictions before scoring and retain conservative partial reference masks, N false-positive penalties and unscorable selected duration. All four policies (F/E-only, whole agreement, component agreement) are evaluated at fixed operating points, not confidence thresholds.

Component agreement increases partial coverage with a precision cost; GuitarSet Triad type is 93.32% precision / 21.82% coverage versus whole-agreement 97.06/12.65%. SWD Root is 69.03/37.43% versus 70.61/20.25%. SWD Extension is dominated by F-only and agreement mostly selects none. E emits X over 76.70% of GuitarSet audio. Neither corpus has N validation references; gate accuracy cannot certify silence detection. Rare complete accepted correctness is zero under the fixed per-corpus training-duration rarity rule. No extra complete labels, student gain, calibrated confidence or final teacher qualification is established.

Keep the frozen pair, per-quality support and complementary-error diagnostics. The reliability-weighted disagreement proposal remains a parked alternative. No new teacher/student training, pair search, threshold tuning or use of validation pseudo-labels for student training follows automatically. A justified small student ablation would be a separately specified next experiment.


## Supervisor-review scope — 4 December 2026

User decision: finish one [bounded E checkpoint-selection comparison](TE_DS_SELECTION_INSTRUCTION.md) as the last teacher experiment before the supervisor presentation. One seed/trajectory, unchanged mixture-B recipe, 1,800 updates and 18 shared observations; retain earliest best CE, earliest best equal-corpus free-running Tetrads and terminal outputs. The b10 notebook is implemented, with full GPU outcomes pending. No F rerun, new architecture/corpus, loss/LR sweep or extra seed is added. The candidate's selected development metric is optimized by construction, not independent generalization evidence.

Freeze architecture families BTC/F and unknown-289 TE-DS/E, admitted GuitarSet/SWD partitions, implemented training/inference algorithms and metric definitions in the [teacher presentation report](teacher-review/TEACHER_F_E_REPORT.md) and its [Vietnamese version](teacher-review/TEACHER_F_E_REPORT-VIE.md). Compare published results through the [literature/protocol table](teacher-review/LITERATURE_COMPARISON.md); distinguish matched internal gains from unmatched external reference scores. After verifying b10 and incorporating its result, present both positive and negative findings. Student supervision, ordinary KD and selective supervision start after the presentation, not during this closure step.


## Teacher snapshot closed — 5 December 2026

[b10 is verified](TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026): CE selection, recognition selection and terminal model are the same update-1,800 state. GuitarSet/SWD Tetrads is 8.33%/16.46%, equal-corpus mean 12.39%, candidate-minus-control 0.00 points. Every recorded B2 E trajectory state/loss/sampling/exposure and all 75 selected output files reproduce exactly, so the frozen B3 pair and previous E/rare-quality findings remain applicable. Choosing Tetrads among these 18 states does not repair E; no larger cap, new architecture/corpus or further teacher sweep is opened.

The [teacher report](teacher-review/TEACHER_F_E_REPORT.md), [Vietnamese version](teacher-review/TEACHER_F_E_REPORT-VIE.md), literature comparison and research log now include the final no-gain result. The planned pre-presentation teacher work is complete; teacher reliability/generalization remain explicit limitations rather than claimed successes. Next prepare/present these findings to the supervisor. Student supervision/KD remains after that presentation.

The user requested an advance [student supervision/KD discussion draft](../student/STUDENT_SUPERVISION_DRAFT.md), with a [Vietnamese companion](../student/STUDENT_SUPERVISION_DRAFT-VIE.md). It proposes compact BTC and staged soft-KD/hard-agreement controls, while explicitly separating the existing-teacher compression pilot from future label-budget SSL. Writing this draft does not implement student supervision or change the post-presentation execution schedule.


## 2026-12-06 follow-up: paired frontend feasibility

The user has now authorized [B4 CQT versus NNLS-24](FRONTEND_COMPARISON_INSTRUCTION.md), with [Vietnamese instructions](FRONTEND_COMPARISON_INSTRUCTION-VIE.md) and [b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb). Prepare four fresh one-seed mixture-B runs on the existing GuitarSet/SWD splits: F/E each receive native CQT and NNLS chroma. Preserve B2 budgets/selection and compare each family with itself on both corpora. Local setup checks pass; full Kaggle execution and accuracy conclusions are pending. Decide paired confirmation or a separate-input-adapter study from measured tradeoffs before adding Billboard. This follow-up does not rewrite the closed teacher report or start student supervision.


### Deferred idea: auxiliary chord clips for F — 2026-12-06

The user proposed SECD and isolated-guitar-chords for F, then explicitly requested documentation only and waiting for b11 results. The [English plan](F_AUXILIARY_DATA_PLAN.md) and [Vietnamese companion](F_AUXILIARY_DATA_PLAN-VIE.md) record possible controls: existing GuitarSet/SWD, +SECD, +isolated guitar, and +both. Frontend, sampling, clip-to-frame supervision and budget controls remain undecided. No auxiliary dataset/code/config/notebook or training is started. **The next action is to review b11 when the user supplies its results.**


## 7 December 2026 — b11 complete; confirmation remains a proposal

[Verified B4 result](FRONTEND_COMPARISON_INSTRUCTION.md#verified-gpu-result--7-december-2026): chroma increases selected validation Tetrads in all four family/corpus pairs at seed 20261119. F is 26.12/53.06% on GuitarSet/SWD, +2.67/+4.48 points versus the new paired CQT control; E is 10.92/18.70%, +2.59/+2.24 points. Independent rescoring and selected-checkpoint decision replay agree. Retain weak E/rare-quality results and segmentation tradeoffs; do not infer universal chroma superiority or independent-test gains.

The current result-review task is complete. A bounded paired-seed confirmation is the next recommended decision, not an implemented/scheduled run. The [F auxiliary-data proposal](F_AUXILIARY_DATA_PLAN.md) remains deferred: receiving b11 results does not automatically start SECD/isolated-guitar implementation, additional corpus admission or student work.


## 7 December 2026 — paired frontend confirmation authorized and prepared

User authorized the next bounded check. [b12](../../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb), [English instructions](FRONTEND_REPEAT_INSTRUCTION.md) and [Vietnamese instructions](FRONTEND_REPEAT_INSTRUCTION-VIE.md) specify fresh seeds 20261120/20261121 for CQT/chroma × BTC/F and TE-DS/E: eight full runs with unchanged b11 mixture/cache/splits/budgets/selection. Historical 20261119 is retained separately. Report new paired deltas/mean/sample std, selected and terminal endpoints, per-corpus and per-quality diagnostics. Full GPU execution is pending. This supersedes the earlier proposal-only status; it does not start auxiliary-data admission or student work.


## 2026-12-07 — b12 paired frontend results imported and audited

Both additional seeds execute revision 3507e7d with all eight full runs complete. Audits check 32 profile/train stages, 64 independently rescored endpoints, eight selected weights and 24 intentional terminal/smoke omissions. New-only aggregates reproduce the exported summary. Historical seed 20261119 is explicitly reused after confirming parsed input metadata, normalization, references, crop rosters and feature hashes match; GuitarSet F has a metadata serialization byte-hash difference without a content/feature change. Only frontend seed orchestration changed production source since b11.

[Three-seed results and limits](FRONTEND_REPEAT_INSTRUCTION.md#imported-gpu-result--7-december-2026): F selected Tetrads chroma-minus-CQT is +2.701 ± 0.668 GuitarSet / +6.364 ± 1.767 SWD points, positive in 3/3 seeds each. E is +1.641 ± 1.507 / +0.992 ± 1.576, positive in 2/3 each; new-only E deltas are smaller (+1.166/+0.367). Equal-corpus paired means are +4.533 F and +1.317 E. F terminal gains persist. E remains weak/undersegmented, with increased SWD predicted-X duration and per-corpus reversals; rare-quality learning is not established. F segmentation fragmentation persists.

Decision: chroma is a stronger F frontend candidate under this recipe; E's per-corpus superiority is unconfirmed. Three descriptive seeds on reused development splits are not formal significance/non-inferiority or an independent literature benchmark. Joint training with per-corpus scoring still does not measure the benefit versus single-corpus training. Selected-checkpoint inference replay is separate evidence. No production training code, notebook or config is changed by this review; no new training, auxiliary dataset, final teacher promotion or student/KD implementation starts.


## 2026-12-07 — B5 Billboard admission and common-feature preparation

User authorized the next admission step toward testing Billboard for both F and E. [English instructions](BILLBOARD_ADMISSION_INSTRUCTION.md) and [Vietnamese companion](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md) describe the complete gate and proposed screen. Reused P0 source hashes and frozen duplicate-group roles: 367 labeled-train/110 validation representatives are read; hidden/test annotation content remains unused. All selected pairs parse, normalized credit roles have no conflict, and no selected representative has identical semantic features. Cross-corpus waveform/work deduplication remains uncertified without Billboard audio.

The raw official feature stream supports 748,250 F train scored frames at the unchanged F hop. For E, 2,389/3,276 train crops and 753/985 validation crops satisfy strict unknown-289 grid and nearest-feature coverage; retained original duration is 16.6847/5.2442 hours. Grid/endpoint rejection and missing-tail rejection overlap and remain explicit; no onset shifts, chord deletion, fake silence or OOV-to-N repair is used. Retained per-quality duration is reported. Source annotation timing is partly interpolated; quantization disagreement is not a true-audio boundary accuracy measure.

Six pinned NNLS executions on two predetermined admitted training recordings establish real parameter/context differences. Proposed common input is full-recording NNLS rollon 1, then native F decimation/E grid sampling. Previous E crop-first context differs, so fresh control caches/runs are mandatory. Full 257x24 E inputs and original F timing pass finite/nonnegative/padding checks. Author defaults plus observed hop match documented Billboard features, not a proven historical binary reproduction.

Proposed later four-run screen freezes architecture/loss/budget/selection, uses a control-train-fitted F scalar shared across both arms and declared 25/25/50 source-example sampling in the candidate. Fixed compute reallocates old-source exposure; it is not a pure additional-data effect. Billboard validation remains secondary; raw-reference duration must include grid-invalid and missing-feature regions under an explicit prediction/X-tail policy. Full caches, three-corpus adapters and a new training notebook are not yet implemented. No model optimizer, augmentation, new architecture, final teacher promotion or student/KD is started. Old NNLS code/transforms/caches/notebooks are unchanged.

All 175 regression tests pass, including five new admission tests and existing notebook import checks. The data module preserves layer ownership with no training-module import. Actual-corpus audits, feature probes and validation checks provide preparation evidence, not recognition scores.


## 2026-12-07 — b13 three-corpus F/E experiment implemented

User authorized continuing from admission to common caches, adapters and a runnable Kaggle screen. [b13](../../notebooks/baselines/b13_billboard_chroma_fe.ipynb), [English instructions](BILLBOARD_MIXTURE_INSTRUCTION.md) and [Vietnamese instructions](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) implement four fresh one-seed runs: F/E control GuitarSet/SWD 50/50 versus candidate 25/25/50 with labeled Billboard. Both use whole-record NNLS rollon 1, the original model/optimizer families, 2,000 F/1,800 E updates and unchanged G/S-only selection. The F scalar fits control train only and is shared; fixed compute reallocates old-source exposure.

All six local caches are complete and hash-validated: 300 GuitarSet, 48 SWD and 477 Billboard full representatives, with separate smoke rosters. Per-record extraction is sealed and recoverable, optimizer training is not resumed. Strict relative crop duration removes numerical 25.60000000000002-s false rejections without changing raw annotations: Billboard CE-eligible counts are now 2,870/877 train/validation; 481/124 additional crops pass, zero previously accepted targets are lost/changed. SWD gains one train crop (260 rather than 259), with existing token hashes unchanged; GuitarSet remains 394/100.

The shared runner retains old two-source behavior, supports the declared integer sampling quotas and exports all three development corpora. Invalid-target crops remain in inference; missing observations become explicit X tails with full raw-reference duration retained. Complete unobserved E crops skip model decoding. Compact frame decisions replace large 170-way logits in this protocol; selected weights permit later probability replay. Export separates a review ZIP and four selected full weights.

184 unit/regression tests pass, including nine new quota/normalizer/geometry/missing-tail/cache recovery/notebook/export tests. Four real two-update CPU runs plus profiles verify paired initialization, normalization, exposure, selection reload and complete outputs. All 4,675 full E feature views pass finite 257x24 checks. [Setup evidence](../../reports/baselines/billboard-mixture/setup-verification.json) separates local proof from pending full GPU execution. No GPU accuracy/VRAM conclusion, new architecture/loss, hidden/test labels, extra seed, teacher promotion or student training is claimed.

## 2026-12-07 — b13 Billboard screen imported and verified

Both results/checkpoint ZIPs pass source/config/manifest/state checks, all 48 smoke/full selected/terminal endpoints independently rescore, and all four selected checkpoints replay fixed validation samples (8,262 F frame decisions, 32 E crops, 392 F event winners match). [Results, limitations and decision](BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b13-gpu-result--7-december-2026) retain the one-seed development scope.

Selected Tetrads delta G/S/B: F -0.46/-4.80/+7.46 points; E -2.56/+7.10/+7.19. Candidate halves old-source exposure at fixed compute. E equal-G/S Tetrads rises while selection CE worsens; 79/100 GuitarSet crops emit one X event, predicted X covers 80.05% of its duration, and undersegmentation worsens on all corpora. F gains N/maj/min on Billboard but dominant-7 recall falls; min7/maj7 remain zero. No universal +Billboard promotion, paper-benchmark superiority or rare-chord solution follows.

Keep fresh G/S F control as reference. Before extending E corpus/seed sweeps, diagnose target/X distribution and free-running undersegmentation with bounded train/development checks. A later exposure-matched data-addition study needs an extra-compute control. No new training/architecture, label repair, student or KD was launched in this review.

## 2026-12-07 — frozen b13 E diagnostic completed

[Data/target/conditional diagnosis](BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-e-diagnosis-and-paper-alignment--7-december-2026) checks 825 records/5,101 raw crop views and 158 frozen stratified train/development decodes, reusing tested B3 helpers. Source/data geometry, target/PAD bookkeeping and sampled causal behavior pass. Weights remain unchanged; no training or reselection. Candidate initially predicts X for 55/70 known-first GuitarSet validation crops, before any previous chord feedback. With gold prefixes, candidate prematurely chooses EOS on 38/42 sampled GuitarSet train continuations. This repeats earlier B3 mechanisms after frontend/data changes; it is not a new parser/architecture bug.

Strict OOV→X policy has a material objective/evaluation mismatch: GuitarSet raw validation has 36.24% unknown targets, mostly with supported base qualities if additions/omissions are dropped. Reference-mapping reconstruction still scores 63.76% Tetrads, far above E; it is not a theoretical maximum. Thus label strictness alone, absent pretraining alone, or validation/exposure bias alone cannot explain the deficit. The cited paper's TE-DS 72.0% is already unpretrained, versus 73.2% pTE-DS. Current B13 is an author-family adaptation, not the 471-song/five-fold recipe reproduction.

Next design should specify a controlled E recipe-reproduction study with declared target/augmentation/budget axes and retained raw-reference evaluation. Preserve prior failed LR/selection controls. No new GPU run, implicit label reduction, architecture replacement or student/KD was launched.

## 2026-12-07 — b14 E waveform augmentation implemented

User authorized the E recipe/augmentation step before auxiliary data. [b14](../../notebooks/baselines/b14_e_waveform_augmentation.ipynb), [English instructions](E_AUGMENTATION_INSTRUCTION.md) and [Vietnamese instructions](E_AUGMENTATION_INSTRUCTION-VIE.md) prepare four fresh E-only conditions: CQT/chroma × original/frozen augmented waveform bank. GuitarSet/SWD only; original strict label/split/CE selection, 1,800 updates, global/microbatch 32/4 and one seed. Same-shaped backbone initialization and logical source-slot draws are paired. No new F training, Billboard, SECD, label reduction, pretraining, seed sweep or student.

One deterministic pitch draw (-2/0/+2) and recrop per admitted train slot feeds both extractors. Original duration is preserved, invalid starts retry at most 16 times and fallback is explicit. The full source/transform plan checks 348 records, 394/260 train slots and 100/66 original validation crops; zero fallback is needed for that plan. This changes target-token density/support despite equal source-slot counts. It is a bounded augmentation-package screen, not per-epoch online augmentation or complete paper reproduction. Crop-first context/explicit feature padding differs from historical controls, so all four controls start fresh.

Preparation has atomic per-record checksum recovery; model training has no optimizer resume. Selected CPU diagnostics retain phase CE/accuracy, initial-root, premature EOS, single-X counts and X duration without selecting weights. Local smoke/regression evidence is separate from pending full feature preparation/GPU results. Full GPU quality/VRAM effects are not yet measured.

Local completion: [setup proof](../../reports/baselines/e-augmentation/setup-verification.json) seals 194 passing tests (ten new), fresh-snapshot ten-recipe/three-layout checks, eight real recording smoke caches/twelve paired views, and eight isolated CPU profile/train stages plus frozen diagnostics. Integration caught JSON tuple/list identity and overlong smoke reference assumptions before publishing; regression tests now cover both. Layer ownership keeps data helpers independent of training modules. Only final local proof remains; superseded task-local runs/snapshots were removed. Full paired feature extraction, four GPU jobs and benefit conclusions remain pending Kaggle.


## 2026-12-07 — b14 E augmentation results imported and verified

Both ZIPs bind revision `17605f0` and pass safe-path/CRC/manifest/source/config/target/sampling/state checks. [Results and decision](E_AUGMENTATION_INSTRUCTION.md#verified-b14-gpu-result--7-december-2026), [artifact audit](../../reports/baselines/e-augmentation/result-verification.json) and [CPU sample replay](../../reports/baselines/e-augmentation/selected-sample-replay.json) retain all four conditions. All 32 smoke/full selected/terminal endpoints independently rescore; 24/24 sampled selected-checkpoint sequences match GPU tokens/stop flags. Original source archives match, but SWD resampled and pitch-shifted training waveform byte hashes differ across runtimes; full feature arrays/all-crop probabilities are not numerically replayed.

All full conditions select the terminal update 1,800 by earliest minimum CE. CQT control→augmented Tetrads is 8.629→8.094% GuitarSet / 16.925→16.942% SWD (−0.535/+0.016 points); chroma is 11.826→8.338% / 20.594→23.474% (−3.488/+2.881). Equal-source CE worsens for both inputs. Gold-prefix premature EOS rises on both corpora: CQT 292→372 of 502 GuitarSet and 332→375 of 750 SWD; chroma 227→300 and 338→437. Chroma GuitarSet minor recall falls 26.37→2.84%, while SWD major/minor gains coexist with weaker dominant-7 recall and zero min7/dim7/hdim7 correct duration. The augmentation package has not solved E's continuation/complex-chord weakness.

Matched slot draws and 28,800 examples per source do not imply equal token exposure: recropping raises cumulative supervised units 578,175→603,576 GuitarSet and 1,168,644→1,188,627 SWD. Keep fresh B6 chroma control as reference, preserve the SWD-specific gain and negative results, and do not promote the package universally. One seed/frozen limited-range view/librosa backend is not a rejection of online augmentation or the full author recipe. A bounded paper-aligned target-policy comparison with unchanged detailed raw-reference scoring is a proposed next design, not an implemented target change. No model/notebook/config modification, new training/seed, corpus admission or student/KD starts in this review.


## 2026-12-07 — E target-policy audit and proposed matched comparison

User authorized read-only label/source examination and an English/Vietnamese design before another GPU run. [Policy plan](E_TARGET_POLICY_PLAN.md), [Vietnamese companion](E_TARGET_POLICY_PLAN-VIE.md) and [audited counts](../../reports/baselines/e-augmentation/target-policy-audit.json) distinguish paper vocabulary, the pinned public loader and project strict pitch-set matching. The loader discards degree modifications from quality tokens; its 288-token template is not a full unknown-aware reproduction of the paper's 289-token interface.

Unconditional base projection is rejected as the candidate: it changes 4.034 seconds of already supported GuitarSet train labels and cannot interpret SWD's explicit-degree notation as a supported base quality. Proposed exact-first backoff preserves all supported labels/N, converts only strict X with a supported parsed base, and retains genuine X/gaps/unsupported symbols. Annotated GuitarSet X support falls 31.946→14.450% train and 36.243→2.982% development; SWD targets remain identical. These are label statistics, not recognition improvements or proof of the cause of EOS.

Rebuilt B14 control targets match the sealed export. Backoff reveals two additional grid-invalid GuitarSet train tails and two development tails. Future paired control/candidate must use common train slots 392/260 and CE-development crops 98/64, while recognition keeps all 100/66 raw crops. Common GuitarSet target events increase 2,500→2,800 train and 600→756 CE-development. Fresh strict control is mandatory; B14 differs in roster. Both future chroma E runs retain seed, initialization, draw stream, 1,800 updates and optimizer without augmentation/new data. Policy-specific CE objectives are not directly comparable; retain detailed raw-reference metrics and denominator-aware EOS diagnostics.

Only the read-only auditor/report and documentation are added. No production mapper, annotation, feature cache, config, checkpoint or notebook changes; no GPU run, auxiliary corpus, F training or student/KD starts. The implemented audit passes representative mapping/error checks, source binding and full selected-reference target/encodability checks. A future implementation still needs its own regression and actual-model smoke gates.

## 2026-12-07 — B15 target-policy notebook implemented

The isolated event target adapter and [B15 notebook](../../notebooks/baselines/b15_e_target_policy.ipynb) implement strict/backoff chroma E training with common eligible rosters. Original detailed references and all development audio remain in recognition. Source-bound actual-model smoke completes two isolated profiles and two two-update CPU runs, selected diagnostics, matching initial states/rosters/draw streams. The exhaustive B14 reference check reproduces 392/260 train, 100/66 recognition and 98/64 CE-development crops. [Setup evidence](../../reports/baselines/e-augmentation/target-policy-setup.json) records this preparation scope.

Four focused tests cover mapping preservation/gaps/common masking and separate ZIP checkpoint/manifest integrity. Notebook setup activates the package in the live Kaggle kernel. Two full jobs retain 1,800 updates each, seed 20261119, no early stopping, and the inherited optimizer/frontend recipe. Existing B14 paired-bank preparation also builds unused augmented/CQT views; only original chroma views enter B15. Diagnostics use policy-specific event positions, so EOS denominators require care; common-raw-boundary conditional analysis remains unimplemented. No full GPU score, extra corpus or student result is claimed.

Final local gate: all 198 regression tests pass; static checks cover 32 notebooks. Full GPU execution is delegated to the Kaggle notebook, with no local full-run accuracy claim.

## 2026-12-08 — B15 strict/backoff results verified

Both ZIPs pass source/manifest/CRC/target/eligibility/sampling/history/checkpoint audits; all 16 endpoints independently rescore. [Results and limits](E_TARGET_POLICY_PLAN.md#verified-b15-gpu-result--8-december-2026) and [audit evidence](../../reports/baselines/e-augmentation/target-policy-result.json) preserve both conditions. No local checkpoint forward or probability replay is claimed.

Selected equals terminal at update 1,800. Tetrads strict→backoff is GuitarSet 11.860→15.952% (+4.093 points), SWD 19.198→18.237% (−0.961); equal-corpus mean +1.566. GuitarSet X duration drops 48.814→8.170%, single-X crops 38→13, while major/minor improve. SWD minor/dominant-7 regress; min7/dim7/hdim7 remain zero. Undersegmentation improves with an oversegmentation tradeoff. GuitarSet EOS denominators change 502→658; native-policy percentages are not paired continuation evidence. SWD has identical targets and EOS 339→326/750, yet lower Tetrads. Keep backoff as a GuitarSet candidate, not universal promotion or a rare-chord solution.

Proposed next: frozen paired checkpoint diagnosis on the same strict prefixes/continuation positions before more GPU/data sweeps. This review does not execute that next step or start new training, corpus admission or student/KD.

## 2026-12-08 — B15 frozen common-prefix probe completed

[Common strict-prefix probe](E_TARGET_POLICY_PLAN.md#frozen-common-strict-prefix-probe--8-december-2026) uses 12 predefined common-eligible validation crops per corpus, stratified six known-first/six X-first, reconstructed from checked source audio. Two selected checkpoints share exact local feature arrays, strict tokens and continuation positions; states remain unchanged and no gradients/optimizer are created. [Evidence](../../reports/baselines/e-augmentation/common-prefix-probe.json) records waveform/feature hashes, per-position paired decisions and conditional token statistics.

Premature EOS falls 22→18/38 GuitarSet and 103→101/191 SWD: six corrected positions, none newly wrong in this bounded sample. Shared failures remain 18/101, so this is a small continuation benefit, not a solved event model. Known-first GuitarSet root correct increases 1→4/6; all 48 initial-root decisions match saved GPU outputs, without full-sequence replay. Same strict-target CE worsens slightly, and SWD mean EOS probability increases despite fewer top-1 errors. No full-validation or calibrated-confidence conclusion follows.

All 12 GuitarSet waveform hashes match; 12 SWD hashes differ across runtime after resampling. Both models use identical local reconstructed arrays and unchanged frozen states. Keep the B15 GuitarSet candidate/SWD regression decision. Recommend full-development frozen-prefix confirmation with original Kaggle bank before a training sweep; it remains unexecuted. No new training, dataset, architecture or student/KD is launched.

## 2026-12-08 — B16 full common-prefix diagnosis prepared

[B16](../../notebooks/baselines/b16_e_full_common_prefix.ipynb) and `tools/probe_target_policy_full.py` prepare a CPU-only frozen check on all 98/64 common-eligible development crops. Use the existing B15 session with original sealed banks and selected checkpoints; exported ZIPs alone cannot restore features. Full selected weights bind to the audited B15 hashes; references/feature seals and strict prefix positions are shared. No optimizer, training or checkpoint reselection.

[Local smoke evidence](../../reports/baselines/e-augmentation/full-prefix-setup.json) exercises both frozen models over two real cached validation crops per corpus; paired-position counts, unchanged states and source hash checks pass. Notebook/static path checks pass. Full validation remains pending Kaggle; users append B16 cells to B15 or restore its complete working output before running. Download `b15-full-common-prefix.json` for import review.

## 2026-12-08 — B16 changed to a complete fresh-session workflow

User routinely ends Kaggle sessions after downloading results. B16 therefore now includes the whole B15 setup/preparation/two-run training sequence, followed by frozen full-prefix diagnosis before export. The new run tag separates it from historical B15; this repeats training rather than replaying historical weights. The diagnostic fresh-run option binds new selected checkpoints to their completed manifests and checks identical feature/reference seals and paired initialization/rosters. Historical audited checkpoint mode remains available.

Only two ZIP downloads are required: the results ZIP includes `full-common-prefix.json`, and the checkpoint ZIP holds two selected full weights. Original CPU-only B16 guidance is superseded. Local real-cache fresh-run smoke passes for both models; export fixture checks inclusion/hash of diagnosis JSON. Full combined GPU execution remains pending.

## 2026-12-08 — complete B16 import and full-prefix evidence verified

[Full B16 result](E_TARGET_POLICY_PLAN.md#verified-complete-b16-result--8-december-2026) and [audit](../../reports/baselines/e-augmentation/b16-result.json) verify both ZIPs, 16 independently rescored recognition endpoints, selected weights, and all 502/750 strict continuation-position identities/counts. Common-prefix EOS falls 231→190/502 GuitarSet and 339→326/750 SWD; 48/19 strict-only EOS errors disappear, 7/6 new ones arise, with 183/320 shared failures remaining. All seven new GuitarSet errors follow strict X. First known-root correct increases 22→36/70 GuitarSet and 16→17/50 SWD. Conditional strict-target CE improves only on GuitarSet.

Selected states and recognition match historical B15 exactly. This is same-seed reproducibility plus new full conditional diagnosis, not an independent repeat seed. The +4.093/−0.961-point GuitarSet/SWD Tetrads tradeoff persists; no universal teacher or rare-chord promotion. Imported diagnostic hashes bind to revision 6139266, run manifests/checkpoints and original feature metadata. No local full forward/probability replay is claimed.

Next proposed research: bounded stopping/length investigation grounded in author code/literature before new training. No stopping rule, label/architecture/data/student change starts in this review; no identical B16 rerun is needed.

## 2026-12-08 — E EOS/length source and literature review

[English review](E_EOS_REVIEW.md) and [Vietnamese companion](E_EOS_REVIEW-VIE.md) compare the pinned author decoder/CE with project grammar and B16 evidence. Author source hashes match; no clear EOS/PAD or forced-early-stop bug is identified. EOS competes with many time tokens after quality; terminating after a single sustained chord is legal because the last chord holds to clip end. Project stricter onset/N-X grammar differs from the public template.

Common-prefix counts imply at least 151/220 backoff GuitarSet/SWD continuation decisions where EOS is top-1 despite aggregate non-EOS mass exceeding EOS. This motivates, but does not prove, a decoding competition mechanism. Translation length-bias/EOS/oversmoothing literature supplies prior work; it does not establish ACR transfer. Proposed next is a bounded frozen EOS-logit screen alpha 0/0.5/1 with exact zero-control replay, raw-reference scoring, cap/fragmentation and true-stop diagnostics. No beam/temperature/minimum-length shortcut or automatic promotion. A training-loss study is deferred until inference evidence justifies it.

This task changes written plans only. No new decoder, loss, notebook, training, corpus or student is implemented. Any later Kaggle notebook must support fresh sessions and verified checkpoint restoration or explicitly declared fresh training.

## 2026-12-08 — B17 frozen EOS-logit screen implemented

[English instructions](E_EOS_REVIEW.md#implemented-b17--8-december-2026), [Vietnamese instructions](E_EOS_REVIEW-VIE.md#b17-đã-triển-khai--8122026) and [B17](../../notebooks/baselines/b17_frozen_eos_screen.ipynb) implement alpha 0/0.5/1 on both frozen B16 checkpoints. Defaults preserve greedy behavior; no weights are trained. Fresh sessions accept the two byte-identical original B16 ZIPs as Input and rebuild only validation audio features. Exact alpha-zero replay is mandatory and aborts interpretation on mismatch. All settings, raw-reference scoring, fragmentation/cap/X, conditional premature/true EOS counts and resource measures are exported in one result ZIP.

200 regressions pass. Four real sample zero replays match; positive-alpha sample smoke is cap-eight only, not full recognition evidence. The full Kaggle sweep and full zero-replay gate remain pending. Pinned original archives/checkpoints are unchanged; no best-alpha promotion, student or corpus admission occurs.

## 2026-12-08 — B17 frozen EOS screen verified

[Results](E_EOS_REVIEW.md#verified-b17-result--8-december-2026) and [audit](../../reports/baselines/e-augmentation/b17-result.json) verify 332 exact alpha-zero sequence replays, all 12 independently rescored recognition endpoints, unchanged checkpoint bindings and 166 matching waveform hashes. Same frozen B16 models; no training/new seed. No local full-logit replay is claimed.

Strict Tetrads G/S at alpha 0/0.5/1: 11.860/19.198, 12.263/21.075, 12.526/20.565%. Backoff: 15.952/18.237, 16.143/19.114, 17.329/18.976%. Positive settings improve each own-control corpus score, but the best setting differs across corpora/checkpoints. Backoff alpha 1 has highest equal-corpus mean 18.153%; this is development selection, not independently established superiority.

Premature EOS falls, but true EOS recall and oversegmentation scores worsen; all forced-cap counts remain zero. Backoff alpha 1 lowers GuitarSet minor recall despite major gains, raises its X duration, and does not recover min7/dim7/hdim7. Preserve all settings and greedy controls; strict-alpha-0.5/backoff-alpha-1 are candidates only. Proposed next is remaining root/quality/time error separation before choosing an EOS-aware loss or broader training, not a wider blind penalty sweep. No new model/data/student/notebook starts in this review.

## 2026-12-08 — saved B17 component/timing error analysis completed

[Analysis](B17_ERROR_ANALYSIS.md) and [Vietnamese companion](B17_ERROR_ANALYSIS-VIE.md) use only verified saved LAB timelines and original references. Disjoint overlap buckets on strictly supported reference chords show backoff-alpha-1 wrong-root time 55.26% GuitarSet / 60.99% SWD; conditional quality errors remain 28.89%/43.24% when roots agree. These subset-denominator component scores are not raw-reference Tetrads, and boundary misalignment can appear as component errors.

Chronological one-to-one internal boundary matching at ±0.2 s gives backoff-alpha-1 precision/recall 36.55/24.11% GuitarSet and 20.31/11.60% SWD, versus zero-control recalls 20.71/9.98%. Missed boundaries remain 513/709 with 283/365 unmatched predicted changes; 36/49 predictions occur at crop seams. All 12 configurations and ±0.1/0.2/0.5 tolerances are retained in [the report](../../reports/baselines/e-augmentation/b17-error-analysis.json).

EOS alone is insufficient; remaining classification and localization weaknesses are not causally isolated. Propose frozen matched train/development root-quality probes under correct prefixes before a new objective/encoder decision. No model forward, new data/training/notebook or student starts here.

## 2026-12-08 — matched E train/development component probe designed

[Design](E_COMPONENT_PROBE_PLAN.md), [Vietnamese companion](E_COMPONENT_PROBE_PLAN-VIE.md) and [selection manifest](../../reports/baselines/e-augmentation/component-probe-plan.json) freeze corpus/quality/root/first-later matching before model inference. Cap two per partition/cell and one event per recording/cell: GuitarSet 66 cells/132 events per partition, SWD 69/111. This spans 316 crop addresses; events/performances remain correlated. Unsupported unmatched cells are listed, not repaired. GuitarSet strict dim7 train/dev 0/2 and min6 2/12 cannot be read as joint-training absence because SWD support differs.

Both B16 selected checkpoints will see the same strict gold prefixes; quality receives the correct current root, so its score is conditional, not free-running chord accuracy. Proposed outcome branches distinguish weak fitting, a matched development gap and temporal/history effects without declaring one cause prematurely. No universal accuracy threshold is invented. Planner only reads verified indices/references, with token/event identity assertions. No forward inference, feature extraction, model/loss change or notebook is implemented. Next authorized implementation would restore original ZIPs in a fresh session and reconstruct only manifest crops without retraining.

## 2026-12-08 — B18 matched frozen component notebook implemented

[B18](../../notebooks/baselines/b18_matched_component_probe.ipynb) restores original B16 ZIP checkpoints in a fresh session and reconstructs only the 316 manifest crop addresses, with exact input/token/partition/position checks. Both models receive common strict prefixes; quality explicitly receives the gold current root. Per-event and stratified conditional summaries preserve all support/context and input/feature hashes. State hashes/no-gradient checks protect frozen inference; no training, new data, EOS tuning or checkpoint selection.

Scripted proof checks no target/future leakage and gold-root quality conditioning despite an incorrect predicted root. Eight real selected-model smoke probes cover corpus/partition/policy combinations with unchanged weights. Full manifest feature preparation and 486-event results remain pending Kaggle; output is one `b18-matched-component-probe.zip`, not new weights. Current instructions supersede the earlier design-only status.

## 2026-12-08 — B18 matched component results imported and audited

[Results](E_COMPONENT_PROBE_PLAN.md#verified-b18-result--8-december-2026) and [audit](../../reports/baselines/e-augmentation/b18-result.json) verify 972 model-event probes, 316 crop identities, every selected target/prefix/grammar label, all aggregate/stratified metrics and 124 matching first-root replay decisions. Selection JSON is unchanged; Windows CRLF byte differences are explicitly checked against identical committed/exported LF bytes. No local full-logit/feature replay is claimed.

Backoff train→development root/quality is GuitarSet 72.73→63.64% / 64.39→56.06%, SWD 46.85→29.73% / 62.16→43.24%. Strict training is weaker too, especially SWD root 42.34%. Both incomplete train fitting and matched development gaps remain under correct prefixes; root/special-root gains from backoff do not repair quality learning uniformly. Macro-quality and tiny rare strata are retained, not hidden. Conditional gold-root quality/joint scores are not free-running chord accuracy.

The planned diagnostic is complete. Next proposed stage is one bounded fitting/optimization intervention with a fresh unchanged-recipe control, unchanged data/architecture/raw-reference metrics, informed by existing negative SWD LR/budget controls. No decoder-only explanation, immediate encoder replacement, blind grid or automatic extra-data claim. No new training/notebook/model/dataset/student is launched by this review.


## B13 exposure review — 8 December 2026

[Audited coverage and bounded E design](BILLBOARD_MIXTURE_INSTRUCTION.md#b13-coverage-audit-and-next-experiment-design--8-december-2026): three-corpus training already ran. E saw every eligible crop; F Billboard window coverage was 86.93%. Prioritize an isolated source-normalized E loss comparison on the unchanged B16 backoff data/architecture/budget. No new training notebook or model run is implemented by this analysis.


## B19 implementation — 8 December 2026

[Fresh-session B19](BILLBOARD_MIXTURE_INSTRUCTION.md#implemented-b19--8-december-2026) implements the two-run E source-loss design, gradient checks, fixed evaluation and the frozen B18 probe before split result/selected-checkpoint export. Historical notebook defaults and B18 producer code remain unchanged. Full GPU training/results are pending; no new corpus, architecture or student.


## B19 result decision — 8 December 2026

[Audited result](BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b19-gpu-result--8-december-2026): Tetrads source_mean minus pooled is +2.82 points GuitarSet / −1.39 SWD, equal-corpus mean +0.72. Both prespecified requirements fail (at least +1 mean point, no source regression). Keep pooled E as common reference, source_mean as a GuitarSet-only candidate, without teacher promotion or automatic new runs. Consolidate teacher evidence and declare the primary application/corpus objective before any next training condition.


## Application-domain decision — 8 December 2026

The user confirmed **mixed-instrument song audio → timed chord timeline for accompaniment**, not isolated-guitar recognition. See the [current teacher decision](teacher-review/TEACHER_F_E_REPORT.md#current-decision-for-song-to-chord-accompaniment--8-december-2026) and [Vietnamese report](teacher-review/TEACHER_F_E_REPORT-VIE.md#quyết-định-hiện-tại-cho-phân-tích-hợp-âm-cả-bài-hát--8122026). Billboard is the current feature-based pop-song development proxy; GuitarSet/SWD are auxiliary/transfer domains. No raw Billboard audio or untouched song benchmark is claimed. B13 +Billboard F/E are song-domain candidates alongside their matched controls; B19 remains a failed joint screen and its GuitarSet-specific candidate is not the application default. Next work is read-only Billboard reliability/complementarity analysis, before any new training notebook or student. Historical milestones/splits/criteria remain unchanged.
