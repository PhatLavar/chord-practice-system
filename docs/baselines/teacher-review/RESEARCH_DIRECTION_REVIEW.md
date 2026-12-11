# ACR/MSA direction review: what should E contribute?

**Latest discussion — 9 December 2026:** S1 is audited and its improvement screen failed. The appended post-S1 assessment explores a training-only privileged event teacher; it is not an adopted protocol or permission to launch training. Historical next-step statements below are superseded by [the AI handoff](../../../AI_HANDOFF.md).

## Material Passport

- Date: 2026-12-09. Mode: evidence review, structured ideation and proposed code-experiment plan.
- Skills applied: `brainstorming-research-ideas` and `creative-thinking-for-research` from the installed AI Research Skills plugin; `academic-research-suite`, experiment-agent plan workflow/template. The first two supply failure analysis, decomposition, simplicity and alternative ranking; ARS supplies hypothesis/variables/controls/analysis/stopping fields.
- Review status: **ANALYZED** against existing project evidence and primary literature. The frozen-selector study is **IMPLEMENTED / RUN / VERIFIED**; the ordinary S1 student pilot is **IMPLEMENTED / LOCAL SMOKE VERIFIED**, full CUDA pending; the later B21 architectural alternative has returned a verified negative result, recorded below. This is an inline review, not an independent external-model review or ARA certification.
- [Vietnamese](RESEARCH_DIRECTION_REVIEW-VIE.md). Existing [teacher report](TEACHER_F_E_REPORT.md), [student draft](../../student/STUDENT_SUPERVISION_DRAFT.md), [B20 audit](../../../reports/baselines/e-encoder-warmup/result-verification.json).

## Recommendation

**Keep B20/B21 closed and move the research focus to student transfer.** Frozen-E qualification is complete: a small+0.488-point useful-mass signal misses the original+1-point cost gate. Do not launch its conditional selective pilot as a pass. Following the user's clarified contribution, propose a separate ordinary human/F/E/F+E student pilot; failure of one selector does not rule out all two-teacher KD. Do not require another teacher-optimization campaign first.

The previous phrase “two architectures are finalized” needs narrower wording: BTC and TE-DS/SPLIT are the selected **reference families**. Their checkpoints are not both qualified final teachers. E remains provisional. Freezing an architecture for a study prevents uncontrolled searches; it does not prove that architecture or checkpoint is adequate for the application.

Two-sentence research question: current E misses many real chord changes and rarely identifies complex qualities, yet component agreement can raise the precision of retained F labels. Does correctly aligned E provide selective-supervision value beyond merely discarding labels or favoring common classes, and does any such value help the same student?

## Evidence and what it does not establish

| Evidence | Supported finding | Unsupported inference |
|---|---|---|
| [B13 frozen audit](../BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-b13-teacher-reliability-audit--completed-8-december-2026) | +Billboard F/E Tetrads about 49.80/25.13%; boundary F1 ±0.2 s 43.60/4.66%. E is a weak timing teacher here. | All event-based architectures fail; F is production-ready. |
| B13 component selection | Root F-only → component-agreement precision 71.51→75.04%, coverage 97.59→43.53%; Triad 80.41→84.90%, coverage 98.28→75.76%. | The precision gain proves E-specific information or a student gain. Class mix, retained mass and easy regions are confounded. |
| B13 defaults/complementarity | Accepted Extension is 99.9878% none; rare complete correct acceptance is zero. E-only correct Root/Triad shares 3.83/4.82% require truth to identify. | Extension precision proves complex-chord supervision; an agreement policy recovers disagreeing E-only corrections. |
| [B18](../E_COMPONENT_PROBE_PLAN.md#verified-b18-result--8-december-2026) | Weak train and dev conditional Root/Quality, plus a generalization gap, on the matched G/S sample. | Only early EOS causes failure. Gold-root-conditioned quality is deployed chord accuracy. These G/S probes directly diagnose Billboard. |
| [B17](../E_EOS_REVIEW.md) | EOS penalties trade early stopping against true stopping and segmentation. | Another decoder penalty necessarily repairs recognition/rare qualities. |
| [B19](../BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b19-gpu-result--8-december-2026) | Source-mean loss helps G but harms S; its screen failed. | Data balance alone fixes E. |
| [B20](../E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026) | Candidate − control Tetrads: B +1.128, G −1.079, S +1.329 points; B boundary F1 −3.588 points. Fixed screen failed. | Pretraining generally fails, paper MSE was tested, or fixed-budget failure proves convergence. |

Precision and coverage have different reference eligibility/known-absence denominators in the existing audit; do not multiply their percentages as if they were the same population. All these development pools have been inspected. No independent-song generalization, annotation saving or student benefit has been measured.

B20 matches update/crop counts, not decoder exposure or FLOPs: the sequence-prefix control trains its decoder for 400 extra prefix updates, while the frame-prefix candidate does not. It is a legitimate matched-budget strategy comparison, **not an isolated causal test of encoder quality**. Both select at the final common-stage cap; this does not justify silently increasing the cap after failure.

The current repository supplies ACR experiments; no semantic-MSA training/evaluation implementation was found in `src`. The research folder's `.GUILDLINES/ARCHITECTURE_SUGGESTION.md` proposes independent ACR and semantic-MSA branches joined by timestamps. That guidance is not an executed semantic-MSA benchmark. Chord changes, beats and verse/chorus boundaries must remain distinct. MSA should not be added as an unverified repair for E in this experiment.

## Literature constraints and novelty

The [event paper §§2.3/3.1](https://arxiv.org/html/2604.24386v1) uses CQT and similarity-MSE pretraining under different data/evaluation/training conditions. B20 frame CE is not that method, and published scores do not rank our systems directly. [Pinned released source](https://github.com/KimLeekyung/ACR_seq2seq/tree/96f5d8c15eacff7da7f24eff61252393f205e5d6).

[ACR pseudo-labeling/KD, §3.2.4](https://arxiv.org/html/2602.19778v1) already studies confidence-selective KD from pretrained BTC. Generic “ACR + teacher + selective KD” is not sufficient novelty. A defensible project contribution would be a measured comparison of prediction-aligned **component selection by frame/event teachers** against F-only, confidence and coverage/composition controls. Its success is still a hypothesis.

[Harmony Transformer §§3.3–3.4/4.1](https://archives.ismir.net/ismir2019/paper/000030.pdf) conditions recognition on predicted chord changes and regionalized embeddings; it includes an NNLS-chroma audio setting. [Author code](https://github.com/Tsung-Ping/Harmony-Transformer) exists. Its simpler output vocabulary would require a tested 170-symbol adaptation. This motivates an alternative, not an established replacement for our E.

A different architecture does not establish statistically independent errors: both teachers share corpora and harmonic priors. Nor are F's 170-class frame probabilities directly comparable to E's 289 history-conditioned token probabilities. Do not average those logits or reuse an uncalibrated 0.9 threshold. The hard component experiment below avoids claiming a soft-probability equivalence. The proposed contribution is a research candidate, not a novelty certification from a comprehensive search.

## Alternatives and strongest objections

| Direction | Why plausible | Strongest objection / decision |
|---|---|---|
| More TE-DS epochs/LR/seeds | Both B20 selections hit the cap. | Already-tested budget/LR changes had mixed/negative generalization; no discriminating mechanism. Do not reopen B20 or search until a win appears. |
| Native CQT + paper MSE pretraining | Closer to paper; not falsified by B20. | Billboard audio unavailable; G/S-only would change the target domain, representation and recipe. Expensive fidelity study, deferred. |
| Shorter crops, beam search or timing constraints | Could reduce history and stopping errors. | Root/Quality already weak with correct history; shorter context can harm harmony. Requires its own matched exposure/decoder control; not selected now. |
| Boundary-aware / segment-pooling E′ inspired by HT | Avoid jointly generating time and chord tokens; NNLS24 permits all three sources. | New boundary model, labels, pooling and 170-class adaptation introduce several unknowns. Best bounded architectural alternative **if a stronger standalone E becomes the explicit priority**, not a quick claimed repair. Do not reuse F boundaries and call E independent. |
| Add synthetic/real corpora or new embeddings | Could broaden harmonic/timbral support. | Domain/alignment/label-quality risks; more data does not isolate present errors. Defer until a specific missing support is shown. |
| Frozen E as component selector | Directly tests the proposed two-teacher contribution with available outputs. | May be only majority/easy-example selection. **Recommended next: test against a matched F-only null.** |
| Immediately run full student KD | Measures the eventual contribution. | Without matched hard objectives/mass, soft-vs-hard and coverage effects obscure E. Use the gated minimal design below first. |
| MSA-guided E | Section context might help musically. | No qualified predicted semantic branch/paired protocol; sections are not chord boundaries. Keep separate. |

Do not promote a weak E merely to preserve a two-teacher story. Also do not dismiss it merely because aggregate accuracy is lower: a selector needs discriminating information, not universal superiority.

## Minimal experiment A: does E select informative times?

**Type:** frozen-output analysis; zero optimizer updates, no new corpus, no notebook/GPU requirement. **Hypothesis H1:** real E agreement retains more correct component supervision than an F-only selector at the same operational accepted duration and F-predicted component distribution.

**Inputs:** original frozen B13 +Billboard F/E predictions and references from its two existing ZIPs, [fixed split](../../../splits/billboard-v1.csv), and the [audit contract](../../../configs/baselines/billboard-teacher-audit.json). Use all 110 Billboard development representatives for the primary descriptive screen; G/S results are secondary transfer diagnostics only if their equivalent frozen outputs are available. Use no B20 replacements and no new checkpoint selection.

**Masks:** Root and Triad only. Real mask `M_E` is the existing GT-independent component agreement on full prediction timelines. F labels are always the auxiliary targets. The reference never enters mask generation. X abstains; N supplies no Root/Triad target; preserve gaps and seams.

**Essential null:** construct 31 deterministic F-only masks. Within each recording × component × F-predicted complete-chord symbol, match the **exact operational duration** accepted by `M_E`. This also matches the component-value marginals and prevents a different F-predicted quality mix from explaining the result. Select time blocks in a seeded random order, independent of reference labels; split/weight only the final block to meet the quota. Use fixed one-second blocks intersected with F's defined-label intervals. This preserves source/recording, Root/Triad target-value distribution and total auxiliary mass, including the majority-label preference, while removing E's temporal information. Seeds 20261119…20261149 are mask draws, not independent training runs. No matching on truth, correctness, reference quality or reference eligibility. This ablation borrows E’s aggregate quotas, not timing; it is not a deployable E-free selector or an inference-cost comparator.

Report the existing unfiltered F and constant-major/constant-none diagnostics as context. A time-shuffled E placebo can be later diagnostic work; it is not required for this smallest test. A confidence comparator is necessary before claiming superiority to confidence filtering, but full F logits are absent from the compact export; do not manufacture them from argmax labels.

**Primary measurement:** for each component, `U = correctly accepted seconds / all eligible reference-component seconds`. Compare real E with the mean matched-null U, then average Root/Triad differences equally. This fixed eligibility denominator measures useful supervision mass. Report precision (including false positives on known N), eligible coverage, accepted total seconds, unknown/unscorable mass and non-major/per-quality support separately; matching operational mass does not guarantee matching scored mass. Do not claim a higher precision merely from discarding more labels.

**Analysis:** paired resampling of Billboard representative work groups, 1,000 bootstrap draws with seed 20261209; retain the two component measurements together within a group and use each recording’s mean null numerator over masks. Recompute pooled correct-duration / eligible-duration ratios within every bootstrap draw; do not average song precisions or treat one frame as one replicate. Report the interval as descriptive uncertainty conditional on exposed data/teachers, not independent-test significance. Do not treat frames, components or the 31 masks as independent songs. Report variability across null draws as well as their mean. No new threshold grid or best-mask selection.

**Proposed cost gate, fixed before computing these new null results:** mean ΔU ≥1 percentage point, lower descriptive 95% bootstrap bound >0, neither component ΔU below −0.5 point, and neither component precision below its matched-null mean by >1 point. Report non-major results regardless; even a pass restricted to common chords cannot support rare-chord claims. These practical cutoffs allocate student compute; they are not a retrospective revision of B20 or final teacher certification.

**Decision:** fail → do not allocate the conditional selective pilot under this practical gate; a sub-threshold positive effect is not evidence of zero information. Pass → run experiment B. The completed result below and the user's broader ordinary-KD question must remain separate from this admission rule. Rejection does not mathematically rule out every use of E. A failure caused by insufficient observable support is inconclusive, not evidence of positive usefulness; preserve counts and stop.

**Setup/outputs:** reuse Python/NumPy/mir_eval and existing interval/label helpers. The selected design is now implemented as `python tools/qualify_e_selector.py`. Verified tables are under `reports/student/e-selector-qualification/`, detailed development-only masks under ignored `runs/e-selector-qualification/`. [Executable protocol and result](../../student/E_SELECTOR_QUALIFICATION.md). Log progress per recording; 30-minute analysis cap, preserve failures and inspect them, no automatic retries or extended sweep. Check quota equality, GT-independent masks, N/X/padding, deterministic draws and known-answer tallies before a full pass.

## Conditional experiment B: smallest causal student pilot

Only after A passes; this is a proposal, not an implemented run. Four conditions share a compact BTC frame student, **NNLS24 rather than historical draft CQT**, 170 symbols, four blocks/width64 with four attention heads; actual parameter count and shape/memory profile must be checked before freezing a runnable config.

| Arm | Student objective | Purpose |
|---|---|---|
| S0 | Human CE | Compact supervised baseline |
| S_F_all | Human CE + all defined F Root/Triad targets | Does partial hard transfer help without selection? |
| S_F_match | Human CE + F-only matched-duration/value mask | Controls auxiliary mass/composition and regularization |
| S_FE | Human CE + real E-agreement mask on the same F targets | Incremental value of E selection |

Teacher inference is fresh **train-only**, frozen B13 weights, free-running E with no gold boundary/prefix. Generate all train predictions, not the audited development predictions. Match the null mask separately on train using only predicted values and mask quotas; use mask seed20261119, never choose a mask by outcomes. F and student reuse F's fixed train-only scalar; E keeps its raw-NNLS/LayerNorm preprocessing. Preserve each teacher's native timing and align to the student feature grid with half-open intervals; reference boundaries never choose alignment or acceptance.

Shared draft settings: seed20261119; 2,000 updates per arm; global batch16/microbatch16; 108-frame windows; G/S/B draws25/25/50; fresh identical student initialization and draws; Adam LR1e-4, betas(0.9,0.98), eps1e-9, weight decay0, half LR after1,000 and quarter after1,500; no augmentation/early stopping. Same earliest strict best Billboard dev Tetrads every100 updates, with selected and terminal results on all three corpora. These values reuse a known controller policy and are pilot choices, not optimized hyperparameters. Profiles may reject an infeasible config before any full arm, not change the protocol after outcomes.

All hard-transfer arms use `L = L_human + 0.1 L_aux`. Derive component probabilities by summing the student's full chord softmax over each value; keep N/X mass in the denominator. Average the two masked component losses over **all observed transfer duration**, not accepted duration. Identical human CE/masks apply in every arm; no GT-correctness filtering of teacher targets. S_F_match and S_FE have matched operational mass/value composition; S_F_all intentionally measures the all-target setting. Rejected auxiliary targets contribute zero, not replacement gold targets.

Compare S_FE primarily with S_F_match and S_F_all, not only S0. Suggested screen: Billboard Tetrads ≥+1 point against both, neither G/S worse by >1 point against either, and Billboard boundary F1 ±0.2s no worse. Positive one-seed results require two additional paired seeds for the relevant controls before promotion; keep all outcomes. Negative results end this selector branch, not trigger mask/lambda tuning. Budget is 8,000 student updates plus isolated profiles and measured frozen-teacher target-generation cost; no runtime promise before profiling. Log stage/update progress and preserve failed runs; proposed upper caps are two GPU-hours for target generation and 90 minutes per arm, reviewed before execution, with no automatic retries.

This pilot tests **E as a hard-supervision selector**. It is not yet conventional soft KD, not E supplying better labels, and not direct transfer of E boundary knowledge. Before a broader two-teacher-KD claim add E-only and ordinary F/E controls with the same target/loss type, whole-chord versus component selection, F-confidence with a declared logit/calibration budget, and F soft KD as a separately named objective. Do not compare differing objectives and attribute the whole difference to selection.

## Scope, MSA and stopping

Annotation plus teachers on the same labeled train set tests regularization/compression; it does not create new independently annotated recordings or establish label savings. A future L/U study must split accessible labels before training teachers. Repartitioning already-exposed development or adding seeds cannot create an untouched test set. New admitted mixed-song audio/labels is still required to validate the complete audio → extraction → chord/player path.

Keep semantic MSA as an independent inference/baseline task with its own functional-label and boundary metrics, then join timelines by original audio time. Do not claim that solving ACR chord boundaries solves verse/chorus detection. No joint ACR/MSA training or MSA architecture replacement is selected here.

The selected next action is **design/qualification A**, not another TE-DS training notebook. B20 remains closed. A fail directs effort toward supervised/F-only student evidence; if a strong standalone event teacher is instead made the explicit priority, the HT-inspired E′ study must be separately scoped with unchanged sources/labels and honest architecture/adaptation controls. No claim that the present E is “final” or that the project already improves published systems is justified.


## Proposed E′ combining the two papers — discussion, 9 December 2026

The user proposed a new architectural study grounded in Harmony Transformer and the event-sequence paper. This is a coherent research candidate, not an approved replacement, a reproduction of either paper, or a restart of failed B20. No code/config/notebook or new experiment is created by this concept update.

Transfer **predicted chord boundaries and region aggregation** from the [HT mechanism](https://archives.ismir.net/ismir2019/paper/000030.pdf), and **event-level chord identity with Root/Quality sharing** from [the event paper](https://arxiv.org/html/2604.24386v1). Our candidate deliberately need not retain its autoregressive Time/Root/Quality token decoder. A possible path is NNLS24 → shared temporal encoder → learned boundary head → segment pooling → one Root/Quality prediction per segment → timed chord events. Times come from the candidate's own boundary predictions, not F or reference events. This produces segment-level outputs; simply adding HT-style pooling to a frame readout would instead remain a segmentation-aware frame model.

This removes the original sequence decoder's EOS/history channel, not all recognition problems. B18's conditional weaknesses warn that boundary repair alone may leave chord identity poor. Missed boundaries can merge several true chords and make span labels ambiguous; excess boundaries fragment holds. Boundary inference and pooling decisions must therefore be evaluated jointly with recognition, N/X and quality support, not by smoothness alone. Keep NNLS24 and the existing 170 legal chord symbols initially, so all three admitted corpora remain usable. A factorized readout must preserve legal Root/Quality combinations and distinct N/X handling; do not freely combine incompatible component argmaxes.

Minimum future ablation: (A) shared encoder + frame-flat170 readout and auxiliary boundary loss; (B) the same with segment pooling + flat170 readout; (C) segment pooling + factorized Root/Quality readout. Match sources/splits, initialization policy, tuning opportunities, exposure budget and loss weighting; duration-versus-event weighting must not silently change between A/B/C. These controls ask whether pooling and factorization each help. The old TE-DS checkpoint remains historical context; a new, matched TE-DS run would be required for a fair superiority claim against it.

Gold spans may supervise training and a separately named oracle diagnostic, never operational inference or student target generation. A model trained with hard gold spans but inferred with predicted spans has exposure mismatch. Hard threshold/argmax boundaries do not automatically pass gradients from recognition to the boundary head: specify a two-stage training contract or a justified differentiable approximation before implementation. Do not claim end-to-end joint learning merely because the code contains two losses.

Use predicted-boundary Tetrads plus boundary P/R/F1 as operational evidence. Oracle-boundary recognition only helps distinguish span classification from boundary errors. If oracle recognition is already weak, improving segmentation is insufficient; if oracle is strong but predicted-boundary output weak, localization/error propagation is the next measured bottleneck. No claim of better E, rare-chord recovery, novelty or KD benefit precedes these controls. The earlier cheap-selector proposal remains available; choosing this new architectural branch is a different allocation of project effort, not a reason to silently expand both studies.


## B21 result following the user's choice

The architectural alternative above was implemented and [verified](../E_SEGMENTAL.md#verified-gpu-result--9-december-2026). Frame-flat/span-flat/span-factor Billboard Tetrads50.50/48.25/44.96%; final boundary F132.62/39.67/38.58%. Pooling helps final timing but harms recognition/SWD; factorization adds no admitted benefit. Both candidates fail the original fixed screen. Oracle span-flat Billboard56.25% highlights privileged-span mismatch, not a deployable teacher. Head-boundary F1 worsens despite smoother chord output. Close B21, no automatic threshold/loss/seed/data sweep or promotion. This adaptation does not refute either source paper or all event architectures. The subsequent zero-training selector qualification is now complete (result below); its gate controls the selective pilot, not every possible ordinary two-teacher objective. B13 F/E remains provisional; A is another frame recognizer. Preserve all three conditions rather than treating A as proof of a new event teacher.


## Completed E-selector qualification and student focus — 9 December 2026

The [implemented analysis](../../student/E_SELECTOR_QUALIFICATION.md#verified-result--9-december-2026) uses the original110 B13 Billboard representatives,31 exact-duration/full-F-chord-matched null masks and1,000 paired work-group bootstrap draws. Root/Triad ΔU is+0.581/+0.394 points; mean **+0.488**, descriptive95% interval **[+0.276,+0.710]**. Mean-gain≥1 is the only failed gate. Precision real/null: Root75.04/73.74%, Triad84.90/84.40%. This is small positive selection information conditional on exposed development, not evidence of no information or a student/KD gain. Supported non-major mean ΔU is near zero, rare supervision gain is absent.

Ten tests, all7,260 saved masks and prior ALL tallies verify; independent raw-interval sweeps match264 rows across four recordings. [Summary](../../../reports/student/e-selector-qualification/summary.json), [verification](../../../reports/student/e-selector-qualification/verification.json). Analysis costs90.23 CPU seconds with no teacher inference/update or student training. The practical gate remains failed; do not tune until it passes or launch conditional experiment B as a positive result.

The user explicitly centers the contribution on two different teachers plus human annotation supervising one student, not stronger standalone teachers. Therefore propose a separately frozen **human-only / human+F / human+E / human+F+E** student pilot to test ordinary transfer directly. This broader question is not rejected by one selector's cost gate; it was not measured here either. Keep F BTC/E TE-DS frozen and B20/B21 closed. Annotation CE is retained in every arm; new teacher predictions must be train-only. Hard-label transfer and soft KD need distinct claims/exports, not averaging incompatible frame and autoregressive token logits. Selective FE/matched-mask controls stay deferred; no threshold/lambda search or new training is implicitly authorized by the analysis command.


## Ordinary student implementation S1 — 9 December 2026

The user authorized [S1](../../student/S1_INSTRUCTION.md): four fresh compact BTC students, human/F/E/FE controls with human annotation CE throughout, ordinary hard Root/Triad transfer, source G/S/B25/25/50 and frozen B13 teachers. The negative selector cost gate is unchanged; no selective/confidence or soft-KL claim is introduced. Real train-only smoke targets and eight CPU stages complete;49 related tests pass. Full data preflight retains all9593 train windows (361 human-unknown-only) and3950 E inference crops across645 train recordings. Student401,578 parameters. [Notebook](../../../notebooks/student/s01_hard_transfer.ipynb), [setup receipt](../../../reports/student/s1-hard-transfer/setup-verification.json). Full one-seed2000-updates/arm CUDA performance remains pending; any positive result needs paired-seed and realized-target-mass qualification before a broader claim.

## Candid post-S1 assessment and candidate pivots — 9 December 2026

**Discussion only.** The user asked for an honest assessment, objections and more distinctive directions. Applied installed `brainstorming-research-ideas` (problem-first, failure analysis, simplicity) and `creative-thinking-for-research` (reformulation, inversion, granularity). No new protocol, student/teacher adapter, notebook, dataset or training is authorized/implemented by this discussion. S1 remains a completed negative screen.

### Assessment and objections

The project remains feasible as a specialized research project, but the evidence does not support an improvement claim for current dual-teacher supervision. [S1](../../student/S1_INSTRUCTION.md) gives Billboard human/F/E/FE Tetrads46.606/46.752/46.343/46.567%; the fixed gate fails. A small student and a controlled negative result are useful engineering/research evidence, not proof that two teachers help.

Key objections: different architectures do not guarantee complementary errors; a weak teacher may add noise; full human annotation already contains the hard chord components being copied; S1 collapses both teachers to per-frame hard Root/Triad rather than directly transferring event structure; repeated development exposure limits generalization claims. All four S1 models select the budget cap, so convergence is unproven. Also, the source teacher quality and loss/auxiliary mass are confounded: FE halves F's slot and adds E. These facts motivate bounded mechanism tests, not an assumption that switching to soft KL, more data or more epochs must succeed.

The advisory process itself should improve: much effort went to standalone teacher tuning before directly testing the student's benefit. The B13 pair was a reproducible reference, not an optimal pair. Future work should require evidence for the particular knowledge being transferred and a strong F-only control before another long teacher campaign.

Timing specialization must be tested rather than assigned by architecture name. B13 E boundary F1±0.2s is4.66% versus F43.60%; B21 B final boundary F1 is39.67% in its separate study. The latter is not a matched architecture comparison, but these observations do not establish E as a better timing expert. B21 B oracle-span Tetrads56.25 versus operational48.25% is privileged diagnostic evidence, not deployable accuracy or a promise of recoverable student gain.

### Candidate list retained before narrowing

| Candidate | Assessment |
|---|---|
| Repeat unchanged S1 over more seeds | Not selected after its failed cost screen; no winning recipe to confirm |
| Add more corpora immediately | Deferred; changes domain/support without isolating present supervision weakness |
| Extend all student budgets | Possible optimization study because cap selections are increasing; not evidence E will help |
| Existing B21 B as ordinary E | Smallest existing-checkpoint diagnostic; standalone quality does not prove transfer utility |
| Global Root/Triad teacher preference | User's earlier idea remains possible; train conditional precision is not a valid deployment weight |
| Per-example calibrated teacher routing | Conditional candidate; needs honest calibration and mass/composition controls |
| F teaches identity, E predicted timing | Conditional candidate; incremental timing information beyond F must first exist |
| Temporal relational/consistency transfer | Conditional; compare F-derived relations and generic smoothness, not only supervised-only |
| Privileged event teacher for labeled training | Most interesting reformulation for the current labeled-data setting; proposed, not adopted |
| Reduced student-label budget | Separate scope; teachers trained on full labels prevent a claim of lower total annotation cost |
| Full-chord soft KD with F | Useful objective comparator; not evidence that adding E helps |
| Compact supervised/F-only application plus negative findings | Legitimate fallback if bounded E contribution tests remain negative |

### Proposed reformulation: frame teacher plus privileged region teacher

A teacher used only during student training need not be a standalone autonomous song transcriber. For labeled training songs, use the available **training-only** chord boundaries to let a frozen event recognizer aggregate within regions and provide a learned soft chord distribution or representation. F teaches frame-level evidence; E teaches region-level harmonic evidence. At development/test/inference the student receives only ordinary features, never boundaries or labels. This revisits historical P2's oracle-event idea for a different training-only role; it is not a previously untried project primitive or an operational teacher score.

[Unifying distillation and privileged information](https://arxiv.org/abs/1511.03643), especially its generalized-distillation construction, supplies a methodological precedent for training-only information. [Relational Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.pdf) motivates considering transferred relationships instead of only individual argmax labels. Neither paper establishes this ACR adaptation's novelty or success.

Use existing B21 B as a feasibility candidate rather than design another architecture from scratch. Freeze its already selected weights; supplying gold training spans must not silently reselect a checkpoint using oracle validation scores. E must predict its distributions/features, not receive the gold chord identity as its output. Student region aggregation may be a training-only loss, without requiring regions at student inference.

**Strongest objection:** human annotation already supplies boundaries; an apparent gain might be ordinary segment regularization or privileged pooling, not E knowledge. Never transfer gold boundaries as if they were an E-discovered target. Minimum conceptual controls: human-only; human+F frame supervision; that same baseline+F region supervision; that same baseline+E region supervision. The last two use the **same training spans, observed duration, output/target type, auxiliary weight and normalization**. They ask whether E adds anything beyond the same region privilege given to F. If a candidate looks positive, direct gold-region CE/regularization is an additional relevant comparator. Vocabulary/order/probability alignment and N/X handling must be specified before implementation; do not equate BTC frame probabilities with TE-DS token logits.

This proposal narrows the question to **supervised compression with training-only privileged information**. It cannot generate E pseudo-labels on unlabeled songs without another boundary source, and cannot claim annotation savings merely because the student receives fewer labels while its teachers saw the full annotation set. The application remains audio→chords because only the student is deployed. The current three-corpus chroma route can support the idea without new Billboard audio.

### Prior art, novelty and stopping

ACR pseudo-labeling/selective KD is already studied in [Phan et al.](https://arxiv.org/html/2602.19778v1); its large unlabeled-audio pipeline is not the same as our fully labeled pilot. Search also returned an [IEEE abstract titled Heterogeneous Knowledge Distillation for Automatic Chord Recognition: A Dual-Path Multi-Teacher Framework](https://ieeexplore.ieee.org/abstract/document/11682444), describing CNN/BLSTM/Transformer teachers. This latter is an **abstract-level overlap lead only**: full text and independent bibliographic confirmation were not obtained in this pass. Generic multiple-teacher weighting also has prior work. Do not claim novelty from the teacher count or from this limited search's lack of an exact match.

Next recommended decision remains a **small no-training qualification**, not a fresh architecture or automatic 8,000-update run. Examine whether the frozen E candidate supplies additional useful region/component information beyond F on matched domains. If moving to the privileged route, separately prespecify the region controls above and assess held-out student-only Tetrads and timing under fixed budgets; training-only teacher oracle gains are not its endpoint. A positive student screen needs paired-seed confirmation; an E that cannot outperform the relevant F-region/direct-annotation control should not be retained to preserve a two-teacher narrative. Preserve all failed historical screens and the supervised/F-only fallback. The user has not selected this pivot.


## Challenge to the frame/event hypothesis — 9 December 2026

The user clarified the intended mechanism: F supplies fine temporal evidence; E supplies coherent chord regions; one student learns both alongside human labels. This remains a plausible **hypothesis of complementary errors**, not a consequence of output granularity. The proposed privileged-region alternative above remains optional. This review changes no teacher, objective, notebook or training protocol.

### Mechanism and its strongest failure cases

- **Frame output does not mean local-only context.** Our BTC attends bidirectionally across a 108-frame input. An event output does not guarantee accurate cuts. Predicting one C:maj throughout C:maj → G:maj → A:min avoids fragmentation while missing both changes. Evaluate false merges as well as false cuts.
- Existing [B13 evidence](../BILLBOARD_MIXTURE_INSTRUCTION.md) gives Billboard boundary F1 ±0.2s F43.60/E4.66%, with E boundary recall2.63%. E is not presently established as the timing expert. [B21](../E_SEGMENTAL.md) span-flat improves final timing over its matched frame-flat control (39.67 versus32.62%) while losing recognition (48.25 versus50.50% Tetrads). This is a real tradeoff, not successful compensation. Historical B13/B21 comparisons do not isolate architecture.
- **Agreement filtering and correction are different mechanisms.** F≠E includes the useful E-correct/F-wrong cases; an agreement-only mask rejects them. Agreement can raise target precision, but that alone does not establish learning E's corrections. Different architectures can also share systematic errors.
- **S1 is a limited test of this story.** It transfers hard Root/Triad labels on the frame grid, with no explicit boundary, duration or region-relation objective. Such labels can convey timing indirectly; the experiment does not isolate event-structure transfer. Its negative fixed-budget result remains valid. Selecting the last update while improving also limits a convergence claim, not a license for automatic extensions.
- Hard-label transfer may reasonably be called **hard distillation / teacher-assisted supervision**. Soft KD requires distribution-based targets; selective KD requires a declared acceptance/weighting rule. Do not describe S1 as soft KL distillation. Same labeled songs can support useful regularization/compression, but do not establish new data or annotation savings.

### Competing explanations, with evidence

| Explanation | Assessment and next discriminating evidence |
|---|---|
| Chroma loses decisive information | Possible for some distinctions. It folds octave-related pitches, not all chords sharing a root: C–E–G and C–Eb–G differ. NNLS24 retains separate bass/treble profiles but loses fine register/spectral detail. Both teachers seeing the same lossy input cannot recreate missing evidence merely through KD. Context may still resolve some ambiguity. |
| Chroma caused the weak E results | Not isolated. In [the matched three-seed frontend study](../FRONTEND_REPEAT_INSTRUCTION.md), CQT→chroma F Tetrads23.01→25.71% on GuitarSet and46.97→53.33% on SWD; E8.68→10.32% and16.14→17.14%. This supports chroma for that recipe, not universal frontend superiority or equivalence. |
| We need more architectures | Architecture fidelity is a stronger first question than architecture count. Our TE-DS already has an encoder–decoder. B21 instead uses its encoder plus hard-cut span pooling; recognition loss does not differentiate the cuts. It is an adaptation, not a faithful reproduction of either source method. LSTM/BiLSTM remain candidate controls, not an explanation established by current failures. |
| Metrics explain the gap | [HT](https://archives.ismir.net/ismir2019/paper/000030.pdf) evaluates a 26-class major/minor-oriented task; its headline scores cannot rank our 170-symbol Tetrads task. [The event paper](https://arxiv.org/html/2604.24386v1) already reports Tetrads with five folds. Its gap cannot be dismissed as simply our stricter metric. Match mapping, N/X eligibility, time coverage, sources and splits; retain primary Tetrads and complementary timing metrics. |
| Pitch augmentation is missing everywhere | False project-wide, true of current S1's frozen recipe. [Earlier CQT repeats](../../p2/guitarset/GUITARSET_TRANSPOSITION_REPEATS.md) gave oracle-event E+3.36 points versus F−0.10; [B14](../E_AUGMENTATION_INSTRUCTION.md) mixed pitch/recrop changes were inconsistent. Neither proves the current autonomous E will improve. Pitch transposition changes root, not quality, so it does not by itself rebalance rare qualities. |

For a future chroma transpose, rotate each 12-bin bass/treble block separately and transpose label roots/bass consistently, preserving N/X. A rotation over all24 bins mixes their roles. Feature rotation is not guaranteed identical to waveform shifting plus NNLS extraction. New waveform/MusicGen features require admitted audio; Billboard chroma cannot reconstruct it.

The user's [2512.22621 reference, §§5.3–5.7](https://arxiv.org/html/2512.22621v1) reports pitch benefits in its setup, no gain from generative features, and no overall accuracy gain from beat-wise prediction. Its reference-transition condition is explicitly oracle. These are candidates with mixed evidence, not a list of established missing improvements. MusicGen features change representation/pretraining; beat prediction introduces a timing dependency. Neither is simply pitch augmentation.

### Numeric Billboard features versus HT windows

There is **no numeric-file-versus-image obstacle**. The [author's preprocessing](https://github.com/Tsung-Ping/Harmony-Transformer/blob/master/Preprocessing_Billboard.py) directly loads `bothchroma.csv` with `np.genfromtxt`. Its chroma route forms21×24 local patches at hop5, flattens each to504 values and groups100 patch tokens. [Model defaults](https://github.com/Tsung-Ping/Harmony-Transformer/blob/master/Harmony_Transformer.py) match that shape; tonal-centroid features are separately prepared. A heatmap is a visualization of the numbers, not another kind of training data; MIDI piano rolls are a different representation.

```text
Billboard numeric chroma [T,24]
    → overlapping local patches [21,24]
    → chroma tokens [504]
    → sequences [100,504]
    → model embedding
```

Our framewise24-dimensional projection is a different input contract from that patch construction. Channel order, native timestamps, sampling, normalization, padding and labels also need matching before claiming HT reproduction. Author code uses a straight-through gradient for binary boundaries and slope annealing; B21's detached hard cuts do not implement that mechanism. Windowing needs the existing feature sequence, not the missing audio.

### Bounded next question, not another automatic training campaign

First qualify **operational** E13/E21-B information with F fixed on matched development recordings: complete-chord correctness near reference changes versus interiors; boundary precision/recall, false cuts and false merges; E-only correct duration where F fragments; and the reverse errors where E merges real changes. Reference boundaries define analysis strata only, never operational predictions or target acceptance. Report corpus, quality, duration and shared-coverage strata; global teacher accuracy is not a per-example oracle router.

If useful E-only temporal evidence exists, separately freeze a student test that transfers that evidence, with F-only temporal/region supervision and generic smoothing/direct-annotation controls. This distinguishes E knowledge from ordinary temporal regularization. If it does not exist, reject the present teacher/transfer mechanism rather than rescue it through changing data, metric and architecture together. The optional privileged-training route requires its own controls and does not establish pseudo-labeling on unlabeled songs. No new qualification output, KD objective or experiment is implemented here.

### Source coverage and limits

Applied installed `research-lit` and the problem-first/failure-analysis lens of `brainstorming-research-ideas`. Primary web text and author code contributed; local PDFs were inventoried, not parsed. Four planned sources are retained in the [coverage/provenance receipt](../../../reports/baselines/teacher-review/hypothesis-literature-review.json). The bibliography helper returned **VERIFY_PENDING for all four** after transient API failures; direct source reading is not promoted to successful helper verification. No independent different-family review or exhaustive novelty search is claimed.

| Source | Contribution in this pass | Bibliographic helper status |
|---|---|---|
| HT, ISMIR2019, plus author code | Input/window contract and adaptation comparison | VERIFY_PENDING |
| Event paper,2604.24386v1 | Encoder–decoder, evaluation and training contract | VERIFY_PENDING |
| Chord Recognition with Deep Learning,2512.22621v1 | Augmentation/feature/beat outcome check | VERIFY_PENDING |
| BTC,1907.02698 | Abstract-level contextual-attention check, plus inspected local implementation | VERIFY_PENDING |

## Step 0 result: F + HMM control — 11 December 2026

The locked, zero-training [Step 0 control](../STEP0_F_HMM_CONTROL.md) tested whether E's segmentation advantage survives structured decoding of F. On Billboard dev, train-calibrated F + HMM reached Tetrads 50.14 (F argmax 49.80) and boundary F1 ±0.2 s 52.12, versus E13 4.66 and B21-B 39.67, with no coherence advantage for either E. The locked gate is **REFUTED for both**: E's boundary/region role in this review is dropped; any E role must be identity-only with new evidence. One seed on exposed dev; a screen only. The proposed follow-up (S2 pseudo-labels on unlabeled songs with F + HMM as segmenter) awaits human authorization.
