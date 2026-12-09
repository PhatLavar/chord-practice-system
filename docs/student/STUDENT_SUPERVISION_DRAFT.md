# Student supervision and knowledge distillation: research draft

Draft dated **5 December 2026**, updated **9 December 2026**. [Vietnamese](STUDENT_SUPERVISION_DRAFT-VIE.md). The historical options below are now narrowed into the implemented [S1 ordinary hard-transfer pilot](S1_INSTRUCTION.md). Full Kaggle S1 exports are now audited; execution completed, but the fixed FE improvement screen failed. Soft KL and selective KD remain future hypotheses, not implemented results.

**Current status — 9 December 2026:** B20/B21 teacher screens are closed. The frozen-E selector analysis is complete: mean useful-supervision gain **+0.488 points**, descriptive95% interval **[+0.276,+0.710]**, below the prespecified+1-point practical threshold. E has a small conditional signal, not a qualified selective-policy gain or a measured student benefit. Keep B13 BTC F / TE-DS E frozen; the primary contribution remains student transfer from both plus human annotations. Do not restart teacher optimization as a prerequisite.

## Completed S1 screen — 9 December 2026

[S1 results](S1_INSTRUCTION.md) are audited against raw references: human/F/E/FE Billboard Tetrads **46.606/46.752/46.343/46.567%**. All four complete 2,000 updates and select the endpoint. FE−human/F/E is −0.0386/−0.1848/+0.2244 points, so the fixed +1-point/all-control screen fails. [Receipt](../../reports/student/s1-hard-transfer/result-verification.json): 48 endpoint/corpus cases, 1,488 recording endpoints, 645 full train target records and four selected student weights verified; 56 related tests pass. No numerical GPU forward/optimizer replay or cross-family review is claimed. CPU initialization rebuilt under torch 2.15 differs from Kaggle 2.11; recorded common initialization and exact selected weights are separate evidence.

Close the unchanged S1 recipe without automatic seed/loss/budget/data expansion. Its negative one-seed hard Root/Triad result does not refute all two-teacher KD. Proposed next: no-training E13/E21 supervision comparison with F fixed, followed only after review by a separately frozen matched student protocol. [Detailed proposed controls and stopping](S1_INSTRUCTION.md) preserve the old failed screen. No new student notebook/config is implemented here; historical draft options below are not current execution instructions.

## Completed selector qualification — 9 December 2026

The [research review](../baselines/teacher-review/RESEARCH_DIRECTION_REVIEW.md) prescribed Root/Triad agreement versus31 null masks matched by recording, component, full F chord and operational duration. All110 Billboard representatives are analyzed, source identities verified, original full-cohort tallies reproduced and7,260 saved masks checked. Root/Triad ΔU **+0.581/+0.394 points**; precision differences **+1.297/+0.497 points**. The mean-gain gate alone fails; supported non-major effects are near zero and no rare supervision gain is established. [Full bilingual protocol/result](E_SELECTOR_QUALIFICATION.md), [summary](../../reports/student/e-selector-qualification/summary.json), [verification](../../reports/student/e-selector-qualification/verification.json). This measures hard component selection, not soft KD, direct E-only correction or annotation savings. Existing compact labels cannot supply comparable F/E soft distributions.

## 1. Idea and testable questions

Train one compact frame recognizer that can run independently of the two teachers. Use the frozen frame teacher F as the first knowledge source, then test whether event teacher E helps select useful **partial** supervision where complete-chord agreement would reject everything.

Historical selective questions below remain deferred; the current primary question is whether ordinary two-teacher transfer beats the same student with either teacher alone:

1. Does ordinary soft KD from F improve the compact student relative to the same student trained with human labels alone?
2. Does component agreement improve student learning relative to F-only supervision and whole-chord agreement, with student architecture, loss form and training budget held fixed?

The second question tests teacher-guided **selection**. An agreed component has the same value as F's component, so E filters F's targets; this policy does not transfer E-only corrections where F is wrong. Reliability-weighted disagreement/routing remains a separate, parked alternative.

## 2. Evidence inherited from the teacher stage

Freeze the [existing mixture-B pair](../../configs/baselines/component-agreement.json); b10's recognition-selected E is exactly the same state as the earlier CE-selected E. Do not search other source/budget/seed combinations for a favorable pair. [Final teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md)

- F/E mixture-B GuitarSet/SWD Tetrads is 23.44/48.57% and 8.33/16.46%, respectively. E is not uniformly stronger than F.
- GuitarSet Triad-type component agreement increases eligible coverage from 12.65% to 21.82%, with precision decreasing 97.06%→93.32%. This is a supervision tradeoff, not a student gain.
- E emits X over 76.70% of GuitarSet audio. Accepted Extension is overwhelmingly `none`; rare complete-chord correct acceptance is zero in the fixed analysis.
- Agreement masks are measured on exposed development validation. Those predictions must never be used as student training labels. Fresh **train-only** teacher predictions would be required.

These findings motivate a narrow pilot, not a claim that selective supervision will succeed. [Agreement evidence](../baselines/B3_COMPONENT_AGREEMENT.md), [E diagnosis](../baselines/TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md)

## 3. Proposed student architecture

First candidate: a **smaller BTC frame model**, reusing the pinned implementation and [existing adapter](../../src/acr/models/btc.py), rather than inventing another model family. Proposed starting dimensions: four bidirectional blocks, hidden/key/value/feed-forward widths 64, four attention heads per directional branch, 144-bin CQT and 108-frame windows. Retain a flat 170-class readout with the same symbolic vocabulary as F, including X/N. These dimensions are a draft, not an implemented or profiled configuration.

All student arms use the same architecture and fresh initialization. Do not initialize one arm from F and another randomly. Reuse F's front end and frozen training-only mixture normalizer for the compression pilot, so data representation does not change with supervision. Record trainable/active parameter counts, memory and measured inference cost; fewer configured layers alone is not a measured deployment improvement. The bidirectional/windowed candidate is an offline recognizer, not a demonstrated streaming system.

Derive Root/Triad/Extension probabilities by summing the student's complete-chord probabilities over the classes sharing a component. This permits partial-label losses without adding different heads/capacity between conditions and preserves valid complete output combinations. It is a proposed training adaptation; the existing historical factor-head loss is not already a drop-in implementation. No Bass/ninth/eleventh/thirteenth expansion is included.

## 4. Two data tracks, with different claims

| Track | Teacher label access | Student supervision | Claim it can test |
|---|---|---|---|
| A: compression/transfer pilot | Existing teachers trained on the admitted training labels | Same training recordings; human CE plus optional teacher objectives | Knowledge transfer/regularization and compact-model tradeoffs |
| B: later label-budget/SSL study | Teachers trained only on a prespecified labeled subset L | Human supervision on L; teacher supervision on separate U inside parent train | Whether unlabeled audio helps at a fixed human-label budget |

**Start with A**, after the presentation, using GuitarSet + SWD and the existing parent train/development partitions. Both student and teacher may use all permitted human train labels in this track; this is not evidence of annotation savings. Distillation on the original labeled training set is a valid setting discussed by [Hinton et al.](https://arxiv.org/html/1503.02531v1), but its benefit still needs measurement here.

For B, do not simply hide labels from the student while reusing teachers that already learned them. Split L/U before teacher training, keep paired/derived recordings together, and audit all pretraining/calibration label access. SWD performances of one composition stay together; GuitarSet comp/solo pairs and augmented derivatives stay together. Do not claim unseen-repertoire generalization from the existing player split. L/U is inside training only; development/test never enter the transfer set. Rarity and training statistics must then be fitted from the declared accessible training labels, not secretly from hidden U truth.

The existing development pools have been repeatedly exposed. New seeds or a new stage name do not make them untouched test data. A later independent evaluation protocol is required for generalization claims beyond this pilot.

## 5. Common alignment and target contract

1. F produces native frame logits/timestamps; E produces free-running event labels and predicted boundaries from audio/SOS alone. Neither receives gold event boundaries or gold prefixes during transfer-label generation.
2. Reuse the prediction-derived interval union in the [agreement evaluator](../../src/acr/evaluation/agreement.py). Map its masks/labels to the student's F-aligned frame grid with an explicit interval convention. Use frame/interval duration weights when the time grid is nonuniform; fix crop seams/padding treatment across arms.
3. Interchange symbols through the fixed vocabulary; BTC output IDs, project IDs and TE-DS tokens are not interchangeable integers.
4. X is abstention/unknown, not N. Reject X-based agreement. N has no Root/Triad/Extension target. Never fill a rejected component from reference truth or fabricate a complete chord from a partial mask.
5. Store teacher/config/checkpoint hashes, source recording IDs, timestamps, masks, accepted duration and per-source/component coverage. Annotation labels may score a training diagnostic but must not decide the teacher-only acceptance mask.

**Primary hard-agreement pilot uses Root and Triad only.** Extension and Gate remain reported diagnostics: Extension's observed default dominance and missing N reference support make them weak first supervision targets. The same two-component set is used by every hard-supervision arm. Adding Extension/Gate later is a separate ablation, not a silent policy change.

## 6. Ordinary KD and selective hard supervision

### Soft KD from F

Use complete-class logits with an explicitly checked shared 170-symbol ordering:

`L_soft = T² × mean_frame KL(softmax(z_F / T) || softmax(z_S / T))`

`L = L_human + lambda_soft × L_soft`

Here `mean_frame` uses the shared valid transfer grid and duration weights if needed, with no teacher-dependent change of denominator.

`L_human` is the same masked human complete-chord CE in every arm. It excludes unknown/OOV complete targets and padding under the existing contract. Soft KD uses the same valid, nonpadding transfer frames across its condition; it must not inspect reference correctness to retain only teacher successes. Record the treatment of F's X probability: the baseline retains the full distribution, without silently removing/renormalizing unknown mass. F has no positive X supervision under its masked-target recipe, so X probability is not a calibrated reliability estimate. Temperature/lambda are prespecified later, not tuned by a broad validation search.

This follows the soft-target principle of [Hinton et al., §2](https://arxiv.org/html/1503.02531v1). Hard argmax labels plus an acceptance mask are a different objective; do not call them the same conventional soft KD baseline.

### Partial hard targets from agreement

Let `p_S(c | x_i)` be the student's complete-class probability. If component k is accepted with value v:

`P_S(k=v | x_i) = sum_{c: component_k(c)=v} p_S(c | x_i)`

`ell(i,k) = -log P_S(k=v | x_i)`

N/X do not belong to a supported Root/Triad set. Keep that probability mass in the full softmax denominator; do not condition it away when computing the accepted-component loss. Use stable log-sum-exp arithmetic in a future implementation.

With K=2 (Root/Triad), mask M and frame duration `dt_i`:

`L_hard(M) = sum_i dt_i × [sum_k M(i,k) × ell(i,k) / K] / sum_i dt_i`

`L = L_human + lambda_hard × L_hard(M)`

Keep the denominator over **all valid transfer duration**, including rejected positions with zero contribution. This makes lower coverage reduce the auxiliary signal; normalizing each condition only by its accepted labels would silently amplify heavily filtered policies. Keep lambda and this convention identical across hard-mask arms, and report the actual effective auxiliary weight.

If F predicts C:maj and E predicts C:min, Root C is accepted and Triad is rejected. Extension none is not used in this first pilot. No complete target C:maj or C:min is created by that partial agreement. Human CE, when available, remains a separate unchanged term.

### Why E soft KD is deferred

E's saved token probabilities are conditional on a generated history/time/root, not a frame-aligned categorical distribution equivalent to F's chord softmax. Do not average F logits with E token logits, treat a token probability as calibrated chord confidence, or multiply chosen token probabilities and call that a comparable per-frame distribution.

[Kim and Rush, sequence-level distillation](https://aclanthology.org/D16-1139/) is relevant background for generated-sequence supervision. Our first pilot instead converts free-running E hard predictions into interval labels and uses them for agreement masks; it is not a reproduction of their method. [FixMatch](https://arxiv.org/abs/2001.07685) motivates studying selective pseudo-labels, but confidence/augmentation assumptions do not transfer automatically to this audio pair. No arbitrary 0.9 threshold or FixMatch reproduction is proposed.

## 7. Staged experiment matrix

| Arm | Same student receives | Question |
|---|---|---|
| S0 | Human CE only | Compact supervised baseline |
| K_F | Human CE + F soft KD | Does ordinary distillation transfer useful information? |
| H_F | Human CE + all defined F Root/Triad hard targets | Same hard-loss baseline for filtering |
| H_W | Human CE + F Root/Triad targets only when supported full F/E chords match | Whole-chord agreement selection |
| H_C | Human CE + each defined F Root/Triad target when that component agrees with E | Component agreement selection |

Start with **S0 and K_F**, one fixed seed, to validate the ordinary transfer setting and the compact baseline. A negative result is preserved and diagnosed; it does not logically disprove every selective policy. After review, run H_F/H_W/H_C under the same frozen hard objective. S0 is shared if its complete source/config/data/seed identity still matches.

The primary hard-policy comparison is **H_C versus H_W and H_F**, not H_C versus only K_F: target softness, component objective and selection would otherwise be confounded. H_C uses more partial coverage than H_W; its benefit could arise from amount, composition or noise of supervision. If promising, add one coverage-matched F-only mask using source/component-stratified teacher-only subsampling, before claiming selection quality itself explains the gain. No reference-label stratification or oracle routing.

Fix architecture, initialization, optimizer, source-example draws, update budget, human-label access, checkpoint criterion, padding/alignment and augmentation across comparable arms. Use equal-corpus development Tetrads for student selection, earliest strict best, with identical observation points. Absolute update counts, batch/profile, loss weights and initial seed must be frozen after a small setup/profile check; none is an executable setting yet. Do not expand to a data/architecture/temperature sweep simultaneously.

One seed is a screen. Repeat a promising matched comparison with three paired seeds before calling the effect stable, keeping all outcomes and source tradeoffs. Seeds measure optimization variation, not new independent songs. Teacher pair stays fixed in Track A; teacher uncertainty is a separate study.

## 8. Metrics, acceptance and stopping

- Primary: raw-reference duration Tetrads per corpus and their equal-corpus mean. Report Root/MajMin/Triads, eligible/excluded seconds and source regressions.
- Secondary: per-quality duration recall/support and rare/unseen categories under the same declared train-only definition. Rare complete-event recall may be added only with a prespecified event-assignment rule and an explicit distinction from raw timeline recognition; do not reuse old Billboard numbers as this protocol.
- Supervision audit: selected seconds, correct selected seconds, precision/coverage and default-label distribution per component/source, on a separately declared diagnostic scope. Training-mask precision is not unseen-data reliability.
- Deployment: measured parameters, latency/throughput, peak memory and recognition loss relative to F on the same hardware/input scope. The student alone runs at deployment; two-teacher cost belongs to offline target generation and must still be reported.

Before GPU work: check class ordering, marginalization, X/N/padding, empty masks, temporal alignment, identical student initialization/draws, GT-independent masks and no validation transfer records. In Track B additionally prove teacher never saw hidden U labels.

Stop the bounded pilot after its declared comparisons. No improvement is a useful answer; do not automatically add corpora, alter teacher architecture, cherry-pick a seed or tune thresholds until one condition wins. If selective supervision helps common chords only, state that; rare-chord and annotation-saving claims remain unproven. A lower-cost student with a measured accuracy tradeoff is a separate compression outcome, not proof of higher accuracy.

## 9. Decisions before implementation

This draft proposes compact BTC, Track A first, F soft KD first, and teacher-only Root/Triad agreement as the first selective objective. It leaves the following for a concrete post-presentation protocol: parameter/profile feasibility, student batch/update budget, one fixed temperature/lambda recipe, transfer-cache schema/alignment tests, and the independent-evaluation plan. A later SSL label budget and teacher retraining are separate work.

Suggested presentation wording: "The planned student phase first tests ordinary distillation into a compact frame recognizer. It then compares F-only, whole-chord and component-agreement supervision under a shared hard-label objective. Current teachers' limitations are carried into that study; reliable rare supervision and label savings have not yet been demonstrated."

## DeChord and structured-recognition reference — 8 December 2026

The [DeChord source review](../baselines/teacher-review/DECHORD_REVIEW.md) distinguishes a pretrained five-model component ensemble/HMM from our proposed student learning with F/E and human labels. Seven conceptual factors (Root/Triad/Bass/7/9/11/13; Root+Triad grouped in the referenced network) are prior work, not a new contribution of this draft. The current teachers do not expose Bass/9/11/13 targets; unavailable components must be masked, not fabricated as absence. Parsed UI notes/bass fields and null confidence are not teacher soft distributions. No larger-vocabulary student or third teacher is authorized/implemented by this review.

This document preserves the historical CQT pilot design. The clarified product goal is complete mixed-instrument songs; the current chroma/Billboard teacher candidates have not inherited the old B3 confidence/coverage guarantees. A future executable student protocol must freshly freeze teachers, inputs, label mapping, supervised-only/ordinary-KD controls, temporal alignment and data roles. Annotation CE remains distinct from auxiliary teacher supervision; do not run this old draft as a current full-song protocol.


## Chroma-based teacher qualification and KD roadmap

Proposal discussed 8 December 2026; not an executable/frozen protocol. This section guides the next design review toward the user's main contribution (two-teacher supervision), rather than reopening indefinite teacher architecture searches. The historical CQT pilot above remains evidence/context, not the selected current song-domain recipe.

**Representation:** retain audio → whole-record NNLS24 (bass + treble) → F/E → student as the practical research route, reusing feature-only Billboard. Original Harmony Transformer supports a chroma approach, but its audio chord task has 26 outputs (24 major/minor triads, others, N); it is not evidence of detailed-14-quality performance or a reproduction of our free-running TE-DS. [HT §§4.1.1 and 4.2.1](https://archives.ismir.net/ismir2019/paper/000030.pdf). Canonical extractor/bin order/tuning/rollon/scaling, time origin, crop context and masks must be frozen before any new run; retain differences in the historical B13/B16–19 recipes. Chroma is an engineering choice here, not a proven superior representation. CQT pretrained BTC stays optional on admitted audio, outside the main input contract.

| Data | Proposed role | Limit |
|---|---|---|
| Billboard official NNLS24 + detailed labels | Main currently executable pop-song teacher/KD development source | Existing 367/110 roles are exposed development, not new untouched evaluation; no admitted raw audio |
| GuitarSet / SWD | Reuse admitted audio/labels for extraction and transfer checks | Auxiliary domains, not the product's main song scoreboard |
| New matched real mixed-song audio/labels | Small alignment/extraction pilot, then separately reserved application evaluation | Requires recording/version, alignment and overlap checks; a small pilot alone is not a broad benchmark |
| Beatles / USPOP precomputed chroma leads | Audit access/schema only; defer training admission | Beat-synchronous/non-NNLS24; Beatles labels reduced to 25 categories; USPOP annotation overlap unknown |
| AAM audio mixes + chord labels | Optional later synthetic-source/pretraining control for both F/E | Synthetic-to-real transfer and quality mapping unverified; not the real-song test |

AAM is a feasible audio-access lead rather than a replacement for natural song data: [v1.1.0 release](https://zenodo.org/records/5794629), [2025 ACR synthetic-training study](https://arxiv.org/html/2508.05878v1). It has not been downloaded/admitted here. Avoid adding it alongside a new loss/model/decoder in one experiment.

**First action: frozen B13 Billboard audit.** Reuse the existing control/+Billboard predictions and exact checkpoint identities. Measure full-timeline Tetrads, per-quality support/precision/recall, N/X, timing and duration-weighted F-only/E-only/both/neither correctness for actual supported components. Ground truth scores outcomes; it must not supply inference boundaries/prefixes or an acceptance policy at deployment. Report achievable oracle diagnostics only as upper bounds. Full soft-confidence analysis needs a separately specified frozen replay because export lacks complete F logits; do not invent probabilities from labels. Billboard interval timing is partly interpolated by its provider, limiting claims about fine boundary precision.

**Bound teacher work.** Freeze F while inspecting E. Overall superiority of E is not required, but usable complementary correctness/timing and precision/coverage are required to motivate its supervision. If audit reveals a specific repairable weakness, propose at most one E intervention with a matched control and fixed cost; confirm a promising result before selecting a final pair. Prespecify thresholds/selection/budget on development before that run. If it fails, retain the negative result and stop expansion; do not promote a weak E solely because the method calls for two teachers. Train-fit/gold-prefix success alone does not qualify it.

**Then freeze a student experiment.** Same compact student, input/vocabulary, labeled examples, initialization seeds, optimizer/update budget and loss definitions across: (1) annotation CE only, (2) CE + F supervision, (3) CE + E supervision, (4) CE + ordinary F/E supervision, (5) CE + selective F/E supervision. Preserve the same target/loss types between ordinary and selective arms; only selection changes, with accepted target mass and normalization reported. Soft logits and hard pseudo-labels must be named accurately. E targets must come from free-running predictions with explicit temporal alignment, never gold prefixes. Unavailable components are masked. Teacher targets are generated only for student-training recordings; calibration/selection data stay separate from final evaluation. Same-seed paired repeats (three seeds for a promising comparison) test repeatability; these alone do not create independent evaluation data.

Teacher training does not require knowledge of final test labels; same-recording/edition and composition overlap checks remain necessary. Evaluation should report Tetrads/Root/MajMin/Triads, timing, per-quality behavior, N/X and student size/latency. The main claim is the paired student difference from supervised-only, F-only and ordinary two-teacher supervision, not teacher accuracy alone, an oracle union, or a subtraction from HT's published score. Supervised KD on labeled songs is the first study; unlabeled-data expansion/SSL is a separate later claim. A feature-based Billboard study can test the KD hypothesis, while new raw-song audio is needed to validate the deployed extraction/player path.

This turn adds planning documentation only. No corpus acquisition, training notebook, teacher replacement, thresholds or student implementation is introduced.


## B13 audit outcome — 8 December 2026

The [completed Billboard audit](../baselines/BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-b13-teacher-reliability-audit--completed-8-december-2026) supports a provisional Root/Triad filtering pilot, not qualified final teachers. +Billboard component agreement P/C is Root 75.04/43.53%, Triad 84.90/75.76%, complete 61.67/41.42%; rare complete accepted correctness is zero. Extension is 99.9878% none and fails to improve on a same-subset constant-none comparator. E boundary F1 ±0.2 s is 4.66%, F 43.60%. Do not assume E contributes better boundaries or reliable rare/extension supervision. E-only correct component seconds are an oracle diagnostic, not an acceptance policy.

B20 completed and failed its [prespecified screen](../baselines/E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026). Return to the train-only supervised student protocol with all five controls above and consistent target/loss types. Keep the frozen F/E reference pair; no B20 replacement, further warmup seeds, student targets or student training are introduced by this audit. E remains provisional; E-only and F-only controls must test its actual contribution. A F-confidence filtering comparator needs an explicit frozen-logit/calibration design before any superiority claim for agreement filtering. Report accepted target mass, N/X/OOV exclusions, common/rare errors and exposed-development limits. Annotation supplies the supervised target; teacher disagreement must not overwrite known truth. Any future teacher intervention remains separately controlled.
