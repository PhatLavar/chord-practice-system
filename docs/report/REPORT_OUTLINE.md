# Specialized-project report outline (đồ án chuyên ngành)

[Vietnamese](REPORT_OUTLINE-VIE.md) (complete companion; the report itself will likely be written in Vietnamese).

**Status: proposed outline, created 13 December 2026 at PhatLavar's request. This is not a result document.** PhatLavar decided the report covers: idea + small feasibility experiment + results + plans for the graduation thesis. The evidence chain is Step 0 → T1 → S2a dev → S2a test ([AI_HANDOFF.md](../../AI_HANDOFF.md)).

Rules for this outline and for the report written from it:

- Every result statement below is copied from a verified document or receipt and links to it. The outline adds no new number, interpretation or conclusion.
- **Allowed claim** = a sentence recorded as allowed in the cited document. Quote it; do not strengthen it.
- **Not allowed** = recorded as not allowed in the cited document. Do not write it in the report, even softened.
- **NOT verified** = listed as not verified in a receipt. Keep the label in the report.
- **Proposed in this outline** = not recorded anywhere in the repository before this outline; it needs PhatLavar's decision.
- **To write by hand** = prose, figures and references that PhatLavar writes. No citation is invented here; references to collect are marked TODO.
- Status words follow the project rules: proposed, implemented, locally checked, user running, received, verified, deferred. No headline comparison across different metric, vocabulary, split, corpus or frontend (project rules in `.claude/agents/RULES.md`, rule 7).

## Chapter 1. Introduction

**Purpose.** State the problem, why a light student model, the research question of the feasibility experiment and the contributions, phrased only as verified findings.

**Key points.**

- Application ([AI_HANDOFF.md §2](../../AI_HANDOFF.md)): mixed-instrument song audio → timestamped chords for play-along accompaniment; not guitar-only or isolated-chord classification.
- Why a student: a compact student instead of the large teacher. Measured active parameters ([S1](../student/S1_INSTRUCTION.md)): student 401,578, frozen F 3,021,482, E 21,315,409. Recorded caveat, quote it: "This is parameter reduction, not an inference-speed or accuracy benchmark."
- Original intended contribution ([AI_HANDOFF.md §2](../../AI_HANDOFF.md)): a compact student learns from human annotations plus a frame-based teacher F and an event-based teacher E. The evidence narrowed this (Chapter 4): S1 failed its screen, Step 0 dropped E's boundary role, and the method tested is one frozen teacher F plus HMM decoding. Recorded terminology ([S2a](../student/S2A_INSTRUCTION.md)): "segment-structured pseudo-labeling / self-training, not two-teacher KD".
- Research question, verbatim from the S2a locked protocol ([S2a §1](../student/S2A_INSTRUCTION.md)): "When a compact student learns from frozen-F pseudo-labels on songs it has never seen, do labels made segment-consistent by F + HMM (Step 0 H1, λ = 3.0344) help more than F argmax labels or Gaussian-smoothed F labels with the same change rate? Is any gain more than a human-only student decoded with an HMM?"
- Contributions, each one a verified finding (details and sources in Chapters 3–5):
  1. A pre-registered evaluation workflow: locked protocols, gates fixed before outputs, one-shot test with a ledger, independent verification receipts (Chapter 3).
  2. Negative result: on exposed Billboard dev, train-calibrated F + HMM matches or beats E13 and B21-B on segmentation without losing Tetrads; the locked gate refutes E's boundary role ([Step 0](../baselines/STEP0_F_HMM_CONTROL.md); one seed, a screen).
  3. Teacher: KEEP-HMM on held-out Billboard test ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md)).
  4. Feasibility: frozen-F pseudo-labels improve the student on held-out Billboard test, one shot, 3 seeds; CONFIRMED ([S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)).
  5. Negative result: the segment-structure claim is rejected on dev and test ([S2a §6–7](../student/S2A_INSTRUCTION.md#6-returned-results)).

**Tables/figures.** Optional: a one-page pipeline diagram (audio → NNLS24 chroma → frozen F → HMM → pseudo-labels → student). Proposed in this outline; draw by hand from [PROJECT_STRUCTURE.md](../architecture/PROJECT_STRUCTURE.md) and [S2a §1](../student/S2A_INSTRUCTION.md).

**Not allowed here.** Any latency or real-time claim. Recorded ([teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md)): "Current offline, bidirectional/crop-context baselines do not establish a live/causal latency guarantee." Any claim that two-teacher KD works.

**To write by hand.** Motivation from the practice system (what a learner needs from a chord timeline); one paragraph on why compact models matter for the application, without speed numbers; a reading guide to the chapters.

## Chapter 2. Background and related work

**Purpose.** Give the reader the concepts needed for Chapters 3–5 and place the work among existing methods. Literature numbers are context only, on different splits.

**Key points.**

- Automatic chord recognition (ACR): frame classification versus segment/event prediction; Harte chord labels; the 170-class BTC vocabulary (12 roots × 14 qualities, N and X) used by F and the student ([teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md), architecture ledger).
- BTC, bidirectional Transformer frame model, author repository [BTC-ISMIR19](https://github.com/jayg996/BTC-ISMIR19), pinned in [UPSTREAM.md](../../src/acr/vendor/btc/UPSTREAM.md). Teacher F is this family (8 blocks, width 128); prediction is frame argmax.
- TE-DS event-sequence model (Kim and Park, ICASSP 2026, [arXiv 2604.24386](https://arxiv.org/html/2604.24386v1)): the family of teacher E ([LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)).
- Pseudo-labelling / self-training from a BTC teacher: Phan et al., arXiv 2602.19778. Recorded in [S2a](../student/S2A_INSTRUCTION.md): stage-1 hard argmax pseudo-labels keep 100% of frames; the selective-KD rule (0.1/0.9) is a stage-2 KD weight; Phan trains in two stages; α = 0.3 is Phan Eq. 3. Recorded in [Step 0 §4](../baselines/STEP0_F_HMM_CONTROL.md): the gains come from roughly 1,000+ hours of unlabeled audio; "The last statement is recorded from the discussion; the paper was not re-read for this document". Keep that label.
- HMM / Viterbi decoding of frame posteriors: arXiv 2512.22621 §5.1 uses a fixed self-transition probability (β = 0.15), not count matching; count matching is this project's adaptation ([Step 0 correction](../baselines/STEP0_F_HMM_CONTROL.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md)). Korzeniowski and Widmer, arXiv 1702.00178.
- Harmony Transformer and the event paper inspired the B21 boundary-aware adaptation; "not a faithful reproduction of either full paper" ([AI_HANDOFF.md §6](../../AI_HANDOFF.md), [B21](../baselines/E_SEGMENTAL.md)).

**Table 2.1 Literature anchors (context only, different corpus, split, vocabulary and metric; no headline comparison).** Copy from [T1, "Literature anchors"](../teachers/T1_FROZEN_TEACHER_BASELINE.md) and [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md):

| Source | Recorded setting / number | Recorded in |
|---|---|---|
| arXiv 2512.22621 §5.1/§5.7 | pop corpus of 1,213 songs incl. Billboard, 60/20/20; fixed β HMM; transitions per song 167 → 102; accuracy/root/third/seventh unchanged | T1 |
| Phan et al., arXiv 2602.19778 | 600-song mix incl. Billboard, 120-song test; original-weight BTC teacher Tetrads 64.25, Seg 80.43, no HMM; overlap with BTC training data unknown | T1 |
| Korzeniowski & Widmer, arXiv 1702.00178 | Billboard IDs ≥ 1000, 171 test songs, 25-class majmin WCSR: 77.6 / 78.1 (majority voting) / 78.9 (HMM) | T1 |
| BTC (Kim and Park Table 2; original BTC Table 1) | 471 pop songs, five-fold: Tetrads 65.5; BTC is not trained on Billboard | LITERATURE_COMPARISON, T1 |
| TE-DS / pTE-DS (Kim and Park, ICASSP 2026) | same 471 songs: Tetrads 72.0 / 73.2 | LITERATURE_COMPARISON |

Recorded caveat ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md)): "These sources were read only partly by the protocol designer (see the handoff ledger); not re-read for this document." Recorded rule ([LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)): avoid a cross-paper "our improvement" table.

**References to collect (TODO, by hand; no citation is invented here).**

- TODO: BTC, ISMIR 2019 paper (full bibliographic entry).
- TODO: Kim and Park, ICASSP 2026 (TE-DS, arXiv 2604.24386).
- TODO: Phan et al., arXiv 2602.19778 (re-read before citing numbers; the 1,000+ h figure is recorded from discussion only).
- TODO: arXiv 2512.22621 (title and authors not recorded in the repository).
- TODO: Korzeniowski and Widmer, arXiv 1702.00178.
- TODO: Harmony Transformer (paper used for B21).
- TODO: McGill Billboard dataset paper; GuitarSet; Schubert Winterreise Dataset (SWD); Chordino/NNLS chroma.
- TODO: mir_eval (library: [mir_eval chord.py](https://github.com/mir-evaluation/mir_eval/blob/main/mir_eval/chord.py)); Harte chord syntax.
- TODO: general self-training / pseudo-labelling and knowledge-distillation references (none recorded in the repository).
- Optional context: Byambatsogt et al., Sensors 2020; Ishikawa and Nakashika, IEICE 2025 (both in [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)).

**To write by hand.** Short explanations of chroma, frame posteriors, Viterbi with a change penalty and pseudo-labelling; a paragraph on where this work sits (adaptation of Phan et al. stage 1 at small scale, plus a decoding control).

## Chapter 3. Data and evaluation protocol

**Purpose.** Describe corpora, splits, features and metrics, and present the pre-registration discipline as a methodological strength of the project.

**Key points: data.**

| Corpus | Splits used | Role and limit | Source |
|---|---|---|---|
| Billboard | representatives: `train_labeled` 367, dev (`validation`) 110, `test` 111 (131 test rows → 111 representatives), `train_hidden` 146 | Official annotations plus supplied Chordino/NNLS chroma; no admitted raw audio. `train_hidden` reserved for pseudo-labelling in P0; F never trained on it. Dev exposed repeatedly; test scored once by T1 and once by S2a | [splits/billboard-v1.csv](../../splits/billboard-v1.csv), [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [S2a](../student/S2A_INSTRUCTION.md), [AI_HANDOFF.md §7](../../AI_HANDOFF.md) |
| GuitarSet | players 00–03 (240) train, player 05 (60) dev; player 04 `test` (60) protected and not scored | Acoustic guitar, auxiliary domain; dev is F's checkpoint-selection set | [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md) |
| SWD | fold 0: 38 train recordings (19 compositions), 10 validation (5 compositions); no test role | Voice/piano; F's selection set | [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md) |

- Features: whole-record rollon-1 NNLS24 chroma (bass 12 + treble 12) ([AI_HANDOFF.md §4](../../AI_HANDOFF.md)). Chroma cannot reconstruct CQT detail ([AI_HANDOFF.md §7](../../AI_HANDOFF.md)).
- The supplied Billboard chroma validates recognition on supplied features, not the full audio-extraction path for new songs ([teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md)).

**Key points: metrics** ([STANDARD_EVALUATION.md](../evaluation/STANDARD_EVALUATION.md), [T1 §1 Metrics](../teachers/T1_FROZEN_TEACHER_BASELINE.md)).

| Metric | Definition as recorded |
|---|---|
| Primary | duration-weighted raw-reference Tetrads (`mir_eval.chord.tetrads`, mir_eval 0.8.2), pooled per corpus |
| Secondary | Root, MajMin, Triads, Sevenths |
| Boundaries | P/R/F1 at ±0.1/0.2/0.5 s; internal boundaries, endpoints excluded, identical holds merged, one-to-one matching |
| Segmentation | over-/under-segmentation, Seg = min(over, under) (mir_eval convention, Step 0 A4) |
| Other | changes per song; per-quality recall |
| Uncertainty | paired (cluster) recording bootstrap, 10,000 resamples; non-gating in Step 0 and S2a; the T1 G2 condition uses its CI lower bound |

**Key points: pre-registration discipline (suggested as its own section, 3.3).** Each item is recorded practice with evidence:

- Rules: hypothesis, anti-claim, controls, splits, metric, budget, selection and gate locked before code or results; no gate change after results; negative results kept (project rules, `.claude/agents/RULES.md`; working conventions in [AI_HANDOFF.md §8](../../AI_HANDOFF.md)).
- Locked protocols with content hashes: Step 0 note `c58f3314…5f32`; T1 note `abfddf12…1039` and committed config `10a5c1ce…`; S2a test note `8f9eb0d1…9f27` pinned in [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json). Each locked by PhatLavar ([Step 0](../baselines/STEP0_F_HMM_CONTROL.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)).
- One-shot test with a ledger: T1 [test-ledger.json](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) (111 `full.lab` members read, validity V before test); S2a [test-ledger.json](../../reports/student/s2a-pseudo-labels/test/test-ledger.json) (0 test files read before the ledger; a second run is refused with `TestAlreadyOpened`).
- Hidden labels never used: S2a feature-only path, `full.tar.xz` never opened for hidden or test songs ([S2a §1](../student/S2A_INSTRUCTION.md)); λ and σ from train only.
- Independent verification: Step 0 rescore within 5e-13; T1 rescore max |diff| 1.4e-13; S2a dev two receipts agree, CPU rescoring 1.4e-14; S2a test rescoring 6.4e-14 (receipts in Appendix A).
- Failed screens preserved: B20, B21, frozen-E selector, S1 (Chapter 4).
- Adaptation versus reproduction is stated for every experiment (Step 0, T1, S2a are adaptations).

**Tables/figures.** Table 3.1 (data, above); Table 3.2 (metrics, above); Table 3.3 "discipline → evidence file" (the list above as a table). Optional figure: timeline of protocol lock → run → verification per experiment, dates from [AI_HANDOFF.md §9](../../AI_HANDOFF.md) (proposed in this outline).

**Not allowed.** Calling Billboard dev results generalization (dev is exposed); calling GuitarSet/SWD dev rows held-out.

**To write by hand.** Why pre-registration matters for a small study with exposed dev data; a short explanation of the ledger and the "test once" rule for readers unfamiliar with it.

## Chapter 4. Teacher: from event teacher E to F + HMM

**Purpose.** Explain how the teacher was chosen: the event/boundary teacher E gave negative results; structured decoding of F replaced E's boundary role (Step 0); F + HMM was then validated once on held-out test (T1).

### 4.1 Teacher E history (closed, negative)

Key points, each from [AI_HANDOFF.md §6](../../AI_HANDOFF.md) and the linked documents (closed experiments; their code is at tag `legacy/pre-refactor-2026-12-11`, see [EXPERIMENTS.md](../EXPERIMENTS.md)):

| Study | Recorded finding | Document |
|---|---|---|
| B13 | Billboard dev Tetrads F 49.80, E 25.13 (three-corpus chroma reference; provisional) | [B13](../baselines/BILLBOARD_MIXTURE_INSTRUCTION.md) |
| B20 | TE-DS encoder warmup; Billboard +1.13 recognition with GuitarSet −1.08 and boundary F1 −3.59; screen failed | [B20](../baselines/E_ENCODER_WARMUP.md) |
| B21 | B / C Billboard Tetrads 48.25 / 44.96 versus frame control A 50.50; both fail the screen | [B21](../baselines/E_SEGMENTAL.md) |
| Frozen-E selector | mean useful-mass gain +0.488, below the fixed +1-point gate | [selector](../student/E_SELECTOR_QUALIFICATION.md) |
| S1 | Billboard Tetrads human/F/E/FE 46.606/46.752/46.343/46.567; FE screen failed | [S1](../student/S1_INSTRUCTION.md) |

Recorded limits on these negatives, quote them: "A failed B21 improvement screen does not prove it cannot teach a student" ([AI_HANDOFF.md §6](../../AI_HANDOFF.md)); the S1 result "does not disprove all two-teacher or soft KD" ([AI_HANDOFF.md](../../AI_HANDOFF.md), state of 9 December 2026).

### 4.2 Step 0: F + HMM control (dev, CPU, no training)

[Step 0](../baselines/STEP0_F_HMM_CONTROL.md), [result receipt](../../reports/baselines/step0-f-hmm-control/result-verification.json).

- Question (locked): does Viterbi decoding of frozen F, with a train-calibrated change penalty, give Billboard-dev segmentation at least as good as E13 and B21-B without losing Tetrads?
- Calibration on train only: λ_count = 3.0344 (33,981 changes vs 33,645 reference changes).
- Table 4.1: Billboard dev main table (A0, H1, H2, E13, B21B), copy from Step 0 §3.
- Gate: ΔT(H1 − A0) = +0.34; H1 vs E13 ΔB +47.46, ΔS +54.00; H1 vs B21B ΔB +12.45, ΔS +8.37; **REFUTED for both**.
- Locked outcome: drop E's boundary role; F + HMM segmentation becomes the default and a mandatory control; any E role must be identity-only, with new evidence.
- Allowed claim: "on Billboard dev, train-calibrated F + HMM matches or beats E13 and B21-B on segmentation without losing Tetrads." Not allowed: significance or generalization (one seed, exposed dev, no test set); any claim about E identity information.
- Note the recorded correction: 2512.22621 uses fixed β, count matching is this project's adaptation; results unchanged.
- Figure 4.1 (optional): D1 dev λ sweep (Tetrads and BF1@0.2 against λ), from the Step 0 §3 D1 table / [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json). Non-gating diagnostic.

### 4.3 T1: frozen-teacher baseline (held-out test, one shot)

[T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [result receipt](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json), [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv).

- Arms: A0 (F argmax), S1 (Gaussian smoothing count-matched on train, σ 4.30517578125), H1 (F + Viterbi, λ 3.0344).
- Table 4.2: Billboard test main table (A0 / S1 / H1): Tetrads 47.30 / 47.50 / 47.73; BF1@0.2 43.90 / 40.60 / 51.29; Seg 74.17 / 75.32 / 76.97; changes/song 192.80 / 96.78 / 96.64 (reference 107.62). Copy the full row set from T1 §3.
- Table 4.3: gate table: G1 ΔTet +0.42; G2 ΔBF1@0.2 +7.39 [paired 95% CI 5.82, 8.96], ΔSeg +2.81; G3 vs S1 ΔBF1@0.2 +10.69, ΔTet +0.23. **KEEP-HMM**.
- Interpretation allowed by the protocol (copy, do not extend): S1 and H1 have nearly the same number of changes on test, yet smoothing lowers BF1@0.2 below A0 (40.60 vs 43.90) while F + HMM raises it (51.29). "The H1 segmentation gain is therefore a matter of where boundaries are placed, not only of producing fewer changes."
- Allowed claim (receipt): "On the held-out Billboard test (111 representatives, one shot), train-calibrated F + HMM: KEEP-HMM; ΔBF1@0.2(H1 − A0) = +7.39 [95% paired cluster bootstrap 5.82, 8.96]; ΔTet(H1 − A0) = +0.42 [0.15, 0.71]; ΔBF1@0.2(H1 − S1) = +10.69; ΔTet(H1 − S1) = +0.23."
- Not allowed: significance beyond the CI; GuitarSet/SWD generalization; ranking against published systems; an "optimal λ" from the test curve; E on test; any claim beyond one frozen F and one seed.
- Figure 4.2: λ trade-off curve from [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv), λ_count marked; test points report-only (D6); λ-curve points NOT independently verified.
- Figure 4.3: pre-registered timelines (reference, A0, S1, H1) for test songs [0010](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/0010/reference.lab) (first test ID) and [1182](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/1182/reference.lab) (median per-song ΔTet, +0.17).
- GuitarSet/SWD rows may appear only as "selection-exposed dev, report only, NOT independently verified".

**To write by hand.** The narrative of why E was tried and dropped (short and factual); draw Figures 4.2 and 4.3 (no plotting code exists for them yet; a plotting script would be a separate task).

## Chapter 5. Feasibility experiment S2a: pseudo-labels from frozen F + HMM

**Purpose.** Present the small feasibility experiment: design, dev result, one-shot test result, and the claims that survive.

### 5.1 Design (locked by PhatLavar on 2026-12-11)

[S2a §1](../student/S2A_INSTRUCTION.md), [config](../../configs/student/s2a-pseudo-labels.json).

- Kind: adaptation of Phan et al. stage 1 (single-stage joint training, HMM-structured targets), not a reproduction.
- Anti-claim to rule out: the gain may come only from extra in-domain features or self-training, a generic reduction of the change rate, or output smoothing that an HMM at inference already gives.
- Table 5.1 arms: a (human only), b (F argmax), c (Gaussian-smoothed F, σ matched to d's change count without labels), d (F + Viterbi, λ 3.0344, treatment); a+HMM and d+HMM (inference-time controls). Arm e dropped at lock.
- Training: identical human stream in all arms; 8 pseudo windows of 108 frames per update; L = (1−α)L_h + αL_p, α = 0.3; hard 170-class CE, no confidence filtering; 2,000 updates per run; 12 runs; seeds 20261119/20/21; selection = earliest strict maximum Billboard dev Tetrads every 100 updates; Kaggle Tesla T4.
- Table 5.2 gate (copy from S2a §1): PASS needs d − a ≥ +0.5, d − b ≥ +0.3, d − c ≥ +0.3, d ≥ a+HMM + 0.3, each in ≥ 2 of 3 seeds, plus guards; PARTIAL = max(b, c) − a ≥ +0.5 but d fails a d-versus-b/c condition; FAIL otherwise; test scored once only after PASS or PARTIAL.
- Selected assumptions to state (S2a assumption ledger): A1 hard labels (soft deferred), A2 no confidence selection, A3 joint training with Phan's α, A7 2,000 updates (convergence unproven), A8 margins a priori.

### 5.2 Dev result: PARTIAL (exposed Billboard dev, 110, 3 seeds)

[S2a §6](../student/S2A_INSTRUCTION.md#6-returned-results), [result-verification.json](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent-verification.json](../../reports/student/s2a-pseudo-labels/independent-verification.json).

- Table 5.3: dev Tetrads per seed and means over 3 seeds (Root/MajMin/Triads/Tetrads/BF1): a 46.36, b 48.40, c 47.93, d 48.18, a+HMM 46.58, d+HMM 48.50 (d+HMM a report-only control row).
- Table 5.4: gate contrasts: d − a +1.82 (3/3), d − (a+HMM) +1.60 (3/3) hold; d − b −0.22 (0/3), d − c +0.25 (0/3) fail; b − a +2.04, c − a +1.58. Guards pass (BF1 +2.46; GuitarSet drop −0.11; SWD drop −0.76). S1 replication flag not raised (0.005). Verdict **PARTIAL**; both receipts agree.
- Allowed claim: "pseudo-labels from frozen F improve the student on exposed Billboard dev by about 1.6–2.0 Tetrads points, stable over 3 seeds." Not allowed: that the Viterbi/segment structure causes the gain; anything beyond exposed dev.

### 5.3 One-shot test: CONFIRMED (held-out Billboard test, 111, 3 seeds)

[S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026), [result-verification.json](../../reports/student/s2a-pseudo-labels/test/result-verification.json), [main-table.csv](../../reports/student/s2a-pseudo-labels/test/analysis/main-table.csv), [summary.json](../../reports/student/s2a-pseudo-labels/test/analysis/summary.json).

- Locked reading rule (PhatLavar, 2026-12-12, D1–D6): primary contrast b − a; CONFIRMED needs mean ≥ +0.3 and ≥ 2 of 3 seeds ≥ +0.3; secondary contrasts descriptive; d+HMM, BF1, Seg, Sevenths report-only; bootstrap non-gating.
- Table 5.5: test means over 3 seeds (Root, MajMin, Triads, Tetrads, Sevenths, BF1@0.2, Seg, changes/song); Tetrads a 44.95, b 46.58, c 46.07, d 46.27, a+HMM 45.19, d+HMM 46.48.
- Table 5.6: contrasts: **b − a +1.63** (+1.95 / +1.53 / +1.40, 3/3) → **CONFIRMED**; c − a +1.12, d − a +1.32, d − (a+HMM) +1.08 replicate (3/3 each); d − b −0.31 (0/3) and d − c +0.20 (0/3) do not reach the margin.
- Table 5.7: per-seed paired bootstrap 95% CIs (non-gating): b − a [1.40, 2.54], [0.82, 2.30], [0.81, 1.97]; d − b [−0.44, −0.23], [−0.37, −0.16], [−0.42, −0.25].
- Table 5.8: dev versus test mean ΔTetrads (numbers only, copy from S2a §7): b − a +2.04 → +1.63, etc.
- Allowed claims (as stated by the verifier): frozen-F pseudo-labels improve the student on held-out Billboard test (111 recordings, one shot, 3 seeds): b − a +1.63 mean, 3/3 seeds ≥ +0.3, per-seed CIs above 0; c − a, d − a, d − (a+HMM) replicate (descriptive); d − b and d − c do not reach +0.3, so the segment-structure claim stays rejected.
- Figure 5.1 (optional, proposed in this outline): paired dot plot of per-seed Tetrads for a/b/c/d on dev and test, from the per-seed tables in S2a §6–7.

**To write by hand.** Why arms c and a+HMM matter (they are the explain-away controls); a plain-language reading of PARTIAL then CONFIRMED (the primary test contrast is b − a because the dev result was PARTIAL).

## Chapter 6. Discussion

**Purpose.** State what is and is not supported, and the limitations, without new interpretation.

**Supported (allowed claims, verbatim in the linked documents).**

- Step 0: F + HMM matches or beats E13 and B21-B on Billboard-dev segmentation without losing Tetrads ([Step 0](../baselines/STEP0_F_HMM_CONTROL.md)).
- T1: KEEP-HMM on held-out Billboard test with the numbers quoted in 4.3 ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md)).
- S2a dev: pseudo-labels help by about 1.6–2.0 Tetrads on exposed dev, 3 seeds ([S2a §6](../student/S2A_INSTRUCTION.md#6-returned-results)).
- S2a test: frozen-F pseudo-labels improve the student on held-out Billboard test, b − a +1.63, CONFIRMED ([S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)).

**Not supported (not-allowed claims, verbatim in the linked documents).**

- Any segment-structure benefit of the pseudo-labels (d over b/c); rejected on dev and test. On test d − b is negative (mean −0.31, CIs below 0), reported factually only.
- Generalization beyond Billboard test (other corpora, other frontends, deployment).
- Any claim from d+HMM, boundary F1, Seg or Sevenths in S2a beyond report-only rows.
- Significance beyond the locked one-shot, 3-seed reading (S2a) or beyond the CI (T1).
- Ranking against published systems; an "optimal λ" from the T1 test curve.
- Any S2b decision (PhatLavar decides).
- That two-teacher KD or E identity information helps (not shown; S1 failed, Step 0 makes no claim on E identity).

**Limitations (each recorded).**

- Single corpus for gated claims: T1 and S2a gates are on Billboard only; GuitarSet/SWD rows are selection-exposed dev ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [S2a §6](../student/S2A_INSTRUCTION.md#6-returned-results)).
- Dev exposure: Billboard dev has been inspected repeatedly; S2a selects checkpoints on it; Step 0 is one seed on exposed dev.
- Billboard inputs are supplied chroma, not raw audio; no validated audio pipeline for new songs ([AI_HANDOFF.md §7](../../AI_HANDOFF.md)).
- Scale: the `train_hidden` pool is "about 0.7% of Phan et al.'s scale" ([S2a §1 Outcomes](../student/S2A_INSTRUCTION.md)); the segment-structure claim is rejected "at this scale".
- CPU rescoring versus CUDA training: S2a was trained on a Kaggle T4; verifiers rescored on CPU within tolerance; no bitwise CUDA reproduction or GPU training replay.
- Design limits: hard labels only, no confidence filtering, single-stage training (A1–A3); 2,000 updates with convergence unproven (A7).
- One frozen F, one seed for the teacher (T1).
- NOT verified (collect in a table, one row per receipt): Step 0 ([§3 NOT verified](../baselines/STEP0_F_HMM_CONTROL.md)); T1 ([NOT verified](../teachers/T1_FROZEN_TEACHER_BASELINE.md)); S2a dev ([§6 NOT verified](../student/S2A_INSTRUCTION.md#6-returned-results)); S2a test ([§7 NOT verified](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)).
- Student versus teacher gap: both are recorded on the same 111 Billboard test representatives: teacher F A0 47.30 and H1 47.73 Tetrads ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md)); students a 44.95 and b 46.58 (mean of 3 seeds) ([S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)). **NOT verified as a comparison:** no document analyses this gap, and the two runs are separate protocols (one teacher seed versus a 3-seed mean). Present the numbers side by side only, or verify scorer equivalence first.

**To write by hand.** One paragraph per limitation on what it means for the thesis; keep the not-allowed list visible to the reader (for example as a boxed table).

## Chapter 7. Plans for the graduation thesis (PLANS, not results)

**Purpose.** List the next steps. **Everything in this chapter is a plan, not a result.** S2b is not authorized; starting it is PhatLavar's decision, and each item needs its own locked protocol (and, for data, download approval) before any work.

| Plan item | Where it is already recorded | Status |
|---|---|---|
| S2b: scale up pseudo-labelling with large CC-licensed unlabeled audio, same arms | [S2a §1](../student/S2A_INSTRUCTION.md) (decision 1: not authorized, needs separate download approval; Outcomes: "Propose S2b (CC audio scale-up, same arms)"); CC-licensed source preparation in the [Step 0](../baselines/STEP0_F_HMM_CONTROL.md) proposed direction; NC-license question deferred (decision 8); sketched 2026-12-13 in [S2B_SKETCH.md](../student/S2B_SKETCH.md) (see 7.1); D1 decided by PhatLavar 2026-12-13: S2b belongs to the graduation thesis (not run for this report); D2–D10 open | sketched; deferred to the graduation thesis (D1), not authorized |
| Soft labels / forward-backward targets | [S2a §1](../student/S2A_INSTRUCTION.md): A1 "Soft labels deferred"; Outcomes "soft or forward-backward targets"; "segment-averaged soft KD" deferred. The S2b sketch keeps them out of S2b and defers them, with a re-test of segment structure (arm d), to a later S2c ([S2B_SKETCH.md §4](../student/S2B_SKETCH.md#4-arms-and-controls-reduced-set)) | deferred (to S2c per the S2b sketch) |
| Segment-level (region) filtering and confidence | [S2a §1](../student/S2A_INSTRUCTION.md): "Region filtering … deferred to a later round"; A2 no confidence selection (Phan's stage-2 selective-KD rule not used) | deferred |
| Two-stage training (Phan-style) | [S2a §1](../student/S2A_INSTRUCTION.md): two-stage training deferred; A3 | deferred |
| H3: train-estimated transition matrix for the teacher HMM | [T1 D2](../teachers/T1_FROZEN_TEACHER_BASELINE.md): "deferred to the graduation thesis" | deferred |
| CRF / semi-CRF decoding or training | Not recorded as a plan. Context only: T1 A6 notes 2512.22621 reports that a learned CRF overfits | proposed in this outline |
| GuitarSet player 04 test as a second held-out set | [T1 D4](../teachers/T1_FROZEN_TEACHER_BASELINE.md): protected for the thesis, not scored | deferred (protected) |
| Any E role | [Step 0](../baselines/STEP0_F_HMM_CONTROL.md) locked outcome: identity-only, with new evidence | open; needs new evidence |
| Deployment in the practice system (audio → chord timeline for play-along) | Application goal in [AI_HANDOFF.md §2](../../AI_HANDOFF.md); no deployment plan recorded; live/causal latency not established ([teacher report](../baselines/teacher-review/TEACHER_F_E_REPORT.md)) | proposed in this outline |
| More corpora / seeds for generalization claims | Not recorded as a plan | proposed in this outline |

### 7.1 S2b sketch (2026-12-13; SKETCH, not locked; S2b not authorized)

Source: [S2B_SKETCH.md](../student/S2B_SKETCH.md) ([Vietnamese](../student/S2B_SKETCH-VIE.md)), recorded at PhatLavar's request. No download, training or lock was performed. The sketch is not one of the locked protocol notes that the T1/S2a/S2a-test configs record at the same handoff path. Everything below is a plan; numbers marked as estimates or NOT verified keep that label in the report.

**Decision D1 (PhatLavar, 2026-12-13).** S2b belongs to the graduation thesis; it is not run for this report and is still not authorized to start. D2–D10 remain open.

- **Questions.** Q1 (domain): does the S2a b − a gain survive with a CC-licensed web-audio pool instead of Billboard, and how does CC compare with Billboard at equal size? Q2 (scale): at a fixed training budget, does the gain change as the CC pool grows over 16×? Q3 (secondary): if Q2 is flat, is compute the limit?
- **Design in brief.** Same human stream, student, α, windows, seeds and selection as S2a; only the pseudo pool changes. Arms: a (fresh human-only control), bB_s (Billboard anchor, s = 4.5 h), CC ladder bC 4.5 / 18 / 72 h, optional long pair (a-long, bC_16s-long, 8,000 updates) only if Q2 is flat. Arms c and d dropped; soft/forward-backward targets deferred to S2c. Budget fact: 2,000 updates draw about 44.6 h of pseudo audio per run versus a ~9 h S2a pool, so at fixed budget a larger pool tests diversity, not more training. Licence recommendation: CC BY, BY-SA and CC0 only, with a per-track attribution manifest (not legal advice; the ~690 h available figure is from a third-party card, NOT verified).
- **Evaluation set proposal.** New split `billboard-v2`: the 146 `train_hidden` songs → 73 pseudo pool (H-pool) + 73 fresh H-test, locked by PhatLavar before any label read. Caveats recorded: wider CIs than 111 songs; S2a students saw H-test features, so S2a checkpoints must never be scored on it. Billboard test is not rescored (not even report-only); GuitarSet player 04 stays protected. Gate draft with margins inherited from S2a (+0.5 screen, +0.3 confirmation, 2/3 seeds) and a stopping rule (no extension, sweep or extra rung; H-test opened once).
- **Compute (estimates).** CPU pilot P0 on about 50 tracks with stop conditions; main matrix 15 runs ≈ 6 GPU-h (cap 8) from the S2a per-run estimate; optional long pair ≈ 9 GPU-h; about 8 GB audio. NNLS throughput and Kaggle quota NOT measured/verified.
- **Blockers.** No CC audio or FMA metadata locally; fma_full subset access unverified; Jamendo API terms unread; NNLS extraction Linux only; download approval, official FMA licence × genre counts, the locked `billboard-v2` split and a reported P0 are required before a real lock.
- **Decisions pending (PhatLavar).** D1 decided 2026-12-13 (S2b deferred to the graduation thesis, still not authorized); D2 confirmatory set; D3 licence policy; D4 source and access; D5 ladder; D6 budget arms; D7 drop c/d; D8 seeds; D9 no reuse of S2a checkpoints; D10 download cap and location. Recommendations are in [S2B_SKETCH.md §9](../student/S2B_SKETCH.md#9-decisions-pending-for-phatlavar-d1d10).
- **Costs and prerequisites (PhatLavar, 2026-12-13).** Download approval (~8 GB audio, estimate) and licence policy; Linux-only NNLS extraction to solve; CPU pilot then lock; ~6 Kaggle GPU-h (estimate); then verification and documentation. See [S2B_SKETCH.md §13](../student/S2B_SKETCH.md#13-costs-and-prerequisites-before-s2b-can-run).

**To write by hand.** Priorities and a rough timeline (PhatLavar's decision); for each item, the hypothesis it would test, written as a question, not as an expected result.

## Appendix A. Reproducibility

- Registry of every experiment, tag and revision: [EXPERIMENTS.md](../EXPERIMENTS.md). Layout and how to reproduce a retired experiment from its tag: [PROJECT_STRUCTURE.md](../architecture/PROJECT_STRUCTURE.md). Notebook pinning: [notebooks/README.md](../../notebooks/README.md).
- Tags: `legacy/pre-refactor-2026-12-11` (`8764dd1`; closed experiments incl. B13, B21, S1), `exp/step0-f-hmm-control-v1` (`bcf1504`), `exp/s2a-pseudo-labels-v1` (`3208916`; the S2a notebook pins it).

| Experiment | Config | Receipts | Commits |
|---|---|---|---|
| Step 0 | [step0-f-hmm-control.json](../../configs/baselines/step0-f-hmm-control.json) | [setup](../../reports/baselines/step0-f-hmm-control/setup-verification.json), [result](../../reports/baselines/step0-f-hmm-control/result-verification.json) | `e1a18c8`; re-run and re-verified `bcf1504` (run revision `9b62336`) |
| T1 | [t01-frozen-teacher-baseline.json](../../configs/teachers/t01-frozen-teacher-baseline.json) | [setup](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json), [result](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json), [ledger](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) | implementation `4e78cb2`, run outputs `8e7bf61`, verification `6c17fda` |
| S2a (dev) | [s2a-pseudo-labels.json](../../configs/student/s2a-pseudo-labels.json) | [setup](../../reports/student/s2a-pseudo-labels/setup-verification.json), [result](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent](../../reports/student/s2a-pseudo-labels/independent-verification.json) | implementation `e6a16d3` / `70622bd`, run revision `3208916`, verifier `5887ca5`, verification `e2c34cb`, independent `4e9413d` |
| S2a (test) | [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json) | [setup](../../reports/student/s2a-pseudo-labels/test/setup-verification.json), [result](../../reports/student/s2a-pseudo-labels/test/result-verification.json), [ledger](../../reports/student/s2a-pseudo-labels/test/test-ledger.json) | implementation `aaaa6ea`, run outputs `6647e0d`, verification `66740e7` |

- Returned S2a ZIPs (local `runs/imports/`, not in Git): results `178d8258…5a85`, checkpoints `fa58b36b…389e` ([S2a §6](../student/S2A_INSTRUCTION.md#6-returned-results)).
- Environment recorded for CPU runs: torch 2.15.0+cpu, numpy 2.5.5, mir_eval 0.8.2 ([T1 §2](../teachers/T1_FROZEN_TEACHER_BASELINE.md)). S2a training: Kaggle Tesla T4.
- Live commands: [EXPERIMENTS.md, Live commands](../EXPERIMENTS.md). T1 and the S2a test scoring refuse a second run.

## Appendix B. Claim → source file → commit

| Claim (short form; quote the full text from the source) | Source file | Commit |
|---|---|---|
| Student 401,578 vs F 3,021,482 active parameters; parameter reduction only | [S1](../student/S1_INSTRUCTION.md) | S1 run revision `421d83d` (registry) |
| E failures: B13 E 25.13, B20 fail, B21 B/C fail, selector +0.488 < +1, S1 FE fail | [AI_HANDOFF.md §6](../../AI_HANDOFF.md) and linked docs | B13 `d46707d`, B21 `ae0c8db`, S1 `421d83d` (registry); B20 and selector: not in the registry |
| Step 0: REFUTED for E13 and B21-B; F + HMM matches or beats both on dev segmentation without losing Tetrads | [Step 0](../baselines/STEP0_F_HMM_CONTROL.md), [receipt](../../reports/baselines/step0-f-hmm-control/result-verification.json) | `e1a18c8`, `bcf1504` |
| T1: KEEP-HMM; ΔBF1@0.2 +7.39 [5.82, 8.96]; ΔTet +0.42 [0.15, 0.71]; vs S1 ΔBF1 +10.69, ΔTet +0.23 | [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md), [receipt](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json) | `6c17fda` |
| T1: gain is boundary placement, not only fewer changes (protocol-allowed interpretation) | [T1 §3](../teachers/T1_FROZEN_TEACHER_BASELINE.md) | `6c17fda` |
| S2a dev: PARTIAL; pseudo-labels +1.6–2.0 Tetrads on exposed dev, 3 seeds | [S2a §6](../student/S2A_INSTRUCTION.md#6-returned-results), [receipt](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent](../../reports/student/s2a-pseudo-labels/independent-verification.json) | `e2c34cb`, `4e9413d` |
| S2a test: CONFIRMED, b − a +1.63 (3/3, CIs above 0) | [S2a §7](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026), [receipt](../../reports/student/s2a-pseudo-labels/test/result-verification.json) | `66740e7` |
| Segment-structure claim rejected on dev and test | [S2a §6–7](../student/S2A_INSTRUCTION.md#6-returned-results) | `e2c34cb`, `66740e7` |
| Count matching of λ is this project's adaptation (2512.22621 uses fixed β = 0.15) | [Step 0 correction](../baselines/STEP0_F_HMM_CONTROL.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md) | recorded with T1 (`4e78cb2`–`6c17fda`) |

The document-record commits (docs updated after each verification) are listed in [AI_HANDOFF.md §9](../../AI_HANDOFF.md); the S2a test record is `34503b3`.
