# Step 0: F + HMM decoding control (`step0-f-hmm-control-v1`)

[Vietnamese](STEP0_F_HMM_CONTROL-VIE.md)

**Status: implemented, locally checked, run on CPU, verified (2026-12-11).** Zero-training CPU analysis; no Kaggle step. Verdict under the locked gate: **REFUTED for E13 and REFUTED for B21-B.** One seed on exposed Billboard development: a screen, not significance or generalization.

This is an adaptation, not a reproduction of any paper's decoder.

| Item | Path |
|---|---|
| Config | [configs/baselines/step0-f-hmm-control.json](../../configs/baselines/step0-f-hmm-control.json) |
| Viterbi, calibration, gate | [src/acr/evaluation/hmm.py](../../src/acr/decoding/hmm.py) |
| Orchestration | [tools/analyze_f_hmm_control.py](../../src/acr/experiments/step0/run.py) |
| Tests | [tests/test_f_hmm_control.py](../../tests/test_f_hmm_control.py) |
| Setup receipt | [setup-verification.json](../../reports/baselines/step0-f-hmm-control/setup-verification.json) |
| Result receipt | [result-verification.json](../../reports/baselines/step0-f-hmm-control/result-verification.json) |
| Analysis outputs | [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json), [recordings.csv](../../reports/baselines/step0-f-hmm-control/analysis/recordings.csv), [run.json](../../reports/baselines/step0-f-hmm-control/analysis/run.json) |

The locked protocol was drafted in a temporary, gitignored handoff note (sha256 `c58f3314…5f32`, recorded in the result receipt). The section below is its durable transcription. It was not edited after results.

## 1. Locked protocol (locked by PhatLavar on 2026-12-11)

Human decisions at lock: margins 1.0 / 0.5 / 2.0 percentage points approved as written; diagnostic D2 (F + HMM tuned to each E's predicted change count on dev, no dev labels) kept and approved. No other changes.

**Question.** Does Viterbi decoding of the frozen B13 +Billboard F, with a fixed self-transition penalty, give Billboard-dev segmentation at least as good as E13 and B21-B without losing Tetrads? If it does, E's claimed "boundaries/regions" contribution is already available from structured decoding of F.

**Anti-claim to rule out.** "E adds segmentation information," when E's apparent coherence only reflects a lower change rate that F + HMM can match.

**Prior evidence at lock (different evaluators).** F argmax boundary F1 ±0.2 s 43.60 vs E13 4.66 ([B13 audit](BILLBOARD_MIXTURE_INSTRUCTION.md)) and vs B21-B 39.67 ([B21](E_SEGMENTAL.md)). E13 over/under-segmentation 94.67/24.52; F 76.03/84.66. B21-B over/under scores were not located before Step 0. Step 0 re-scores all arms with one evaluator.

### Arms

| ID | System | Penalty | Role |
|---|---|---|---|
| A0 | F argmax, CPU replay | none | baseline; replay check |
| H1 | F + Viterbi, score Σlog softmax − λ·[y_t≠y_{t−1}], 170 BTC states, uniform start | λ_count, train-calibrated | **primary, gated** |
| H2 | same | λ_stat = log(p/((1−p)/169)); p = Billboard-train reference self-transition rate on the F grid | secondary sensitivity |
| E13 | B13 TE-DS/SPLIT selected operational dev timelines | n/a | comparator |
| B21B | B21 span-flat selected operational own-boundary dev timelines | n/a | comparator |
| D1 | F + HMM dev λ sweep, same grid | diagnostic only | Pareto frontier, non-gating |
| D2 | F + HMM with λ matched to each E's **predicted** dev change count (no labels) | diagnostic, human-approved | explain-away control |

### Data, metrics, budget

| Item | Value |
|---|---|
| Eval | 110 Billboard dev representatives (`splits/billboard-v1.csv`), raw references, exposed dev |
| Calibration | 367 Billboard train representatives only; dev labels only score results |
| Primary | duration-weighted raw-reference Tetrads |
| Secondary | Root/MajMin/Triads; boundary P/R/F1 at ±0.2 s (also ±0.1/0.5); over-/under-segmentation, Seg = min(over, under); changes per song; per-quality recall |
| Evaluator | B13 audit code (`tools/analyze_billboard_teachers.py`) for all arms: one-to-one `match_events`, endpoints excluded, identical holds merged |
| Uncertainty | paired recording bootstrap, 10,000 resamples, seed 20261119; non-gating |
| Budget | CPU only, no training, ≤4 CPU-hours; λ grid {0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}, then ≤12 bisection steps |

### Selection

λ_count is the smallest λ for which pooled internal F + HMM changes on train come within ±1% of the train reference changes (following 2512.22621 §5.1, which matched transition counts)\*. No dev-based choice.

> \*Correction (2026-12-11, recorded during T1 documentation): the parenthetical above is wrong about the source. arXiv 2512.22621 §5.1 uses a **fixed** self-transition probability (β = 0.15), which gives about 102 changes per song in that paper; it does not match transition counts. Choosing λ by matching train change counts is this project's adaptation. The locked selection rule, its execution and all Step 0 results are unchanged. See [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md).

### Gate (H1 vs each E_k separately; percentage points)

ΔT = Tet(H1) − Tet(A0); ΔB = BF1(H1) − BF1(E_k); ΔS = Seg(H1) − Seg(E_k). E_k has a **coherence advantage** if over(E_k) − over(H1) > 2.0 **and** under(E_k) ≥ under(H1) − 2.0.

| Check | Rule |
|---|---|
| Replay validity | A0 frame-label agreement with the recorded B13 F export ≥ 99.9% of duration and Tetrads within 0.05; otherwise STOP |
| REFUTED for E_k | ΔT ≥ −0.5 and ΔB ≥ −1.0 and ΔS ≥ −1.0 and no coherence advantage |
| NOT REFUTED | ΔT ≥ −0.5 and any other condition fails |
| INVALID | ΔT < −0.5: report H2; no dev retuning |

### Outcomes

| Result | Next |
|---|---|
| Refuted for both | Drop E's boundary role. The pseudo-label design uses F + HMM segmentation as its default and as a mandatory control. Any E role must be identity-only, with new evidence. |
| Refuted for one | Only the surviving E_k remains a segmentation candidate. |
| Not refuted, and D2 also does not match E_k | Design a student pseudo-label protocol comparing E_k-segmented vs F + HMM-segmented pseudo-labels. |
| Not refuted, but D2 matches E_k | Operating-point difference only; human decides. |
| Invalid | Human decides; no automatic sweep. |

### Assumption ledger

| ID | Choice | Meaning |
|---|---|---|
| A1 | Posterior-as-emission, uniform off-diagonal | 2512.22621 §5.1 HMM; no class-prior division |
| A2 | λ_count from in-sample train | F saw train songs, so λ_count is likely too small for dev; biases against H1, making a pass conservative |
| A3 | Margins 1.0/0.5/2.0 pp | set before any Step 0 output |
| A4 | Seg = min(over, under) | mir_eval convention; blocks a degenerate low-change E |
| A5 | E outputs reused, not re-inferred | recorded selected operational exports |
| A6 | Billboard only | one seed, exposed dev; a screen, not significance |

## 2. Implementation and local checks

Human decisions after implementation (2026-12-11): accept the local Billboard cache by **content equivalence** instead of byte SHA-256, and accept the four implementer interpretations below.

- Cache: the protocol listed `data/processed/whole-record-nnls1/` as absent; it already existed locally. All 477 NPZ files differ in byte SHA-256 from the B13 cache metadata (local numpy 2.5.5 vs B13 Kaggle numpy 2.1.3). Identity, sources, splits and roles match; JSON artifacts match after LF conversion; dev `times` and frame labels equal the recorded F export for 110/110 recordings. The strict smoke (`--smoke 2 2`) stopped at this gate by design; the full run used `--accept-content-equivalent-cache`.
- Interpretations: "Tetrads within 0.05" means 0.05 percentage points; train change counts are on the F frame grid; D2 counts are merged-timeline internal boundaries; `d2_matches` uses the H1 refutation conditions without ΔT.
- Tests: 43 passed, 0 failed (18 new known-answer tests in `tests/test_f_hmm_control.py` plus six existing related test files). Command and list in the [setup receipt](../../reports/baselines/step0-f-hmm-control/setup-verification.json).

## 3. Verified results (2026-12-11)

Source: [result receipt](../../reports/baselines/step0-f-hmm-control/result-verification.json); numbers from [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json). An independent rescore (raw `full.lab` references, own Viterbi, mir_eval) matched summary.json within 5e-13 points for all six arms (re-verification after the lock re-attribution: within 1e-13), including Root/MajMin/Triads and boundary F1 at 0.1/0.5 s.

**Integrity.** Current run (after the lock re-attribution): HEAD and run.json revision `9b62336`; config sha256 `eb478649…` equals `plan_sha256` in run.json (first run: HEAD `e623835`, config `7d04fbd4…`); LF code hashes of 7 files equal run.json. Cohort 110 dev + 367 train_labeled representatives; no train_hidden or test songs. Upstream B13/B21 result and checkpoint ZIPs equal their prior verification hashes. CPU run 1471.7 s (first run 490.1 s; limit 4 CPU-hours), exit 0, no training, no oracle inputs at inference.

**Lock re-attribution (2026-12-11).** At PhatLavar's request, `locked.by` in the config changed from "human" to "PhatLavar" (commit `bcf1504`); no protocol content changed. The analysis was re-run and independently re-verified. summary.json and recordings.csv are byte-identical to the first run; run.json differs only in revision (`e623835` → `9b62336`), plan_sha256 (`7d04fbd4…` → `eb478649…`) and wall-clock timings. All scores and gate verdicts below are unchanged. The first run's outputs and receipt are archived under `runs/step0-f-hmm-control/superseded-v1-by-human/` (not in Git).

**Replay.** Frame agreement 1.0; |ΔTetrads| = 2.8e-14 points. PASS.

**Calibration (train only).** Train reference changes 33,645. λ_count = 3.0344 (33,981 changes, within +1%; 66,938 at λ = 0; 34,089 at λ = 3.0; 12 bisection steps). λ_stat = 8.3216 (p = 0.96052).

### Billboard dev, 110 recordings (%)

| Arm | Root | MajMin | Triads | **Tetrads** | BF1 ±0.1 | BF1 ±0.2 | BF1 ±0.5 | Over | Under | Seg | Changes/song |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 70.67 | 69.86 | 63.26 | **49.80** | 27.93 | 43.60 | 58.08 | 76.03 | 84.66 | 76.03 | 176.09 |
| H1 (λ 3.034) | 71.04 | 70.43 | 63.78 | **50.14** | 31.42 | 52.12 | 71.54 | 85.21 | 78.52 | 78.52 | 93.52 |
| H2 (λ 8.322) | 70.00 | 69.57 | 63.00 | **49.60** | 30.32 | 49.87 | 68.71 | 89.51 | 71.57 | 71.57 | 69.78 |
| E13 | 37.52 | 34.03 | 30.81 | **25.13** | 2.23 | 4.66 | 10.39 | 94.67 | 24.52 | 24.52 | 13.18 |
| B21B | 68.30 | 65.53 | 59.34 | **48.25** | 23.85 | 39.67 | 57.47 | 70.15 | 83.95 | 70.15 | 174.65 |

Boundary P/R at ±0.2 s: A0 34.32/59.77, H1 54.23/50.16, H2 61.06/42.14, E13 20.21/2.63, B21B 31.31/54.09.

### Gate

ΔT(H1 − A0) = +0.34 (threshold ≥ −0.5): PASS.

| Comparison | ΔB (≥ −1.0) | ΔS (≥ −1.0) | Coherence advantage | Verdict |
|---|---|---|---|---|
| H1 vs E13 | +47.46 | +54.00 | none: over(E13) − over(H1) = 9.46 > 2.0, but under(E13) 24.52 < 76.52 | **REFUTED** |
| H1 vs B21B | +12.45 | +8.37 | none: over(B21B) − over(H1) = −15.06 | **REFUTED** |

Overall: **refuted for both.** Locked outcome row: drop E's boundary role; the pseudo-label design uses F + HMM segmentation as its default and as a mandatory control; any E role must be identity-only, with new evidence.

H2 (report only): ΔT = −0.20; REFUTED for both E13 and B21B.

### Diagnostics (non-gating)

- **D2.** E13 target 1,450 predicted boundaries was unreached on the grid (minimum 3,679 at λ = 32); no grid extension, as locked. B21B target 19,212 matched at λ = 0 (19,370, +0.82%), so D2-B21B is identical to A0; versus B21B: ΔB +3.94, ΔS +5.88, no coherence advantage, `d2_matches` true.
- **D1 dev λ sweep** (Tetrads / BF1 ±0.2 / Over / Under):

| λ | 0 | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tetrads | 49.80 | 49.95 | 50.02 | 50.12 | 50.14 | 50.05 | 49.96 | 49.66 | 48.76 | 47.75 | 45.65 | 43.80 |
| BF1 ±0.2 | 43.60 | 48.84 | 50.35 | 51.77 | 52.11 | 52.18 | 51.57 | 50.23 | 46.66 | 43.19 | 36.69 | 31.35 |
| Over | 76.03 | 79.51 | 81.06 | 83.64 | 85.19 | 86.42 | 88.13 | 89.32 | 90.84 | 91.98 | 93.96 | 94.84 |
| Under | 84.66 | 82.75 | 81.61 | 79.99 | 78.54 | 77.08 | 74.30 | 72.02 | 67.46 | 63.18 | 55.69 | 49.85 |

- **Bootstrap** (95% paired recording intervals from summary.json; non-gating; **not** independently recomputed): H1 − A0 Tetrads [+0.14, +0.55], BF1 [+6.95, +10.09]; H1 − E13 Tetrads [+22.65, +27.41], Seg [+50.97, +56.94]; H1 − B21B Tetrads [−0.75, +4.35], BF1 [+10.01, +14.83], Seg [+4.24, +12.72].

### Claims

- **Supported, within protocol scope:** on Billboard dev, train-calibrated F + HMM matches or beats E13 and B21-B on segmentation without losing Tetrads.
- **Not supported:** significance or generalization (one seed, exposed dev, no test set). No claim is made about E identity information.

### NOT verified

- Byte-level identity of local cache NPZ arrays with the B13 Kaggle cache (accepted by content equivalence under PhatLavar's flag; the independent rescore reused the same local cache; train `x` arrays are certified only by recipe/source hashes).
- GPU forward replay; only CPU torch 2.15.0 replay was done.
- Bootstrap intervals and per-quality recall were not independently recomputed.
- E13 and B21B selected-state pins beyond result-ZIP SHA-256 equality (checked by the analysis tool, not re-checked by the verifier).
- That the attribution-changed config is committed: it was uncommitted at re-verification (committed afterwards in `bcf1504`); identity is hash-only. At the first verification, config, code and protocol were untracked.
- Generalization: one seed, exposed dev, no test set.

## 4. Proposed next direction (awaiting human authorization)

**Proposed, not authorized.** Design S2: segment-consistent pseudo-labels on unlabeled songs with F + HMM as the segmenter, plus preparation of a CC-licensed unlabeled audio source. No S2 protocol, code, data download or training exists.

Context from the 2026-12-11 discussion: frame-versus-event complementarity must beat structured decoding of F; KD on fully labeled same songs carries no new information; the gains reported by Phan et al. (arXiv 2602.19778) come from roughly 1,000+ hours of unlabeled audio. The last statement is recorded from the discussion; the paper was not re-read for this document.
