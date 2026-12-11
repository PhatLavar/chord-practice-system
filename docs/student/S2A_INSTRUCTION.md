# S2a — Segment-structured pseudo-labels on Billboard train_hidden

**Current status (11 December 2026): implemented, locally checked, pending Kaggle.** The full S2a matrix has not been run. No S2a result exists yet. Next step: PhatLavar runs the released notebook on Kaggle (checkpoint H3).

[Vietnamese](S2A_INSTRUCTION-VIE.md). Run identity `s2a-segment-structured-pseudo-labels-v1`. Config [s2a-pseudo-labels.json](../../configs/student/s2a-pseudo-labels.json). Notebook [s02a_pseudo_labels.ipynb](../../notebooks/student/s02a_pseudo_labels.ipynb). Setup receipt [setup-verification.json](../../reports/student/s2a-pseudo-labels/setup-verification.json). Implementation commit `e6a16d3`; lock attribution changed to PhatLavar and bank pins regenerated in `70622bd` (base revision in the current receipt: `9b62336`).

Kind: **adaptation, not a reproduction.** Phan et al. (arXiv 2602.19778) stage-1 hard pseudo-labels are adapted to single-stage joint training with HMM-structured (F + Viterbi) targets. Report terminology: **segment-structured pseudo-labeling / self-training**, not two-teacher KD. The teacher is frozen B13 F plus HMM decoding (one teacher plus structured decoding).

Prior evidence: S1 KD on the same labeled songs gave no gain ([S1](S1_INSTRUCTION.md)). Step 0 dropped E's boundary role and made F + HMM the mandatory segmenter ([Step 0](../baselines/STEP0_F_HMM_CONTROL.md)). Billboard `train_hidden` (146 representatives) was reserved for pseudo-labeling in P0; F never trained on it.

## 1. Locked protocol (locked by PhatLavar on 2026-12-11)

**Question.** When a compact student learns from frozen-F pseudo-labels on songs it has never seen, do labels made segment-consistent by F + HMM (Step 0 H1, λ = 3.0344) help more than F argmax labels or Gaussian-smoothed F labels with the same change rate? Is any gain more than a human-only student decoded with an HMM?

**Anti-claim to rule out.** "Segment-consistent pseudo-labels help." The gain may come only from (i) extra in-domain features or self-training, (ii) a generic reduction of the change rate, or (iii) output smoothing that an HMM applied at inference already gives.

### Arms

The human stream is identical in every arm: S1 student, S1 G/S/B 25/25/50 draws, batch 16, human complete-chord CE. Arms b–d add a pseudo stream: 8 non-overlapping 108-frame windows per update, with an RNG separate from the human stream (seed + 1). The windows are identical across b–d; only the labels differ. Loss L = (1−α)L_h + αL_p with α = 0.3, hard 170-class CE on the pseudo stream, no confidence filtering, pseudo X ignored and N kept.

| ID | Pseudo-labels | Role |
|---|---|---|
| a | none | human-only control; fresh replication of the S1 human arm (no reuse) |
| b | F frame argmax on `train_hidden` | adapted from Phan et al. |
| c | Gaussian-smoothed F posteriors (σ in frames), then argmax | smoothing control; σ chosen label-free so pooled `train_hidden` changes are within ±1% of d's changes |
| d | F + Viterbi, λ = 3.0344 (Step 0 H1, train-calibrated) | **treatment** |
| a+HMM, d+HMM | Viterbi on the selected student posteriors; each student's λ calibrated on Billboard train with the Step 0 rule | inference-smoothing explain-away (CPU, non-trained) |

Arm e (d-style labels on `train_labeled` songs) was **dropped** at lock.

### Data, metrics, budget, selection

| Item | Value |
|---|---|
| Unlabeled pool | 146 `train_hidden` representatives (`splits/billboard-v1.csv`). Feature-only path: never open `full.tar.xz` for hidden or test. Trim to the feature extent, not the annotation extent (A6) |
| Pseudo-label generation | CPU, local, frozen B13 F (S1 pins). One target bank of labels b/c/d with per-record hashes |
| Dev | GuitarSet 60, SWD 10, Billboard 110 (exposed) |
| Held-out | Billboard `test` 111, scored **exactly once**, only after a dev PASS or PARTIAL |
| Primary | Billboard raw-reference duration-weighted Tetrads, student argmax |
| Secondary | Root/MajMin/Triads; BF1 ±0.2 s (also ±0.1/0.5); over-/under-segmentation and Seg; changes per song; per-quality recall; G/S Tetrads; pseudo-label change rate and b/c/d agreement |
| Seeds | 20261119, 20261120, 20261121. One seed = screen only |
| Budget | 2,000 updates per run; 12 runs (a–d × 3 seeds). Estimate ~22 min per pseudo run on a T4, cap 45 min per run, ≤ 6 GPU-h total, no automatic extension |
| Selection | As in S1: earliest strict maximum of Billboard dev Tetrads, checked every 100 updates. Terminal output also reported |
| Uncertainty | Paired recording bootstrap, 10,000 resamples, non-gating |

### Gate (percentage points, fixed before any S2 output)

All Δ values are means of paired-seed differences in Billboard dev Tetrads.

| Check | Rule |
|---|---|
| Validity | F CPU replay on dev matches Step 0 A0 (Tetrads within 0.05 points). No hidden, dev or test labels in any target. a(seed 20261119) within ±0.5 of S1 human 46.606; if outside, **flag only** |
| PASS (segment claim) | Δ(d−a) ≥ +0.5, Δ(d−b) ≥ +0.3, Δ(d−c) ≥ +0.3, and Tet(d) ≥ Tet(a+HMM) + 0.3, each holding in ≥ 2 of 3 seeds. Guards: d BF1 ≥ a BF1 − 1.0; G/S drop ≤ 1.0 against a |
| PARTIAL (pseudo-labels help, segmentation does not) | max(b, c) − a ≥ +0.5, but d fails a d-versus-b/c condition |
| FAIL | No pseudo arm reaches +0.5 over a |
| Test (once) | Only if PASS or PARTIAL: score a, b, c, d (all seeds) on `test`. Confirm if the sign of the passing contrast holds and Δ ≥ +0.3 |

### Outcomes

| Result | Next |
|---|---|
| PASS and test confirms | Propose S2b (CC audio scale-up, same arms) and soft or forward-backward targets |
| PARTIAL | Segmentation claim rejected at this scale; pseudo-labeling kept as a generic gain. PhatLavar decides on S2b |
| FAIL | Preserve the result. Do not sweep α, λ or σ. The pool is about 0.7% of Phan et al.'s scale, so a fail does not close the scale question; S2b only on a new human decision |

### Assumption ledger

| ID | Choice | Source / meaning |
|---|---|---|
| A1 | Hard 170-class pseudo-labels in b–d | A Viterbi path is hard; Phan stage 1 uses hard argmax. Soft labels deferred |
| A2 | No confidence selection | Phan stage 1 keeps 100% of frames; Phan's selective-KD rule (0.1/0.9) is a stage-2 KD weight and is not used |
| A3 | Joint training, α = 0.3 | Phan Eq. 3 value, borrowed for a different role (adaptation). Phan trains in two stages |
| A4 | λ = 3.0344 fixed | Step 0 train calibration; no dev tuning |
| A5 | σ for c matched to d's change count on unlabeled data | Uses no labels; isolates Viterbi from smoothing at an equal change rate |
| A6 | Hidden features trimmed to the feature extent | Labeled songs are trimmed to the annotation extent, so geometry differs slightly; tail silence may enter as N |
| A7 | 2,000 updates, S1 student and scaler | Comparability with S1. S1 selected the cap, so convergence is unproven |
| A8 | Margins +0.5 / +0.3 | A priori; smaller than S1's +1.0 because of 3 seeds and a small pool. Not derived from any S2 output |

### Decisions at lock (PhatLavar, 2026-12-11)

PhatLavar authorized designing S2 and locked the protocol with all eight recommended decisions:

1. Run S2a on Billboard `train_hidden` first. S2b (CC audio) is **not authorized** and needs separate download approval.
2. Three seeds (20261119/20/21).
3. Arm e dropped. Arms: a, b, c, d plus the inference-time HMM controls a+HMM and d+HMM.
4. Keep α = 0.3 and 8 pseudo windows per update.
5. Match c to d by predicted change count, without labels.
6. Keep margins 0.5 / 0.3, the 2-of-3-seed rule and the a+HMM condition as written.
7. Billboard `test` may be scored exactly once, only after PASS or PARTIAL.
8. The NC-license question for S2b is deferred (S2b not authorized).

Clarified at lock: the teacher is F + HMM decoding (single teacher plus structured decoding), single-stage joint training, hard Viterbi labels, no confidence filtering. Region filtering, two-stage training and segment-averaged soft KD are deferred to a later round.

## 2. Implementation

New: `src/acr/data/pseudo.py` (feature-only hidden reader), `src/acr/training/pseudo.py`, `src/acr/experiments/pseudo_targets.py` (bank generation and packaging), `src/acr/experiments/s2a.py` (matrix, HMM controls, comparison, export), `tests/test_pseudo_labels.py`, the notebook and the setup receipt. Modified additively, defaults unchanged: `src/acr/evaluation/btc.py` (`decode=` hook) and `src/acr/evaluation/student.py` (decode pass-through; BF1 at 0.1/0.2/0.5 s).

### Implementer interpretations and notes (no protocol change)

1. The pseudo RNG `seed + 1` uses the same seed as S1's SWD stream generator, so the draws are correlated; they are identical for b–d.
2. The σ grid, filter mode (`nearest`) and truncation (4.0) are implementation details fixed before any pseudo-label was generated; they are written in the config.
3. Gate outcomes the protocol does not cover return UNCLASSIFIED and are reported to PhatLavar without a verdict. The guards use mean differences.
4. Smoke uses the nearest σ/λ when the ±1% band cannot be reached (smoke bank: 3 clipped songs, `skipped_band`).

## 3. Local evidence (setup receipt)

| Check | Result |
|---|---|
| Hidden-label guard | Feature-only reader opens only `billboard-2.0-chordino.tar.xz`. Audit-hook unit test proves `full.tar.xz` is never opened; both real generations audited with `full_tar_xz_opened: false` |
| Pseudo bank (full) | 146 records, 9.00 h, 348,902 frames; CPU 784.2 s (regeneration of 2026-12-11; first generation 465.5 s); metadata sha256 `221b4a51bec05aeede4e21daa84601aa8cb4886573b535de53b29011fe68a6ad` (smoke `9c1e59999a06337cf788a427cab2bb000cb523654b82dede73ee08d7528f0e8f`) |
| F replay validity | 110 Billboard dev recordings, Tetrads 49.80085 vs Step 0 A0 49.80085, difference 0.0 points: passed |
| σ calibration | matched: σ = 4.149 frames; c 14,568 changes vs d target 14,424 |
| Pooled pseudo-labels | changes b/c/d 28,209 / 14,568 / 14,424; agreement b–c 0.897, b–d 0.929, c–d 0.941 |
| Tests (implementer) | First implementation: 102 ran, 0 failures, 0 errors; 23 new S2a tests; Black unchanged on 7 files. Regeneration: `tests.test_pseudo_labels` 23/23 OK; the 102-test command gave 1 error, the `tests.test_repository_layout` doc-link check, caused by the concurrent Step 0 re-run (its analysis outputs were deleted in the working tree at that moment) |
| Tests (main session re-run) | 41 S2a/Step 0 tests and 24 existing S1 student tests pass |
| Notebook smoke (CPU) | 30 stages complete (3 seeds × 4 arms profile + train, plus 6 HMM); verdict `SMOKE_ONLY`. Smoke scores have no quality meaning. Re-run from the regenerated ZIP: 375 s, rows identical to the previous smoke |
| Kaggle input ZIP | `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip`, 27,135,666 bytes, sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2` (regenerated 2026-12-11; the first ZIP, 27,135,663 bytes, `fee7abc8…2045`, was confirmed independently by the main session and is superseded) |

The receipt's `"committed": false` reflects the state when it was written; the files were committed afterwards in `e6a16d3` and, after regeneration, in `70622bd`.

**Lock re-attribution (2026-12-11).** At PhatLavar's request, `locked.by` in the config changed from "human" to "PhatLavar"; no protocol content changed. Because the bank identity pins the config hash, the banks, Kaggle ZIP, notebook metadata pins and receipt were regenerated with unchanged code (receipt `regeneration` block). Old → new: plan LF `f2361fc9…ee42` → `254fed56…9892`; notebook LF `4a52e80e…1e48` → `607b78e9…57db`; full bank metadata `fb9b240d…aea1` → `221b4a51…a6ad`; smoke bank metadata `4fc26386…3482` → `9c1e5999…0e8f`; Kaggle ZIP `fee7abc8…2045` → `4f99a20e…81a2`. All 146 full and 3 smoke `.npz` pseudo-label files are byte-identical; σ, records and the F replay (49.80085, difference 0.0) are unchanged; `full.tar.xz` was not opened. Old evidence is kept under `runs/s2a-pseudo-labels-v1/superseded-human-attribution/` (not in Git).

## 4. Kaggle steps for PhatLavar (checkpoint H3)

1. Confirm `main` on GitHub contains `70622bd` (already pushed; HEAD `bcf1504`). The notebook fetches the code from GitHub, and the bank identity needs identical LF hashes.
2. Upload `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip` (sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2`, 27,135,666 bytes; do not use the superseded `fee7abc8…2045` ZIP) as a Kaggle Dataset and attach it as Input. ZIP and Kaggle-expanded forms are both accepted and checked against the metadata pins.
3. Open `notebooks/student/s02a_pseudo_labels.ipynb` on Kaggle with **GPU and Internet** enabled. Run the cells in order: setup, NNLS route preparation, smoke, then the full matrix (12 training runs, 2,000 updates each, 45-minute cap per stage, no automatic extension; then a+HMM and d+HMM).
4. Download `s2a-pseudo-labels-results.zip` and `s2a-pseudo-labels-results-checkpoints.zip` into local `runs/imports/`.
5. Report back. Results are interpreted only after a verification pass against the locked gate.

## 5. NOT verified

- Full 2,000-update CUDA training, GPU runtime (est. ~22 min/run) and the 45-minute cap.
- Kaggle-side git clone/pip/apt/downloads and Kaggle Input upload/expansion.
- `export()` ZIP creation (needs a full matrix).
- Student λ calibration reaching the ±1% band on full Billboard train (smoke used the nearest penalty).
- Billboard `test` scoring: deferred, not implemented; gated on a dev PASS or PARTIAL.
- An S2 result verifier (analogue of `tools/verify_student.py`) is not written.
- Literature: `novelty-check`, `ablation-planner` and `research-lit` skills were not run; no novelty certification.

## 6. Returned results

**Pending.** No Kaggle run has been received or verified. This section will be appended after the returned ZIPs are verified; the locked protocol above is not edited.
