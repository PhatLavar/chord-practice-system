# S2a — Segment-structured pseudo-labels on Billboard train_hidden

**Current status (13 December 2026): dev PARTIAL (verified) + test CONFIRMED (verified).** Exposed Billboard dev (110), 3 seeds: PARTIAL ([section 6](#6-returned-results)). Held-out Billboard `test` (111), one shot, 3 seeds: CONFIRMED on the primary contrast b − a, +1.63 Tetrads, 3/3 seeds ([section 7](#7-billboard-test-one-shot-13-december-2026)). Pseudo-labels help; the segment-structure claim is rejected on dev and test. Status on 12 December 2026: verified, PARTIAL on dev; test not scored. Status on 11 December 2026: implemented, locally checked, pending Kaggle.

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

Update 12 December 2026: the Kaggle run returned and was verified (section 6). The full CUDA training, the `export()` ZIP and the student λ band on full Billboard train (all 6 students `matched`) are now covered by the receipts in section 6; the S2a result verifier now exists (`acr.experiments.s2a.verify`, `5887ca5`). GPU replay is still not verified. Billboard `test` scoring is still not implemented. The literature item is unchanged.

## 6. Returned results

**Status (12 December 2026): received and verified. Locked verdict: PARTIAL** on exposed Billboard dev (110 recordings), 3 seeds. This is a development result, not a test result. The locked protocol in section 1 is unchanged.

Receipts (both report PARTIAL and agree on every check):

- [result-verification.json](../../reports/student/s2a-pseudo-labels/result-verification.json): the S2a verifier `acr.experiments.s2a.verify` (implemented in `5887ca5`, verifier LF sha256 `29ac4720…a17c`) run on the real ZIPs; status `passed`; committed in `e2c34cb`.
- [independent-verification.json](../../reports/student/s2a-pseudo-labels/independent-verification.json): an independent result-verifier that did not read the first receipt, the verifier code or the implementer handoff before writing; status `verified`; committed in `4e9413d`. Only this receipt regenerated all 146 b/c/d pseudo-label sequences from frozen F (348,902 frames, 0 mismatches; σ recalibrated to 4.1489) and re-ran the full student λ calibration on 367 Billboard train songs (same 6 λ values).

Returned ZIPs (local `runs/imports/`, not in Git):

| File | sha256 | Bytes |
|---|---|---|
| `s2a-pseudo-labels-results.zip` | `178d8258b8f07a0d34c7db6a8de941a53e9be3b9d28649ffdd613550b85d5a85` | 156,879,408 |
| `s2a-pseudo-labels-results-checkpoints.zip` | `fa58b36b3b23a617244bdd77125b7f318e80126c95a414ce9940d96dc306389e` | 17,918,679 |

Integrity and identity: 10,938/10,938 manifest entries match; nothing missing or extra; 12 `best.pt` checkpoints match their records. 30 stages complete and non-smoke (12 profile, 12 train, 6 HMM; Tesla T4). Revision `3208916` (tag `exp/s2a-pseudo-labels-v1`), 99 source files match the tag; config LF `254fed56…9892`; bank metadata `221b4a51…a6ad`. Per seed: same initialization and human stream across a–d, same pseudo windows across b–d; selection rule correct in all 12 runs. F replay on dev 49.80085, difference 0.0 (validity passed). CPU rescoring of 42 endpoints (12 checkpoints on Billboard 110, GuitarSet 60, SWD 10, plus a+HMM and d+HMM per seed): max absolute difference 1.4e-14 points. Test protection: no test recordings in the archive or the local caches used; test not scored. Kaggle and local feature NPZ bytes differ (same recipe); rescoring agreement shows no numerical effect.

### Billboard dev, selected checkpoints (rescored, percentage points)

Tetrads per seed:

| Seed | a | b | c | d | a+HMM | d+HMM |
|---|---|---|---|---|---|---|
| 20261119 | 46.60 | 48.57 | 48.15 | 48.35 | 46.84 | 48.61 |
| 20261120 | 46.57 | 48.75 | 48.31 | 48.55 | 46.88 | 49.01 |
| 20261121 | 45.90 | 47.87 | 47.35 | 47.64 | 46.01 | 47.88 |

Means over 3 seeds (computed from the per-seed rescored endpoints in `result-verification.json`; BF1 = boundary F1 ±0.2 s):

| Arm | Root | MajMin | Triads | Tetrads | BF1 |
|---|---|---|---|---|---|
| a | 66.40 | 63.81 | 57.78 | 46.36 | 38.92 |
| b | 69.20 | 67.24 | 60.89 | 48.40 | 41.54 |
| c | 68.34 | 66.46 | 60.18 | 47.93 | 41.16 |
| d | 68.78 | 66.87 | 60.56 | 48.18 | 41.39 |
| a+HMM | 66.53 | 64.14 | 58.08 | 46.58 | 47.62 |
| d+HMM | 69.01 | 67.36 | 61.00 | 48.50 | 50.36 |

d+HMM is a reported control row; it is not part of any gate condition.

### Gate (locked rule applied mechanically)

| Contrast | Mean Δ | Margin | Seeds meeting | Result |
|---|---|---|---|---|
| d − a | +1.82 | 0.5 | 3/3 | holds |
| d − (a+HMM) | +1.60 | 0.3 | 3/3 | holds |
| d − b | −0.22 | 0.3 | 0/3 | fails |
| d − c | +0.25 | 0.3 | 0/3 | fails |
| b − a | +2.04 | 0.5 | 3/3 | ≥ 0.5 |
| c − a | +1.58 | 0.5 | 3/3 | ≥ 0.5 |

Guards (all pass): BF1 d − a mean +2.46 (threshold ≥ −1.0); GuitarSet Tetrads drop of d vs a −0.11; SWD drop −0.76 (threshold ≤ 1.0). Validity flag: a(20261119) 46.601 vs S1 human 46.606, difference 0.005, **not raised**.

The PASS conditions do not all hold (d − b and d − c fail in every seed). max(b, c) − a ≥ +0.5 and d fails a d-versus-b/c condition, so the verdict is **PARTIAL**.

### Transfer rows (GuitarSet 60, SWD 10 dev; selection-exposed, guard inputs only)

| Arm | GuitarSet Tetrads per seed | Mean | SWD Tetrads per seed | Mean |
|---|---|---|---|---|
| a | 23.18 / 23.90 / 23.35 | 23.48 | 43.41 / 43.01 / 41.53 | 42.65 |
| b | 23.22 / 24.02 / 23.39 | 23.54 | 43.07 / 44.17 / 43.19 | 43.48 |
| c | 23.22 / 24.06 / 23.51 | 23.60 | 42.92 / 43.83 / 42.79 | 43.18 |
| d | 23.17 / 24.07 / 23.50 | 23.58 | 43.05 / 44.05 / 43.14 | 43.41 |

### Student HMM λ (calibrated on Billboard train, Step 0 rule; train change target 33,645)

| Seed | a | d |
|---|---|---|
| 20261119 | 1.993408203125 | 2.9755859375 |
| 20261120 | 2.113037109375 | 3.000732421875 |
| 20261121 | 2.21240234375 | 2.9755859375 |

### Claims

- **Allowed:** pseudo-labels from frozen F improve the student on exposed Billboard dev by about 1.6–2.0 Tetrads points, stable over 3 seeds (b − a +2.04, d − a +1.82, c − a +1.58, each in 3/3 seeds). The d − a gain is not explained by inference-time HMM smoothing of a (d − (a+HMM) +1.60, 3/3).
- **Not allowed:** that the Viterbi/segment structure of the pseudo-labels causes the gain. Hard argmax labels (b) are slightly better than Viterbi labels (d) in all 3 seeds, and d beats matched smoothing (c) by less than +0.3 in every seed. No claim beyond exposed dev. The d+HMM numbers are not a gate result.
- Locked outcome for PARTIAL: segmentation claim rejected at this scale; pseudo-labeling kept as a generic gain; PhatLavar decides on S2b.

### Billboard test

Per the locked rule (section 1, Gate, "Test (once)"), PARTIAL authorizes scoring Billboard `test` (111) exactly once: a, b, c, d, all seeds. That step must be designed and locked separately; it has **not been designed or run**. Neither verifier opened or scored test.

Status update (13 December 2026): the one-shot test step was designed, locked by PhatLavar, run and verified as `s2a-billboard-test-once-v1`; see [section 7](#7-billboard-test-one-shot-13-december-2026). The text above is kept as written on 12 December 2026.

Code on `main` versus the run tag: per the [experiment registry](../EXPERIMENTS.md), the S2a notebook runs at tag `exp/s2a-pseudo-labels-v1`, where S2a was a single module, and banks and results produced there validate only at that tag. The test-scoring step has to account for this.

### NOT verified (from the two receipts)

`result-verification.json`:

- Training not re-run; selection replayed from recorded history only.
- Bitwise CUDA reproduction (rescoring on CPU within tolerance 0.05 points).
- Feature NPZ byte identity between Kaggle and local caches.
- Full student λ bisection not re-run (recorded trace replayed, selected λ recounted on CPU).
- Non-gating paired bootstrap intervals not recomputed.
- Terminal-checkpoint metrics not rescored (terminal weights not exported).
- Smoke subtree of the full export only manifest-checked.
- Billboard test not opened or scored.

`independent-verification.json`:

- GPU training replay or re-training of any arm; initialization replay beyond equality of the initial state hash.
- `references.json` against `full.tar.xz` (not opened by rule; checked parsed-identical between local cache and Kaggle snapshot).
- Kaggle-side feature arrays (local features reproduced all predictions exactly).
- `last.pt` / terminal metrics; bootstrap intervals; per-quality recall.
- Monotonicity of change counts between trace points for σ/λ bisection.
- Billboard test not opened or scored.

## 7. Billboard test (one shot), 13 December 2026

**Status (13 December 2026): verified. Locked outcome: CONFIRMED** (primary contrast b − a) on held-out Billboard `test` (111 recordings), one shot, 3 seeds. Sections 1–6 are unchanged; the dev verdict stays PARTIAL.

Run identity `s2a-billboard-test-once-v1`, a held-out evaluation of the locked S2a adaptation: nothing trained, nothing tuned, CPU only. Config [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json) (LF sha256 `3c402f8f…4ab5`). Code `acr.experiments.s2a.heldout` on `main` (not at the run tag). Commits: implementation `aaaa6ea`, run outputs `6647e0d`, verification `66740e7`.

Evidence: [test-ledger.json](../../reports/student/s2a-pseudo-labels/test/test-ledger.json), [setup-verification.json](../../reports/student/s2a-pseudo-labels/test/setup-verification.json) (pre-ledger dry run, status `stopped_before_ledger`), analysis [summary.json](../../reports/student/s2a-pseudo-labels/test/analysis/summary.json), [main-table.csv](../../reports/student/s2a-pseudo-labels/test/analysis/main-table.csv), [recordings.csv](../../reports/student/s2a-pseudo-labels/test/analysis/recordings.csv), [run.json](../../reports/student/s2a-pseudo-labels/test/analysis/run.json); independent [result-verification.json](../../reports/student/s2a-pseudo-labels/test/result-verification.json) (status `verified`, outcome `CONFIRMED`, matches the run).

### Locked reading rule

Protocol note `.claude/handoff/01-protocol-designer.md`, sha256 `8f9eb0d180abafdc2e4b7487a99345eb54a0e52b691598a0cac40ce3b3e29f27` (gitignored; its identity is pinned in the config). LOCKED by PhatLavar on 2026-12-12, applying the section 1 rule "Test (once): confirm if the sign of the passing contrast holds and Δ ≥ +0.3". Δ is the mean over seeds of the paired per-seed Tetrads difference.

| Outcome | Rule |
|---|---|
| CONFIRMED | Δ(b − a) ≥ +0.3 and at least 2 of 3 seeds ≥ +0.3 |
| NOT CONFIRMED | 0 < Δ < 0.3, or fewer than 2 seeds meet the margin |
| REVERSED | Δ ≤ 0 |
| INVALID / STOP | A pin mismatch, a failed dev validity check, or the budget exceeded before the ledger: test not opened |

Secondary contrasts (c − a, d − a, d − (a+HMM)) are labelled "replicates" or "does not" with the same rule, descriptive only. d − b and d − c cannot revive the segment-structure claim (its gate was on dev). d+HMM, BF1, Seg and Sevenths are report-only. Bootstrap (10,000 resamples, seed 20261119, per seed) is non-gating.

Decisions at lock (PhatLavar, 2026-12-12), all as recommended:

- D1: primary contrast b − a.
- D2: mean ≥ +0.3 and ≥ 2 of 3 seeds ≥ +0.3.
- D3: Sevenths report-only.
- D4: reuse the T1 test cache `data/processed/t01-billboard-test-nnls1`, with hashes checked against the T1 pins.
- D5: the main session runs the single CPU run only after PhatLavar says go.
- D6: code on `main` with pins and a dev validity check, not at tag `exp/s2a-pseudo-labels-v1`.

### Order and test protection (from the verification receipt)

- `aaaa6ea` was committed at 2026-12-12T16:08:07Z with a clean tree; the run started about 16:09Z with `dirty=false`; 70 source hashes match `aaaa6ea`.
- Pins checked before the ledger: 12/12 checkpoints (bytes, state, update), 6/6 student λ, normalization (mean 0.4142470895443604, std 0.7744170711982774, 278 train ids), both ZIPs, S2a config LF `254fed56…9892`, 113/113 T1 cache files.
- Dev validity V: 18/18 Billboard dev endpoints within 1.4e-14 points of the S2a receipt (tolerance 0.05); recomputed dev gate PARTIAL with the same seed counts. V is recorded in the ledger.
- The ledger was opened at 16:32:49Z, after V, about 1,406 s into the run (cap 7,200 s). Access record before the ledger: 114 files hashed, 0 read, no refused opens. Run finished at 17:04Z (about 3,307 s in total; the protocol estimate was under 30 min).
- 111 scored IDs = the split's test representatives = cache = references; overlap with `train_hidden` 0.
- Frozen-parameter hash `92dabbf8…f7d5` recomputes. A second run is refused (preflight raises `TestAlreadyOpened`).

### Billboard test, 111 recordings (percentage points)

Means over 3 seeds (BF1 = boundary F1 ±0.2 s; Sevenths report-only; changes per song):

| System | Root | MajMin | Triads | Tetrads | Sevenths | BF1@0.2 | Seg | Changes/song |
|---|---|---|---|---|---|---|---|---|
| a | 65.30 | 62.41 | 57.33 | 44.95 | 50.01 | 40.18 | 72.28 | 205.25 |
| b | 68.39 | 65.14 | 59.83 | 46.58 | 51.83 | 42.93 | 73.01 | 201.65 |
| c | 67.53 | 64.33 | 59.09 | 46.07 | 51.26 | 42.48 | 74.03 | 190.89 |
| d | 67.93 | 64.67 | 59.40 | 46.27 | 51.48 | 42.80 | 73.65 | 195.33 |
| a+HMM | 65.53 | 62.82 | 57.70 | 45.19 | 50.28 | 47.52 | 73.50 | 95.34 |
| d+HMM | 68.15 | 65.08 | 59.77 | 46.48 | 51.72 | 49.98 | 75.14 | 95.68 |

Tetrads per seed:

| Seed | a | b | c | d | a+HMM | d+HMM | b − a |
|---|---|---|---|---|---|---|---|
| 20261119 | 44.59 | 46.54 | 45.98 | 46.21 | 44.73 | 46.35 | +1.95 |
| 20261120 | 45.48 | 47.01 | 46.61 | 46.75 | 45.74 | 47.10 | +1.53 |
| 20261121 | 44.78 | 46.18 | 45.61 | 45.84 | 45.08 | 46.00 | +1.40 |

Independent rescoring (own script, 18 systems × 111 songs): max absolute difference 6.4e-14 points on every metric; bootstrap intervals agree to 1.6e-14.

### Contrasts (Tetrads, locked rule applied)

| Contrast | Mean Δ | Per seed | Seeds ≥ +0.3 | Label |
|---|---|---|---|---|
| **b − a (primary)** | **+1.63** | +1.95 / +1.53 / +1.40 | 3/3 | **PASS → CONFIRMED** |
| c − a | +1.12 | +1.39 / +1.13 / +0.83 | 3/3 | replicates |
| d − a | +1.32 | +1.62 / +1.27 / +1.07 | 3/3 | replicates |
| d − (a+HMM) | +1.08 | +1.48 / +1.01 / +0.76 | 3/3 | replicates |
| d − b | −0.31 | −0.33 / −0.26 / −0.34 | 0/3 | does not reach the margin; segment-structure claim stays rejected |
| d − c | +0.20 | +0.23 / +0.14 / +0.23 | 0/3 | does not reach the margin; segment-structure claim stays rejected |

Paired bootstrap 95% intervals per seed (non-gating):

| Seed | b − a | d − b |
|---|---|---|
| 20261119 | [1.40, 2.54] | [−0.44, −0.23] |
| 20261120 | [0.82, 2.30] | [−0.37, −0.16] |
| 20261121 | [0.81, 1.97] | [−0.42, −0.25] |

### Dev versus test (mean Δ Tetrads, numbers only)

| Contrast | Billboard dev (110, exposed) | Billboard test (111, one shot) |
|---|---|---|
| b − a | +2.04 | +1.63 |
| c − a | +1.58 | +1.12 |
| d − a | +1.82 | +1.32 |
| d − (a+HMM) | +1.60 | +1.08 |
| d − b | −0.22 | −0.31 |
| d − c | +0.25 | +0.20 |

### Claims (as stated by the verifier)

- **Allowed:** frozen-F pseudo-labels improve the student on held-out Billboard test (111 recordings, one shot, 3 seeds): b − a Tetrads +1.63 points mean, 3/3 seeds ≥ +0.3, per-seed bootstrap 95% CIs all above 0.
- **Allowed (secondary, descriptive):** c − a, d − a and d − (a+HMM) replicate on test (3/3 seeds each).
- **Allowed:** d − b and d − c do not reach +0.3; the segment-structure claim stays rejected.
- **Not allowed:** any segment-structure benefit (d over b/c); d − b is negative on test (mean −0.31, CIs below 0), reported factually only, no new rule applies to it.
- **Not allowed:** generalization beyond Billboard test (other corpora, other frontends, deployment).
- **Not allowed:** any claim from d+HMM, boundary F1, Seg or Sevenths beyond report-only rows.
- **Not allowed:** calling this significance beyond the locked one-shot, 3-seed reading.
- **Not allowed:** any decision on S2b (PhatLavar decides).

### NOT verified (from the test receipt)

- GPU/CUDA forward replay of training or selection; students scored on CPU only.
- Training/initialization replay and pseudo-label bank identity (covered by the earlier receipts, not re-checked here).
- `references.json` against raw `full.lab` inside the raw archives (archives not opened; references taken from the hash-pinned T1 cache).
- The audit-hook access record (read_before_ledger 0, no forbidden opens) is the run's own record, not replayed; order is corroborated by timestamps, the log and the ledger content only.
- Dev validity V was not re-run by the verifier; only its recorded rows were compared to the S2a receipt.
- The BTCFrame/vendored BTC architecture was reused from the repository, not independently reimplemented.
