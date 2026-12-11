# T1: frozen-teacher baseline (`t01-frozen-teacher-baseline-v1`)

[Vietnamese](T1_FROZEN_TEACHER_BASELINE-VIE.md)

**Status: implemented, locally checked, run once on CPU, verified (2026-12-11). Verdict under the locked gate: KEEP-HMM.** Zero training, CPU only, no Kaggle step, no downloads. One frozen F, one shot on the held-out Billboard test (111 representatives). The paired cluster bootstrap gives intervals, not significance.

This is an adaptation, not a reproduction of any paper's decoder.

| Item | Path |
|---|---|
| Config | [configs/teachers/t01-frozen-teacher-baseline.json](../../configs/teachers/t01-frozen-teacher-baseline.json) |
| Experiment package | [src/acr/experiments/t01/](../../src/acr/experiments/t01/__init__.py) ([run](../../src/acr/experiments/t01/run.py), [rules](../../src/acr/experiments/t01/rules.py), [scoring](../../src/acr/experiments/t01/scoring.py), [guard](../../src/acr/experiments/t01/guard.py), [equivalence](../../src/acr/experiments/t01/equivalence.py)) |
| Test-cache builder | [src/acr/data/billboard/holdout.py](../../src/acr/data/billboard/holdout.py) |
| Tests | [tests/test_t01_frozen_teacher.py](../../tests/test_t01_frozen_teacher.py) |
| Setup receipt | [setup-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json) |
| Result receipt | [result-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json) |
| Test ledger | [test-ledger.json](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) |
| Analysis outputs | [summary.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/summary.json), [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv), [recordings.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/recordings.csv), [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv), [run.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/run.json) |
| Commits | implementation `4e78cb2`, run outputs `8e7bf61`, verification receipt `6c17fda` |

The locked protocol was drafted in a temporary, gitignored handoff note (`.claude/handoff/01-protocol-designer.md`, sha256 `abfddf1254ac2ce146e833e17712ee01694307c20177c0937e366d0c3ee41039`, recorded in the result receipt). Git cannot show that file's committed state; the committed config (sha256 `10a5c1ce…`, committed in `4e78cb2` before the run) repeats D1–D8 and the gate numbers word for word. Section 1 is the durable transcription. It was not edited after results.

## 1. Locked protocol (locked by PhatLavar on 2026-12-11)

Decisions at lock (all eight, as recommended by the main session):

- D1. Smoothing control S1 uses Gaussian smoothing (same filter family as S2a arm c), σ chosen on train by the change-count rule.
- D2. H3 (train-estimated transition matrix) is EXCLUDED; deferred to the graduation thesis.
- D3. Gate margins approved as written: G1 Tetrads(H1 − A0) ≥ −0.5; G2 boundary F1@0.2 s (H1 − A0) ≥ +3.0 with 95% bootstrap lower bound > 0 and Seg(H1 − A0) ≥ −1.0; G3 vs S1 with ±1.0 boundary F1 and −0.5 Tetrads.
- D4. GuitarSet player 04 test role stays unscored and protected for the thesis (no download).
- D5. T1 scoring the Billboard test split does not consume S2a's single student test scoring.
- D6. Test points may be added to the λ trade-off curve as report-only.
- D7. Timeline-song selection rule approved as written.
- D8. T1 may run before S2a results return.

**Question.** On the never-scored Billboard test split, does train-calibrated Viterbi decoding of the frozen B13 +Billboard F improve segmentation over F argmax without losing chord recognition? Is that gain more than what any change-count-matched temporal smoothing gives?

**Anti-claims.** (1) "Step 0's dev gain is a teacher property" when it is dev-exposure luck. (2) "HMM structure helps" when count-matched smoothing does the same.

**Prior evidence at lock.** [Step 0](../baselines/STEP0_F_HMM_CONTROL.md), on dev only: H1 − A0 = Tetrads +0.34, BF1@0.2 +8.52, Seg +2.49. No Billboard test annotation had ever been read ([Billboard admission](../baselines/BILLBOARD_ADMISSION_INSTRUCTION.md) §Source). No smoothing control or held-out test existed.

### Arms (all from one frozen F; Billboard λ and σ chosen on train only)

| ID | System | Parameter | Role |
|---|---|---|---|
| A0 | F argmax | none | baseline, replay check |
| S1 | Gaussian-smoothed F posteriors, then argmax (same filter as S2a arm c: `gaussian_filter1d`, mode nearest, truncate 4) | σ: smallest σ whose pooled train changes are within ±1% of pooled train **reference** changes (Step 0 grid + 12 bisections) | **explain-away control** |
| H1 | F + Viterbi, 170 states, uniform off-diagonal, uniform start, ties: stay | Billboard λ = 3.0344 (recorded; recomputation must match). GuitarSet/SWD: same rule on own train | **primary, gated** |
| H3 | F + Viterbi with a train-estimated transition matrix | — | excluded (D2) |
| E13, B21B | recorded Step 0 dev numbers only | — | dev reference rows; never run on test |

### Data and splits

| Corpus | Calibration | Reported | Role / exposure |
|---|---|---|---|
| Billboard | 367 `train_labeled` | dev 110 (exposed); **test 111 representatives, one shot** | **primary, gated on test** |
| GuitarSet | players 00–03 (240) | player 05 (60) | secondary, report only; F's checkpoint-selection set. Player 04 `test` (60) is protected and **not scored** (D4) |
| SWD | fold-0 train (38) | fold-0 validation (10) | secondary, report only; F's selection set. The manifest has no test role |

### Metrics (one evaluator for all arms, the Step 0 / B13 audit code)

| Item | Definition |
|---|---|
| Primary | Duration-weighted raw-reference Tetrads (`mir_eval.chord.tetrads`), pooled per corpus as in Step 0. X tails kept; none of the 111 songs dropped |
| Secondary | Root, MajMin, Triads, Sevenths. Boundary P/R/F1 at 0.1/0.2/0.5 s: internal boundaries, endpoints excluded, identical holds merged, one-to-one matching, hits pooled. Over/under/Seg (duration-weighted). Predicted and reference changes per song. Per-quality recall (rare < 1% of Billboard train) |
| Uncertainty | Paired cluster bootstrap, 10,000 resamples, seed 20261119, 2.5/97.5 percentiles, pooled ratio recomputed per resample. Units: Billboard representative, GuitarSet player × progression, SWD composition |

### Budget, order, stopping

CPU only, cap 4 CPU-h. Order: (1) hash-freeze config and code; (2) validity checks on dev and train; (3) build the Billboard test cache from local archives, reading **test members only** from `full.tar.xz` and logging every member read; (4) one scoring run of all arms plus the λ curve; (5) receipt. STOP on a missing or mismatched source, validity failure (test not opened), unmatched calibration (no grid extension) or cap exceeded. A bug found after test scoring needs a new run ID; both results are kept.

### Gate (Billboard test; percentage points; Δ = H1 − comparator)

| Check | Rule |
|---|---|
| V (on dev, before test) | A0 frame agreement ≥ 99.9% and Tetrads within 0.05 of Step 0 49.80; H1 dev Tetrads within 0.05 of 50.14; recomputed λ within one bisection step of 3.0344. Otherwise INVALID, stop |
| G1 recognition | ΔTet(H1 − A0) ≥ −0.5 |
| G2 segmentation | ΔBF1@0.2(H1 − A0) ≥ +3.0, its paired 95% CI lower bound > 0, and ΔSeg(H1 − A0) ≥ −1.0 |
| G3 vs smoothing | ΔBF1@0.2(H1 − S1) and ΔTet(H1 − S1) |

### Outcomes

| Result | Meaning for the report | Meaning for S2a (locked, unchanged) |
|---|---|---|
| KEEP-HMM: G1, G2 pass; G3 ΔBF1 ≥ +1.0 and ΔTet ≥ −0.5 | "F + HMM is a held-out-validated teacher; its decoder beats count-matched smoothing" | The premise of arm d is supported |
| KEEP-SMOOTH: G1, G2 pass; \|G3 ΔBF1\| < 1.0 and ΔTet ≥ −0.5 | Keep F + HMM; claim narrows to "count-matched temporal smoothing of F" | Read d − c as an operating-point effect |
| SMOOTH-BETTER: G1, G2 pass; S1 beats H1 by ≥ 1.0 BF1 or ≥ 0.5 Tet | Keep F + HMM for now; S1 becomes a candidate teacher decoder for the thesis | No S2a change; flag for the thesis |
| FAIL-SEG: G1 passes, G2 fails | Dev segmentation gain did not transfer; negative result | d's "better segmentation" premise unsupported on held-out data |
| FAIL-REC: G1 fails | F + HMM costs recognition on held-out data; teacher choice reopened for the thesis | Same flag |
| INVALID | Nothing interpreted; test stays unread | — |

### Report outputs (pre-registered)

Main table (arms × metrics for Billboard dev and test, then GuitarSet/SWD labelled "selection-exposed dev"); λ curve (Step 0 grid on train changes plus dev and test scores, λ_count marked, test points report-only); timelines for (a) the lexicographically first Billboard test ID and (b) the test song at the median per-song ΔTet(H1 − A0), ties to the lower ID.

### Assumption ledger

| ID | Choice | Meaning |
|---|---|---|
| A1 | Posterior-as-emission, uniform off-diagonal | Step 0 A1. arXiv 2512.22621 §5.1 uses a fixed β matrix |
| A2 | λ and σ from in-sample train (F saw these songs) | Biased toward too little smoothing; conservative for G2 |
| A3 | S1 is count-matched to train **references**; S2a arm c is matched to d on the hidden bank | σ values can differ; T1 does not reuse S2a's 4.149 |
| A4 | Margins −0.5 / −1.0 / +3.0 / ±1.0 | Set before any test output; +3.0 asks for about a third of the dev BF1 gain |
| A5 | Billboard representatives only | `splits/billboard-v1.csv` (131 test rows → 111 representatives) |
| A6 | Exclude H3 | Korzeniowski & Widmer 2017: a learned first-order HMM gains only 0.6–0.8 WCSR over majority voting. 2512.22621: a fixed matrix performs about as well as a learned one, and a learned CRF overfits. H3 would add knobs |
| A7 | T1 test scoring is a teacher evaluation and does not consume S2a's student test shot | Confirmed by PhatLavar (D5) |

## 2. Implementation and local checks

Implemented in `4e78cb2` on the refactored shared library (`teachers.frame`, `decoding`, `evaluation.metrics`). Setup receipt: [setup-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json).

- Modified shared code: `evaluation/metrics.py` (`score(names=...)`, default unchanged), `verification/gates.py` (`unit_totals`), `tools/verify_structure.py` (`--smoke` skips notebooks pinned to a legacy tag), `tests/test_repository_layout.py`. Hash-pinned data-recipe files unchanged.
- Tests: `unittest discover -s tests` 199 run, 0 failures, 0 errors (27 in `tests.test_t01_frozen_teacher`). Static structure check passed; `--smoke` skipped all 5 legacy-tag notebooks.
- Cache equivalence (`acr.experiments.t01.equivalence`) on 477 Billboard train/dev songs: arrays, references and NPZ bytes equal between `holdout.build` and the existing cache. No test ID used.
- Validity-only run on full train/dev, test never opened: V passed (A0 49.80084593914364, H1 50.142140345169175, λ 3.034423828125, frame agreement 1.0).
- The test-path code was exercised once with 5 dev IDs standing in for test IDs (scratch harness).

**Human decisions after implementation (2026-12-11).** PhatLavar accepted the local B13 caches by content equivalence (`--accept-content-equivalent-cache`, same semantics as Step 0). The main session accepted the implementer's two implementation choices:

1. Boundaries are gated with Step 0's greedy `match_boundaries`; `mir_eval.util.match_events` counts are recorded alongside. The verifier found the two counts identical on every song at 0.1/0.2/0.5 s.
2. When more than one outcome row matches, the first matching row in table order is the verdict and every matching row is recorded. In this run only one row matched.

Full run (main session): `.venv/Scripts/python.exe -m acr.experiments.t01.run --accept-content-equivalent-cache`, 1294.9 s CPU, `dirty=false`, torch 2.15.0+cpu, numpy 2.5.5, mir_eval 0.8.2.

## 3. Verified results (2026-12-11)

Source: [result receipt](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json); numbers from [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv) and [summary.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/summary.json). The verifier rescored Billboard dev and test independently (raw `full.lab`, fresh F forward pass, own decoders, mir_eval, own bootstrap); max |difference| vs reported 1.4e-13 points.

**Integrity.** Config sha256 `10a5c1ce…` equals run `plan_sha256`; 17/17 hashed sources match `4e78cb2`; F bundle `829b8fae…` (CRC ok), `full.tar.xz` `718f870c…`, chordino `ad115a9a…`, splits and Step 0 summary match their pins; 12/12 output artifacts and 113/113 test-cache artifacts match their hashes.

**Test protection.** Ledger written 2026-12-11T16:03:26.175Z; the first test NPZ was written about 1 s later. Before the ledger the run read only tar header names. V passed and is recorded in the ledger. The run read 111 label members, exactly the test representatives' `full.lab`. No test-derived parameter: λ and σ were recomputed independently from train only.

**Calibration (train only).**

| Corpus | Train songs | Reference changes | λ_count | σ (frames) |
|---|---|---|---|---|
| Billboard | 367 | 33,645 | 3.034423828125 (33,981 changes) | 4.30517578125 (33,980 changes) |
| GuitarSet | 240 | 2,114 | 9.2490234375 | 10.1982421875 |
| SWD | 38 | 3,394 | 1.235107421875 | 2.8779296875 |

Billboard values were independently recomputed by the verifier; GuitarSet/SWD values were not.

### Billboard test, 111 representatives, one shot (%)

| Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Changes/song |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 69.78 | 66.80 | 61.36 | 52.63 | **47.30** | 27.97 | 43.90 | 57.70 | 74.17 | 84.74 | 74.17 | 192.80 |
| S1 (σ 4.305) | 69.50 | 67.00 | 61.54 | 52.85 | **47.50** | 22.13 | 40.60 | 65.93 | 83.56 | 75.32 | 75.32 | 96.78 |
| H1 (λ 3.034) | 70.16 | 67.43 | 61.94 | 53.10 | **47.73** | 30.86 | 51.29 | 69.72 | 84.55 | 76.97 | 76.97 | 96.64 |

Reference changes per song: 107.62.

### Gate (Billboard test)

| Check | Value | Rule | Result |
|---|---|---|---|
| V (dev) | A0 49.80, H1 50.14, λ 3.0344, frame agreement 1.0 | see §1 | PASS |
| G1 ΔTet(H1 − A0) | +0.42 | ≥ −0.5 | PASS |
| G2 ΔBF1@0.2(H1 − A0) | +7.39 | ≥ +3.0 | PASS |
| G2 paired 95% CI | [5.82, 8.96] | lower > 0 | PASS |
| G2 ΔSeg(H1 − A0) | +2.81 | ≥ −1.0 | PASS |
| G3 ΔBF1@0.2(H1 − S1) | +10.69 | KEEP-HMM needs ≥ +1.0 | PASS |
| G3 ΔTet(H1 − S1) | +0.23 | KEEP-HMM needs ≥ −0.5 | PASS |

**Verdict: KEEP-HMM**, the only matching row; reproduced by the verifier, and the G2 CI reproduced exactly.

Seg note: the gated Seg is pooled min(over, under) per the locked config. A song-wise duration-weighted `mir_eval` Seg gives ΔSeg(H1 − A0) = +1.40, which also passes G2 (≥ −1.0). Both are recorded.

Other paired 95% intervals on test from summary.json (only the G2 interval and ΔTet(H1 − A0) are quoted in the receipt's claim): H1 − A0 Tetrads [+0.15, +0.71], Seg [−0.44, +6.21]; H1 − S1 Tetrads [+0.02, +0.45], BF1@0.2 [+9.32, +12.18].

### Billboard dev, 110 recordings (exposed; reproduces Step 0) (%)

| Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Changes/song |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 70.67 | 69.86 | 63.26 | 55.65 | **49.80** | 27.93 | 43.60 | 58.08 | 76.03 | 84.66 | 76.03 | 176.09 |
| S1 | 70.26 | 69.90 | 63.29 | 55.63 | **49.78** | 22.33 | 40.49 | 67.36 | 84.21 | 76.31 | 76.31 | 93.65 |
| H1 | 71.04 | 70.43 | 63.78 | 56.03 | **50.14** | 31.42 | 52.12 | 71.54 | 85.21 | 78.52 | 78.52 | 93.52 |
| E13 (Step 0, recorded) | 37.52 | 34.03 | 30.81 | — | **25.13** | 2.23 | 4.66 | 10.39 | 94.67 | 24.52 | 24.52 | 13.18 |
| B21B (Step 0, recorded) | 68.30 | 65.53 | 59.34 | — | **48.25** | 23.85 | 39.67 | 57.47 | 70.15 | 83.95 | 70.15 | 174.65 |

Reference changes per song: 101.11. A0 and H1 reproduce Step 0 (Tetrads 49.80 / 50.14, BF1@0.2 43.60 / 52.12).

### GuitarSet and SWD (selection-exposed dev; report only; NOT independently verified) (%)

These splits are F's checkpoint-selection sets. No generalization claim is made from them.

| Split | Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Changes/song |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GuitarSet player 05 (60) | A0 | 45.71 | 48.28 | 30.96 | 43.77 | **24.96** | 18.73 | 29.00 | 38.86 | 61.54 | 89.20 | 61.54 | 36.08 |
| | S1 | 44.65 | 49.22 | 31.57 | 45.61 | **26.01** | 12.30 | 24.12 | 45.85 | 83.56 | 68.83 | 68.83 | 9.60 |
| | H1 | 45.74 | 50.10 | 32.14 | 46.43 | **26.48** | 22.01 | 37.86 | 55.99 | 85.19 | 71.38 | 71.38 | 9.33 |
| SWD fold-0 validation (10) | A0 | 69.85 | 67.45 | 60.57 | 54.74 | **49.16** | 24.09 | 37.58 | 50.88 | 71.54 | 82.28 | 71.54 | 134.80 |
| | S1 | 69.53 | 67.61 | 60.72 | 55.12 | **49.50** | 20.10 | 34.93 | 56.00 | 78.95 | 76.76 | 76.76 | 83.00 |
| | H1 | 70.06 | 68.08 | 61.14 | 55.45 | **49.80** | 27.08 | 42.34 | 59.20 | 78.73 | 78.45 | 78.45 | 82.30 |

Reference changes per song: GuitarSet 11.27, SWD 80.20. Replay frame agreement 1.0 on both.

### Interpretation allowed by the protocol

S1 and H1 are count-matched on Billboard train and end up with nearly the same number of changes on test (96.78 vs 96.64 per song). At ±0.1 s and ±0.2 s, count-matched Gaussian smoothing **lowers** boundary F1 below raw F argmax (BF1@0.2: 40.60 vs 43.90), while F + HMM **raises** it (51.29). At ±0.5 s S1 is above A0 (65.93 vs 57.70) and still below H1 (69.72). The H1 segmentation gain is therefore a matter of where boundaries are placed, not only of producing fewer changes. The same ordering holds on Billboard dev.

### Claims

- **Allowed (receipt):** "On the held-out Billboard test (111 representatives, one shot), train-calibrated F + HMM: KEEP-HMM; ΔBF1@0.2(H1 − A0) = +7.39 [95% paired cluster bootstrap 5.82, 8.96]; ΔTet(H1 − A0) = +0.42 [0.15, 0.71]; ΔBF1@0.2(H1 − S1) = +10.69; ΔTet(H1 − S1) = +0.23."
- Consequence recorded in the locked outcome table: the premise of S2a arm d is supported. No S2a setting changes.
- **Not allowed:** significance beyond the CI; GuitarSet/SWD generalization (selection-exposed dev); any ranking against published systems; an "optimal λ" taken from the test curve; E on test; any claim beyond one frozen F and one seed.

### Literature anchors (context only, no headline comparison)

These differ from T1 in corpus, split, vocabulary and metric. They are context, not a comparison.

- arXiv 2512.22621 §5.1/§5.7 (pop corpus of 1,213 songs including Billboard, 60/20/20 split): the HMM uses a fixed self-transition probability (β), left accuracy/root/third/seventh unchanged and cut transitions per song from 167 to 102. It is not count-matched; count matching is this project's adaptation.
- Phan et al., arXiv 2602.19778 (600-song mix including Billboard, 120-song test): original-weight BTC teacher Tetrads 64.25, Seg 80.43, no HMM. Overlap of its test songs with BTC's training data is unknown.
- Korzeniowski & Widmer, arXiv 1702.00178 (Billboard IDs ≥ 1000, 171 test songs, 25-class majmin WCSR): ConvNet 77.6 without smoothing, 78.1 with majority voting, 78.9 with the HMM.
- Repository note [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md): BTC is not trained on Billboard (Tetrads 65.5 on 471 songs).

These sources were read only partly by the protocol designer (see the handoff ledger); not re-read for this document.

### Figures and timelines

- λ trade-off curve: [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv) (Step 0 grid plus λ_count; train changes, dev and test Tetrads/BF1@0.2/Over/Under/changes). Test points are report-only (D6); no λ is chosen from them.
- Pre-registered timelines (reference, A0, S1, H1 `.lab`): first test ID [0010](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/0010/reference.lab), median ΔTet song [1182](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/1182/reference.lab) (per-song ΔTet +0.17). The verifier confirmed both IDs.

### NOT verified

- GuitarSet and SWD dev numbers and their λ/σ (not independently recomputed; report-only rows).
- λ-curve dev/test points and per-quality recall (not independently recomputed).
- The F forward pass used the repository model class and loader (state pin checked); no independent BTC implementation.
- Content-equivalence acceptance of the B13 Billboard/GuitarSet/SWD caches was not re-audited (human decision).
- No process-level proof that test labels were not read in an earlier, unrecorded run; evidence is the ledger, file timestamps and the code path.
- The protocol handoff file is untracked; its locked state relies on its content hash and the committed config.
- No GPU replay; no test set other than Billboard test (GuitarSet player 04 unscored by D4).
- Step 0 golden byte re-run after the `metrics.score(names=...)` change (setup receipt).
