# AUX-AUDIT-v1.2, v1.2.1 and v1.2.2: automated audio-pitch check and AAM A4 correction (`aux-audit-v1.2.1`, `aux-audit-v1.2.2`)

[Vietnamese](AUX_AUDIT_V1_2-VIE.md)

**Status (23 December 2026): A8 PASS for AAM and for jazznet, checked by the result-verifier.** Both are candidates only: nothing is trained, and this document authorizes no training.

- **AAM** is **ADMIT** with full maj/min labels and no mask. The run `aux-audit-v1.2.2` corrected A4, and the result-verifier reproduced it ([section 4](#4-aam-an-error-in-a4)).
- **jazznet** is **ADMIT-WITH-MASK**, and two masks apply ([section 5](#5-jazznet-two-masks-and-one-grouping-rule)).
- **Guitar-TECHS** stays REJECT ([v1.1](AUX_AUDIT_V1_1.md)) and was not run here.

| Dataset | A0 | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| AAM | pass | pass | pass | pass | pass (v1.2.2; the v1 receipt said MASK) | pass | pass | pass | **pass** | ADMIT, full maj/min labels (candidate) |
| jazznet | pass | pass | pass | pass | pass | pass | pass | pass | **pass** | ADMIT-WITH-MASK (candidate) |

| Item | Path |
|---|---|
| Configs | [aux-audit-v1.2.1.json](../../configs/auxaudit/aux-audit-v1.2.1.json) (the one that ran), [aux-audit-v1.2.json](../../configs/auxaudit/aux-audit-v1.2.json) (stopped before its gate) |
| Code | [pitch.py](../../src/acr/data/auxaudit/pitch.py), [pitch_check.py](../../src/acr/experiments/auxaudit/pitch_check.py), [note_range.py](../../src/acr/experiments/auxaudit/note_range.py) |
| Tests | [test_aux_audit_v12.py](../../tests/test_aux_audit_v12.py), [test_aux_audit_v121.py](../../tests/test_aux_audit_v121.py) |
| Setup receipts | [v1.2.1](../../reports/aux-audit-v1.2.1/setup-verification.json), [v1.2](../../reports/aux-audit-v1.2/setup-verification.json) |
| Result receipts | [AAM](../../reports/aux-audit-v1.2.1/aam), [jazznet](../../reports/aux-audit-v1.2.1/jazznet), [controls.json](../../reports/aux-audit-v1.2.1/controls.json) |
| Earlier audits | [AUX-AUDIT-v1](AUX_AUDIT_V1.md), [AUX-AUDIT-v1.1](AUX_AUDIT_V1_1.md) |

## 1. Why A8 changed

A8 in v1 and v1.1 asked PhatLavar to listen to excerpts and mark each label agree or disagree. PhatLavar cannot judge chords by ear, and no answer was ever entered. v1.2 replaces the listening with an automated check that asks whether the audio contains the notes its label names, more strongly than the same label shifted to any other pitch.

**Standing rule (PhatLavar, 23 December 2026): no step may need PhatLavar to listen or check by hand.** An outcome that cannot be settled automatically is recorded as inconclusive.

**v1.2 stopped before its gate.** It assumed (W2) that jazznet notes lie within MIDI 21–116. The implementer found that they go up to 133 and stopped. No control or score had been computed. v1.2 stays on record in that state.

**v1.2.1 leaves out the jazznet segments that the check cannot cover.** A segment is excluded if a note above MIDI 116 sounds in it (R1), and a whole clip is excluded if its MIDI has a number above 127 (R2).

| jazznet labelled segments | Segments | Hours |
|---|---|---|
| Before | 18,571 | 11.31 |
| Excluded by R1 | 1,730 | 1.02 |
| Added by R2 | 36 | 0.02 |
| Added by R3 (byte-identical twins) | 0 | 0 |
| **Excluded in total** | **1,766** | **1.04** |
| Remaining | 16,805 | 10.27 |
| Scored, after counting byte-identical audio once | 15,872 | – |

The exclusion is permanent and also applies to any later training list ([range_excluded.csv](../../reports/aux-audit-v1.2.1/jazznet/range_excluded.csv)).

## 2. Implementation and run

Both protocols were LOCKED by PhatLavar on 2026-12-23. Full texts: [appendix A](#appendix-a-locked-protocol-v12) and [appendix B](#appendix-b-locked-protocol-v121).

| Step | Record |
|---|---|
| Implementation | Commit `768080e`, tag `exp/aux-audit-v1.2.1` |
| Tests | 99 pass (v1.2: 28; v1.2.1: 16; v1.1: 20; v1 and notebook setup: 35); `tools/verify_structure.py` passes |
| Run | Started 15:29:50 (+07), after the config commit at 15:29:40; 809.9 s on local CPU, 6 workers (cap 60 min) |
| Results | Commit `32e12a4`. Its subject says "unverified" because the verifier ran afterwards |

Command: `.venv/Scripts/python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.2.1.json --stage pitch`

## 3. A8 results

A segment "wins" when its own label scores strictly higher than every shifted version with a different set of notes.

| Gate | Requirement | AAM | jazznet |
|---|---|---|---|
| P1, segments that win | ≥ 80% | 1,298/1,368 = **94.88%** | 15,853/15,872 = **99.88%** |
| P2, files flagged | ≤ 2% | 0/20 | 0/4,797 |
| P3, chord-clip groups flagged | 0 | n/a | 0 of 54 |
| **A8** | | **PASS** | **PASS** |

**Effect of the exclusion (reported, not gated).** If every excluded jazznet segment is counted as a loss, P1 is 15,853/17,603 = **90.06%** ([pitch_check.json](../../reports/aux-audit-v1.2.1/jazznet/pitch_check.json)).

The controls test the check itself:

| Control | Valid if | AAM | jazznet |
|---|---|---|---|
| K1, audio shifted by a known amount | ≥ 90% of files follow the shift | 20/20 | 200/200 |
| K2, labels swapped with wrong ones | P1 must fail | 4.3% win, fails as required | 6.3% win, fails as required |
| K3, GuitarSet train recordings as known-good audio (shared) | passes P1 and P2 | 918/947 = 96.94%; 0/112 flagged | same control |

A further 200 jazznet chord clips were shifted for report only; 99% followed the shift. K1 for jazznet used only files with notes within MIDI 26–110, so it shows sensitivity for that range only (rule R5).

No file is flagged. The losing segments are listed per dataset: 70 for [AAM](../../reports/aux-audit-v1.2.1/aam/disagreements.csv), 19 for [jazznet](../../reports/aux-audit-v1.2.1/jazznet/disagreements.csv).

### Verification

The result-verifier used its own scripts and imported only `acr.vocabulary`, for K3 label parsing. The four protocol notes, base configs, receipts and code hashes match their pins, and the run commit equals the tag. It also went over A0–A6:

| Check | AAM | jazznet |
|---|---|---|
| A0–A3 | pass (125.55 h) | pass (11.31 h) |
| A4 | passes the threshold; **mask not reproduced** (section 4) | pass (3,570/3,570 exact) |
| A5 | pass (MIDI 99.98%, audio 92.06%) | pass (30/30; on the verifier's own 300 clips, 859/860) |
| A6 | pass, 0 overlap | pass, 0 overlap |

A7 was verified on 22 December ([v1.1, section 8](AUX_AUDIT_V1_1.md#8-joint-a7-results-22-december-2026)) and was not replayed.

### Limits of the evidence

- The AAM audio covers 20 of 3,000 songs. The other 2,980 mixes are unchecked.
- For jazznet, the verifier rescored the audio of 519 of 8,824 files, not all of them.
- The labels come from the MIDI that rendered the audio. A pass shows that audio and labels belong together; it does not test an annotator's judgement.
- Some chords share the same notes (for example maj6 and min7). For these, a win confirms the notes, not the root.
- The check cannot confirm the bass note or inversion. It lists scattered single-clip errors below the 20% allowance but does not fail on them.

**Weakest evidence**, from the result-verifier's report of 23 December 2026:

AAM

- A4 clears its 80% threshold by only 1.6 points (81.60% without Demo).
- In roughly 36% of songs, less than 80% of label time fits the MIDI.
- The A5 audio check passes only when pooled (603/655 = 92.06%). Songs 0080, 0192 and 2828 score 78%, 63% and 59%. All 20 songs together give 95.1%.
- 58 of the 70 losing segments come from three songs: 2990 (26), 2720 (16) and 2828 (16). The most common winning shift is +5 (35 of 70), and 27 of the 70 have a label tone missing from the MIDI.

jazznet

- All 19 losing segments are high voicings (lowest note MIDI 91–94, top note 100–104): 16 maj7, 2 sus4 and 1 sus2. They lose by at most 0.016.
- The margin shrinks with register: the median is about 0.18–0.28 below MIDI 84 and about 0.08–0.10 above.
- It is one synthetic piano with many repeated renders.

### NOT verified

- A7 replay.
- A full audio rescore of jazznet.
- That no earlier, unrecorded run took place.
- Zenodo pages beyond the saved API JSON.
- The 2,980 AAM mixes.
- There is no `result-verification.json`, because the verifier was told not to edit reports. Its findings are transcribed here from its handoff note.

## 4. AAM: an error in A4

The result-verifier found this error, and the main session confirmed the code path.

A4 compares each label with the notes in the song's MIDI. The locked rule leaves out drums and melody. However, 2,003 of the 3,000 songs also ship a file `<id>_Demo.mid`, a mixdown that contains the drums and melody. `instruments.txt` does not list the Demo files, so [aam.py](../../src/acr/experiments/auxaudit/aam.py) gives them the role "unknown" and keeps them.

| A4 for AAM | Requirement | Receipt (Demo kept) | Verifier (Demo left out) |
|---|---|---|---|
| Labels that fit the MIDI | ≥ 80% | 82.34% | 81.60% |
| Hidden extensions (a sustained 6, b7 or 7 under a maj/min label) | mask at ≥ 5% | 19.15% | 0.10% |
| Outcome | | pass, with a root+triad-only mask | pass, no mask |

With the Demo files in, the verifier reproduces the receipt exactly.

**The main session's own check.** "Demo" is the only track name not listed in `instruments.txt` across all 3,000 songs. In a seeded sample of 60 Demo songs, all 60 drum tracks and all 111 melody tracks had at least 90% of their note onsets in the Demo file.

- **Decision: ADMIT** with full maj/min labels, as a candidate, after the correction run below.
- The old receipts are unchanged, including [content.json](../../reports/aux-audit/aam/content.json) and the v1.2.1 [checks.json](../../reports/aux-audit-v1.2.1/aam/checks.json), which copies the A4 mask.
- The locked v1.2 text quotes 82.3% as part of its reason for the 80% bar in P1. It is left as locked.
- In the same `content.json`, the hidden-extension rate of 0.0 under `diagnostic_any_overlap_not_gating` is hard-coded in the code. It was not measured. The v1.2.2 receipt writes null, "not measured".

### Correction run: `aux-audit-v1.2.2`

LOCKED by PhatLavar on 2026-12-23 ([appendix C](#appendix-c-locked-note-v122)). The run makes the code follow the locked v1 rule by skipping the Demo files. No rule or threshold changed. It is a correction, not a blind test: the verifier's figures were known before the run, and the note says so.

| Item | Record |
|---|---|
| Code | Commit `3194040` = tag `exp/aux-audit-v1.2.2`; [aam_content.py](../../src/acr/experiments/auxaudit/aam_content.py), [config](../../configs/auxaudit/aux-audit-v1.2.2.json), [tests](../../tests/test_aux_audit_v122.py) |
| Results | Commit `494e6a7`; [content.json](../../reports/aux-audit-v1.2.2/aam/content.json), [checks.json](../../reports/aux-audit-v1.2.2/aam/checks.json) |
| Tests | Full suite: 334 tests OK (main session) |
| Demo files skipped | 2,003, in 2,003 songs; no other track name is unlisted |
| Exact + superset (≥ 80%) | **81.60%**, pass |
| Hidden extensions (mask at ≥ 5%) | **0.10%**, no mask |
| With melody included (reported) | 82.02% fit, 3.86% hidden |

The result-verifier recomputed A4 on all 3,000 songs with its own code. All class seconds match the receipt to 0.001 s. A0–A3 and A5–A8 are carried over from their receipts.

### The label time that does not fit (report only)

18.40% of AAM's label time does not fit the chord and bass tracks. "Sounds" here means for at least half of the segment. From the result-verifier:

- **The third is absent in 17.32% of label time.** This is the note that separates maj from min. In 8.67% it never sounds; in 8.65% it sounds for less than half the segment.
- **The opposite third contradicts the label in 0 segments.**
- **maj and min are alike:** 18.49% and 18.29% unmatched.
- **It is concentrated:** 403 songs are at least 50% unmatched. They hold 49% of the unmatched time and 13% of all label time.

In these places the label is unsupported by the chord and bass tracks; it is not shown to be wrong.

### NOT verified for v1.2.2

- The effect on training.
- The audio of the 2,980 songs whose mixes were not downloaded (MIDI only).
- A0–A3 and A6–A8 were read from receipts, not rerun.
- The MIDI parser was not cross-checked against a third-party library.
- That no earlier, unrecorded run took place.
- There is no `result-verification.json`, because the verifier was told not to edit reports.

## 5. jazznet: two masks and one grouping rule

`checks.json` names only the first mask. Both apply:

1. **Note range.** Only labelled segments with all notes within MIDI 21–116; everything in `range_excluded.csv` becomes X.
2. **Silence, from v1's A5 rule.** Frames before the first onset or below −40 dB become X. This is about 3.15 h of the 11.31 h, measured before the range exclusion ([timing.json](../../reports/aux-audit-v1.1/jazznet/timing.json)). The hours left after both masks have not been computed.

**Any split must group by audio hash.** All 1,602 groups of byte-identical clips span more than one group key, so the A6 key (type, mode, inversion) does not keep identical audio together.

## 6. Notes for the later training protocol (nothing decided, nothing trained)

- **High notes.** NNLS covers about MIDI 21–104, so notes above about 104 give teacher F no input. The training cap should be about 104 or lower, below the 116 used in this check. The NNLS range was supplied by the main session and was not checked against a receipt.
- **One NNLS recipe for all sources.** The current F used rollon 1; A7 used rollon 0.
- **Single-chord clips** may teach F that chords never change. Two candidate directions, each compared with a control F on the same real dev set:
  - (a) mix clips into song batches at a small fixed ratio, with loss only on sounding frames;
  - (b) pretrain on clips, then fine-tune on songs.
- **AAM label time without support (open option, undecided):** whether to leave out or down-weight the unsupported spans or the 403 songs in [section 4](#the-label-time-that-does-not-fit-report-only).

**Direction confirmed by PhatLavar on 23 December 2026:** teacher F keeps NNLS24 chroma and the agreed architecture. The work now is to gather enough accessible datasets. The student is deferred.

New dataset candidates are in the [F auxiliary-data plan](F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--23-december-2026).

## 7. Next action

PhatLavar reviews the draft audit protocol for SECD strict and isolated-guitar-chords, which is being written.

No training is authorized.

## Appendix A: locked protocol v1.2

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v1.2.md` (sha256 `b2ce59ee4a4a6b704a6680234fc7c6e310840cc383e79398d1549d2c375792df`, pinned in the v1.2.1 config). Only the title line is dropped and heading levels are shifted. Not edited after results.

Stage 01 (protocol-designer), 2026-12-23, for PhatLavar. **Status: LOCKED by PhatLavar on 2026-12-23.** The locked notes v1 (`6383ee3a…c1b1`) and v1.1 (`8c71538e…cd6e`) are unchanged. I had no shell, so I did not run git status; the caller's snapshot shows main clean at `5eda3da`.

**Why.** PhatLavar, the A8 listener (v1 D6), said on 2026-12-23 that they are not trained enough in music to judge agree/disagree. No A8 answer was ever entered. One gap remains without A8: A4 compares label with MIDI and A5 compares onset times, but nothing compares the **pitch content of the audio** with the label.

**Question.** Does the audio of AAM (tinyAAM) and jazznet carry the pitch classes its labels name, better than the same labels transposed?
**Anti-claim.** "It passes because the check cannot fail." Injected errors must be caught (K1, K2) before a pass counts.

**Honesty limit.** This changes a locked criterion, so it needs this new identity and lock. It was written after the A0–A7 receipts were seen, but before any A8 answer and before any result of this check. No other check or threshold changes, and AAM and jazznet A0–A7 are not re-decided.

#### 1. Run identity

| Item | v1.2 |
|---|---|
| ID / tag / config | `aux-audit-v1.2` / `exp/aux-audit-v1.2` / `configs/auxaudit/aux-audit-v1.2.json` (pins the sha256 of all three notes and of the v1 and v1.1 configs) |
| Outputs | `reports/aux-audit-v1.2/{aam,jazznet}/{pitch_check.json, segments.csv, disagreements.csv, checks.json}`, `reports/aux-audit-v1.2/controls.json`. No new path segment is named `aux` |
| Data | AAM: 20 tinyAAM mixes, 1,368 encodable segments. jazznet: 18,571 encodable segments (3,570 chord clips, 15,001 progression chords, v1.1 labels). Guitar-TECHS stays REJECT and is not run |
| Order | Synthetic-tone tests → smoke on real files that prints **time and shapes only, no scores** → tag → controls and gate in one run. Refuse to overwrite |
| Compute | Local CPU, one process pool over files. No download, Kaggle or listening. Cap 60 min wall time (choice); if the smoke extrapolates above it, stop and report |

#### 2. Measurement (fixed, no tuning, so no calibration set)

| Step | Rule | Source |
|---|---|---|
| Crop | Labelled span, 50 ms removed at each end, edges snapped inward to the 512-sample hop. The feature is computed on the crop only, so neighbouring chords cannot leak in | A5 tolerance reused |
| Silence | Drop frames below −40 dB re file maximum; chord clips also drop frames before the first detected onset | v1 A5 mask reused |
| Feature | `librosa.feature.chroma_cqt` 0.11.0 at the native rate, channel mean, hop 512, 36 bins/octave, `norm=None`, **`fmin` = A0 (27.5 Hz), `n_octaves` = 8**. Magnitude, not power, so one loud note does not dominate | Pinned library. The default (C1, 7 octaves) would miss the top jazznet notes |
| Tuning | **`tuning=0.0`** (A440). The default estimates it per call, which is unstable on 1–3 s crops | Choice: both sets are synthesized. Up to about ±50 cents still falls in the right bin |
| Segment vector | Mean over kept frames, L1-normalised to 12 values `c` | Choice |
| Score | `S_k` = sum of `c` over the label's pitch classes moved up by k semitones, k = 0..11 | Binary template matching; standard method, no paper read for this note |
| Win | `S_0` is strictly greater than `S_k` for every k whose pitch-class set **differs** from the label's. A tie (1e-9) or a segment with no kept frame is a loss. No margin is required; margins are reported | Choice: a margin would need tuning |
| Symmetric chords | aug has 4 distinct sets and dim7 has 3, so chance is 1/4 and 1/3 instead of 1/12 | Arithmetic |
| Shared sets | A win on aug, dim7, maj6/min7, min6/hdim7 or sus2/sus4 verifies the **set, not the root**. Reported as a separate stratum | Arithmetic |
| Duplicates | Byte-identical audio with the same label set counts once. Byte-identical audio with different sets is listed | v1.1 doc §5 (1,602 groups) |

#### 3. Gate (per dataset)

| ID | Level | Fails if | Source |
|---|---|---|---|
| P1 | Segment | Win share < **80%** of scored segments | A8's 8/10. For AAM, A4 already shows only 82.3% of label seconds fully present in the MIDI, so a higher bar is not defensible |
| P2 | File (AAM songs; jazznet progression clips with ≥ 2 scored chords) | More than **2%** of files are flagged. Flagged = some k ≠ 0 with a different set sequence has a larger summed `S_k` than k = 0. For AAM's 20 songs this means zero allowed | A2's 2% bad-file limit; the 2-chord minimum is a choice |
| P3 | jazznet chord clips, grouped by (mode, inversion) and by root name | Any group is flagged by the P2 rule | Choice: catches a systematic naming or transposition error |

Reported, not gated: win share by quality, inversion, octave and stratum, and the best-shift histogram (overtones should appear as +7 or +5).

#### 4. Controls and outcome

| ID | Control (seed 20261223) | Valid if |
|---|---|---|
| K1 | **Known transposition of the audio itself**: resample by k semitones, k drawn from −5..+6 without 0, label times rescaled. All 20 AAM songs; 200 jazznet progression clips from the P2 pool. (200 chord clips are report only) | ≥ 90% of files show a best shift that moved by exactly k relative to the same unshifted file, up to symmetry (A5's 90%, a judgement call) |
| K2 | **Wrong pairing**: every label replaced by one from another file of the same type whose pitch-class set differs | The corrupted dataset **fails** P1 |
| K3 | **Known-good real audio**: GuitarSet train `comp` recordings (120 local files, performed chord layer, encodable segments; protected player 04 never read) | Passes P1 and P2 |

| Result | A8 status | Consequence |
|---|---|---|
| P1–P3 hold, K1 and K2 valid | pass | AAM → ADMIT-WITH-MASK (root+triad), jazznet → ADMIT, each only as a *candidate*, after the result-verifier. Flagged files are excluded from any later training list |
| Any of P1–P3 fails, K1 and K3 valid | fail | REJECT, recorded. No retry without a new reason |
| Anything else | **inconclusive** | Neither admitted nor rejected. No parameter change without a new lock |

K1 and K2 show that the check can see errors, so a pass needs them. K3 shows that it does not reject good audio, so a REJECT needs it. Relabelling alone would not be a control: moving the label by k is the win test itself.

**v1 clause "any disagree left unexplained" is retired.** Overtones, melody and drums will make some correct labels lose. Every losing segment goes to `disagreements.csv` (label, best shift, `S_0`, best `S_k`, reason) and needs no written explanation.

#### 5. What it can and cannot show

- **Can:** wrong file pairing, a transposed render, label times pointing at the wrong chord, at the rates gated above.
- **Cannot:** the root for shared sets; bass or inversion; a wrong quality on the right root; relative major/minor confusion with confidence; scattered single-clip errors below 20% (listed only).
- **Circular by design:** the labels derive from the MIDI that rendered the audio. This tests rendering and pairing, not annotation judgement.
- **AAM scope:** audio covers 20 of 3,000 songs. The other 2,980 mixes stay unchecked.

#### 6. Existing A8 artefacts and code

- Both `listening.csv` files, `listening-session.csv` and the excerpts stay **unanswered, as a record**. v1 and v1.1 `checks.json` keep A8 "pending" and are never edited.
- v1.2 `checks.json` copies A0–A7 with the sha256 of each source receipt and adds the new A8.
- **Code trap:** `decide()` in `amend.py` knows only "fail" and "pending", so an "inconclusive" A8 would fall through to ADMIT. v1.2 must handle and test it. `common.load()` also rejects any protocol other than v1 and v1.1.

#### 7. Decisions for PhatLavar

| ID | Decision | Recommendation |
|---|---|---|
| D1 | Replace A8 for AAM and jazznet with this check, as v1.2 | Yes |
| D2 | Feature and scoring rules in §2, with no tuning and no margin | Yes |
| D3 | P1 at 80% for both datasets | Yes. It is lenient for jazznet, whose labels match its MIDI exactly; P2 and P3 compensate |
| D4 | P2 at 2% and P3 at any flagged group | Yes. Risk: overtones could flag good low-register clips. The alternative, 5%, would let one bad AAM song through |
| D5 | Controls K1–K3 and the inconclusive outcome | Yes, including K3 on GuitarSet train |
| D6 | Retire the "unexplained disagree" clause; exclude flagged files later | Yes |
| D7 | Keep the old A8 sheets unanswered as a record | Yes |
| D8 | Make this the default A8 for later datasets (SECD, isolated-guitar-chords) | Yes in principle, locked per dataset. Their labels are not from MIDI, so it tells more there. Single-chord clips need a P3-style grouping, and real recordings need a tuning rule |

#### 8. Assumptions, blockers, NOT verified

| ID | Assumption | Status |
|---|---|---|
| W1 | Both datasets are rendered at A440 | Not verified; a large detuning would show as a failure |
| W2 | jazznet notes lie within A0–G#8 | Not verified; the implementer checks MIDI extremes before tagging and stops if not |
| W3 | GuitarSet's performed layer is good enough as "known good" | Sheet-informed and semi-automatic per repo code; a K3 failure blocks a REJECT, not a pass |

Blockers: none. Archives, unpacked tinyAAM, GuitarSet audio and annotations, and librosa are local.
Read: both locked notes, AUX_AUDIT_V1_1.md, the AAM and jazznet receipts, v1/v1.1 configs, `signal`, `labels`, `midi`, `progression`, `aam`, `jazznet`, `amend`, `common`; the installed librosa source for `chroma_cqt` and parts of `cqt`.
Not read: papers on chord templates or overtones; the AAM and jazznet papers. No web search. The overtone expectations are general knowledge.
NOT verified: run time, number of progression clips with ≥ 2 scored chords, unique count after deduplication, git status, sha256 of the locked notes. No result of this check was computed or seen.
Skill: `experiment-plan` (claim, anti-claim and control framing only).

#### Lock

LOCKED by PhatLavar on 2026-12-23 ("Duyệt, miễn là tôi không phải tự tay kiểm tra thủ công"). Decisions:

- D1–D8: accepted as recommended in §7.
- Added condition: no step may need PhatLavar to listen or check by hand. An outcome that cannot be settled automatically is recorded as inconclusive; it is not passed to a human listener.
- D8 is a default in principle; each later dataset still needs its own lock.

## Appendix B: locked protocol v1.2.1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v1.2.1.md` (sha256 `5b495405b5038fcd5977c0c9bb5c3727344a97ae4173fb6e40ae3447fe4a9601`, pinned in the v1.2.1 config). Only the title line is dropped and heading levels are shifted. Not edited after results.

Stage 01 (protocol-designer), 2026-12-23. **Status: LOCKED by PhatLavar on 2026-12-23.** It amends v1.2 (`b2ce59ee…92df`). The v1, v1.1 and v1.2 notes are unchanged. Every v1.2 rule and threshold not named here stays.

**Why.** v1.2 assumed that jazznet notes lie within MIDI 21–116 (W2). They span 22–133. The implementer found this from MIDI alone and stopped. No control, gate or score has been computed or seen.

**Question and anti-claim:** as in v1.2, but for jazznet the answer now covers only chords whose notes all lie within MIDI 21–116.

#### 1. Range rule (jazznet only; AAM unaffected)

| ID | Rule | Reason |
|---|---|---|
| R1 | An encodable segment becomes **X** if any MIDI note above **116** sounds during its labelled span. | 116 (G#8, 6,645 Hz) is the top of v1.2's locked feature. |
| R2 | If a clip's MIDI has any note number above **127**, the **whole clip** becomes X. | MIDI data bytes stop at 127. How the renderer read such a file is unknown, and one bad byte could also affect later notes. |
| R3 | If one member of a byte-identical group (same audio, span and set) is excluded, all are. Exclusion runs before deduplication. | Otherwise a twin could bring the same audio back. |
| R4 | The exclusion is **permanent**: it applies to this check and to any later training list. It is written to `range_excluded.csv` (key, highest note, rule). | An unchecked label must not be admitted. |

**Why 116 and not another bound**

| Bound | Verdict |
|---|---|
| 119 (last fundamental below the 8 kHz Nyquist) | The audio can carry notes 117–119, but the locked feature cannot see them. Those segments would be admitted unchecked, or the feature would have to change. |
| 108 (top piano key, C8) | Stricter, but notes 109–116 are both in the audio and visible to the check, so there is no measurement reason to drop them. |

**Effect on the gates**

| Item | Rule |
|---|---|
| P1 | Scored on the remaining segments. |
| P2 | A progression clip left with fewer than 2 scored chords leaves the P2 pool. Its remaining chord still counts in P1. The number of such clips is reported. |
| P3 | All 54 groups (42 mode × inversion, 12 roots) must still exist, otherwise A8 is inconclusive. From clip names, assuming close-position chords, each mode × inversion group keeps at least 74 of 85 clips, so none should empty. |
| Outcome | If jazznet passes, it is **ADMIT-WITH-MASK** (notes within MIDI 21–116) instead of v1.2's ADMIT, still only a candidate. |

**Counts**

| Quantity | Value |
|---|---|
| Segments with a note above 116 / 119 / 127 (implementer) | 1,730 / 1,126 / 159 of 18,571 (9.3% / 6.1% / 0.9%), in 1,087 of 9,446 scored clips |
| Hours removed by R1 | About 1.0 h of 11.31 h. My estimate: 2 s per progression chord, 3 s per chord clip |
| Extra segments removed by R2 and R3 | Not counted yet; the implementer counts them before the tag |
| Hours left, worst case for R1 + R2 | **At least 8.7 h**, even if all 1,141 clips with a note above 116 were dropped whole (at most 8 s of labels each). R3 is not in this bound |
| v1 A3 minimum (1 h encodable) | Holds by a wide margin; the exact figure is recomputed before the tag. Below 1 h means stop |

**Could this favour the dataset? Yes.** The excluded chords are the ones most likely to lose, because their top notes are missing or invisible, so P1 will probably be higher than under v1.2 as written. If all 9.3% would have lost, 80% on the remainder would equal about 72.5% on the full set. Three things limit this: the rule was written before any score and rests on MIDI and the locked feature; the same chords also leave any training list; and `pitch_check.json` must report, ungated, the P1 share with every excluded segment counted as a loss.

#### 2. Implementer's readings (10, plus one status line)

| Reading | Verdict |
|---|---|
| P3 counts duplicates once **within each group** | Confirm. Counting once overall would thin a group because of a clip filed under another name. |
| K3 has **112** GuitarSet recordings, not 120 | Confirm. The other 8 have no encodable segment. The 2% limit allows 2 flagged files either way. |
| K1 and K2 judged **per dataset**, K3 shared, no P3 for AAM | Confirm. One dataset's controls must not validate the other. |
| 60-minute cap recorded, not enforced | Confirm. v1.2 only requires a stop if the smoke extrapolates above 60; it gave 15.9. The workload only shrinks, so the smoke is not repeated. |
| Crop frames; channel mean and first onset; P2 file minimums; best-shift tie rule; K2 draw; K3 split; checkout check | Confirm, no change. |
| **K1 file draw** | **Change (R5).** K1 moves audio by −5 to +6 semitones, so a note above 110 or below 26 can leave the feature's range. K1 could then fail for the same reason as W2. Draw the 200 progression clips, and the 200 report-only chord clips, only from files whose scored segments contain notes within **26–110**. Fewer than 200 available means stop before the tag. K1 then shows sensitivity for that range only. |
| **Flagged-file list** (found in the code, not in the readings) | **Fix (R6).** The P2 pool drops byte-identical twins, so `files_excluded_from_later_training` would miss the twins of a flagged file. List them too. No gate changes. |

#### 3. No listening or hand-checking

Every step above is computed. Anything that cannot be settled automatically is recorded as inconclusive. PhatLavar only locks this note and reads the result.

#### 4. Run identity

**New ID `aux-audit-v1.2.1`**, tag `exp/aux-audit-v1.2.1`, config `configs/auxaudit/aux-audit-v1.2.1.json` (pins all four notes), outputs in `reports/aux-audit-v1.2.1/`. RULES 2 asks for a new identity when a condition changes. Reusing v1.2 would also suggest that its locked rules ran as written. v1.2 stays on record as "stopped before the gate, W2 failed", and its `setup-verification.json` is not edited.

**Before the tag:** add tests for R1–R6; replace the W2 stop with a check that every scored jazznet segment lies within 21–116; make the `pitch` stage refuse the v1.2 config; record the exact excluded counts and hours. If the R1 count differs from 1,730, the rule stands and the reason is recorded.

#### 5. Decisions for PhatLavar

| ID | Decision | Recommendation |
|---|---|---|
| E1 | Exclude jazznet chords with a note above 116, permanently (R1, R3, R4) | Yes |
| E2 | Exclude the whole clip when a note number is above 127 (R2) | Yes. Stricter than first proposed, small cost |
| E3 | A jazznet pass becomes ADMIT-WITH-MASK, with the "all excluded lose" share reported | Yes |
| E4 | Confirm the implementer's readings, with the twin-list fix (R6) | Yes |
| E5 | Draw K1 files only from notes within 26–110 (R5) | Yes. This is the one change to a v1.2 control. Without it, K1 may fail for a range reason and leave jazznet inconclusive |
| E6 | New ID `aux-audit-v1.2.1` | Yes |

**Blockers:** none beyond this lock.
**NOT verified:** exact hours; R2 and R3 counts; how the 1,730 was computed (the script is not in the repo code); close-position voicing; size of the K1 26–110 pool; AAM's own note range; git status (no shell; the caller's snapshot shows only the implementer's uncommitted v1.2 files). No papers read, no web search, no skill used.

#### Lock

LOCKED by PhatLavar on 2026-12-23 ("Duyệt đi!"). Decisions:

- E1–E6: accepted as recommended in §5.
- Checked by the main session from MIDI only, before the lock: 4,512 of 5,876 progressions-small clips have all notes within 26–110, so the K1 pool holds at least 200.

## Appendix C: locked note v1.2.2

Copied word for word from the gitignored note `.claude/handoff/00-aam-a4-correction.md` (sha256 `569ee889761da1b16e9427057535e54dc4747a6cdf029ecf5e4ee0ef9a91840a`). Only the title line is dropped. Not edited after results.

LOCKED by PhatLavar on 2026-12-23 ("Duyệt, sửa A4 đi"). Written by the main session. This corrects code to match the locked v1 A4 rule. It changes no rule or threshold.

**Error.** v1 A4 excludes drums and melody. 2,003 of 3,000 AAM songs also ship `<id>_Demo.mid`, a mixdown that contains both. `Demo` is not in `instruments.txt`, so `aam.py` gave it role "unknown" and kept it.

**Correction.** A4 skips `Demo` files in every variant: gating, melody-included and any-overlap. Any other unlisted track name stops the run. All else in A4 stays as in v1 (0.01 s grid, >= 50% of the segment, all 3,000 songs).

**Decision, fixed before the corrected code runs (v1 thresholds):**
- exact + superset < 80% of labelled seconds: A4 fails, AAM is REJECT.
- otherwise, hidden-extension rate >= 5%: the root+triad-only mask stays, AAM is ADMIT-WITH-MASK.
- otherwise: no mask, AAM is ADMIT with full maj/min labels (candidate, after the result-verifier).

**Disclosure.** The result-verifier already measured this with its own code: 81.60% and 0.10%. The run is a correction, not a blind test.

**Other checks.** A0-A3 and A5-A8 are carried from their receipts, by hash. No old receipt or config is edited.

**Diagnostic.** The any-overlap diagnostic's hidden rate was hard-coded to 0.0. Write null, "not measured".

**No manual step** for PhatLavar.
