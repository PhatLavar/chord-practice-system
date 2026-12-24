# AUX-AUDIT-v2: SECD strict and isolated-guitar-chords (`aux-audit-v2`)

[Vietnamese](AUX_AUDIT_V2-VIE.md)

> **SECD, 24 December 2026:** the re-audit [AUX-AUDIT-v2.2](AUX_AUDIT_V2_2.md) supersedes this document as the current state of SECD: ADMIT-WITH-MASK, candidate, with a known label error from mis-pitched source notes. The INCONCLUSIVE result below stays on record. isolated-guitar-chords is unchanged.

**Status (24 December 2026): complete. A7 passed for both datasets, and the result-verifier checked A0–A8.** isolated-guitar-chords is admitted as a candidate; SECD strict is not admitted. Nothing is trained, and this document authorizes no training.

| Dataset | A0–A3 | A4 | A5 | A6 | A7 | A8 | Decision |
|---|---|---|---|---|---|---|---|
| isolated-guitar-chords | pass | **not applicable** (not a pass) | pass, 1.030 h | pass | pass | **pass** | **ADMIT-WITH-MASK** (candidate, train side only) |
| SECD strict | pass | pass | pass, 2.505 h | pass | pass | **INCONCLUSIVE** (control K4 invalid) | **INCONCLUSIVE**, not admitted |

| Item | Path |
|---|---|
| Config | [aux-audit-v2.json](../../configs/auxaudit/aux-audit-v2.json) |
| Code | [v2_audit.py](../../src/acr/experiments/auxaudit/v2_audit.py), [v2_pitch.py](../../src/acr/experiments/auxaudit/v2_pitch.py), [v2_decide.py](../../src/acr/experiments/auxaudit/v2_decide.py); readers in [data/auxaudit/](../../src/acr/data/auxaudit/) |
| Tests | [test_aux_audit_v2.py](../../tests/test_aux_audit_v2.py) |
| Notebook (A7) | [a03_aux_nnls_probe_v2.ipynb](../../notebooks/auxaudit/a03_aux_nnls_probe_v2.ipynb) |
| Receipts | [SECD](../../reports/aux-audit-v2/secd), [isolated-guitar-chords](../../reports/aux-audit-v2/isolated-guitar-chords), [k3.json](../../reports/aux-audit-v2/k3.json), [setup](../../reports/aux-audit-v2/setup-verification.json) |
| Commits | `e3196b8` (code, tag `exp/aux-audit-v2`), `2716ccd` (results), `ed7c6c1` (a03 manifest hash), `e64f826` (A7 import and final decisions) |

## 1. Question and datasets

For each dataset: do the files, labels, labelled time spans and audio pitch meet the project's standard, so that it may later be proposed as training data for teacher F?

- **SECD strict:** 13,266 clips of about 2 s, made by adding recorded string notes together. 8 chord qualities. Licence CC BY 4.0.
- **isolated-guitar-chords:** 780 clips: 744 of one player on one real guitar (maj and min only), 30 GarageBand clips and 6 noise clips. Licence CC BY 4.0 per its card. Two public questions to its author about recording rights have no reply (checked 2026-12-23).

**Both are for the train side only, never for scoring F.** SECD reuses the same source notes across clips, and isolated-guitar-chords has a single player and guitar.

## 2. Rules

Both notes were LOCKED by PhatLavar on 2026-12-23. Full texts: [appendix A](#appendix-a-locked-protocol-v2) and [appendix B](#appendix-b-locked-amendment-v21). In short:

- **Labels:** SECD clips whose sound fits two chord names are dropped (L2). In isolated-guitar-chords, the GarageBand and noise clips are dropped (L4, L5).
- **Time span:** a label counts only from the first detected onset, on frames at or above −40 dB. For SECD it also stops when the shortest note ends. Everything else is X (ignored), never "no chord".
- **Tuning (S5):** a clip measured more than 33 cents out of tune is dropped.
- **Pitch check (A8):** as in [v1.2.1](AUX_AUDIT_V1_2.md), plus two additions. P4 repeats the test on each half of the span. K4 tests whether the tuning estimator works.

### Amendment v2.1

v2 also dropped the first half of slowly strummed guitar clips, chosen by file number from the dataset card. PhatLavar decided to keep them as normal clips. Reasons recorded in the note:

- A public project whose author listened to the files reports that the card's list does not reliably match them.
- `Test/Bm` is numbered differently from the other folders.
- None of the three public projects whose preprocessing was read drops the first half.

Known cost: slowly strummed clips keep their first moments, when not every note sounds yet.

### What was known in advance

- v2.1 was decided before any score, but after a strum-timing measurement that turned out to be unreliable.
- That isolated-guitar-chords would pass A3 (1.167 h) was known before the lock.
- That SECD has 0 L3 disagreements was known before the run ([setup receipt](../../reports/aux-audit-v2/setup-verification.json)).
- The A5 floor of 0.5 h is not a blind test: rough hours were estimated before the lock.

## 3. Results

| Check | Requirement | SECD | isolated-guitar-chords |
|---|---|---|---|
| A2, files | ≤ 2% bad | 13,266, 0 bad | 780, 0 bad |
| A3, hours with a label | ≥ 1 h | 6.239 h | 1.167 h |
| A4, label against notes | ≥ 80% | 13,266/13,266 exact | **not applicable**: no note data |
| A5, hours after all masks | ≥ 0.5 h | 2.505 h, 10,528 clips | 1.030 h, 735 clips |
| A6, matches with GuitarSet or SWD | 0 | 0 | 0 |
| A7, NNLS probe (rollon 0) | no failure | 10/10 | 10/10 |
| P1, label beats every shift | ≥ 80% | 10,002/10,528 = 95.00% | 717/735 = 97.55% |
| P3, groups flagged | 0 | 0/36 | 0/48 |
| P4, first half | ≥ 80% | 10,042 = 95.38% | 716 = 97.41% |
| P4, second half | ≥ 80% | 8,466 = **80.41%** | 710 = 96.60% |

SECD passes the second half of P4 by only 43 clips (8,423 needed).

| Control | Valid if | SECD | isolated-guitar-chords |
|---|---|---|---|
| K1, audio shifted by a known amount | ≥ 90% follow | 194/200 | 200/200 |
| K2, wrong labels | P1 must fail | 7.98% win, valid | 4.63% win, valid |
| K3, GuitarSet train (shared) | passes P1, P2 and P4 | 918, 909 and 884 of 947 (P1, P4 first, P4 second); 0/112 flagged; valid | same control |
| K4, audio detuned by a known amount | ≥ 90% measured correctly | **174/200 = 87.0%, INVALID** | 188/200 = 94.0%, valid |

**Report only: file numbers that the card calls slow strums.**

| isolated-guitar-chords | Clips | First half | Second half |
|---|---|---|---|
| Numbers the card calls slow | 166 | 98.19% | 97.59% |
| All other numbers | 569 | 97.19% | 96.31% |

This is consistent with dropping the mask. It does not prove that those clips are slow strums.

### A7 on Kaggle

PhatLavar ran a03 and returned the ZIP (sha256 `e94035fcf6816cf67d76d10fbbfc9c5b173a5303e8d3993054247c749dc092ef`). Receipts: [SECD](../../reports/aux-audit-v2/secd/nnls_probe.json), [isolated-guitar-chords](../../reports/aux-audit-v2/isolated-guitar-chords/nnls_probe.json).

- The gate uses rollon 0: 10 of 10 clips extracted for each dataset. The same clips also passed with rollon 1 (F's recipe), which is report only.
- All 40 rows are finite and non-negative, with 24 columns and a frame difference of 0. The verifier recounted the expected frames.
- **What 10 clips cannot show:** with 0 failures in 10, a true failure rate of up to about 26% per dataset is still possible at 95% confidence.

**For any later cache protocol.** The rollon 1 transform file has hash `f93d582b…` on Kaggle and `a5c362ec…` in F's local caches. The text is the same; only the line endings differ (LF and CRLF). A pin must allow for both.

## 4. Decisions

- **isolated-guitar-chords: ADMIT-WITH-MASK.** Candidate only, train side only: 735 clips, 1.030 h, with the rules of section 2 as the mask. A4 stays not applicable. This does not authorize training.
- **SECD: INCONCLUSIVE, not admitted.** A0–A7 pass and the gates hold, but control K4 is invalid (87.0%, needs 90%).

The result-verifier found no code error. The audio moved by the applied amount in 200 of 200 SECD clips, but the locked tuning estimator misjudged 26 of them. S5 uses the same estimator, so which SECD clips S5 removes (224 here) is also uncertain.

## 5. Limits

- The check cannot confirm the root of aug, min7 or hdim7 chords, the bass note, or that every note sounds to the end of the span.
- Duplicate checks use hashes, so they find exact copies only.
- isolated-guitar-chords covers only maj and min, from one player and one guitar.

### NOT verified

- A7 chroma values: they were not returned, and there was no Linux replay. The finite, non-negative and extraction flags are self-reported by the run.
- NNLS extraction on the clips outside the probe.
- The hours with the NNLS window fully inside the span (receipts: 1.418 h for SECD, 0.935 h for isolated-guitar-chords).
- Decoded samples of SWD.
- GuitarSet player 04 beyond file hashes.
- The receipt's K2 draw.
- The verifier sampled the span, tuning and pitch rescoring: 600 + 200 clips for spans and tuning, 400 + 200 for the rescore. Only the SECD second half was rescored completely.
- There is no `result-verification.json`, because the verifier was told not to edit reports.

## 6. Next step

PhatLavar decides on:

- (a) downloading more AAM mixes;
- (b) a separate training protocol for F.

No training or download is authorized yet.

## Appendix A: locked protocol v2

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v2.md` (sha256 `47801ebcc1cf9239890b7675f9bfd98191ec8867352d11b3ec98412dd1d6c8bf`). Only the title line is dropped and heading levels are shifted. Not edited after results.

Stage 01 (protocol-designer), 2026-12-23, for PhatLavar. **Status: LOCKED by PhatLavar on 2026-12-23.** Audit only: no training, no download, no listening or hand-checking. Notes v1, v1.1, v1.2 and v1.2.1 are unchanged. Every v1/v1.2.1 rule and threshold not named here applies as written; new ones are marked **NEW**.

**Question.** For each dataset, do the files, labels, labelled time spans and audio pitch meet the project's standard, so that it may later be proposed as training data for teacher F (N + 12 x 14)?
**Anti-claim.** "It is fine because the card says so", or "it passes because the check cannot fail."

**Honesty limit.** I read file names, sizes, cards and the published example rows. I computed no score and decoded no audio. Prior evidence: neither dataset has been audited (survey only, `F_AUXILIARY_DATA_PLAN.md`).

#### 1. Facts on disk that shape the rules

| Dataset | Fact | Consequence |
|---|---|---|
| SECD | 13,266 clips: triads 4,586 (maj 1,073, min 1,070, dim 1,063, aug 1,380), sevenths 8,680 (7 2,166, maj7 2,172, min7 2,180, m7b5 2,162) | Expected counts for A2 |
| SECD | The audio ZIPs also hold `__MACOSX/._*.wav` entries, which are not audio | Drop them before pairing, or A2 fails for a false reason |
| SECD | The CSVs inside the audio ZIPs are superseded; the README names the `*_metadata.zip` files as authoritative | Read only the metadata ZIPs |
| SECD | Augmented clips come in threes: the same three source codes are filed as, for example, Caug, Eaug and G#aug | Same sound, three labels: see L2 |
| SECD | File names use only arco-normal, plus a small non-vibrato part. No plucked, trill or glissando clips. No pitch code above MIDI 104 | No technique mask needed; the note-range rule should remove nothing |
| SECD | The clip is a plain sum of notes, each cut or zero-padded to 2.0 s (paper). In the 8 published strict examples the shortest note lasts 0.49–1.12 s | Much of each clip holds only part of the chord |
| Isolated | 744 clips of a real Fender (24 folders x 25 train + 6 test) **and 30 GarageBand clips** (`Am` and `E` only: acoustic, classic clean, hard rock). The card mentions only the Fender | See L4 |
| Isolated | Train `Bm` files are named `Hm` (German spelling); train `A#m` files are named `_test_` | The folder is the label; the file name is only a cross-check |
| Isolated | The Noise folder holds stadium, crowd, hallway and lecture recordings; two names follow the Freesound pattern | Third-party sound, unclear licence: see L5 |

#### 2. Label and span rules (fixed now, applied before any score, permanent for later training)

| ID | Rule | Reason |
|---|---|---|
| L1 | Quality map. SECD: maj, min, dim, aug, 7, maj7, min7 map to themselves; m7b5 to hdim7. `s` becomes `#`; sharps and flats are the same class. Isolated: `X` to X:maj, `Xm` to X:min. Everything maps. Not covered: sus2, sus4, maj6, min6, minmaj7, dim7 (SECD); all but maj/min (isolated) | `acr.vocabulary` |
| L2 | **Same notes, two names.** Keep a clip only if its lowest note does not point to another chord in our vocabulary with the same notes. To X: inverted aug (920 clips if every threesome is complete), min7 with its third lowest (would read as maj6), hdim7 with its third lowest (would read as min6) | v1.1 D3 "agree" rule. F receives a separate bass chroma, so the lowest note is visible to it |
| L3 | SECD: CSV pitches, file-name codes, root and quality must agree. A clip that disagrees becomes X | Three copies of one fact |
| L4 | Isolated: the 30 GarageBand clips become X, whole | Source not documented and contradicts the card |
| L5 | Isolated: the 6 Noise clips are excluded whole. **Never N** | They are not "music without a chord", and their licence is unclear |
| S1 | **SECD span** = from the first detected onset to the smallest `*_audible_duration` in the clip, counted from the clip start, and only frames at or above −40 dB re clip maximum | All notes should sound only until the shortest one ends |
| S2 | **Isolated span** = from the first detected onset, frames at or above −40 dB. For the slow string-by-string strums (train 5, 6, 14, 15, 23, 24; test 4) the first half of that span is also X | v1 A5; the chord is incomplete until the last string sounds |
| S3 | **NEW** A span shorter than 0.372 s makes the whole clip X | One NNLS window (16,384 samples at 44.1 kHz) |
| S4 | Everything outside the span is **X (ignored), never N** | v1 A5 |
| S5 | **NEW** Tuning. Estimate one offset per clip on its span (`librosa.estimate_tuning`, 12 bins/octave, 0.01 resolution). Offset above 33 cents either way: clip becomes X. Otherwise score with the unchanged `tuning=0.0` feature | 33 cents is one bin of the locked feature. Near 50 cents a label can be a semitone wrong either way |
| S6 | Note range MIDI 21–116 (v1.2.1 R1). SECD is checked from the CSV. Isolated has no note list; a guitar in normal tuning lies inside | — |

#### 3. Checks (order A0 to A8; stop a dataset at its first hard failure)

| ID | Measurement | Fails if |
|---|---|---|
| A0 | Re-hash all files against `download-receipt.json`; copy the licence text and pinned versions (Zenodo 22728050; HF commit `873968c…`) | Hash mismatch; licence not CC BY 4.0 or forbids training |
| A1 | Safe unpack into a new empty folder; `python -I` | Path-traversal member |
| A2 | Decode every clip; pair audio with CSV or folder; `__MACOSX` ignored | More than 2% undecodable or unpaired |
| A3 | Seconds per quality, whole-clip length, after the whole-clip rules L2–L5 | Under 1 h encodable (v1) |
| A4 | SECD: CSV pitch set against label set. Isolated: **not applicable** (no note data), recorded as such, never as a pass | SECD: exact + superset under 80%, or L3 disagreements above 2% (**NEW** use of the 2%) |
| A5 | Apply S1–S5; report hours removed by each rule. The onset-boundary gate has nothing to test, because the only boundary is clip-initial (v1.1 C1) | **NEW** floor: under **0.5 h** left after all masks |
| A6 | SHA-256 of file bytes and of decoded samples: within the dataset, between the two, and against GuitarSet (all players, hash only) and SWD. SECD also: same source files with a different label. Write `groups.csv` | Any match with GuitarSet or SWD |
| A7 | NNLS probe on Kaggle, section 5 | v1: extraction fails on any probe |
| A8 | Automated pitch check, section 4 | Section 4 |

**Groups.** Isolated: one player, one guitar, so the whole set is one group. SECD: key = connected component of clips sharing a source note file (likely one giant component; its size is reported). The authors found 99.86% of their test source notes also in training, and accuracy fell from 93.73% to 77.87% without that overlap. Therefore both datasets may only ever be used on the **train** side.

**Leakage limit.** Hashes find exact copies only. The `rodriler/...` copy is not on this disk and must never be added as a second source.

**Hours, known before the audit.** SECD about 2 to 2.5 h after masks (rough: 8 published examples). Isolated about 1.2 h of clips and about 0.9 h after leading silence and S2 (from file sizes, assuming 16-bit mono 44.1 kHz). The 0.5 h floor is therefore not a blind test; it only catches a collapse.

#### 4. A8 pitch check (v1.2.1 feature, scoring and tie rule unchanged; seed 20261224)

| Gate | Rule | Fails if |
|---|---|---|
| P1 | Label beats every shifted version with other notes; byte-identical audio counts once | Win share under 80% |
| P2 | Not applicable: one chord per clip | — |
| P3 | SECD: 24 (quality, inversion) groups left after L2, plus 12 roots. Isolated: 48 groups (24 folders x train/test) | Any group flagged. A missing group means inconclusive |
| P4 **NEW** | P1 repeated on the first half and on the second half of each span, separately | Either half under 80%. Catches a note that starts late or stops early |

| Control | Valid if |
|---|---|
| K1 known shift, 200 clips per dataset | At least 90% follow the shift |
| K2 wrong labels | P1 fails |
| K3 GuitarSet train `comp`, players 00–03 | Passes P1, P2 and P4 |
| K4 **NEW** known detuning by ±10, 20 or 30 cents, 200 clips per dataset | At least 90% of tuning estimates move by that amount, within 10 cents |

Also reported, not gated: P1 with every S5-excluded clip counted as a loss; non-vibrato clips separately; clips whose offset exceeds 33 cents; weakest chord-note share in each half.

**Cannot show:** the root of an aug, min7 or hdim7 chord (same-note chords); the bass note; an extra note in a guitar voicing; proof that every single note sounds until the end of the span.

**Compute.** Local CPU, at most 6 workers. File, label and hash stages: about a minute each expected. The pitch stage will be longer: v1.2.1 took 810 s for a similar number of segments. Smoke first (time and shapes only); stop if it extrapolates above 30 min.

#### 5. A7 on Kaggle

New notebook on the a02 pattern, one Input ZIP, CPU: 10 clips per dataset by the v1 sampling rule, from clips that passed A0–A6. Gate on rollon 0 as in v1; the same clips are also run with rollon 1 (F's recipe), report only. PhatLavar runs it and returns the ZIP.

**Why not merge it into the later cache extraction:** the cache needs a locked training recipe, which does not exist. Merging would leave both datasets undecided until then. The probe is small.

#### 6. Outcomes, fixed in advance (each dataset separately)

| Result | Decision |
|---|---|
| A0–A7 pass (A4 n/a allowed for isolated), P1, P3, P4 hold, K1, K2, K4 valid | **ADMIT-WITH-MASK**: candidate only, train side only, with all of section 2 as the mask, after the result-verifier |
| Any A0–A7 hard failure; or P1, P3 or P4 fails with K1, K3, K4 valid | **REJECT**, recorded; no retry without a new reason |
| Anything else | **Inconclusive**: not admitted, not passed to a listener |

Identity: `aux-audit-v2`, tag `exp/aux-audit-v2`, config `configs/auxaudit/aux-audit-v2.json`, outputs `reports/aux-audit-v2/{secd,isolated-guitar-chords}/`. Refuse to overwrite. Tests for L1–L5, S1–S6 and P4 before the tag. **Code trap:** `decide()` in `pitch_check.py` accepts only pass or mask for A0–A7, so "not applicable" needs explicit handling.

**For the later training protocol:** F receives about MIDI 21–104 only; by file name every SECD note is inside. One rollon for all sources. Frames whose NNLS window crosses the end of a span see fewer notes than the label names; report hours with the window fully inside. Isolated has only maj/min and one player.

#### 7. Assumptions

| ID | Assumption | Status |
|---|---|---|
| Z1 | `audible_duration` runs from the note's start | **Undefined** in README and in the part of the paper read. Counting from the clip start is the cautious reading; P4 tests it |
| Z2 | All notes start at about the same time | Not stated; P4 first half tests it |
| Z3 | Isolated file numbers follow the card's strumming list | Card only |
| Z4 | Clips are near A440 | S5 and K4 test it; SECD's second violin is shifted −15 cents by design |
| Z5 | New numbers: 0.5 h, 0.372 s, 33 cents, 30 min, K4 limits | My choices, set before any score |

#### 8. Licence and sources

- **SECD:** CC BY 4.0 (README). Rendered from Philharmonia Orchestra solo samples. Their page allows free use, including commercial, but not selling or sharing the samples "as is". We share no audio. The page does not mention machine learning.
- **Isolated:** CC BY 4.0 (card). The author field is still a template ("Your Name"), so credit goes to the Hugging Face account.
- **Read in part (web, summarised by a fetch tool):** SECD paper (Acoustics 2026, 8, 48; first 100,000 of about 156,000 characters), SECD GitHub front page, Philharmonia samples page. **Not read:** Philharmonia terms-and-conditions page, SECD code. Skill: `experiment-plan` (framing only).
- **Blockers:** none. All inputs are local; A7 needs Kaggle.
- **NOT verified:** git status (no shell; the start snapshot was clean at `494e6a7`); audio formats; full CSV contents; hours; that all 460 aug threesomes are complete or byte-identical; whether `rodriler/...` is identical; run times.

#### 9. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason in plain words |
|---|---|---|---|
| D1 | Lock v2 for both datasets, reusing earlier thresholds | Yes | They are judged like the earlier datasets |
| D2 | SECD: use only the part of each clip where all notes still sound (S1, S3) | Yes | After one note stops, the label is no longer true |
| D3 | SECD: drop clips whose sound fits two chord names (L2), probably about 2,000 of 13,266 | Yes | The same sound with different answers would confuse F |
| D4 | Isolated: drop the 30 GarageBand clips | Yes | We do not know where they come from |
| D5 | Drop the 6 noise clips; never use them as "no chord" | Yes | Crowd noise is not music without a chord |
| D6 | Drop clips more than 33 cents out of tune (S5) | Yes | A badly tuned guitar can sound like the neighbouring chord |
| D7 | Minimum 0.5 h after all masks | Yes | With 1 h, the guitar set would very likely fail on size alone, before its quality is checked |
| D8 | Add P4 and K4 to the pitch check | Yes | They test whether the notes really last, and whether the tuning meter works |
| D9 | Run A7 now as a small Kaggle job (one upload, one ZIP back) | Yes | A small test now avoids a failed large job later |
| D10 | Both datasets for training only, never for scoring F | Yes | The same recordings recur throughout, so scores would look too good |

#### Lock

LOCKED by PhatLavar on 2026-12-23 ("Duyệt, khóa đi"), D1 to D10 all as recommended. Section written by the main session; sections 1 to 9 are unchanged except the title and status.

**Condition from PhatLavar:** no step may need them to listen or check by hand. Running the A7 notebook and returning the ZIP is allowed.

**Known before the lock (main session; names, checksums and WAV headers only, no scores):**
- SECD: 13,266 real WAVs (8,680 sevenths, 4,586 triads). The 1,380 aug clips are 460 distinct sounds, every threesome complete and byte-identical, so L2 removes 920.
- Isolated: 744 kept clips = 1.167 h, 30 GarageBand clips = 0.046 h, 6 noise clips = 0.079 h. A3 (1 h) is therefore already known to pass for this dataset; it is not a blind test.

## Appendix B: locked amendment v2.1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v2.1.md` (sha256 `eac42310638774291be3c737ba34e16ba9e513ebbc77dbe6725b89059674bc01`). Only the title line is dropped and heading levels are shifted. Not edited after results.

Decided by PhatLavar on 2026-12-23 ("tôi nghĩ là không nên bỏ, nên giữ như thông thường"). Written by the main session. The v2 note is unchanged; everything in it not named here still applies.

**Change.** S2 no longer masks the first half of slow strums. For every isolated-guitar-chords clip, Train and Test, the span is: from the first detected onset, frames at or above -40 dB re clip maximum. The open point about Test/Bm (no file 4) disappears.

**Reasons.**
1. The rule picked clips by file number, using the card's strumming list. NorseStar/guitar-chord-identifier, whose author listened to the files, reports that this list does not reliably match them (A recording 3 has repeated strums, recording 5 a single downstrum). The mask would therefore hit wrong clips and miss right ones.
2. Test/Bm is numbered 1, 3, 5, 6, 7, 8.
3. The three public projects whose preprocessing we read (NorseStar, Harshgupta2006/Chordly, rodriler/BetterChord) start their crop at the detected sound and do not drop the first half. None was found that tested dropping it.

**Known cost.** Slowly strummed clips keep their first moments, when not every chord note sounds yet. How many clips are affected is not known.

**Not a blind change.** Before it, the main session measured strum times (onsets only) on part of the set. That measurement was unreliable: normal strums also showed late onsets. No label-fit, pitch-class or tuning score had been computed.

**Unchanged gates.** P4 still tests the first and second half of every span against 80%. If it fails, the dataset is rejected; the mask is not brought back afterwards.

**Report only (declared now).** From `segments.csv`: first-half and second-half win share for the numbers the card calls slow (Train 5, 6, 14, 15, 23, 24; Test 4), against all other numbers.

**Provenance note.** Two public questions to the dataset's author about recording rights (chord-detector issues 5 and 6, October 2026) show no reply. The author's repository says the audio was recorded manually. A0 is unchanged.

No step needs listening or hand-checking.
