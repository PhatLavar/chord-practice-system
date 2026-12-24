# AUX-AUDIT-v2.2: re-audit of SECD strict (`aux-audit-v2.2`)

[Vietnamese](AUX_AUDIT_V2_2-VIE.md)

**Status (24 December 2026): SECD strict is ADMIT-WITH-MASK, checked by the result-verifier.** It is a candidate only and for the train side only, never for scoring F. Nothing is trained, and this document authorizes no training.

> **Finding that no gate catches: some source notes sound at the wrong pitch.** At least 18 recorded notes sound 55–240 cents away from the pitch in their name (100 cents is one semitone). They occur in 510 of the 10,727 kept clips (4.8%).
>
> | P1, label beats every shift | Clips with such a note | All other clips |
> |---|---|---|
> | Development clips | 52.13% | 96.39% |
> | Confirmation clips | 66.67% | 98.54% |
>
> The result-verifier found this with an ad hoc check chosen after seeing the losses. Two of the notes are borderline, and the cause is unknown. The locked decision does not change. **These clips are still in the list:** PhatLavar approved removing them by a measured rule, but that rule failed its validation, so nothing was removed ([section 7](#7-follow-up-aux-audit-v23-inconclusive)).

[AUX-AUDIT-v2](AUX_AUDIT_V2.md) stays on record as INCONCLUSIVE for SECD. v2.2 supersedes it as the current state of SECD. isolated-guitar-chords is not affected.

| Item | Path |
|---|---|
| Config | [aux-audit-v2.2.json](../../configs/auxaudit/aux-audit-v2.2.json) |
| Code | [note_tuning.py](../../src/acr/data/auxaudit/note_tuning.py), [string_mix.py](../../src/acr/data/auxaudit/string_mix.py), [v22_validation.py](../../src/acr/experiments/auxaudit/v22_validation.py), [v22_secd.py](../../src/acr/experiments/auxaudit/v22_secd.py), [v22_decide.py](../../src/acr/experiments/auxaudit/v22_decide.py) |
| Tests | [test_aux_audit_v22.py](../../tests/test_aux_audit_v22.py): 28 pass; full suite 400 run, 0 failed |
| Receipts | [reports/aux-audit-v2.2/](../../reports/aux-audit-v2.2) |
| Commits | `709b975` (code, tag `exp/aux-audit-v2.2`), `4427855` (validation and cap choice), `8521fd7` (confirmation and decision) |

## 1. Why it was run

Under v2, every gate held for SECD, but control K4 failed: the tuning measurement was right for only 174 of 200 test clips (87.0%, needs 90%). The result was therefore INCONCLUSIVE.

**v2.2 is not blind.** All v2 scores for SECD were known, and both changes below were designed because of them. The protocol was LOCKED by PhatLavar on 2026-12-24 ([appendix A](#appendix-a-locked-protocol-v22)). Rules, gates and thresholds that it does not name stay as in v2.

## 2. What changed

**Tuning measurement.** The new one uses the notes listed for each clip. It looks for their overtones, drops overtones shared by two notes, and takes the median over notes. A clip that cannot be measured is dropped and also counted as a loss.

It was tested before SECD was run (at least 95% within 10 cents required):

| Validation | Result | No estimate (≤ 2%) |
|---|---|---|
| V1, 200 jazznet piano clips, detuned by a known amount | 200/200 | 0 |
| V2, 200 synthetic string mixes with a known offset | 199/200 | 0 |

**Time cap.** Only the first *c* seconds after the detected start keep their label; the rest is X. The rule is the same for every clip and never looks at the label.

The alternative was to keep only the moments when every listed note is loud. It was rejected because it uses the label to choose the moments, and the check then grades those moments against the same label.

**Development and confirmation clips.** The cap was chosen on the mezzo-piano, normally bowed clips and tested on all other groups. The two parts share no source note.

| Cap, development clips | Weaker half of P4 |
|---|---|
| None | 77.61% |
| 1.00 s | 79.22% |
| 0.75 s | 83.10% |
| **0.50 s (used)** | 85.63% |

The rule was to take the longest cap whose weaker half reaches 90%. None did, so the fallback fixed in advance, 0.50 s, was used.

## 3. Results

The gates are decided on the confirmation clips. Development clips are included in the admission only because they also reach 80%.

| Check | Requirement | Confirmation | Development |
|---|---|---|---|
| P1, label beats every shift | ≥ 80% | 8,856/9,062 = **97.73%** | 1,481/1,677 = 88.31% |
| P4, first half | ≥ 80% | 8,709 = 96.10% | 1,458 = 86.94% |
| P4, second half | ≥ 80% | 8,521 = 94.03% | 1,436 = 85.63% |
| P3, groups flagged | 0 | 0/36 | – |

A5: 10,727 clips and 1.442 h are left after all masks (at least 0.5 h required). A0–A4, A6 and A7 are carried over from v2, after re-hashing the audio.

| Control, confirmation clips | Valid if | Result |
|---|---|---|
| K1, audio shifted by a known amount | ≥ 90% follow | 200/200 |
| K2, wrong labels | P1 and both halves of P4 must fail | 7.90%, 7.56%, 7.95% win; valid |
| K3, GuitarSet train | carried over from v2 | valid |
| K4, audio detuned by a known amount (fresh clips) | ≥ 90% measured correctly | **200/200, valid** |

The new measurement drops 25 clips: 13 for tuning and 12 with no estimate. Of the 224 clips that v2 dropped for tuning, 221 are now kept.

## 4. Decision

**SECD strict: ADMIT-WITH-MASK**, candidate only, train side only, development clips included. The mask is v2's rules with the 0.50 s cap and the new tuning measurement: only clips with an empty rule in [clips.csv](../../reports/aux-audit-v2.2/clips.csv), only their kept frames. The result-verifier reproduced the receipts and found no code error.

## 5. Notes for later training

- 1.442 h are kept, but only 0.335 h have the NNLS window fully inside the labelled span.
- In about 37% of confirmation clips, at least one note has faded by more than 20 dB at the end of the kept span.
- S5 takes the median over notes, so it hides a single wrong note. A4 compares names only.

## 6. Limits

- The confirmation clips are not fresh evidence: their v2 scores were known.
- Development and confirmation clips still share players and instruments, and the way the clips were built.
- V1 is one synthetic piano, and V2 uses idealised strings.
- The gates say nothing about the part of each clip that was cut away.

### NOT verified

- The root of chords that share the same notes.
- The pitch of source notes that occur in fewer than 3 clips.
- That no unrecorded run took place. That validation came before development rests on receipt times, because both are in the same commit.
- The verifier rescored 1,098 confirmation clips, not all of them. Development was rescored completely.
- The [A7 limits of v2](AUX_AUDIT_V2.md#not-verified) also apply here.
- There is no `result-verification.json`, because the verifier was told not to edit reports.

## 7. Follow-up: AUX-AUDIT-v2.3 (INCONCLUSIVE)

**Verified on 24 December 2026. The synthetic validation failed, so SECD audio was not measured and no clip was removed.**

**Purpose.** Measure all 1,119 source notes with one rule fixed in advance, and remove the clips that contain a clearly wrong note. PhatLavar approved this on 2026-12-24 and the note is LOCKED ([appendix B](#appendix-b-locked-protocol-v23)); PhatLavar has not reviewed its constants one by one.

**Rule in brief.** Compare each note's level at its listed pitch with its level at other pitches, over several clips. A note is mis-pitched if the strongest pitch is 70 cents or more away and at least 3 dB louder. Its clips are removed, and so are the clips of a note with fewer than 5 usable clips. The rule never looks at a P1 result. It first had to pass a test on two artificial copies of SECD, where the right answers are known:

| Limit | Allowed | Result | |
|---|---|---|---|
| Wrong notes missed | at most 6 of 120 | 2 | pass |
| False alarms | at most 0.5% (10 notes) | 24 of 2,094 = **1.15%** | **fail** |
| Clips lost only because of correct notes | at most 5% in each copy | 2.98% and 4.01% | pass |

Under the locked rule, one failed limit means nothing is applied and the constants are not adjusted.

**Code defect (found by the result-verifier).** The locked text blocks pitches within 90 cents of another note's harmonics, including exactly 90. In `open_offsets` ([source_pitch.py](../../src/acr/data/auxaudit/source_pitch.py)), rounding leaves many cases at exactly 90 cents open. Read exactly, there are 17 false alarms, 2 missed notes and costs of 2.45% and 3.11%. 17 is still above the 10 allowed, so the decision is the same. **The code is not fixed; it must be fixed before any reuse.**

**Cause of the false alarms (verifier's diagnosis only).** The listed note is quiet, and sound from the other notes spills just past the blocked zone. 19 of the 24 lie within 5 cents of a blocked zone, and 19 of the 24 come from notes with a mean level under −20 dB. With the note made loud, all 24 become correct. Partner notes that were themselves moved add to about half of the cases.

**State.** SECD stays ADMIT-WITH-MASK under v2.2, as a candidate. The mis-pitched notes, in at least 510 of 10,727 clips, are still in the list. This is a known label error for any later training.

**NOT verified:** how the rule behaves on real SECD audio (forbidden after the failure); other random artificial copies; that no unrecorded run took place. There is no `result-verification.json`, because the verifier was told not to edit reports.

Commits: `e0a0750` (code, tag `exp/aux-audit-v2.3`), `9ef65e1` (validation receipts), `1346d92` (decision). [Config](../../configs/auxaudit/aux-audit-v2.3.json), [receipts](../../reports/aux-audit-v2.3), [tests](../../tests/test_aux_audit_v23.py) (37 pass; full suite 437 run, 0 failed).

## 8. Next step

**Open:** PhatLavar decides whether to put SECD on hold and start a training protocol for F with AAM, jazznet and isolated-guitar-chords. The main session proposed this; it is not approved.

No training or download is authorized.

**Update, 25 December 2026:** decided on 2026-12-24. SECD is on hold, and [F-AUX-v1](../teachers/F_AUX_V1.md) stage 1 is locked, with jazznet and isolated-guitar-chords only.

## Appendix A: locked protocol v2.2

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v2.2.md` (sha256 `30a75f9a719574b7a3e02e8a4bbd640044682b82658e605da6d7fc59a86c6f49`). Only the title line is dropped and heading levels are shifted. Not edited after results.

Stage 01 (protocol-designer), 2026-12-24, for PhatLavar. **Status: LOCKED by PhatLavar on 2026-12-24.** Earlier notes are unchanged. Every v2 rule, gate and threshold not named here applies as written. No training, download, listening or hand-checking.

**Why.** SECD is INCONCLUSIVE under v2 because control K4 failed (174/200 = 87.0%, needs 90%). Every gate held. P4 second half is thin (80.41%), but it is a pass, not a failure.
**Question.** With a tuning measurement that works on these mixes, does SECD pass the unchanged gates on clips that played no part in choosing the new span rule?
**Anti-claim.** "It passes because the new rules were shaped to make it pass."
**Not blind.** All v2 SECD scores are known, and both changes were designed because of them. The v2 result stays on record.

#### 1. Tuning measurement (replaces `librosa.estimate_tuning` in S5 and K4, SECD only)

All constants below are fixed now. Nothing is tuned on jazznet or SECD.

| Step | Rule |
|---|---|
| Spectrum | One Hann-windowed FFT over the kept span of length T, zero-padded to at least 2^17 points |
| Partials | Harmonics 1–6 of every listed note, from 100 Hz to 0.45 x sample rate (9.9 kHz for SECD, below the 11.025 kHz limit) |
| Shared partials | Use a partial only if no partial of another listed note lies within 90 cents or 4/T Hz, whichever is larger. This drops blends and unresolved low notes |
| Unison, octave | The upper note of an octave has no unshared partial, so it is not measured; the lower one uses its odd harmonics. A unison counts as one note. SECD strict should have neither: 3 or 4 notes, all different pitch classes |
| Coarse offset | The offset from −80 to +80 cents, in 1-cent steps, with the largest sum of square-root magnitudes over all usable partials, each smoothed with a 15-cent Gaussian |
| Fine offset | Per partial: power-weighted centre within ±40 cents of the current offset. The centre, not the peak, because vibrato spreads a partial into several peaks. A partial counts only if it stands 10 dB above the median spectrum within ±400 cents |
| Combine | Median over partials gives one value per note; median over notes gives the clip. Repeat from the fine step until the change is under 1 cent, at most 5 times. The median limits the pull of the second violin's −15 cents |
| **No estimate** | Fewer than 2 notes measured, or an offset beyond ±75 cents |

**Near 50 cents.** The notes are known, so +55 cents is read as +55, not −45. K4 therefore uses the plain difference, without the 100-cent wrap-around.

**S5.** Offset above 33 cents either way: clip becomes X (unchanged). **No estimate: clip becomes X and also counts as a loss in P1 and in both halves of P4.** Otherwise the measurement could quietly remove clips whose listed notes are not audible. Detuned clips are never repaired.

#### 2. Validation before SECD (stage V; seed 20261225)

| Test | Pass, both required |
|---|---|
| V1 jazznet | 200 admitted chord clips with notes in MIDI 36–104, cut to 0.372, 0.5, 0.75 or 1.0 s from the onset (drawn), detuned by ±10, 20 or 30 cents. At least **95%** move by that amount within 10 cents; at most **2%** no estimate |
| V2 synthetic strings | 200 mixes built from SECD note lists (CSV only, no SECD audio), 22.05 kHz: 1/h harmonics, vibrato 5–6.5 Hz and 0–35 cents deep, per-note offsets within ±15 cents, level differences up to 20 dB, uneven decay, noise at −40 dB, same lengths as V1, common offset −60 to +60 cents. At least **95%** within 10 cents of the true median offset; at most **2%** no estimate |

**If either fails, SECD is not run.** The result is recorded and SECD stays INCONCLUSIVE. Another estimator would need a new note.

**What V1 cannot show:** piano has no vibrato, a sharp attack and slightly stretched harmonics, and this is one synthetic piano. V1 and K4 also test only that the estimate *moves* correctly; a constant bias would cancel out. V2 covers vibrato and absolute error, but on idealised strings. The real test on strings remains K4 on SECD.

#### 3. Shorter span: recommend a label-free cap, not note levels

**Option A, recommended: S1b, cap in seconds.** Keep at most the first *c* seconds after the S1 start; the rest is X. Candidates, fixed now: **no cap, 1.00, 0.75, 0.50 s**. All exceed the unchanged S3 minimum (0.372 s), so the cap itself should remove no clip. It never looks at the label or pitch.

**Option B, what PhatLavar was told: keep frames where every listed note is loud.** For each note, take the partials that pass the shared-partial rule, in 4,096-sample frames, and measure each partial in dB against its own maximum in the span; the note's level is the median. Candidates: −10, −15, −20 dB. **I advise against it:**
- It uses the label to choose the frames, and P1 and P4 then ask whether those frames match the label. Both rise by construction.
- A wrong-label control (same trimming with another clip's notes, P1 must still fail) would show that P1 *can* fail. It would not show how much of a rise is real.
- A note that is absent has only noise at its pitch, and noise is always "near its own maximum".
- Notes without an unshared partial cannot be measured.

An overall-level drop is also weaker: one loud note hides another that has died. A fixed share of the span would push short clips under S3.

Option B's level is kept as a **report-only** figure: the share of clips in which every measurable note is within 20 dB of its own maximum at the end of the kept span.

**What the gates still prove under Option A:** the kept part matches its label better than any shifted label, start to end, by a rule that is the same for every clip. They say nothing about the part cut away.

#### 4. Development and confirmation split

The 6 components are exactly the loudness and playing-style groups (strict clips never mix them; I matched the counts). Splitting by component is therefore possible with **no shared source note**.

| Part | Component | v2 scored clips | Coverage |
|---|---|---|---|
| Development | mezzo-piano, normal bowing (`secd-5`) | 1,679 | 8 qualities (71–323 clips each), 12 roots (122–161 each) |
| Confirmation | forte, fortissimo, pianissimo, piano, and mezzo-piano non-vibrato | 8,849 | All 8 qualities, 12 roots and 24 quality-inversion groups |

I chose the middle loudness from clip counts only and did not look at win rates per component. **What remains shared:** players, instruments, probably rooms, and the way clips were built. The chosen level comes from one loudness.

**Choice rule on development.** Take the **longest** candidate whose weaker P4 half wins at least **90%**. If none does, take 0.50 s. Write the choice once to a receipt and commit it. The confirmation stage refuses to run without it.

**The confirmation part can show** that a span chosen on some notes also works on others. **It cannot show** a fresh, blind result: its v2 scores were already known, and the cap idea came from the whole dataset (the coordinator reports 70–79% in the second half for clips over 0.75 s; I did not recheck this).

#### 5. Checks, gates and controls

| Item | v2.2 |
|---|---|
| A0–A4, A6 | Carried from v2 by hash, after re-hashing the audio. A3 floor stays 1 h |
| A5 | Recomputed on all clips: S1, cap, S3, S5. Floor stays 0.5 h |
| A7 | **Carried, no new Kaggle run.** It tested whether NNLS extraction works on whole clips. Neither whole clips nor the extraction change; all SECD clips share one format |
| P1, P3, P4 | Unchanged limits (80%, no flagged group, 80% per half), decided on **confirmation** clips. P4 halves are those of the new span. Development and all-clip figures are reported |
| K1 | 200 confirmation clips on the new span, at least 90% |
| K2, extended | Wrong labels must fail P1 **and both halves of P4** |
| K3 | Carried by hash if the scoring code and library versions match; otherwise rerun |
| K4 | **200 fresh confirmation clips**, none from the v2 K4 draw. At least 90% within 10 cents; "no estimate" is a miss |

Also reported: P1 and P4 with every S5 clip counted as a loss; clips whose S5 result differs from v2; hours with the NNLS window fully inside the span.

**Hours after the cap (estimate from v2 `clips.csv`, before the new S5):** no cap 2.50 h, 1.00 s about 2.3 h, 0.75 s about 2.0 h, 0.50 s about 1.4 h. The A5 floor is therefore not a real test.

**Compute.** Local, at most 6 workers. The v2 SECD pitch stage took 217 s with 4 workers; expect about 5 minutes for confirmation, plus shorter V and development stages (not measured). Smoke first, times and shapes only. Cap 30 minutes per stage.

#### 6. Outcomes, fixed in advance

| Result | Decision |
|---|---|
| V1 or V2 fails | SECD not run; stays INCONCLUSIVE |
| A5 floor fails | REJECT |
| P1, P3 and P4 hold; K1, K2 and K4 valid | **ADMIT-WITH-MASK**: candidate, train side only, after the result-verifier. Development clips are included only if they also reach 80% in P1 and both halves |
| P1, P3 or P4 fails; K1, K3 and K4 valid. This includes P4 under 80% because the new S5 removes different clips | **REJECT**. No other cap is tried |
| Anything else, including K4 invalid again or a missing P3 group | **INCONCLUSIVE**, and SECD is closed unless there is a new reason |

One run. The result is recorded whatever it is.

**Identity.** `aux-audit-v2.2`, tag `exp/aux-audit-v2.2`, config `configs/auxaudit/aux-audit-v2.2.json`, reports `reports/aux-audit-v2.2/`. Refuse to overwrite. Stages: V, development, confirmation, decide. Tests before the tag: estimator on simple tones (separate seed), cap, split, "no estimate counts as a loss".

#### 7. Assumptions and NOT verified

- Estimator constants, V1/V2 limits, the cap list and the 90% choice rule are my choices, not taken from a paper. No literature was searched.
- jazznet is assumed to be near A440; V1 does not depend on it.
- Not verified: estimator accuracy; how many clips give no estimate; which clips the new S5 removes; which cap will be chosen; P3 group sizes after the new S5; git status (no shell).
- Read: v2, v2.1, the v2 verifier note, `AUX_AUDIT_V2.md`, the named code and the SECD receipts (`leakage.json` in part). No skill used. Blockers: none.

#### 8. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason in plain words |
|---|---|---|---|
| D1 | Run one more SECD audit as v2.2 | Yes | The tuning meter failed, not the dataset |
| D2 | Measure tuning from the listed notes (section 1) | Yes | We know which notes to look for, so the meter is less likely to lock onto the wrong one |
| D3 | A clip the meter cannot read is dropped **and** counted as a loss | Yes | Otherwise bad clips could disappear without being noticed |
| D4 | Test the meter on jazznet **and** on artificial string sounds first; stop if either fails | Yes | jazznet is piano, so alone it says little about strings |
| D5 | Shorten clips by a fixed time (A), **not** by checking each note's loudness (B) | A | B uses the answer to pick the easy moments, then grades itself on them |
| D6 | Choose the time on mezzo-piano clips, test it on all other loudness groups | Yes | The two parts share no recorded note |
| D7 | Pick the longest time that reaches 90% on the first part | Yes | Keeps as much sound as possible, with room above the 80% limit |
| D8 | No new Kaggle run | Yes | That test does not depend on tuning or clip length |
| D9 | If it fails or stays unclear, close SECD | Yes | Trying until something passes would prove nothing |

#### Lock

LOCKED by PhatLavar on 2026-12-24 ("Duyệt, khóa đi"), v2.2-D1 to v2.2-D9 all as recommended (D5: option A, the time cap). Section written by the main session; sections 1 to 8 are unchanged except the title and status.

**Checked before the lock (main session, v2 receipts only):** the 6 components and their loudness groups; 1,679 development and 8,849 confirmation clips, each component with all 8 qualities and 12 roots; hours after the cap 2.50 / 2.33 / 2.00 / 1.45. From the v2 scores: second-half win share 87.0% for clips under 0.75 s kept, 78.5% for 0.75 to 1 s, 74.3% for 1 to 1.3 s, 72.1% above. This confirms the 70-79% figure and shows again that the run is not blind.

**Condition from PhatLavar:** no step may need them to listen or check by hand.

## Appendix B: locked protocol v2.3

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-v2.3.md` (sha256 `a333f192d96a4fd2a18993faa4590f792041e955cfa3d330f90ad2723e704c2a`). Only the title line is dropped and heading levels are shifted. Not edited after results.

Stage 01 (protocol-designer), 2026-12-24, for PhatLavar. **Status: LOCKED, see the end.** An addendum to v2.2. Everything not named here is inherited unchanged: decision, gates, thresholds, masks, 0.50 s cap, train side only.

**Scope PhatLavar approved ("Đồng ý, làm v2.3"):** (1) re-measure all source notes under one rule locked first; (2) a note that is clearly wrong, or has too few clips to measure, removes every clip containing it; (3) removal only, no clip added, no listening, no Kaggle, no download.

**Question.** Which SECD source notes do not sound at their listed pitch, and what is left without them?
**Anti-claim.** "Clips were removed because they lost P1." The rule never reads a win, a loss or a score.
**Not blind.** The verifier had already found 18 wrong notes, and I know their range (55–240 cents) and their effect on P1. No constant below was fitted to those notes.

#### 1. Measuring one source note

Population: the 10,727 clips with an empty rule in `reports/aux-audit-v2.2/clips.csv`. Source notes: the distinct names in `sources` of the v2 `groups.csv` for those clips (about 1,141 according to the coordinator). The exact count is taken from the names and written into the config before the tag; a different count at run time stops the run. Each name's pitch must be among its clip's listed notes, otherwise stop.

| Step | Rule |
|---|---|
| Clips used | Byte-identical audio once. At most **24** per note: repeatedly take the clip whose most-used partner note has been used least so far; ties go to the smallest SHA-256 of `20261226:` + clip name |
| Span | The kept span in v2.2 `clips.csv`, length T. Spectrum as in v2.2 (Hann, at least 2^17 points) |
| Offsets tested | −450 to +450 cents from the listed pitch, in 5-cent steps |
| Reference | **A440**, not the clip's own tuning, which a wrong note can bias. The chord label is also judged against A440 |
| Harmonics | 1–4, from 100 Hz to 0.45 x sample rate. With these four and ±450 cents, a note's harmonic is never mistaken for its neighbour (3 to 4 is 498 cents) |
| Level L | Spectral power smoothed with a 30-cent Gaussian (standard deviation, cut at 3), in dB. The width merges vibrato into one peak |
| Other chord notes | An offset is blocked for a harmonic if it lies within 90 cents or 4/T Hz, whichever is larger, of harmonics 1–8 of another listed note |
| Usable clip | At least one harmonic whose whole ±50-cent window around the listed pitch is unblocked |
| Per clip | At each offset: L minus the highest L within ±50 cents of the listed pitch, same clip and harmonic, averaged over the harmonics open at that offset |
| Over clips | Median, D(x), at each offset open in at least 5 clips. A partner that is itself wrong changes from clip to clip, so the median suppresses it |
| Audible | Highest L within ±50 cents, minus the median L over that harmonic's open offsets; mean over harmonics, median over clips |

#### 2. Verdict per note, first match applies

x* is the offset with the highest D.

| Code | Verdict | Condition | Its clips |
|---|---|---|---|
| N3 | Not measurable, too few | Fewer than **5** usable clips | Removed |
| N1 | Mis-pitched | x* is **70 cents or more** away, and D there is at least **3 dB** above the best within ±30 cents | Removed |
| N2 | Borderline | Not N1, and either x* is more than 50 cents away, or some offset of 100 cents or more is within 3 dB of D(x*) | **Kept, reported** |
| N4 | Not audible at the listed pitch | Not N1 or N2, and audible level under **10 dB** | **Kept, reported** |
| – | OK | Everything else | Kept |

A clip goes if **any** of its notes is N1 or N3, the two cases PhatLavar approved. N2 and N4 remove nothing: their notes, clips and hours are counted and reported, and removing them needs a new decision by PhatLavar. All applicable codes are recorded. Each note counts once, whatever its neighbours' verdicts; there is no second pass.

**What this cannot detect:**
- Octave errors. They do not change the chroma label, but they can change the bass part of the input and the inversion.
- Errors under about 50 cents.
- An error above 450 cents is not located. It is at most reported, if the listed pitch is then too quiet (N4). It can be missed if the wrong note's harmonics fall on the listed ones, for example a fifth above an octave.
- A note wrong in only a minority of its clips, or only after the kept span.
- A wrong instrument, bowing or loudness.

#### 3. Validation on known answers, before any SECD audio (stage N)

Two artificial copies of SECD ("worlds"), seeds 20261227 and 20261228. Each uses the real table of which source note occurs in which clip, the real listed notes and the real span lengths, but **only synthetic sound**. The clip choice and code are those of sections 1 and 2.

- Each source note is drawn once and reused in all its clips: vibrato, offset within ±15 cents, level, decay and phases, with the ranges of `string_mix.py`. Fresh noise per clip, −40 dB.
- The whole world is offset by −15 cents (first) or +15 cents (second).
- Per world, **60 notes are moved**: 12 each by 100, 150, 200, 300 and 400 cents, half up and half down. A further 12 are moved by 60 or 80 cents; these are reported, not judged. Moved notes are drawn from notes with at least 5 clips.

| Limit, both worlds together | Pass |
|---|---|
| Missed: moved note whose clips are not removed (any verdict other than N1 or N3) | At most **6 of 120** (5%) |
| False alarm: unmoved note judged N1 (N2 is reported) | At most **0.5%** of unmoved notes. Strict because one note removes many clips |
| Cost: kept clips removed only because of unmoved notes, N1 or N3 | At most **5%** in each world |

**If any limit fails:** SECD audio is not measured, no exclusion is applied, v2.3 is recorded as INCONCLUSIVE, and v2.2 stays as it is. Constants are not adjusted; another attempt needs a new note.

**What it cannot show:** the mixes are idealised strings. Real bow noise, uneven harmonics and room sound may give more false alarms or misses.

#### 4. Safeguard and outcomes

| Result | Consequence |
|---|---|
| Validation passes, and at most **10%** of clips (1,072 of 10,727) would go | Exclusion applied. SECD stays ADMIT-WITH-MASK with the smaller list, after the result-verifier |
| More than 10% would go | **Nothing is applied.** The counts per code go back to PhatLavar |
| Under 0.5 h left (inherited A5 floor) | Nothing is applied; back to PhatLavar. Not expected: even 10% of clips leaves about 1.3 h |
| Validation fails, or the run stops | Nothing is applied; INCONCLUSIVE |

The 10% is about twice the 5% PhatLavar was told. One run, recorded whatever it is.

#### 5. Recount, report only

- Clips and hours removed per code and per part; clips left per quality, root, quality-inversion group and component; hours with the NNLS window inside.
- P1, P3 and P4 on the remaining confirmation clips, filtered from v2.2 `segments.csv`. v2.2 no-estimate clips stay counted as losses.
- P1 and P4 on the remaining development clips. v2.2 did not save results per development clip, so these are scored again with the v2.2 code. They must first reproduce 1481, 1458 and 1436 of 1,677; otherwise these figures are reported as unavailable.
- Overlap with the 18 known notes, computed after the verdicts are written. **Information only.**

These scores **cannot change the decision**. Removing notes that do not match their label raises P1 by construction, so a rise is no evidence of quality. If a score falls below its gate, that is reported to PhatLavar.

#### 6. Running it

| Item | Value |
|---|---|
| Identity | `aux-audit-v2.3`, tag `exp/aux-audit-v2.3`, config `configs/auxaudit/aux-audit-v2.3.json` |
| Outputs in `reports/aux-audit-v2.3/` | `validation-1.json`, `validation-2.json`, `notes.csv` (every note: clips, x*, margin, audible level, code), `clips.csv` (v2.2 rows plus codes), `recount.json`, `checks.json`. Refuse to overwrite |
| Order | Tag; both worlds; **commit their receipts**; measure notes; decide and recount. The measuring stage refuses to run without committed, passing receipts |
| At the same time | The two worlds (3 workers each). Then note measurement and development rescoring (3 each) |
| Limits | Local, at most 6 workers in total, one BLAS thread each, 30 minutes in total. Run time not measured; smoke on synthetic sound only |
| Tests before the tag | One moved and one correct note on simple tones, blocking, clip choice, each code, the 10% stop, "nothing added" |

#### 7. NOT verified

- How well the rule works, on synthetic or real sound. I ran nothing.
- The exact number of source notes, and how many have fewer than 5 usable clips. This could remove more than the 5% PhatLavar was told.
- The share removed and the hours left (about 1.37 h is what the coordinator reported).
- The constants and limits are my choices, not taken from a paper; no literature was searched.
- The cause of the wrong notes, and whether they are wrong in the original recordings or only in SECD.
- `sources` names the second violin as its violin original. I assume that copy is only slightly detuned (about 15 cents).
- Git status (no shell). No skill used.
- The 18 known notes are saved in `.claude/handoff/known-notes-v2.2.json`, sha256 `f9877ebdd6a6fa38830efc1ae35c2f6f8409be33b840558595b02e308c9c0906`; used only for the overlap report.

#### 8. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason in plain words |
|---|---|---|---|
| v2.3-D1 | Measure every note by sections 1 and 2 | Yes | The same test for all notes, not only the 18 already seen |
| v2.3-D2 | Also remove **borderline** notes (N2) | **No: report only** | Outside what PhatLavar approved; they decide after seeing the count |
| v2.3-D3 | Also remove notes that are **too quiet to hear at their pitch** (N4) | **No: report only** | Outside what PhatLavar approved; they decide after seeing the count |
| v2.3-D4 | Test on artificial sound first, with the limits in section 3 | Yes | We know the right answers there, so we can see whether the test works |
| v2.3-D5 | Stop and ask again if more than 10% of clips would go | Yes | You were told about 5%; twice that is a different decision |
| v2.3-D6 | New scores are for information only | Yes | Taking out bad notes must raise the scores, so that proves nothing |
| v2.3-D7 | If the test fails, remove nothing and do not adjust it | Yes | Adjusting until it works would prove nothing |

#### Lock

LOCKED by PhatLavar on 2026-12-24 ("Đồng ý, làm v2.3", given for writing, locking and running this rule). The main session narrowed the draft to that approval before the lock: N2 and N4 are reported and remove nothing. PhatLavar has not reviewed the constants one by one.
