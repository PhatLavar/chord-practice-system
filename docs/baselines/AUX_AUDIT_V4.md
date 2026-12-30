# AUX-AUDIT-v4: JazzSAMBA and BPSD v3 (`aux-audit-v4`)

[Vietnamese](AUX_AUDIT_V4-VIE.md)

**Status (29 December 2026): run and checked by the result-verifier with separate code. BPSD v3 is ADMIT: on the list for the later combined training. JazzSAMBA is INCONCLUSIVE: not on the list, and not rejected.** The audit itself trained nothing. **Update, 30 December 2026:** BPSD was tried in [F-MIX-v1](../teachers/F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted) and is not adopted for F.

## In plain words

F hears too few four-note chords ("sevenths": `7`, `min7`, `maj7`). Two more datasets were checked by computer, with nobody listening. Do their chord labels fit the music in time, do they fit the notes, and is the fourth note really played?

- **BPSD v3** (32 Beethoven piano movements, four old recordings of each): **yes.** It brings mainly the chord type `7`.
- **JazzSAMBA** (74 jazz songs): **not shown.** The pianist's notes confirm 60.6% of the labels. At least 70% was needed, and at most 50% would have been a fail.

**A pass does not show that BPSD helps F.** AAM passed its audit and did not help.

| Item | Path |
|---|---|
| Config | [aux-audit-v4.json](../../configs/auxaudit/aux-audit-v4.json) |
| Code | [v4_meters.py](../../src/acr/experiments/auxaudit/v4_meters.py), [v4_download.py](../../src/acr/experiments/auxaudit/v4_download.py), [v4_audit.py](../../src/acr/experiments/auxaudit/v4_audit.py), [v4_decide.py](../../src/acr/experiments/auxaudit/v4_decide.py); [jazzsamba.py](../../src/acr/data/auxaudit/jazzsamba.py), [bpsd.py](../../src/acr/data/auxaudit/bpsd.py), [played.py](../../src/acr/data/auxaudit/played.py) |
| Tests | [test_aux_audit_v4.py](../../tests/test_aux_audit_v4.py), [test_aux_audit_v4_run.py](../../tests/test_aux_audit_v4_run.py); before the run: 55 modules, 778 tests, all pass, 1 skipped |
| Receipts | [reports/aux-audit-v4/](../../reports/aux-audit-v4); decisions: [BPSD v3](../../reports/aux-audit-v4/bpsd/g-decision.json), [JazzSAMBA](../../reports/aux-audit-v4/jazzsamba/g-decision.json) |
| Commits | `c92fb86` (code and part B, tag `exp/aux-audit-v4`), `9285d4d` (results) |
| Data, private, ignored by Git | `data/raw/aux/jazzsamba-v1` (about 2.4 GB), `data/raw/aux/bpsd-v3` (2.1 GB) |

## 1. Rules

LOCKED by PhatLavar on 2026-12-29, with decisions V4-D1 to V4-D8 as recommended, both downloads included ([full text](#appendix-a-locked-protocol-v4)). In short:

- **One verdict per dataset.** Four recordings of one Beethoven work count as one work.
- **Test the tests first.** All 13 meters proved valid on music the project already trusts, before any audio, MIDI or notes of the two datasets were opened ([receipt](../../reports/aux-audit-v4/b-meters.json)).
- **Pitch, P1:** the share of chords whose own label fits better than the same chord at the other 11 pitches. JazzSAMBA is judged by the pianist's notes (70% pass, 50% fail), BPSD by F's chroma (80%).
- **Sevenths:** at least 70% of a type's time must be confirmed; at most 50% is a fail; between is inconclusive. A type that is not kept is ignored in training.
- **Left out in advance:** "Almost Like Being in Love" and "Autumn Leaves" (they may touch sealed tests), and one incomplete BPSD recording.

## 2. Results

| | BPSD v3 | JazzSAMBA |
|---|---|---|
| **Outcome** | **ADMIT** | **INCONCLUSIVE** |
| Recordings kept | 124 of 127; all 32 works | 45 of 74 songs |
| Left out | 3 inconclusive for tuning | 24 for the MIDI clock, 5 for timing |
| P1 | **88.2%**, pass (80 needed) | **60.6%**, undecided (70 pass, 50 fail) |
| Recordings that fit another pitch better | 0 | 0 |
| `7`: the seventh is played | 86.7% by notes; 0.954 by sound; kept | 74.6% by notes; kept |
| `min7` | 94.3% by notes; kept | 69.2%, inconclusive |
| `maj7` | too few works (10, 15 needed); masked | 60.0%, inconclusive |
| Labelled hours left / needed | 3.550 / 2.5, each work once | 2.056 / 3.0 |
| Sevenths left / needed | `7` 0.987 h / 0.5 h, each work once | 1.256 h / 0.9 h, but one type kept of two needed |

- **The controls held.** Labels made wrong on purpose win only 0.9% (BPSD) and 3.2% (JazzSAMBA). In both sets, 20 of 20 recordings moved in pitch were followed.
- **BPSD's three inconclusive recordings:** `Op049No2-01_FJ62`, `Op081a-01_FG58` and `Op101-01_FJ62`, 34 to 48 cents off (limit 33).
- **BPSD's `min7`** is only about 0.055 h with each work counted once. The set has no `N` labels.
- **JazzSAMBA's P1** has a song-level interval of 56.1 to 64.8% (no receipt).

## 3. What to know about JazzSAMBA

- **The piano MIDI of all 25 "together" songs runs on a wrong clock.** The files state 75 to 250 bpm, but every one fits its mixture at 175.0 bpm, each with its own lag. This was confirmed independently; it is not our reader. 24 of these songs are INCONCLUSIVE for this reason.
- **Song 58 passed by chance.** Removing it changes nothing.
- **The wrong clock also hid labels.** Through the rule for a silent piano, about 0.23 h became X (ignored).
- **Nobody has scored these songs against their labels with a corrected clock.** It stays that way until a new version is locked.
- **Correcting the clock alone is unlikely to change the verdict.** For the whole set to reach 70%, the "together" songs would need about 86% (coordinator's arithmetic from row counts).
- **The 70% limit is a choice:** no trusted jazz with notes was on disk.
- **Ties count as lost.** 10.8% of the segments are exact ties. Counted as wins, P1 would be 71.5% (no receipt). The limit and the tie rule stay, and a later version must not take them from these numbers.

### Reference check after the audit (29 December 2026)

**This is not a new verdict. JazzSAMBA stays INCONCLUSIVE, and the locked limits stay.** Nothing was scored for JazzSAMBA here.

- **Question:** is the 70% limit for P1 fair for jazz?
- **Data:** the 50 numbered Excel files of [Chord-Jazzification](https://github.com/Tsung-Ping/Chord-Jazzification) (ISMIR 2020), 1,155,155 bytes, commit `b89e15990bcf3a10b957d42d878c57fbd11995e4`. PhatLavar approved the download on 29 December 2026, and all Git blob hashes match. The files are in `data/raw/aux/chord-jazzification`, ignored by Git. No licence was seen in the repository, so they serve this measurement only: no training, no redistribution.
- **Cleaner than a performance:** the authors chose each chord's notes by hand from published pop-jazz piano scores, knowing the chord symbol.
- **Result with the locked strict rule:** P1 is **86.9%** (interval by song 84.6 to 89.1), on 5,890 chords in 50 songs. Exact ties are 10.9%, another pitch fits better in 2.3%, and wrong roots win 0.3%. Left out: 625 extended or other symbols, 27 chords without a symbol or notes, and 158 with fewer than 3 different notes.
- **How to read it, fixed before any share was computed:** a value above 85% says nothing about whether 70% is fair for played jazz. The value is just above 85, and its interval reaches just below it.
- **Consequence:** no new limit is taken from it, and no v5 is drafted on this basis.
- **Not independently verified,** and there is no receipt in the repository.

## 4. What a combined training must know about BPSD

- **Draw by work, not by recording.** The four versions carry the same chord sequence, and their chroma similarity is 0.94 (no receipt).
- **4.3% of the accepted time is copied passages,** which the authors added to make the versions match.
- **Licence, CC BY 3.0:** credit is needed.
- `maj7` is ignored. **`maj7` is still the scarcest type for F.**

## 5. For the record

- **A wording error in the locked text, without effect.** It says that measure 322 of `Op002No3-01` has no score notes. It holds 12 score notes in two long chords. Marking it X remains right. The text also says that the table gives no end time for the inserted silences; the table does list their lengths, and all five match the audio.
- **A known fault in the code, without effect on either verdict.** `v4_decide.collect` counts recordings stopped in part C with 0 hours in the "at best" total. It could only wrongly turn INCONCLUSIVE into REJECT. The code is left as it is, because a change voids the receipts. **Fix it before any reuse.**
- The implementer's 27 readings of open points are in the config.
- The verifier saw "ADMIT" for BPSD in the commit message before it had finished.

### NOT verified

- Any benefit of either dataset for F.
- Whether the chord labels are musically right.
- The "together" songs of JazzSAMBA against their labels with a corrected clock.
- By the verifier: a repeat of part B; the moved-pitch control beyond 3 and 4 recordings; NNLS24 from audio beyond 4 and 6 recordings (JazzSAMBA and BPSD); v3's own sound measurement on BPSD.
- The full test run has no receipt. There is no `result-verification.json`; the verifier's record is its handoff note.

## 6. State of the datasets and next step

| Dataset | State |
|---|---|
| RWC-Pop | qualified, and helped F in [F-RWC-v1](../teachers/F_RWC_V1.md); in F's official training set since F-MIX-v1 |
| BPSD v3 | qualified; tried in F-MIX-v1, not adopted, closed for F |
| JazzSAMBA | inconclusive; not on the list |

**Update, 30 December 2026:** the combined training [F-MIX-v1](../teachers/F_MIX_V1.md) is run and verified: [songs + RWC-Pop, without BPSD](../teachers/F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted). Next step: open, PhatLavar decides. The frozen F + HMM stays the project teacher.

## Appendix A: locked protocol v4

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-aux-audit-v4.md` (sha256 `3a03dd49f2f6bd424b803a48e73266811f0af9e20e37437f5be36778ec5bfa3b`). Only the title line is dropped and heading levels are shifted. Two corrections to its wording stand in [section 5](#5-for-the-record), not in the text.

**LOCKED by PhatLavar on 2026-12-29.** Decisions V4-D1 to V4-D8 approved as recommended, including both downloads: JazzSAMBA (Zenodo 24626406: preferred mixtures, piano MIDI and labels, about 2.6 GB) and BPSD v3 (Zenodo 25488518, 2,120,561,609 bytes). Both only after part B is repeated with tested code. No training is approved. Any later change needs a new version.

Written 2026-12-29 by protocol-designer; revised the same day after the coordinator's tests on data already on disk (section 10). Identity `aux-audit-v4`.

Marks: [R] from a receipt, a committed doc or the project's code; [P] read in the dataset's own paper or record; [C] measured by the coordinator, no receipt (scripts and outputs in `.claude/handoff/aux-audit-v4-measured/`, read by me); [A] my arithmetic; [E] estimate; [Ch] a choice.

**Words used.** A *seventh* is a four-note chord: `7`, `min7`, `maj7`. A *triad* is `maj` or `min`. The *third* is the note that separates major from minor. X means "ignored in training". A *lead sheet* is the written chord plan of a jazz tune; players may depart from it.

#### 1. Question and anti-claims

**Question.** For each dataset separately: do its chord labels fit its audio in time and in pitch, and are its sevenths really played, well enough to put it on the list for one later combined training?

**PhatLavar's direction (2026-12-29, as reported):** first find enough good datasets, then combine them and train once. This audit only says "on the list" or "not on the list". No training on a single dataset follows from it.

**A pass does not show that the data helps F.** AAM passed its audit and did not help. RWC-Pop passed and helped, on 110 known songs only [R].

**Anti-claims to rule out.**
- "The checks cannot fail." Wrong labels and wrong times put in on purpose must be caught. One of my own checks failed this test and was replaced (part F).
- "The labels show the written plan, not the playing." JazzSAMBA is checked against the notes the pianist played.
- "There is a lot of BPSD." Four recordings of a piece count as one piece.

**Prior evidence.** Neither set was audited here before.

#### 2. The two datasets

| | JazzSAMBA | BPSD v3 |
|---|---|---|
| Source | Zenodo 24626406, CC BY-NC-SA 4.0 | Zenodo 25488518, CC BY 3.0 |
| Music | 76 jazz standards, small band | 32 Beethoven first movements × 4 old recordings (1935-1964), solo piano [P] |
| Audio | 48 kHz mixtures [P] | 22,050 Hz mono [P], like SWD, which F already uses [R] |
| Labels | from lead sheets, placed in time by musicians [P]; no check against the sound reported | expert score analysis, moved to the audio by automatic alignment; mean error 25 ms [P] |
| Labelled time | 75 songs: 7.96 h, of which about 0.9 h X; about 7.1 h usable [C], [A] | 14.4 h in all; **3.59 h with each work counted once** [C] |
| Sevenths | `min7` 2.16, `7` 2.09, `maj7` 1.17 h = 5.4 h [C] | each work once: `7` 0.99 h, `min7` about 0.05 h, almost no `maj7` [C] |
| Other types | `maj6` 0.57, `min` 0.34, `hdim7` about 0.21, `dim7` 0.15, `maj` 0.15 h [C] | mostly `maj` and `min`; `dim7` about 0.24 h [C] |
| **Best evidence it brings** | the pianist's own notes as MIDI, for every song [P], [C] | the notes of the score, aligned to each recording [P] |

F's Billboard training songs hold `7` 2.12, `min7` 1.70, `maj7` 0.68 h [R].

**Why these two.** RWC lifted `min7` recall from 11 to 30, but `7` only by 0.7 against C1, and `maj7` data is scarce [R]. JazzSAMBA brings all three; BPSD brings mainly `7`.

**Left out in advance:**
- **"Almost Like Being in Love":** a song with this title is in the sealed Billboard test part. JazzSAMBA lists composers as artists, so a title match alone is enough here.
- **"Autumn Leaves":** GuitarSet uses this chord sequence, by its published description (not checked on file), so the sealed player 04 may play it. F already trains on it through other players, so this is only a precaution. It costs one song. **74 songs remain.**
- **JazzSAMBA's alternate takes:** the same tunes again.
- **`Op057-01_FJ62`:** 4.5 measures are missing [P]. **127 recordings remain.**
- **BPSD, inserted silence** (5 places) and measure 322 of `Op002No3-01`, which has no score notes [P]: X. The table gives no end time for the silences, so their length is read from the audio.

BPSD's authors also copied passages to make all versions match: 1,617 s in WK64, 381 s in FJ62, 153 s in AS35 [C]. These stay and are reported.

#### 3. What others did

| Source | What it says | Use here |
|---|---|---|
| [JazzSAMBA paper](https://arxiv.org/abs/2609.34931), [code](https://github.com/pnlong/jazzsamba) (MIT) | source separation and accompaniment; no chord recognition | names which MIDI is real: the piano's |
| [BPSD paper](https://transactions.ismir.net/articles/10.5334/tismir.196) | alignment figures; notes follow the score, not playing errors | facts, known problems |
| [functional-harmony](https://github.com/Tsung-Ping/functional-harmony) | the BPS-FH source labels, symbolic | origin only |
| [JSIR paper](https://arxiv.org/abs/2610.15356), [labels](https://github.com/MALerLab/JSIR) | corrected lead sheets by ear and removed chords where no harmony is played. Training a pop model on this jazz raised sevenths on JAAH from 33.7 to 41.3%, **but plain triads were then often given a seventh** | part A's piano rule; a warning for the combined training |
| [JAAH](https://github.com/MTG/JAAH) | jazz labelled by people; 103 recordings on disk as 12-bin chroma [R], [C] | trusted jazz for testing. Not a candidate: F needs 24 bins |

No repository was found that checks the chord labels of either dataset against sound. No code is copied. Not candidates, for the record: JSIR (audio by YouTube id only), FaiSonic MMD (no licence, no audio), Jazz Trio Database (audio restricted).

#### 4. Data rules

- **Trusted references, training role only:** Billboard, SWD and GuitarSet train, RWC-Pop with its MIDI, JAAH chroma, jazznet.
- **Never opened:** GuitarSet player 04, Billboard test, `train_hidden`. Dev sets are not used. Only titles are read across all parts.
- Downloaded files are untrusted: read one member at a time, run nothing from them, Python with `-I`. All stays private and out of Git.
- F's input does not change: NNLS24, rollon 1, every second frame, F's fixed normalization.

#### 5. Parts, in order

Each dataset has its own receipts and verdict. v3's code and limits are reused unless a row says otherwise. **Part B is finished before any candidate audio or MIDI is opened.**

##### A. Labels

| Label | Becomes |
|---|---|
| One of F's 14 chord types, bass ignored; N | that type; N |
| JazzSAMBA's "dim, min, alt_b5" | `hdim7`: the table writes half-diminished chords this way |
| 9ths, 11ths, 13ths, other altered chords, anything else | X, as for Billboard |
| JazzSAMBA: a chord during which the piano plays no note | X. Sections without piano hold only 0.25 h [C]. Not called N, because bass or horn may imply a chord |

##### B. Test the tests

| Test | On | Valid if | State |
|---|---|---|---|
| Timing by sound | JAAH; SWD train | at least 70% of good recordings pass both limits, at least 90% of each put-in error is caught | **valid for both**, with the changed error below |
| Timing by notes (new) | RWC-Pop with its MIDI | the same | **valid** |
| Third and seventh by notes (new) | RWC-Pop, one chord-playing track | true labels at least 70%, every false claim at most 50% | **valid** |
| `7` by sound | v3; SWD train | v3's limits | **valid** for `7`; blind for `min7` and `maj7` [R] |
| Pitch of a whole recording | JAAH; SWD train | the recording's own pitch fits best in at least 95% | **valid**: 103 of 103, 38 of 38 [C] |
| Pitch by notes, wrong labels | RWC-Pop, one track; v3's wrong-label draw | at most 50% of segments won | **valid**: 1.0 to 1.4% in five draws; true labels 85.0% [C] |
| Pitch on F's chroma, wrong labels | SWD train | below 80% | **valid**: 0.7 to 0.9% in five draws; true labels 92.9% [C] |
| Tuning | GuitarSet train audio detuned by ±20 and ±40 cents | at least 90% measured within 5 cents | **valid**: 100% of 96 measurements on 24 recordings, worst 4 cents [C] |

A meter that is not valid cannot give a pass.

**The put-in stretch error changed after a result.** v3 stretches the labels by 0.2%. On SWD only 78.9% were caught, limit 90% [C], which would have made BPSD INCONCLUSIVE at once. The cause is length: SWD songs last 169 s in the middle, so 0.2% is only about 0.34 s at the end. A stretch must end about 0.23 s late before the drift limit of 0.15 s can see it at all [A]. In v4 the stretch ends **0.5 s late in every recording**, the size of v3's jump error. It is caught in 100% of SWD and JAAH [C]. Smaller drifts can pass; between the first and last third they stay below 0.15 s, which the limit allows anyway.

##### C. Files, level, tuning, MIDI

- **Files:** md5 of whole ZIPs, CRC of members read singly; exactly the listed recordings.
- **Recording:** decodes, finite, covers the labels, peak at least 0.01, at most 0.1% of samples at full scale; otherwise REJECT for that recording. Level and empty chroma: v3's limits, otherwise INCONCLUSIVE.
- **Tuning, before the pitch check:** more than 33 cents off, or thirds of the recording more than 25 cents apart [Ch]: INCONCLUSIVE. Old recordings can be off pitch or change speed, and F's input uses one tuning per recording.
- **Is the piano MIDI real and does it fit?** Per song: at least 10 different key strengths [Ch]; best time offset against the mixture within 0.10 s; own pitch fits the mixture best among all 12. Otherwise the song is INCONCLUSIVE. How closely notes lie on a strict grid is reported.

##### D. Timing

- **By sound, for both datasets.** This order was fixed before the tests, and the sound meter passed. Timing by notes is reported for JazzSAMBA. BPSD's notes cannot check its timing, because the same alignment placed them.
- **A recording passes** if its offset is within 0.10 s of its group's median and its drift is at most 0.15 s, with at least 5 chord changes in the first and last third. Otherwise it is INCONCLUSIVE.
- **Groups:** JazzSAMBA together (26 songs) and overdubbed (50), before the two left-out songs; BPSD's four versions.
- **The group median** must lie between -0.161 and +0.002 s, the range of F's own sets plus 0.05 s [R], [A].
- **If a JazzSAMBA group lies outside,** the whole group may be moved to the middle of that range (-0.080 s), but only if timing by notes asks for the same move within 0.10 s, counted from RWC's -0.049 s. Otherwise the group is INCONCLUSIVE. Reason: jazz pianists often play a chord slightly before its written place, and F should learn what sounds.
- **Single songs are never moved.** A BPSD group outside the range is INCONCLUSIVE.

##### E. Pitch

| Rule | JazzSAMBA | BPSD |
|---|---|---|
| **P1:** does a chord's own label fit better than the same chord at the other 11 pitches? | **by the pianist's notes**, on segments with 3 or more different notes: at least 70% pass, at most 50% fail, between INCONCLUSIVE | **on F's chroma:** at least 80% |
| P1, reported only | by sound | v3's own sound measurement |
| **P2:** does the recording's own pitch fit best among all 12? | by sound; if not, REJECT for that song; more than 4 of 74 fails the dataset | the same; more than 6 of 127 fails the dataset |
| Controls | K1: 20 recordings moved in pitch, 18 must follow. K2: wrong labels must stay at most 50% | K1 the same. K2: wrong labels must stay below 80% |

- **Why not 80% by sound for jazz.** JAAH's trusted labels win only 52.1% [C]. Solo lines add many notes outside the chord. The limit would reject good jazz, and a limit derived from JAAH (47%) would reject nothing.
- **Why 70% by notes.** The same scoring on one RWC track gives 85.7 and 88.5% [C]. Jazz pianists often leave out the root, so good jazz should score lower. **How much lower is not known: no trusted jazz with notes is on disk. 70% is a choice.**
- **Why F's chroma for BPSD.** That is where trusted values exist: SWD 92.9%, RWC 91.2%, Billboard 85.0% [C], [R]. v3's own measurement gives lower values (RWC 82.6%) and was never run on SWD.
- **P2 uses the scoring that was tested** on JAAH and SWD: the timing meter's chord templates, after moving labels by the group's median offset. It replaces v3's per-song rule.

##### F. Are the third and the seventh really played?

Notes: the pianist's MIDI with pedal for JazzSAMBA, the aligned score for BPSD.

| Step | Rule |
|---|---|
| Which segments are judged | those in which at least 3 different notes sound. The judged share is reported |
| Third is right | the labelled third sounds longer than the other third |
| Seventh is right | the labelled seventh sounds longer than the other seventh **and** at least half as long as the labelled third |

| Share of judged time, per type | Verdict |
|---|---|
| at least 70% | pass |
| at most 50% | fail |
| between; or less than half of the type's time judged [Ch]; or fewer than 15 songs or works | inconclusive |

- **Control on the candidate:** `7` and `maj7` swapped, and thirds flipped, must stay at most 50%, otherwise the check does not count. Triads claimed as sevenths are only reported: a jazz pianist may add a seventh to a plain chord symbol.
- **JazzSAMBA's sevenths are decided by notes alone.** Only 8 to 11 songs have a seventh and the plain triad on the same root [C], too few for the sound meter.
- **BPSD's `7`** is judged by notes and by sound. All 32 works have enough pairs [C]. As in v3, a type stays if one meter passes and none fails.
- **A type that is not kept becomes X,** never a triad.
- **Reported only:** `maj6`, `hdim7`, `dim7`; tunes against solos; the time left if only confirmed segments were used.

**History of this rule, stated openly.**
- **My first rule failed its own test.** On 100 RWC songs, true labels scored 91 to 97%, but labels dealt out at random inside a song scored 52 to 80%, limit 50% [C]. A song stays in one key, so most notes fit most labels. Plain `min` claimed as `min7` passed 74%.
- **Rule and control were then both replaced,** using trusted data only. The new rule was chosen on the 50 odd-numbered songs. The 3-note condition was added after seeing them. It was written down before its result on the 50 even songs was seen. Those songs had been part of the first run of the old rule, so they are not fully fresh.

| One chord-playing track of RWC-Pop [C] | Odd songs | Even songs |
|---|---|---|
| `7` true / plain `maj` claimed as `7` | **70.5%** / 13.2% | 85.2% / 8.0% |
| `min7` true / plain `min` claimed as `min7` | 84.6% / 30.7% | 75.7% / 36.8% |
| `maj7` true / plain `maj` claimed as `maj7` | 78.5% / 6.8% | 85.7% / 7.5% |
| `7` and `maj7` swapped, highest | 2.4% | 4.1% |
| Third true, lowest / flipped, highest | 87.2% / 5.0% | 90.7% / 3.8% |
| Judged time | 88.1% | 89.2% |

- **`7` passed only just on the odd songs.** A good dataset can therefore end between 50 and 70%, which is inconclusive, not a fail.
- **`min7` is the weakest check.** With these values, a 70% pass still means that roughly four in five `min7` labels are right [A].

#### 6. Outcome, per dataset, first match

| Outcome | When | For the combined training |
|---|---|---|
| **INVALID** | a file or pin check stops the run | no verdict; fix and repeat |
| **INCONCLUSIVE** | a needed meter or control is not valid; or P1 is undecided; or a minimum is missed only because of inconclusive recordings or types | not on the list. Not repeated with looser limits; only a new kind of evidence reopens it |
| **REJECT** | P1 or P2 fails; or the third fails for a main type; or a minimum is missed otherwise | not on the list, closed |
| **ADMIT-WITH-MASK** | all minimums met, at least one main type masked | on the list, with that type ignored |
| **ADMIT** | all minimums met, all main types kept | on the list, with a fixed list of recordings |

| Minimum [Ch] | JazzSAMBA | BPSD |
|---|---|---|
| Different pieces | 40 of 74 songs | 24 of 32 works, each with at least one good recording |
| Labelled hours | 3.0 | 2.5, each work counted once (mean of its kept recordings) |
| Sevenths | 0.9 h, and at least two of the three types kept | `7` 0.5 h, each work counted once |
| Main types | `7`, `min7`, `maj7` | `7` only |

**Reasons.** The timing meter wrongly drops 16% of good songs on JAAH and 25% on Billboard. JazzSAMBA should therefore keep about 56 to 62 songs, about 5 h and 4 h of sevenths [A]. SWD lost none. The 0.9 h is v3's rule, a fifth of what Billboard train has. All minimums were set knowing label counts and earlier audits, and no sound of either dataset.

#### 7. What the combined training must know (not decided here)

- **JazzSAMBA is about 77% sevenths, Billboard about 23%** [A]. F may start to hear sevenths everywhere, as JSIR's authors saw. Its share per update must be fixed in advance, and success measured at equal count, as in F-RWC-v1.
- **One combined run cannot say which dataset helped or hurt.** The later protocol should at least compare "all" with "RWC only".
- **BPSD:** draw by work, not by recording.
- **Licence:** RWC and JazzSAMBA both make the model non-commercial. JazzSAMBA adds ShareAlike: what we share and build from it must carry the same licence. Whether that covers a trained model is not settled, so such models stay private until PhatLavar decides otherwise. This is a project rule, not legal advice.
- **BPSD's recordings** are public domain in the EU; its authors say this may differ elsewhere [P]. Private use, with credit.

#### 8. What it cannot show

- Whether either dataset helps F, or suits pop music.
- The bass note, or single wrong labels inside a song.
- In JazzSAMBA, chords stated only by bass or horns: the piano is the only checked player.
- In BPSD, the pianists' playing errors: the notes are the score's.
- Songs left out by timing are not proven wrong.

#### 9. Cost

| Item | Download and disk | Machine time |
|---|---|---|
| JazzSAMBA: preferred mixtures (2.57 GB for all 76), piano MIDI (2 MB), labels (4 MB), read singly from two ZIPs of 16.8 GB | **2.6 GB** | about 0.5 h [E] |
| BPSD v3: one ZIP, 2,120,561,609 bytes, read without unpacking | **2.1 GB** | about 0.9 h [E] |
| Features, receipts, rest of part B | under 1 GB [E] | about 0.3 h [E] |
| **Total** | **about 5 to 6 GB** | **about 1.7 h, limit 4 h** |

Hours are scaled from RWC-Pop: 0.38 h predicted for 6.7 h of audio [R]. A 5-song trial comes first; "too slow" means stop and report. No GPU. PhatLavar has nothing to listen to or check.

**For the implementer.** New: two label readers, single-member download with CRC, notes rules, timing by notes, P2 by templates, tuning per third, MIDI checks, counts per work. Rewrite the measuring scripts as tested code; it must give section 10's numbers again before any candidate file is opened. No tracked path segment named `aux`.

#### 10. Measured before the lock [C]

Trusted data, ZIP directories and label files only. No audio, MIDI or notes of either candidate were opened.

| Item | Result | Effect |
|---|---|---|
| 1. Timing by sound, JAAH (103) | 83.5% pass both limits; errors caught 97.1 to 100% | valid for jazz |
| Timing by sound, SWD train (38) | 100% pass; jump and shifts 100% caught, stretch 0.2% **78.9%**, stretch 0.5 s 100% | valid for classical, after the change in part B |
| 2. Chroma pitch share | SWD 92.9%, JAAH **52.1%** | part E rewritten; the former "second way" to pass P1 is dropped |
| 3. Notes rule on RWC | first rule failed, second valid | part F |
| Timing by notes on RWC | whole band, 100 songs: 96% pass, all errors caught. One track, 50 odd songs: 92% pass, 98 to 100% caught | helper meter |
| 4. JazzSAMBA labels, 75 songs | section 2. Songs with at least 5 s of a type: `7` 73, `min7` 69, `maj7` 59. No title occurs twice | enough songs for each main type |
| 5. JazzSAMBA files | preferred mixture and piano MIDI exist for all 76 songs, with CRCs | the download is possible |
| 6. BPSD labels | 128 recordings; 27% of the chords (12,114 of 44,756) are shorter than 0.5 s | reported in the audit |
| 7. `7` by sound on SWD | separation 0.912 [0.878, 0.942], 36 songs | valid for `7` in piano and voice music |

- **JAAH was first measured wrongly:** its 12 bins start at C and were read from A. `jaah2.txt` holds the right result.
- **JAAH's median offset is -0.267 s.** The coordinator puts this down to JAAH's own clock. I am not sure: chords played early would push it the same way. That is why part D has a rule for a shifted jazz group.

**Last tests, run after this revision by the coordinator, limits unchanged [C]:** `wrong_labels.py`, `tuning.py` and `counts74.py` with their outputs. The three "to run" rows of part B all passed. As a harder test, reported only, labels dealt out inside the same song win 24.6% by notes and 25.7% on SWD's chroma, also below the limits. Detuning was simulated by the sample rate given to the meter.

**Recount for 74 songs:** 7.88 h; `min7` 2.15, `7` 2.08, `maj7` 1.15, X 0.87, `hdim7` 0.22 h; 0.24 h in sections without piano. Songs with at least 5 s: `7` 72, `min7` 68, `maj7` 58.

**Nothing remains to be measured before a lock.** The implementer must still repeat all of part B with tested code before any candidate file is opened.

#### 11. Decisions for PhatLavar

| ID | Question | Recommendation | Plain reason |
|---|---|---|---|
| **V4-D1** | Use this plan, with one verdict per dataset? | yes | the checks were tested on trusted music, and the rules exist before any candidate audio is opened |
| **V4-D2** | Download JazzSAMBA's mixtures, labels and piano notes: 2.6 GB, Zenodo 24626406, non-commercial? | yes; opened only after part B is repeated with tested code | the best source of all three four-note chords, and it shows which notes were played |
| **V4-D3** | Download BPSD v3: 2.1 GB, Zenodo 25488518, free licence? | yes, second priority | more `7`; but only 32 pieces, in a style far from pop |
| **V4-D4** | Leave out "Almost Like Being in Love" and "Autumn Leaves"? | yes | both may touch sealed tests; costs two songs |
| **V4-D5** | Ignore jazz passages in which the piano is silent? | yes | F should not learn a chord that nobody plays; costs about 0.25 h |
| **V4-D6** | Accept jazz chords only if the pianist's notes confirm them at least 70% of the time? | yes | sound alone cannot judge jazz. The 70% is a choice, because there is no trusted jazz with notes to compare with |
| **V4-D7** | Use these minimums, and count BPSD's pieces only once? | yes | four recordings of one piece are not four pieces |
| **V4-D8** | Keep any model trained on JazzSAMBA non-commercial and private? | yes | its licence is stricter than RWC's |

Approving D1 does not approve D2 or D3.

#### 12. Assumptions and risks

| ID | Assumption or risk | What covers it |
|---|---|---|
| R1 | JAAH stands for modern small-band jazz | many tracks are old, and its chroma differs from F's; timing by notes is a second view |
| R2 | The notes rule was tested on pop, not jazz | the 50-70% zone gives INCONCLUSIVE, not REJECT |
| R3 | Players depart from the lead sheet | part F judges each type; single departures stay |
| R4 | Pianists leave out the root or play early | the rule for third and seventh needs no root; group median and group move |
| R5 | The pianist's solo lines count as chord notes | passing notes are short; tunes and solos are reported apart |
| R6 | The MIDI may have been edited or made by a program | checks in part C; the paper calls it ground truth |
| R7 | Noise, old sound and many short chords in BPSD | checks per recording; judged share must reach half |
| R8 | Rules were changed after results on trusted data | stated in parts B, E and F; no candidate sound was seen |

**Still a choice:** 70 and 50% for pitch by notes; half of the time judged; 25 cents; 10 key strengths; the minimums.

#### 13. NOT verified

- I ran nothing. I read the coordinator's scripts and outputs, and the numbers here match them, but there is no receipt and no independent repeat.
- The 100 RWC songs of the notes test include songs that AUX-AUDIT-v3 left out. The "chord-playing track" was picked by a rule (most time with 3 or more notes), not checked.
- Anything about the candidates' sound or notes: pedal in the MIDI, its fit to the mixtures, length of BPSD's silences.
- JazzSAMBA's README. GuitarSet's use of "Autumn Leaves" on file.
- Time estimates; reading single members from Zenodo at this scale.
- Legal questions: ShareAlike and models; the recordings' status outside the EU.
- I read the JazzSAMBA and JSIR papers in full and the BPSD paper in part. My repository search was short.
- PhatLavar's direction, as reported by the coordinator. `git status` (no shell).

No skill was used; the v3 note served as the template.
