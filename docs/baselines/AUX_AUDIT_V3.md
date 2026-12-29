# AUX-AUDIT-v3: RWC-Pop (`aux-audit-v3`)

[Vietnamese](AUX_AUDIT_V3-VIE.md)

**Status (28 December 2026): run and checked by the result-verifier. RWC-Pop is ADMIT, as a candidate only.** Nothing is trained, and this document authorizes no training.

## In plain words

RWC-Pop is a set of 100 full pop songs with chord labels. F often writes a four-note chord as a plain three-note chord, and these songs hold many four-note chords ("sevenths": `7`, `min7`, `maj7`). The computer checked three things, with nobody listening:

- **Do the labels match the music in time?** Yes, for 94 of the 99 songs that could be measured.
- **Do the labels match the notes?** Yes: the labelled chord fits best in 82.56% of the segments, and 80% was required.
- **Is the fourth note really there?** Yes, by the limits set in advance. For `min7` and `maj7` this rests on one source only, the songs' note files (MIDI).

**What is left: 94 songs, 6.103 hours with labels, 1.780 hours of them sevenths.** Whether these songs make F better is not known. That needs its own training study.

| Item | Path |
|---|---|
| Config | [aux-audit-v3.json](../../configs/auxaudit/aux-audit-v3.json) |
| Code | [v3_meters.py](../../src/acr/experiments/auxaudit/v3_meters.py), [v3_audit.py](../../src/acr/experiments/auxaudit/v3_audit.py), [v3_decide.py](../../src/acr/experiments/auxaudit/v3_decide.py); [meters.py](../../src/acr/data/auxaudit/meters.py), [rwc.py](../../src/acr/data/auxaudit/rwc.py) |
| Tests | [test_aux_audit_v3.py](../../tests/test_aux_audit_v3.py), [test_aux_audit_v3_run.py](../../tests/test_aux_audit_v3_run.py); full suite at `614f5a3`: 50 modules, 665 tests, 0 failed |
| Receipts | [reports/aux-audit-v3/](../../reports/aux-audit-v3), decision in [g-decision.json](../../reports/aux-audit-v3/g-decision.json) |
| Commits | `614f5a3` (code, parts A and B, tag `exp/aux-audit-v3`), `4cb28b6` (parts C to G and the decision) |

## 1. Question

Do RWC-Pop's chord labels fit the 2026 audio in time and in pitch, and are its sevenths audible in the input F sees, well enough to be offered to a later training protocol?

## 2. Rules

LOCKED by PhatLavar on 2026-12-28, with all seven decisions as recommended ([full text](#appendix-a-locked-protocol-v3)). In short:

- **Labels:** F's 14 chord types and N are kept, and the bass note is dropped. Everything else is X (ignored), as for Billboard.
- **Test the tests first.** Each meter had to work on songs the project already trusts, and catch errors put in on purpose, before any RWC audio was scored.
- **Timing:** a song stays if its labels lie within 0.10 s of the set's own median offset and drift by at most 0.15 s. A song that is off by a constant amount may be moved, if two meters agree afterwards.
- **Pitch:** the rule of [v1.2.1](AUX_AUDIT_V1_2.md), unchanged.
- **Sevenths:** each type is kept only if at least one of two meters passes and none fails. One meter listens to the sound, the other reads the MIDI.
- **Minimums:** 50 songs, 3.5 labelled hours, 0.9 h of sevenths.

**What was known in advance.** The two sound meters were tried on 122 Billboard training songs before the lock, and that trial changed several limits, including the minimums. The locked note lists these changes in its section 10. None of the limits was set knowing RWC's sound.

## 3. Results

### Files and labels (parts A and C)

- **Download:** 310 files, 4,078,785,359 bytes; every published hash matches. The audio is 100 WAV files, 44.1 kHz, stereo, 16-bit, 6.727 h. The MIDI is 102 files, 6,150,503 bytes.
- **Labels:** 13,467 segments; 6.413 h labelled inside the audio, 1.891 h of them sevenths. 0.314 h have a label F has no class for and are ignored.
- **Overlap:** no song shares its title with any of 883 Billboard titles.
- **Audio:** 99 songs pass. P061 is inconclusive: 2.81% of its chord frames have empty chroma (limit 2%).

### Do the meters work? (part B, 245 Billboard training songs not used in the trial)

| Meter | Result | Limit | Valid |
|---|---|---|---|
| Timing, offset within 0.10 s | 82.9% of songs | 80% | yes |
| Timing, offset and drift | 75.5% | 70% | yes |
| Timing, errors put in on purpose | 96.7%, 98.0%, 100% and 100% caught | 90% each | yes |
| Beats, good labels and shifted labels | 90.4% and 90.4% | 90% each | yes |
| Sound of `7` | pop 0.786; known answers 0.918 | 0.60; 0.90 | yes |
| Sound of `min7` | pop 0.650; known answers **0.817** | 0.60; 0.90 | **no, blind** |
| Sound of `maj7` | pop 0.792; known answers **0.822** | 0.60; 0.90 | **no, blind** |

"Known answers" are jazznet piano chords, where the right answer is certain. A value of 0.50 is a guess and 1.00 is perfect. A blind meter cannot count for or against a type.

### Timing (part D)

RWC's median offset is −0.063 s, inside the allowed range. Of 99 songs, 94 are fine as they are, one was moved and four are inconclusive. P033 and P036 pass by sound but lie off the beat; the beat meter does not decide.

### Pitch (part E, 95 songs)

| Check | Result | Requirement |
|---|---|---|
| P1, segments where the label fits best | 9,958 of 12,061 = **82.56%** | at least 80% |
| P2, songs that fit another pitch better | 1 (P031, rejected) | at most 5 |
| K1, songs moved in pitch on purpose | 20 of 20 followed | at least 18 |
| K2, wrong labels | 7.5%, fails P1 as it should | must fail |
| K3, GuitarSet training recordings | 96.9%, 0 flagged | must pass |

On the chroma F actually sees, RWC's labels fit best in 91.2% of segments. For the Billboard songs F trains on, it is 85.0%.

### Sevenths (part F)

| Type | MIDI: the seventh sounds | Limit | Sound meter | Kept |
|---|---|---|---|---|
| `min7` | 82.7% of its time | 70% | 0.875, does not count (blind) | yes |
| `7` | 79.0% | 70% | 0.846, pass | yes |
| `maj7` | 78.5% | 70% | 0.880, does not count (blind) | yes |

### Songs left out or moved

| Song | Result | Reason |
|---|---|---|
| P031 | rejected | its labels fit better at another pitch |
| P030 | inconclusive | offset −0.309 s, drift 0.202 s |
| P093 | inconclusive | 0.125 s from the median; after a trial move its chords lie 0.141 s off the beat |
| P041, P062 | inconclusive | too few chord changes to measure drift |
| P061 | inconclusive | empty chroma, above |
| P096 | **kept, moved** by +0.117 s | allowed by the rule, but doubtful ([section 5](#5-how-firm-this-is)) |

### Hours kept

| `maj` | `min` | `min7` | `7` | `maj7` | `maj6` | N | `sus4` | `dim` | `sus2` | `aug` | `hdim7` | `min6` | `dim7` | `minmaj7` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.848 | 0.938 | 0.863 | 0.462 | 0.454 | 0.158 | 0.116 | 0.094 | 0.055 | 0.036 | 0.028 | 0.026 | 0.020 | 0.005 | 0 |

## 4. Decision

**ADMIT, candidate only.** 94 songs, 6.103 h labelled and 1.780 h of sevenths, against minimums of 50, 3.5 h and 0.9 h. No chord type is masked. The result-verifier reached the same outcome with its own code before it opened the receipt.

## 5. How firm this is

- **`min7` and `maj7` rest on the MIDI alone.** Without them, 0.462 h of sevenths remain, below the 0.9 h minimum, and the outcome would not be ADMIT.
- **Pitch passes by a small margin.** Over random redraws of the songs, P1's 95% interval is 79.8 to 85.1%, and 3.6% of the redraws fall below 80%.
- **`maj7`'s MIDI share is also uncertain.** Its song-level interval is 69.1 to 86.3%, which reaches just below the limit of 70%.
- **The beat meter passes by the smallest possible count,** 94 of 104. The other ten recordings have no chord change to measure.
- **P096's move is doubtful.** The MIDI fits the unmoved labels better. Its distance to the beat also grows from 0.046 to 0.084 s, still inside the limit. Without this song, 93 songs and 6.027 h remain, and the outcome is the same.

The two intervals and the 3.6% are in no receipt.

## 6. What a training protocol must know

- **Use only the 94 songs.** P030, P031, P041, P061, P062 and P093 stay out.
- **Settle P096 in advance:** moved, unmoved or left out.
- **Plain labels can sit on a sounding seventh.** While the label says plain `min`, the MIDI has a sounding minor seventh for 33% of the time. For plain `maj` it is about 8% for each kind of seventh.
- **Sixths:** in `maj6` chords the MIDI has the sixth for only 56.3% of the time (reported only, no limit).
- **Amount:** 1.780 h of sevenths, against about 4.5 h in the Billboard songs F already trains on.
- **Licence, CC BY-NC 4.0:** every model trained on RWC-Pop, and every student of such a model, is labelled non-commercial. This is a project rule, not legal advice. Audio and features stay private and out of Git.

## 7. Limits

- The songs come from one production, 100 songs, 80 of them Japanese.
- The audit cannot confirm major against minor on the same root, the bass note, or single wrong labels inside a song.
- It cannot tell which note is the root when two chords share the same notes, such as `min7` and `maj6`.
- Songs left out by timing are not proven wrong. About one in five good songs is expected to fail this test.

### NOT verified

- Any benefit for training F.
- Whether the chord labels and the MIDI were made independently. If not, the MIDI meter is partly circular.
- Pitch measurements beyond 5 re-measured files, NNLS24 features beyond 4 songs, and the audio of control K3.
- That part B ran only once on the 245 songs.
- There is no `result-verification.json`; the verifier's record is its handoff note.

## 8. For the record

- **The code check ran twice.** The first run differed from the trial in four figures. The causes were thirds of the song measured by the clock, one song without a usable chord, and one shared random stream. `v3_meters.py` was changed and the second run matched. This happened before the 245 songs were opened. The [receipt](../../reports/aux-audit-v3/b-code-check.json) was overwritten and does not show it.
- The implementer's readings of open points are in the config. The verifier found that none of them changes the outcome.
- The [setup receipt](../../reports/aux-audit-v3/setup-verification.json) says that the full test suite was not run. It was run afterwards, at `614f5a3`; that run has no receipt.

## 9. Next step

**Update, 29 December 2026:** the training study for F with RWC-Pop, [F-RWC-v1](../teachers/F_RWC_V1.md), is run and verified: [RWC HELPS](../teachers/F_RWC_V1.md#training-29-december-2026-rwc-helps-candidate-only) on the same 110 exposed songs, candidate only. The frozen F + HMM stays the project teacher.

## Appendix A: locked protocol v3

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-aux-audit-v3.md` (sha256 `1d4006aee89f398d0c3095a66cc9bbade04c8afba9352f81e41e3b7fe4d38a0b`). Only the title line is dropped and heading levels are shifted. Not edited after results.

**Status: LOCKED by PhatLavar on 2026-12-28.** All seven decisions D1 to D7 approved as recommended, including the MIDI download (D2). Written 2026-12-28 by protocol-designer, amended after the coordinator's label counts and a trial on Billboard train. Identity `aux-audit-v3`. No training. No RWC audio was opened, and no timing or seventh meter was run on RWC.

#### Tóm tắt cho PhatLavar

**Vì sao xem bộ này.** F hay viết thiếu hợp âm bốn nốt (như `min7`, `7`, `maj7`): nó chỉ ghi ba nốt đầu và bỏ nốt thứ tư. RWC-Pop có 100 bài pop có giọng hát, phần lớn có trống, với khoảng 1,9 giờ hợp âm bốn nốt. Dữ liệu Billboard đang dùng để dạy F có khoảng 4,5 giờ loại này.

**Bản kế hoạch này chỉ kiểm tra dữ liệu, chưa dạy F.** Máy tự làm hết, bạn không phải nghe hay kiểm tra bằng tay. Máy trả lời ba câu:

1. **Nhãn có khớp giờ với nhạc không?** Nhãn được viết cho đĩa CD cũ, còn nhạc là bản phát hành năm 2026. Đây là rủi ro lớn nhất.
2. **Nhãn có đúng với nốt đang vang không?**
3. **Nốt thứ tư có thật sự nghe thấy không?** Nếu không chứng minh được, đoạn đó bị bỏ qua, không đem dạy F.

**Đã thử trước cách đo trên 122 bài Billboard quen thuộc.** Kết quả làm thay đổi kế hoạch như sau:
- Máy nghe được nốt thứ tư, kể cả trong nhạc có hát và trống. Vì vậy file nốt nhạc (điều 2 bên dưới) không còn bắt buộc.
- Máy bắt được ít nhất 97 trên 100 lỗi giờ do ta cố tình tạo ra. Cái giá: khoảng 1 trong 5 bài tốt bị bỏ nhầm.
- Vì cái giá đó, mức tối thiểu được hạ xuống. Nếu giữ mức cũ, một bộ dữ liệu tốt cũng dễ bị trượt oan.

**Kết quả có thể là:** nhận, nhận nhưng che bớt một số nhãn, loại, hoặc chưa kết luận được. Kể cả khi được nhận, việc dạy F vẫn cần một kế hoạch riêng.

**Bảy điều bạn cần quyết định:**

1. **Dùng kế hoạch này?** Nên có.
2. **Tải thêm khoảng 6 MB file nốt nhạc (MIDI)?** Nên có. Không bắt buộc, nhưng cho thêm một bằng chứng về nốt thứ tư.
3. **Nếu cả bài bị lệch đều một khoảng, cho máy dời nhãn lại cho khớp?** Nên có. Mọi lần dời đều được ghi lại.
4. **Bỏ qua hợp âm bốn nốt nếu không chứng minh được nốt thứ tư có vang?** Nên có.
5. **Bỏ qua các loại nhãn hiếm mà F không có?** Nên có. Mất 4,6% thời gian, đúng cách đang làm với Billboard.
6. **Mức tối thiểu để nhận: 50 bài, 3,5 giờ nhãn, trong đó 0,9 giờ hợp âm bốn nốt; nhiều nhất 5 bài sai cao độ?** Nên có.
7. **Ghi rõ "phi thương mại" cho mọi model sau này học từ bộ này?** Nên có, vì giấy phép yêu cầu vậy.

---

Marks: [M] measured by me from local text files; [C] measured by the coordinator, no receipt; [P] the coordinator's trial (section 10); [A] my arithmetic; [E] estimate; [Ch] a choice.

#### 1. Question and anti-claims

**Question.** Do RWC-Pop's chord labels fit the 2026 audio in time and in pitch, and are its sevenths audible in the input F sees, well enough to be offered to a later training protocol?

**Anti-claims to rule out.**
- "It passes because the checks cannot fail." Errors put in on purpose must be caught.
- "The seventh seems present only because it belongs to the key or is sung." The seventh test compares the same root in the same song.
- "The labels look bad only because vocals and drums hide the chords." Billboard train, also full pop mixes, is the reference.

**Prior evidence.** RWC-Pop was never audited here. `docs/baselines/F_AUXILIARY_DATA_PLAN.md` line 86 parked it as "only if the lab purchases RWC". That reason is gone: RWC 2.0 is public. F-AAM-v1 (NO USEFUL GAIN) closed auxiliary data for F; the coordinator reports that PhatLavar reopened the search on 2026-12-28. This is new data with a new reason, not a rescue of AAM.

#### 2. What the label files already show (no audio)

| Fact | Value | Source |
|---|---|---|
| Files | 100 chord CSVs, 13,467 segments, about 1.8 s each | [M], [A] |
| Labelled time | 6.779 h, of which 6.466 h kept by the rule in part A | [C] |
| Kept, hours | maj 3.003, min 0.977, min7 0.929, maj7 0.497, 7 0.465, N 0.169, maj6 0.158, sus4 0.096, dim 0.055, sus2 0.038, aug 0.028, hdim7 0.026, min6 0.020, dim7 0.005 | [C]; sum checked [A] |
| Ignored | 0.313 h = 4.62%: modifiers 0.193 h, 9/11/13 chords 0.120 h | [C] |
| Sevenths | **1.891 h**, against 4.5 h in Billboard train (min7 1.70, maj7 0.68, 7 2.12) | [C]; `reports/p0/qualities.csv` |
| Label end minus audio length in `metadata.csv` | 91 songs 2.03 to 2.05 s; the last track of each of the 7 CDs 0.03 to 0.05 s; **song 030: 2.23 s; song 091: 1.03 s** | [M], [A] |

**Reading of the last row (inference).** Old CD copies carried a 2-second gap after each track, except the last one. The surplus would then sit at the end, and the starts would agree. It proves nothing about time inside a song. The surplus, about 0.05 h and almost all N, is still in the hours above; part A removes it.

**Disclosure.** I saw these facts, compared the first chord times of song 001 with its beats (most within a few hundredths of a second), and knew the trial in section 10 before setting the present limits.

#### 3. Sources searched (rules 25-26)

| Source | Licence | Use |
|---|---|---|
| [rwc-annotations](https://github.com/rwc-music/rwc-annotations) at commit `0a1a6c31` | CC BY-NC 4.0 | **Used:** chords, beats, metadata. Its changelog says beats were checked by sonification. Its chords README says Cho and Bello's labels were only converted to a new format (April 2026) and names a 10 ms resolution; the files are written to 1 ms. No issue title found mentions a chord offset |
| Its aligned MIDI, same commit | CC BY-NC 4.0 | **Wanted (D2).** Its README says it was re-aligned for RWC 2.0 and all alignments were checked by hand |
| [RWC Revisited](https://transactions.ismir.net/articles/10.5334/tismir.326), TISMIR 2026 | CC BY 4.0 | The audio comes from the original CD masters. Nothing on chord timing |
| [Zenodo 18656623](https://zenodo.org/records/18656623) | CC BY-NC 4.0 | Size and md5 of `RWC-P.zip` match the coordinator's |
| [mirdata](https://github.com/mir-dataset-loaders/mirdata) `rwc_popular` | BSD-3 | Same audio md5. **Not used as a tool:** it reads files but checks no timing |
| [Cho and Bello's labels](https://github.com/tmc323/Chord-Annotations) | none stated | Made by music students, checked by two annotators. Nothing on alignment |
| [arXiv 2512.22621](https://arxiv.org/html/2512.22621), thesis; [code](https://github.com/PierreRL/AutomaticChordRecognition) | paper CC BY 4.0; code: no licence | **Idea only, no code:** find the time lag between sound changes and chord changes. It warns that the match repeats at musical intervals |
| [ChordSync](https://github.com/andreamust/ChordSync) | MIT | **Rejected:** it re-times labels with a trained model; its README does not offer a check of existing times |
| [ChoCo](https://github.com/smashub/choco), [beat_this_annotations](https://github.com/CPJKU/beat_this_annotations) | CC BY 4.0; MIT | **Not needed:** ChoCo lists the same 100 songs; the beats are already merged into rwc-annotations |

All web pages were read through page extraction. No ready-made tool for this check was found.

#### 4. Data and protected sets

- **RWC:** `data/raw/aux/rwc-pop/download/`: `annotations/` and `RWC-P.zip` (4,071,840,278 bytes, md5 `960a11a2d7fb603ad0dae8428f53d4f0`). The ZIP is untrusted: read one member at a time, run nothing from it, Python with `-I`.
- **Trusted references, train role only:** Billboard train (367 songs, chroma only, full pop mixes), SWD train (38 recordings), GuitarSet train chord recordings (players 00-03). All are in the local cache `data/processed/whole-record-nnls1/full/`, made with F's recipe. jazznet's F-AUX-v1 cache serves as a known-answer control.
- **Trial split:** 122 Billboard train songs were used in the trial. Part B decides on the **other 245**. The config lists the 122 IDs.
- **Never opened:** GuitarSet player 04, Billboard test and `train_hidden`. Billboard dev and other dev sets are not used either. Only titles and artists in `splits/billboard-v1.csv` are read for every partition.

#### 5. Parts, in order

Each part has its own receipt and can run alone. **Part B comes before any RWC audio is scored.** If a test in B fails, the part that needs it cannot give a pass.

| Part | What | Needs | Time [E] |
|---|---|---|---|
| A | Labels, overlap by title | text files | seconds |
| B | Test the tests on trusted songs | local caches | 5-10 min |
| C | ZIP, files, NNLS24 features | audio | about 6 min |
| D | Timing | A, B, C | 2-5 min |
| E | Pitch check with controls | audio | about 10-15 min |
| F | Are the sevenths audible? | B, C, MIDI if D2 is approved | 2-5 min |
| G | Decision | all receipts | seconds |

**Total about 30-45 minutes with 6 workers [E]**, from the AAM rates. **Hard limit 2 h.** A 5-song trial predicts the time first; "too slow" means stop and report, not a verdict. The PC should be idle.

#### 6. Rules per part

##### A. Labels and overlap

| Label | Becomes |
|---|---|
| One of F's 14 chord types, with or without a slash bass | that type; the bass is dropped, as for Billboard |
| N | N |
| Anything else: modifiers such as `sus4(b7)` or `maj(*3)`, 9/11/13 chords | X, ignored |
| Time after the end of the audio | removed |

- This is the exact rule used for Billboard, so F sees one label system.
- 203 plain major or minor segments have a bass note outside the chord [M]. They stay as they are, like in Billboard, and their time is reported.
- **Overlap:** normalized title plus artist against all Billboard partitions. A match drops the song. A title-only match is listed. I tried about 60 of the 100 titles: no exact match; the closest is "promise" against Eric Clapton's "Promises", another artist [M]. GuitarSet and SWD hold other material by design. **No sound fingerprint:** for the partitions that matter most it would need protected chroma.

##### B. Test the tests

| Test | On | Valid if | Trial [P] |
|---|---|---|---|
| Sound meter, offset | 245 Billboard songs | at least 80% within 0.10 s of their median | 89.3% |
| Sound meter, offset and drift together | the same | at least 70% pass both limits of part D | 81.1% |
| Sound meter, errors put in: stretch 0.2%; jump of 0.5 s in mid-song; whole shifts of 0.2 and 1 s | the same | at least 90% of **each** kind caught | 97.5%; 100%; 99.2% and 100% |
| Seventh meter, pop mixes, per type | the same | separation at least 0.60 | min7 0.741, 7 0.805, maj7 0.772 |
| Seventh meter, shuffled labels, per type | the same | the 95% interval contains 0.50 | not run |
| Seventh meter, known answers, per type | jazznet against its plain triads, same root | separation at least 0.90 | not run |
| Beat meter, known good and put-in error | GuitarSet train chord recordings with a beat of at least 0.4 s | at least 90% within 0.10 s, and at least 90% of 0.2 s shifts caught | not run |

- **Why 80% and 70%.** Each lies about 2.6 standard errors below the trial, counting the sampling of both the 122 and the 245 songs [A], so a meter as good as in the trial passes about 99% of the time. A meter that guessed would reach about 4%. The old 90% would probably have failed, partly because of Billboard's own label errors. The 90% for put-in errors stays: that is what protects F.
- If a seventh-meter test fails for a type, the meter is **blind** for that type.
- The median offsets of SWD and GuitarSet train are also measured; part D uses them.
- **First, a code check:** the new code must give the trial's figures again on the 122 songs. A difference is explained before the 245 are opened.

##### C. Files and features

| Check | Rule | If not |
|---|---|---|
| ZIP | size and md5 | STOP, download again |
| Inventory | exactly `RWC_P001` to `RWC_P100`, one WAV each | STOP |
| Song | decodes, finite, length within 0.1 s of `metadata.csv`, peak at least 0.01, at most 0.1% of samples at full scale | song REJECT |
| Features | F's own route: mean of channels, 44.1 kHz, pinned plugin and transform, rollon 1, the plugin's own tuning, every second frame, F's fixed normalization | hash mismatch: STOP |
| Level | the song's median frame peak lies inside the 1st-99th percentile of F's training songs (F-AUX-v1's input check) | song INCONCLUSIVE |
| Empty chroma | frames with a chord label and all-zero chroma are ignored; more than 2% of a song's chord frames | song INCONCLUSIVE |

##### D. Timing

**Sound meter, decides.** Slide the labels from -3 to +3 s in 0.046 s steps over F's chroma; the best offset puts the most sound on the labels' notes. Drift is the best offset of the last third minus that of the first third.

- **Thirds are thirds of the song's chord-labelled time**, not of the clock, so a part without labels cannot occur. If the first or last third has fewer than 5 chord changes, there is no drift value and the song is INCONCLUSIVE.
- **Offsets are measured from RWC's own median**, as in the trial. Billboard's median is -0.108 s [P], and AAM's labels fitted best at 0 on F's coarser grid, so different sets have different constants. Using Billboard's constant could reject good RWC songs.
- **RWC's median itself** must lie within the range of the medians of F's three training sets, plus 0.05 s on each side. Outside it, the whole set counts as shifted.

| Song result | When |
|---|---|
| **OK** | offset at most 0.10 s from RWC's median, and drift at most 0.15 s |
| **SHIFTED** (D3) | one constant offset of 0.10-3 s, drift within the limit, and after the move both meters are within 0.10 s. The move is recorded. The same rule holds for the whole set |
| **INCONCLUSIVE**, song left out | anything else |

**Beat meter, helper only.** Median distance from each chord change to the nearest beat. It no longer vetoes songs, for three reasons:
- **It cannot be tested on pop.** GuitarSet is solo guitar, and its recordings are too short to test drift.
- **It is blind to errors of whole beats.** At 120 beats per minute, a random shift would still pass it in about 40% of cases [A].
- **The sound meter already catches the put-in errors.**

It confirms a move, and disagreements are listed. If it fails in part B, no song is moved.

**The price of these limits.** About 19% of good songs are left out by mistake [P]. Looser limits (0.15 and 0.20 s) would miss about one in six stretches and one in five 0.2 s shifts [P], so the strict ones stay.

##### E. Pitch check

The v1.2.1 rule and code, unchanged, on every encodable chord segment of the songs left after C and D. A second view runs the same scoring on F's chroma, for RWC and for Billboard train.

| Rule | Limit |
|---|---|
| P1, segments won | at least 80% |
| P2, a song fits better when all its labels are moved to another pitch | that song REJECT; more than 5 such songs: the dataset fails |
| K1, 20 songs with audio moved in pitch | at least 18 follow |
| K2, wrong labels | must fail P1 |
| K3, GuitarSet train | must pass |
| Tuning | a song more than 33 cents off is INCONCLUSIVE |

**Weak point.** Voice, drums and bass add notes outside the chord, so real mixes should score below AAM's 95%. K3 is solo guitar and cannot show that good pop mixes pass. Therefore, if P1 fails but RWC's share on F's chroma is no more than 5 points below Billboard train's, the result is INCONCLUSIVE, not REJECT.

##### F. Are the sevenths audible? Separately for min7, 7, maj7

- **Sound meter.** Energy on the seventh, divided by the energy on the three triad notes. Compare each seventh segment with plain triads of the **same root and same triad in the same song** (segments of at least 0.5 s, at least 2 on each side). "Separation" is the chance that the seventh segment scores higher: 0.50 means no difference. Mean over songs, 95% interval from 10,000 song draws, seed 20261228.
- **MIDI meter (if D2).** Share of labelled time in which the seventh sounds for at least half of the segment, without drums and the voice track.

| Meter | Pass | Fail | Otherwise |
|---|---|---|---|
| Sound | at least 0.60, and interval above 0.50 | upper end of the interval below 0.60 | inconclusive; always so when blind (part B) or with fewer than 15 usable songs |
| MIDI | at least 70% | at most 50% | inconclusive |

**A type is kept if at least one meter passes and none fails.** Otherwise its time becomes X. It is never rewritten as a plain triad.

**The difference to Billboard is reported, not a limit.** The trial's intervals reach 0.10 to either side for min7 and maj7, and 0.06 for 7 [P]. The former margin of 0.05 was smaller than that and would have failed good types by luck.

Reported only: how often a plain triad has a sounding seventh in the MIDI (missed sevenths), and both meters for maj6.

##### G. Outcome, first match

| Outcome | When |
|---|---|
| **INVALID** | a pin or file check stops the run. No verdict |
| **INCONCLUSIVE** | the sound timing meter or a pitch control is not valid; or P1 falls under the exception above; or a minimum below is missed only because of inconclusive songs or types |
| **REJECT** | P1 or P2 fails; or a minimum is missed otherwise |
| **ADMIT-WITH-MASK** | all minimums met, at least one seventh type masked |
| **ADMIT** | all minimums met, all three types kept |

**Minimums [Ch]: 50 songs, 3.5 labelled hours, 0.9 h of kept sevenths** (one fifth of Billboard train's). What a good dataset should leave [A]:

| Case | Songs | Hours | Sevenths | If 7 is masked | If maj7 is masked | If min7 is masked |
|---|---|---|---|---|---|---|
| Timing only (81.1% stay) | 81 | 5.2 | 1.53 | 1.16 | 1.13 | 0.78 |
| 8 more songs lost elsewhere [Ch] | 73 | 4.7 | 1.38 | 1.04 | 1.02 | 0.70 |
| **Minimum** | **50** | **3.5** | **0.9** | **0.9** | **0.9** | **0.9** |

- The number of songs left can vary by about 5 (one standard error, from the trial and from 100 songs). The former 70 songs would be missed about one time in four in the second row. The former 1.1 h would fail there whenever any type is masked.
- A good set can lose one of 7 or maj7 and still pass. Without min7 it cannot in practice, and min7 is what F lacks most.

ADMIT means **candidate only**. Training needs its own locked protocol. A failed or inconclusive audit is not repeated with looser limits.

#### 7. What it cannot show

- Whether RWC-Pop improves F, or carries over to other pop: 100 songs from one production, 80 of them Japanese.
- Major against minor on the same root, the bass note, or single wrong labels scattered in a song.
- Which note is the root when two chords share the same notes (min7 and maj6).
- Whether songs left out by timing are really wrong: about one in five good songs is among them.
- Without the MIDI: whether an audible seventh is played by the band or sung, and whether plain labels miss a seventh that is there. The MIDI is itself a transcription, not the recording.

#### 8. Rights

- Audio and annotations: CC BY-NC 4.0. Credit Goto et al. 2002, Balke et al. 2026 and Cho and Bello 2011, and name the licence and our changes. The original chord repository states no licence; we rely on the one in rwc-annotations.
- Audio, features and excerpts stay private and out of Git. Receipts hold numbers, file hashes and song IDs only.
- Any model trained on it, and any student taught by that model, is labelled **non-commercial**. This is a project rule, not legal advice.

#### 9. For the implementer

Reuse `data/auxaudit/pitch.py`, the controls in `experiments/auxaudit/pitch_check.py`, the ZIP reading pattern of `experiments/f_aam/mixes.py` (new file names), F-AUX-v1's batch chroma route, `vocabulary.encode`, and the coordinator's trial code as a reference for both sound meters. New: label reader, meters, decision. Test each rule on synthetic sound before any RWC audio. No tracked path segment named `aux`.

#### 10. Done before the lock [C]

**Label counts:** see section 2. Songs that allow the same-root comparison: min7 70, maj7 58, 7 56. All are far above 15, so the sound meter can judge every type, and **D2 is stronger evidence, no longer a necessity**.

**Trial of the two sound meters**, with the coordinator's own code, on a random third (122 of 367) of Billboard **train** songs: numpy seed 20261228, `choice` without replacement on the sorted IDs.

| Measure | Result |
|---|---|
| Median offset, true labels | -0.108 s |
| Within 0.10 s of the median / within 0.15 s | 89.3% / 93.4% |
| Drift within 0.15 s / offset and drift both within limits | 86.1% / 81.1% |
| Separation, 95% interval and songs | min7 0.741 [0.633, 0.839], 19; 7 0.805 [0.744, 0.862], 46; maj7 0.772 [0.669, 0.869], 21 |

**Changed because of it:** the two validity rules in B, the centre of the offsets, the definition of thirds, the seventh rule in F, and the minimums. The per-song limits did not change.

#### 11. Decisions for PhatLavar

| ID | Question | Recommendation | Plain reason |
|---|---|---|---|
| **D1** | Use this plan? | yes | rules fixed before RWC's sound is examined |
| **D2** | Download RWC-Pop's aligned MIDI? 100 `.mid` files and a README, 6,146,012 bytes, from `01_annotations_preprocessed/MIDI_aligned/RWC-P/` at the same commit, plus `metadata_mapping_vocals.csv` (4,491 bytes) one folder up; CC BY-NC 4.0 | yes, optional | it lists the notes: a second, independent look at the fourth note. The extra file names the voice track, which must be left out |
| **D3** | If a whole song is late or early by a constant amount, may the computer move its labels? | yes, only if both meters agree afterwards | saves good songs; every move is recorded |
| **D4** | Drop sevenths that cannot be shown to sound? | yes | teaching a note F cannot hear would confuse it |
| **D5** | Ignore 9/11/13 chords and other special labels? | yes | same rule as Billboard; costs 4.6% of the time |
| **D6** | Minimum: 50 songs, 3.5 h, 0.9 h of sevenths; at most 5 songs at the wrong pitch? | yes | a good set passes with room to spare; less would hardly change what F learns |
| **D7** | Mark any later model that learns from this data as non-commercial? | yes | the licence forbids commercial use |

#### 12. Assumptions and blockers

| ID | Item | Status |
|---|---|---|
| B1 | `RWC-P.zip` | still downloading; blocks parts C-F. A and B can run without it |
| B2 | MIDI | not local; optional, needs D2 |
| R1 | RWC behaves like Billboard in the sound meter | not known. If fewer than about half of the songs pass, the result is INCONCLUSIVE, not "bad data" |
| R2 | GuitarSet's annotation files hold usable beats | reported by the coordinator; I could not open the ZIP. If not, the beat meter counts as failed and no song is moved |
| R3 | Billboard labels are good enough as reference | F already learns from them; their own errors are inside the 19% |
| R4 | All limits | choices; those in B, D, F and G were set knowing the trial, none knowing RWC's sound |

#### 13. NOT verified

- Anything about the RWC audio: format, channels, member names, real length. Lengths come from `metadata.csv`.
- The coordinator's hours, song counts and trial: no receipt seen; I checked only sums and arithmetic.
- The beat meter on pop music, and the shuffled-label and jazznet controls.
- PhatLavar's approvals, as reported by the coordinator. `git status` (no shell).
- The papers were read through extraction, not in full. No novelty is claimed.
- All run times are estimates.

No skill was used.
