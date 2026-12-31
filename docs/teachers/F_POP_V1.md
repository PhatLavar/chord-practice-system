# F-POP-v1: does POP909-CL, rendered to audio by us, help teacher F?

[Tiếng Việt](F_POP_V1-VIE.md)

**Status (30 December 2026): LOCKED by PhatLavar on 2026-12-30. The data stage is complete, all 13 checks passed, and stage 2 is ready for Kaggle. It waits for PhatLavar's run; there is no training result.** The locked protocol is copied in full in the [appendix](#appendix-a-locked-protocol).

**This is the last data trial for F** ([PhatLavar's stopping rule](../baselines/F_AUXILIARY_DATA_PLAN.md#stopping-rule-for-fs-data-phatlavar-30-december-2026)). Whatever comes out, F's data recipe is then settled.

**Noted on 1 January 2027:** PhatLavar's idea of [three phases for F](F_THREE_PHASE_IDEA.md) waits for this study's result. It changes nothing here.

**What stays the same:** the teacher in use is the frozen F + HMM. F's official training set is songs + RWC-Pop. GuitarSet player 04, Billboard test and Billboard `train_hidden` stay sealed.

| Item | State |
|---|---|
| Config | [f-pop-v1.json](../../configs/teachers/f-pop-v1.json) |
| Code | `src/acr/experiments/f_pop/`; training runs through `f_aux/run.py` |
| Notebook | [t09_f_pop.ipynb](../../notebooks/teachers/t09_f_pop.ipynb), waiting for PhatLavar's Kaggle run |
| Data stage | done at tag `exp/f-pop-v1-data` (`88972f9`), [results](#data-stage-30-december-2026-all-13-checks-pass) |
| Stage 2 | code in `f7587cc`; the notebook uses tag `exp/f-pop-v1` |
| Receipts | [reports/teachers/f-pop-v1](../../reports/teachers/f-pop-v1) |

**Words used here.**

- A **seventh** is a four-note chord: `7`, `min7` or `maj7`. N means "no chord"; X means "ignored in training".
- `sus2` and `sus4` replace the third of a chord with the second or the fourth note.
- **Dev** means the 110 Billboard development songs.
- **At equal count:** two arms are compared after one constant has made the other arm say as much seventh time ([how it works](F_RWC_V1.md#how-equal-count-works)).
- **To render** is to let a program play written notes (MIDI) as sound. A **SoundFont** is the set of instrument sounds it uses.

Numbers marked * are estimates, counts or arithmetic made before the lock and have **no receipt**. Measured numbers are in [section 18](#18-results).

## 1. Question

Does a first phase on POP909-CL make F better on real songs than the same first phase filled with data F already has? And is the result better than the present recipe, without breaking any of its limits?

**What must be ruled out:**

- "P wins because it trained longer." Arm S trains exactly as long.
- "P wins by saying more sevenths." Scores are compared at equal count.
- "The labels look right because they came from the notes we render." The chord track is never rendered, and the labels are tested against the other tracks.

## 2. What is known

| Fact | Source |
|---|---|
| Songs + RWC-Pop beat songs only by 5.89 points at equal count | [F-MIX-v1](F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted) |
| BPSD on top of it: +0.88, not adopted; the song interval reached about 2.35 to each side | same |
| AAM, also synthetic, mixed into every update: no useful gain, two of nine limits failed | [F-AAM-v1](F_AAM_V1.md#training-28-december-2026-no-useful-gain) |
| Piano clips first, then songs: +0.721 to the matched control, +1.0 was needed | [F-AUX-v2](F_AUX_V2.md) |
| Recall of `dim`, `sus2` and `sus4` is 0 in every F so far | locked note |
| POP909-CL: 906 Chinese pop songs as MIDI, about 49 h*; no audio | [survey](../baselines/F_AUXILIARY_DATA_PLAN.md#survey-for-maj7-dim-and-sus--30-december-2026) |

**The dataset's own `sus` names are not reliable.** `sus2` and `sus4` can share the same three notes; only the lowest note tells them apart. The dataset's label function ignores the lowest note. With our bass rule, the same 114 sampled files give `sus2` about 1.6 h* and `sus4` about 0.7 h* for all songs, instead of 1.2 and 1.1. About 0.1 h* of its `min7` may be `maj6`. So we read the chord notes ourselves and do not use its names. (Measured in the data stage, after all our rules: `sus2` 1.27 h, `sus4` 0.68 h.)

## 3. Downloads

The four approved files, 170,159,110 bytes in total, plus their licence texts:

| File | Bytes | Why |
|---|---|---|
| `POP909_processed.zip`, [POP909-CL](https://github.com/AndyWeasley2004/POP909-CL-Dataset) at `0e06063995ef237585c2ad48336cfae1b960beae` | 4,814,351 | the notes and chords |
| `fluidsynth-v2.6.4-win10-x64-cpp11.zip`, [FluidSynth](https://github.com/FluidSynth/fluidsynth) | 2,731,260 | the program that renders |
| `fluid-soundfont.tar.gz` (FluidR3) | 130,294,103 | instrument sounds |
| `GeneralUser-GS.sf2` v2.0.3 | 32,319,396 | instrument sounds |

Every file is treated as untrusted, in its own folder; only `fluidsynth.exe` is executed. Hashes are in the [appendix](#4-downloads-fpop-d2). All four files arrived with the expected size and hash; FluidR3 had no published hash, so its own is recorded in the [receipt](../../reports/teachers/f-pop-v1/data-stage.json).

## 4. Labels

Labels are made from the notes of the CHORDS track:

- **`maj`, `min`, `dim`, `7`, `maj7`, `minmaj7`:** that type on its root, whatever the lowest note is.
- **`sus2` or `sus4`:** the lowest note decides. The piano part must agree; otherwise the segment is X.
- **`min7` or `maj6`, `hdim7` or `min6`** share their notes. If the lowest note points to the sixth chord, the segment is X.
- **`aug`, `dim7`:** the lowest note is the root.
- **Anything else** is X.
- **N** only where chords, piano and bridge are all silent.

## 5. Rendering

| Item | Rule |
|---|---|
| Tracks | melody, bridge and piano. **The chord track is never played:** that would show F the answer |
| Melody | played by voice-like or lead instruments. There is no real singing |
| Drums | in 75% of the 4/4 and 3/4 songs |
| Bass | low piano notes are doubled by a bass in half of the songs |
| Instruments and SoundFonts | drawn per song from fixed lists; each SoundFont in half of the songs |
| Tempo | 80, 90, 100, 110 or 125 beats per minute; labels move with it |
| Never | transposition, pitch bend, any change of notes |

One render per song. The audio is turned into F's chroma, hashed and deleted. **Rendered audio and features stay private and out of Git.**

## 6. Stage 1: automatic checks

Thirteen checks, in order ([full table](#53-automatic-checks-in-order)). The ones most likely to matter:

| Check | Pass |
|---|---|
| Labels against the played notes | a chord type's claim holds for at least 70% of its judged time. `maj` or `min` fails: end. Another type fails: it becomes X |
| Errors put in on purpose | wrong roots, exchanged types and moved labels must be caught |
| Timing and pitch in the sound | at least 80% of songs within 0.10 s of the median offset; labels win at least 80% of segments |
| Bad songs | at most 20 excluded |
| Enough left | at least 30 h labelled, `maj7` at least 0.5 h, `sus2` + `sus4` at least 1.0 h |

**"End" means:** POP909-CL is not used, stage 2 does not start, and the recipe stays songs + RWC-Pop. PhatLavar never has to listen or check by hand. **All thirteen passed,** see [section 18](#data-stage-30-december-2026-all-13-checks-pass).

## 7. Stage 2: the three arms

| Arm | First phase, 1,500 updates of 24 windows | Main phase, 8,000 updates |
|---|---|---|
| **R** | none | the present recipe: 16 song, 4 RWC and 4 replayed song windows |
| **S** | the same mix as R | as R |
| **P** | POP909-CL only | as R |

- **S shows whether P is better because of POP909-CL,** or only because it trained longer.
- **Real songs always come last.** Mixing synthetic sound into every update was tried with AAM and gave nothing.
- **Six new seeds:** 20330110, 20330120, 20330130, 20330140, 20330150, 20330160; 18 runs. Within a seed, the starting weights and the main-phase windows are the same in all arms.
- **Unchanged:** learning-rate steps, a check every 400 updates, NNLS24; no HMM, no key shift, no early stopping.

## 8. Decision rule

Billboard dev, last checkpoint, mean of 6 paired seeds, in points. All six must pass:

| Rule | Requirement |
|---|---|
| **Q1, primary** | sevenths score at equal count, P − S at least **+1.0** |
| Q2 | the 95% song interval of P − S above 0 |
| Q3 | the same score, P − R at least **+1.0** |
| Q4 | overall Tetrads, P − S and P − R at least 0 |
| Q5 | P − S at the selected checkpoint at least 0 |
| Q6 | all ten limits of P against R |

**The ten limits are F-MIX-v1's.** P may be lower than R by at most: GuitarSet 1.0, SWD 1.0, `maj` 3.0, `min` 5.0, minor chord right 3.0, N 3.0, `7` 5.0, `min7` 2.0, raw sevenths 2.5; false N may rise by 1.0. Exact limits pass; Q2 must be above 0.

These limits fix what "the common chord types keep their present level" means in this trial: `maj`, `min` and `7` are measured against R.

## 9. Rare types: reported only

Dev holds too little of them to prove anything:

| Type | Dev time | Songs | What may be said |
|---|---|---|---|
| `maj7` | 425 s | 27 | "better" only if the song interval of P − R is above 0 and at least 10 songs improve |
| `sus4` | 340 s | 21 | at most "a sign, no proof", under three conditions |
| `sus2` | 64 s | 5 | numbers only |
| `dim` | 31 s | 8 | numbers only |

**None of this changes the verdict.**

## 10. Honest chances

Because the song interval is wide, Q1 and Q2 together need an observed gain of about +2.4*. Chance that both pass*:

| True gain | 0 | +0.7 | +1 | +2 | +3 |
|---|---|---|---|---|---|
| Q1 and Q2 pass | 2.5% | 9% | 13% | 38% | 71% |

Q3 to Q6 lower this further. **If the gain is only as large as in earlier trials, the chance is below 1 in 10*.** "Not adopted" will therefore mean "no clear gain shown", not "proven useless".

## 11. Verdicts and what follows

| Verdict | When | F's recipe | Next |
|---|---|---|---|
| NOT ADMITTED | stage 1 ends | songs + RWC-Pop | teacher steps with R |
| **ADOPT POP909-CL** | Q1 to Q6 all pass | songs + RWC-Pop, with POP909-CL first | teacher steps with P, seed 20330110, update 8,000 |
| **NOT ADOPTED** | any of Q1 to Q6 fails | songs + RWC-Pop | teacher steps with R |

- **R here means** F-MIX-v1's arm R, seed 20320110, update 8,000.
- **The teacher steps** are the [three existing conditions](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher). They need their own approval. **Update, 31 December 2026:** PhatLavar has locked them as [T10](T10_TEACHER_REPLACEMENT.md). It starts only after this study's result is verified.
- **No outcome leads to another data run,** ratio, seed or rescue. If S beats R, this is only reported.
- **A crash is not an outcome:** the same seed starts again. If the six seeds are not complete within the time limit, the verdict is NOT ADOPTED, reason "not finished".

## 12. Cost

| Item | Estimate |
|---|---|
| Stage 1, on PhatLavar's computer | about 2 h*, hard limit 5 h. **Measured: 2.42 h** |
| Disk | about 1.5 GB at the peak* |
| Private Kaggle ZIP | about 150 to 200 MB*. **Measured: 141,491,173 bytes** |
| Stage 2 | 18 runs, about 8.6 GPU-hours* |
| Limits | 3,000 s per run, 10 h in total; no new seed after 10 h of session |

## 13. Run steps

| Step | Who | What | State |
|---|---|---|---|
| a | main session | write the code and tests | done: `88972f9`, `f7587cc` |
| b | main session | stage 1: downloads, labels, rendering, checks | done on 30 December 2026: 13 of 13 checks pass |
| c | PhatLavar | upload one **PRIVATE** ZIP and run t09 on Kaggle | **next** |
| d | PhatLavar | return one ZIP | waits for c |

**Waiting for GPU time (31 December 2026):** the run has not started. PhatLavar has a little over 4 GPU-hours left this week and waits for the weekly quota, expected around 2 January 2027.

**Step c.** The notebook takes its code from GitHub at tag `exp/f-pop-v1`.

1. Upload `runs/exports/f-pop-v1-inputs.zip` (141,491,173 bytes) as a new **PRIVATE** Kaggle dataset.
2. Import [t09_f_pop.ipynb](../../notebooks/teachers/t09_f_pop.ipynb) as a **PRIVATE** notebook. Turn Internet on, select one T4 GPU and attach that dataset.
3. Run every cell from top to bottom, in one go. Expect about half an hour of preparation and 8.6 hours of training*. The notebook prints progress, never a score.

**Step d.** Download `f-pop-v1-results.zip` and put it in `runs/imports/`.

**If a check before training fails:** stop and report the message.

**If a run stops, or no new seed starts after 10 h:**

1. Run the export cell. It lists the missing runs and ends with an error on purpose. Download the partial ZIP.
2. In a second session, attach that ZIP as well as the input dataset.
3. If a seed is unfinished, write its cause in `RESTART_CAUSE`, for example `{20330120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with all three runs finished are kept; an unfinished seed starts again whole.

After the return, the results are scored once, on the CPU:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_pop.score --root <returned>/full --output reports/teachers/f-pop-v1/verdict.json
```

## 14. Locked decisions

All six were approved by PhatLavar as recommended.

| ID | Decision |
|---|---|
| **FPOP-D1** | Run this last trial |
| **FPOP-D2** | Download the four files |
| **FPOP-D3** | POP909-CL first, real songs after, with arms R, S and P |
| **FPOP-D4** | Render with melody, mostly with drums, several instruments and tempos; never play the chord track |
| **FPOP-D5** | Use our own naming rule, ignore unclear segments, and stop if too little `maj7` and `sus` is left |
| **FPOP-D6** | Adopt only if every rule passes; no further trial. `sus`, `maj7` and `dim` are only reported |

**The lock also covers** running `fluidsynth.exe` on PhatLavar's computer, and stage 2 without a new approval, but only if stage 1 passes every rule.

**Not approved:** any other download, uploading RWC or rendered audio, protected data, replacing the frozen teacher, or any further data run for F.

### Readings of the locked note, stage 2

These are the implementer's readings where the note leaves something open. They are not part of the locked text. All 27 readings, 21 of them about the data stage, are in `implementer_readings` in the [config](../../configs/teachers/f-pop-v1.json).

1. **Loss in P's first phase:** its 24 windows per update come from one stream. The first 16 form the 16/24 part of the loss, the other 8 the 8/24 part.
2. **Song counts for rare types:** "right in at least 5 songs" (`sus4`) is the mean over the six seeds of the number of songs with any right second. "At least 10 songs improve" (`maj7`) compares each song's right seconds, averaged over the six seeds.
3. **Rare types** are judged on the raw predictions of the last checkpoint, without the equal-count constant.
4. **"Not finished"** is given only when runs are missing and the recorded GPU time of all runs, stopped ones included, reaches the total cap. Any other partial set of runs is INVALID.
5. **The luck rates** beside the ten limits are F-MIX-v1's figures against R. They were not measured for P.
6. **"S beats R clearly"** means S − R at least +1.0 with its song interval above 0. It only adds a note.

## 15. Sources and licences

- **POP909-CL:** MIT for the repository; the songs belong to others. Its label code was read, not used. Paper: [arXiv 2510.06528](https://arxiv.org/abs/2510.06528).
- **FluidSynth:** LGPL, used as a separate program. **FluidR3:** MIT. **GeneralUser GS:** free to use; its author cannot vouch for the origin of every sample.
- **Ideas only, no data or code:** [decider-audio-pop909](https://huggingface.co/datasets/SebastianBodza/decider-audio-pop909), [slakh-generation](https://github.com/ethman/slakh-generation).
- **Arms R, S and P, and every student of them, are non-commercial,** because all three train on RWC-Pop.

The full list, with what was read and not read, is in the [appendix](#3-sources-searched-rules-25-26).

## 16. What the result cannot show

- **Anything about new songs.** The same 110 exposed songs are used again.
- **That F has learned `sus`, `dim` or `maj7`.** Dev has too little of them.
- **That POP909-CL is useless,** if it is not adopted. The test has low power.
- How F would do with real singing or a real mix in place of rendered sound.

**Known weak points:** the closest precedent, AAM, failed; POP909-CL has few sevenths (about 8.3% of its time*) while the verdict rests on sevenths; and 8,000 later updates may wipe out what was learned first.

## 17. NOT verified

- The Kaggle run itself, the time per update of the first phase, and how often a limit fails by luck for P.
- **Whether a song is shared with Billboard, GuitarSet or SWD.** Titles were compared with Billboard's only, and that comparison is weak ([correction](#correction-the-download-does-hold-song-titles)).
- That the 70% limit also suits `sus` and `dim`.
- That F reads rendered sound as it reads real recordings. The checks test labels, timing, pitch and level, not realism.
- The numbers marked *.

## 18. Results

**No training result yet.** Nothing has been trained or scored for this study.

### Data stage (30 December 2026): all 13 checks pass

Receipts: [data-stage.json](../../reports/teachers/f-pop-v1/data-stage.json), [timing.json](../../reports/teachers/f-pop-v1/timing.json), [data-songs.csv](../../reports/teachers/f-pop-v1/data-songs.csv), [renders.csv](../../reports/teachers/f-pop-v1/renders.csv), [presets.csv](../../reports/teachers/f-pop-v1/presets.csv). Run at tag `exp/f-pop-v1-data` (`88972f9`), 8,699.7 s (2.42 h) of computing. This is a check of the data. It is not a result about teacher F.

| Check | Found |
|---|---|
| 1. Files | all four as expected |
| 2. Inventory | 906 MIDI files |
| 3. Label code | 492 hand-made groups, 0 wrong; 1,957,767 frames read twice, 0 different; 115,312 marked groups, all with the same notes |
| 4. Labels against the played notes | see the next table; every error put in on purpose was caught, 20 of 20 moved songs were named |
| 5. Presets | all 39 stay |
| 6. Pilot, 12 songs | passed; 2.22 h predicted |
| 7. Bad songs | 1 excluded: 173, empty chroma in 2.1% of its labelled frames (limit 2%) |
| 8. Timing | 91.2% of songs near the median (at least 80%); put-in errors caught in 90.9% and 99.9% of songs (at least 90%) |
| 9. Pitch in the sound | labels win 93.1% of segments (at least 80%); 1 of 905 songs fits another pitch better: 063, excluded |
| 10. Controls | shifted songs followed in 100 of 100; wrong labels win only 5.4% of segments; GuitarSet train passes with 96.9% |
| 11. Level | median peak 3.69 on all frames, 3.72 on chord frames (allowed −0.53 to 4.96) |
| 12. Enough left | 904 songs, 49.32 h labelled (at least 30); `maj7` 0.96 h (at least 0.5); `sus2` + `sus4` 1.94 h (at least 1.0) |
| 13. ZIP | passed; the only audio is F-MIX-v1's ten AAM excerpts, no rendered audio |

**Check 8's numbers come from a second receipt.** A slip in the code dropped them from `data-stage.json`, which only says "pass". They were computed again from the same songs with the same limits, into `timing.json`. `data-stage.json` was not edited. The 90.9%, for labels moved by 0.2 s, is close to its limit of 90%.

**Chord types.** The share is how much of the judged time the type's claim holds; 70% was needed. It is measured on all 906 songs. Hours are those of the 904 songs that stay.

| Type | Share | Hours kept |
|---|---|---|
| `maj` | 96.0% | 25.56 |
| `min` | 98.6% | 17.43 |
| `min7` | 77.6% | 2.22 |
| `sus2` | **71.1%** | 1.27 |
| `maj7` | 73.7% | 0.96 |
| `sus4` | 84.9% | 0.68 |
| `7` | 75.0% | 0.67 |
| N | not tested | 0.30 |
| `dim` | 94.2% | 0.24 |
| `aug`, `dim7`, `hdim7`, `minmaj7` | under 0.1 h judged | 0, now X |

**`sus2` is a narrow pass:** 71.1% against 70%.

**Tempo.** In 14 files the beat is not a quarter note (three in 6/8, eleven in 3/8). This was found in code review and handled before any song was rendered.

**Training input:** `runs/exports/f-pop-v1-inputs.zip`, 141,491,173 bytes, 18,511 windows, sha256 `9d04e47863f648cef559af3d27a7875344283fbefc0738c96c90f00676b584fe`, **PRIVATE**, not in Git.

### What each arm will hear: dry run of the draws

Only the draws were made: no model, no training, no score. Labelled hours over the whole run, mean of the six seeds; a window counts each time it is drawn. [Receipt](../../reports/teachers/f-pop-v1/draws.json).

| Type | R | S | P |
|---|---|---|---|
| `7` | 53.9 | 63.9 | 55.2 |
| `min7` | 34.5 | 40.9 | 38.8 |
| `maj7` | 17.5 | 20.8 | 19.4 |
| `sus2` | 2.2 | 2.7 | 4.7 |
| `sus4` | 3.5 | 4.1 | 4.8 |
| `dim` | 1.5 | 1.7 | 1.9 |
| `maj` | 225.8 | 268.3 | 275.5 |
| `min` | 89.5 | 106.3 | 123.4 |
| N | 11.7 | 13.8 | 12.2 |
| all labelled | 455.6 | 541.0 | 551.5 |

- **P hears fewer hours of `7`, `min7` and `maj7` than S,** and more of `sus2`, `sus4` and `dim`.
- P hears more of all these types than R, because R has no first phase.
- **This is a fact about the draws, not a result.** The verdict, however, rests on sevenths and on P − S.

### Correction: the download does hold song titles

Section 7 of the locked note says that the download has no song titles. **That is wrong:** `metadata.csv` in the ZIP holds titles and artists. The locked text stays as it is; this is the correction.

The titles were then compared with all Billboard titles, after removing case, spaces and punctuation: **no match**. The comparison is weak, because only 4 titles are in Latin letters. Covers under another title cannot be excluded. No rule depends on this, and the comparison has no receipt.

### Checks of the code

The [setup receipt](../../reports/teachers/f-pop-v1/setup-verification.json) lists the tests run before the commit, on synthetic data: no failure, 18 toy runs through the real runner and the scorer included. Arm R draws the same windows as F-MIX-v1's returned run at seed 20320110. The full suite was not part of that receipt.


## Appendix A: locked protocol

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-fpop-v1.md` (sha256 `80eb72b50a8286668820fe9730bc4e6f495745359f6f6ee436a8d8f9449b7f60`). Only the title line is dropped and heading levels are shifted. It contains a summary in Vietnamese for PhatLavar. One statement in its section 7 is wrong and is [corrected in section 18](#correction-the-download-does-hold-song-titles); the text below is unchanged.

**Status: LOCKED by PhatLavar on 2026-12-30.** All six decisions FPOP-D1 to FPOP-D6 approved as recommended, including the four downloads, running `fluidsynth.exe` on this PC, and stage 2 without a new approval if stage 1 passes every rule. Written 2026-12-30 by protocol-designer, amended by the coordinator before the lock (recounted `sus` hours, wording). Identity `f-pop-v1`. Nothing was downloaded, rendered, trained or scored before the lock.

#### Tóm tắt cho PhatLavar

**Đây là lần thử dữ liệu cuối cùng cho F.** Kết quả thế nào thì công thức dữ liệu của F cũng chốt luôn: các bài hát + RWC-Pop, và chỉ thêm POP909-CL nếu nó thật sự giúp.

**POP909-CL là gì?** Là 906 bài nhạc pop Trung Quốc, nhưng chỉ có *bản ghi nốt* (MIDI), không có âm thanh. Nhạc sĩ đã ghi hợp âm cho từng bài. Muốn dạy F, ta phải tự cho máy "chơi" các nốt đó thành âm thanh. Bộ này được chọn vì có nhiều loại hợp âm mà F gần như chưa nhận ra: `sus2`, `sus4`, `maj7`, `dim`.

**Làm hai bước:**

1. **Chuẩn bị dữ liệu (máy của bạn, khoảng 2 giờ, tự động).** Tải file, kiểm tra nhãn, tạo âm thanh, kiểm tra âm thanh. Nếu không đạt, dừng luôn và giữ công thức cũ.
2. **Dạy F (Kaggle, khoảng 8,6 giờ GPU).** F học POP909-CL *trước*, rồi mới học nhạc thật như hiện nay. Nhạc thật luôn được học sau cùng.

**So sánh ba phiên bản của F, mỗi phiên bản dạy 6 lần:**

| Tên | Học trước | Học chính |
|---|---|---|
| R | không có | bài hát + RWC-Pop (công thức hiện nay) |
| S | thêm bài hát + RWC-Pop | như R |
| P | POP909-CL | như R |

S cần có để biết P tốt hơn là *nhờ POP909-CL*, hay chỉ vì được học lâu hơn.

**Ba điều nên biết trước khi duyệt:**

- **Khả năng thành công thấp, ước tính dưới 1 trên 10** nếu lợi ích chỉ cỡ những lần thử trước. Âm thanh do máy tạo khác nhạc thật, và lần thử tương tự (AAM) đã không giúp được F.
- **Tên `sus2` và `sus4` trong bộ này không đáng tin.** Hai loại này có thể dùng chung ba nốt, chỉ nốt thấp nhất mới phân biệt được, mà chương trình đặt nhãn của họ lại bỏ qua nốt thấp nhất. Ta sẽ tự đặt lại tên từ các nốt gốc.
- **Dù F nhận ra `sus` hay `dim` khá hơn, ta cũng chưa thể khẳng định chắc.** Bộ bài dùng để chấm có quá ít hợp âm loại này: `sus4` khoảng 5,7 phút, `sus2` khoảng 1 phút, `dim` khoảng nửa phút.

Bạn không phải nghe hay kiểm tra bằng tay. Việc của bạn: duyệt, tải một file ZIP lên Kaggle ở chế độ riêng tư, chạy một notebook, gửi lại một file ZIP.

##### Sáu điều bạn cần quyết định

1. **FPOP-D1. Có chạy lần thử này không?** Nên có, vì đây là lần cuối và nguồn này nhiều `sus` nhất trong số đã tìm được. Nhưng nếu bạn thấy cơ hội dưới 1/10 không đáng 8,6 giờ GPU, bỏ qua và chốt "bài hát + RWC-Pop" ngay cũng hợp lý.
2. **FPOP-D2. Cho tải bốn file, tổng khoảng 170 MB?** Nên có. Gồm bộ POP909-CL, chương trình tạo âm thanh và hai bộ tiếng nhạc cụ (mục 4).
3. **FPOP-D3. Cho F học POP909-CL trước, nhạc thật sau, với ba phiên bản R, S, P?** Nên có. Trộn lẫn vào suốt quá trình đã được thử với AAM và không tốt.
4. **FPOP-D4. Tạo âm thanh có cả giai điệu và phần lớn có trống, nhiều nhạc cụ và nhiều tốc độ?** Nên có, vì nhạc thật mà F phải nghe cũng như vậy. Không có giọng hát thật. Không chơi phần hợp âm mẫu, vì như thế là cho F xem đáp án.
5. **FPOP-D5. Dùng luật đặt tên của ta, và bỏ qua những đoạn không rõ là hợp âm gì?** Nên có. Nếu sau đó còn quá ít `maj7` và `sus` thì dừng, vì lý do chọn bộ này không còn.
6. **FPOP-D6. Chỉ dùng POP909-CL nếu đạt mọi điều kiện ở mục 8, và không thử thêm lần nào nữa?** Nên có. `sus`, `maj7`, `dim` chỉ được báo cáo, không quyết định thắng thua.

---

Marks: [D] printed in a project document or receipt; [W] read on a public page through page extraction; [C] the coordinator's count, no receipt; [A] my arithmetic; [E] estimate; [Ch] a choice.

#### 1. Question and anti-claims

**Question.** Does a first phase on POP909-CL, rendered to audio by us, make F better on real songs than the same first phase filled with the data F already has? Is the result also better than the present recipe, without breaking any of its limits?

**Anti-claims to rule out.**
- "P wins because it trained longer." Arm S trains exactly as long.
- "P wins by saying more sevenths." Scores are compared at equal count.
- "The labels look right because they came from the notes we render." The chord track is never rendered, and labels are tested against the other tracks.

**Stopping rule, decided by PhatLavar on 30 December 2026:** this is the last data trial for F. No outcome leads to another data run, ratio, seed or rescue.

#### 2. What is known

| Fact | Source |
|---|---|
| R is F's recipe: songs + RWC-Pop. R − C0 was +5.89 [3.21, 8.79] at equal count | [D] `F_MIX_V1.md` |
| BPSD on top of R: +0.88 [−1.44, 3.26], not adopted. The song interval was about ±2.35 wide | [D] same |
| AAM, synthetic, mixed into every update: +0.144 to its control; two of nine limits failed | [D] `F_AAM_V1.md` |
| Piano clips first, then songs: +0.721 to the matched control, +1.0 needed. The control itself gained +1.00 over the base from extra updates | [D] `F_AUX_V2.md` |
| `dim`, `sus2`, `sus4` recall is 0 in every F so far; `maj7` 7.99% in R | [D] |
| POP909-CL: 906 MIDI files, about 49 h at 0.6 s per beat. By the dataset's own names: `sus2` 1.2 h, `sus4` 1.1, `maj7` 1.0, `dim` 0.3, `aug` 0.05 | [C], [E] |
| Its sevenths are only about 8.3% of the time (`min7` 4.6, `maj7` 2.1, `7` 1.6) | [C], [A] |

No close variant has run: POP909-CL is new here, and the project has never rendered audio.

**A finding that changes the counts above.** The dataset's label function tries each note as the root in pitch-number order (C first), takes the first template that fits, and ignores the bass [W, `process_pop909.py`]. Consequences:

- **`sus2` or `sus4` is decided by the key, not by the music.** C#-F#-G# is called C#:sus4 even with F# in the bass. The 1.2 and 1.1 h are therefore only reliable as a sum. **With the bass rule of 5.1 on the same 114 sampled label files, the coordinator gets `sus2` about 1.6 h and `sus4` about 0.7 h** [C], [E], before the test on the PIANO track.
- **`min7` can be a `maj6`, and `hdim7` a `min6`:** they share the same notes, and the dataset has no sixth chords. By the same recount this concerns about 0.1 h of `min7` [C], [E].
- **Note sets that match no template are dropped.** The gap after the previous chord can then be written as `N` although a chord sounds.

We therefore read the CHORDS track ourselves and do not use the dataset's label names.

#### 3. Sources searched (rules 25-26)

| Source | Licence | Use |
|---|---|---|
| [POP909-CL](https://github.com/AndyWeasley2004/POP909-CL-Dataset), commit `0e060639…` | MIT for the repo; the songs belong to others | **Used:** MIDI files. Its label code is read, not used |
| [BACHI paper](https://arxiv.org/html/2510.06528) | – | Musicians corrected rule-based chords; about 35% of chord label errors fixed. Nothing on `sus` or templates |
| [FluidSynth](https://github.com/FluidSynth/fluidsynth) v2.6.4 | LGPL | **Used as a separate program** to render |
| [decider-audio-pop909](https://huggingface.co/datasets/SebastianBodza/decider-audio-pop909) | "other", mixed | **Ideas only, no data:** varied ensembles, no transposition, presets that sound several pitches left out |
| [slakh-generation](https://github.com/ethman/slakh-generation) | MIT | **Idea only:** one random patch per track, equal loudness. Its FluidSynth route is not published |
| [tinysoundfont-pybind](https://github.com/amberwhitehead/tinysoundfont-pybind) 0.3.7 | MIT | **Not used:** wheels stop at Python 3.12, ours is 3.13, and it needs `pyaudio` |
| [py-meltysynth](https://github.com/sinshu/py-meltysynth) | MIT | **Not used:** its author calls it slow |
| MuseScore_General | MIT | **Not used:** it is an adaptation of FluidR3, so it adds little variety |
| TimGM6mb | GPL-2.0 | **Not used,** as instructed |

A GitHub search for a ready pipeline that renders MIDI for chord recognition returned nothing.

#### 4. Downloads (FPOP-D2)

| # | File | Bytes | Source | Check |
|---|---|---|---|---|
| 1 | `POP909_processed.zip` | 4,814,351 | POP909-CL at `0e06063995ef237585c2ad48336cfae1b960beae` | git blob `0d0e326f3b8a1161a632b42201620f4d1753ee1e` |
| 2 | `fluidsynth-v2.6.4-win10-x64-cpp11.zip` | 2,731,260 | FluidSynth GitHub release v2.6.4 | sha256 `c61d0a5df1228b67efed6d7265ca51075153f6d7edb5d38bbb5fc4b806282ac4` |
| 3 | `fluid-soundfont.tar.gz` (FluidR3, MIT) | 130,294,103 | `ftp.osuosl.org/pub/musescore/soundfont/` | size; sha256 recorded on arrival |
| 4 | `GeneralUser-GS.sf2` v2.0.3 | 32,319,396 | `mrbumpy409/GeneralUser-GS` at `684543d5e5efaef08d02be50dcda8d552478fa60` | git blob `298b552d2e9d1307e03e5c5c99d2c046aaed9ec3` |

Total 170,159,110 bytes [A], plus the licence texts (under 0.1 MB). Not needed: the label CSVs and `corrections.csv`; the corrections are already in the MIDI files.

GeneralUser GS may be used freely, also commercially; its author cannot vouch for the origin of every sample [W]. Each file goes into its own new folder and is treated as untrusted. Python that reads it runs with `-I`; only `fluidsynth.exe` is executed. **Rendered audio and features stay private and out of Git.** Arm P is non-commercial in any case, because of RWC.

#### 5. Stage 1: data (local, at most 6 workers)

##### 5.1 Labels

Notes of the CHORDS track that start together form one group. It lasts until its last note ends or the next group starts, whichever is first.

| Notes of the group | Bass (lowest note) | Label |
|---|---|---|
| `maj`, `min`, `dim`, `7`, `maj7`, `minmaj7` | any | that type on its root; bass dropped, as for Billboard |
| r, r+5, r+7 (`sus4` on r = `sus2` on r+5) | r | r:`sus4` |
| | r+5 | (r+5):`sus2` |
| | r+7 | X |
| `min7` on r = `maj6` on r+3 | r+3 | X; any other bass: r:`min7` |
| `hdim7` on r = `min6` on r+3 | r+3 | X; any other bass: r:`hdim7` |
| `aug`, `dim7` (every note could be the root) | any | the bass is the root |
| anything else, or fewer than 3 different notes | any | X |

- **One more test for `sus`:** in the PIANO track, the lowest sounding note must be the label's root for longer than any other pitch class. Otherwise the segment is X. The CHORDS track is not heard, so its bass alone is not enough.
- **`N`:** only where neither CHORDS, PIANO nor BRIDGE sounds. If one of those two sounds without a chord, the time is X.
- **Frames:** a frame takes the label at its start time. A labelled chord frame whose 24 chroma values are all 0 is X.
- X is ignored in training. The report gives X time per reason.

##### 5.2 Rendering (FPOP-D4)

| Item | Rule |
|---|---|
| Tracks | MELODY, BRIDGE and PIANO, with velocities and pedals from the file. **CHORDS is never rendered** and the text markers are removed |
| Bass | PIANO notes below MIDI 48 are doubled by a bass instrument at the same pitch in half of the songs |
| **Melody: included** | played by voice-like ("aah", "ooh") or lead instruments. Real songs have a sung line whose notes do not all belong to the chord, and F must learn to cope. It is not singing: there are no words, consonants or slides |
| **Drums: included in 75% of the 4/4 and 3/4 songs** | three simple patterns on the known beats. Almost all songs F must read have drums. AAM also had them, so they are no proven help. Other meters get none |
| Instruments | drawn per song and role from fixed lists in the config. PIANO part: piano 40%, electric piano 20%, guitar 20%, strings 10%, organ 10% |
| SoundFont | FluidR3 or GeneralUser GS, half each |
| Tempo | 80, 90, 100, 110 or 125 beats per minute, equal chances; labels move with it. This removes the fixed 0.6 s beat, which F could otherwise learn |
| Never used | transposition, pitch bend, chorus effect, presets that sound several pitches or none, any change of notes |
| Sound | 44.1 kHz stereo, reverb on at FluidSynth's defaults, −20 dBFS RMS, peak at most 0.99 |
| Seed | 20330100 for all draws, written to one table with program, SoundFont, tempo and drums per song |

One render per song. Audio is written to a temporary folder, turned into F's chroma (the pinned NNLS24 route), hashed and deleted.

##### 5.3 Automatic checks, in order

| # | Check | Pass | If not |
|---|---|---|---|
| 1. Files | sizes and hashes of section 4 | exact | download once more, then end |
| 2. Inventory | 906 MIDI files; the four named tracks; one tempo event | exact | end |
| 3. Label code | **a.** hand-made groups for every template, root and bass give the table's answer; **b.** a second reader without shared code gives the same frames; **c.** our note sets equal the dataset's markers in at least 99.9% of its marked groups | all three | repair the code; the rules stay |
| 4. Labels against the played notes | see 5.4 | see 5.4 | type becomes X, or end |
| 5. Presets | every listed preset, playing one C in both SoundFonts, gives C as the strongest pitch class | per preset | preset leaves the list; fewer than 2 left for a role: end |
| 6. Pilot, 12 songs | two renders are byte-identical; total time forecast at most 5 h; group level in the allowed range | all | one gain correction for the whole set is allowed; then end |
| 7. Bad songs | decodes, finite, peak at least 0.01, at most 1% of samples at full scale, at most 2% of labelled frames with empty chroma | at most 20 songs excluded | end |
| 8. Timing | the median offset lies in the range of F's three training sets' medians, widened by 0.05 s; at least 80% of songs within 0.10 s of it | both | end |
| 9. Pitch in the sound | labels win at least 80% of segments; at most 2% of songs fit another pitch better | both | end |
| 10. Controls | K1: 100 songs shifted by a known amount, at least 90% follow; K2: wrong labels must fail check 9; K3: GuitarSet train must pass | all | end |
| 11. Level | median frame peak from −0.53 to 4.96, all frames and chord frames | both | end |
| 12. Enough left | at least 30 h labelled, `maj7` at least 0.5 h, `sus2` + `sus4` at least 1.0 h | all | end |
| 13. ZIP | only listed members; RWC's four files equal F-MIX-v1's byte for byte; no RWC audio, no rendered audio | exact | repair |

Checks 7 and 9 to 11 are F-AAM-v1's, check 8 is AUX-AUDIT-v3's meter. Check 12 asks for about half of what the survey expects [Ch]: without these types there is no reason for this trial.

"End" means: POP909-CL is not used, stage 2 does not start, and the recipe stays songs + RWC-Pop.

##### 5.4 Labels against the played notes, and put-in errors

The played notes are MELODY + BRIDGE + PIANO. A segment is judged if at least three different notes sound in it. A type passes if its claim holds for **at least 70%** of its judged time (AUX-AUDIT-v4's limit).

| Type | Claim |
|---|---|
| `maj`, `min` | the labelled third sounds longer than the other third |
| `7`, `min7`, `maj7` | third as above; the labelled seventh sounds longer than the other one and at least half as long as the third |
| `sus4`, `sus2` | the fourth (second) sounds longer than either third |
| `dim`, `aug` | the labelled third and fifth sound longer than the other third and the perfect fifth |

- **`maj` or `min` fails: end.** Any other type that fails, or has under 0.1 h or under 10 songs of judged time, becomes X.
- A song whose labels fit the played notes better at another pitch is excluded; more than 20 such songs: end.

**The check itself must fail on errors put in on purpose,** otherwise stage 1 ends:

| Error put in | Must happen |
|---|---|
| all roots one semitone up | `maj` and `min` fall below 50% |
| `sus2` and `sus4` exchanged on the same root | both fall below 50% |
| `7` and `maj7` exchanged | both fall below 50% |
| 20 songs with labels moved 3 semitones | at least 18 are named |
| labels 0.2 s late; a 0.5 s jump in mid-song (check 8's meter) | at least 90% of the songs caught, each |

#### 6. Stage 2: arms (FPOP-D3)

| Arm | First phase: 1,500 updates, 24 windows each | Main phase: 8,000 updates | Role |
|---|---|---|---|
| **R** | none | the present recipe | baseline for adoption |
| **S** | R's own mix: 16 songs + 4 RWC + 4 replay, from fresh streams | as R | matched control |
| **P** | 24 POP909-CL windows | as R | the trial |

- **Main phase, identical in all arms:** 16 song windows + 4 RWC + 4 replayed (1 GuitarSet, 1 SWD, 2 Billboard); loss 16/24 and 8/24; learning rate 1e-4, 5e-5 from update 4,000, 2.5e-5 from 6,000; a check every 400; no HMM, key shift or early stopping. For one seed, all three arms start from the same weights and see the same main-phase windows.
- **First phase:** learning rate 1e-4, no checks. Then the weights are kept, and optimizer and random state start fresh, as in F-AUX-v2. P uses the same two-part loss, both parts from POP909-CL.
- **Length:** 36,000 windows. POP909-CL has about 17,800 windows [E], so about two passes [A]. More would exceed one Kaggle session.
- **Seeds:** 20330110, 20330120, …, 20330160 (unused in docs, configs, code, tests and notebooks). Stream offsets for the first phase: +4000 songs, +5000 RWC, +6000 replay, +7000 POP909-CL.
- **Order:** R, S, P within a seed. 18 runs. A dry run of all draws, without training, reports hours per chord type and arm before the notebook is released.

**Why first and not mixed in.**
- Mixed in, synthetic AAM gave nothing and `min7` suffered.
- As a first phase, real songs have the last word, and the main phase stays exactly R.
- Clips first gave the better, though insufficient, sign (+0.721).

**Why not a fourth arm (mixed in)?** It would need its own control and would turn the last trial into a search. **Why train R again?** F-MIX-v1's six R runs were already used to choose R; new seeds keep the comparison clean.

#### 7. Data and protected sets

- **Scored:** the same 110 Billboard dev songs, GuitarSet dev and SWD dev as F-MIX-v1. They are exposed, so any win is a development claim only.
- **Never opened:** GuitarSet player 04, Billboard test, Billboard `train_hidden`.
- **RWC audio stays on this PC.** The Kaggle ZIP is private and holds features and labels only, plus F-MIX-v1's ten AAM excerpts for the chroma check (limit 1e-4).
- **Overlap by title cannot be checked:** the download has no song titles. POP909 is Chinese pop, so overlap is unlikely, but a cover of a dev song is possible.

#### 8. Decision rule (FPOP-D6)

**Primary measure, as in F-MIX-v1:** Billboard dev sevenths score at the last checkpoint, mean of six seeds, at equal count. **Primary contrast: P − S.** One constant is added to the other arm's 36 outputs for `7`, `min7` and `maj7`, so that both arms say equally much seventh time. The search uses predictions only. Song interval 95%, 10,000 redraws, constants fixed.

| Rule | Requirement | Question |
|---|---|---|
| **Q1, primary** | P − S at least **+1.0** | does POP909-CL itself help? |
| **Q2** | song interval of P − S above 0 | could it be luck of the songs? |
| **Q3** | P − R at least **+1.0**, same measure | is it worth changing the recipe? |
| **Q4** | overall Tetrads: P − S and P − R at least 0 | does the whole get worse? |
| **Q5** | P − S at the selected checkpoint at least 0 | do both checkpoints agree? |
| **Q6** | all ten limits of P against R | does it break anything? |

Ten limits, as in F-MIX-v1. P may be lower than R by at most: GuitarSet 1.0, SWD 1.0, `maj` 3.0, `min` 5.0, minor chord right 3.0, `N` 3.0, `7` 5.0, `min7` 2.0, raw sevenths 2.5; false `N` may rise by 1.0. Exact limits pass; Q2 must be above 0. Margins are taken over unchanged, not fitted to POP909-CL.

By luck alone, at least one limit fails in about 4% of cases (F-MIX-v1's figure against R; not measured for P).

##### Fixed reading for the rare types: reported only

| Type | Dev time | Dev songs | Share of chord time | What may be said |
|---|---|---|---|---|
| `maj7` | 425 s = 0.118 h | 27 | 2.1% | "better" only if the song interval of P − R recall is above 0 **and** at least 10 songs improve |
| `sus4` | 340 s = 0.095 h | 21 | 1.7% | at most "a sign, no proof": P's mean recall at least 10%, right in at least 5 songs, and right at least 30% of the times it says `sus4` |
| `sus2` | 64 s = 0.018 h | 5 | 0.3% | nothing, numbers only |
| `dim` | 31 s = 0.009 h | 8 | 0.2% | nothing, numbers only |

Source: `reports/baselines/billboard-mixture/teacher-audit/quality_support.csv` (label counts); shares are [A]. For each type the report gives recall, time said, share right, songs with a hit and seeds above 0, for R, S and P. **None of this changes the verdict,** and nothing here can prove that F has learned `sus` or `dim`. Other sets give no way out: Billboard's test songs stay sealed.

##### Honest chances

Normal approximation with F-MIX-v1's interval width (±2.35) [A]. Q1 and Q2 together then need an observed gain of about **+2.4**, not +1.0.

| True gain | 0 | +0.7 (as in F-AUX-v2) | +1 | +2 | +3 |
|---|---|---|---|---|---|
| Q1 and Q2 pass | 2.5% | 9% | 13% | 38% | 71% |

Q3 to Q6 lower this further. "Not adopted" will therefore mean "no clear gain shown", not "proven useless".

#### 9. Verdicts and what follows

| Outcome | When | Recipe | Next step |
|---|---|---|---|
| **NOT ADMITTED** | stage 1 ends | songs + RWC-Pop | teacher steps with R |
| **ADOPT POP909-CL** | Q1 to Q6 all pass | songs + RWC-Pop, POP909-CL first | teacher steps with P, seed 20330110, update 8,000 |
| **NOT ADOPTED** | any of Q1 to Q6 fails | songs + RWC-Pop | teacher steps with R |

- **Reason named for NOT ADOPTED,** first match: POP909-CL hurts (P − S at most −1.0); no clear gain (Q1 or Q2); only longer training or no gain over R (Q3); checks disagree (Q4 or Q5); a limit fails (Q6). It changes nothing else.
- **R here means** F-MIX-v1's arm R, seed 20320110, update 8,000.
- **If S beats R clearly,** it is reported and not followed up: no new run comes from this note.
- **Teacher steps** (`F_LEN_V1.md`): a check on unexposed songs or PhatLavar's choice to skip it; a recalibrated HMM against the frozen F + HMM; PhatLavar's decision. They need their own approval.
- **A crash is not an outcome.** The same seed is run again from its start with the same code or a repaired bug. If all six seeds are not complete within the cap, the outcome is NOT ADOPTED, reason "not finished".

#### 10. Cost (estimates unless marked)

| Item | Amount |
|---|---|
| Labels and note checks | minutes |
| Rendering 906 songs, about 49.7 h of audio | about 10-30 min with 6 processes. **FluidSynth's speed is not measured;** the pilot measures it |
| Chroma and sound checks | about 80 min, from AAM's measured 3,982 s for 42.6 h |
| **Stage 1 in total** | **about 2 h, hard limit 5 h** |
| Disk | about 1.5 GB at the peak. Keeping all WAVs would need about 31 GB, so they are not kept |
| Private Kaggle ZIP | about 150-200 MB |
| R per run | about 1,530 s (measured 1,498-1,561 s) |
| S and P per run | about 1,820 s |
| **Stage 2 in total** | 6 × 1,530 + 12 × 1,820 = 31,020 s = **8.6 GPU-hours** |
| Caps | 3,000 s per run; 10 h in total; no new seed after 10 h of session. A second session may finish missing seeds |

**What PhatLavar does:** lock, upload one private ZIP, run one notebook, return one ZIP.

#### 11. For the implementer

| Need | Where | Exists |
|---|---|---|
| RWC cache, AAM excerpts, reference chroma | `runs/exports/f-mix-v1-inputs.zip`, sha256 `9f175e50…` | yes |
| Song cache | as F-MIX-v1 | yes |
| NNLS24 tools | pins in `configs/teachers/f-mix-v1.json` | yes |
| Note rules, pitch and timing meters | `src/acr/data/auxaudit/{played,pitch,timing,meters}.py` | yes; `sus`, `dim`, `aug` claims are new |
| MIDI reader | `src/acr/data/auxaudit/midi.py` | yes, but it drops velocities and pedals. Rendering must copy the original events, each role on its own channel |
| First phase | `src/acr/experiments/f_aux/run.py` | partly: `PRETRAINED` takes one source and 16 windows. A joined first phase followed by R's joined main phase is new |
| Scorer | `src/acr/experiments/f_mix/score.py` | yes; contrasts change |
| The four files of section 4 | – | **no: blocked until the lock** |

Names: `configs/teachers/f-pop-v1.json`, `src/acr/experiments/f_pop/`, `notebooks/teachers/t09_f_pop.ipynb`, tag `exp/f-pop-v1`.

#### 12. Assumptions

| ID | Choice | Basis |
|---|---|---|
| A1 | the musicians' chord notes are right; only names are ours | BACHI paper; tested in 5.4 |
| A2 | bass decides `sus2` or `sus4`; unclear cases are X | F's 24 inputs hold a bass half |
| A3 | 70% limit also suits `sus`, `dim`, `aug` | taken over from sevenths; **not tested on these types** |
| A4 | 1,500 first-phase updates | about two passes; session time |
| A5 | sound recipe of 5.2 | choice, no tuning on scores |
| A6 | margins and limits of F-MIX-v1 | comparability |
| A7 | minimum of 0.5 h `maj7`, 1.0 h `sus` | about half the survey's estimate |

#### 13. Weakest points

1. **Synthetic sound.** No voice, no real mix. The closest precedent failed.
2. **Low power.** See "Honest chances".
3. **The measure and the data do not quite meet.** POP909-CL is wanted for `sus` and `maj7`, but the verdict rests on sevenths, of which it has few. Judging by `sus` is impossible with 340 s in dev.
4. **It may be forgotten.** 8,000 later updates on real songs can wipe out rare types learned first. Then P equals S, and the verdict is right to say no.
5. **`sus` hours are uncertain** until our naming and the 70% test have run. Stage 1 may end there.
6. **Quantized notes and written-out arrangements:** every note sits on a grid of 24 steps per beat. Tempo varies, playing does not.

#### 14. Literature: read or not

- **Read through page extraction, partly:** POP909-CL's README and three scripts, the BACHI page, decider's card, slakh-generation, tinysoundfont, py-meltysynth, FluidSynth's settings and manual page, both SoundFont licences.
- **Not read:** the BACHI PDF, POP909's original paper, FluidR3's own licence file (MIT per the coordinator), FluidSynth's licence text.
- **Novelty:** none claimed. This is a data trial.
- Skill used: `experiment-plan`, as a checklist only.

#### 15. NOT verified

- That the ZIP holds `metadata.csv` and equals the folder of the same name.
- How many hours of `sus2`, `sus4`, `min7` and `hdim7` remain under our rules, and the total labelled hours.
- That FluidSynth's Windows build runs here, its speed, and that two renders are byte-identical.
- Contents and unpacked size of `fluid-soundfont.tar.gz`.
- The first-phase cost per update (taken from R's average) and P's luck rates.
- Any song shared with Billboard dev, GuitarSet or SWD.
- The label function was read in full by the coordinator at the pinned commit, which confirms the reading in section 2. It was not run; check 3c tests it. It also has a `+7` template (augmented triad with a minor seventh), which our table sends to X.

#### 16. Lock text

> LOCKED by PhatLavar on 2026-12-30. Decisions FPOP-D1 to FPOP-D6 as recommended. Approved downloads: the four files of section 4 (`POP909_processed.zip`, 4,814,351 bytes; `fluidsynth-v2.6.4-win10-x64-cpp11.zip`, 2,731,260 bytes; `fluid-soundfont.tar.gz`, 130,294,103 bytes; `GeneralUser-GS.sf2`, 32,319,396 bytes) with their licence texts. This lock covers both stages: stage 2 starts without a new approval, but only if stage 1 passes every rule. Not approved: any other download, uploading RWC or rendered audio, protected data, replacing the frozen teacher, or any further data run for F.
