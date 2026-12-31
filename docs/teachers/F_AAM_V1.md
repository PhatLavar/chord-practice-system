# F-AAM-v1: do AAM's synthetic songs help teacher F on real songs?

[Tiếng Việt](F_AAM_V1-VIE.md)

**Status (28 December 2026): run on Kaggle and independently verified. Verdict: NO USEFUL GAIN. Auxiliary data for F is closed, and L8 on songs stays the base recipe.** See [results](#training-28-december-2026-no-useful-gain). Protocol LOCKED by PhatLavar on 2026-12-27, copied in full in the [appendix](#appendix-a-locked-protocol-v1).

**Next step, not approved yet:** a short protocol that recalibrates the HMM for the new F and compares it with the frozen F + HMM ([details](#next-step)). **Update, 28 December 2026:** PhatLavar did not take this step up, so it stays open and unapproved, and reopened the search for training data for F instead ([survey](../baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--28-december-2026)).

**What stays the same:** the teacher in use is the frozen F + HMM. The base recipe is L8 (8,000 updates on songs). GuitarSet player 04, Billboard test and Billboard `train_hidden` stay sealed. **Update, 30 December 2026:** F's official training set is now songs + RWC-Pop, decided in [F-MIX-v1](F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted); the length of 8,000 updates stays.

| Item | Path |
|---|---|
| Config | [f-aam-v1.json](../../configs/teachers/f-aam-v1.json) |
| Notebook | [t06_f_aam.ipynb](../../notebooks/teachers/t06_f_aam.ipynb), pinned to tag `exp/f-aam-v1` (`582acfc`) |
| Code | [f_aam package](../../src/acr/experiments/f_aam/__init__.py): data stage [run.py](../../src/acr/experiments/f_aam/run.py), scorer [score.py](../../src/acr/experiments/f_aam/score.py). Training uses the [f_aux package](../../src/acr/experiments/f_aux/__init__.py) |
| Tags | `exp/f-aam-v1-data` (`2b6d11f`) for the data stage; `exp/f-aam-v1` (`582acfc`), with the seven input pins filled, for training |
| Receipts | [setup-verification.json](../../reports/teachers/f-aam-v1/setup-verification.json); data stage: [data-stage.json](../../reports/teachers/f-aam-v1/data-stage.json) and, per song, [data-songs.csv](../../reports/teachers/f-aam-v1/data-songs.csv); training: [verdict.json](../../reports/teachers/f-aam-v1/verdict.json), [parity.json](../../reports/teachers/f-aam-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-aam-v1/returned/input-check.json) |
| Tests | [test_f_aam.py](../../tests/test_f_aam.py), [test_f_aam_data.py](../../tests/test_f_aam_data.py), [test_matrix_f_aam.py](../../tests/test_matrix_f_aam.py) |

## 1. Question

At the base recipe L8, does replacing 4 extra real-song windows per update with 4 AAM windows raise Billboard dev Tetrads by at least 1 point? Does it do so without F losing seventh chords, N ("no chord"), or its GuitarSet and SWD scores?

AAM (Artificial Audio Multitracks) is a set of computer-made songs with chord annotations and MIDI.

**What must be ruled out:**

- "Any extra training would have helped as much." Arm C1 answers this.
- "The gain comes from calling everything plain major or minor." The limits on seventh chords answer this.
- "The checkpoint was picked to suit AAM." The deciding checkpoint is fixed now, for every arm.

## 2. What is known

| Fact | Value |
|---|---|
| Base recipe | L8. L16 gave +0.24 at the selected and +0.87 at the last checkpoint: no useful gain by its rule. F is not called converged ([F-LEN-v2](F_LEN_V2.md#14-results-27-december-2026)) |
| Mixing single-chord clips into training | HARM: −0.86 against C1, N recall 52.6 to 27.7 ([F-AUX-v1](F_AUX_V1.md#10-results-25-december-2026)) |
| AAM labels | admitted with full major/minor labels; pitch check 94.88%, on 20 of 3,000 songs ([AUX-AUDIT-v1.2](../baselines/AUX_AUDIT_V1_2.md)) |
| Songs 0001–1000 | 42.63 h: major 22.74, minor 19.00, N 0.885, X 0.01. **No seventh chords** |
| Chord time that the MIDI supports | 33.90 of 41.74 h; 18.8% is not supported |
| Left for training after all masks | 34.12 h by the locked note's count, 34.14 h by the code's frame rule |
| Training F on AAM | not done in this project before this study |

One paper (arXiv 2508.05878, Table 3) trained a different model on NNLS chroma with major/minor chords only. With 192 AAM songs, Billboard MajMin went from 77.55 ± 7.01 to 80.23 ± 5.23, and Winterreise fell from 74.31 to 72.69. It says nothing about sevenths. A gain of 1 point or more in full Tetrads is therefore possible, not expected.

## 3. Stage 1: data, eight automatic steps

All steps run on PhatLavar's computer, before any training. Nobody listens to anything.

**The file** (FAAM-D2, approved on 27 December 2026): `0001-1000-audio-mixes.zip`, Zenodo 5794629 v1.1.0, 14,710,551,938 bytes, md5 `55feacbd10405191098f1906174c374b`, CC BY 4.0. Songs are read from the ZIP one by one, nothing in it is executed, and no other file is downloaded.

| Step | Rule | A song that fails | The study stops if |
|---|---|---|---|
| 1. File | size and md5 match | – | any mismatch after one repeated download |
| 2. Inventory | exactly one mix for each of the 1,000 annotated songs | – | a song is missing, extra or double |
| 3. Same songs as audited | 6 audited songs: length within 0.1 s, median chroma similarity to the audited mix at least 0.90 | – | any of the 6 fails |
| 4. Bad files | decodes; finite; covers the last label within 0.1 s; peak at least 0.01; at most 1% of samples at full scale; at most 2% of labelled frames with empty chroma | excluded | more than 20 songs fail |
| 5. Pitch check | the unchanged v1.2.1 rule on all songs left: does a chord's own label fit the audio better than shifted labels? | flagged songs excluded | win share below 80%, or more than 2% flagged |
| 6. Controls | K1: 100 songs shifted by a known amount, at least 90% must follow. K2: wrong labels, must fail. K3: GuitarSet train, must pass | – | any control is not valid |
| 7. Enough left | hours after all masks | – | fewer than 30 labelled hours |
| 8. Level | AAM's median frame peak lies inside the songs' 1st–99th percentile | – | it lies outside |

A stop ends the study with "AAM not usable as tested". The limits are not loosened, and no second ZIP is fetched. The locked note checks why a wrong stop at steps 3, 4, 5 and 7 is unlikely.

**What goes to Kaggle:** one PRIVATE ZIP with features, labels, windows, attribution and ten 20-second AAM excerpts. Kaggle needs the excerpts to check that it computes the same chroma (largest difference allowed 1e-4).

**Attribution:** "AAM: Artificial Audio Multitracks Dataset v1.1.0, Fabian Ostermann and Igor Vatolkin, doi 10.5281/zenodo.5794629, CC BY 4.0. Changes: chroma extracted, labels partly masked, short excerpts cut."

## 4. Labels

| Moment in an AAM song | Label |
|---|---|
| Chord supported by the MIDI | its major or minor chord |
| Chord not supported (18.8% of chord time) | ignored; the rest of the song stays |
| N while no pitched instrument sounds (about 0.23 h) | N |
| N while bass or melody sounds (about 0.66 h) | ignored |
| Chord label, but the chroma is empty | ignored |
| N, and the chroma is empty | N |
| After the last label | ignored |

- **"Not supported" does not mean "wrong".** In most of this time the third, the note that separates major from minor, is missing or too short. The pitch check cannot settle these cases, so the time is ignored.
- **AAM is not a fix for N.** Only about 0.7% of its labelled time is N, against about 5% in the Billboard training songs.
- Windows of 108 frames without any labelled frame are dropped. The locked note counts 13,540 of 15,804 left; the code counts 13,542 of 15,809, because it labels a frame by its start time, as for F's songs. Both totals stop at each song's last label. The real mixes run on for about 2.7 s after it, so the data stage counts 13,542 of 16,057: in 248 songs that tail starts one more window, always without a label. 16 songs have no labelled frame left.

## 5. Stage 2: the three arms

| Arm | Extra windows per update | Role | Time per run (estimate) |
|---|---|---|---|
| **C0** | none | the base recipe L8, trained again; A must beat it to be adopted | 1,050 s |
| **C1** | 4 replayed song windows (1 GuitarSet, 1 SWD, 2 Billboard) | the same extra work, no new data | 1,550 s |
| **A** | 4 AAM windows | the treatment | 1,550 s |

- **Loss in C1 and A:** 0.8 × songs + 0.2 × extra windows. C0 uses songs only.
- **The same in every arm:** 128,000 song windows in the same order per seed, the same starting weights, L8's learning-rate steps, a check every 400 updates, no HMM, no early stopping.
- **Six new seeds:** 20300110, 20300120, 20300130, 20300140, 20300150, 20300160; 18 runs in total.
- A draws 32,000 AAM windows, about 2.4 passes over them.
- **No arm can be dropped.** Without C1, extra song exposure could look like an AAM effect. Without C0, A could beat a C1 that is itself worse than the base recipe.

## 6. Which checkpoint decides

**The last one (update 8,000), for all three arms.**

- This was decided **after seeing F-LEN-v2**. It applies equally to all arms, and all seeds are new.
- Reason: the selection score sees only GuitarSet and SWD. Over the 12 finished L8 runs, the last checkpoint was 0.16 points better on Billboard on average.
- The selected checkpoint is still saved and reported, and it must not contradict (check E4).

## 7. Decision rule

Billboard dev Tetrads (share of time with the full chord right), 110 songs, last checkpoint, mean of 6 paired seeds, in points. Exact limits pass.

| Check | Rule | Why |
|---|---|---|
| **E1, primary** | A − C1 at least +1.0 | the data itself helps |
| E2 | 95% song interval of A − C1 above 0 | not carried by a few songs |
| E3 | A − C0 at least +1.0 | worth adopting over the base recipe |
| E4 | A − C1 at the selected checkpoint at least 0 | the two checkpoints do not contradict |

There is no "above 0 in every seed" rule. All per-seed values are reported.

**Chance to pass E1 and E3 together**, before the limits of section 8. It assumes that C1 and C0 are equally good on average; earlier paired spreads were 0.18 to 0.64:

| True gain | Spread 0.30 | Spread 0.50 | Spread 0.64 |
|---|---|---|---|
| +1.5 | about 100% | 99% | 95% |
| +1.2 | 91% | 74% | 66% |
| +1.0 | 33% | 33% | 33% |
| +0.8 | 1% | 6% | 10% |

Even a true gain of +1.0 passes only one time in three. The locked note accepts this: a gain that small would not pay for a new data source.

## 8. Limits and their luck rates

A against C0, last checkpoint, in points. "Fails by luck" is the chance of failing when AAM changes nothing, estimated from the two length studies.

| Metric | May fall by at most | L8 level (F-LEN-v2) | Fails by luck |
|---|---|---|---|
| GuitarSet Tetrads | 1.0 | 26.6 | 0.1% |
| SWD Tetrads | 1.0 | 57.1 | 2.2% |
| `maj` recall | 3.0 | 76.9 | about 0% |
| `min` recall | 3.0 | 55.7 | 1.4% |
| N recall | 3.0 | 57.7 | 3.7% |
| False N (may **rise** by) | 1.0 | 1.3 | about 0% |
| Tetrads over 7/maj7/min7 time | 2.5 | 19.3 | 5.0% |
| dominant-7 recall | 5.0 | 27.7 | 4.5% |
| `min7` recall (new) | 2.0 | 13.8 | 4.9% |

- **At least one limit fails by luck** in 12% of cases if A − C0 varies like L16 − L8, 6% if like L8 − L4, and 26% if A and C0 differ like unrelated runs.
- The sevenths limits are wider than in earlier studies. With the old limit of 1.0, luck alone would have rejected a harmless AAM in 32% to 39% of cases by the length studies.
- **Seen in the coordinator's software test** ([section 12](#12-setup-verification)): with L16 in place of A, `min` recall fell by 4.06, beyond the limit of 3.0. A changed amount of training alone can therefore cross that limit. The locked rules stay as they are. The scorer prints C1 − C0 for Tetrads only; for the other metrics it can be computed from the numbers per arm and seed that the report stores in `verdict_numbers`.

## 9. Verdicts, in this order

| Verdict | When | Action |
|---|---|---|
| INVALID | a pin, pairing, parity or finite-value check fails, or runs are missing | no verdict; fix the cause, same protocol |
| AAM HURTS | A − C1 at most −1.0 | close |
| **AAM HELPS** | E1–E4 and all limits hold | A is a **candidate** only |
| NOT ADOPTED: LIMIT | E1–E4 hold, a limit fails | close; name the limit and its luck rate; do not say "harmful" if only sevenths limits failed |
| NOT ADOPTED: CHECKS DISAGREE | E1 holds, but E2, E3 or E4 fails | close; name the check |
| NO USEFUL GAIN | everything else | close; say if the interval still reaches +1.0 |

Two notes are printed when true and never change the verdict:

- "Extra training, not AAM": C1 − C0 is at least +1.0.
- "Drift to plain chords": A predicts less seventh time than C0 in all 6 seeds.

**"Close" means** that auxiliary data for F stops and L8 on songs stays the base recipe. There is no ratio sweep, second ZIP, extra seed, or rescue by the selected checkpoint.

## 10. What happens next, fixed now

- **If AAM helps:** the candidate is A's update-8,000 weights at seed 20300110. The frozen F + HMM stays until three conditions are met: a check on unexposed songs or PhatLavar's explicit choice to skip it, a recalibrated HMM compared with F + HMM, and PhatLavar's decision.
- **If it does not:** F's training data is settled as it is.
- **In both cases the next step is the same:** a short protocol that recalibrates the HMM for the new F and compares it with the frozen F + HMM. That step needs its own approval.

**Outcome (28 December 2026):** AAM did not pass, so F's training data is settled as it is, and F-LEN-v1's L8 goes into the HMM comparison.

**What the result cannot show:** performance on new songs, because this is the fifth study in this series on the same 110 exposed Billboard songs; whether another ratio, more AAM or more real songs would do better; whether AAM is good or bad for sevenths beyond the limits above; anything about the HMM or the student.

## 11. Cost

| Item | Cost (estimates unless marked) |
|---|---|
| Download | 14.71 GB once; **done** on 28 December 2026 |
| Data stage | **done**: 3,982 s = 1.1 h of computing (measured). The forecast from the rehearsals was 1.3 to 1.6 h plus hashing, labels and packaging. Hard limit 5 h |
| GPU | **done**: 18 runs, 24,646 s = 6.8 h (measured). The estimate was 24,900 s = 6.9 h, plus about 1 h of preparation |
| GPU limits (fixed) | 45 minutes per run, 9 h in total, stopped runs included |

One Kaggle session was enough: about 7.2 h, preparation included. No new seed starts after 9.5 h of session time.

## 12. Setup verification

**Implementer** ([receipt](../../reports/teachers/f-aam-v1/setup-verification.json)):

- Full suite, 48 modules: 613 run, 0 failed, 2 skipped because tag `exp/f-aam-v1` did not exist then; `verify_structure` exit 0.
- **Rehearsal** on the 20 AAM mixes already on disk: all 8 steps pass in 382 s, with the same win for all 1,368 segments as in the v1.2.1 audit. It is not a run on the real archive.
- An interrupted and resumed rehearsal gives the same ZIP as an uninterrupted one.
- **Smoke:** the notebook's cells ran on synthetic data on CPU, 18 runs plus the scorer. Empty pins are refused.
- **Regression:** the F-AUX-v1, F-AUX-v2, F-LEN-v1 and F-LEN-v2 runs rescored with the new code give the committed verdicts, byte for byte. C0's draws at seed 20280110 equal F-LEN-v1's L8.

**Coordinator's review** (the main session's own report; no receipt):

- Full suite on the final code: 48 modules, 613 run, 0 failed, 2 skipped for the same reason. Clean clone of `2b6d11f`: the three F-AAM test modules, 52 run, 0 failed, 1 skipped.
- **Labels:** the rehearsal labels were rebuilt with separate rule code from the raw annotations and MIDI: 19 songs, 32,543 frames, 0 different. The parsers and the support test are shared, so this is not a fully independent check.
- **N rule:** checked note by note on all 66 of the 1,000 songs that have an N label. Of 34,325 annotated N frames, the code keeps 9,088 (0.234 h) and the check 9,079; 57 frames differ, about 5 s. The rehearsal's own training labels contain no N, so the rehearsal did not exercise this rule.
- **Scorer on real returned runs:** F-LEN-v2's L8 stood in for C0 and C1, L16 for A. The scorer reproduces the committed differences (+0.868 last, +0.239 selected) and the L8 levels in section 8, and prints NO USEFUL GAIN. **This is a software check, not a result about AAM.**

**After the data stage** (`582acfc`): two tests, in [test_f_aam_data.py](../../tests/test_f_aam_data.py) and [test_matrix_f_aam.py](../../tests/test_matrix_f_aam.py), now set their own empty pins, because the config's pins are filled. Only tests changed; `src/` is the same as at `2b6d11f`.

## 13. Run steps

| Step | Who | What | State |
|---|---|---|---|
| a | PhatLavar | decide on the download, FAAM-D2 | done: approved on 27 December 2026 |
| b | coordinator (main session) | download the ZIP and run the data stage | done on 28 December 2026: all 8 steps pass ([section 18](#18-results)) |
| c | coordinator | fill the pins, commit, cut tag `exp/f-aam-v1`, push | done: `582acfc` |
| d | PhatLavar | run t06 on Kaggle | done on 28 December 2026; do not run it again |
| e | PhatLavar | return the results ZIP | done; scored and verified on 28 December 2026 ([results](#training-28-december-2026-no-useful-gain)) |

PhatLavar never has to listen or check by hand.

**Step b (done; kept as a record).** The ZIP goes to the gitignored `data/raw/aux/aam/archives/`. The data stage downloads nothing itself, continues where it was if interrupted, and runs only if `src/` and `configs/` equal tag `exp/f-aam-v1-data`:

```powershell
.venv/Scripts/python.exe -I -m acr.experiments.f_aam.run --archive data/raw/aux/aam/archives/0001-1000-audio-mixes.zip
```

**Step c (done; kept as a record).**

```powershell
.venv/Scripts/python.exe -I -m acr.experiments.f_aam.inputs pin
```

**Step d (done; kept as a record).** About 8 hours: about 1 hour of preparation and 7 hours of training. The notebook takes its code from GitHub at tag `exp/f-aam-v1`.

1. Upload `runs/exports/f-aam-v1-inputs.zip` (117,047,808 bytes) as a new **PRIVATE** Kaggle dataset.
2. Import [t06_f_aam.ipynb](../../notebooks/teachers/t06_f_aam.ipynb) as a private notebook. Turn Internet on, select one GPU T4 and attach that dataset.
3. Run every cell from top to bottom, in one go. The notebook prints progress, never a score.

**Step e (done; kept as a record).** Download `f-aam-v1-results.zip` and put it in `runs/imports/`.

**If a check before training fails:** stop and report the message.

**If a run stops, or no new seed starts after 9.5 h:**

1. Run the export cell. It lists the missing runs and ends with an error on purpose. Download the partial ZIP.
2. In a second session, attach that ZIP as well as the input dataset, and select the same GPU type.
3. If a seed is unfinished, write its cause in `RESTART_CAUSE`, for example `{20300120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with all three runs finished are kept; an unfinished seed starts again whole.

After the return, the results are scored once, only when all 18 runs exist, and an independent verifier rescores them:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aam.score --root <returned>/full --output reports/teachers/f-aam-v1/verdict.json
```

## 14. Locked decisions

| ID | Decision | State |
|---|---|---|
| **FAAM-D1** | Lock this design | locked |
| **FAAM-D2** | Download `0001-1000-audio-mixes.zip` | **approved by PhatLavar on 27 December 2026** ("Đồng ý, tải đi"): this one file, and running the data stage |
| **FAAM-D3** | Check all 1,000 songs first, locally, with fixed stop rules | locked |
| **FAAM-D4** | Three arms, 6 new seeds | locked |
| **FAAM-D5** | The last checkpoint decides, for all arms | locked |
| **FAAM-D6** | At least +1.0 over C1 **and** over C0 | locked |
| **FAAM-D7** | Sevenths limits 2.5 / 5.0 / 2.0 | locked |
| **FAAM-D8** | Ignore unsupported chords, and N with bass or melody; keep the rest of each song | locked |
| **FAAM-D9** | If AAM does not pass, stop auxiliary data for F and go to the HMM comparison | locked |

## 15. Readings of the locked note

The implementer reports no deviations. The config lists 19 `implementer_readings` that fix the meaning where the note left room. The main ones:

- **File:** the runner never downloads. The first size or md5 mismatch asks for the one repeated download; only a second mismatch is the stop.
- **Inventory:** a mix must be named by its four-digit song ID, alone or with "mix". Other names stop the run as UNKNOWN LAYOUT, without a verdict on AAM.
- **Empty chroma** in step 4 is counted under chord labels only, because true N is silent.
- **Pitch check:** it measures every chord segment of the songs left after step 4; flagged songs are excluded afterwards.
- **Time limit:** a 12-song smoke predicts the whole computing time. "Too slow" means stop and report; it is not a verdict.
- **Verdict numbers:** the last checkpoint gives all of them. The selected one gives only E4 and the report.
- **Exact values:** +1.0 in E1 and E3, 0 in E4 and every limit pass. E2 needs a lower end above 0. A − C1 = −1.0 is AAM HURTS.
- **A failed limit** is reported but does not rename CHECKS DISAGREE or NO USEFUL GAIN.
- **INVALID** also covers a missing or failed parity or input check, and runs with another AAM input than the pinned one.

## 16. Sources

The coordinator searched GitHub and read the paper after the lock, under agent rules 25–26. Nothing in the locked plan changed, and no code was copied.

| Source | Licence | What it says |
|---|---|---|
| [ArtificialSongGenerator](https://github.com/fabianostermann/ArtificialSongGenerator), AAM's own generator | MIT | A mixing script writes `<ID>_mix.<ext>` and normalizes to full scale. Chords are only the major and minor triads I, ii, iii, IV, V and vi, with the root in the bass. Pads and arpeggios are switched on at random (0.8 and 0.5) |
| AAM paper, EURASIP 2023, [doi 10.1186/s13636-023-00278-7](https://doi.org/10.1186/s13636-023-00278-7) | CC BY 4.0 | The mixes are FLAC at 44.1 kHz. The authors name limits: constant rhythms, few instruments, no singing |
| [ChordMini](https://github.com/ptnghia-j/ChordMini), arXiv 2602.19778 | MIT | Pseudo-labels plus distillation with a BTC teacher. A possible lead for later only: not planned, not approved |

- **Random pads and arpeggios** mean that some parts have a chord label but no chord instrument. That is a likely explanation for much of the unsupported label time, not a proven one.
- **Two open points of the locked note are closed by this reading:** the note says that the AAM paper was not read and that the audio format is unknown. The note itself is not edited.
- No ready-made public loader for AAM chord labels was found.

## 17. NOT verified

- The coordinator's recount of the data stage and the cause of the slow first try have no receipt ([section 18](#18-results)).
- The data stage has not been repeated by an independent verifier.
- 1,986 of AAM's 3,000 mixes have never been opened in this project. All of them are outside this ZIP.
- All luck rates and power values come from studies without AAM.

After the run:

- A replay of the GPU training.
- The starting weights. The three arms of each seed report the same starting hash, but rebuilding the weights from the seed gives another hash on this machine. The same happens for the F-LEN-v1 and F-LEN-v2 runs that were tried.
- The song caches built on Kaggle: their hash equals F-LEN-v2's, but the verifier did not rebuild them.
- The Kaggle session log.
- The `min7` count, the 1.005 and the 55 against 55 in [section 18](#18-results) have no receipt.

## 18. Results

### Data stage (28 December 2026): all 8 steps pass

Receipts: [data-stage.json](../../reports/teachers/f-aam-v1/data-stage.json) and [data-songs.csv](../../reports/teachers/f-aam-v1/data-songs.csv), commit `582acfc`. This is a check of the data. It is not a result about teacher F.

| Step | Found | Limit |
|---|---|---|
| 1. File | size and md5 match | exact match |
| 2. Inventory | 1,000 mixes; none missing, extra or double | exactly 1,000 |
| 3. Same songs as audited | 6 of 6 songs: same length, similarity at least 0.9998 | 0.1 s; at least 0.90 |
| 4. Bad files | 0 songs excluded; 0 songs with more than 0.1% of samples at full scale | at most 20 excluded |
| 5. Pitch check | 66,274 of 69,647 segments win: 95.16%. 0 of 1,000 songs flagged | at least 80%; at most 2% flagged |
| 6. Controls | K1: 100 of 100 songs follow the shift. K2: wrong labels win 4.4% and fail, as they must. K3: GuitarSet train 96.9%, 0 flagged | all three valid |
| 7. Enough left | 34.14 h: major 18.38, minor 15.53, N 0.23. 984 songs with labels, 16 without | at least 30 h |
| 8. Level | median frame peak 3.72 on chord frames, 3.70 on all frames | −0.53 to 4.96 |

- **Step 5:** the locked note's forecast from MIDI alone was 98.2%.
- **Step 7:** 13,542 of 16,057 windows have a label; [section 4](#4-labels) explains why the total is larger than the earlier count. 8 chord frames are ignored because their chroma is empty.

**The download** was complete on 28 December 2026 at 01:10. It was one download that resumed after five interruptions, not the "repeated download" of step 1.

**First try, 01:11: stopped by the time forecast.** Steps 1 and 2 passed. The 12-song smoke then predicted 6.0 h, over the locked 5 h: TOO SLOW, which means stop and report. It is not a verdict.

- **Cause, as reported by the coordinator:** the computer was busy. A game used about 3 CPU cores, and song 0001 took 49 s against 10.7 s in the rehearsal. The forecast also counts each worker's start-up as song time.
- **What was done:** with PhatLavar's approval, the 12 smoke songs' temporary results were deleted and the same command was run again after the game was closed. Code, limits and rules did not change.
- **Time already spent** stayed in the counter: 947 s. The first receipt shows 964.5 s, because the counter is saved after each finished song and the last 17 s came after that.

**Second try, 01:47 to 02:38: complete.** The smoke predicted 1.1 h. Computing took 3,982 s in total, with the 947 s of the first try included.

**Recount by the coordinator** (no receipt):

- **Step 5** from the stored table: 66,272 wins, 0 songs flagged. The 2 missing wins become ties because the table rounds the pitch values.
- **Labels:** 1,323,321 of 1,323,344 labelled frames equal AAM's own beat annotation. The other 23 (about 2 s) lie where that annotation overlaps two chords at a section change.
- **Timing:** the stored features fit the labels best at time offset 0.

**Training input:** `runs/exports/f-aam-v1-inputs.zip`, 117,047,808 bytes, sha256 `9731d53045f67d044451215029e93049850a958fc90bfe046ffc31e230c7286c`, **PRIVATE**. It holds 984 songs, 13,542 windows and 1,323,344 labelled frames. Its seven pins are in the config.

### Training (28 December 2026): NO USEFUL GAIN

**Verdict: NO USEFUL GAIN. The study closes: auxiliary data for F stops, and L8 on songs stays the base recipe. The frozen F + HMM teacher does not change.** The result-verifier confirmed the verdict.

All 18 runs finished on Kaggle in one session, with no restart: 24,646 s = 6.8 GPU-hours, against an estimate of 6.9 and a limit of 9. The session took about 7.2 h by the file times in the ZIP. A C0 run took 990 to 1,059 s, a C1 run 1,520 to 1,568 s and an A run 1,516 to 1,589 s. Parity on the ten AAM excerpts passed with a largest difference of 0, and the input check passed ([returned checks](../../reports/teachers/f-aam-v1/returned/)). Results ZIP: `runs/imports/f-aam-v1-results.zip`, 598,299,832 bytes, sha256 `49c5b4137e0f613e7620a3ff3fceebac5492411160c3794a3d7765fbbf43e7da`. Receipt: [verdict.json](../../reports/teachers/f-aam-v1/verdict.json), commit `7d242b3`.

#### Scores

Percent, mean of 6 seeds, last checkpoint unless stated:

| Measure | C0 (songs only) | C1 (more songs) | A (AAM) |
|---|---|---|---|
| **Billboard dev Tetrads** | 53.59 | 53.79 | 53.93 |
| Billboard dev Tetrads, selected checkpoint | 53.70 | 53.59 | 53.91 |
| GuitarSet Tetrads | 26.55 | 26.73 | 26.56 |
| SWD Tetrads | 57.81 | 57.61 | 58.71 |
| Billboard `maj` recall | 76.45 | 76.35 | 76.46 |
| Billboard `min` recall | 56.00 | 54.38 | 61.83 |
| Billboard dominant-7 recall | 29.15 | 29.66 | 29.25 |
| Billboard `min7` recall | 11.57 | 16.41 | 5.49 |
| Tetrads over 7/maj7/min7 time | 19.17 | 21.43 | 16.66 |
| Billboard N recall | 57.16 | 58.11 | 56.95 |
| False N (chord time called N) | 1.32 | 1.43 | 1.32 |
| Share of time predicted as 7/maj7/min7 | 11.28 | 11.97 | 9.05 |

#### Contrasts per seed

Billboard dev Tetrads, last checkpoint; the last column uses the selected checkpoint:

| Seed | C0 | C1 | A | A − C1 | A − C0 | C1 − C0 | A − C1, selected |
|---|---|---|---|---|---|---|---|
| 20300110 | 53.04 | 52.68 | 53.36 | +0.676 | +0.323 | −0.353 | +0.099 |
| 20300120 | 54.26 | 54.49 | 54.88 | +0.392 | +0.629 | +0.237 | +0.415 |
| 20300130 | 54.08 | 54.48 | 53.87 | −0.610 | −0.211 | +0.399 | +0.087 |
| 20300140 | 53.69 | 53.89 | 54.37 | +0.481 | +0.678 | +0.197 | +0.481 |
| 20300150 | 53.01 | 53.21 | 53.16 | −0.049 | +0.156 | +0.205 | +0.104 |
| 20300160 | 53.46 | 53.97 | 53.95 | −0.025 | +0.489 | +0.513 | +0.734 |
| **Mean** | **53.59** | **53.79** | **53.93** | **+0.144** | **+0.344** | **+0.200** | **+0.320** |
| 95% song interval | | | | [−0.489, 0.828] | [−0.199, 0.923] | [−0.132, 0.498] | [−0.339, 1.034] |

#### Checks

| Check | Value | Result |
|---|---|---|
| E1, A − C1 at least +1.0 | +0.144 | **fail** |
| E2, 95% song interval of A − C1 above 0 | [−0.489, 0.828] | **fail** |
| E3, A − C0 at least +1.0 | +0.344 | **fail** |
| E4, A − C1 at the selected checkpoint at least 0 | +0.320 | pass |

The song interval does not reach +1.0.

#### Limits: two of nine fail

A against C0, last checkpoint, in points:

| Metric | Limit | A − C0, mean | Worst seed | Fails by luck | Result |
|---|---|---|---|---|---|
| GuitarSet Tetrads | −1.0 | +0.01 | −0.51 | 0.1% | holds |
| SWD Tetrads | −1.0 | +0.91 | −0.62 | 2.2% | holds |
| `maj` recall | −3.0 | +0.02 | −1.00 | about 0% | holds |
| `min` recall | −3.0 | +5.83 | +4.40 | 1.4% | holds |
| N recall | −3.0 | −0.21 | −2.37 | 3.7% | holds |
| false N (upper limit) | +1.0 | 0.00 | +0.10 | about 0% | holds |
| Tetrads over 7/maj7/min7 time | −2.5 | −2.510 | −4.72 | 5.0% | **fails** |
| dominant-7 recall | −5.0 | +0.09 | −4.37 | 4.5% | holds |
| `min7` recall | −2.0 | −6.08 | −7.21 | 4.9% | **fails** |

- **`min7` recall fails clearly:** it falls in all 6 seeds, by 5.0 to 7.2 points.
- **Time under sevenths fails by 0.010 points.** That is a coin toss: without seed 20300110, or without 20300160, it holds.
- **The verdict does not depend on these two limits.** It comes from E1: A − C1 is +0.144, and +1.0 was required.
- **The verdict AAM HURTS does not apply.** It needs A − C1 at most −1.0.

**The two notes of [section 9](#9-verdicts-in-this-order):** "Drift to plain chords" applies. A predicts less seventh time than C0 in all 6 seeds (−3.65, −2.58, −1.37, −2.00, −1.02, −2.80 points). "Extra training, not AAM" does not apply: C1 − C0 is +0.200, below +1.0.

#### How firm the verdict is

- The verdict is the same without any one seed, and no single seed reaches +1.0 in A − C1. The highest is +0.676.
- Without seed 20300130 the upper end of the song interval is 1.005, so it would just reach +1.0. The verdict would still be NO USEFUL GAIN.
- Song 0629 alone carries the small A − C1: without it the mean is −0.012.
- Against C1, A is better on 55 songs and worse on 55.

The 1.005 and the 55 against 55 are in no receipt. They were recomputed from the returned runs with the scorer's own functions.

#### Where minor and `min7` chords went (descriptive only)

Counted from the stored last-checkpoint predictions, all 6 seeds together, as a share of the Billboard dev frames of that chord type. Only frames with a reference label count. There is no receipt, and frame counts differ slightly from the time-weighted recall above.

| True chord | F writes, on the same root | C0 | C1 | A |
|---|---|---|---|---|
| `min7` (8.1% of labelled time) | plain `min` | 57.9% | 53.5% | 66.9% |
| `min7` | `min7` | 11.8% | 16.7% | 5.6% |
| `min` (15.1% of labelled time) | `min` | 56.8% | 55.2% | 62.3% |

AAM's usable labels hold only major, minor and a little N ([section 4](#4-labels)). That fits this shift, but the study does not test the cause.

#### Limits of the result

- Billboard dev has now been used by five studies in this series: F-AUX-v1, F-AUX-v2, F-LEN-v1, F-LEN-v2 and this one. The 110 songs are exposed, so luck with them can repeat. The result says nothing about new songs.
- It does not show whether another ratio, more AAM or more real songs would do better.

#### What the verifier checked

There is no `result-verification.json`; the verifier's record is its handoff note.

- Archive, manifest, pins, AAM input, parity, input check, pairing, draws, exposure, learning rate and checkpoint selection. No protected data is in the ZIP.
- Rescoring from the raw annotations gives the same verdict. Only Billboard Root differs from `verdict.json`, by up to 0.058, and Root is in no rule.
- A CPU replay of the 18 last and 18 selected checkpoints: 5 of 10,589,328 frames differ.

What it could not check is in [section 17](#17-not-verified).

#### Next step

By the locked rules ([section 9](#9-verdicts-in-this-order) and FAAM-D9), there is no ratio sweep, second ZIP, extra seed or rescue by the selected checkpoint. Do not run t06 again.

**Next, fixed in section 6 of the locked note: a short protocol that recalibrates the HMM for the new F and compares it with the frozen F + HMM.** The new F is F-LEN-v1's L8 at seed 20280110, state sha256 `fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094`. **This step is not approved yet; it needs PhatLavar's own approval.** Until then the frozen F + HMM stays the project teacher, and [the conditions for replacing it](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) are all still open. **Update, 31 December 2026:** that protocol now exists and is LOCKED by PhatLavar, with a newer candidate: [T10](T10_TEACHER_REPLACEMENT.md).

## Appendix A: locked protocol v1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-faam-v1.md` (sha256 `3cbc7ffd1d5b9facd1db08331505b020276fd53427bdce85f7b6b90c2f6af4d6`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED, see the end. The AAM download (D2) is not authorized.** Written 2026-12-27 by protocol-designer; revised the same day with the coordinator's measurements. Two limits were tightened in the revision, before the lock: empty chroma 10% to 2% (step 4) and hours left 25 to 30 (step 7). Identity `f-aam-v1`.

Marks: [M] measured in this repo or by the coordinator; [M27] measured or simulated by the coordinator on 2026-12-27, before any AAM training or download; [A] my hand arithmetic; [E] estimate; [C] a choice.

#### 1. Question and anti-claim

**Question.** At the 8,000-update base recipe (L8), does replacing 4 extra real-song windows per update with 4 AAM windows raise Billboard dev Tetrads by at least 1 point? Does it do so without F losing seventh chords, N, or its GuitarSet and SWD scores?

**Anti-claims to rule out.**
- "Any extra training would have helped as much." Control C1 answers this.
- "The gain comes from calling everything plain major or minor." The sevenths limits answer this.
- "The checkpoint was picked to suit AAM." The deciding checkpoint is fixed now, for every arm.

#### 2. What is known

| Fact | Value | Source |
|---|---|---|
| Base recipe | L8, 8,000 updates. L16 gave +0.24 at the selected checkpoint and +0.87 at the last one: no useful gain by its rule. F is not called converged | `docs/teachers/F_LEN_V2.md` section 14 |
| Mixing single-chord clips | HARM: -0.86 against C1, N recall 52.6 to 27.7 | `docs/teachers/F_AUX_V1.md` |
| AAM labels | ADMIT with full maj/min labels; pitch check 1,298/1,368 = 94.88%, on **20 of 3,000 songs** | `docs/baselines/AUX_AUDIT_V1_2.md` |
| Songs 0001-1000 | 42.63 h: maj 22.74, min 19.00, N 0.885, X 0.01, no sevenths | [M] |
| Chord time the MIDI supports | 33.90 of 41.74 h; 18.8% is not supported | [M]; sums checked [A] |
| Left for training after all masks | 34.12 h: maj 18.36, min 15.53, N 0.23 | [M27] |
| AAM training itself | never run here; this is not a closed branch | F-AUX-v1 stage 2, never authorized |

**Literature** (both read through page extraction, not in full):
- arXiv 2508.05878, Table 3: a different model (HT, not our BTC) on NNLS chroma, major/minor only. Billboard MajMin goes from 77.55 ± 7.01 to 80.23 ± 5.23 with 192 AAM songs. The ± is the spread over 6 folds, so the 2.7-point gain is small beside it. Winterreise falls from 74.31 to 72.69 with the same mix. The paper says nothing about sevenths.
- The AAM dataset paper (EURASIP 2023) was **not read**: the site returned errors.

A gain of 1 point or more in full Tetrads is therefore possible, not expected.

#### 3. Stage 1: data, before any training

All on PhatLavar's computer, all automatic. Nobody listens.

**The file** (only if D2 is approved): `0001-1000-audio-mixes.zip`, Zenodo 5794629 v1.1.0, 14,710,551,938 bytes, CC BY 4.0, md5 `55feacbd10405191098f1906174c374b` (read from Zenodo's API record [M27]). It goes to the gitignored `data/raw/aux/aam/archives/`. The ZIP is untrusted: songs are read from it one by one, nothing in it is executed, and Python runs with `-I`. No other file is downloaded.

The code is written and tested on the 20 mixes already on disk **before** the download. A 12-song smoke run then predicts the total time.

| Step | Rule | A song that fails | STOP, no training |
|---|---|---|---|
| 1. File | size and md5 match | - | any mismatch after one repeated download |
| 2. Inventory | exactly one mix for each of the 1,000 annotated songs | - | any song missing, extra or double |
| 3. Same songs as audited | the 6 audited songs in this range (0001, 0080, 0192, 0620, 0758, 0989): lengths within 0.1 s, median chroma similarity to the small-pack mix at least 0.90 [C] | - | any of the 6 fails |
| 4. Bad files | decodes, finite, audio covers the last label within 0.1 s, peak at least 0.01, at most 1% of samples at full scale, at most 2% of labelled frames with empty chroma [C] | excluded | more than 20 songs (2%) |
| 5. Pitch check | v1.2.1 rule and code, unchanged, on all songs left | flagged songs excluded | win share below 80%, or more than 2% flagged |
| 6. Controls | K1 on 100 seeded songs (at least 90% follow the shift), K2 on all (must fail), K3 on GuitarSet train (must pass) | - | any control not valid |
| 7. Enough left | after all masks | - | fewer than 30 labelled hours [C] |
| 8. Level | F-AUX-v1's input check: AAM's median frame peak inside the songs' 1st-99th percentile | - | outside |

A STOP ends the study with "AAM not usable as tested". Limits are not loosened, and no second ZIP is fetched.

**Can steps 3, 4 and 7 stop the study for the wrong reason?** Unlikely [M27]:
- **Step 3, on the 6 songs themselves:** a copy re-encoded as low-quality mp3 scores at least 0.997, shifted by 25-50 ms at least 0.987, at half volume 1.000. A copy shifted by 1 s scores at most 0.838, one moved up a semitone at most 0.138, a different song at most 0.344. A 100 ms shift (0.955 or more) is **not** caught.
- **Step 4:** no chord label in the 1,000 songs falls where the MIDI has no pitched note, so empty chroma should be rare. The clipping limit stays at 1% because light clipping does not spoil chroma; songs above 0.1% are counted and reported.
- **Step 7:** 34.12 h minus at most 40 excluded songs (about 2 h) and 2% empty chroma leaves about 31 h. Below 30 h means a masking error.

**Could step 5 stop the study for the wrong reason?** Unlikely. 167 songs have at least half of their label time unsupported, so this was checked [M27]:
- **Audio, 20 songs:** two of them are 100% and 72% unsupported, and neither was flagged. Unsupported segments win 190 of 217 (87.6%), supported ones 1,108 of 1,151 (96.3%).
- **Forecast from MIDI only, 1,000 songs:** 98.2% win share, 0 songs flagged. It is somewhat optimistic: on the 20 songs it says 98.6%, and the audio gave 94.9%. The audio decides.

**Features.** The same NNLS recipe as F's songs (rollon 1), by F-AUX-v1's local route. The songs' normalization is reused, not refitted.

**Local or Kaggle?** Local. The route exists, the audio stays in one place, and Kaggle would need an extra session. Kaggle would only win if the home connection cannot fetch 14.7 GB.

**What goes to Kaggle.** One PRIVATE ZIP: features (about 160 MB), labels, windows, attribution, and **ten 20-second AAM excerpts**. The excerpts are needed: the parity check recomputes chroma on Kaggle (limit 1e-4), so "features only" is not possible.

##### Labels

| Moment in an AAM song | Label |
|---|---|
| Chord supported by the MIDI (v1.2.2 rule) | its major or minor chord, full 170-class loss |
| Chord not supported (18.8%) | X, ignored; the rest of the song stays |
| N with no pitched instrument sounding (about 0.23 h) | N |
| N while bass or melody sounds (about 0.66 h) | X, ignored |
| Chord label, but the chroma is empty | ignored (v1.0.1 rule) |
| N, and the chroma is empty | N, which is true there |
| After the last label (2.7 s in each small-pack mix) | ignored, like all unlabelled time |

- **"Not supported" does not mean "wrong".** Over all 3,000 songs, 18.4% of label time is unsupported. In 17.3% the third, the note that separates major from minor, is missing or too short. The opposite third never contradicts the label. The pitch check cannot tell major from minor on the same root, so it cannot settle these cases. Ignoring this time is the cautious choice; it costs 7.8 h.
- **Why drop the doubtful N.** A melody or bass line can imply a chord, and real-song annotators might have named it. 10 songs hold 35% of all N, so a few songs would set the lesson.
- **AAM is not a fix for N.** Only about 0.7% of its labelled time is N, against about 5% in Billboard train.
- **Windows** of 108 frames with no labelled frame are dropped before drawing; 13,540 of 15,804 remain [M27]. 16 songs have no labelled frame left and give no window. They still count in the pitch check.

#### 4. Stage 2: training

| Arm | Extra windows per update | Role | Time per run [E] |
|---|---|---|---|
| **C0** | none | base recipe L8; A must beat it to be adopted | 1,050 s |
| **C1** | 4 replayed song windows (1 GuitarSet, 1 SWD, 2 Billboard) | same extra work, no new data | 1,550 s |
| **A** | 4 AAM windows | treatment | 1,550 s |

- **Loss in C1 and A:** 0.8 × songs + 0.2 × extra windows. C0: songs only.
- **Same in every arm:** 128,000 song windows in the same order per seed, the same starting weights, L8's learning-rate steps (cuts at 4,000 and 6,000), a check every 400 updates, no HMM, no early stopping, NNLS24, unchanged architecture.
- **Seeds:** 20300110, 20300120, 20300130, 20300140, 20300150, 20300160. Replay stream +1000, AAM stream +2000. No clash with earlier seeds [A].
- **Amount:** A draws 32,000 AAM windows from 13,540, about 2.4 passes. Billboard gets 8.

**Can an arm be dropped? No.**
- **Not C1.** At the last checkpoint, which decides here, doubling the updates gave +0.87. Extra song exposure alone could therefore look like an AAM effect.
- **Not C0.** Beating C1 is not enough if C1 is itself worse than the base recipe. Dropping C0 would save only about 1.75 GPU-hours.

**Which checkpoint decides: the last one (update 8,000), for all arms.**
- This change was made **after seeing F-LEN-v2**. It applies equally to all three arms, and all seeds are new.
- Reason: the selection score sees only GuitarSet and SWD. Over the 12 finished L8 runs, the last checkpoint was 0.16 points better on Billboard on average [A], so nothing is given up.
- The selected checkpoint is still saved and reported. It must not contradict: A - C1 there must not be negative.
- F-LEN-v1's representative L8 (seed 20280110) is not affected: its selected and last scores are identical.

#### 5. Decision rule

Billboard dev Tetrads, 110 songs, last checkpoint, mean over 6 paired seeds, in points. Exact limits pass.

| Check | Rule | Why |
|---|---|---|
| **E1, primary** | A - C1 at least +1.0 | the data itself helps; same margin as earlier data studies |
| E2 | 95% song interval of A - C1 above 0 | not carried by a few songs |
| E3 | A - C0 at least +1.0 | worth adopting over the base recipe |
| E4 | A - C1 at the selected checkpoint at least 0 | the two checkpoints do not contradict |

There is no "above 0 in every seed" rule: one unlucky seed should not decide. All per-seed values are reported.

**Limits against C0, at the last checkpoint.** The last column is the chance of failing by luck when AAM changes nothing. It is the larger value from two stand-ins, L16 - L8 and L8 - L4 at the last checkpoint ([M27]; GuitarSet, major and false N [A]).

| Metric | May fall by at most | L8 level | Fails by luck |
|---|---|---|---|
| GuitarSet Tetrads | 1.0 | 26.6 | 0.1% |
| SWD Tetrads | 1.0 | 57.1 | 2.2% |
| Major recall | 3.0 | 76.9 | about 0% |
| Minor recall | 3.0 | 55.7 | 1.4% |
| N recall | 3.0 | 57.7 | 3.7% |
| False N (may **rise** by) | 1.0 | 1.3 | about 0% |
| **Sevenths time** | **2.5** | 19.3 | 5.0% |
| **Dominant-7 recall** | **5.0** | 27.7 | 4.5% |
| **min7 recall** (new) | **2.0** | 13.8 | 4.9% |

**At least one limit fails by luck** [M27], from 200,000 joint draws of all nine metrics:

| Stand-in for A - C0 | These limits | Old 1.0 on the sevenths limits | Only sevenths time counts |
|---|---|---|---|
| L16 - L8 | **12%** | 39% | 8% |
| L8 - L4 | 6% | 32% | 6% |
| P - C0 and S - C0 (F-AUX-v2, 2,000 updates) | 2% and about 0% | 7% and 1% | 2% and about 0% |
| Two unrelated L8 runs, the pessimistic case | 26% | 46% | 24% |

- **Why wider sevenths limits.** By the two length studies, the old limit of 1.0 would reject a harmless AAM about one time in three. The new ones are the 5% points of the noisier study, set before any AAM run. They would still catch a real loss of 5 (sevenths time), 10 (dominant 7) or 4 (min7) points about 95% of the time [A].
- **What remains.** By the same studies, a harmless AAM still fails some limit in 6-12% of cases, and in 26% if A and C0 differ like unrelated runs. Counting only sevenths time would gain little.

##### Verdicts, in this order

| Verdict | When | Action |
|---|---|---|
| INVALID | a pin, pairing, parity or finite-value check fails, or runs are missing | no verdict; fix the cause, same protocol |
| AAM HURTS | A - C1 at most -1.0 | close |
| **AAM HELPS** | E1-E4 and all limits hold | A is a **candidate** only |
| NOT ADOPTED: LIMIT | E1-E4 hold, a limit fails | close; name the limit and its luck rate; do not say "harmful" if only sevenths limits failed |
| NOT ADOPTED: CHECKS DISAGREE | E1 holds, but E2, E3 or E4 fails | close; name the check |
| NO USEFUL GAIN | everything else | close; say if the interval still reaches +1.0 |

Two notes are printed when true and never change the verdict. "Extra training, not AAM": C1 - C0 is at least +1.0. "Drift to plain chords": A predicts less seventh time than C0 in all 6 seeds.

**"Close" means:** auxiliary data for F stops and L8 on songs stays the base recipe. There is no ratio sweep, second ZIP, extra seed, or rescue by the selected checkpoint.

##### Power for E1 and E3 together [M27]

It assumes that C1 and C0 are equally good on average and that the two contrasts correlate at 0.5. Earlier paired spreads at the last checkpoint were 0.18 to 0.64.

| True gain | Spread 0.30 | Spread 0.50 | Spread 0.64 |
|---|---|---|---|
| +1.5 | about 100% | 99% | 95% |
| +1.2 | 91% | 74% | 66% |
| +1.0 | 33% | 33% | 33% |
| +0.8 | 1% | 6% | 10% |

The limits lower these chances further. A true gain of +0.8 would nearly always end without adoption, and even +1.0 passes only one time in three. That is intended: a gain that small would not pay for a new data source.

#### 6. What happens next, fixed now

- **If AAM helps:** the candidate is A's update-8,000 weights at seed 20300110, fixed now. The frozen F + HMM stays until three conditions are met: an unexposed check or PhatLavar's explicit choice to skip it, a recalibrated HMM compared with F + HMM, and PhatLavar's decision.
- **If it does not:** F's training data is settled as it is.
- **In both cases the next step is the same:** a short protocol that recalibrates the HMM for the new F and compares it with the frozen F + HMM. This study only decides which F goes in, A's or F-LEN-v1's L8. That step needs its own approval.

#### 7. Cost

| Item | Cost |
|---|---|
| Download | 14.71 GB once; about 40 minutes at 50 Mbit/s [A]; 502 GB free [M] |
| Pitch check on 1,000 songs, 6 workers | about 1.5 h, plus about 10 minutes for controls [E, from 34 s per song in the v1.2 smoke] |
| Features, 6 workers | about 29 minutes [E], from 20 full songs in 35 s [M27]; the ZIP's audio may decode more slowly |
| Local limit | 5 h of computing without the download; if the 12-song smoke predicts more, stop and report |
| GPU | 18 runs, 24,900 s = **6.9 h** [E], plus about 1 h of preparation |
| GPU limits | 45 minutes per run, 9 h in total; stopped runs count |

One Kaggle session of about 8 h should do, if the session limit allows it (not verified). A seed takes about 70 minutes; no new seed starts after 9.5 h of session time. If the session ends, the unfinished seed restarts whole in a second session.

**What PhatLavar does, at most:** approve the download (the coordinator fetches it), upload one PRIVATE ZIP, run one notebook, return one results ZIP.

**Attribution** in the ZIP, notebook and docs: "AAM: Artificial Audio Multitracks Dataset v1.1.0, Fabian Ostermann and Igor Vatolkin, doi 10.5281/zenodo.5794629, CC BY 4.0. Changes: chroma extracted, labels partly masked, short excerpts cut."

**Kept closed:** GuitarSet player 04, Billboard test, `train_hidden`. AAM is only trained on, never scored.

#### 8. Code changes for the implementer

1. **Mix reader** for the ZIP; the pitch check reads only the small-pack mp3 files today (`probe_file`). Scoring code unchanged.
2. **Stage 1 runner** with the table in section 3, resumable per song, one receipt, and the smoke estimate.
3. **AAM cache:** labels at the stride-2 frames, the label rules of section 3, fixed windows, features, 10 parity excerpts, private ZIP. The package and parity code knows only jazznet and guitar. Songs without a labelled frame must not break it.
4. **Runner:** arm A with AAM in all 4 slots; `prepare` must not ask for the clip cache; 8,000 updates with extra windows; seed-wise restart; no new seed after 9.5 h.
5. **Scorer:** decide on the last checkpoint. `confirm.py` and `length_v2.py` read the selected one for the contrasts, song interval and verdict rows. Add min7, the new limits, E4 and this verdict table.
6. **Tests:** C0 reproduces L8's draw hash at an old seed; each verdict row; each label rule; a corrupted ZIP and a swapped song trigger STOP.
7. No folder or path segment named `aux` in tracked files.

**Changed from F-AUX-v1 stage 2:** 8,000 updates instead of 2,000; 6 new seeds instead of 3; the last checkpoint decides; no every-seed rule; new sevenths limits; the N rule; the full pitch check. The `ALL` arm is gone, because the clips were HARM. Kept: the arms' design, the 20% share, masking (its D7) and one ZIP (its D8).

#### 9. What the result cannot show

- Performance on new songs: this is the **fifth** study in this series on the same 110 exposed Billboard songs.
- Whether another ratio, more AAM or more **real** songs would do better.
- That AAM is good or bad for sevenths beyond the limits above: it contains none.
- Anything about the HMM or the student.

#### 10. Decisions for PhatLavar

| ID | Question | Recommendation | Plain reason |
|---|---|---|---|
| **FAAM-D1** | Lock this design? | yes; the checks in section 11 are done | the rules must exist before the first result |
| **FAAM-D2** | **Download** `0001-1000-audio-mixes.zip`, Zenodo 5794629, 14.71 GB, CC BY 4.0? | yes, but only after D1 is locked and the code is tested | without it there is no study; approving D1 does **not** approve this |
| **FAAM-D3** | Check all 1,000 songs first, with fixed stop rules? | yes, locally | only 20 were ever opened; a bad file should not cost GPU hours |
| **FAAM-D4** | Three arms, 6 new seeds? | yes, about 6.9 GPU-hours | C1 shows whether AAM helps, C0 whether it is worth adopting |
| **FAAM-D5** | Which checkpoint decides? | the last one, for all arms | the selection score does not see Billboard; decided after F-LEN-v2 and stated openly |
| **FAAM-D6** | How much gain counts? | +1.0 over C1 **and** over C0 | smaller gains do not pay for a new data source |
| **FAAM-D7** | Sevenths limits? | 2.5 / 5.0 / 2.0 | by the length studies, luck alone would reject AAM in 32-39% of cases with the old 1.0, and in 6-12% now. Counting only sevenths time is possible but gains little (12% to 8%) and could hide a loss in one chord type |
| **FAAM-D8** | Labels? | ignore unsupported chords and N with bass or melody; keep the rest of each song | only teach F what can be heard |
| **FAAM-D9** | If AAM does not pass? | stop auxiliary data for F and go to the HMM comparison | avoids trying ratios until one looks good |

#### 11. Checks done before the lock [M27]

| Check | Result | Effect on the rules |
|---|---|---|
| 1. Publisher's md5 | matches section 3; size and licence too | none |
| 2. Luck rates, single and joint | at least one limit fails in 12% / 6% / 2% / about 0% (paired stand-ins), 26% (unrelated runs) | the paired figures are below my 15% line, so D7 stands |
| 3. Paired Tetrads spreads, last checkpoint | L4 - C0 0.22, L8 - L4 0.64, L16 - L8 0.30, P - C0 0.18, S - C0 0.29, P - S 0.18 | power table in section 5 |
| 4. Data left after all masks (MIDI and annotations only) | 34.12 h; 13,540 of 15,804 windows, 93.5% labelled on average (padding of short last windows not counted); 16 songs with no label left, 23 with under 10% | step 7 raised from 25 to 30 hours, so that it can catch a masking error |
| 5. Step 4 on the 20 small-pack mixes | all pass: peaks 0.992-1.026 (mp3 overshoot), at most 0.00005% of samples at full scale, no labelled chord frame with empty chroma, 44.1 kHz. Audio runs 2.721 s past the last label in all 20 | none; a constant tail is allowed, and the 94.9% win share speaks against a shifted start |
| 6. Feature time | 20 full songs in 35 s with 6 workers | section 7 |
| 7. Pitch check on badly supported songs | a wrong STOP is unlikely (section 3) | none |
| 8. Step 3 on altered copies of the 6 songs | harmless changes score at least 0.987, a different song at most 0.344 | 0.90 stands |
| 9. Silent chord labels, 1,000 songs (MIDI) | none | step 4's empty-chroma limit tightened from 10% to 2% |
| 10. Level check on the 20 small-pack mixes | song medians 3.31 to 4.18 after normalization; allowed -0.53 to 4.96 | none |

#### 12. Assumptions and risks

| ID | Assumption or risk | Basis |
|---|---|---|
| R1 | Drift to plain major/minor is the main risk | 20% of the loss has no sevenths; three limits watch it |
| R2 | F may name fewer N | almost no N in AAM; limits on N recall and false N |
| R3 | The spreads of A - C1 and A - C0 are like earlier studies, 0.18 to 0.64 | taken from length and clip studies, not from AAM |
| R4 | The mixes are lossless | size and length give about 767 kbit/s [A]; format not stated on Zenodo |
| R5 | A synthetic mix may be louder or cleaner than real songs | the level check covers loudness only; on the 20 small-pack mixes it passes |
| R6 | "Supported" is judged from MIDI, not from audio | the pitch check covers the audio, but not major against minor on the same root |
| R7 | The full mixes may be mastered differently from the small-pack mp3s | step 3 was tried only on altered copies of the mp3s |

#### 13. NOT verified

- Nothing was run or downloaded by me. The [M27] results come from the coordinator; I only checked that they add up and fit my hand arithmetic.
- The hours were cross-checked against the masks by a second script. Both scripts are the coordinator's, so this is not an independent check.
- All spreads, luck rates and power values rest on studies without AAM.
- 2,980 of 3,000 mixes have never been opened. Rollon 1 chroma has been run on the 20 small-pack mixes only; Kaggle parity has not been run on AAM.
- AAM's dataset paper; how its mixes were made; the audio format.
- Kaggle session and weekly limits; the speed of the home connection.
- Novelty: no search for AAM combined with BTC and sevenths was made. No novelty is claimed.

Skill used: `experiment-plan`, for its claim, control, gate and run-order checklist only. Its files and external steps were skipped.

---

LOCKED by PhatLavar on 2026-12-27 ("Duyệt, khóa đi"), with FAAM-D1 and FAAM-D3 to FAAM-D9 as recommended. This lock authorizes the code, its tests on the 20 mixes already on disk, commit, tag and push. **FAAM-D2 is not approved:** the download of `0001-1000-audio-mixes.zip` (Zenodo 5794629, 14,710,551,938 bytes) needs PhatLavar's separate yes once the code is tested. Protected data stays closed and the frozen teacher is not replaced. No step may need PhatLavar to listen or check by hand.
