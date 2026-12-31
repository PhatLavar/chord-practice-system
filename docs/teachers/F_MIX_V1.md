# F-MIX-v1: which data goes into teacher F's official training set?

[Tiếng Việt](F_MIX_V1-VIE.md)

**Status (30 December 2026): run on Kaggle and independently verified. Verdict: SONGS + RWC. F's official training set is songs + RWC-Pop, as in arm R; BPSD v3 is not adopted. This is a data recipe; it does not replace the teacher.** See [results](#training-30-december-2026-songs--rwc-bpsd-not-adopted). Protocol LOCKED by PhatLavar on 2026-12-29, copied in full in the [appendix](#appendix-a-locked-protocol).

**Next step (updated 30 December 2026):** [F-POP-v1](F_POP_V1.md), F's last data trial, is locked. Do not run t08 again.

**What stays the same:** the teacher in use is the frozen F + HMM. The training length is still L8's 8,000 updates. GuitarSet player 04, Billboard test and Billboard `train_hidden` stay sealed.

| Item | Path |
|---|---|
| Config | [f-mix-v1.json](../../configs/teachers/f-mix-v1.json) |
| Notebook | [t08_f_mix.ipynb](../../notebooks/teachers/t08_f_mix.ipynb), pinned to tag `exp/f-mix-v1` |
| Code | [f_mix package](../../src/acr/experiments/f_mix/__init__.py): data stage [run.py](../../src/acr/experiments/f_mix/run.py), second label reader [relabel.py](../../src/acr/experiments/f_mix/relabel.py), BPSD's draws [draws.py](../../src/acr/experiments/f_mix/draws.py), scorer [score.py](../../src/acr/experiments/f_mix/score.py). Training uses the [f_aux package](../../src/acr/experiments/f_aux/__init__.py) |
| Commits | `045d3b4` (code, tests, notebook), `21090b4` (data stage and pins). Tag `exp/f-mix-v1` points to `21090b4`. Verdict: `50d6aa9` |
| Receipts | data and setup: [data-stage.json](../../reports/teachers/f-mix-v1/data-stage.json), [setup-verification.json](../../reports/teachers/f-mix-v1/setup-verification.json); training: [verdict.json](../../reports/teachers/f-mix-v1/verdict.json), [parity.json](../../reports/teachers/f-mix-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-mix-v1/returned/input-check.json) |
| Tests | [test_f_mix.py](../../tests/test_f_mix.py), [test_f_mix_data.py](../../tests/test_f_mix_data.py), [test_matrix_f_mix.py](../../tests/test_matrix_f_mix.py) |

**Words used here.**

- A **seventh** is a four-note chord: `7`, `min7` or `maj7`. N means "no chord".
- **Dev** means the 110 Billboard development songs.
- **Sevenths score:** how much of the true seventh time F gets completely right.
- **At equal count:** two arms are compared after one constant has made the other arm say as much seventh time ([how it works](F_RWC_V1.md#how-equal-count-works)).
- A **work** is one Beethoven movement. BPSD has 3 or 4 recordings (**versions**) of each.

Numbers marked * were measured, simulated or computed before the lock and have **no receipt**. "Guess" marks a forecast.

## 1. Question

Should F's official training set be **songs + RWC-Pop + BPSD v3**, **songs + RWC-Pop**, or **songs only**? "Official" means the data recipe. It does not replace the teacher in use.

**What must be ruled out:**

- "BPSD helped, but four more song windows would have done the same." Arm R has four more song windows in the same place.
- "BPSD looks good only because RWC is good." BPSD is judged against R, not against C0.
- "F just says 'seventh' more often." The comparison is at equal count.

## 2. What is known

| Data | State |
|---|---|
| RWC-Pop | helped in [F-RWC-v1](F_RWC_V1.md#training-29-december-2026-rwc-helps-candidate-only): R − C1 +4.31 and R − C0 +4.83 at equal count, on these same 110 songs |
| BPSD v3 | passed its audit ([AUX-AUDIT-v4](../baselines/AUX_AUDIT_V4.md)); never trained on before this study. A pass does not show that it helps F |
| AAM | also passed an audit, and did not help ([F-AAM-v1](F_AAM_V1.md#training-28-december-2026-no-useful-gain)) |

**Related work,** checked by the coordinator on GitHub; no code is copied. [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) pools all its sets and takes one sample per song. [BTC-ISMIR19](https://github.com/jayg996/BTC-ISMIR19) joins three sets in one pool. Neither compares with and without a set, nor handles several versions of one piece.

## 3. The three arms

| Arm | Windows per update | Recipe |
|---|---|---|
| **C0** | 16 song windows | songs only, today's base recipe L8 trained again |
| **R** | 16 songs + 4 RWC + **4 replayed songs** | songs + RWC |
| **RB** | 16 songs + 4 RWC + **4 BPSD** | songs + RWC + BPSD |

- **R and RB differ only in the four bold windows.** Within a seed, the 16 song windows, the 4 RWC windows and the starting weights are the same.
- **The 4 replayed windows in R** are 1 GuitarSet, 1 SWD and 2 Billboard, as in F-RWC-v1's arm C1.
- **Loss:** 16/24 for the 16 songs and 8/24 for the eight extra windows. RWC then carries 16.7% of the loss; in F-RWC-v1 it carried 20%.
- **Six new seeds:** 20320110, 20320120, 20320130, 20320140, 20320150, 20320160; 18 runs in total.
- **Unchanged:** 8,000 updates, L8's learning-rate steps, a check every 400 updates, NNLS24, the architecture, no HMM, no early stopping.
- **There is no arm C1.** Here R − C0 cannot separate RWC from eight extra windows of any kind. That reading rests on F-RWC-v1, where replay alone gave +0.62 at equal count.

## 4. How BPSD is drawn

| Point | Choice |
|---|---|
| Recordings | the 124 admitted ones, all 32 works |
| Draw | first a work, with a chance proportional to its length; then one of its windows, from any version |
| Length | the mean number of windows of the work's kept versions, so 3 versions count like 4 |
| `maj7` | ignored: too few works |
| Copied passages (4.3% of the accepted time) | kept |
| Rests with a chord label | kept; BPSD has no N. Exactly silent frames are ignored |

**Why by work?** Four recordings of one piece must not count as four pieces. **Why by length?** Every passage is then heard 23 to 26 times* per run, all versions together. Equal draws per work would give 16 to 45 times*.

**What RB hears more and less of than R,** hours drawn per run*:

| `7` | `min7` | `maj7` | N | All labels |
|---|---|---|---|---|
| **+27.1%** | −9.2% | −13.1% | −17.3% | +2.7% |

In F-RWC-v1, R heard 6.5%* less `7` than C1. More `7` has not been tested yet; BPSD tests it. But RWC is pop, like dev, and BPSD is solo piano.

## 5. Data stage, seven automatic checks

Done on PhatLavar's computer, before any training. A stop would mean an error in our code or files, not a verdict on the data. **No RWC or BPSD audio is opened or uploaded.**

| Check | Rule |
|---|---|
| 1. Pins | RWC's cache from F-RWC-v1's ZIP, the audit's receipts, BPSD's ZIP and its 124 chroma files match their hashes |
| 2. Recordings | exactly the 124 admitted; `Op049No2-01_FJ62`, `Op057-01_FJ62`, `Op081a-01_FG58` and `Op101-01_FJ62` are absent |
| 3. Counts | RWC 2,297 windows and 233,605 frames; BPSD 5,096 and 535,007, with the audit's hours |
| 4. Labels | BPSD's rebuilt by a second reader: 0 different frames |
| 5. Level | median frame peak inside −0.53 to 4.96, for BPSD as a whole and for each version |
| 6. Overlap | none of the 32 works among the 883 Billboard titles |
| 7. ZIP | the only audio is the ten AAM excerpts |

What the checks found is in [section 18](#18-results).

## 6. Which checkpoint decides

**The last one (update 8,000), for all arms.** The selected checkpoint is used only in check P4.

## 7. Decision rule

Billboard dev, mean of 6 paired seeds, in points. Exact limits pass. **RWC is judged first; BPSD counts only if RWC passes.**

**Step 1: does a recipe beat the base?** For R, and separately for RB, against C0:

| Check | Rule |
|---|---|
| B1 | sevenths score at equal count at least **+2.0** |
| B2 | its 95% song interval above 0 |
| B3 | overall Tetrads at least 0 |
| B4 | the ten limits below |

**Step 2: does BPSD add something?** RB against R, with R moved to RB's count:

| Check | Rule |
|---|---|
| **P1, primary** | sevenths score at equal count at least **+1.0** |
| P2 | its 95% song interval above 0 |
| P3 | overall Tetrads at least 0 |
| P4 | as P1, selected checkpoint, at least 0 |
| P5 | the ten limits below, against R |
| P6 | RB passes B1 to B4 |

**The ten limits,** on F's own answers without any constant. A score may fall by at most:

| GuitarSet Tetrads | SWD Tetrads | `maj` | `min` | Minor chord right | N | `7` | `min7` | Sevenths score, raw | False N (may **rise** by) |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.0 | 3.0 | 5.0 | 3.0 | 3.0 | 5.0 | 2.0 | 2.5 | 1.0 |

- **Why also against R?** RWC raised `min7` recall by 19 points over C0. BPSD could destroy most of that and still pass against C0.
- **By luck alone,** at least one limit fails in 4.0%* of cases against R and in 0.4%* against C0, with F-RWC-v1's spreads.
- **Why not judge `7` alone?** It would miss `min7` turning into `7`, the likeliest harm. `7` at its own equal count is reported and is never a second way to pass.

### Why +1.0 for BPSD, and not +2.0

- The old +2.0 had three reasons. Two are gone here: R already contains the extra replay, and BPSD adds only a credit line, no new restriction.
- The third was song noise. P2 covers it: a gain smaller than half the interval's width fails anyway.
- **It is a small gain:** in overall points about +0.2*. If only `7` improves, it means about +2 points* on `7`.

## 8. Verdicts, first match

| Verdict | When | F's official training set |
|---|---|---|
| INVALID | a pin, pairing, parity or finite-value check fails, or runs are missing | no decision; fix the cause, same protocol |
| **NOTHING ADOPTED** | R fails any of B1 to B4 | **songs only** (L8). RB cannot rescue it, even with good numbers |
| **SONGS + RWC + BPSD** | R passes, and P1 to P6 hold | **songs + RWC + BPSD**, as in arm RB |
| **SONGS + RWC** | R passes, any of P1 to P6 fails | **songs + RWC**, as in arm R |

- **SONGS + RWC names its reason:** "BPSD hurts" (RB − R at most −1.0 at equal count or overall), "no useful gain" (P1 fails), "checks disagree", or "limit" with its luck rate.
- **If a sevenths limit fails because an arm says fewer sevenths,** the report writes "speaks up less", not "harmful".
- **"Few songs"** is noted if P1 falls below +1.0 without the five songs that hold most seventh time.

Always reported, deciding nothing: R − C0 and RB − C0 beside F-RWC-v1's numbers, the scores at 10, 12, 15 and 20% of seventh time, recall per type, same-root mix-ups, how often F says `dim`, `dim7` and `hdim7`, and the training loss on the extra windows.

## 9. Forecasts: guesses, not results

**Made before any run.** The protocol-designer's guess is songs + RWC in about 8 of 10 cases, BPSD added in about 1 of 7, and nothing adopted in about 1 of 20.

**Chance to pass P1, P3 and P4 together*,** for a given true gain of BPSD:

| True gain | F-RWC-v1's spreads | Spreads 1.7 times larger |
|---|---|---|
| 0 | 0% | 0% |
| +1.0 | 49% | 46% |
| +1.5 | 96% | 81% |
| +2.0 | 99% | 92% |

P2 is not in this table and can be the harder check. For BPSD: a quarter more `7`. Against it: its style is far from pop, `min7` and N are drawn less, and AAM failed.

## 10. How the arms came about

1. The first draft had 2 + 2: two more song windows in R against two BPSD windows in RB. The estimate was 34% more `7` for RB.
2. A dry run of the draws gave only +14.9%*. The draft had fixed in advance that less than +20% means a weak test.
3. Both were raised to 4, which gives +27.1%*.

**This choice was made before the lock and rests on label counts only, on no model result.** No model had been trained.

## 11. What happens next, fixed now

- **No outcome leads to another training run.** There is no other ratio, mask, limit or seed, no third dose, and no rescue by the selected checkpoint.
- **BPSD not adopted:** it is closed for F.
- **Nothing adopted:** RWC and BPSD are both closed for the official set. F-RWC-v1's verdict stays on record, and the report says that the two studies disagree.
- **Candidate model:** the adopted arm at seed 20320110, update 8,000. It follows F-RWC-v1's candidate, which is kept as a record.
- **The frozen F + HMM stays** until [the existing conditions](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) are met. They are not scheduled here.

## 12. Cost

| Item | Cost |
|---|---|
| Download | none |
| Data stage | **done**: 21.5 s |
| GPU | 18 runs: **6.76 h used**. Estimate before the run: about 7 h, at worst 8.3 h* |
| GPU limits (fixed) | 45 minutes per run, 9 h in total |
| Kaggle session | about 7.6 h, preparation included (estimate). No new seed starts after 9.5 h of session time |

## 13. Run steps

| Step | Who | What | State |
|---|---|---|---|
| a | coordinator (main session) | run the data stage | done on 29 December 2026: 7 of 7 checks pass |
| b | coordinator | fill the pins, commit, set tag `exp/f-mix-v1`, push | done: `21090b4`, tag on GitHub |
| c | PhatLavar | run t08 on Kaggle | done, 18 of 18 runs; do not run it again |
| d | PhatLavar | return the results ZIP | done; verified on 30 December 2026, `50d6aa9` |

PhatLavar never has to listen or check by hand. The steps below are kept as a record.

**Step c.** The notebook takes its code from GitHub at tag `exp/f-mix-v1`.

1. Upload `runs/exports/f-mix-v1-inputs.zip` (65,032,683 bytes) as a new **PRIVATE** Kaggle dataset.
2. Import [t08_f_mix.ipynb](../../notebooks/teachers/t08_f_mix.ipynb) as a **PRIVATE** notebook. Turn Internet on, select one T4 GPU and attach that dataset.
3. Run every cell from top to bottom, in one go. The notebook prints progress, never a score.

**Step d.** Download `f-mix-v1-results.zip` and put it in `runs/imports/`.

**If a check before training fails:** stop and report the message. One known cause is a new Kaggle image: it may change library versions, and with them the hashes of the song cache. The notebook then stops before training.

**If a run stops, or no new seed starts after 9.5 h:**

1. Run the export cell. It lists the missing runs and ends with an error on purpose. Download the partial ZIP.
2. In a second session, attach that ZIP as well as the input dataset.
3. If a seed is unfinished, write its cause in `RESTART_CAUSE`, for example `{20320120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with all three runs finished are kept; an unfinished seed starts again whole.

After the return, the results are scored on the CPU:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_mix.score --root <returned>/full --output reports/teachers/f-mix-v1/verdict.json
```

## 14. Locked decisions

All six were approved by PhatLavar as recommended.

| ID | Decision |
|---|---|
| **FMIX-D1** | Train once with the three recipes, 6 new seeds each |
| **FMIX-D2** | Use BPSD by piece and length, keep the copied passages, ignore `maj7` |
| **FMIX-D3** | Accept BPSD if it gives at least 1 point more on sevenths than plain extra songs |
| **FMIX-D4** | BPSD must also not damage what RWC gained: the same ten limits against both |
| **FMIX-D5** | The verdict table is final, with no further run |
| **FMIX-D6** | Both new models stay non-commercial, and BPSD is credited |

The lock does not authorize a download, protected data, uploading RWC or BPSD audio, replacing the frozen teacher or any further training.

## 15. Readings of the locked note

The config lists 24 `implementer_readings`. The main ones:

- **Exact limits pass.** B2 and P2 need a lower end above 0. Exactly −1.0 is "BPSD hurts".
- **Overall Tetrads** in B3, P3 and "BPSD hurts" are F's own numbers, without a constant.
- **The eight extra windows form one batch.** Their loss is averaged over all labelled frames, so a source with more labelled frames weighs a little more.
- **No luck rate was measured for RB − C0;** it uses R − C0's.
- **The title check is weak for BPSD,** whose files give only "Beethoven" and an opus number. As a stricter reading, a Billboard title that names Beethoven or a sonata also stops the stage. There is none.
- The replay limit (0.01% of frames) and the song-cache rule are those of [F-RWC-v1](F_RWC_V1.md#15-readings-of-the-locked-note).

## 16. Licences and credit

- **RWC-Pop, CC BY-NC 4.0:** arms R and RB, and every student of them, are **non-commercial**. The mark lies in each of their run folders. This is a project rule, not legal advice.
- **BPSD v3, CC BY 3.0:** credit goes with every RB model, in the ZIP, the notebook and here.
- C0 needs neither.

Credit texts:

- "RWC Music Database: Popular Music (Goto et al. 2002; RWC 2.0, Balke et al. 2026), chord labels by Cho and Bello 2011 from rwc-annotations, CC BY-NC 4.0. Changes: chroma extracted, labels mapped to F's classes."
- "Beethoven Piano Sonata Dataset v3 (Johannes Zeitler, Christof Weiß, Vlora Arifi-Müller, Meinard Müller), Zenodo 25488518, TISMIR article 10.5334/tismir.196, CC BY 3.0. Changes: chroma extracted, labels mapped to F's classes, `maj7` ignored."

## 17. What the result cannot show

- **Anything about new songs.** This is the **seventh** study on the same 110 exposed songs. New seeds protect against training luck only.
- **Anything about classical music or piano in general:** one composer, one instrument, 32 pieces. 124 recordings are not 124 pieces.
- Whether BPSD would help without RWC, in another dose, or drawn differently.
- Why it helped or not: its `7`, its piano sound, its old recordings, or simply fewer pop windows.
- Anything about `maj7`: BPSD brings none, and dev has too little.

### NOT verified

- The numbers marked *: no receipt. The luck and pass rates come from runs without BPSD.
- Any benefit of this training set on songs outside these 110.

After the run, the verifier's open points:

- The GPU training was not repeated.
- The effect together with an HMM.
- The chroma was not made again from audio.

Covered since by the [run and its verification](#training-30-december-2026-songs--rwc-bpsd-not-adopted): the GPU and Kaggle run, t08 from start to end, time and memory with eight extra windows, the scorer on real runs, and an independent rebuild of BPSD's input.

## 18. Results

### Data stage (29 December 2026): all 7 checks pass

Receipt: [data-stage.json](../../reports/teachers/f-mix-v1/data-stage.json), run at `045d3b4`, committed in `21090b4`. This is a check of the data. It is not a result about teacher F.

| Check | Found |
|---|---|
| 1. Pins | 8 audit receipts, 16 RWC files and 124 chroma files match |
| 2. Recordings | 124, all 32 works; the four excluded recordings are absent |
| 3. Counts | BPSD 5,096 windows, 535,007 labelled frames; 1,313 `maj7` frames ignored. With each work counted once: 3.550 h, `7` 0.987 h |
| 4. Labels | 549,448 frames read twice, 0 different |
| 5. Level | median peak 3.257 on all frames, 3.272 on chord frames; versions 3.169 to 3.333 on all frames |
| 6. Overlap | 0 titles shared with 883 Billboard titles |
| 7. ZIP | ten AAM excerpts are the only audio |

**Training input:** `runs/exports/f-mix-v1-inputs.zip`, 65,032,683 bytes, sha256 `9f175e50c8d667cbf4cfe7ba68b402b174531388463ffb2613fcec7a7127bc70`, **PRIVATE**, not in Git. The coordinator opened it separately: RWC's four files equal F-RWC-v1's.

### Checks of the code

- **Full suite before the commit,** run by the main session: 58 modules, 830 tests, 4 skipped, no failure. The six related modules were run again after the pins were filled, with no failure. In a clean copy without local data, the tests that the notebook calls pass (46 run, 16 of them skipped). These runs have no receipt.
- **Older studies are unchanged:** F-RWC-v1's scorer still gives its committed verdict file, and the draws of F-AAM-v1 and F-RWC-v1 equal their saved hashes for one seed each ([setup receipt](../../reports/teachers/f-mix-v1/setup-verification.json)).

### Training (30 December 2026): SONGS + RWC; BPSD not adopted

**Verdict: SONGS + RWC. F's official training set is now songs + RWC-Pop, as in arm R. BPSD is not adopted and is closed for F. Official reason: "no useful gain: +0.88; the song interval still reaches +1".** The frozen F + HMM stays the project teacher. The result-verifier wrote down the same verdict with its own code before the official file existed.

**These are the same 110 exposed songs, used for the seventh time in this series. The result says nothing about new songs.**

**The run.** All 18 runs finished on Kaggle (one Tesla T4) at revision `21090b4`, with no restart.

| Item | Value |
|---|---|
| GPU time | 24,321 s = 6.76 GPU-hours, limit 9 |
| One run | C0 989 to 1,007 s, R 1,498 to 1,561 s, RB 1,496 to 1,555 s; limit 2,700 s |
| Peak GPU memory (allocated), from the run records | C0 447,879,680 bytes, R and RB 426,949,120 bytes |
| Parity on the ten AAM excerpts | pass, largest difference 0 |
| Input check | pass ([returned checks](../../reports/teachers/f-mix-v1/returned/)) |
| Results ZIP | `runs/imports/f-mix-v1-results.zip`, 598,617,259 bytes, sha256 `46550ccdd91736790cbe3798937a3f79ee9a6bb436575e4fffdc9beb75e0cd6b` |
| Receipt | [verdict.json](../../reports/teachers/f-mix-v1/verdict.json), commit `50d6aa9` |

#### Step 1: do the recipes beat songs only? Both do

Mean of 6 seeds, in points:

| Check | R − C0 | RB − C0 | Result |
|---|---|---|---|
| B1, sevenths at equal count, at least +2.0 | **+5.89** | **+7.03** | both pass, in 6 of 6 seeds |
| B2, its 95% song interval above 0 | [3.21, 8.79] | [4.46, 9.87] | both pass |
| B3, overall Tetrads at least 0 | +1.84 | +2.23 | both pass |
| B4, the ten limits | all hold | all hold | both pass |

#### Step 2: does BPSD add something? Not enough is shown

| Check | RB − R | Result |
|---|---|---|
| **P1**, sevenths at equal count, at least +1.0 | **+0.88** | **fail**, by 0.12 |
| P2, its 95% song interval above 0 | [−1.44, 3.26] | **fail** |
| P3, overall Tetrads at least 0 | +0.40 | pass |
| P4, as P1 at the selected checkpoint, at least 0 | +1.27 | pass |
| P5, the ten limits against R | `min7` recall −2.84, limit −2.0 | **fail**; luck rate 0.0%* |
| P6, RB passes B1 to B4 | yes | pass |

- **+0.88 is a fail by the rule fixed beforehand, although it is close.** The decision does not hang on P1 alone: P2 and P5 fail as well.
- "Few songs" applies only when P1 holds. Without the five songs that hold most seventh time, RB − R is +1.11.
- "Speaks up less" does not apply: RB says more seventh time than R.

#### Contrasts per seed

The first four columns are the sevenths score at equal count; the last three are overall Tetrads:

| Seed | R − C0 (B1) | RB − C0 (B1) | RB − R (P1) | RB − R, selected (P4) | Overall, R − C0 | Overall, RB − C0 | Overall, RB − R |
|---|---|---|---|---|---|---|---|
| 20320110 | +5.70 | +6.55 | +0.67 | +0.46 | +1.63 | +2.30 | +0.68 |
| 20320120 | +4.26 | +5.32 | +0.76 | +2.29 | +1.23 | +1.54 | +0.32 |
| 20320130 | +5.31 | +7.53 | +2.04 | +0.58 | +1.79 | +2.17 | +0.38 |
| 20320140 | +7.13 | +6.56 | −0.89 | +0.43 | +2.35 | +2.35 | +0.00 |
| 20320150 | +7.70 | +9.37 | +1.30 | +2.44 | +2.28 | +2.73 | +0.45 |
| 20320160 | +5.26 | +6.87 | +1.43 | +1.43 | +1.75 | +2.31 | +0.56 |
| **Mean** | **+5.89** | **+7.03** | **+0.88** | **+1.27** | **+1.84** | **+2.23** | **+0.40** |
| 95% song interval | [3.21, 8.79] | [4.46, 9.87] | [−1.44, 3.26] | [−1.22, 3.76] | [1.04, 2.67] | [1.38, 3.15] | [−0.08, 0.91] |

#### Limits in all three comparisons

Last checkpoint, in points: the mean, and the worst seed in brackets. The limit is on the mean. Bold marks the one that fails:

| Metric | Limit | R − C0 | RB − C0 | RB − R |
|---|---|---|---|---|
| GuitarSet Tetrads | −1.0 | +0.85 (+0.25) | +0.57 (+0.34) | −0.28 (−0.88) |
| SWD Tetrads | −1.0 | +1.15 (−0.19) | +4.52 (+2.34) | +3.37 (+2.53) |
| `maj` recall | −3.0 | −0.45 (−1.30) | −0.79 (−1.19) | −0.34 (−1.13) |
| `min` recall | −5.0 | −2.84 (−6.16) | −1.28 (−4.18) | +1.56 (−0.22) |
| Minor chord right | −3.0 | +2.64 (−0.04) | +2.58 (−1.29) | −0.05 (−1.25) |
| N recall | −3.0 | +1.03 (−1.10) | −0.05 (−3.63) | −1.08 (−5.08) |
| `7` recall | −5.0 | +4.94 (+1.73) | +12.12 (+9.57) | +7.17 (+5.31) |
| `min7` recall | −2.0 | +22.10 (+17.84) | +19.26 (+17.14) | **−2.84 (−5.40)** |
| Sevenths score, raw | −2.5 | +12.18 (+9.74) | +14.43 (+12.03) | +2.25 (+1.16) |
| False N (upper limit) | +1.0 | +0.09 (+0.46) | −0.09 (+0.49) | −0.19 (+0.30) |

#### Scores

Percent, mean of 6 seeds, last checkpoint unless stated, F's own answers without any constant. Billboard dev unless stated:

| Measure | C0 (songs) | R (songs + RWC) | RB (songs + RWC + BPSD) |
|---|---|---|---|
| **Billboard dev Tetrads (overall)** | 53.82 | 55.66 | 56.06 |
| Billboard dev Tetrads, selected checkpoint | 53.72 | 55.63 | 56.05 |
| **Sevenths score, raw** | 17.61 | 29.79 | 32.04 |
| Seventh time said | 9.88 | 14.34 | 15.19 |
| `min7` recall | 12.48 | 34.57 | 31.73 |
| `7` recall | 25.34 | 30.28 | 37.46 |
| `maj7` recall (too little data to judge) | 0.53 | 7.99 | 6.72 |
| `maj` recall | 77.20 | 76.74 | 76.41 |
| `min` recall | 57.09 | 54.25 | 55.81 |
| Minor chord right | 65.43 | 68.07 | 68.02 |
| N recall | 57.04 | 58.07 | 57.00 |
| False N (lower is better) | 1.17 | 1.27 | 1.08 |
| GuitarSet Tetrads | 26.47 | 27.32 | 27.04 |
| SWD Tetrads | 57.30 | 58.45 | 61.82 |

#### `7` alone, and other seventh amounts: reported only, they decide nothing

`7` alone, in points:

| Comparison | Raw recall | At its own equal count | 95% song interval | Lowest … highest seed |
|---|---|---|---|---|
| R − C0 | +4.94 | +3.67 | [0.81, 6.16] | +1.89 … +5.39 |
| RB − C0 | +12.12 | +6.28 | [1.86, 10.93] | +3.73 … +10.18 |
| RB − R | +7.17 | +1.76 | [−1.01, 4.86] | +0.28 … +3.52 |

The sevenths score with all arms moved to the same share of seventh time:

| Comparison | 10% | 12% | 15% | 20% |
|---|---|---|---|---|
| R − C0 | +4.46 | +5.16 | +6.11 | +7.05 |
| RB − C0 | +5.56 | +6.13 | +7.01 | +7.84 |
| RB − R | +1.10 | +0.97 | +0.91 | +0.79 |

Same-root mix-ups, C0 / R / RB, averages over the 6 seeds of the receipt's figures:

- True `min7` written as `min`: 57.12 / 39.96 / 41.72%. True `min` written as `min7`: 4.96 / 9.22 / 7.95%.
- True `7` written as `maj`: 58.66 / 54.14 / 47.88%. True `maj` written as `7`: 2.46 / 2.44 / 3.13%.

F says `dim`, `dim7` and `hdim7` for about 0.1% of the time or less in every arm.

#### What this means

- **RWC's gain repeats on six new seeds,** on the same 110 songs: R − C0 is +5.89 here and +4.83 in F-RWC-v1. The recipes are not identical: here R also has 4 replayed windows.
- **R − C0 alone cannot separate RWC from eight extra windows of any kind.** That reading rests on F-RWC-v1, where RWC beat extra replay by 4.31.
- **For BPSD the result is "no gain shown", not "BPSD does nothing".** The song interval reaches about 2.35 to each side; the protocol had expected 0.8 to 1.3. So the test was weaker than planned: even a true gain of +1.0 could hardly have passed P2.
- **Some numbers rose with BPSD:** `7` recall by 7.17, SWD by 3.37, overall Tetrads by 0.40 (song interval [−0.08, 0.91]). `min7` recall fell in all 6 seeds. **This does not reopen the decision.**
- **Forecast against outcome:** songs + RWC was the expected case, in about 8 of 10. BPSD added was guessed at about 1 of 7.

#### What is fixed now

- **Official training set for F: songs + RWC-Pop, as in arm R.** Per update: 16 song windows, 4 RWC windows and 4 replayed song windows, for 8,000 updates. This is a data recipe. It does not replace the teacher.
- **BPSD is closed for F.** No other ratio, mask, seed or training follows.
- **Every F trained on this set, and every student of it, is non-commercial** ([licences](#16-licences-and-credit)).

| Candidate | Value |
|---|---|
| Model | arm R, seed 20320110, update 8,000 (`last.pt`), fixed before the run |
| State sha256 | `00b4da46efa88797a2a43e96a5ce6ac91d7d321dfa7962c03621408072777094` |
| Where | in the results ZIP, `full/20320110/R/` |
| Rights | **NON-COMMERCIAL** |

It follows F-RWC-v1's candidate, which stays as a record. **It does not replace the teacher.** The [existing conditions](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) stay and are not scheduled. **Update, 31 December 2026:** they are now tested by [T10](T10_TEACHER_REPLACEMENT.md), which uses this model only if F-POP-v1 is not adopted.

#### What the verifier checked

There is no `result-verification.json`; the verifier's record is its handoff note.

- Integrity, pairing, draws, parity and limits on time: pass for 18 of 18 runs.
- **BPSD's input, rebuilt with its own reader:** 5,096 windows, 0 label differences.
- A replay of the 18 last and 18 selected checkpoints: 2 frames differ.
- Both steps, all limits and the notes, with its own scorer: no difference from `verdict.json`.

What it could not check is in [section 17](#not-verified).

#### Next step

**Open, PhatLavar decides.** Do not run t08 again. **Update, 30 December 2026:** PhatLavar has since locked [F-POP-v1](F_POP_V1.md) as F's last data trial.

## Appendix A: locked protocol

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-fmix-v1.md` (sha256 `877a5554dfe2b2c7a16aaf3f838882eee9306a18fabf3474146d9c596a44a946`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED by PhatLavar on 2026-12-29.** All six decisions FMIX-D1 to FMIX-D6 approved as recommended (lock line in section 16). Written 2026-12-29 by protocol-designer; revised the same day after the coordinator's counts, which changed the arms (section 13). Identity `f-mix-v1`. Everything not stated here is as in F-RWC-v1 (`.claude/handoff/01-protocol-designer-frwc-v1.md`, `docs/teachers/F_RWC_V1.md`).

Marks: [R] receipt or committed doc; [C] measured or simulated by the coordinator, no receipt; [A] my arithmetic; [E] estimate; [Ch] a choice.

**Words used.** A *seventh* is a four-note chord: `7`, `min7`, `maj7`. *Dev* is the 110 Billboard development songs. *Sevenths score*: how much of the true seventh time F gets completely right. *At equal count*: two arms are compared after one constant has made the other arm say as much seventh time. A *work* is one Beethoven movement; BPSD has 3 or 4 recordings (*versions*) of each.

#### 1. Question and anti-claims

**Question.** Should F's official training set be songs + RWC-Pop + BPSD v3, songs + RWC-Pop, or songs only? "Official" means the data recipe. It does not replace the teacher in use (frozen F + HMM).

**Anti-claims to rule out.**
- "BPSD helped, but so would four more song windows." Arm R has four more song windows in the same place.
- "BPSD looks good only because RWC is good." BPSD is judged against R, not against C0.
- "F just says 'seventh' more often." The comparison is at equal count.

#### 2. Decisions for PhatLavar

| ID | Question | Recommendation | Plain reason |
|---|---|---|---|
| **FMIX-D1** | Train once with the three recipes of section 4, 6 new seeds each? | yes | it shows in one go what RWC gives and what BPSD adds; about 7 GPU-hours |
| **FMIX-D2** | Use BPSD by piece and length, keep the copied passages, ignore `maj7`? | yes | four recordings of one piece must not count as four pieces |
| **FMIX-D3** | Accept BPSD if it gives at least 1 point more on four-note chords than plain extra songs? | yes; 2 points is the stricter choice | BPSD costs only a credit line. With 2 points it would almost surely fail |
| **FMIX-D4** | Must BPSD also not damage what RWC gained? | yes, same ten limits against both | otherwise a loss could hide behind RWC's gain |
| **FMIX-D5** | Accept the verdict table in section 7 as final, with no further run? | yes | the result names the training set, whatever it is |
| **FMIX-D6** | Keep both new models non-commercial, and credit BPSD? | yes | RWC's and BPSD's licences ask for it |

**What to expect [E]:** songs + RWC in about 8 of 10 cases, BPSD added in about 1 of 7, nothing adopted in about 1 of 20.

#### 3. Prior evidence

RWC helped in F-RWC-v1: R - C1 +4.31, R - C0 +4.83 at equal count, on these 110 songs [R]. BPSD passed its audit and was never trained on [R]. AAM also passed an audit and did not help [R]. This is not a closed branch.

#### 4. Arms

| Arm | Windows per update | Role |
|---|---|---|
| **C0** | 16 song windows | base recipe L8 |
| **R** | 16 songs + 4 RWC + **4 more songs** | recipe "songs + RWC" |
| **RB** | 16 songs + 4 RWC + **4 BPSD** | recipe "songs + RWC + BPSD" |

- **R and RB differ only in the 4 bold windows.** Within a seed, the 16 song windows, the 4 RWC windows and the starting weights are the same.
- **The 4 song windows in R** are exactly F-RWC-v1's C1 draw: 1 GuitarSet, 1 SWD, 2 Billboard, stream seed + 1000. So R is F-RWC-v1's arm R plus its C1 windows.
- **Loss:** 16/24 for the 16 songs, 8/24 for the eight extra windows, which go through F together in one pass. Every window weighs about the same.
- **Unchanged:** 8,000 updates, learning-rate steps, check every 400 updates, NNLS24, F's normalization, architecture, no key shift, no HMM, no early stopping. The last checkpoint decides.
- **Seeds, all new:** 20320110, 20320120, 20320130, 20320140, 20320150, 20320160. RWC stream + 2000, BPSD stream + 3000. No number of this family occurs in the repo's py, json, md or ipynb files (searched).

**The price of 4 + 4** [C], [A]:

| Share of the loss | F-RWC-v1, arm R | R here | RB here |
|---|---|---|---|
| Songs | 80% | 83.3% | **66.7%** |
| RWC | 20% | **16.7%** | **16.7%** |
| BPSD | - | - | 16.7% |

- RWC to the 16 base songs stays 1 to 4.
- Against R, RB draws less of the other kinds: `min7` -9%, `maj7` -13%, `N` -17% (section 5). The limits against R watch this, except `maj7`, which is only reported.

**No C1.** RWC against plain replay is answered by F-RWC-v1. What we lose: here R - C0 cannot separate RWC from eight extra windows of any kind. That reading rests on F-RWC-v1, where replay alone gave +0.62 at equal count [R].

**C0 stays.** It costs about 1.6 GPU-hours and shows, on new seeds, that the recipe we adopt beats the one we have.

#### 5. How BPSD is used

| Point | Choice | Reason |
|---|---|---|
| Recordings | the 124 admitted ones, all 32 works | audit [R] |
| Drawing | first a work, **with a chance proportional to its length**, then one of its windows from any version | below |
| `maj7` | ignored | audit: too few works |
| Copied passages, 4.3% | **keep** | their sound and labels are right; they only repeat a little music. Masking needs new code and changes the counts for almost nothing |
| Rests with a chord label, no `N` in BPSD | keep | exactly silent frames are already ignored. F may still learn "quiet means chord", so `N` recall is limited against R too |

**Length:** the mean number of windows of the work's kept versions. A work with 3 versions then counts like one with 4.

**Why by length?** Every passage is heard 23 to 26 times per run, all versions together. Equal draws per work would give 16 to 45 times [C]. The top 5 works get 23% of the draws. For comparison, F's 16 songs per update repeat GuitarSet about 43 and SWD about 49 times [R], and RWC is heard about 14 times.

**Is there enough new `7` to see something?** Hours drawn per run, mean of the 6 seeds [C]:

| | `7` | `min7` | `maj7` | `N` | All labels |
|---|---|---|---|---|---|
| 16 songs | 37.95 | 18.2 | 9.1 | 7.93 | 297.3 |
| 4 RWC | 6.44 | 12.0 | 6.23 | 1.62 | 84.0 |
| 4 more songs (R) | 9.52 | 4.57 | 2.30 | 2.00 | 74.3 |
| 4 BPSD (RB) | 24.15 | 1.36 | 0 | 0 | 86.7 |
| **RB against R** | **+27.1%** | -9.2% | -13.1% | -17.3% | +2.7% |
| F-RWC-v1, R against C1 | -6.5% | +32.6% | +34.4% | -3.8% | +2.6% |

- In F-RWC-v1, `min7` recall rose by 14.7 points over C1, while `7` rose by 0.7 [R]. RWC gave F **less** `7` than plain replay did, so more `7` has not been tested yet. BPSD tests it.
- But RWC is pop, like dev. BPSD is solo piano.

#### 6. Data stage, on this PC, before any training

A STOP means an error in our code or files, not a verdict on the data.

| Check | Rule |
|---|---|
| 1. Pins | RWC cache taken from `runs/exports/f-rwc-v1-inputs.zip` (sha256 `d553b06d…`), all its hashes equal. BPSD: the audit's receipts and tables, ZIP pins, and 124 chroma files against `chroma_sha256` in `reports/aux-audit-v4/bpsd/c-files.csv` |
| 2. Recordings | exactly 124 with result "ok" and no move. Absent: `Op049No2-01_FJ62`, `Op057-01_FJ62`, `Op081a-01_FG58`, `Op101-01_FJ62` |
| 3. Counts | RWC 2,297 windows, 233,605 frames [R]. BPSD 5,096 windows, 535,007 frames after ignoring 1,313 `maj7` frames [C]; hours equal the audit's 3.550 and `7` 0.987 [R] |
| 4. Labels | BPSD rebuilt by a second reader that shares no code: 0 different frames |
| 5. Level | median frame peak inside -0.53 to 4.96, for BPSD as a whole and each version. Expected 3.257 and 3.17 to 3.35 [C] |
| 6. Overlap | none of the 32 works among the 883 Billboard titles, titles only |
| 7. ZIP | the only audio is the ten AAM excerpts. **No RWC or BPSD audio** |

Kaggle repeats the parity check on the excerpts (limit 1e-4) and rebuilds the song cache, which must have the earlier hashes. One PRIVATE ZIP, about 80-110 MB [E].

#### 7. Decision rule

Billboard dev, last checkpoint, mean of 6 paired seeds, in points. Exact limits pass. RWC is judged first; BPSD counts only if RWC passes.

**Step 1: does a recipe beat the base?** For R, and separately for RB, against C0:

| Check | Rule |
|---|---|
| B1 | sevenths score at equal count at least +2.0 |
| B2 | its 95% song interval above 0 |
| B3 | overall Tetrads at least 0 |
| B4 | the ten limits below |

**Step 2: does BPSD add something?** RB against R, with R moved to RB's count:

| Check | Rule |
|---|---|
| **P1, primary** | sevenths score at equal count at least **+1.0** |
| P2 | its 95% song interval above 0 |
| P3 | overall Tetrads at least 0 |
| P4 | as P1, selected checkpoint, at least 0 |
| P5 | the ten limits below, against R |
| P6 | RB passes B1 to B4 |

**The ten limits** (F's own answers, no constant), as in F-RWC-v1. May fall by at most: GuitarSet 1.0, SWD 1.0, `maj` 3.0, `min` 5.0, minor chord right 3.0, `N` recall 3.0, `7` 5.0, `min7` 2.0, raw sevenths score 2.5. False `N` may rise by 1.0.

**Why limits against R too?** RWC raised `min7` recall by 19 points over C0. BPSD could destroy most of that and still pass against C0.

**Luck** [C]: with F-RWC-v1's spreads, at least one of the ten limits fails without any real change in 4.0% of cases (R - C1: SWD 2.1, `N` 1.9) or 0.4% (R - C0 and C1 - C0).

##### Why the same measure, not `7` alone

- About 49% of dev's seventh time is `7`, 41% `min7`, 10% `maj7` ([C], section 13, M3).
- A `7` score would miss `min7` turning into `7`, which is the likeliest harm.
- We know the spreads of the sevenths score. A new measure picked after seeing `7` stay flat would look chosen to fit.
- `7` at its own equal count is **reported and never a second way to pass**.

##### Why +1.0 and not +2.0

- The old +2.0 had three reasons. Two are gone here: R already contains the extra replay, and BPSD adds no new restriction, only a credit line.
- The third was song noise. P2 covers it: a gain smaller than half the interval's width fails anyway.
- If only `7` improves, +1.0 means about **+2 points on `7`**, and +2.0 would mean about +4 [A].
- In overall points, +1.0 is only about +0.2 [A]. It is a small gain, and the report must say so.

**Chance to pass P1, P3 and P4 together** [C]. Overall is assumed to rise by a fifth of the gain:

| True gain | F-RWC-v1's spreads | Spreads 1.7 times larger |
|---|---|---|
| 0 | 0% | 0% |
| +1.0 | 49% | 46% |
| +1.5 | 96% | 81% |
| +2.0 | 99% | 92% |

**P2 is not in that table and can be the harder check.** Chance to pass P1 and P2 [A], spread 0.75. Past half-widths: 0.8 (C1 - C0), 1.8 (AAM), 2.7 (RWC). R and RB share 20 of 24 windows, so I expect 0.8 to 1.3 [E].

| True gain | Half-width 0.8 | 1.3 | 1.8 | With a +2.0 limit |
|---|---|---|---|---|
| +0.5 | 5% | under 1% | 0% | 0% |
| +1.0 | 50% | 16% | under 1% | under 1% |
| +1.5 | 95% | 74% | 16% | 5% |
| +2.0 | about 100% | 99% | 74% | 50% |

##### Forecast, in plain numbers

My guess about BPSD's true gain, before any run [E]: no gain or a loss 45%, about +0.5 30%, about +1.0 15%, +1.5 or more 10%. With the tables above, BPSD then passes in **about 10 to 18% of cases, roughly 1 in 7** [A]. This is a guess, not a measurement. For it: a quarter more `7`. Against it: the style is far from pop, `min7` and `N` are drawn less, and AAM failed. R should pass step 1 in about 95% [E].

##### Verdicts, first match

| Verdict | When | F's official training set |
|---|---|---|
| **INVALID** | a pin, pairing, parity or finite-value check fails, or runs are missing | no decision; fix the cause, same protocol |
| **NOTHING ADOPTED** | R fails any of B1 to B4 | **songs only** (L8). RB cannot rescue it, even with good numbers |
| **SONGS + RWC + BPSD** | R passes, and P1 to P6 hold | **songs + RWC + BPSD**, as in arm RB |
| **SONGS + RWC** | R passes, any of P1 to P6 fails | **songs + RWC**, as in arm R |

- **The last verdict names its reason:** "BPSD hurts" (RB - R at most -1.0 at equal count or overall), "no useful gain" (P1 fails; say if the interval still reaches +1.0), "checks disagree", or "limit" with its luck rate.
- **If a sevenths limit fails because an arm says fewer sevenths,** write "speaks up less", not "harmful".
- **"Few songs"** is noted if P1 falls below +1.0 without the five songs that hold most seventh time.

**Always reported, decides nothing:** R - C0 and RB - C0 beside F-RWC-v1's numbers; curves at 10, 12, 15 and 20% of seventh time; recall per type; same-root mix-ups; how often F says `dim`, `dim7` and `hdim7` (10% of BPSD); training loss on the eight extra windows together.

#### 8. What happens next, fixed now

- **No outcome leads to another training run.** No other ratio, mask, limit, seed, or rescue by the selected checkpoint. **No third dose is tried:** 2 + 2 was dropped before any run, 4 + 4 is the only one trained.
- **BPSD not adopted:** closed for F.
- **Nothing adopted:** RWC and BPSD are both closed for the official set. F-RWC-v1's verdict stays on record, and the report says that the two studies disagree.
- **Candidate model:** the adopted arm at seed **20320110**, update 8,000. It follows F-RWC-v1's candidate, which is kept as a record.
- **The frozen F + HMM stays.** The conditions for replacing it are those of F-LEN-v1. They are not scheduled here.

#### 9. Cost

| Item | Cost |
|---|---|
| Download, listening, hand checks | none |
| Data stage | minutes [E] |
| One run | C0 about 980 s [R]; R and RB about 1,500 to 1,640 s [A] |
| GPU, 18 runs | about **7 h** [E]; at worst 8.3 h |
| Limits | 45 minutes per run, 9 h in total, no new seed after 9.5 h of session time |
| Kaggle session | about 7.5 to 8 h, preparation included [E] |

- **How the time was estimated.** Four extra windows cost about 500 s, half as much as the whole C0 run with 16 [R]. So most of it is the price of a second pass, not of the windows. Four more windows in the same pass then add at most about 160 s [A].
- **Worst case:** if time grew in step with the windows, a run would take about 1,990 s and all runs 8.3 h. That is still inside both caps.
- **Memory:** the two passes are computed one after the other, and the larger one stays at 16 windows, as today (`two_stream.py`). No new peak is expected [E].

**PhatLavar does:** upload one PRIVATE ZIP, run one notebook, return one ZIP.

#### 10. Licence

- **RWC-Pop, CC BY-NC 4.0:** R, RB and every student of them are **non-commercial**, marked in each run folder and kept apart from the current F. Credit text as in F-RWC-v1.
- **BPSD v3, CC BY 3.0:** credit with every RB model, in the ZIP, notebook and docs: "Beethoven Piano Sonata Dataset v3, Zenodo 25488518, TISMIR article 10.5334/tismir.196, CC BY 3.0. Changes: chroma extracted, labels mapped to F's classes, `maj7` ignored." The implementer adds the authors' names from the record.
- C0 has neither mark. Project rule, not legal advice.

**Kept closed:** GuitarSet player 04, Billboard test, `train_hidden`. RWC and BPSD are only trained on, never scored.

#### 11. Work for the implementer

1. **Extra data per arm.** `extra_source` allows one source for one arm. Allow a list per arm: R = RWC 4 + replay 4, RB = RWC 4 + BPSD 4, joined into one stream of 8. `optimizer_step` and C1's replay sampler stay as they are.
2. **One new sampler:** draw by work and length, as in `m2_four.py`, rewritten as tested code.
3. **Pairing check:** same songs and same RWC draws in R and RB. Hash each source's draws separately.
4. **Input with two datasets:** `f_aam/inputs.py` holds one source per cache. RWC's arrays must stay equal to the pinned ones.
5. **Second reader for BPSD labels.** Inserted silences come from the audit's sealed records, because audio is not opened.
6. **Scorer:** both steps, limits against C0 and against R (`limit_table` knows only C0), the verdict table.
7. **Old studies bit-identical.** Test: for one old seed each, the draws of F-AAM-v1 and F-RWC-v1 equal their saved hashes, and F-RWC-v1's scorer gives its committed numbers.
8. **Tests:** every verdict row, including "R fails, RB looks good"; draw shares per work; the hours of section 5; a missing recording, a wrong hash and an audio file in the ZIP each stop the stage.
9. Notebook `t08_f_mix.ipynb`, tag `exp/f-mix-v1`. No path segment named `aux` in tracked files.

#### 12. What the result cannot show

- **Anything about new songs.** This is the **seventh** study on the same 110 songs. New seeds protect against training luck only.
- **Classical music or piano in general:** one composer, one instrument, 32 pieces in four old sounds. 124 recordings are not 124 pieces.
- **Whether BPSD would help without RWC,** in another dose, or drawn differently.
- **Why it helped or not:** its `7`, its piano sound, its old recordings, or simply fewer pop windows.
- `maj7`: BPSD brings none, and dev has too little.

**Related work,** checked by the coordinator on GitHub, no code copied, not read by me: [music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) pools all sets, takes one sample per song (the nearest precedent for drawing by piece) and re-weights the loss. [jayg996/BTC-ISMIR19](https://github.com/jayg996/BTC-ISMIR19) joins three sets in one pool. Neither compares with and without a set, nor handles several versions of one piece. No novelty is claimed.

#### 13. Done before the lock [C]

Scripts and outputs: `.claude/handoff/f-mix-v1-prelock/` (not in Git). **No model was trained and no result of RB exists.**

| ID | Result | What it changed |
|---|---|---|
| **M1** | Luck of the ten limits 4.0%, 0.4% and 0.4%; pass chances in section 7 | nothing: under the 10% line fixed before |
| **M2** | Dry run of the draws for the 6 seeds (section 5) | **the arms** |
| **M3** | Share of dev's seventh time: `7` 49.2, `min7` 40.7, `maj7` 10.0%. `7` at its own equal count, mean (spread) [95% song interval], F-RWC-v1: R - C1 **+1.51** (1.02) [-0.55, 3.60]; R - C0 +2.29 (0.55) [-0.27, 4.58]; C1 - C0 +0.81 (0.54) [-0.57, 2.20] | nothing: it changes no limit. It gives the reported `7` number a scale: even RWC's gain on `7` alone is not clear of 0 |

**How the arms came about.**
1. The first draft had 2 + 2: two more song windows in R against two BPSD windows in RB. I had estimated +34% `7` for RB.
2. That estimate was wrong. It left out the `7` in GuitarSet and SWD. The dry run gave only **+14.9%** (49.1 against 56.4 h). The draft had fixed in advance that less than +20% means a weak test.
3. So both were raised to 4, which gives +27.1%.

**This choice rests on label counts only, on no model result.** My first draft also said that RWC gave 6% more `7` than replay. It gave 6.5% less; section 5 is corrected.

#### 14. Assumptions and risks

| ID | Assumption or risk | Basis or cover |
|---|---|---|
| A1 | RB - R spreads like F-RWC-v1's R - C1, up to 1.7 times more | the arms share 20 of 24 windows |
| A2 | Eight windows in one pass cost little more than four | my split of measured times; even the worst case fits the caps |
| A3 | F's length L8 still fits with more data | not tested; a length study is excluded |
| R1 | BPSD teaches `dim7` and `7` too freely for pop | equal count, limits, reported shares |
| R2 | RB hears 17% less `N`, and BPSD labels rests as chords | `N` limits against both arms |
| R3 | RB hears 9% less `min7` and may lose part of RWC's gain | `min7` limit against R |
| R4 | A small real gain is missed | accepted; the report says if the interval reaches +1.0 |
| R5 | R fails a limit by luck and nothing is adopted | about 0.4% [C]; accepted in advance |
| R6 | F learns 32 pieces by heart | about 24 times per passage, less than GuitarSet and SWD; the old sound differs per version |

**Inputs, all seen in their folders, not opened or hashed by me:** `data/processed/aux-audit-v4/bpsd/recordings/`, the BPSD receipts, `runs/exports/f-rwc-v1-inputs.zip`, `runs/exports/f-aam-v1-inputs.zip`. **Blockers:** none.

#### 15. NOT verified

- I ran nothing. [C] numbers have no receipt and no independent repeat. I read the scripts and outputs of M1 and M2; their numbers match this note.
- M3 was filled in by the coordinator after this note was handed back; no independent repeat.
- The forecast, the P2 table and the time per run are guesses, arithmetic or estimates. Memory was not measured.
- All luck and pass rates use spreads of runs without BPSD and assume normal noise from 6 seeds.
- The 4.3% of copied passages and the audio inside the ZIPs.
- BPSD titles: the audit's code compared the 32 works with every Billboard title and stops on a title of a sealed part (`v4_audit.py`); it found none. Check 6 repeats it and records the count.
- Kaggle's session and weekly limits; legal points.
- PhatLavar's agreement, as reported by the coordinator. `git status` (no shell; the session's snapshot was clean).

#### 16. Lock

> LOCKED by PhatLavar on 2026-12-29 ("Duyệt, khóa đi"), with FMIX-D1 to FMIX-D6 as recommended.
>
> **This lock authorizes** the code, tests, commit, tag, push, the data stage on this PC, the PRIVATE input ZIP and the notebook, which PhatLavar runs.
>
> **It does not authorize** any download, protected data (GuitarSet player 04, Billboard test, `train_hidden`), uploading RWC or BPSD audio, replacing the frozen teacher, or any further training. No step may need PhatLavar to listen or check by hand.
