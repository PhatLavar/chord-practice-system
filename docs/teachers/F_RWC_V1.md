# F-RWC-v1: does RWC-Pop help teacher F to hear sevenths?

[Tiếng Việt](F_RWC_V1-VIE.md)

**Status (29 December 2026): run on Kaggle and independently verified. Verdict: RWC HELPS, on the same 110 exposed songs only. Arm R is a candidate, non-commercial; it does not replace the teacher.** See [results](#training-29-december-2026-rwc-helps-candidate-only). Protocol LOCKED by PhatLavar on 2026-12-28, copied in full in the [appendix](#appendix-a-locked-protocol-v1).

**Decided by PhatLavar on 29 December 2026:** RWC-Pop qualified but is not adopted into F's official training set yet. First more new datasets are found and checked; then those that qualify are combined for one training. L8 on songs stays the base recipe ([direction and next step](../baselines/F_AUXILIARY_DATA_PLAN.md#direction-and-survey-update--29-december-2026)). **Update, 30 December 2026:** F's official training set is now songs + RWC-Pop, decided in [F-MIX-v1](F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted); the length of 8,000 updates stays. The candidate below is kept as a record; F-MIX-v1's arm R follows it.

**What stays the same:** the teacher in use is the frozen F + HMM. The base recipe is L8 (8,000 updates on songs). GuitarSet player 04, Billboard test and Billboard `train_hidden` stay sealed. *(Before F-MIX-v1; see the update above.)*

| Item | Path |
|---|---|
| Config | [f-rwc-v1.json](../../configs/teachers/f-rwc-v1.json) |
| Notebook | [t07_f_rwc.ipynb](../../notebooks/teachers/t07_f_rwc.ipynb), pinned to tag `exp/f-rwc-v1` |
| Code | [f_rwc package](../../src/acr/experiments/f_rwc/__init__.py): data stage [run.py](../../src/acr/experiments/f_rwc/run.py), label check [relabel.py](../../src/acr/experiments/f_rwc/relabel.py), equal count [equal_count.py](../../src/acr/experiments/f_rwc/equal_count.py), scorer [score.py](../../src/acr/experiments/f_rwc/score.py). Training uses the [f_aux package](../../src/acr/experiments/f_aux/__init__.py) |
| Commits | `e7bdae6` (code, tests, notebook), `ccb89e0` (data stage and pins). Tag `exp/f-rwc-v1` points to `ccb89e0`. Verdict: `94a7fa6` |
| Receipts | data stage: [data-stage.json](../../reports/teachers/f-rwc-v1/data-stage.json); training: [verdict.json](../../reports/teachers/f-rwc-v1/verdict.json), [parity.json](../../reports/teachers/f-rwc-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-rwc-v1/returned/input-check.json) |
| Tests | [test_f_rwc.py](../../tests/test_f_rwc.py), [test_f_rwc_data.py](../../tests/test_f_rwc_data.py), [test_matrix_f_rwc.py](../../tests/test_matrix_f_rwc.py) |

**Words used here.**

- A **seventh** is a four-note chord: `7`, `min7` or `maj7`. A **triad** is a three-note chord: `maj` or `min`. N means "no chord".
- **Dev** means the 110 Billboard development songs.
- **Sevenths score:** how much of the true seventh time F gets completely right.
- **Seventh time said:** the share of dev time that F calls a seventh, right or wrong.
- **At equal count:** two arms are compared after the other arm has been made to say as much seventh time as R.

Numbers marked * were measured or simulated by the coordinator before the lock and have no receipt.

## 1. Question

At the base recipe L8, does replacing 4 extra real-song windows per update with 4 RWC-Pop windows make F recognize sevenths better on Billboard dev, by at least 2 points at equal count? Does it do so without F getting worse overall?

**What must be ruled out:**

- "F just says 'seventh' more often." The main measure is taken at equal count for this reason.
- "Any extra training would have helped as much." Arm C1 answers this. Replaying songs alone already gave +1.29* at equal count.
- "One seventh type rose and another fell." The limits on `7` and `min7` answer this.
- "The measure was picked to suit RWC." [Section 7](#how-this-rule-came-about) tells how it was picked. No model trained on RWC existed then.

## 2. What is known

| Fact | Value |
|---|---|
| Base recipe | L8: BTC on NNLS24, 8,000 updates ([F-LEN-v2](F_LEN_V2.md#14-results-27-december-2026)) |
| Same design with AAM | NO USEFUL GAIN: A − C1 +0.144, `min7` recall −6.08 against C0 ([F-AAM-v1](F_AAM_V1.md#training-28-december-2026-no-useful-gain)) |
| RWC-Pop | ADMIT, candidate only: 94 songs, 6.103 h ([AUX-AUDIT-v3](../baselines/AUX_AUDIT_V3.md)) |
| Used here | 93 songs: P096, whose label move was doubtful, is left out |
| Sevenths in these 93 songs | 1.764 h = 29.3%: `7` 0.462, `min7` 0.860, `maj7` 0.443 h |
| Sevenths in the Billboard training songs | 4.50 of 19.3 h = 23% ([receipt](../../reports/p0/qualities.csv)) |
| F today (C0 of F-AAM-v1) | sevenths score 19.17; it says "seventh" for 11.3% of dev time, while the labels do so for about 20%* |
| Training F on RWC | not done before this study |

### Related work

Checked by the coordinator, except the last two rows, which the protocol-designer found by search. No code is copied.

| Source | What it says | Limit |
|---|---|---|
| [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) | joins RWC with other sets in one pool, shifts keys, re-weights rare chords | no comparison with and without RWC found |
| [rwc-chord-recognition](https://github.com/SoshanW/rwc-chord-recognition) | RWC-Pop only, 25 classes, 70.7% of frames right | no sevenths, no mixing |
| curriculum-learning-acr (RLuke22) | code not released | nothing to use |
| arXiv 2508.05878 | adding AAM helped one model by about 1 point and not the other | RWC not used |
| arXiv 2502.11840 (ChordFormer) | re-weighting the loss lifts rare chords and costs some overall accuracy | another method |
| [SBCM paper, 2025](https://sol.sbc.org.br/index.php/sbcm/article/download/43948/43711/) | one model tested on Billboard, RWC-Pop and JAAH: good on triads, weaker on extended chords | abstract only |
| arXiv 1808.05335 | trains on a pool that includes RWC-Pop | seen in a search summary only |

No source found measures what adding RWC-Pop does for sevenths. A gain is possible, not expected.

## 3. Stage 1: data, seven automatic checks

The audit already did the hard checks. This stage only packs its result, on PhatLavar's computer. **RWC audio is not opened again and never leaves that computer.** Nobody listens to anything.

| Check | Rule |
|---|---|
| 1. Pins | audit receipts, annotation files and the 93 chroma files match their hashes |
| 2. Songs | exactly 93 songs. P030, P031, P041, P061, P062, P093 and P096 are absent |
| 3. Counts | 2,297 windows, 233,605 labelled frames; hours per chord type equal the audit's table |
| 4. Labels | rebuilt by a second script from the published files: 0 different frames |
| 5. Level | median frame peak inside −0.53 to 4.96, the range of F's songs |
| 6. Overlap | 0 titles shared with the 883 Billboard titles, dev included |
| 7. ZIP | the only audio inside is ten AAM excerpts |

RWC-Pop is already admitted, so a stop here means an error in our code, not a verdict on RWC. What the checks found is in [section 18](#18-results).

**Why AAM excerpts?** Kaggle rebuilds the song features, so it must first show that its tool gives the same numbers as ours (largest difference allowed 1e-4). That needs some audio, and RWC's must stay here. RWC's own chroma was made on PhatLavar's computer with the same pinned tool and is not recomputed on Kaggle.

## 4. Labels

**Every RWC label is kept,** mapped to F's classes as for Billboard. Chords that F has no class for are ignored.

The audit found that a seventh sounds in the MIDI during 33% of plain `min` time. Two ways of masking such doubtful labels were considered and not chosen (FRWC-D2):

- RWC's labels already separate sevenths from triads better than Billboard's do, by the audit's sound meter. That meter is blind for `min7` and `maj7` as a pass/fail test, so this is supporting evidence only.
- F is marked by human labels of the same kind, which are not masked either.
- The MIDI was tested for chord types, not for single segments.

Only this one rule is tried.

## 5. Stage 2: the three arms

| Arm | Extra windows per update | Role | Time per run |
|---|---|---|---|
| **C0** | none | the base recipe L8, trained again | 990–1,059 s in F-AAM-v1 |
| **C1** | 4 replayed song windows (1 GuitarSet, 1 SWD, 2 Billboard) | the same extra work, no new data | 1,520–1,568 s in F-AAM-v1 |
| **R** | 4 RWC-Pop windows | the treatment | about 1,550 s (estimate) |

- **Loss in C1 and R:** 0.8 × songs + 0.2 × extra windows. C0 uses songs only.
- **The same in every arm:** 128,000 song windows in the same order per seed, the same starting weights, L8's learning-rate steps, a check every 400 updates, no HMM, no early stopping.
- **Six new seeds:** 20310110, 20310120, 20310130, 20310140, 20310150, 20310160; 18 runs in total.
- **R draws 32,000 RWC windows,** about 14 passes over them. In the same run F sees GuitarSet about 43 times and SWD about 49 times. F may still learn these 93 songs by heart, so its training loss on RWC is reported.
- F-AAM-v1's C0 and C1 are not reused, because the new rules were written after studying those runs.

## 6. Which checkpoint decides

**The last one (update 8,000), for all three arms,** as in F-AAM-v1. The selected checkpoint is reported and must not contradict (check E5).

## 7. Decision rule

Billboard dev, last checkpoint, mean of 6 paired seeds, in points. Exact limits pass.

| Check | Rule | Why |
|---|---|---|
| **E1, primary** | sevenths score at equal count, R − C1 at least **+2.0** | RWC itself helps F to hear sevenths |
| E2 | 95% song interval of that difference above 0 | not carried by a few songs |
| E3 | sevenths score at equal count, R − C0 at least +2.0 | worth adopting over the base recipe |
| E4 | overall Tetrads as they are, R − C1 at least 0 **and** R − C0 at least 0 | the gain is not paid for by other chords |
| E5 | sevenths score at equal count, selected checkpoint, R − C1 at least 0 | the two checkpoints do not contradict |

### How "equal count" works

1. For each seed, one constant is added to the other arm's 36 outputs for `7`, `min7` and `maj7`, before F picks its answer.
2. The constant is set so that this arm says as much seventh time as R, within 0.01 points. **The search uses predictions only, never the right answers.**
3. The two sevenths scores are compared.

The other arm always moves to R's count; R is never changed. This is a test on PhatLavar's computer, not a change to F, and it needs no GPU. The scores of all arms at 10, 12, 15 and 20% of seventh time are reported and decide nothing.

### How this rule came about

- F-AAM-v1's main measure was overall Tetrads. Sevenths are about a fifth of dev time, so a good gain on them hardly shows there.
- **First proposal:** the raw sevenths score had to rise by 3.0, with no overall loss.
- **A test on old runs, before the lock, broke that proposal.** Adding one constant to C0's seventh outputs, without any training, gives*:

| Seventh time said | Sevenths score | Overall Tetrads | `min` recall | `maj` recall |
|---|---|---|---|---|
| +1 point | +1.42 | +0.01 | −0.81 | −0.29 |
| +2 | +2.85 | 0.00 | −1.64 | −0.59 |
| **+3** | **+4.20** | **−0.02** | −2.45 | −0.90 |
| +4 | +5.55 | −0.05 | −3.26 | −1.23 |

- So F can raise its raw score just by saying "seventh" more often. That is free and says nothing about RWC. **Therefore the comparison is made at equal count.**
- **What this rule knew:** results of earlier studies on the same 110 songs. It knew no result of a model trained on RWC.

### Why +2.0

- Replaying songs alone already gave +1.29* over C0. A new data source must clearly beat that.
- In F-AAM-v1 the song interval of A − C1 at equal count reached about 1.8* to either side. A smaller mean would fail E2 anyway.
- RWC brings a non-commercial label. A tiny gain does not pay for it.
- As a yardstick, training twice as long (L16 against L8) gives +4.29* at equal count. The measure does see a gain that is already known.

## 8. Ten limits and their luck rates

R against C0, last checkpoint, with F's own answers and no constant. "Fails by luck" is the chance of failing when RWC changes nothing.

| Metric | May fall by at most | C0 level (F-AAM-v1) | Fails by luck |
|---|---|---|---|
| GuitarSet Tetrads | 1.0 | 26.6 | 0.1% |
| SWD Tetrads | 1.0 | 57.8 | 2.2% |
| `maj` recall | 3.0 | 76.5 | about 0% |
| N recall | 3.0 | 57.2 | 3.7% |
| False N (may **rise** by) | 1.0 | 1.3 | about 0% |
| dominant-7 recall | 5.0 | 29.2 | 4.5% |
| `min7` recall | 2.0 | 11.6 | 4.9% |
| Sevenths score, raw | 2.5 | 19.2 | 5.0% |
| `min` recall (was 3.0) | 5.0 | 56.0 | about 0%* |
| Minor chord right (new) | 3.0 | 64.7* | about 0%* |

- **"Minor chord right"** means: the true label is `min` or `min7`, and F writes either one on the right root. Saying more sevenths turns some `min` into `min7`; the three main notes stay right. Losing the minor chord altogether is the real harm, so this limit is strict and the one on plain `min` is wider.
- **`maj7` is reported only:** 0.12 h in 27 songs is too little for a rule.
- **At least one limit fails by luck** in 0.7 to 2.4%* of cases with F-AAM-v1's spreads. With the noisier length studies it is at most about 17%, by adding up.
- If R says fewer sevenths than C0, a sevenths limit can fail although F hears no worse. The report must then say "speaks up less", not "harmful".

## 9. Verdicts, in this order

| Verdict | When | Action |
|---|---|---|
| INVALID | a pin, pairing, parity or finite-value check fails, or runs are missing | no verdict; fix the cause, same protocol |
| RWC HURTS | R − C1 at most −1.0 overall, or at most −2.0 on the sevenths score at equal count | close |
| **RWC HELPS** | E1–E5 and all limits hold | R is a **candidate** only |
| NOT ADOPTED: LIMIT | E1–E5 hold, a limit fails | close; name the limit and its luck rate |
| NOT ADOPTED: CHECKS DISAGREE | E1 holds, but E2, E3, E4 or E5 fails | close; name the check |
| NO USEFUL GAIN | everything else | close; say if the interval still reaches +2.0 |

Four notes are printed when true and never change the verdict:

- "More sevenths, not better ones": the raw sevenths score R − C1 is at least +3.0, but E1 fails.
- "Extra training, not RWC": C1 − C0 is at least +2.0 at equal count.
- "Overall gain too": R − C1 and R − C0 are at least +1.0 overall.
- "Few songs": E1 falls below +2.0 without the five songs that hold most seventh time.

## 10. Chances

**Chance to pass E1 and E3 together*.** F-AAM-v1's spreads at equal count were 0.86 to 0.97.

| True gain at equal count | Spread 0.9 | Spread 1.3 |
|---|---|---|
| +1.0 | 0% | 1% |
| +2.0 | 33% | 33% |
| +2.5 | 85% | 73% |
| +3.0 | 99% | 95% |

- E2, E4, E5 and the limits lower these chances. At a true +3 the locked note expects RWC HELPS in roughly 8 of 10 cases (estimate).
- With no true gain, passing by luck is practically impossible.
- **The bar is demanding.** If C1 again beats C0 by about 1.3, R must beat C0 by about 3.3.

## 11. What happens next, fixed now

- **If RWC helps:** the candidate is R's update-8,000 weights at seed 20310110, labelled non-commercial and stored apart from the current F. The frozen F + HMM stays until [the existing conditions](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) are met. They are not scheduled here.
- **If it does not:** RWC is closed for F (FRWC-D6). There is no other ratio, mask, song list, extra seed, limit or count, and no rescue by the selected checkpoint. L8 on songs stays the base recipe.
- **After a failure,** the coordinator's next candidate is JazzSAMBA. Its download and an audit each need their own approval.

**Outcome (29 December 2026):** RWC helps, so the first line applies: R at seed 20310110 is the candidate, and the frozen F + HMM stays ([results](#training-29-december-2026-rwc-helps-candidate-only)).

## 12. Cost

| Item | Cost |
|---|---|
| Download | none |
| Data stage | **done**: 16 s |
| GPU | **done**: 18 runs, 23,566 s = 6.5 h (run records). The same design took 24,646 s = 6.8 h in F-AAM-v1 |
| GPU limits (fixed) | 45 minutes per run, 9 h in total, stopped runs included |
| Kaggle session | about 7 to 8 h, preparation included. No new seed starts after 9.5 h of session time |

## 13. Run steps

| Step | Who | What | State |
|---|---|---|---|
| a | coordinator (main session) | run the data stage | done on 28 December 2026: 7 of 7 checks pass |
| b | coordinator | fill the pins, commit, set tag `exp/f-rwc-v1`, push | done on 28 December 2026: `ccb89e0`, tag on GitHub |
| c | PhatLavar | run t07 on Kaggle | done; do not run it again |
| d | PhatLavar | return the results ZIP | done; scored and verified on 29 December 2026 ([results](#training-29-december-2026-rwc-helps-candidate-only)) |

PhatLavar never has to listen or check by hand.

**Step c (done; kept as a record).** About 7 to 8 hours. The notebook takes its code from GitHub at tag `exp/f-rwc-v1` and stops in its first cell if that tag is not there.

1. Upload `runs/exports/f-rwc-v1-inputs.zip` (34,300,950 bytes) as a new **PRIVATE** Kaggle dataset.
2. Import [t07_f_rwc.ipynb](../../notebooks/teachers/t07_f_rwc.ipynb) as a **PRIVATE** notebook. Turn Internet on, select one T4 GPU and attach that dataset.
3. Run every cell from top to bottom, in one go. The notebook prints progress, never a score.

**Step d (done; kept as a record).** Download `f-rwc-v1-results.zip` and put it in `runs/imports/`.

**If a check before training fails:** stop and report the message. One known cause is a new Kaggle image: the song cache must have the same hashes as in F-AAM-v1, and those hashes also cover library versions.

**If a run stops, or no new seed starts after 9.5 h:**

1. Run the export cell. It lists the missing runs and ends with an error on purpose. Download the partial ZIP.
2. In a second session, attach that ZIP as well as the input dataset.
3. If a seed is unfinished, write its cause in `RESTART_CAUSE`, for example `{20310120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with all three runs finished are kept; an unfinished seed starts again whole.

The results were scored on the CPU:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_rwc.score --root <returned>/full --output reports/teachers/f-rwc-v1/verdict.json
```

## 14. Locked decisions

All seven were approved by PhatLavar as recommended.

| ID | Decision |
|---|---|
| **FRWC-D1** | Three arms, 6 new seeds, 93 songs, 4 RWC windows per update; the last checkpoint decides |
| **FRWC-D2** | Keep every RWC label |
| **FRWC-D3** | Success: at equal count, R gets at least 2 points more of the sevenths right than both other arms |
| **FRWC-D4** | No overall loss, and the ten limits of [section 8](#8-ten-limits-and-their-luck-rates) |
| **FRWC-D5** | Check Kaggle with the ten AAM excerpts, so that no RWC audio is uploaded |
| **FRWC-D6** | If it fails, close RWC for F |
| **FRWC-D7** | Every model trained on RWC, and its students, is non-commercial and stored apart |

## 15. Readings of the locked note

The config lists 21 `implementer_readings` that fix the meaning where the note left room. The main ones:

- **Replay:** with constant 0, the replayed checkpoints must give the saved predictions. At most 0.01% of one checkpoint's dev frames may differ (about 25 of 257,382); more is INVALID. The note only says "a few frames".
- **Song cache:** the cache rebuilt on Kaggle must have F-AAM-v1's three hashes. Otherwise the notebook stops before any training.
- **Equal count:** a remaining difference above 0.01 points makes the study INVALID.
- **Exact values:** +2.0 in E1 and E3, 0 in E4 and E5, and every limit pass. E2 needs a lower end above 0. Exactly −1.0 or −2.0 is RWC HURTS.
- **A failed limit** is reported with every verdict, but it renames only the case in which E1 to E5 hold.
- **E5** finds its own constants at the selected checkpoints.

## 16. Licence

**Every model trained on RWC, and every student of such a model, is non-commercial.** This is a project rule, not legal advice. The mark lies in every R run folder and in the results ZIP.

- **RWC-Pop:** "RWC Music Database: Popular Music (Goto et al. 2002; RWC 2.0, Balke et al. 2026), chord labels by Cho and Bello 2011 from rwc-annotations, CC BY-NC 4.0. Changes: chroma extracted, labels mapped to F's classes."
- **Excerpts:** "AAM: Artificial Audio Multitracks Dataset v1.1.0, Fabian Ostermann and Igor Vatolkin, doi 10.5281/zenodo.5794629, CC BY 4.0. Changes: chroma extracted, labels partly masked, short excerpts cut."

RWC audio is not uploaded. The input ZIP, the Kaggle dataset and the notebook stay private.

## 17. What the result cannot show

- **Performance on new songs.** This is the sixth study in the series on the same 110 exposed songs. RWC was picked because F misses sevenths on them, and the measure was picked after looking at them. A pass means "promising on these songs", no more.
- Anything about jazz, the student or the HMM.
- Whether another ratio, masked labels or more songs would do better.
- That `maj7` improves: dev has too little of it.
- Which part of RWC helped: its sevenths, its production style, or simply more different songs.

### NOT verified

- Any benefit of RWC on songs outside these 110.
- The numbers marked *. The implementer's scorer reproduces the equal-count means and spreads on F-AAM-v1's returned runs ([section 18](#checks-of-the-code)); the others were not repeated.
- All luck rates and chances come from studies without RWC.
- Whether RWC's labels and MIDI were made independently.

After the run, the verifier's open points:

- The GPU training was not repeated.
- The starting weights: their hashes differ between PhatLavar's computer and Kaggle, as they did for F-AAM-v1. The cause is not proven.
- `NON-COMMERCIAL.txt` in the root of the results ZIP is not in the export manifest. Its text matches the config.
- Whether the Kaggle dataset and notebook are private was not checked.
- RWC's chroma was re-made from audio for 4 songs only, in AUX-AUDIT-v3.

## 18. Results

### Data stage (28 December 2026): all 7 checks pass

Receipt: [data-stage.json](../../reports/teachers/f-rwc-v1/data-stage.json), run at `e7bdae6`, committed in `ccb89e0`. This is a check of the data. It is not a result about teacher F.

| Check | Found |
|---|---|
| 1. Pins | 8 audit receipts, 5 annotation pins and 93 chroma files match |
| 2. Songs | 93; the seven excluded songs are absent |
| 3. Counts | 2,297 windows, 233,605 labelled frames, 6.027 h |
| 4. Labels | 243,384 frames read by two label readers, 0 different |
| 5. Level | median peak 3.016 on all frames, 3.039 on chord frames; allowed −0.53 to 4.96 |
| 6. Overlap | 0 titles shared with 883 Billboard titles |
| 7. ZIP | ten AAM excerpts, no RWC audio |

**Training input:** `runs/exports/f-rwc-v1-inputs.zip`, 34,300,950 bytes, sha256 `d553b06d655c61c6c94d1a5a24287373246bbdeceb7a7f81ef9f0c10a07a80fa`, **PRIVATE**. Its pins are in the config.

### Checks of the code

- **Tests:** run by the main session on the content of `e7bdae6`: 53 modules, all pass. `test_aux_audit_v3_run` needs `tests/` on the Python path. There is no receipt for this run.
- **F-AAM-v1 is not affected:** its draws are unchanged.
- **Equal count on F-AAM-v1's returned runs:** the implementer's scorer gives C1 − C0 +1.29, A − C1 −0.25 and A − C0 +0.80, with spreads 0.86, 0.97 and 0.89, as in the locked note's section 11. Two frames differ in the replay. The song intervals differ from the note by up to 0.03, because the random draws are different. **This is a software check, not a result about RWC.**

### Training (29 December 2026): RWC HELPS, candidate only

**Verdict: RWC HELPS. E1 to E5 and all ten limits hold. Arm R is a candidate only: the frozen F + HMM stays the project teacher.** The result-verifier reached the same verdict with its own scorer, without opening `verdict.json`.

**These are the same 110 exposed songs, used for the sixth time in this series. The result is promising on these songs only; it says nothing about new songs.**

All 18 runs finished on Kaggle, each complete: 23,566 s = 6.5 GPU-hours by the run records, against a limit of 9. The file times in the ZIP span about 6.9 h. A C0 run took 953 to 999 s, a C1 run 1,456 to 1,516 s and an R run 1,450 to 1,499 s. Parity on the ten AAM excerpts passed with a largest difference of 0. The input check passed, and the song cache has F-AAM-v1's hashes ([returned checks](../../reports/teachers/f-rwc-v1/returned/)). Results ZIP: `runs/imports/f-rwc-v1-results.zip`, 598,450,688 bytes, sha256 `bb12a41816d67cd8707e777d07a4ee651f630856a79e1305f482a751c8cb3514`. Receipt: [verdict.json](../../reports/teachers/f-rwc-v1/verdict.json), commit `94a7fa6`.

#### Checks

Mean of 6 seeds, in points:

| Check | Value | Result |
|---|---|---|
| **E1**, sevenths at equal count, R − C1 at least +2.0 | **+4.31** | pass, in 6 of 6 seeds |
| E2, 95% song interval of E1 above 0 | [1.75, 7.17] | pass |
| E3, sevenths at equal count, R − C0 at least +2.0 | +4.83 | pass |
| E4, overall Tetrads, R − C1 and R − C0 at least 0 | +1.90 and +1.80 | pass |
| E5, as E1 at the selected checkpoint, at least 0 | +3.38 | pass |

**The four notes of [section 9](#9-verdicts-in-this-order):**

- "Overall gain too" applies: R is at least 1.0 point better overall than both other arms.
- "Extra training, not RWC" does not: C1 − C0 is +0.62 at equal count. Extra replay alone does not explain the gain.
- "Few songs" does not: without the five songs that hold most seventh time, E1 is +5.57.
- "More sevenths, not better ones" does not, because E1 holds.

#### Scores

Percent, mean of 6 seeds, last checkpoint unless stated, F's own answers without any constant. Billboard dev unless stated:

| Measure | C0 (songs only) | C1 (more songs) | R (RWC-Pop) |
|---|---|---|---|
| **Billboard dev Tetrads (overall)** | 53.42 | 53.32 | 55.22 |
| Billboard dev Tetrads, selected checkpoint | 53.72 | 53.56 | 55.07 |
| **Sevenths score, raw** | 16.72 | 19.35 | 26.33 |
| Seventh time said | 9.92 | 11.35 | 13.39 |
| `min7` recall | 11.00 | 15.29 | 30.02 |
| `7` recall | 24.68 | 26.30 | 26.99 |
| `maj7` recall (report only: 0.12 h in 27 songs) | 0.85 | 1.70 | 8.19 |
| `maj` recall | 77.02 | 76.17 | 77.06 |
| `min` recall | 55.76 | 54.92 | 54.89 |
| Minor chord right | 63.26 | 64.71 | 67.72 |
| N recall | 57.59 | 57.12 | 57.90 |
| False N (lower is better) | 1.17 | 1.27 | 1.16 |
| GuitarSet Tetrads | 26.76 | 26.79 | 27.47 |
| SWD Tetrads | 56.40 | 56.24 | 57.07 |

#### Contrasts per seed

The first four columns are the sevenths score at equal count; the last two are overall Tetrads:

| Seed | R − C1 (E1) | R − C0 (E3) | C1 − C0 | R − C1, selected (E5) | Overall, R − C1 | Overall, R − C0 |
|---|---|---|---|---|---|---|
| 20310110 | +4.14 | +5.93 | +1.89 | +3.45 | +2.01 | +2.18 |
| 20310120 | +5.22 | +5.06 | −0.05 | +3.42 | +2.52 | +1.79 |
| 20310130 | +3.96 | +4.64 | +0.78 | +3.76 | +1.96 | +1.97 |
| 20310140 | +4.45 | +3.55 | −0.24 | +3.84 | +1.38 | +1.33 |
| 20310150 | +4.52 | +4.81 | +0.03 | +3.83 | +1.98 | +1.60 |
| 20310160 | +3.57 | +4.98 | +1.32 | +1.97 | +1.54 | +1.97 |
| **Mean** | **+4.31** | **+4.83** | **+0.62** | **+3.38** | **+1.90** | **+1.80** |
| 95% song interval | [1.75, 7.17] | [2.16, 7.74] | [−0.19, 1.43] | [0.74, 6.17] | [1.24, 2.60] | [1.09, 2.56] |

With all arms moved to 10, 12, 15 and 20% of seventh time, R − C1 is +3.08, +3.76, +4.81 and +5.78. This is reported only.

#### Limits: all ten hold

R against C0, last checkpoint, in points:

| Metric | Limit | R − C0, mean | Worst seed | Result |
|---|---|---|---|---|
| GuitarSet Tetrads | −1.0 | +0.72 | +0.18 | holds |
| SWD Tetrads | −1.0 | +0.67 | −0.35 | holds |
| `maj` recall | −3.0 | +0.04 | −0.69 | holds |
| N recall | −3.0 | +0.32 | −3.31 | holds |
| False N (upper limit) | +1.0 | −0.01 | +0.27 | holds |
| `7` recall | −5.0 | +2.30 | −0.86 | holds |
| `min7` recall | −2.0 | +19.02 | +17.55 | holds |
| Sevenths score, raw | −2.5 | +9.62 | +7.45 | holds |
| `min` recall | −5.0 | −0.87 | −2.58 | holds |
| Minor chord right | −3.0 | +4.46 | +3.60 | holds |

#### Where the gain is

- **Mostly `min7`.** Its recall is 11.00 in C0, 15.29 in C1 and 30.02 in R. Against C0 it rises in every seed, by 17.6 to 20.5 points.
- **`7` barely moves:** +0.69 against C1, between −0.25 and +1.64 by seed. The gain of +2.30 against C0 is mostly there in C1 already.
- **`maj7` has too little data** for a conclusion (0.12 h in 27 songs).
- **N recall swings by seed:** −3.31 to +4.03 against C0. The limit is on the mean, +0.32.
- True `min7` written as plain `min` on the same root: 54.9% (C0), 52.8% (C1), 43.0% (R). True `min` written as `min7`: 4.9%, 6.8%, 8.6%. Averages over the 6 seeds of the receipt's figures.

The study does not test which part of RWC helped ([section 17](#17-what-the-result-cannot-show)).

#### The candidate

| Item | Value |
|---|---|
| Model | arm R, seed 20310110, update 8,000 (`last.pt`), fixed before the run |
| State sha256 | `e6b822aa08aaa738379e63b3368f4d931108930a2d04c0ca13ebddecdf6ccf32` |
| Where | in the results ZIP, `full/20310110/R/` |
| Rights | **NON-COMMERCIAL**, and so is every student of it. Kept apart from the current F |

**It does not replace the teacher.** The conditions are those of section 6 of the locked note ([section 11](#11-what-happens-next-fixed-now)). They are not scheduled.

#### What the verifier checked

There is no `result-verification.json`; the verifier's record is its handoff note.

- Integrity, pairing, draws and parity: pass for 18 of 18 runs.
- **The data stage, repeated:** 93 songs, 2,297 windows, 233,605 labelled frames, 0 label differences, no RWC audio.
- A replay of the 18 last and 18 selected checkpoints: 0 frames differ.
- E1 to E5, the limits and the notes, with its own scorer.

What it could not check is in [section 17](#not-verified).

#### Next step

**Decided by PhatLavar on 29 December 2026:** RWC-Pop qualified but is not adopted into F's official training set yet. First more new datasets are found and checked; then those that qualify are combined for one training. L8 on songs stays the base recipe ([direction and next step](../baselines/F_AUXILIARY_DATA_PLAN.md#direction-and-survey-update--29-december-2026)). Do not run t07 again. **Since decided:** [F-MIX-v1](F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted) puts RWC-Pop into the official training set.

## Appendix A: locked protocol v1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-frwc-v1.md` (sha256 `174996f3d409db700cc0dce09d0d9033fd79274b331471de81baa690ca6221a7`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED by PhatLavar on 2026-12-28.** All seven decisions FRWC-D1 to FRWC-D7 approved as recommended (lock line at the end). Written 2026-12-28 by protocol-designer; revised the same day, before the lock, after the coordinator's tests on old runs (section 11), which changed the main measure. Identity `f-rwc-v1`.

Marks: [R] from a receipt or a committed doc; [C] measured or simulated by the coordinator today, no receipt; [A] my hand arithmetic; [E] my estimate; [Ch] a choice.

**Words used.**
- A *seventh* is a four-note chord: `7`, `min7` or `maj7`. A *triad* is a three-note chord: `maj` or `min`. N means "no chord". Dev means the 110 Billboard development songs.
- **Sevenths score:** Tetrads over the time whose true label is a seventh, that is, how much of that time F gets completely right.
- **Seventh time said:** the share of dev time that F calls a seventh, right or wrong.
- **At equal count:** the sevenths scores of two arms, compared after the other arm has been made to say as much seventh time as R.

#### 1. Question and anti-claims

**Question.** At the base recipe L8, does replacing 4 extra real-song windows per update with 4 RWC-Pop windows make F recognize sevenths better on Billboard dev, by at least 2 points at equal count? Does it do so without F getting worse overall?

**Anti-claims to rule out.**
- "F just says 'seventh' more often." The main measure is taken at equal count for this reason.
- "Any extra training would have helped as much." Arm C1 answers this. It is needed: replaying songs alone gave +1.29 at equal count [C].
- "One seventh type rose and another fell." The limits on `7` and `min7` answer this.
- "The measure was picked to suit RWC." Section 5 tells how it was picked. No RWC model existed then.

#### 2. What is known

| Fact | Value | Source |
|---|---|---|
| Base recipe | L8: BTC, NNLS24, 8,000 updates | [R] `docs/teachers/F_LEN_V2.md` |
| Same design with AAM | NO USEFUL GAIN: A - C1 +0.14 overall, min7 recall -6.08 against C0 | [R] `docs/teachers/F_AAM_V1.md` section 18 |
| RWC-Pop | ADMIT, candidate only: 94 songs, 6.103 h, 1.780 h of sevenths | [R] `docs/baselines/AUX_AUDIT_V3.md` |
| Without P096 | 93 songs, 2,297 windows, 233,605 labelled frames, 6.027 h | [C], with the project's code |
| Sevenths in it | 1.764 h = 29.3%: `7` 0.462, `min7` 0.860, `maj7` 0.443 h | [C] |
| Sevenths in Billboard train | 4.50 of 19.3 h = 23%: `7` 2.12, `min7` 1.70, `maj7` 0.68 h | [R] `reports/p0/qualities.csv` |
| F today (C0, last checkpoint) | sevenths score 19.17; it says "seventh" for 11.3% of dev time, the labels for about 20% | [R]; the 20% [C] |
| RWC in F's training | never done here; not a closed branch | F-AAM-v1's exit closed auxiliary data, and PhatLavar reopened the search on 2026-12-28 |

**Related work** (checked by the coordinator, except the last two rows):

| Source | What it says | Limit |
|---|---|---|
| [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) | joins RWC with other sets in one pool, shifts keys, re-weights rare chords | no comparison with and without RWC found |
| [rwc-chord-recognition](https://github.com/SoshanW/rwc-chord-recognition) | RWC-Pop only, 25 classes, 70.7% of frames right | no sevenths, no mixing |
| curriculum-learning-acr (RLuke22) | code not released | nothing to use |
| arXiv 2508.05878 | adding AAM helped one model by about 1 point and not the other | RWC not used |
| arXiv 2502.11840 (ChordFormer) | re-weighting the loss lifts rare chords and costs some overall accuracy | another method |
| [SBCM paper, 2025](https://sol.sbc.org.br/index.php/sbcm/article/download/43948/43711/) (my search) | one model tested on Billboard, RWC-Pop and JAAH: good on triads, weaker on extended chords | abstract only; no numbers seen |
| arXiv 1808.05335 (my search) | trains on a pool that includes RWC-Pop | seen in a search summary only: major/minor results |

No source found measures what adding RWC-Pop does for sevenths. A gain is possible, not expected. No code is copied.

#### 3. Stage 1: data, before any training

The audit already did the hard checks. This stage only packs its result, on PhatLavar's computer, with nobody listening. **RWC audio is not opened again and never leaves this PC.** The chroma exists: `data/processed/rwc-pop-v3/songs/`, sealed by a hash per song in `reports/aux-audit-v3/c-features.csv`.

| Step | Rule | If not |
|---|---|---|
| 1. Pins | audit receipts A to G, annotation files and the 93 chroma files match their hashes | STOP |
| 2. Songs | exactly the 93 songs with result "ok" and no move in every part. P030, P031, P041, P061, P062, P093 and P096 are absent | STOP |
| 3. Counts | 2,297 windows and 233,605 labelled frames; hours per chord type equal the sums of these songs in `d-timing.csv`, up to rounding | STOP |
| 4. Labels | rebuilt by a second script from the published CSVs: 0 different frames | STOP |
| 5. Level | median frame peak of all 93 songs together inside -0.53 to 4.96 (F's songs). Expected: 3.016 on all frames, 3.039 on chord frames [C] | STOP |
| 6. Overlap | the audit's receipt still shows 0 shared titles with 883 Billboard titles, dev included | STOP |
| 7. ZIP | the only audio inside is the ten AAM excerpts, by name and hash | STOP |

The data is already admitted, so a STOP means an error in our code, not a verdict on RWC. Fix the cause and run again. Expected time: minutes [E].

**Features.** F's own recipe (rollon 1, every second frame). The songs' normalization is reused, not refitted.

**What goes to Kaggle.** One PRIVATE ZIP of about 30-40 MB [E]: RWC chroma, labels, windows, attribution, and the **ten 20-second AAM excerpts of F-AAM-v1 with their reference chroma** (CC BY 4.0, already in `runs/exports/f-aam-v1-inputs.zip`).

**Why AAM excerpts.** Kaggle rebuilds the song features, so we must show that its tool gives the same numbers as ours (limit 1e-4). That needs some audio, and RWC's must stay here. The excerpts passed with difference 0 last time [R]. The rebuilt song cache must also match the earlier hashes. RWC's own chroma was made on this PC with the same pinned tool and is not recomputed on Kaggle; that link rests on the audit's receipts.

##### Labels: keep them all

| Option | Labelled hours | Sevenths | Share |
|---|---|---|---|
| **a. Keep every label (recommended)** | 6.027 | 1.764 | 29.3% |
| b. Ignore plain triads on which a seventh sounds | 5.326 | 1.764 | 33.1% |
| c. As b, and ignore sevenths whose seventh does not sound | 5.000 | 1.438 | 28.8% |

All [C]; sums and shares checked [A]. "Sounds" means: at least half of the segment in the MIDI.

**For masking.** 33% of plain `min` time has a sounding minor seventh in the MIDI [R]. F would hear the same notes with two different labels. For AAM, unsupported labels were ignored.

**Why I still recommend a:**
- **RWC's labels already separate sevenths from triads better than Billboard's do.** On F's chroma, with nothing masked, the audit's sound meter gives `min7` 0.875 [0.839, 0.909] in RWC against 0.650 [0.553, 0.740] in Billboard train; `7` 0.846 against 0.786; `maj7` 0.880 against 0.792 [R]. The meter is blind for `min7` and `maj7` as a pass/fail test, so this is supporting evidence only.
- **F is marked by human labels of the same kind.** Billboard's labels are not masked, in training or in dev.
- **The MIDI was tested for chord types, not for single segments.** It is a transcription, and it may not be independent of the labels. With AAM it was different: the MIDI made the music.
- **Even unmasked, the lesson points the right way** [A]: where a minor seventh sounds on a minor chord, about 0.71 h say `min7` and 0.31 h say `min`.
- **Option b is one-sided.** It removes only triads, so it would mainly teach F to say "seventh" more often.

If PhatLavar prefers masking, take c, not b. Only one rule is tried.

#### 4. Stage 2: training

| Arm | Extra windows per update | Role | Time per run |
|---|---|---|---|
| **C0** | none | base recipe L8 | 990-1,059 s [R] |
| **C1** | 4 replayed song windows (1 GuitarSet, 1 SWD, 2 Billboard) | same extra work, no new data | 1,520-1,568 s [R] |
| **R** | 4 RWC windows | treatment | about 1,550 s [E], like AAM's arm |

- **Loss in C1 and R:** 0.8 × songs + 0.2 × extra windows. C0: songs only.
- **Same in every arm:** 128,000 song windows in the same order per seed, the same starting weights, L8's learning-rate steps, a check every 400 updates, no HMM, no early stopping, no change to input, architecture or loss.
- **Seeds, all new:** 20310110, 20310120, 20310130, 20310140, 20310150, 20310160. Replay stream +1000, RWC stream +2000. No such number occurs in the repo's md, json, py or ipynb files (searched).
- **Why not reuse F-AAM-v1's C0 and C1?** It would save about 4 GPU-hours [A], but the new rules were written after studying those very runs.
- **Which checkpoint decides:** the last one (update 8,000), for all arms, as in F-AAM-v1. The selected one is reported and must not contradict (E5).

**Are 4 windows still right? Yes.** R draws 32,000 windows from 2,297, about 14 passes [C].
- F already sees GuitarSet about 43 times and SWD 49 times in the same run. 14 is not extreme.
- With 4 windows, cost and spreads stay comparable with F-AAM-v1, and every window weighs the same as a song window (0.05) [A].
- R adds about 25 h of drawn seventh time. Billboard's normal share is about 36 h, and C1's extra Billboard windows add about 9 h [E]. Fewer windows would weaken the dose that is being tested.
- Risk: F may learn these 93 songs by heart. R's training loss on RWC is reported.

#### 5. Decision rule

Billboard dev, last checkpoint, mean over 6 paired seeds, in points. Exact limits pass.

| Check | Rule | Why |
|---|---|---|
| **E1, primary** | sevenths score at equal count, R - C1 at least **+2.0** | RWC itself helps F to hear sevenths |
| E2 | 95% song interval of that difference above 0 | not carried by a few songs |
| E3 | sevenths score at equal count, R - C0 at least +2.0 | worth adopting over the base recipe |
| E4 | overall Tetrads as they are, R - C1 at least 0 **and** R - C0 at least 0 | the gain is not paid for by other chords |
| E5 | sevenths score at equal count, selected checkpoint, R - C1 at least 0 | the two checkpoints do not contradict |

##### How "equal count" works

1. For each seed, one constant is added to the other arm's 36 outputs for `7`, `min7` and `maj7`, before F picks its answer.
2. The constant is set so that this arm says as much seventh time as R, within 0.01 points [Ch]. **The search uses predictions only, never the right answers.**
3. The two sevenths scores are compared. In the song interval the constants stay fixed.

- **The direction is fixed:** the other arm always moves to R's count. R is never changed.
- **If R says less than the other arm,** the constant is negative. That is allowed, and the rule stays the same.
- **Report only:** the scores of all three arms with each moved to 10, 12, 15 and 20% of seventh time, to show that the verdict does not hang on one point.
- It runs on this PC from the returned checkpoints and needs no GPU. It is a test, not a change to F.

##### How this rule came about

- **F-AAM-v1's main measure was overall Tetrads, +1.0.** Sevenths are about a fifth of dev time, so a good gain on them hardly shows there.
- **First proposal (coordinator):** raw sevenths score at least +3.0, with no overall loss. My draft added an equal-count check of +1.0 beside it.
- **A test on old runs, before any lock, broke the first proposal.** A constant on C0's seventh outputs gives, without any training [C]:

| Seventh time said | Sevenths score | Overall Tetrads | `min` recall | `maj` recall | Minor chord right |
|---|---|---|---|---|---|
| +1 point | +1.42 | +0.01 | -0.81 | -0.29 | about -0.02 |
| +2 | +2.85 | 0.00 | -1.64 | -0.59 | about -0.02 |
| **+3** | **+4.20** | **-0.02** | -2.45 | -0.90 | about -0.02 |
| +4 | +5.55 | -0.05 | -3.26 | -1.23 | about -0.02 |

- So a raw +3.0 at almost no overall cost is **free**. It says nothing about RWC. On C1, +3 points of seventh time gives +4.31, and +0.01 overall [C].
- **Therefore equal count became the main measure.** The raw score no longer decides a win. It would also reject a model that hears better but speaks up less.
- **What this rule knew:** results of earlier studies on the same 110 songs. It knew no result of a model trained on RWC.

##### Why +2.0

- Replaying songs alone already gives +1.29 over C0 [C]. A new data source must clearly beat that.
- In F-AAM-v1 the song interval of A - C1 reached about 1.8 to either side [C]. A mean below that would fail E2 anyway.
- RWC brings a non-commercial label. A tiny gain does not pay for it.
- **In overall points,** +2.0 is about +0.4 if nothing else changes [A].
- **It is a demanding bar.** If C1 again beats C0 by about 1.3, R must beat C0 by about 3.3.
- **No second route:** overall Tetrads +1.0 is reported, but is not a pass. Two ways to win would give luck two chances.

**Why E4 allows no loss.** Per comparison it passes in 1-13% of cases at a true change of -0.3, in 50% at 0 and in 88-99% at +0.3 [C]. A true +0.4 passes both comparisons in about 98% [A]. Overall Tetrads at equal count are also reported.

##### Limits against C0, last checkpoint, scores as they are

These use F's own answers without any constant, because that is how F would be used. The last column is the chance of failing by luck when RWC changes nothing.

| Metric | May fall by at most | C0 level | Fails by luck |
|---|---|---|---|
| GuitarSet Tetrads | 1.0 | 26.6 [R] | 0.1% [R] |
| SWD Tetrads | 1.0 | 57.8 [R] | 2.2% [R] |
| `maj` recall | 3.0 | 76.5 [R] | about 0% [R] |
| N recall | 3.0 | 57.2 [R] | 3.7% [R] |
| False N (may **rise** by) | 1.0 | 1.3 [R] | about 0% [R] |
| `7` recall | 5.0 | 29.2 [R] | 4.5% [R] |
| `min7` recall | 2.0 | 11.6 [R] | 4.9% [R] |
| Sevenths score, raw | 2.5 | 19.2 [R] | 5.0% [R] |
| **`min` recall** (was 3.0) | **5.0** | 56.0 [R] | about 0% [C] |
| **Minor chord right** (new) | **3.0** | 64.7 [C] | about 0% [C] |

- **Joint luck** of `maj`, `min`, N, minor chord, `7` and `min7`: 1.8%, 9.8% or 4.0%, depending on which earlier study stands in [C]. With the other four added one by one, at most about 3%, 17% or 6% [A].
- **`maj7` is reported only:** 0.12 h in 27 songs is too little for a rule.
- **If R says fewer sevenths than C0,** the limits on `7`, `min7` and the raw score can fail although F hears no worse. The model is then not adopted, but the report must say "speaks up less", not "harmful".

**Why `min` changes.** "Minor chord right" means: the true label is `min` or `min7`, and F writes either one on the right root.
- Saying more sevenths moves some `min` to `min7`. In the table above, `min` falls by 2.45 while "minor chord right" does not move. The three main notes stay right.
- Doubling the training cost `min` 4.06 points, while "minor chord right" rose by 2.75 [C]. The old limit of 3.0 would have rejected that.
- Losing the minor chord altogether is the real harm, and that keeps the strict 3.0.
- **Always reported:** `min` written as `min7` and the reverse, the same for `maj` with `7` and `maj7`, on the same root, per arm and seed.

##### Verdicts, in this order

| Verdict | When | Action |
|---|---|---|
| INVALID | a pin, pairing, parity or finite-value check fails, or runs are missing | no verdict; fix the cause, same protocol |
| RWC HURTS | R - C1 at most -1.0 overall, or at most -2.0 on the sevenths score at equal count | close |
| **RWC HELPS** | E1-E5 and all limits hold | R is a **candidate** only |
| NOT ADOPTED: LIMIT | E1-E5 hold, a limit fails | close; name the limit and its luck rate |
| NOT ADOPTED: CHECKS DISAGREE | E1 holds, but E2, E3, E4 or E5 fails | close; name the check |
| NO USEFUL GAIN | everything else | close; say if the interval still reaches +2.0 |

Notes that never change the verdict:
- "More sevenths, not better ones": raw sevenths score R - C1 at least +3.0, but E1 fails.
- "Extra training, not RWC": C1 - C0 at least +2.0, with C0 moved to C1's count.
- "Overall gain too": R - C1 and R - C0 at least +1.0 overall.
- "Few songs": E1 falls below +2.0 without the five songs that hold most seventh time.

##### Chance to pass E1 and E3 together [C]

| True gain at equal count | Spread 0.9 | Spread 1.3 |
|---|---|---|
| +1.0 | 0% | 1% |
| +2.0 | 33% | 33% |
| +2.5 | 85% | 73% |
| +3.0 | 99% | 95% |

- F-AAM-v1's spreads at equal count were 0.86 to 0.97 [C]. If RWC's were 2.0, a true +3 would pass in about 81% of cases [A].
- E2, E4, E5 and the limits lower these chances. At a true +3 I expect RWC HELPS in roughly 8 of 10 cases [E].
- With no true gain, passing by luck is practically impossible (about 0.01% or less for E1 [A]).

#### 6. What happens next, fixed now

- **If RWC helps:** the candidate is R's update-8,000 weights at seed 20310110, fixed now. It is labelled non-commercial and stored apart from the current F. The frozen F + HMM stays. The existing conditions for replacing it still apply and are not scheduled here: a check on unexposed songs or PhatLavar's explicit choice to skip it, a recalibrated HMM compared with F + HMM, and PhatLavar's decision.
- **If it does not:** RWC is closed for F. No other ratio, mask, song list, extra seed, limit or count, and no rescue by the selected checkpoint. L8 on songs stays the base recipe (F-LEN-v1, seed 20280110).
- **After a failure,** the coordinator's next candidate is JazzSAMBA. Its download needs its own approval, and so does an audit. Note: the survey scores BPSD v3 higher (9 against 8); JazzSAMBA comes first because 75% of its counted time is sevenths.

#### 7. Cost

| Item | Cost |
|---|---|
| Download | none |
| Data stage | minutes on this PC [E] |
| GPU | 18 runs; the same design took 24,646 s = **6.8 h** [R] |
| Kaggle session | about 7.2 h, preparation included [R] |
| GPU limits | 45 minutes per run, 9 h in total; stopped runs count; no new seed after 9.5 h of session time |

If the session ends early, the unfinished seed restarts whole in a second session.

**What PhatLavar does:** read this plan, upload one PRIVATE ZIP, run one notebook, return one ZIP. No listening, no checking by hand.

**Attribution and licence**, in the ZIP, notebook, docs and with every R checkpoint: "RWC Music Database: Popular Music (Goto et al. 2002; RWC 2.0, Balke et al. 2026), chord labels by Cho and Bello 2011 from rwc-annotations, CC BY-NC 4.0. Changes: chroma extracted, labels mapped to F's classes." Plus F-AAM-v1's attribution for the excerpts. **Every model trained on RWC, and every student of such a model, is non-commercial.** This is a project rule, not legal advice.

**Kept closed:** GuitarSet player 04, Billboard test, `train_hidden`. RWC is only trained on, never scored.

#### 8. Code changes for the implementer

1. **Data stage:** read the sealed chroma and rebuild labels with the audit's own `every_second` and `rwc.segments`; the seven steps of section 3; one receipt. Reuse the cache, ZIP and pin code of `f_aam/inputs.py`; the excerpts come from the old ZIP, by hash.
2. **Runner:** arm R with its own source and stream. `f_aux/run.py` ties arm A to AAM, so make the extra source a setting. F-AAM-v1's behaviour must not change.
3. **Equal count:** replay both checkpoints of every arm on Billboard dev on CPU, find the constants, score, song interval. First show that constant 0 gives the saved predictions, apart from a few frames (2 in total over 18 last checkpoints [C]). Raw scores come from the saved predictions.
4. **Scorer:** E1-E5, "minor chord right", the confusions, the ten limits, the four curve points, the verdict table and the notes.
5. **Non-commercial mark** in every R run folder and in the results ZIP.
6. **Tests:** every verdict row; C0's and C1's draws at an old seed equal F-AAM-v1's; on F-AAM-v1's returned runs the scorer gives its committed numbers and the results of section 11; equal count on synthetic outputs with a known answer, with a positive and a negative constant, and unchanged when the right answers are shuffled; a missing song, a wrong hash and an RWC audio file in the ZIP each stop the data stage.
7. Notebook `t07_f_rwc.ipynb`, tag `exp/f-rwc-v1`. No folder or path segment named `aux` in tracked files.

#### 9. What the result cannot show

- **Performance on new songs.** This is the **sixth** study in the series on the same 110 songs. RWC was picked because F misses sevenths on them, and the measure was picked after looking at them. A pass means "promising on these songs", no more. Six new seeds protect against training luck, not against this.
- Anything about jazz, the student or the HMM.
- Whether another ratio, masked labels or more songs would do better.
- That `maj7` improves: dev has too little of it.
- Which part of RWC helped: its sevenths, its production style, or simply more different songs.

**A finding from the tests before the lock:** how often F says "seventh" can be tuned freely with one constant, at almost no overall cost on these songs (table in section 5). It also means that raw seventh scores of earlier studies mix hearing with speaking up. This note proposes no study on it.

#### 10. Decisions for PhatLavar

| ID | Question | Recommendation | Plain reason |
|---|---|---|---|
| **FRWC-D1** | Use this design: 3 arms, 6 new seeds, 93 songs, 4 RWC windows per update, last checkpoint decides? | yes | the same test as for AAM, so the results can be compared |
| **FRWC-D2** | Keep all RWC labels, or ignore doubtful ones? | keep all | they fit the sound at least as well as Billboard's, and F is marked by labels of the same kind |
| **FRWC-D3** | What counts as success? | with all arms naming equally many four-note chords, R gets at least 2 points more of them right than both other arms | F can raise its score just by saying "four-note chord" more often. That is free and needs no new data, so we compare at the same number |
| **FRWC-D4** | What must not get worse? | overall score: no loss. Ten safety limits; plain `min` may fall by 5 instead of 3, with a new strict limit on "minor chord right" | naming the fourth note turns some `min` into `min7`, which is a small error; losing the minor chord is a real one |
| **FRWC-D5** | Check Kaggle with the ten AAM excerpts, so that no RWC audio is uploaded? | yes | same check as last time; RWC audio stays on your PC |
| **FRWC-D6** | If it fails, close RWC for F? | yes, no second try with other settings | avoids trying until something looks good |
| **FRWC-D7** | Mark every RWC-trained model, and its students, as non-commercial and store them apart? | yes | the licence asks for it, and the current F stays clean |

#### 11. Done before the lock [C]

All on returned runs of earlier studies or on RWC's own files. No model trained on RWC exists. The coordinator's scorer gives F-AAM-v1's committed numbers within 6e-11.

| Item | Result | Effect |
|---|---|---|
| 1. Equal count on F-AAM-v1, mean (paired spread) [95% song interval] | C1 against C0 **+1.29** (0.86) [0.42, 2.24]; A against C1 -0.25 (0.97) [-2.18, 1.50]; A against C0 +0.80 (0.89) [-0.79, 2.28]. Overall at equal count: +0.18, +0.31, +0.42 | new main measure, limit +2.0 |
| 2. Free shift on C0 and C1 | table in section 5; the constants are only 0.10 to 0.38. `min7` +1.56 / +3.19 / +4.78 / +6.39, `7` +1.57 / +3.08 / +4.47 / +5.85 | the raw score no longer decides a win |
| 3. "Minor chord right" | C0 64.70, C1 64.71, A 67.75. Spreads: C1 - C0 0.96, L16 - L8 2.22, L8 - L4 1.67. Luck at 3.0 about 0%; `min` at 5.0 about 0% | both limits stand |
| 4. Joint luck of six limits | 1.8% (C1 - C0), 9.8% (L16 - L8), 4.0% (L8 - L4) | section 5 |
| 5. Spread of the raw sevenths score | L16 - L8 3.75, L8 - L4 2.09, C1 - C0 1.90; at the selected checkpoint, C1 - C0 is +0.37 with spread 3.25. Its change follows the change in seventh time said: correlation 0.86, 0.99, 0.72 | another reason not to decide on it |
| 6. Counts with the project's code | 93 songs, all OK without a move, 2,297 windows, 233,605 frames | pinned in section 3 |
| 7. Level of the 93 songs together | 3.016 and 3.039; allowed -0.53 to 4.96 | none |

**Yardstick, added by the coordinator:** L16 against L8 (F-LEN-v2, twice the training) at equal count: **+4.29** (1.45), above 0 in all 6 seeds (1.90 to 6.35); overall +0.85 (0.34). So the new measure does see a gain that is already known, and +2.0 is about half of it. Information only; it does not move the limit.

**All ten limits drawn jointly** with F-AAM-v1's spreads: at least one fails by luck in 2.4% (C1 - C0), 0.7% (A - C0) or 2.1% (A - C1). With the noisier length studies only six limits were drawn jointly.

**How the equal-count numbers were made:** counts matched within 0.001 points; constants fixed while songs are resampled. Scripts and outputs: `.claude/handoff/f-rwc-v1-prelock/` (not in Git).

#### 12. Assumptions and risks

| ID | Assumption or risk | Basis |
|---|---|---|
| A1 | The spread of R - C1 at equal count is like F-AAM-v1's, about 0.9 | other data; the table also shows 1.3 |
| A2 | 14 passes over 93 songs do not harm F | GuitarSet and SWD are repeated more often |
| A3 | One constant for all seventh outputs is a fair way to equal the count | it is the simplest shift; the curves at four counts check it |
| R1 | F hears sevenths better but says them less often, and fails a raw limit | accepted: F is used as it is; the report says so |
| R2 | Plain `min` labels on a sounding seventh weaken the `min7` lesson | accepted with D2; not tried again with masks |
| R3 | `min7` and `maj7` in RWC were confirmed by the MIDI alone | audit, section 5 |
| R4 | One production, 80 of 100 songs Japanese: the style may not carry over | the limits show harm, not the cause |
| R5 | F may learn RWC's songs by heart | no key shifting is used; training loss reported |
| R6 | Few songs carry the sevenths: the top 5 hold 22%, the top 10 hold 37% [C] | E2 and the "Few songs" note |

**Inputs, all local:** RWC chroma for all 100 songs, labels, audit receipts, `runs/exports/f-aam-v1-inputs.zip`. I saw the files in their folders; I did not open or hash them. **Blockers:** none.

#### 13. NOT verified

- I ran nothing. All [C] numbers come from the coordinator without a receipt. I checked sums, shares, the conversion from frames to hours, and that the luck and power values fit the spreads.
- **E5's spread has not been measured at equal count.** The raw score spreads by 3.25 there, so E5 may fail by luck more often than the other checks.
- The joint luck of all ten limits with the spreads of the length studies.
- All luck and power values come from studies without RWC. The spread at equual count rests on 6 seeds of one study.
- Whether RWC's labels and MIDI are independent, and how often Billboard's plain triads carry a sounding seventh.
- Exact seventh hours in the drawn windows (section 4): estimates from averages.
- The papers and repositories in section 2 were not read in full by me. No novelty is claimed.
- Kaggle session and weekly limits. The CPU time of the equal-count scoring.
- PhatLavar's agreement to the fixed points, as reported by the coordinator. `git status` (no shell; the session's snapshot was clean).

No skill was used; F-AAM-v1's note served as the template.

#### 14. Lock

LOCKED by PhatLavar on 2026-12-28 ("Duyệt, khóa đi"), with FRWC-D1 to FRWC-D7 as recommended. This lock authorizes the code, tests, commit, tag, push, the data stage on this PC, the PRIVATE input ZIP and the notebook, which PhatLavar runs. It does not authorize a dataset download, protected data (GuitarSet player 04, Billboard test, `train_hidden`), uploading RWC audio, or replacing the frozen teacher. No step may need PhatLavar to listen or check by hand.
