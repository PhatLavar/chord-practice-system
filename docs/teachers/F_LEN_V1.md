# F-LEN-v1: how long must teacher F train on the existing songs?

[Tiếng Việt](F_LEN_V1-VIE.md)

**Status (26 December 2026): run on Kaggle and independently verified. Verdict: LONGER HELPS, STILL IMPROVING. Base recipe for later data comparisons: L8 (8,000 updates), "not shown to have converged". The frozen F + HMM teacher does not change.** See [results](#12-results-26-december-2026). Protocol LOCKED by PhatLavar on 2026-12-26, copied in full in the [appendix](#appendix-a-locked-protocol-v1). It was written after seeing the F-AUX results, so it is not blind. **Update, 30 December 2026:** F's official training set is now songs + RWC-Pop, decided in [F-MIX-v1](F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted); the length of 8,000 updates stays.

| Item | Path |
|---|---|
| Config | [f-len-v1.json](../../configs/teachers/f-len-v1.json) |
| Notebook | [t04_f_len.ipynb](../../notebooks/teachers/t04_f_len.ipynb), pinned to tag `exp/f-len-v1` (`ce12cf3`) |
| Code | [f_aux package](../../src/acr/experiments/f_aux/__init__.py), scorer [length.py](../../src/acr/experiments/f_aux/length.py) |
| Verdict | [verdict.json](../../reports/teachers/f-len-v1/verdict.json); from Kaggle: [song-check.json](../../reports/teachers/f-len-v1/returned/song-check.json) |
| Receipt | [setup-verification.json](../../reports/teachers/f-len-v1/setup-verification.json) |
| Tests | [test_f_len.py](../../tests/test_f_len.py), [test_matrix_f_len.py](../../tests/test_matrix_f_len.py) |

## 1. Question and scope

With the same songs, does a longer single training run improve F by a useful amount, and at which length does the gain flatten?

The answer fixes the base recipe for later data comparisons (AAM), so that undertraining is not mistaken for a data effect. Songs, input, architecture and chord vocabulary are unchanged. There are no clips and no pretraining.

## 2. Why now: the F-AUX-v2 curves

[F-AUX-v2](F_AUX_V2.md#11-results-25-december-2026) ended with the verdict SCHEDULE, whose next step is a longer schedule on songs. Its training curves, mean of 6 seeds (score = GuitarSet/SWD dev Tetrads mean, in points):

| Update | Learning rate | C0 score | C0 train loss | S score | S train loss |
|---|---|---|---|---|---|
| 1,000 | full | 34.8 | 2.130 | 36.7 | 1.951 |
| 1,500 | half | 36.4 | 1.991 | 37.9 | 1.849 |
| 1,700 | quarter | 37.2 | 1.943 | 38.7 | 1.805 |
| 1,900 | quarter | 37.3 | 1.927 | 38.4 | 1.792 |
| 2,000 | quarter | 36.7 | 1.949 | 38.0 | 1.817 |

- The curves flatten from about update 1,700, but the learning rate is already at a quarter by then. The plateau does not prove convergence.
- S, with 500 more updates and a restart, is higher on Billboard dev at the selected checkpoint (+1.00) and at the last one (+1.08). The locked note concludes that C0 is probably undertrained.

## 3. The three lengths

Each arm is one continuous run without a restart. The learning-rate schedule stretches with the length.

| Arm | Updates | Learning rate 1e-4 | 5e-5 | 2.5e-5 | Checks |
|---|---|---|---|---|---|
| **C0** (today's recipe) | 2,000 | 1–1,000 | 1,001–1,500 | 1,501–2,000 | 20, every 100 |
| **L4** | 4,000 | 1–2,000 | 2,001–3,000 | 3,001–4,000 | 20, every 200 |
| **L8** | 8,000 | 1–4,000 | 4,001–6,000 | 6,001–8,000 | 20, every 400 |

- Every arm has exactly 20 chances to be selected, under the same rule.
- Arms of a seed share the initial weights and draws: the first 2,000 batches of L4 and L8 are C0's, and L8's first 4,000 are L4's.
- "Length" means updates **and** the stretched schedule. The study cannot separate them.
- **FLEN-D2:** arm S is left out. The restart in arm S is not separated from its extra updates; this study does not answer that.

**Six new seeds:** 20280110, 20280120, 20280130, 20280140, 20280150, 20280160; 18 runs in total. C0 is retrained on them, and no earlier seed is pooled.

## 4. Data used and data kept sealed

Unchanged from [F-AUX-v2](F_AUX_V2.md#3-data-and-no-chord-labels), without the clips. The claim is on Billboard dev (110 songs). Checkpoints are selected on GuitarSet player 05 and SWD dev.

**FLEN-D7: nothing protected is opened.** Billboard `train_hidden`, Billboard test and GuitarSet player 04 stay sealed.

## 5. How the result is decided

Primary measure: Billboard dev Tetrads (share of time with the full chord right), selected checkpoint, F's direct output without the HMM, mean of 6 paired seeds. The order is fixed; the best score is never simply picked.

**Step 1, the only primary contrast: L4 − C0.** All must hold:

| Check | Rule |
|---|---|
| E1 | L4 − C0 at least +1.0, and above 0 in all 6 seeds |
| E2 | 95% song interval of L4 − C0 above 0 |
| E3 | at the **last** checkpoint, L4 − C0 at least +0.5 |
| Guards | the table below, L4 against C0 |

**Step 2, only if step 1 passes: L8 − L4.** L8 replaces L4 only if it gains at least +0.5 and passes the same guards against C0.

| Guard, against C0 | Limit in points |
|---|---|
| GuitarSet Tetrads, SWD Tetrads | each at most 1.0 lower |
| `maj` recall, `min` recall | each at most 3.0 lower |
| dominant-7 recall, Tetrads over 7/maj7/min7 time | each at most 1.0 lower |
| N ("no chord") recall, at the selected and at the last checkpoint | each at most 3.0 lower |
| false N (chord time called N) | at most 1.0 higher |

| Verdict, in this order | When | Base recipe for AAM comparisons |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict |
| HARM | L4 − C0 at most −1.0, or an L4 guard fails | C0 |
| **LONGER HELPS, FLAT** | step 1 passes, L8 − L4 below +0.5 | **L4** |
| **LONGER HELPS, STILL IMPROVING** | step 1 passes, L8 − L4 at least +0.5, L8 guards hold | **L8**, stated as "not shown to have converged" |
| LONGER HELPS, L8 UNSAFE | step 1 passes, L8 − L4 at least +0.5, an L8 guard fails | L4 |
| LATE GAIN | step 1 fails, but L8 against C0 meets E1–E3 and the guards | C0; a lead only, put to PhatLavar |
| NO USEFUL GAIN | everything else | C0; report the interval, and do not call F converged if it still reaches +1.0 |

"Flat" means only that doubling 4,000 added less than 0.5 on these songs.

**Overfitting flag, per length (report only):** raised if the last checkpoint is at least 1.0 point below the selected one on Billboard dev Tetrads, mean of 6 seeds, while training loss is still falling.

After results: no extra seeds, lengths, learning-rate schedules or margins, and no rescue by the last checkpoint. A run beyond 8,000 needs a new protocol.

## 6. What a pass can and cannot support

- **Can:** a longer run, with its stretched schedule, improves F by a useful amount on these 110 songs.
- **Cannot:** performance on new songs. Billboard dev is exposed and has now produced three leads, including this one.
- **Also not shown:** whether the updates or the learning-rate schedule caused a gain, why S helped, the best length between those tested, or anything about AAM, the HMM or the student.

The locked note names its greatest risk: a gain near +1.0, where the verdict is a coin toss. C0 would then stay the base although F may be mildly undertrained.

## 7. After the verdict: AAM and the frozen teacher

**AAM.** The table in section 5 names the base recipe. An AAM comparison still needs its own protocol, with a fresh control at that length. The AAM download is not authorized.

**The frozen F + HMM teacher does not change with a pass.** Replacing it needs all of these:

1. A check on unexposed songs, or PhatLavar's explicit choice to skip it.
2. A recalibrated HMM, compared with F + HMM.
3. PhatLavar's decision.

The model would be seed 20280110 of the chosen length, fixed now (FLEN-D8).

## 8. Cost and stopping

- **Cost:** one GPU session. About 3.4 GPU-hours for 18 runs, plus about 1 hour of preparation (estimates). Per run: C0 about 500 s, L4 about 640 s, L8 about 920 s; the last two are estimates.
- **Hard caps:** 45 minutes per run and 5 GPU-hours in total, stopped runs included.
- **Stop** on a hash mismatch, a failed song check, non-finite loss, broken pairing or a reached cap.
- Runs go seed by seed (C0, L4, L8). If a run stops, **the unfinished seed restarts whole**, so its three arms share one GPU. A partial matrix gives no verdict.

## 9. Steps for PhatLavar

**Done on 26 December 2026; do not run t04 again.** Kept as a record.

1. Import [t04_f_len.ipynb](../../notebooks/teachers/t04_f_len.ipynb) into Kaggle.
2. Turn Internet on and select one GPU T4. **Attach nothing** and upload nothing. If older F-AUX datasets or results are attached, they are ignored.
3. Run every cell from top to bottom. The notebook prints progress, never a score.
4. Download `f-len-v1-results.zip` and put it in `runs/imports/`.

**If a check before training fails:** stop and report the message.

**If a run stops:**

1. Run the export cell. It reports the missing runs and ends with an error on purpose. Download the partial ZIP and report the message.
2. To continue in a new session, attach that ZIP and select the same GPU type; another type is refused.
3. Write the cause for the whole seed in `RESTART_CAUSE`, for example `{20280120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with all three runs finished are kept. The unfinished seed starts again from C0, and its earlier time still counts toward the 5 GPU-hours.

After the return, the results are scored once, only when all 18 runs exist. An independent verifier rescores them before any interpretation:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.length --root <returned>/full --output reports/teachers/f-len-v1/verdict.json
```

## 10. Readings of the locked note

The implementer reports no deviations. Where the note left room, the config's `implementer_readings` fix the meaning before any result:

- Shared draws are checked by hash at update 2,000 (all arms) and 4,000 (L4 and L8), before the first update and again by the scorer.
- All 18 runs must share the same config, source, library versions, song cache and GPU type, also across sessions.
- A difference exactly at a guard limit passes. L4 − C0 = −1.0 is HARM, and L8 − L4 = +0.5 counts as still improving.
- HARM comes first: a harmful L4 ends the decision even if L8 looks good.
- LATE GAIN applies E1, E2, E3 and the guards to L8 − C0 with the same limits as for L4.
- "The interval" in NO USEFUL GAIN is the 95% song interval of L4 − C0.
- "Training loss is still falling" means that the loss at the last check is lower than at the selected check, mean of 6 seeds.
- **Scores at update 800:** the note asks for the three arms' scores there. Only the GuitarSet/SWD selection score is saved at that update; Billboard Tetrads are not available.
- The 20 clip probes are replaced by a refit of F's stored normalization on the training songs (tolerance 1e-6). Whether the song cache equals F-AUX-v2's is reported, not gated.

## 11. Checks before the run

- **Implementer, before the commit:** full suite 527 run, 0 failed, 2 skipped (the tag did not exist yet); `verify_structure` exit 0.
- **Regression:** at seed 20270110 the new C0 path reproduces F-AUX-v2's recorded draw hash, and L4 and L8 give the same hash at update 2,000.
- **Smoke:** the notebook's input, smoke and export cells ran on synthetic data on CPU, 18 runs plus the scorer. The run cell was executed with a stand-in for training, including a whole-seed restart.
- **Local song check:** pass. The local Windows song cache does not have the same hash as F-AUX-v2's Kaggle cache; this is a report, not a gate.
- **Main session, on `ce12cf3`** (reported by the main session; no receipt):
  - Clean clone at the tag: `test_f_len` 26 run.
  - Main checkout: `test_f_len` 26, `test_matrix_f_len` 5, `test_notebook_setup` 7, `test_f_aux_v2` 18.
  - No failure and no skip in any of them; `verify_structure` exit 0.
  - `confirm.py` was refactored for reuse, so its scorer was rerun on the 18 returned F-AUX-v2 runs. The output equals the committed [F-AUX-v2 verdict.json](../../reports/teachers/f-aux-v2/verdict.json) in every field.

### NOT verified

This list dates from before the run. The current one is in [section 12](#not-verified-after-the-run).

- The GPU runs, their time and memory; the run times, spread and scores of L4 and L8.
- Whether Kaggle rebuilds the same song cache again.
- Whether GPU runs of one seed stay close through their shared prefix.
- The scorer on real runs of this study.
- Kaggle session limits, remaining GPU quota, and whether partial results survive a stopped session.
- Whether the search for earlier longer runs was complete: some long lines of `BASELINE_AND_CORPUS_PLAN.md` were cut.

## 12. Results (26 December 2026)

**Verdict: LONGER HELPS, STILL IMPROVING. The base recipe for later data comparisons is L8 (8,000 updates), stated as "not shown to have converged". The frozen F + HMM teacher does not change.** The result-verifier confirmed the verdict.

All 18 runs finished on Kaggle with no stopped run: longest 965 s, total 12,642 s. The song check passed, and the song cache has the same hash as F-AUX-v2's for all three song sets. Results ZIP: `runs/imports/f-len-v1-results.zip`, 597,951,949 bytes, sha256 `fbe1b25649fcc84d6e7a4b593cb5481880f43ff1f34b7ffdd0d80cf842818c3b`. Verdict commit: `d4a6882`.

### Scores

Percent, mean of 6 seeds, selected checkpoints unless stated:

| Measure | C0 (2,000) | L4 (4,000) | L8 (8,000) |
|---|---|---|---|
| **Billboard dev Tetrads** | 49.62 | 51.87 | 53.48 |
| Billboard dev Tetrads, last checkpoint | 49.85 | 52.04 | 53.83 |
| GuitarSet Tetrads | 24.96 | 25.79 | 26.52 |
| SWD Tetrads | 49.95 | 54.80 | 58.41 |
| Billboard `maj` recall | 77.30 | 77.67 | 77.05 |
| Billboard `min` recall | 50.62 | 55.92 | 57.56 |
| Billboard dominant-7 recall | 4.78 | 15.26 | 26.75 |
| Tetrads over 7/maj7/min7 time | 2.42 | 8.58 | 17.01 |
| Billboard N recall | 50.08 | 52.66 | 53.59 |
| Billboard N recall, last checkpoint | 50.72 | 55.24 | 57.94 |
| False N (chord time called N) | 0.83 | 0.83 | 0.93 |

### Contrasts per seed

Billboard dev Tetrads, points:

| Seed | L4 − C0 | L8 − L4 | L8 − C0 |
|---|---|---|---|
| 20280110 | +2.148 | +2.668 | +4.815 |
| 20280120 | +1.661 | +1.189 | +2.850 |
| 20280130 | +2.022 | +1.663 | +3.685 |
| 20280140 | +2.920 | +0.732 | +3.652 |
| 20280150 | +2.203 | +1.469 | +3.672 |
| 20280160 | +2.591 | +1.945 | +4.535 |
| **Mean** | **+2.257** | **+1.611** | **+3.868** |

### Gates

| Rule | Value | Result |
|---|---|---|
| E1, L4 − C0 at least +1.0, all seeds above 0 | +2.257, all above 0 | pass |
| E2, 95% song interval of L4 − C0 above 0 | [1.660, 2.908] | pass |
| E3, L4 − C0 at the last checkpoint at least +0.5 | +2.187 | pass |
| **Step 1** | all checks and all L4 guards | **pass** |
| **Step 2**, L8 − L4 at least +0.5 | +1.611 | **reached**, all L8 guards hold |

| Guard, against C0 (points) | Limit | L4 | L8 | Result |
|---|---|---|---|---|
| GuitarSet Tetrads | −1.0 | +0.83 | +1.56 | pass |
| SWD Tetrads | −1.0 | +4.85 | +8.46 | pass |
| `maj` recall | −3.0 | +0.37 | −0.25 | pass |
| `min` recall | −3.0 | +5.30 | +6.93 | pass |
| dominant-7 recall | −1.0 | +10.48 | +21.98 | pass |
| Tetrads over 7/maj7/min7 time | −1.0 | +6.16 | +14.59 | pass |
| N recall, selected | −3.0 | +2.58 | +3.51 | pass |
| N recall, last checkpoint | −3.0 | +4.52 | +7.23 | pass |
| false N (upper limit) | +1.0 | +0.003 | +0.098 | pass |

### How firm the verdict is

- It holds without any one seed.
- By the verifier's count, it takes removing 23 favourable songs to bring L4 − C0 below +1.0, and 15 to bring L8 − L4 below +0.5. The result is not "thin": without the most influential song, 0533, the gains are +2.125 and +1.450.
- The overfitting flag is not raised in any arm.
- At update 800 the three arms of a seed differ by at most 0.04 points in the selection score, although their weights are not identical.

### Recall per chord type

Billboard dev, percent, mean of 6 seeds:

| Chord type | Reference seconds | C0 | L4 | L8 |
|---|---|---|---|---|
| `maj` | 11,929.9 | 77.30 | 77.67 | 77.05 |
| `min` | 3,191.2 | 50.62 | 55.92 | 57.56 |
| `7` | 2,084.6 | 4.78 | 15.26 | 26.75 |
| `min7` | 1,724.1 | 0.17 | 2.62 | 9.34 |
| `maj7` | 425.2 | 0.00 | 0.04 | 0.38 |
| `hdim7` | 13.5 | 0.23 | 1.37 | 8.43 |

- `min7` rises to 9.34. `maj7` stays at 0.38. The other eight types (dim, aug, sus2, sus4, maj6, min6, minmaj7, dim7) are 0 in every run.
- Half-diminished 7 (`hdim7`) shows 8.43%, but on only 13.5 s of reference, so it supports no claim.

### Weak spot: N recall varies between seeds

Difference from C0, points:

| Seed | L4, selected | L4, last | L8, selected | L8, last |
|---|---|---|---|---|
| 20280110 | −5.74 | −0.34 | +6.38 | +3.69 |
| 20280120 | +2.70 | +6.32 | +7.75 | +10.95 |
| 20280130 | +2.89 | +7.69 | +0.40 | +4.45 |
| 20280140 | +7.12 | +5.98 | +2.07 | +4.97 |
| 20280150 | +5.42 | +0.38 | −4.39 | +8.61 |
| 20280160 | +3.11 | +7.09 | +8.83 | +10.68 |
| **Mean** | **+2.58** | **+4.52** | **+3.51** | **+7.23** |

Two single seeds are more than 3 points below C0 at the selected checkpoint: L4 at 20280110 and L8 at 20280150. Neither is at the last checkpoint. The guards use the means, so they hold.

### L8's selection curve

GuitarSet/SWD dev Tetrads mean, mean of 6 seeds, in points:

| Update | 2,000 | 3,200 | 4,000 | 4,400 | 4,800 | 5,200 | 6,000 | 6,800 | 7,600 | 8,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Learning rate | 1e-4 | 1e-4 | 1e-4 | 5e-5 | 5e-5 | 5e-5 | 5e-5 | 2.5e-5 | 2.5e-5 | 2.5e-5 |
| Score | 38.0 | 39.9 | 40.2 | 41.2 | **42.1** | 41.6 | 41.6 | 41.8 | 42.0 | 41.8 |

The score rises up to update 4,800, shortly after the first learning-rate cut, and is then flat for the rest of the reduced learning-rate phases. This shows neither convergence nor that more updates would help.

### Limits

- These 110 songs are exposed. The result says nothing about new songs.
- It does not separate the updates from the stretched learning-rate schedule.
- It says nothing about lengths beyond 8,000 or between those tested.
- **Earlier studies:** the [F-AUX-v1](F_AUX_V1.md) and [F-AUX-v2](F_AUX_V2.md) comparisons were made with the 2,000-update recipe (P and S had 500 pretraining updates on top). Their results are not shown to hold for the L8 recipe. Their verdicts stay as recorded.

### Before a new F could replace the frozen teacher

From section 6 of the locked note, all still open. **Update, 30 December 2026:** PhatLavar put these conditions, including the HMM step, back in the plan [after the POP909-CL trial](../baselines/F_AUXILIARY_DATA_PLAN.md#stopping-rule-for-fs-data-phatlavar-30-december-2026); not scheduled yet.

1. A check on unexposed songs, or PhatLavar's explicit choice to skip it.
2. A recalibrated HMM, compared with F + HMM.
3. PhatLavar's decision.

The representative model is L8 at seed 20280110, selected at its final update (8,000), state sha256 `fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094`.

**Update, 31 December 2026: this candidate is superseded.** [T10](T10_TEACHER_REPLACEMENT.md), LOCKED by PhatLavar, now fixes how the three conditions are tested. The candidate is the one named by [F-POP-v1](F_POP_V1.md)'s verified verdict: its arm P, or F-MIX-v1's arm R at seed 20320110. T10 has not been run, so the conditions are still not met.

### NOT verified after the run

- A replay of the GPU training.
- The initial weights.
- The song caches built on Kaggle: their hash equals F-AUX-v2's, but the verifier did not rebuild them.
- There is no `result-verification.json`; the verifier's record is its handoff note. Its checks: archive, pins and pairing; draws, exposure, the 20 checks and the learning rate; checkpoint selection; rescoring from the raw annotations, equal to `verdict.json`; and a CPU replay of the 18 selected checkpoints (3 of 5,294,664 frames differ).

### Next step

**Decided on 26 December 2026:** the run beyond 8,000 updates has its own protocol, [F-LEN-v2](F_LEN_V2.md), LOCKED by PhatLavar, run and verified on 27 December 2026. It compared 16,000 with 8,000 updates on six new seeds: [NO USEFUL GAIN](F_LEN_V2.md#14-results-27-december-2026), so L8 stays the base recipe. This study's verdict is not reopened.

By the locked rules, this study gets no extra seeds, lengths, learning-rate schedules or margins. No training or download is authorized, AAM included, and nothing protected is opened.

## Appendix A: locked protocol v1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-flen-v1.md` (sha256 `8817ff729db1b3f2972686a2aab3541d3a42fefa77b50522c391f55ab2ba5e83`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED, see the end. Opening protected data is not authorized.** Written 2026-12-26 by protocol-designer.
Everything not named here is inherited from F-AUX-v2 (`docs/teachers/F_AUX_V2.md`, tag `exp/f-aux-v2`).
Tags: [M] measured, [A] arithmetic from measured figures, [E] estimate, [J] judgement.

**This design is not blind.** It was written after seeing the F-AUX results, which suggested the question. The numbers below that are new (4,000, 8,000, +0.5) are judgements fixed before any F-LEN run.

#### 1. Question and anti-claims

**Question.** With the same songs, does a longer single training run improve F by a useful amount, and at which length does the gain flatten? The answer fixes the base recipe for later data comparisons (AAM), so that undertraining is not mistaken for a data effect.

**Anti-claims.** A longer run looks better only because (a) it had more chances to be selected, (b) the best of several lengths was picked afterwards, (c) it overfits and one lucky checkpoint hides this, or (d) it lost "no chord" (N).

#### 2. What the existing curves show

Mean of 6 seeds, from `runs/f-aux-v2-returned/f-aux-v2-results/full/<seed>/{C0,S}/history.json` [M, averages A]. The selection score is the GuitarSet/SWD dev Tetrads mean, in points.

| Update | LR | C0 score | C0 train loss | S score | S train loss |
|---|---|---|---|---|---|
| 1,000 | full | 34.8 | 2.130 | 36.7 | 1.951 |
| 1,500 | half | 36.4 | 1.991 | 37.9 | 1.849 |
| 1,700 | quarter | 37.2 | 1.943 | 38.7 | 1.805 |
| 1,900 | quarter | 37.3 | 1.927 | 38.4 | 1.792 |
| 2,000 | quarter | 36.7 | 1.949 | 38.0 | 1.817 |

- **The curves flatten from about update 1,700, but by then the LR has been cut to a quarter.** The plateau may come from the small LR, so it does not prove convergence.
- S had 500 more updates, a restart included. It ends with lower training loss, and its Billboard dev Tetrads are higher at the selected checkpoint (+1.00) and at the last one (+1.08, SD 0.29 [A]). **C0 is therefore probably undertrained.**
- There is no clear overfitting at 2,000 updates. The dip at the end comes mainly from two seeds.

**Not a repeat.** F has run at 4,000 updates once (B2, `docs/baselines/B2_MIXTURE_INSTRUCTION.md`): CQT input, no Billboard, one seed, twice as many checks. It selected its last update.

**Overlap with the closed F-AUX-v2 rule: none found.** That rule bans extra seeds, other pretraining lengths, clip ratios and margin changes for that study. F-LEN has no pretraining, clips or arm S, and never pools seeds. F-AUX-v2's own table names "a longer schedule on songs" as the next step.

#### 3. Arms

Each arm is one continuous run, without a restart. Only the length changes; the LR schedule stretches with it, as `loop.learning_rate` already does.

| Arm | Updates | LR 1e-4 | LR 5e-5 | LR 2.5e-5 | Checks | Passes over train windows: GuitarSet / SWD / Billboard [A] |
|---|---|---|---|---|---|---|
| **C0** | 2,000 | 1-1,000 | to 1,500 | to 2,000 | 20, every 100 | 11 / 12 / 2 |
| **L4** | 4,000 | 1-2,000 | to 3,000 | to 4,000 | 20, every 200 | 22 / 24 / 4 |
| **L8** | 8,000 | 1-4,000 | to 6,000 | to 8,000 | 20, every 400 | 43 / 49 / 8 |

- **Every arm has exactly 20 chances to be selected**, with the same selection rule.
- Arms of a seed share initial weights and draws: the first 2,000 batches of L4 and L8 are C0's, and L8's first 4,000 are L4's.
- "Length" here means updates **and** the stretched LR schedule. The study cannot separate them, and the base recipe does not need it to.
- **S is left out.** Separating "restart" from "500 more updates" needs S plus a 2,500-update arm without a restart, about 1.8 GPU-hours more [E]. It would explain F-AUX-v2 but not help choose a base recipe.

#### 4. Seeds and power

**Six new seeds: 20280110, 20280120, 20280130, 20280140, 20280150, 20280160.** They are 10 apart because the sampler uses `seed + 0, 1, 2`, and share no generator with earlier studies [A]. C0 is retrained on them.

Chance that the 6-seed mean reaches the +1.0 margin [A, normal approximation]. SD 0.41 is that of S - C0; 0.25 is near that of P - C0:

| True gain of L4 | SD 0.25 | SD 0.41 |
|---|---|---|
| 1.2 | 97% | 88% |
| 1.0 | 50% | 50% |
| 0.8 | 3% | 12% |

Song variation does not shrink with more seeds: expect about 0.6 points either side [E, from P - S].

#### 5. Data

Unchanged: the claim set is Billboard dev (110 songs); selection uses GuitarSet player 05 and SWD dev. **`train_hidden`, Billboard test and GuitarSet player 04 stay sealed**; F-AUX2-D5's condition was not met.

Billboard dev is exposed and has now produced three leads, including this one. A pass is a development claim **on these 110 songs**, not on new songs.

#### 6. Decision rule

Primary measure: Billboard dev Tetrads, selected checkpoint, direct output (no HMM), mean of 6 paired seeds. **The order is fixed; the best score is never simply picked.**

**Step 1, the only primary contrast: L4 - C0.** All must hold:

| Check | Rule |
|---|---|
| E1 | L4 - C0 >= +1.0, and above 0 in all 6 seeds |
| E2 | 95% song interval of L4 - C0 above 0 (v1's method) |
| E3 | **last checkpoint** L4 - C0 >= +0.5 [J], so the gain cannot rest on a selected checkpoint |
| Guards | L4 against C0, limits from v2: GuitarSet and SWD Tetrads -1.0; `maj` and `min` recall -3.0; dominant 7 and sevenths time -1.0; N recall selected -3.0 and last -3.0; false N +1.0 |

**Step 2, only if step 1 passes: L8 - L4.** L8 replaces L4 only if it gains at least **+0.5** and passes the same guards against C0. Half the main margin [J] is enough to show that 4,000 is not flat, yet small enough not to pass as a data effect later. With SD 0.41, no true gain would reach +0.5 in under 1% of cases [A].

| Verdict, in this order | When | Base recipe for AAM comparisons |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict |
| HARM | L4 - C0 <= -1.0, or an L4 guard fails | C0 |
| **LONGER HELPS, FLAT** | step 1 passes, L8 - L4 < +0.5 | **L4** |
| **LONGER HELPS, STILL IMPROVING** | step 1 passes, L8 - L4 >= +0.5, L8 guards hold | **L8**, stated as "not shown to have converged" |
| LONGER HELPS, L8 UNSAFE | step 1 passes, L8 - L4 >= +0.5, an L8 guard fails | L4 |
| LATE GAIN | step 1 fails, but L8 against C0 meets E1-E3 and the guards | C0; a lead only, put to PhatLavar |
| NO USEFUL GAIN | everything else | C0; report the interval, and do not call F converged if it still reaches +1.0 |

"Flat" means only that doubling 4,000 added less than 0.5 on these songs.

**Overfitting flag, per length (report only).** Raised if the last checkpoint is at least 1.0 point below the selected one on Billboard dev Tetrads, mean of 6 seeds [J], while training loss is still falling. Billboard is used because selection never sees it; GuitarSet and SWD last checkpoints look lower partly because selection picked their peaks.

**Also report:** seed t-intervals, results without the most influential song, all v2 metrics, full curves, selected updates, and the three arms' scores at update 800, where they should still be nearly identical. That last gap shows GPU numerical noise.

##### After a pass

- **AAM:** needs its own protocol, with a fresh control at the chosen length. The AAM download is still not authorized.
- **Teacher:** the frozen F + HMM **does not change**. Replacing it needs a check on unexposed songs or PhatLavar's explicit choice to skip it, a recalibrated HMM compared with F + HMM, and PhatLavar's decision. The model would be seed 20280110 of the chosen length, fixed now.

#### 7. Code changes for the implementer

| Item | Change |
|---|---|
| `f_aux/run.py` | `updates` and `check_every` per arm; no clip cache; no pretraining. Selection, outputs, caps and restarts are reusable |
| Pairing | full-stream hashes will differ by design. Compare prefixes instead: the draw hash already saved in `history.json` at update 2,000 (all arms) and 4,000 (L4, L8) |
| `f_aux/protocol.py`, `score.py`, `confirm.py` | new locked constants and a new scorer for section 6; v1 and v2 behaviour unchanged |
| Input checks | the 20 parity probes are clips from the F-AUX input ZIP. Replace them with the existing song normalization refit check, and report whether the song-cache hash matches F-AUX-v2's |
| New | `configs/teachers/f-len-v1.json`, a notebook, tests, tag `exp/f-len-v1` |

**Before the tag:** the new C0 path must reproduce F-AUX-v2's recorded draw hash for C0 at seed 20270110; tests must cover the LR of each arm at every boundary, 20 checks per arm, the prefix hashes and every verdict row.

#### 8. Cost

| Item | Value |
|---|---|
| C0 | 500 s [M, F-AUX-v2 mean] |
| L4, L8 | about 640 s and 920 s [E: about 0.07 s per extra update, checks unchanged] |
| 18 runs | **about 3.4 GPU-hours**; about 3.8 at the slowest measured pace [A] |
| Setup, song-cache rebuild, export | about 1 hour [E] |
| Sessions for PhatLavar | **1 GPU session, one notebook, no upload** |
| Caps | 45 minutes per run, 5 GPU-hours in total, stopped runs included |

Runs go seed by seed (C0, L4, L8). If a session stops, the unfinished seed restarts whole, so its three arms always share one GPU; finished seeds are kept only if their folders were saved. The restart cause is recorded.

#### 9. Stop rules and limits

v2's stop rules apply. A partial matrix is INVALID. Scoring happens once, after all 18 runs, and an independent verifier rescores.

**After results:** no extra seeds, lengths, LR schedules or margins, and no rescue by the last checkpoint. A run beyond 8,000 needs a new protocol.

**The result cannot show:** performance on new songs; whether updates or the LR schedule caused a gain; why S helped; the best length between those tested; anything about AAM, the HMM or the student.

#### 10. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason |
|---|---|---|---|
| **FLEN-D1** | Lengths | 2,000, 4,000 and 8,000 | doubling twice shows both whether longer helps and whether the gain stops |
| **FLEN-D2** | Arm S | leave out | it explains the past result but does not help choose the recipe |
| **FLEN-D3** | Checks | 20 in every arm | a longer run gets no extra lottery tickets |
| **FLEN-D4** | Choosing the length | test 4,000 first; take 8,000 only if it adds at least +0.5 | prevents choosing the luckiest score, and avoids paying for training that adds little |
| **FLEN-D5** | Margin | keep +1.0 | the same bar as before; a smaller gap could not by itself pass a +1.0 data test |
| **FLEN-D6** | Seeds | 6 new ones | steadier than 3, and still one session |
| **FLEN-D7** | Sealed songs | open nothing | choosing a recipe does not justify spending songs that can be new only once |
| **FLEN-D8** | Representative model | seed 20280110 | avoids choosing the luckiest run later |

#### 11. Assumptions and risks

| ID | Point |
|---|---|
| A1 | Seed spread resembles that of S - C0; longer runs may vary more |
| A2 | Time per extra update stays near F-AUX-v2's |
| A3 | +0.5, E3's limit and the overfitting limit are judgements, not measured noise limits |
| R1 | **Greatest risk: the gain lands near +1.0, where the verdict is a coin toss.** S's +1.00 is the best guide, and it may be flattered by having been noticed. Then C0 stays the base although F may be mildly undertrained |
| R2 | L8 sees GuitarSet and SWD about 43 and 49 times, so it may overfit the two sets used for selection |
| R3 | The same 110 songs can repeat the same luck |

**Literature:** no source read, no novelty claim. **Skills:** none used.

#### 12. NOT verified

- No code, training or score was run; `git status` was not run (no shell). Averages in section 2 are the designer's own arithmetic.
- Run times, spread and scores of L4 and L8.
- Whether GPU runs of one seed stay close through their shared prefix. B2's exact prefix check failed for F, so the arms are not treated as exact continuations.
- That dropping the clip probes leaves no other use of them in the notebook; the notebook was not opened.
- Kaggle session limits, remaining GPU quota, and whether partial results survive a stopped session.
- Some long lines of `BASELINE_AND_CORPUS_PLAN.md` were cut in the search for earlier longer runs.

#### Lock

LOCKED by PhatLavar on 2026-12-26 ("Duyệt, khóa đi"), with FLEN-D1 to FLEN-D8 as recommended. This lock authorizes the code, tests, commit, tag, push and the notebook, which PhatLavar runs. It does not authorize a dataset download (AAM included), protected data or replacing the frozen teacher. No step may need PhatLavar to listen or check by hand.
