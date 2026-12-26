# F-AUX-v2: does training teacher F on clips first really help?

[Tiếng Việt](F_AUX_V2-VIE.md)

**Status (25 December 2026): run on Kaggle and independently verified. Verdict: SCHEDULE. P (clips first) is not confirmed and is not a candidate; the frozen F + HMM teacher stays.** See [results](#11-results-25-december-2026). Protocol LOCKED by PhatLavar on 2026-12-25, copied in full in the [appendix](#appendix-a-locked-protocol-v2). It follows up arm P of [F-AUX-v1](F_AUX_V1.md#10-results-25-december-2026), and was written after seeing those results, so it is not blind.

| Item | Path |
|---|---|
| Config | [f-aux-v2.json](../../configs/teachers/f-aux-v2.json) |
| Notebook | [t03_f_aux_confirm.ipynb](../../notebooks/teachers/t03_f_aux_confirm.ipynb), pinned to tag `exp/f-aux-v2` (`5202669`) |
| Code | [f_aux package](../../src/acr/experiments/f_aux/__init__.py), scorer [confirm.py](../../src/acr/experiments/f_aux/confirm.py) |
| Verdict | [verdict.json](../../reports/teachers/f-aux-v2/verdict.json); from Kaggle: [parity.json](../../reports/teachers/f-aux-v2/returned/parity.json), [input-check.json](../../reports/teachers/f-aux-v2/returned/input-check.json) |
| Receipt | [setup-verification.json](../../reports/teachers/f-aux-v2/setup-verification.json) |
| Tests | [test_f_aux_v2.py](../../tests/test_f_aux_v2.py), [test_matrix_f_aux_v2.py](../../tests/test_matrix_f_aux_v2.py) |

## 1. Question and scope

Does pretraining F on jazznet and guitar clips, then training on songs, beat the **same schedule** with songs in the pretraining phase?

In stage 1, P beat C1 by 1.168 points, but P also had 500 extra weight updates and an optimizer restart, and it was a secondary arm. This study tests whether the clips themselves explain the gain. The input, architecture, chord vocabulary and clip data are unchanged.

## 2. The three arms and six seeds

| Arm | First 500 updates (16 windows each) | Then | Role |
|---|---|---|---|
| **P** | 12 jazznet + 4 guitar windows | C0's recipe | treatment, unchanged from v1 |
| **S** | 16 song windows (4 GuitarSet, 4 SWD, 8 Billboard) | C0's recipe | matched control |
| **C0** | none | 2,000 updates on songs | F's current recipe |

P and S differ only in what the first 500 updates contain. C0 is needed because P could beat S without beating today's F.

**Six new seeds:** 20270110, 20270120, 20270130, 20270140, 20270150, 20270160; 18 runs in total. Stage 1's seeds are never pooled with them.

## 3. Data and "no chord" labels

Training, selection and claim sets are the same as in [F-AUX-v1](F_AUX_V1.md#3-data-and-splits). The claim is on Billboard dev (110 songs). isolated-guitar-chords stays internal research only, with its rights questions unanswered.

**Not opened:** Billboard test, Billboard `train_hidden` and GuitarSet player 04. By F-AUX2-D5, nothing protected is opened. **PhatLavar has not agreed, even in principle, to use `train_hidden` songs, and will be asked separately after a pass.** The check in section 4 of the locked note is only a proposal.

Where the training labels contain N ("no chord"), counted from the caches:

| Source | N labels |
|---|---|
| Billboard train | 0.98 h of 19.3 h labelled (5.1%), in all 367 songs |
| GuitarSet, SWD, jazznet, guitar | none |

The checkpoint is selected on GuitarSet and SWD dev, which contain no N either, so selection cannot see a loss of N. The guards below cover it.

## 4. How the result is decided

Primary measure: Billboard dev Tetrads (share of time with the full chord right), selected checkpoint, F's direct output without the HMM. Points, mean of 6 paired seeds:

| Check | Rule |
|---|---|
| E1 | P − S at least +1.0, and above 0 in all 6 seeds |
| E2 | P − C0 at least +1.0 |
| E3 | 95% song interval of P − S above 0 (10,000 resamples) |
| G1, G2 | GuitarSet and SWD Tetrads each at most 1.0 below C0 |
| G3 | `maj` and `min` recall each at most 3.0 below C0 |
| G4 | dominant-7 recall, and Tetrads over 7/maj7/min7 time, each at most 1.0 below C0 |
| **G5a** | N recall, selected checkpoint: at most 3.0 below **both S and C0** |
| **G5b** | N recall, last checkpoint: at most 3.0 below both |
| **G5c** | false N (chord time called N), selected checkpoint: at most 1.0 above both |

G5c stops F from passing by calling everything N. The guards only prevent a loss; this study does not try to improve N.

| Verdict, in this order | When | Next |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict |
| HARM | P − S at most −1.0, or any guard fails | close clips-first at this setting; keep the current F |
| **CONFIRMED ON DEV** | E1, E2, E3 and all guards hold | P becomes candidate F |
| SCHEDULE | E1 or E3 fails, and P − C0 and S − C0 are both at least +1.0 | the clips are not shown to be the cause; propose a longer schedule on songs |
| NOT CONFIRMED | everything else, including a gain between 0 and +1.0 | keep the current F; no retry with more seeds |

After results: no extra seeds, no other pretraining length or clip ratio, no changed margin, no rescue by the last checkpoint.

## 5. What a pass can and cannot support

- **Can:** the gain comes from the clips rather than the schedule, and it repeats across new training seeds, on these 110 songs.
- **Cannot:** that the gain holds on new songs. Billboard dev is exposed and also produced the lead being tested.
- **Also not shown:** which clip source matters, whether 500 updates is the best length, or anything about AAM, SECD, the HMM or the student.

The locked note names its greatest risk: if the true gain is near +1.0, passing is a coin toss, and six seeds do not change that.

## 6. Before P could replace the frozen teacher

A pass makes P a candidate only. The frozen F + HMM teacher stays until all of these are done:

1. A one-shot check on unexposed songs, or PhatLavar's explicit choice to proceed without it. Not agreed; see section 3.
2. The HMM penalty recalibrated for P on Billboard train, then P + HMM compared with F + HMM, including chord-change timing. This needs its own short protocol and no training.
3. One checkpoint, fixed in advance: P at seed 20270110.
4. The guitar set's rights rechecked before any model is released.
5. PhatLavar's decision.

## 7. Cost and stopping

- **Cost:** one GPU session. About 2.8 GPU-hours for 18 runs, plus about 1 hour of preparation (estimates).
- **Hard caps:** 45 minutes per run and 5 GPU-hours in total, stopped runs included.
- **Stop** on a hash mismatch, failed parity, non-finite loss, broken pairing or a reached cap.
- A partial matrix gives no verdict. Missing runs may be completed; a stopped run restarts from zero, only after its cause is recorded.

## 8. Steps for PhatLavar

**Done on 25 December 2026; do not run t03 again.** Kept as a record.

1. Import [t03_f_aux_confirm.ipynb](../../notebooks/teachers/t03_f_aux_confirm.ipynb) into Kaggle and keep the notebook private.
2. Attach the existing **PRIVATE** dataset with `f-aux-v1-inputs.zip` from the previous study. The file is unchanged, so nothing new has to be uploaded. The old results ZIP is not needed.
3. Turn Internet on and select one GPU T4.
4. Run every cell from top to bottom. The notebook prints progress, never a score.
5. Download `f-aux-v2-results.zip` and put it in `runs/imports/`.

**If the old dataset is no longer in the account:** upload the same local file `runs/exports/f-aux-v1-inputs.zip` again as a PRIVATE dataset (sha256 `d11e923831a521170503411d81d7f3d331877642d69157b797b7023ba31a7d11`).

**If a check before training fails:** stop and report the message.

**If a run stops:** run the export cell (it reports the missing runs and ends with an error on purpose), download the partial ZIP and report the message. To continue later, attach that ZIP together with the input dataset, use the same GPU type, write the cause in `RESTART_CAUSE` (for example `{"20270110/S": "Kaggle session ended"}`) and run all cells again. Finished runs are kept.

After the return, the results are scored once, only when all 18 runs exist. An independent verifier rescores them before any interpretation:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.confirm --root <returned>/full --output reports/teachers/f-aux-v2/verdict.json
```

## 9. Readings of the locked note

The implementer reports no deviations. Where the note left room, the config's `implementer_readings` fix the meaning before any result:

- S takes the replayed song windows of v1's C1 for the same seed, in order (8,000 windows); P takes v1's clip windows the same way. S uses no song outside the training set.
- The pretraining loss is the plain average over labelled frames, the same in P and S.
- G5a and G5b use v1's N recall. G5c divides by the time whose reference is one of the 14 chord types; N, X and out-of-vocabulary time is left out.
- Guards compare means of the 6 paired differences. A value exactly at a limit passes, except P − S = −1.0, which is HARM.
- SCHEDULE applies when E1 or E3 fails for any reason, including a single seed at or below 0.
- A pass is called "thin" if P − S falls below +1.0 without the most influential song (report only).
- All 18 runs must share the same config, source, library versions and GPU type.

## 10. Checks before the run

- **Implementer, before the commit:** full suite 496 run, 0 failed, 2 skipped (the tag did not exist yet); `verify_structure` exit 0.
- **Regression:** at seed 20261119 the v2 code reproduces v1's planned draws for C0 and P, and the updated v1 scorer reproduces the committed v1 verdict in every field. S fed with P's windows gives P bit for bit (CPU, synthetic).
- **Smoke:** the notebook's input, smoke and export cells ran on synthetic data on CPU, 18 runs plus the scorer.
- **Main session, on `5202669`** (reported by the main session; no receipt):
  - Clean clone at the tag: `test_f_aux` 32 run, 1 skipped (the local input ZIP), and `test_f_aux_v2` 18 run, all without failure.
  - Main checkout: `test_f_aux_v2` 18 and `test_notebook_setup` 7, none skipped or failed; `verify_structure` exit 0.
  - Matrix test (5 tests): run whole beside other tests, it hit a 580 s time limit. Its 18 synthetic runs were then built in 3 parallel processes and the unchanged 5 tests run on them. Four passed at once. The fifth first failed because of a missing `__main__` guard in the temporary wrapper, not in project code, and passed after the wrapper was fixed.

### NOT verified

This list dates from before the run. The current one is in [section 11](#not-verified-after-the-run).

- The GPU runs, their time and memory; S's run time and score.
- Kaggle parity and the song-cache rebuild in this session.
- Whether the old Kaggle dataset is still in the account, Kaggle session limits and remaining GPU quota.
- Whether the restart alone helps or hurts.
- The cause of M's N loss in stage 1.
- Stage 1's open items: GPU training replay, initial weights on CPU, Kaggle song caches.
- Artist overlap between `train_hidden` and the training songs, and the state of its local features.

## 11. Results (25 December 2026)

**Verdict: SCHEDULE. P is not confirmed and is not a candidate. The frozen F + HMM teacher stays.** The result-verifier confirmed the verdict.

All 18 runs finished on Kaggle with no stopped run: longest 547 s, total 9,421 s. Parity there passed (largest difference 1.0e-5, at most 1e-4 allowed), and so did the input check. Results ZIP: `runs/imports/f-aux-v2-results.zip`, 597,798,620 bytes, sha256 `708b3b40dedb92a89c084ab8040d9369418eba38fb68064f148bfa29051f0329`. Verdict commit: `f4999ed`.

### Scores

Percent, mean of 6 seeds, selected checkpoints unless stated:

| Measure | P | S | C0 |
|---|---|---|---|
| **Billboard dev Tetrads** | **51.46** | 50.74 | 49.74 |
| GuitarSet Tetrads | 25.76 | 25.26 | 24.51 |
| SWD Tetrads | 56.27 | 52.57 | 50.61 |
| Billboard `maj` recall | 77.30 | 77.61 | 77.35 |
| Billboard `min` recall | 53.57 | 53.95 | 50.79 |
| Billboard dominant-7 recall | **19.68** | 8.81 | 5.23 |
| Tetrads over 7/maj7/min7 time | 9.94 | 4.66 | 2.66 |
| Billboard N recall | 50.73 | 52.41 | 50.72 |
| Billboard N recall, last checkpoint | 50.70 | 52.74 | 50.65 |
| False N (chord time called N) | 0.72 | 0.89 | 0.78 |

### Contrasts per seed

Billboard dev Tetrads, points:

| Seed | P − S | P − C0 | S − C0 |
|---|---|---|---|
| 20270110 | +0.669 | +1.452 | +0.783 |
| 20270120 | +0.715 | +1.886 | +1.171 |
| 20270130 | +0.982 | +1.980 | +0.997 |
| 20270140 | +1.052 | +1.469 | +0.417 |
| 20270150 | +0.342 | +1.986 | +1.644 |
| 20270160 | +0.564 | +1.558 | +0.994 |
| **Mean** | **+0.721** | **+1.722** | **+1.0011** |

### Gates

| Rule | Value | Result |
|---|---|---|
| E1, P − S at least +1.0, all seeds above 0 | +0.721, all above 0 | **fail** |
| E2, P − C0 at least +1.0 | +1.722 | pass |
| E3, 95% song interval of P − S above 0 | [0.131, 1.400] | pass |
| SCHEDULE condition, S − C0 at least +1.0 | +1.0011 | holds |
| G1 GuitarSet / G2 SWD, against C0 (at least −1.0) | +1.25 / +5.66 | pass |
| G3 `maj` / `min`, against C0 (at least −3.0) | −0.05 / +2.78 | pass |
| G4 dominant 7 / sevenths time, against C0 (at least −1.0) | +14.44 / +7.28 | pass |
| G5a N recall, against S / C0 (at least −3.0) | −1.69 / +0.01 | pass |
| G5b N recall at the last checkpoint, against S / C0 (at least −3.0) | −2.04 / +0.05 | pass |
| G5c false N, against S / C0 (at most +1.0) | −0.17 / −0.06 | pass |

### How firm each part is

- **"Not confirmed" is firm.** E1 is 0.721 against the required 1.0. It still fails after dropping any one seed or any one song.
- **The label SCHEDULE is not.** S − C0 clears its limit by 0.0011 points. Without seed 20270120, without seed 20270150, or without any one of 40 songs, the label would be NOT CONFIRMED.

| Label | Next step in the locked table | Teacher |
|---|---|---|
| SCHEDULE (the mechanical verdict) | the clips are not shown to be the cause; propose a longer schedule on songs | current F kept |
| NOT CONFIRMED | report the size of the gain; no retry with more seeds | current F kept |

### What was observed

- P is above S in all 6 seeds.
- P's gain is mainly on dominant 7: recall 19.68, against 8.81 for S and 5.23 for C0.
- min7, maj7 and the other rare chord types stay near 0 in every arm: at most 1.41 for min7, 0.39 for maj7 and 1.37 for hdim7 in any run, and 0 for the rest.

### Limits

- These 110 songs are exposed. The result says nothing about new songs.
- S differs from C0 in two things at once: 500 extra updates, and the restart of the optimizer and learning rate. No arm separates them.
- The result does not show the best schedule length or which clip source matters.

### Protected data

- **F-AUX2-D5:** its condition, a pass, was not met. `train_hidden` stays sealed, and there is nothing to ask PhatLavar about it now.
- **Disclosure (reported by the main session):** the verifier's script loaded the whole split table, with its artist column, for all partitions. It loaded no labels or features of protected songs.

### NOT verified after the run

- A replay of the GPU training.
- The initial weights.
- The song caches built on Kaggle.
- There is no `result-verification.json`; the verifier's record is its handoff note. Its checks: archive, pins and pairing; checkpoint selection; rescoring from the raw annotations, equal to `verdict.json`; and a CPU replay of the 18 selected checkpoints (0 frames differ).

### Next step

**Followed up on 26 December 2026:** the longer schedule on songs only, which is what the locked table names for SCHEDULE, was studied in [F-LEN-v1](F_LEN_V1.md#12-results-26-december-2026), LOCKED by PhatLavar, run and verified. Its base recipe is L8 (8,000 updates). The results of F-AUX-v2 are not shown to hold for that recipe; its verdict stays as recorded.

By the locked rules, this study (F-AUX-v2) gets no extra seeds, other pretraining lengths, other clip ratios or changed margins. The AAM download stays unauthorized.

## Appendix A: locked protocol v2

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-faux-v2.md` (sha256 `348afb6df48b3892e9b8753759a59d8caf7d02cbd7a880bcc262f6e6a92bae32`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED, see the end. Opening protected data is not authorized.** Written 2026-12-25 by protocol-designer.
Everything not named here is inherited from F-AUX-v1 and v1.0.1 (`docs/teachers/F_AUX_V1.md`, tag `exp/f-aux-v1`).
Tags: [M] measured, [A] arithmetic from measured figures, [E] estimate.

**This design is not blind.** It was written after seeing stage 1. The margins +1.0, 1.0 and 3.0 are kept from v1. The matched control, the seeds, the extra N checks and the number of seeds are new. Old and new seeds are never pooled.

#### 1. Question and anti-claim

**Question.** Does pretraining F on jazznet and guitar clips, then training on songs, beat the **same schedule** with songs in the pretraining phase?

**Anti-claims.** The stage 1 gain came from (a) 500 extra weight updates and an optimizer restart, (b) picking the better of two treatments after the fact, or (c) forgetting "no chord" (N).

**Known from stage 1 [M].** P - C1 = +1.168 (1.288, 1.228, 0.989), song interval [0.585, 1.792]. P - C0 = +1.663. Without song 0533, P - C1 is 0.9997.

#### 2. Arms

| Arm | Pretraining: 500 updates x 16 windows, LR 1e-4 | Then | Role |
|---|---|---|---|
| **P** | 12 jazznet + 4 guitar | C0's recipe | treatment, unchanged from v1 |
| **S** | songs, 4/4/8 GuitarSet/SWD/Billboard, from C1's replay stream (seed + 1000) | C0's recipe | **matched control** |
| **C0** | none | C0's recipe: 2,000 updates x 16 windows | F's current recipe |

- P and S have the same number of updates and windows, and the same initial weights, learning rates, optimizer and random-state reset, and fine-tuning windows. Only the pretraining content differs. Clip windows carry fewer labels (42-51% of frames), which is part of the treatment.
- **C0 is still needed.** If the restart makes S worse than the current recipe, P could beat S without being better than today's F.
- C1 and M are dropped: S replaces C1, and M was HARM.
- jazznet and guitar stay together (F-AUX2-D6).

#### 3. Seeds and power

**Six new seeds: 20270110, 20270120, 20270130, 20270140, 20270150, 20270160.** They are 10 apart because the sampler uses `seed + 0, 1, 2` for its three sources. Stage 1's consecutive seeds therefore shared some random generators, so its three runs were not fully independent.

Chance that the 6-seed mean reaches +1.0 [A, normal approximation]. The seed SDs are those of P - C1 (0.16) and P - C0 (0.31) in stage 1:

| True gain over S | 3 seeds | 6 seeds |
|---|---|---|
| 1.17 | 83-97% | 91-99% |
| 1.00 | 50% | 50% |
| 0.80 | 1-13% | under 1% to 6% |

The main unknown is S, not the seeds: if the extra updates explain part of the gain, P will miss +1.0. More seeds cannot fix that. They mainly steady the N guard, where P - C0 varied by 2.5 points (SD) across seeds.

Song variation does not shrink with seeds. Expect an interval about 0.6 points either side, as in stage 1.

#### 4. What the claim set can support

| Set | State | Use here |
|---|---|---|
| **Billboard dev (110)** | exposed; it also produced the lead being tested | **the claim** |
| GuitarSet player 05, SWD dev | exposed; contain no N | checkpoint selection and guards, unchanged |
| Billboard test (111) | F scored on it once (T1), the student once (S2a) | **not opened**; it is spent |
| GuitarSet player 04 | protected | **not opened**; solo guitar, a poor match for this question |
| Billboard `train_hidden` (146) | F never trained on it and its reference labels were never opened. Its features were used in S2a, with labels predicted by F | **not opened**; see F-AUX2-D5 |

**A pass on Billboard dev supports:** the gain comes from the clips rather than the schedule, and it repeats across new training seeds, **on these 110 songs**.
**It cannot support:** that the gain holds on new songs. New seeds do not remove the luck of these particular songs.

##### Proposed later check on unexposed songs (separate decision, never a default)

If this study passes, score P, S and C0 **once** on 73 of the 146 `train_hidden` songs and keep the other 73 sealed.

- The S2b sketch already wants two halves: one as an unlabelled pool and one as a test. Use the **pool half**, because S2b needs only its audio features, not its labels. The sealed half stays available for the thesis.
- **Cost:** those 73 songs can never again serve as unseen data. There is no Kaggle session: saved checkpoints can be scored on the local CPU.
- **Precision [A]:** about 0.74 points either side, against 0.60 for 110 songs.
- **Before opening:** a dev pass, PhatLavar's explicit go, a locked split `billboard-v2` drawn without reading labels, a check for artist overlap with training songs, and a locked one-shot rule.

#### 5. Selection and the N problem

**Keep the selection rule** (GuitarSet/SWD dev Tetrads). Changing it would break the comparison with stage 1, and selecting on Billboard dev would spoil the claim set. The rule cannot see N, so the guard covers both the selected and the last checkpoint.

Stage 1 suggests that selection was not what hurt N in M: M's last checkpoints were also low, at 27.4, 33.6 and 31.2 [M].

| N guard, Billboard dev, mean of 6 seeds | Limit against **both S and C0** |
|---|---|
| **G5a** N recall, selected checkpoint | at most 3.0 points lower |
| **G5b** N recall, last checkpoint | at most 3.0 points lower |
| **G5c** false N, selected checkpoint: share of reference **chord** time (inside the vocabulary) called N | at most 1.0 point higher |

- G5c stops F from passing by calling everything N.
- In stage 1, P would have passed the recall limits: against C0 it was -0.79 (selected) and -1.78 (last). G5c was not computed.
- Report only: N precision and F1, songs that lose N time, every seed's value, and predicted N on GuitarSet and SWD, where any N is false.
- **The guard only prevents a loss.** F finds only about half of N time in every arm except M, and this study does not try to improve that.

#### 6. Decision rule

Primary measure: Billboard dev Tetrads, selected checkpoint, F's direct output (no HMM). Means of 6 paired seeds.

| Check | Rule |
|---|---|
| E1 | P - S >= +1.0, and above 0 in all 6 seeds |
| E2 | P - C0 >= +1.0 |
| E3 | 95% song interval of P - S above 0 (v1's method, 10,000 resamples) |
| G1-G4 | v1's limits against C0: GuitarSet and SWD Tetrads 1.0; `maj` and `min` recall 3.0; dominant 7 and sevenths time 1.0 |
| G5a-c | section 5 |

| Verdict, in this order | When | Next |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict |
| HARM | P - S <= -1.0, or any guard fails | close clips-first at this setting; keep the current F |
| **CONFIRMED ON DEV** | E1, E2, E3 and all guards | P becomes **candidate F** |
| SCHEDULE | E1 or E3 fails, and both E2 and S - C0 >= +1.0 hold | the clips are not shown to be the cause; propose a longer schedule on songs |
| NOT CONFIRMED | everything else, including a gain between 0 and +1.0 | keep the current F; report the size; no retry with more seeds |

Report only: the seed t-interval, results without the most influential song (called "thin" if P - S then falls below +1.0), all stage 1 report fields, and S - C0.

##### Before a candidate replaces the frozen F + HMM teacher

1. The one-shot check on unexposed songs (F-AUX2-D5), or PhatLavar's explicit choice to proceed without it.
2. The HMM penalty recalibrated for P on Billboard train with T1's rule, then P + HMM compared with F + HMM, including chord-change timing. This needs its own short protocol and no training.
3. One checkpoint fixed **now**: P at seed 20270110, so nobody picks the luckiest seed later.
4. The guitar set's rights rechecked before any model is released (F-AUX-D9).
5. PhatLavar's decision. Earlier student results stay tied to the old F.

#### 7. Reuse and code changes

| Item | Action |
|---|---|
| Auxiliary cache and `f-aux-v1-inputs.zip` | reuse unchanged, hash-pinned. The new config must copy v1's `auxiliary` section exactly, because the cache check compares its hash |
| Stage 1 results | background only; never in the verdict |
| `run.py` | pretraining is tied to `arm == "P"`; extend it to S with song windows, in both the training path and `planned_streams` |
| `protocol.py` | seeds, arms and order are locked constants; v2 needs its own set without altering v1's |
| Pairing checks | P, S and C0 share initial weights and fine-tuning draws; remove the M-P check |
| `score.py` | S as the main control, last-checkpoint N, false N, a t-value for 6 seeds, new verdicts |
| New | `configs/teachers/f-aux-v2.json`, a new notebook, tests, tag `exp/f-aux-v2` |

**Regression checks before the tag:** for seed 20261119, the v2 code must reproduce v1's planned draw hashes for C0 and P. A CPU test must show that P and S differ only in pretraining windows.

#### 8. Cost

| Item | Value |
|---|---|
| Run time in stage 1 | C0 513-526 s, P 560-579 s [M] |
| S | about 571 s, taken as equal to P [E] |
| 18 runs | **about 2.8 GPU-hours** [A] |
| Notebook setup, song-cache rebuild, smoke, export | about 1 hour [E]; not measured in stage 1's run records |
| New datasets or uploads | none. The notebook fetches the same pinned song files as before |
| Sessions for PhatLavar | **1 GPU session, one notebook** |
| Caps | 45 minutes per run, 5 GPU-hours in total, stopped runs included |

#### 9. Stop rules and limits

v1's stop rules apply: hash mismatch, failed parity, non-finite loss, broken pairing, reached cap. A partial matrix is INVALID; missing runs may be completed under v1's restart rule. Scoring happens once, only when all 18 runs exist.

**After results:** no extra seeds, no other pretraining length or clip ratio, no changed margin, no rescue by the last checkpoint. An independent verifier rescores before interpretation.

**The result cannot show:** performance on new songs; which clip source matters; whether 500 updates is the best length; anything about AAM, SECD, the HMM or the student.

#### 10. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason |
|---|---|---|---|
| **F-AUX2-D1** | Arms | P, S and C0 | S shows whether the clips matter; C0 shows whether P beats today's F |
| **F-AUX2-D2** | Number of seeds | 6 new ones | steadier than 3, still one session within the 2-3 hours you were told |
| **F-AUX2-D3** | Success margin | keep +1.0 | lowering the bar after a narrow pass would make the test meaningless |
| **F-AUX2-D4** | Selection and no-chord guard | keep selection; add the three N checks | keeps the comparison fair, and a loss of "no chord" cannot slip through |
| **F-AUX2-D5** | Unexposed songs | **open nothing now**; after a pass, PhatLavar is asked separately about scoring 73 `train_hidden` songs once | those songs can be used as new songs only once, so the choice waits until there is a reason to use them |
| **F-AUX2-D6** | Separate jazznet from guitar | not now | it adds about 1 GPU-hour for a question that matters only if P is confirmed. Then a jazznet-only run is useful, because it could remove the guitar rights problem |
| **F-AUX2-D7** | Which model represents P | seed 20270110, fixed in advance | avoids choosing the luckiest run |

#### 11. Assumptions and risks

| ID | Point |
|---|---|
| A1 | 500 pretraining updates are kept from v1, not tuned |
| A2 | The G5c limit of 1.0 point is a judgement; stage 1's false-N values were not computed |
| A3 | Seed spread against S resembles that against C1 or C0 |
| R1 | **Greatest risk: a true gain near +1.0 is a coin toss.** The estimate may also shrink, because P was noticed for its good result |
| R2 | P's advantage may partly be the schedule; S is designed to reveal this |
| R3 | The same 110 songs can repeat the same luck |

**Literature:** no new source read. No novelty claim.

#### 12. NOT verified

- No code, training or score was run. `git status` was not run (no shell).
- S's run time and score, and whether the restart alone helps or hurts.
- Kaggle session limits, remaining GPU quota, and whether the old input dataset is still in the account.
- Artist overlap between `train_hidden` and the training songs; whether local hidden features are still present and unchanged.
- Stage 1's open items: GPU replay, initial weights on CPU, Kaggle song caches.
- The cause of M's N loss.

#### Lock

LOCKED by PhatLavar on 2026-12-25 ("Duyệt, khóa đi"), with F-AUX2-D1 to F-AUX2-D7 as recommended. F-AUX2-D5 was approved as "open nothing now, ask separately after a pass": PhatLavar has not agreed, even in principle, to use `train_hidden` songs, and the check described in section 4 is only a proposal. This lock authorizes the code, tests, commit, tag, push and the notebook, which PhatLavar runs. No new download of datasets, no protected data and no replacement of the frozen teacher. No step may need PhatLavar to listen or check by hand.
