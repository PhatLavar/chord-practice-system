# F-AUX-v1: training teacher F with auxiliary data (stage 1)

[Tiếng Việt](F_AUX_V1-VIE.md)

**Status (25 December 2026): run on Kaggle and independently verified. M (mixing, primary): HARM. P (clips first, secondary): PASS, an exploratory lead only. Candidate: none; the frozen F + HMM teacher is unchanged.** See [results](#10-results-25-december-2026). Protocol LOCKED by PhatLavar on 2026-12-24 (v1, stage 1 only) and 2026-12-25 (amendment v1.0.1). Both notes are copied in full in the [appendices](#appendix-a-locked-protocol-v1).

| Item | Path |
|---|---|
| Config | [f-aux-v1.json](../../configs/teachers/f-aux-v1.json) |
| Notebook | [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), pinned to tag `exp/f-aux-v1` (`c1bc9d6`) |
| Code | [f_aux package](../../src/acr/experiments/f_aux/__init__.py), [clip_cache.py](../../src/acr/data/clip_cache.py), [two_stream.py](../../src/acr/training/two_stream.py) |
| Verdict | [verdict.json](../../reports/teachers/f-aux-v1/verdict.json); from Kaggle: [parity.json](../../reports/teachers/f-aux-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-aux-v1/returned/input-check.json) |
| Receipts | [setup-verification.json](../../reports/teachers/f-aux-v1/setup-verification.json), [input-check.json](../../reports/teachers/f-aux-v1/input-check.json) |
| Tests | [test_f_aux.py](../../tests/test_f_aux.py), [test_matrix_f_aux.py](../../tests/test_matrix_f_aux.py) |

## 1. Question and scope

Does adding audited auxiliary clips to F's training improve chord recognition on real songs, with the NNLS24 input, the BTC architecture and the chord vocabulary unchanged? Is it better to mix the clips into the song batches, or to train on them first?

**Stage 1 only**, with jazznet and isolated-guitar-chords. AAM is not downloaded; stage 2 (AAM) needs its own go and download approval from PhatLavar. SECD is on hold by PhatLavar's decision of 2026-12-24.

**Update, 27 December 2026:** stage 2 (AAM training) was never approved under this protocol and is replaced by [F-AAM-v1](F_AAM_V1.md). PhatLavar approved the AAM download for F-AAM-v1 the same day. It was run and verified on 28 December 2026: [NO USEFUL GAIN](F_AAM_V1.md#training-28-december-2026-no-useful-gain); auxiliary data for F is closed. **Update, 28 December 2026:** PhatLavar reopened the search for other training data for F the same day ([survey](../baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--28-december-2026)).

## 2. The four arms

All arms see the same song windows in the same order within a seed: 2,000 updates of 16 windows. Auxiliary data is added, never swapped in. Three seeds, so 12 runs.

| Arm | Extra windows | Role |
|---|---|---|
| **C0** | none | control: F's recipe |
| **C1** | 4 replayed song windows per update | same extra work, no new data |
| **M** | 3 jazznet + 1 guitar per update | mixing; **primary treatment** |
| **P** | 500 updates on M's 8,000 auxiliary windows, then C0's recipe | clips first, then songs; secondary |

In C1 and M, songs carry 80% of the loss and the extra windows 20%.

## 3. Data and splits

| Set | Use |
|---|---|
| GuitarSet players 00–03 (240), SWD fold 0 train (38), Billboard `train_labeled` (367) | song training |
| jazznet, isolated-guitar-chords | training only, never scored |
| GuitarSet player 05 (60), SWD dev (10) | checkpoint selection and guards |
| **Billboard dev (110)** | the claim; never used for selection |
| GuitarSet player 04, Billboard test and `train_hidden` | not opened |

jazznet clips whose identical audio carries different labels are dropped. Silence, padding and masked time are ignored by the loss and never become N.

**isolated-guitar-chords: internal research only.** The rights questions are unanswered. Do not redistribute it, and recheck before releasing any model (F-AUX-D9).

## 4. Amendment v1.0.1: no label where the input is empty

The first cache build showed 17,889 of 254,438 labelled jazznet frames (7.03%) and 2 of 40,028 guitar frames with an all-zero chroma vector. F would have been taught to name a chord from an empty input. Those frames now get no label (-100) and never N. Chroma, clip order and windows are identical to the first build; only these labels changed. The rule was written after seeing the input statistics and before any training or score.

**Input check after the amendment: pass** (training inputs only, no score):

| | jazznet | guitar |
|---|---|---|
| Clips used | 6,163 | 735 |
| Windows | 5,183 | 734 |
| Labelled hours | 6.10 | 1.03 |
| Labelled share of window frames | 42.3% | 50.5% |
| Median frame peak (allowed −0.53 to 4.96) | 2.74 | 3.64 |

Labelled seconds per chord type:

| Source | Seconds |
|---|---|
| jazznet | 7: 11,145.9; maj7: 5,980.3; min7: 2,742.1; hdim7: 1,003.7; dim7: 312.6; min: 247.5; dim: 247.0; maj: 245.1; **sus2: 16.1; maj6: 13.4; sus4: 10.7; aug: 6.3** |
| guitar | min: 1,866.9; maj: 1,850.7 |

Four rare types are left with only seconds of data. min6 and minmaj7 have none.

Two limits of this check: its lower bound is the level of an empty input, so it cannot catch a source that is too quiet; and 733 of the 734 guitar windows hold a single clip, so about half of each window is unlabelled.

## 5. Decision rule

Primary measure: Billboard dev Tetrads (share of time with the full chord right). Points, mean of 3 paired seeds:

| Check | Rule |
|---|---|
| E1 | M − C1 at least +1.0, and above 0 in all 3 seeds |
| E2 | M − C0 at least +1.0 |
| E3 | 95% interval of M − C1 above 0 (110 songs resampled 10,000 times) |
| G1, G2 | GuitarSet and SWD Tetrads each at most 1.0 below C0 |
| G3 | Billboard recall of `maj` and of `min` each at most 3.0 below C0 |
| G4 | dominant-7 recall, and Tetrads over 7/maj7/min7 time, each at most 1.0 below C0 |
| G5 | Billboard N recall at most 3.0 below C0 |

| Verdict, in this order | When | Next |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or runs are missing | no verdict on the data |
| HARM | M − C1 at most −1.0, or any guard fails | drop the clips; stage 2 runs AAM only |
| PASS | E1–E3 and all guards hold | M is a candidate F |
| COMPUTE-ONLY | E2 holds, M − C1 below +1.0, C1 − C0 at least +1.0 | propose a longer-training protocol |
| NO USEFUL GAIN | everything else | close "single-chord clips at 20%"; no sweep |

P gets the same table as a secondary result and cannot rescue a failed M. If both pass, M is kept unless P − M is at least +1.0. No extra seeds, ratio changes or longer runs after seeing results. No result replaces the frozen F + HMM teacher automatically.

## 6. Cost and stop rules

- **Cost:** one GPU session, about 2.1 GPU-hours for 12 runs (estimate) and about 1 hour of preparation (estimate). Hard caps: 45 minutes per run, 5 GPU-hours in total; stopped runs count.
- **Stop** on a hash mismatch, failed parity (difference above 1e-4 on the 20 probes), non-finite loss, differing initial weights or song draws within a seed, or a reached cap.
- Finished runs are kept. A stopped run restarts from zero, only after its cause is recorded. A partial matrix gives no verdict.

## 7. What the result cannot show

- Performance on unseen test songs: all dev sets were seen in earlier work, so this is a development claim.
- Which of jazznet or guitar caused an effect.
- That another ratio would fail.
- Anything about AAM, SECD or the student.

## 8. Steps for PhatLavar

**Done on 25 December 2026; do not run t02 again.** Kept as a record.

1. Upload `runs/exports/f-aux-v1-inputs.zip` as a new Kaggle Dataset and keep it **PRIVATE**; it contains guitar audio and features. 29,443,742 bytes, sha256 `d11e923831a521170503411d81d7f3d331877642d69157b797b7023ba31a7d11`.
2. Import [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), keep the notebook private, attach the dataset, turn Internet on and select GPU T4.
3. Run every cell from top to bottom. The notebook prints progress, never a score.
4. Download `f-aux-v1-results.zip` and put it in `runs/imports/`.

**If the parity cell or another check before training fails:** stop and report the message.

**If a run stops:** run the export cell (it reports the missing runs and ends with an error on purpose), download the partial ZIP and report the message. To continue later, attach that ZIP together with the input dataset, use the same GPU type, write the cause in `RESTART_CAUSE` (for example `{"20261119/M": "Kaggle session ended"}`) and run all cells again. Finished runs are kept.

After the return, the results are scored once locally, and an independent verifier rescores them before any interpretation:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.score --root <extracted>/full --output <fresh json>
```

## 9. Checks before the run

- **Before the tag:** 473 tests, 0 failed, 2 skipped (the tag did not exist yet); `verify_structure` exit 0.
- **After the tag:** the main session ran the F-AUX and notebook-setup tests in a clean clone: 43 tests, 0 failed, 1 skipped (reported by the main session; no receipt).
- **Smoke:** the notebook's smoke and export cells ran on synthetic data on CPU, 12 runs plus the scorer.
- **Local parity:** difference 0.0, on the same machine only.

### NOT verified

This list dates from before the run. The current one is in [section 10](#not-verified-after-the-run).

- Kaggle parity, the song-cache rebuild there, GPU time and memory, and every real run.
- Why the local initial weights differ from B13's Kaggle hash. Song draws are equal.
- Whether the empty frames would have harmed N recall, and whether v1.0.1 changes any result. Frames with very little but nonzero chroma stay labelled.
- F's seed spread on the three-corpus recipe: only one seed exists.
- Whether tuning estimated from a 3 s clip is as stable as from a song.
- Licence and rights answers for the guitar set.
- The other open items in [section 14 of the locked note](#14-not-verified).

## 10. Results (25 December 2026)

**Primary, M (mixing): HARM. Secondary, P (clips first, then songs): PASS. Candidate: none; P is an exploratory lead.** The result-verifier confirmed both verdicts.

All 12 runs finished on Kaggle with no stopped run: longest 654 s, total 7,169 s. Parity there passed (largest difference 1.0e-5, at most 1e-4 allowed), and so did the input check. Results ZIP: `runs/imports/f-aux-v1-results.zip`, 398,587,622 bytes, sha256 `c743d62ece977660ed3e912ed934ed24486c192542b98fa5b4f868fdbb205199`. Verdict commit: `af2c6be`.

### Scores

Percent, mean of 3 seeds, selected checkpoints:

| Measure | C0 | C1 | M | P |
|---|---|---|---|---|
| **Billboard dev Tetrads** | 49.74 | 50.24 | 49.37 | **51.40** |
| per seed (20261119 / 20 / 21) | 49.81 / 49.48 / 49.93 | 50.12 / 50.25 / 50.34 | 48.84 / 49.71 / 49.57 | 51.40 / 51.48 / 51.33 |
| GuitarSet Tetrads | 24.75 | 24.95 | 25.17 | 26.24 |
| SWD Tetrads | 49.40 | 50.93 | 53.13 | 55.19 |
| Billboard `maj` recall | 77.72 | 77.96 | 77.31 | 77.27 |
| Billboard `min` recall | 49.73 | 51.73 | 52.94 | 54.47 |
| Billboard dominant-7 recall | 3.90 | 5.84 | 11.73 | 17.21 |
| Tetrads over 7/maj7/min7 time | 1.97 | 2.94 | 5.79 | 8.65 |
| **Billboard N recall** | 52.58 | 50.81 | **27.73** | 51.79 |

**Replication:** C0 at seed 20261119 scores 49.812, against 49.801 for the earlier F run. The flag (0.5) is not raised.

### Gates

| Rule | M | P |
|---|---|---|
| E1, against C1 (at least +1.0, all seeds above 0) | −0.863 **fail** | +1.168 pass |
| E2, against C0 (at least +1.0) | −0.369 **fail** | +1.663 pass |
| E3, 95% song interval above 0 | [−1.459, −0.230] **fail** | [0.585, 1.792] pass |
| G1 GuitarSet / G2 SWD (at least −1.0) | +0.42 / +3.73 pass | +1.49 / +5.79 pass |
| G3 `maj` / `min` (at least −3.0) | −0.41 / +3.21 pass | −0.45 / +4.74 pass |
| G4 dominant 7 / sevenths time (at least −1.0) | +7.83 / +3.82 pass | +13.31 / +6.69 pass |
| G5 N recall (at least −3.0) | **−24.84 fail** | −0.79 pass |
| **Verdict** | **HARM** | **PASS** (secondary) |

### Why M fails

M falls to HARM on guard G5 alone: N recall drops from 52.58 to 27.73. It fails in every seed, and 106 of 110 songs lose N time. Without G5 the verdict would be NO USEFUL GAIN, because E1, E2 and E3 also fail.

**Possible explanation, not established:** none of the auxiliary sources labels N, so in M every update also trains on clips that always name a chord. P ends with 2,000 updates on songs only, which do contain N. No test of this was run.

### How thin P's pass is

- E1 passes by 0.168 points above the +1.0 limit. Per seed: +1.288, +1.228 and +0.989.
- Without song 0533, the mean is 0.9997, just below the limit.
- 71 songs go up, 37 go down and 2 are equal (P against C1, averaged over seeds).

### Limits

- P was the secondary arm, so its pass is a lead, not a candidate F.
- All dev sets were already seen in earlier work. This is a development result, not test performance.
- P makes 2,500 weight updates against 2,000 for C1. The gain is not shown to come from the data alone.
- The effects of jazznet and guitar are not separated, and other ratios were not tried.
- min7 and maj7 recall stay about 0 in every arm: at most 0.69 and 0.06 in any run.

### NOT verified after the run

- A replay of the GPU training.
- The initial weights: an attempt to recreate them on CPU did not match.
- The song caches built on Kaggle.
- There is no `result-verification.json`, because the verifier was told not to edit reports. Its checks: archive, pins and pairing; checkpoint selection; rescoring from the raw annotations, equal to `verdict.json`; and a CPU replay of the 12 selected checkpoints (2 of 3,529,776 frames differ).

### What the locked table says next

- **M is HARM:** the mixed clips are dropped. Stage 2 may run arm A (AAM) only, and only with PhatLavar's go and download approval.
- **P passes and M does not:** P is an exploratory lead and needs its own confirmation protocol.

**Followed up on 25 December 2026:** the confirmation protocol for P, [F-AUX-v2](F_AUX_V2.md#11-results-25-december-2026), was LOCKED by PhatLavar, run and verified. P is not confirmed (verdict SCHEDULE) and is not a candidate. The AAM download stays unauthorized.

## Appendix A: locked protocol v1

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-faux-v1.md` (sha256 `7ac4570144982d82e92b54401e5000caaff4521a8b7cf5444423d90485c6bec7`). Only the title line is dropped and heading levels are shifted. Section 5 is amended by appendix B.

**Status: LOCKED for stage 1, see the end. Stage 2 (AAM) is not authorized.** Written 2026-12-24 by protocol-designer.
Tags: [M] measured in this repo, [A] arithmetic from measured figures, [E] estimate, [?] not verified.

#### 1. Question and anti-claim

**Question.** Does adding audited auxiliary clips to F's training improve chord recognition on real songs, with NNLS24, the BTC architecture and the N + 12 x 14 vocabulary unchanged? Is it better to mix the clips into song batches, or to train on them first and then on songs?

**Anti-claim to rule out.** "The new data helped", when the gain really comes from more training windows per run, from less song data being seen, from a lucky seed, or from a shift toward common chords that hides a loss elsewhere.

**Prior evidence.** No auxiliary training of F has been run (`docs/baselines/F_AUXILIARY_DATA_PLAN.md`). A null result is quite possible: see section 11.

#### 2. Plan in stages

| Stage | Question | Data | New download | Opens when |
|---|---|---|---|---|
| **1** | Do single-chord clips and short progressions help, and which training path is better? | jazznet + isolated-guitar-chords (both on disk) | none | this note is locked |
| **2** | Do synthetic songs (AAM) help? | one AAM ZIP (1,000 songs) | 14.71 GB | stage 1 is verified and valid, **whatever its result**, and PhatLavar says go |
| 3 | More AAM, other ratios, held-out claim | - | - | new protocol only |

Stage 1 cannot answer the AAM question, and a stage 1 failure says nothing about AAM: single chords and full synthetic songs are different kinds of data. The 20 AAM mixes on disk are too few to answer it, so they are not used.

#### 3. Arms

Every arm sees the **same song windows in the same order** within a seed: 2,000 updates x 16 windows (GuitarSet/SWD/Billboard 4/4/8). Auxiliary data is **added**, never swapped in.

| Arm | Extra windows | Total windows | Role |
|---|---|---|---|
| **C0** | none | 32,000 | fresh control: F's recipe |
| **C1** | 4 per update, replayed songs (4/4/8 proportions, separate random stream) | 40,000 | **compute control**: same extra work, no new data |
| **M** | 4 per update: 3 jazznet + 1 guitar | 40,000 | path (a), mixing. **Primary treatment** |
| **P** | 500 updates x 16 windows (12 jazznet + 4 guitar) first; then C0's recipe exactly | 40,000 | path (b), pretrain then fine-tune. Secondary |

- **P uses the same 8,000 auxiliary windows as M**, taken from the same stream in order, so M and P differ only in schedule. P pretrains at constant 1e-4; the optimizer is reset before fine-tuning. No checkpoint is selected during pretraining. P makes 2,500 weight updates against 2,000 for C1; this is a known difference.
- **Why M first:** one schedule, one selection and a direct pair with C1. P needs extra choices (length, learning rate, reset) and may forget the clips during fine-tuning. P shares the session because it costs about 0.6 GPU-h and no extra visit. It cannot rescue a failed M.
- **Loss for C1 and M:** `L = 0.8 x CE(songs) + 0.2 x CE(extra)`, each averaged over its own labelled frames. 0.2 equals the 4-of-20 window share. This fixes the influence directly; otherwise it would drift with how many frames of a clip carry a label.
- **Caps:** all auxiliary data at most 20% of the loss; guitar at most 1 of every 4 extra windows (one player, major/minor only).

**Stage 2 arms.** `A` = AAM in all 4 extra slots. `ALL` = 2 AAM + 1 jazznet + 1 guitar, run **only if M passed stage 1**. Same loss, seeds and rules as M. C0 and C1 are reused only if source hashes, torch version and GPU type match; otherwise they are rerun.

#### 4. Fixed recipe

| Item | Value | Source |
|---|---|---|
| Model | BTC, 8 layers, hidden 128, 4 heads, 24 inputs, 170 outputs | B13 F |
| Window | 108 frames = 10.03 s | B13 F |
| Optimizer | Adam 1e-4, betas 0.9/0.98, eps 1e-9; halved after half the run, quartered after three quarters | `btc-b11-guitarset-batch16.json`, `training/loop.py` |
| Normalization | F's existing single mean/std (GuitarSet + SWD train), **not refitted** | T1 pins |
| Seeds | 20261119, 20261120, 20261121; paired across all arms | S2a |
| Checkpoint selection | every 100 updates, earliest strict maximum of the GuitarSet/SWD dev average | B13 F |
| Augmentation, early stopping, HMM | none; scores use F's direct output | B13 F |

#### 5. Data and splits

| Set | Use |
|---|---|
| GuitarSet players 00-03 (240), SWD fold 0 train (38), Billboard `train_labeled` (367) | song training |
| GuitarSet player 05 (60), SWD dev (10) | **checkpoint selection**, plus harm guards |
| **Billboard dev (110)** | **the claim**; never used for selection |
| GuitarSet player 04, Billboard test, Billboard `train_hidden`, any other frozen test | **not opened** |
| Auxiliary sets | training only; no validation split, **never scored** |

All dev sets were seen in earlier work, so any result is a **development** claim. The GuitarSet and SWD guards also pick the checkpoint, so they are slightly optimistic.

##### Auxiliary preparation

| Issue | Rule |
|---|---|
| Extraction | F's recipe: one clip at a time, 44.1 kHz, step 2048, **rollon 1**, then every second frame |
| jazznet masks | X where `range_excluded.csv` applies, before onset, or below -40 dB; also X for any chord with a note above MIDI 104, because NNLS gives F little or nothing there |
| jazznet hours | **7.10 to 8.14 h** labelled after both audit masks [A: 6.64 + 1.49 h after silence, minus at most 1.04 h range]; the MIDI 104 cap lowers this. The implementer reports the exact figure |
| Same audio, different labels | drop **every** clip in such a group (1,602 groups, 3,439 chord clips [M]). F cannot learn two answers for one sound |
| Same audio, same labels | keep one copy |
| Progression clips (about 10 s) | one clip per window |
| Short clips (jazznet chords 3.0 s; guitar about 5.0 s average) | join whole clips from the same source until the next no longer fits; chroma is joined **after** extraction. The packing is seeded once and identical for M and P |
| Why join | BTC has no padding mask, so a 3 s clip alone would be about 70% empty input |
| Padding, X, silence | ignored by the loss (-100). **Silence never becomes N**: the clips do not annotate "no chord" |
| AAM time not supported by its chord/bass tracks (18.40% [M]) | X, using the v1.2.2 rule. No song is dropped: the bad time is masked wherever it occurs |
| AAM labels | full 170-class loss. The audit found hidden sevenths in 0.10% of time, so "major" really means a plain major triad |

**Input check before training (no score).** Per source: share of labelled frames, seconds per chord type, windows, and chroma level after normalization. Stop and report if a value is non-finite, or if a source's median frame peak falls outside the 1st-99th percentile of song training frames.

#### 6. Does this teach F to drop sevenths?

| Source | Direction of the push |
|---|---|
| jazznet | **the opposite**: about 78% of its labelled time is 7, maj7 or min7, before masks and de-duplication [A from `labels.json`]. Risk: calling plain chords sevenths |
| guitar | toward major/minor; capped at about 5% of the loss |
| AAM (stage 2) | **toward major/minor; the real risk**, at up to 20% of the loss |

F is already near the floor: on Billboard dev, recall is 2.84% for dominant 7 and 0 for min7 and maj7 [M, seed 20261119]. A recall guard alone therefore cannot show much harm, so G4 below adds a second measure. None of the three sources labels N, hence G5.

#### 7. Metrics and decision rule

**Primary:** Billboard dev Tetrads (share of time with the full chord right, sevenths included).
**Primary contrast:** M - C1. **Required companion:** M - C0.
**Smallest effect worth having:** **+1.0 point**, the margin already used in S1.

| Check | Rule (points; mean of 3 paired seeds) |
|---|---|
| E1 | M - C1 >= +1.0, and above 0 in all 3 seeds |
| E2 | M - C0 >= +1.0 |
| E3 | 95% interval of M - C1 lies above 0. Average each song's correct and total seconds over seeds, then resample the 110 songs 10,000 times (seed 20261119) |
| G1, G2 | GuitarSet Tetrads and SWD Tetrads: each at most 1.0 below C0 |
| G3 | Billboard recall of `maj` and of `min`: each at most 3.0 below C0 |
| G4 | Billboard dominant-7 recall at most 1.0 below C0, **and** Tetrads over reference 7/maj7/min7 time at most 1.0 below C0 |
| G5 | Billboard N recall at most 3.0 below C0 |

| Verdict (apply in this order) | Rule |
|---|---|
| INVALID | a pin, pairing or finite-value check fails, or runs are missing |
| HARM | M - C1 <= -1.0, or any of G1-G5 fails |
| PASS | E1, E2, E3 and all guards hold |
| COMPUTE-ONLY | E2 holds, M - C1 < +1.0, and C1 - C0 >= +1.0 |
| NO USEFUL GAIN | everything else, including a gain between 0 and +1.0 |

- P gets the same table with P in place of M, labelled **secondary**. If both pass, keep M unless P - M >= +1.0.
- E3 covers song variation only. Seed variation is shown by the three seed values, their SD and a t-interval (3 seeds make it wide), report only.
- Report only: Root, MajMin, Triads, Sevenths, recall and predicted share for all 14 qualities, last-checkpoint scores, selected update.
- **No extra seeds, ratio changes or longer runs after seeing results.**
- Flag, not a gate: C0 at seed 20261119 should be within 0.5 of the earlier 49.80. Its runner is new.

#### 8. Cost

| Item | Stage 1 | Stage 2 |
|---|---|---|
| Download | **0** | `0001-1000-audio-mixes.zip`, Zenodo 5794629, **14,710,551,938 bytes** [M] |
| Audio on disk | jazznet archives 2.29 GB [M], guitar 1.03 h | not kept after extraction |
| Feature cache | under 0.1 GB [A] | about 0.3 GB [A] |
| Extraction CPU | about 0.3 h jazznet + 0.03 h guitar [A], plus launch overhead for about 10,000 small files [?] | about 0.5 h [A], plus download, unzip and decode [?] |
| GPU per run | C0 about 9 min [M: 537 s for B13 F]; C1, M, P about 11 min each [A: x 40/32] | A, ALL about 11 min each [A] |
| GPU total | 12 runs, **about 2.1 h** [A] | A: 0.6 h; + ALL: 1.1 h; + rerun controls: 2.1 h [A] |
| Smoke, song-cache rebuild, export | about 1 h [E] | about 1 h [E] |
| **Sessions for PhatLavar** | **1 GPU session** | **1 CPU + 1 GPU session** |
| Hard cap | 45 min per run, 5 GPU-h total | 45 min per run, 5 GPU-h total |

Stage 1 extraction can run locally through WSL, so it needs no Kaggle visit. If WSL output does not match Kaggle, it becomes one extra CPU session.

**How much AAM.** Zenodo sells it only in 1,000-song ZIPs, so one ZIP is the practical minimum. The closest paper used just 192 AAM songs. One ZIP gives about 42 h, or about 15,000 windows [A], while arm A draws 8,000. **A second ZIP is therefore pointless at this budget.** Ask for more only if A passes **and** a later protocol draws more than about 15,000 AAM windows. The other two ZIPs are 14.73 and 14.78 GB.

#### 9. Order, stop rules and outcomes

1. Implementer builds the auxiliary cache and a new runner; reports the input check and counts. Training code is tested on CPU.
2. Parity: extract the 10 jazznet and 10 guitar audit probes in WSL and in the notebook at rollon 1; maximum absolute difference at most 1e-4. This is also the first rollon-1 run on jazznet.
3. PhatLavar runs one notebook: checks, parity, smoke, then seed by seed C0, C1, M, P.
4. An independent verifier rescores before any interpretation.

**Stop** on a hash mismatch, failed parity, non-finite loss, differing initial weights or song draws within a seed, or a reached cap. Finished runs are kept. A partial matrix gives no verdict. A stopped run restarts from zero, only after its cause is recorded.

| Stage 1 result | Next |
|---|---|
| PASS | keep M as a **candidate** F; stage 2 may include `ALL` |
| COMPUTE-ONLY | the clips are not the reason; propose a longer-training protocol for F |
| NO USEFUL GAIN | close "single-chord clips at 20%"; no sweep. Stage 2 stays available |
| HARM | drop the clips, record which guard failed; stage 2 runs `A` only |
| P passes, M does not | exploratory lead; needs its own confirmation |

Stage 2: PASS makes A (or ALL) the candidate; otherwise stop auxiliary data for F and keep the current F. No result replaces the frozen F + HMM teacher automatically.

**What the result cannot show:** performance on unseen test songs; which of jazznet or guitar caused a stage 1 effect; that another ratio would fail; anything about SECD or the student.

#### 10. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason |
|---|---|---|---|
| **F-AUX-D1** | Order of stages | clips first, AAM second | the clips are already on disk, so the first answer needs no download |
| **F-AUX-D2** | Mixing or pretraining | mixing is the main test; pretraining runs beside it | mixing is simpler to judge, and the second test adds about half an hour |
| **F-AUX-D3** | Second control (C1) | yes | without it, "more training" could look like "better data" |
| **F-AUX-D4** | Share of auxiliary data | 20% of the loss; guitar at most a quarter of that | enough to matter while real songs stay in charge |
| **F-AUX-D5** | What counts as success | +1.0 point on 110 Billboard dev songs, 3 seeds, all guards | smaller gains are hard to tell from luck and not worth the added complexity |
| **F-AUX-D6** | Same sound, two labels | drop them all | contradictory answers only confuse F; the cost is losing some rare chords |
| **F-AUX-D7** | AAM's doubtful time | ignore those moments, keep the songs | removes the doubtful labels without discarding good music |
| **F-AUX-D8** | AAM amount | one ZIP, stage 2 only | it already holds more music than one run would use |
| **F-AUX-D9** | Guitar set with unanswered rights questions | use for internal research only; do not redistribute it, and recheck before releasing any model | the author has not answered; removing it later means retraining |
| **F-AUX-D10** | Held-out test after a pass | decide later, in a separate protocol | clean test songs are scarce and can be used only once |

#### 11. Literature

| Source | Read | Effect on the design |
|---|---|---|
| arXiv 2512.22621 (thesis, pop + generated audio) | contents and pp. 32-34 only | adding synthetic data left pop accuracy at 62.1 -> 62.1 and sevenths at 64.4 -> 64.6; min7 recall rose 13%. No meaningful overall gain. Hence the cheap first stage and per-quality reporting |
| arXiv 2508.05878 (AAM) | via a page extraction, not directly | Billboard -> +AAM with NNLS chroma: MajMin 77.55 -> 80.23, but only 76.39 after also adding Winterreise. Major/minor vocabulary only, so it **says nothing about sevenths**. Used 192 AAM songs |
| arXiv 2602.19778, 2610.15356 | search summary only | none |

No novelty claim; no novelty check was run. Skill used: `experiment-plan` (its paper-output files were not created, by role rule).

#### 12. Assumptions

| ID | Choice | Basis |
|---|---|---|
| A1 | Margins +1.0 and 3.0, the 0.2 weight, 4 extra slots, 500 pretraining updates | set in advance by judgement; none comes from auxiliary results |
| A2 | 3 seeds are enough for +1.0 | in S2a the student's paired gains varied by about 0.2 across seeds; F may vary more (0.67-1.77 SD in the frontend repeats) |
| A3 | Joining clips is acceptable | creates artificial chord changes, but each frame keeps its own correct label |
| A4 | F's normalization suits clips | tested by the input check |
| A5 | 2,000 updates suffice for M | F's budget; convergence unproven |

#### 13. Implementer inputs and blockers

| Input | State |
|---|---|
| `data/raw/aux/jazznet/archives/` (chords, progressions-small, midi, metadata) | present |
| `reports/aux-audit-v1.2.1/jazznet/range_excluded.csv`, `reports/aux-audit-v1.1/jazznet/leakage.json` | present |
| `data/raw/aux/isolated-guitar-chords/`, `reports/aux-audit-v2/isolated-guitar-chords/clips.csv` | receipt and report present; audio path not checked |
| `data/processed/whole-record-nnls1/full/{guitarset,swd,billboard}` | metadata present |
| F's training runner | **not on `main`**; only at tag `legacy/pre-refactor-2026-12-11`. A new runner is needed; `acr/experiments/s2a/run.py` is the closest template |
| AAM mixes | not downloaded; stage 2 only |

`src/acr/data/chroma.py` must stay byte-identical (`docs/EXPERIMENTS.md`), so the auxiliary cache needs its own module. No tracked path segment may be named `aux`. The transform hash differs only by line endings between Windows and Linux; pin the LF form.

**Blockers to drafting: none. Blockers to running: lock, new runner, parity check.**

#### 14. NOT verified

- No code, extraction, training or score was run for this note. `git status` could not be run (no shell); the session snapshot was clean at `3a7d9fa`.
- Rollon 1 on jazznet and AAM; WSL/Kaggle parity; clip loudness against F's normalization.
- Exact jazznet hours, windows and chord types left after all masks and de-duplication.
- Global tuning estimated from a 3 s clip may be less stable than from a song.
- The MIDI 21-104 NNLS range comes from an earlier note, without a receipt.
- All run times for C1, M and P; launch overhead; Kaggle disk, quota and Zenodo speed for a 14.7 GB file; whether single songs can be fetched from the ZIP.
- F's seed spread on the three-corpus recipe: only one seed exists.
- 2,980 of 3,000 AAM mixes have never been opened.
- Licence and rights answers for the guitar set.

#### Lock

LOCKED by PhatLavar on 2026-12-24 ("Duyệt, khóa đi"), for stage 1 with F-AUX-D1 to F-AUX-D6 and F-AUX-D9 as recommended. This authorizes the code, the local feature extraction, commit, tag, push and the stage 1 notebook, which PhatLavar runs. F-AUX-D7 and F-AUX-D8 (AAM) wait for stage 2, which needs its own go and download approval. F-AUX-D10 waits for a pass. No step may need PhatLavar to listen or check by hand.

## Appendix B: locked amendment v1.0.1

Copied word for word from `.claude/handoff/01-protocol-designer-faux-v1.0.1.md` (sha256 `e3009ffc8f6fe58a8c48b5f64136e02119b26dea73db14598ad4a004df66e6c8`). Only the title line is dropped and heading levels are shifted.

Amends F-AUX-v1 (`01-protocol-designer-faux-v1.md`, sha256 `7ac4570144982d82e92b54401e5000caaff4521a8b7cf5444423d90485c6bec7`). Written by the main session on 2026-12-25. Everything not named here is unchanged.

**Why.** The first cache build showed that 17,889 of 254,438 labelled jazznet frames (7.03%, 0.462 h) and 2 of 40,028 guitar frames have an all-zero chroma vector. About three quarters lie after the last sound of a chord. F would be taught to name a chord when its input is empty. Section 5 says silence is ignored by the loss, but defines it only by the -40 dB level mask.

**Rule.** In the auxiliary cache (jazznet and guitar), a stride-2 frame whose 24 raw chroma values (before normalization) are all exactly 0 gets the label -100. It never becomes N.

**Unchanged.**
- The chroma values, clip selection, clip order, packing and windows. The mask is applied after packing, so jazznet keeps 5,183 windows and guitar 734, and a clip left without any label stays in its window as unlabelled input.
- Song data (GuitarSet, SWD, Billboard), dev sets, arms, seeds, loss weights, metrics, guards and the decision rule.
- The source audio and annotation files.

**Checks before the tag.** The chroma arrays, offsets and windows equal the first build; only labels at all-zero frames differ (17,889 jazznet, 2 guitar); every window keeps at least one label; the input check passes again.

**Not blind to the data, blind to results.** The rule was written after seeing the input statistics and before any training or score.

**NOT verified.** Whether these frames would have harmed N recall, and whether the rule changes any result. Frames with very little but nonzero chroma stay labelled.

#### Lock

LOCKED by PhatLavar on 2026-12-25 ("Đồng ý, khóa v1.0.1").
