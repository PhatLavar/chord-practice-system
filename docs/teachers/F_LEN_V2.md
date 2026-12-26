# F-LEN-v2: does teacher F gain from 16,000 instead of 8,000 updates?

[Tiếng Việt](F_LEN_V2-VIE.md)

**Status (26 December 2026): locked, implemented, locally checked, pending Kaggle. No training has run and there is no result.** Protocol LOCKED by PhatLavar on 2026-12-26, copied in full in the [appendix](#appendix-a-locked-protocol-v2). The design is not blind: it was written after seeing all [F-LEN-v1 results](F_LEN_V1.md#12-results-26-december-2026), on the same 110 songs.

**What stays the same:** the teacher in use is the frozen F + HMM. The base recipe for later data comparisons is F-LEN-v1's L8 (8,000 updates), unless this study's verdict says otherwise.

| Item | Path |
|---|---|
| Config | [f-len-v2.json](../../configs/teachers/f-len-v2.json) |
| Notebook | [t05_f_len_16k.ipynb](../../notebooks/teachers/t05_f_len_16k.ipynb), pinned to tag `exp/f-len-v2` (`94ce7f7`) |
| Code | [f_aux package](../../src/acr/experiments/f_aux/__init__.py), scorer [length_v2.py](../../src/acr/experiments/f_aux/length_v2.py) |
| Receipt | [setup-verification.json](../../reports/teachers/f-len-v2/setup-verification.json) |
| Tests | [test_f_len_v2.py](../../tests/test_f_len_v2.py), [test_matrix_f_len_v2.py](../../tests/test_matrix_f_len_v2.py) |

## 1. Questions

1. **Length. This decides the base recipe.** Does F trained for 16,000 updates beat 8,000 by a useful amount?
2. **Early stopping. Report only.** If training had stopped by a fixed rule, how many Billboard points would be lost, and how many updates saved?

Songs, input, architecture and chord vocabulary are unchanged. There are no clips, no AAM and no pretraining.

## 2. Why now

- In F-LEN-v1 each doubling helped, by less each time: L4 − C0 +2.26 and L8 − L4 +1.61 points on Billboard dev Tetrads. L8 became the base, "not shown to have converged". If gains keep shrinking at that rate, the next doubling gives about +1.1 (estimate).
- L8's selection score is flat after update 4,800. Yet its last checkpoint beat the selected one on Billboard by 0.35 on average (seed interval [0.04, 0.65]), so the selection score may miss a late gain. The selection rule still does not change: switching to the last checkpoint after seeing this would be tuning.
- Early stopping is already half in use. The best checkpoint is kept, but training never stops early.

## 3. The two lengths

Each arm is one continuous run without a restart. The learning-rate schedule stretches with the length.

| Arm | Updates | Learning rate 1e-4 | 5e-5 | 2.5e-5 | Checks | Passes over the training windows: GuitarSet / SWD / Billboard |
|---|---|---|---|---|---|---|
| **L8** (today's base, trained again as the control) | 8,000 | 1–4,000 | 4,001–6,000 | 6,001–8,000 | 20, every 400 | 43 / 49 / 8 |
| **L16** | 16,000 | 1–8,000 | 8,001–12,000 | 12,001–16,000 | 20, every 800 | 86 / 98 / 16 |

- Both arms have exactly 20 chances to be selected, under the same rule.
- Arms of a seed share the initial weights, and L16's first 8,000 batches are L8's.
- "Length" means updates **and** the stretched schedule. The study cannot separate them.

**Six new seeds:** 20290110, 20290120, 20290130, 20290140, 20290150, 20290160; 12 runs in total. They are never pooled with F-LEN-v1's seeds.

## 4. Data used and data kept sealed

Unchanged from F-LEN-v1. The claim is on Billboard dev (110 songs). Checkpoints are selected on GuitarSet player 05 and SWD dev.

**This is one more reuse of the same 110 exposed songs**, after F-AUX-v1, F-AUX-v2 and F-LEN-v1, so luck with these songs can repeat.

**Nothing protected is opened.** Billboard `train_hidden`, Billboard test and GuitarSet player 04 stay sealed. The AAM download is not authorized.

## 5. How the length is decided

Primary measure: Billboard dev Tetrads (share of time with the full chord right), F's direct output without the HMM, mean of 6 paired seeds. The only primary contrast is **L16 − L8**.

| Check | Rule |
|---|---|
| E1 | selected checkpoint: L16 − L8 at least +0.5 |
| E2 | 95% song interval of L16 − L8 above 0 |
| E3 | **last** checkpoint: L16 − L8 at least +0.25 |
| Guards | the table below, L16 against L8 |

F-LEN-v1's rule "above 0 in all 6 seeds" is dropped: with v1's seed spread, a true gain of 1.0 would pass it only 67% of the time.

| Guard, against L8 | Limit in points | Fails by noise alone, if nothing truly changed |
|---|---|---|
| GuitarSet Tetrads, SWD Tetrads | each at most 1.0 lower | about 0% |
| `maj` recall, `min` recall | each at most 3.0 lower | about 0% |
| dominant-7 recall | at most 1.0 lower | 31% |
| Tetrads over 7/maj7/min7 time | at most 1.0 lower | 15% |
| N ("no chord") recall, selected checkpoint | at most 3.0 lower | 18% |
| N recall, last checkpoint | at most 3.0 lower | 4% |
| false N (chord time called N) | at most 1.0 higher | about 0% |

The noise figures come from v1's L8 − L4 seed spread. Together they give roughly 45% if N and sevenths vary independently. This matters less than it looks: with no true change, L8 stays anyway. If L16 really gains, dominant 7 will probably rise too, which leaves mainly the N guards, about 20%.

| Verdict, in this order | When | Base recipe |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict; v1's L8 stays |
| LONGER IS WORSE | L16 − L8 at most −0.5 | L8 |
| **LONGER HELPS** | E1, E2, E3 and all guards hold | **L16**, still "not shown to have converged" |
| NOT ADOPTED: GUARD | E1–E3 hold, a guard fails | L8. Name the guard and its false-alarm rate. Do not call L16 harmful if only dominant 7, sevenths time or an N recall guard fails |
| NO USEFUL GAIN | everything else | L8. Do not call F converged if the song interval still reaches +0.5 |

**What the test can miss.** E2 is in practice the stricter check: L16 needs an observed gain of about +0.65. Chance to pass, before guards (normal approximation from v1's spread):

| True gain | E1 alone | E1 and E2 |
|---|---|---|
| 0 | 3% | 1% |
| 0.5 | 50% | 29% |
| 0.8 | 87% | 71% |
| 1.0 | 97% | 90% |

**A true gain of about 0.5 to 0.7 will probably be missed**, by E2 or by a noisy N guard. L8 would then stay the base although F may still be mildly undertrained. The locked note names this as its greatest risk.

**Report only:** v1's overfitting flag per arm, seed intervals, results without the most influential song, all v1 metrics, and both arms' selection scores at updates 800 and 4,000. The two recipes are identical up to 4,000, so a gap there is numerical noise.

After results: no extra seeds, lengths, schedules, margins or patience values, and no rescue by the last or the stopped checkpoint.

## 6. Early stopping: recorded, never applied

Every run trains to its full length. The runner only records where the rule would have stopped and keeps the checkpoint it would have returned. **This part cannot change the length verdict.** If the scorer cannot reproduce a stop record from the run's history, only this part becomes void.

**Rule:** after the first learning-rate cut, stop at the 4th check in a row without a new best selection score, and return the best checkpoint so far. Checks before the cut do not count, because v1's score was already slowing there (39.9 at 3,200, 40.2 at 4,000) and rose after the cut (42.1 at 4,800). The earliest possible stop is check 14 of 20, so at most 30% can be saved.

The rule applied to v1's 18 curves; "lost" is in points of the selection score:

| v1 arm | Mean stop, share of the length | Lost, mean | Lost, worst seed |
|---|---|---|---|
| C0 | 92% | 0.32 | 1.09 |
| L4 | 99% | 0.00 | 0.00 |
| L8 | 88% | 0.03 | 0.17 |

**The rule does not find the right length by itself.** The learning-rate schedule stretches with the maximum, so the stop moves with it. The rule only trims the end.

Measured per arm and seed:

| Quantity | Meaning |
|---|---|
| Updates used until the stop | the saving |
| Loss: full-run selected − stopped, Billboard dev Tetrads | what the rule costs in our recipe; exactly 0 when both return the same checkpoint |
| Hidden cost: last − stopped, Billboard dev Tetrads | late gain that the selection score misses; reported, does not decide |
| Guard metrics, stopped against full-run selected | whether a chord type or N suffers |

| Outcome, in this order | When |
|---|---|
| COSTS POINTS | in either arm: mean loss above 0.25, or one seed above 1.0, or a mean guard metric beyond the limits of section 5 |
| SAFE, SAVES LITTLE | in either arm: less than 10% of the updates saved on average |
| **USABLE** | otherwise |

USABLE would allow the rule only in a long **single** training, such as a final teacher, with the maximum fixed at the base length. It is never allowed in data comparisons, where the arms need equal updates. The practical value is small: at most about 8 minutes of a 26-minute L16 run (estimate). Six seeds without a loss would still allow a loss in up to about 4 of 10 runs.

## 7. What the result can and cannot support

- **LONGER HELPS would support:** 16,000 updates, with their stretched schedule, improve F by a useful amount on these 110 songs.
- **No verdict can show:** performance on new songs; whether the updates or the schedule caused a gain; convergence at 16,000; the best length in between; whether a learning rate driven by the plateau would work; anything about AAM, the HMM or the student.

## 8. After the verdict

**Whatever the verdict, there is no 32,000-update study before AAM.** The next step is the AAM protocol at the base length named above. That protocol is not written or approved, and the AAM download is not authorized. If L16 is adopted, each AAM run takes about 1.6 times as long.

**The frozen F + HMM teacher does not change.** F-LEN-v1's [three conditions](F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) for replacing it still apply. The representative model is fixed now: L16 at seed 20290110 if L16 is adopted, otherwise v1's L8 at seed 20280110.

## 9. Cost and stopping

- **Cost (estimates):** one GPU session, about 4.2 GPU-hours for 12 runs plus about 1 hour of preparation and export. An L8 run took 958 s on average in v1; an L16 run should take about 1,570 s.
- **Hard caps:** 45 minutes per run and 6 GPU-hours in total, stopped runs included. This leaves room for two restarted seeds.
- **Stop** on a hash mismatch, a failed song check, non-finite loss, broken pairing or a reached cap.
- Runs go seed by seed (L8, then L16). If a run stops, **the unfinished seed restarts whole**. A partial matrix gives no verdict.

## 10. Steps for PhatLavar

1. Create a new **private** Kaggle notebook by importing [t05_f_len_16k.ipynb](../../notebooks/teachers/t05_f_len_16k.ipynb).
2. Turn Internet on and select one GPU T4. **Attach nothing** and upload nothing. Results of older studies are ignored if attached.
3. Run every cell from top to bottom. The notebook prints progress and remaining time, never a score.
4. Download `f-len-v2-results.zip` and put it in `runs/imports/`.

Nothing has to be listened to or checked by hand.

**If a check before training fails:** stop and report the message.

**If a run or the session stops:**

1. Run the export cell. It lists the missing runs and ends with an error on purpose. Download the partial ZIP and report the message.
2. In the next session, attach that ZIP and select the same GPU type.
3. Write the cause for the unfinished seed in `RESTART_CAUSE`, for example `{20290120: "Kaggle session ended"}`.
4. Run all cells again. Seeds with both runs finished are kept. The unfinished seed starts again from L8, and its earlier time still counts toward the 6 GPU-hours.

After the return, the results are scored once, only when all 12 runs exist. An independent verifier rescores them before any interpretation:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.length_v2 --root <returned>/full --output reports/teachers/f-len-v2/verdict.json
```

## 11. Locked decisions

All ten were locked as recommended.

| ID | Decision |
|---|---|
| **FLEN2-D1** | Arms L8 and L16, 20 checks each |
| **FLEN2-D2** | Six new seeds |
| **FLEN2-D3** | Pass rule: mean +0.5, song interval above 0, last checkpoint +0.25; no "all 6 seeds" rule |
| **FLEN2-D4** | Guard limits stay as in v1; say "not adopted" instead of "harmful" when only a noisy guard fails |
| **FLEN2-D5** | No 32,000-update study before AAM, whatever the result |
| **FLEN2-D6** | Early-stopping rule: 4 checks without a new best, counted after the first learning-rate cut |
| **FLEN2-D7** | "Usable" means at most 0.25 lost on average and 1.0 in any seed, with at least 10% saved; only for single long trainings |
| **FLEN2-D8** | Total GPU cap 6 hours |
| **FLEN2-D9** | No sealed songs are opened |
| **FLEN2-D10** | Representative model: L16 at seed 20290110 if adopted, otherwise v1's L8 at seed 20280110 |

## 12. Readings of the locked note

The implementer reports no deviations. Where the note left room, the config's `implementer_readings` fix the meaning before any result. The main ones:

- A value exactly at +0.5, +0.25 or a guard limit passes. L16 − L8 = −0.5 is LONGER IS WORSE.
- "The song interval still reaches +0.5" means that its upper end is at or above +0.5.
- In NO USEFUL GAIN, failed guards are listed but do not change the verdict.
- The limits of the early-stopping part are strict: exactly 0.25, 1.0 or 10% does not trip them.
- A check counts for early stopping after update 4,000 (L8) or 8,000 (L16). If the rule never fires, or fires at the last check, 0% is saved.
- Shared draws are checked by hash at update 8,000, before the first update and again by the scorer.
- At updates 800 and 4,000 only the GuitarSet/SWD selection score, the training loss and the weight hash are saved; Billboard Tetrads are not available there.

## 13. Checks so far

- **Implementer, before the commit** ([receipt](../../reports/teachers/f-len-v2/setup-verification.json)):
  - Full suite 561 run, 0 failed, 2 skipped because the tag did not exist yet; `verify_structure` exit 0.
  - The rule reproduces all 18 stops of the locked note. On CPU, the weight hashes at every check are equal with the stop record on and off.
  - The new code reproduces v1's draw hash for L8 at seed 20280110. Rescoring the 18 returned F-LEN-v1 runs gives v1's `verdict.json` again, byte for byte. Only the implementer reports this repeat.
  - Smoke: the notebook's input, smoke and export cells ran on synthetic data on CPU, 12 runs plus the scorer. The run cell was executed with a stand-in for training.
  - Local song check: pass. The local Windows song cache does not have the same hash as F-LEN-v1's Kaggle cache; this is a report, not a gate.
- **Main session, on `94ce7f7`** (reported by the main session; no receipt):
  - Full suite, 45 modules: 561 run, 0 failed, 0 skipped, 529 s in 5 parallel workers.
  - Clean clone at the tag, `test_f_len*.py`: 52 run, 0 failed.
  - The stop rule equals a second, separately written version on v1's 18 curves and on 20,000 random curves.
  - `verify_structure` exit 0; every hash in the receipt matches.

### NOT verified

- The GPU runs, their time and memory; L16's run time and scores.
- Equal weights with the stop record on and off on a GPU.
- Whether Kaggle rebuilds the same song cache again.
- The scorer on real runs of this study, including real stopped timelines.
- The size of the results ZIP with the extra stopped checkpoints.
- Kaggle session limits and remaining GPU quota.

## 14. Results

Not run yet.

## Appendix A: locked protocol v2

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-flen-v2.md` (sha256 `9600459eb91082de4aba94787c9aed4bfe5fa9f0f0d4517936a90bb738cca974`). Only the title line is dropped and heading levels are shifted.

**Status: LOCKED, see the end. Opening protected data is not authorized.** Written 2026-12-26 by protocol-designer.
Everything not named here is inherited from F-LEN-v1 (`docs/teachers/F_LEN_V1.md`, tag `exp/f-len-v1`).
Tags: [M] measured, [A] arithmetic from measured figures, [E] estimate, [J] judgement.

**This design is not blind.** It was written after seeing all F-LEN-v1 results, on the same 110 songs. The limits below are fixed before any F-LEN-v2 run. F-LEN-v1's verdict is not reopened.

#### 1. Questions and anti-claims

1. **Length (decides the base recipe).** Does F trained for 16,000 updates beat 8,000 by a useful amount?
2. **Early stopping (report only).** If training had stopped by a fixed rule, how many Billboard points would be lost and how many updates saved?

**Anti-claims for question 1.** 16,000 looks better only because of (a) more chances to be selected, (b) a few songs, (c) one lucky checkpoint in an overfitting run, or (d) a trade against "no chord" (N) or sevenths.

#### 2. What is known

- F-LEN-v1: L4 - C0 = +2.26 and L8 - L4 = +1.61 on Billboard dev Tetrads [M]. L8 is the base, "not shown to have converged". If gains keep shrinking at that rate, the next doubling gives about +1.1 [E].
- L8's selection score is flat after update 4,800, but its last checkpoint beat the selected one on Billboard by 0.35 on average, seed interval [0.04, 0.65] [M]. **The selection score may miss a late Billboard gain.** Selection still does not change: switching to "last" after seeing this would be tuning.
- **Early stopping is half in use:** the best checkpoint is kept, but training never stops early. The first BTC baselines did stop, with patience 10 epochs and an LR cut whenever validation fell (`docs/baselines/B1_BTC_PROTOCOL.md`). That was GuitarSet only, with CQT input.

#### 3. Arms

Each arm is one continuous run without a restart. The LR schedule stretches with the length.

| Arm | Updates | LR 1e-4 | LR 5e-5 | LR 2.5e-5 | Checks | Passes over train windows: GuitarSet / SWD / Billboard [A] |
|---|---|---|---|---|---|---|
| **L8**, fresh control | 8,000 | 1-4,000 | to 6,000 | to 8,000 | 20, every 400 | 43 / 49 / 8 |
| **L16** | 16,000 | 1-8,000 | to 12,000 | to 16,000 | 20, every 800 | 86 / 98 / 16 |

- Arms of a seed share initial weights, and L16's first 8,000 draws are L8's.
- "Length" means updates **and** the stretched schedule; the study cannot separate them.
- **Six new seeds: 20290110, 20290120, 20290130, 20290140, 20290150, 20290160.** They share no generator with earlier studies [A] and are never pooled with v1.
- Data, claim set (Billboard dev, 110 songs) and selection (GuitarSet player 05 and SWD dev) are unchanged. No clips, no AAM. **`train_hidden`, Billboard test and GuitarSet player 04 stay sealed.**

#### 4. Decision rule for the length

Billboard dev Tetrads, direct output (no HMM), mean of 6 paired seeds. The only primary contrast is **L16 - L8**.

| Check | Rule |
|---|---|
| E1 | selected checkpoint: L16 - L8 >= +0.5 |
| E2 | 95% song interval of L16 - L8 above 0 (v1's method) |
| E3 | last checkpoint: L16 - L8 >= +0.25, half of E1's margin as in v1 [J] |
| Guards | v1's limits, now against L8: GuitarSet and SWD Tetrads -1.0; `maj` and `min` recall -3.0; dominant 7 and sevenths time -1.0; N recall selected -3.0 and last -3.0; false N +1.0 |

**"Above 0 in all 6 seeds" is dropped.** With v1's seed SD of 0.66, a true gain of 1.0 would pass it only 67% of the time. E2 protects against a few lucky songs, and per-seed values are reported.

**E2 is in practice the stricter check.** In v1 the L8 - L4 interval reached 0.66 points below its mean, so L16 needs an observed gain of about +0.65 [A]. Chance to pass, before guards [A, normal approximation]:

| True gain | E1 alone | E1 and E2 (observed about +0.65) |
|---|---|---|
| 0 | 3% | 1% |
| 0.5 | 50% | 29% |
| 0.8 | 87% | 71% |
| 1.0 | 97% | 90% |

**Guards are noisy.** Chance that each fails by noise alone, if nothing truly changed, from v1's L8 - L4 seed spread [A]:

| Dominant 7 | N, selected | Sevenths time | N, last | All others |
|---|---|---|---|---|
| 31% | 18% | 15% | 4% | about 0% |

Together that is roughly 45% if N and sevenths vary independently. It matters less than it looks: with no true change, L8 stays anyway. If L16 really gains, dominant 7 will probably rise too, as in both earlier doublings (+10.5 and +11.5), leaving mainly the N guards, about 20%. **The limits stay as they are** (FLEN2-D4).

| Verdict, in this order | When | Base recipe |
|---|---|---|
| INVALID | a pin, pairing or finite-value check fails, or a run is missing | no verdict; v1's L8 stays |
| LONGER IS WORSE | L16 - L8 <= -0.5 | L8 |
| **LONGER HELPS** | E1, E2, E3 and all guards | **L16**, still "not shown to have converged" |
| NOT ADOPTED: GUARD | E1-E3 hold, a guard fails | L8. Name the guard and its false-alarm rate. Do not call L16 harmful if only dominant 7, sevenths time or an N recall guard fails |
| NO USEFUL GAIN | everything else | L8. Do not call F converged if the song interval still reaches +0.5 |

**Report only:** v1's overfitting flag per arm (last at least 1.0 below selected while training loss still falls), seed t-intervals, results without the most influential song, all v1 metrics, and both arms' selection scores at updates 800 and 4,000. Their recipes are identical up to 4,000, so any gap there is numerical noise.

##### Exit, fixed now

**Whatever the verdict, there is no 32,000-update study before AAM.** The next step is the AAM protocol at the base length above, which needs its own approval; the AAM download is still not authorized. Adopting L16 makes each AAM run about 1.6 times as long [A]. The frozen F + HMM teacher does not change; v1's three conditions for replacing it still apply.

#### 5. Early stopping (report only)

**It can never change the length verdict or rescue an arm.** Every run trains to its full length. The runner applies the rule online and keeps the checkpoint it would have returned, so that checkpoint is scored on Billboard too.

**Rule:** starting after the first LR cut, stop at the 4th check in a row without a new strict maximum of the selection score. Return the best checkpoint so far, from any phase.

**Why only after the first LR cut.** L16 spends 8,000 updates at full LR, where v1's curve was already slowing (39.9 at 3,200, 40.2 at 4,000). A plain rule could stop there and miss the rise that followed the cut in v1 (42.1 at 4,800). On v1's 18 curves both versions give identical stops, so nothing is tuned to a better result. The earliest stop is check 14 of 20, so **at most 30% can be saved**.

Applied to v1's curves [A, selection score only, all 18 recomputed by hand]; lost = points against the full run:

| Arm | Mean stop, share of length | Lost, mean / worst seed |
|---|---|---|
| C0 | 92% | 0.32 / 1.09 |
| L4 | 99% | 0.00 / 0.00 |
| L8 | 88% | 0.03 / 0.17 |

**This rule does not find the right length.** The LR schedule stretches with the maximum, so the stop moves with it; the rule only trims the tail. Finding a length by itself would need an LR driven by the plateau, a different recipe and out of scope.

**Measured per arm and seed:**

| Quantity | What it answers |
|---|---|
| Updates used until the stop | the saving; a stop at the last check saves nothing |
| **Loss:** full-run selected - stopped, Billboard dev Tetrads | what the rule costs in our recipe |
| **Hidden cost:** last - stopped, Billboard dev Tetrads | late gain that the selection score misses |
| Guard metrics: stopped against full-run selected | whether a chord type or N suffers |

The loss is exactly 0 whenever both runs return the same checkpoint, as in 5 of 6 L8 seeds in v1. It therefore cannot reveal the late gain of section 2; only the hidden cost can. The hidden cost is reported but does not decide, because our recipe does not return the last checkpoint either.

| Outcome, in this order | When |
|---|---|
| COSTS POINTS | in either arm: mean loss above 0.25, or one seed above 1.0, or a mean guard metric worse than the section 4 limits |
| SAFE, SAVES LITTLE | in either arm: less than 10% of updates saved on average |
| **USABLE** | otherwise, so both arms pass both tests |

- The limits are judgements [J]: 0.25 is half of E1's margin, and 10% is two checks. L8 would have saved 12% in v1, so the saving test is close.
- **USABLE allows** the rule only in a long **single** training, such as a final teacher, with the maximum fixed at the base length. **Never in data comparisons**, where arms must have equal updates.
- The practical value is small: the maximum saving is about 8 minutes of a 26-minute L16 run [E].
- Six clean seeds would show only that losses are not common: a loss in up to about 4 of 10 runs would still be possible [A].

#### 6. Code changes for the implementer

| Item | Change |
|---|---|
| `f_aux/run.py` | online stop record; at the stop, copy `best.pt` to a stopped checkpoint; after training, save its timelines if it differs from the selected one. `settings_for` takes its smoke ratio from arm C0, which no longer exists; the cap messages say "5 GPU-hour" in fixed text |
| `f_aux/protocol.py`, `score.py`, `export.py` | new locked constants and registration of the new study |
| New scorer | sections 4 and 5, reusing `length.py` and `confirm.py` helpers. It replays the stop from `history.json`; a mismatch voids only the early-stopping part, not the length verdict |
| New | `configs/teachers/f-len-v2.json`, notebook `t05`, tests, tag `exp/f-len-v2` |

**Before the tag:**

- The rule must reproduce these stops on the 18 curves in `reports/teachers/f-len-v1/verdict.json`, in seed order (stop > returned):

| Arm | 20280110 | 20280120 | 20280130 | 20280140 | 20280150 | 20280160 |
|---|---|---|---|---|---|---|
| C0 | 1900 > 1500 | 2000 > 2000 | 2000 > 2000 | 1500 > 1100 | 1600 > 1200 | 2000 > 2000 |
| L4 | 3800 > 3000 | 4000 > 3200 | 4000 > 3600 | 4000 > 4000 | 4000 > 3600 | 4000 > 3600 |
| L8 | 8000 > 8000 | 6400 > 4800 | 6400 > 4800 | 6400 > 4800 | 6800 > 5200 | 8000 > 6800 |

- A synthetic curve with a plateau at full LR must not stop before the cut. The smoke uses patience 1, so that the stopped path really runs.
- On CPU, weight hashes at every check are identical with the stop record on and off.
- The new code reproduces v1's draw hash for L8 at seed 20280110, and v1's scorer still reproduces v1's `verdict.json`.
- Tests cover the LR at each boundary, 20 checks per arm, the prefix hash at 8,000 and every verdict and outcome row.

#### 7. Cost

| Item | Value |
|---|---|
| L8 | 958 s mean, 965 s longest [M, v1] |
| L16 | about 1,570 s [E: 0.076 s per extra update, checks unchanged] |
| 12 runs | **about 4.2 GPU-hours**, 4.3 at v1's slowest pace [E], plus one short scoring pass for each stopped checkpoint that differs |
| Preparation and export | about 1 hour [E] |
| Work for PhatLavar | **1 GPU session, one notebook, no upload** |
| Caps | 45 minutes per run (unchanged); **6 GPU-hours in total**, stopped runs included |

The old 5-hour cap leaves about 47 minutes, enough for only one restarted seed (about 42 minutes); 6 hours leaves room for two. Runs go seed by seed (L8, L16). v1's mechanism for keeping finished seeds and restarting an unfinished one is reused.

#### 8. Stop rules and limits

v1's rules apply: a partial matrix is INVALID, scoring happens once after all 12 runs, and an independent verifier rescores.

**After results:** no extra seeds, lengths, schedules, margins or patience values, and no rescue by the last or the stopped checkpoint.

**The result cannot show:** performance on new songs; updates against the LR schedule; convergence at 16,000; the best length in between; whether a plateau-driven LR would work; anything about AAM, the HMM or the student. **Billboard dev is reused once more**, after F-AUX-v1, F-AUX-v2 and F-LEN-v1, so luck with these 110 songs can repeat.

#### 9. Decisions for PhatLavar

| ID | Decision | Recommendation | Reason |
|---|---|---|---|
| **FLEN2-D1** | Arms | L8 and L16, 20 checks each | one clear question, and no extra chances for the longer run |
| **FLEN2-D2** | Seeds | 6 new ones | the same precision as v1, in one session |
| **FLEN2-D3** | Pass rule | mean +0.5, song interval above 0, last checkpoint +0.25; no "all 6 seeds" rule | "all seeds" would reject a real 1-point gain a third of the time |
| **FLEN2-D4** | Guard limits | keep them, and say "not adopted" instead of "harmful" when only a noisy one fails | loosening limits after seeing data is worse than a false alarm, which only keeps the cheaper L8 |
| **FLEN2-D5** | Exit | no 32,000 study before AAM, whatever the result | stops an endless chain of doublings; the direction is data |
| **FLEN2-D6** | Early-stopping rule | 4 checks without a new best, counted after the first LR cut | avoids stopping before the LR cut that lifted the score in v1 |
| **FLEN2-D7** | When the rule is "usable" | loses at most 0.25 on average and 1.0 in any seed, saves at least 10%; only for single long trainings | cheap enough to be worth it, and it cannot make data comparisons unfair |
| **FLEN2-D8** | Total GPU cap | 6 hours | leaves room for two restarted seeds instead of one |
| **FLEN2-D9** | Sealed songs | open nothing | choosing a recipe does not justify spending songs that can be new only once |
| **FLEN2-D10** | Representative model | L16 at seed 20290110 if adopted; otherwise v1's L8 at seed 20280110 stays | avoids choosing the luckiest run later |

#### 10. Assumptions and risks

| ID | Point |
|---|---|
| A1 | L16 - L8 varies between seeds and songs about as L8 - L4 did |
| A2 | Time per extra update stays as in v1 |
| R1 | **Greatest risk: a real gain of about 0.5-0.7 will probably be missed**, by E2 or by a noisy N guard. L8 then stays the base although F may still be mildly undertrained |
| R2 | L16 sees GuitarSet and SWD about 86 and 98 times. Both also select the checkpoint, so overfitting may show only on Billboard |
| R3 | Most runs may return the same checkpoint with and without stopping, so the loss is measured on few real differences |

**Literature:** no source read, no novelty claim. **Skill used:** `experiment-plan`, for its claim and anti-claim checklist only; its own output files were not written.

#### 11. NOT verified

- No code, training or score was run; `git status` was not run (no shell). Arithmetic here was done by hand from `verdict.json` and `run.json`.
- L16's time, memory, spread and scores, and the size of its results ZIP (about 0.4 GB expected from v1).
- How often a plain rule would stop L16 before its LR cut; the concern comes from v1's curve only.
- Kaggle session limits and remaining GPU quota.

#### Lock

LOCKED by PhatLavar on 2026-12-26 ("Duyệt, khóa đi"), with FLEN2-D1 to FLEN2-D10 as recommended. This lock authorizes the code, tests, commit, tag, push and the notebook, which PhatLavar runs. It does not authorize a dataset download (AAM included), protected data or replacing the frozen teacher. No step may need PhatLavar to listen or check by hand.
