# AI handoff — Chord Practice System

**Read this first when joining or resuming the project.** This is the maintained context entry point for Codex, Claude or another assistant. It routes readers to protocols and evidence; it does not replace them.

Last updated: **1 January 2027**, Asia/Bangkok. S1 training baseline: `421d83d` (Input repair); initial implementation: `65ba0ea`. Step 0 F + HMM control: `e1a18c8` (lock re-attributed to PhatLavar, re-run and re-verified: `bcf1504`). S2a implementation: `e6a16d3` (lock re-attributed to PhatLavar, bank pins regenerated: `70622bd`). Refactor: notebooks pinned to tags `3208916`; shared modules (2a–2c) `1cc124a`; retirement and experiment packages (2d–2e) plus doc update (2f) `f19f4fb`. T1 frozen-teacher baseline: implementation `4e78cb2`, run outputs `8e7bf61`, verification `6c17fda`. S2a results: verifier `5887ca5`, verification `e2c34cb`, independent verification `4e9413d`. S2a one-shot test: implementation `aaaa6ea`, run outputs `6647e0d`, verification `66740e7`. Report outline: `docs/report/` (13 December 2026, docs only, commit `9927a6b`). S2b sketch: `docs/student/S2B_SKETCH.md` (13 December 2026, docs only, commit `cddcc83`); S2b D1 and costs list (13 December 2026, docs only). F auxiliary-data source survey (21 December 2026, docs only). AUX-AUDIT-v1: implementation and A0–A6 run `f7a54a4`, tag `exp/aux-audit-v1`. AUX-AUDIT-v1.1 (post-hoc amendment): implementation and A0–A6 run `9ec2d58`, tag `exp/aux-audit-v1.1`; a02 setup fix `ec32f44`; joint A7 merge `6bc0af8`. AUX-AUDIT-v1.2.1 (automated A8): implementation `768080e`, tag `exp/aux-audit-v1.2.1`, results `32e12a4`. AUX-AUDIT-v1.2.2 (AAM A4 correction): implementation `3194040`, tag `exp/aux-audit-v1.2.2`, results `494e6a7`. AUX-AUDIT-v2 (with v2.1): implementation `e3196b8`, tag `exp/aux-audit-v2`, results `2716ccd`, a03 manifest hash `ed7c6c1`, A7 import `e64f826`. AUX-AUDIT-v2.2 (SECD re-audit): implementation `709b975`, tag `exp/aux-audit-v2.2`, cap choice `4427855`, decision `8521fd7`. AUX-AUDIT-v2.3: implementation `e0a0750`, tag `exp/aux-audit-v2.3`, validation `9ef65e1`, decision `1346d92`. F-AUX-v1 stage 1: implementation `c1bc9d6`, tag `exp/f-aux-v1`, verdict `af2c6be`. F-AUX-v2: implementation `5202669`, tag `exp/f-aux-v2`, verdict `f4999ed`. F-LEN-v1: implementation `ce12cf3`, tag `exp/f-len-v1`, verdict `d4a6882`. F-LEN-v2: implementation `94ce7f7`, tag `exp/f-len-v2`, verdict `928cf7e`. F-AAM-v1: implementation `2b6d11f`, tag `exp/f-aam-v1-data`; data stage: first try `2383610`, passed and pinned `582acfc`, tag `exp/f-aam-v1`; verdict `7d242b3`. AUX-AUDIT-v3 (RWC-Pop): implementation `614f5a3`, tag `exp/aux-audit-v3`, decision `4cb28b6`. F-RWC-v1: implementation `e7bdae6`, data stage and pins `ccb89e0`, tag `exp/f-rwc-v1`, verdict `94a7fa6`. AUX-AUDIT-v4 (JazzSAMBA, BPSD v3): implementation `c92fb86`, tag `exp/aux-audit-v4`, results `9285d4d`. F-MIX-v1: implementation `045d3b4`, data stage and pins `21090b4`, tag `exp/f-mix-v1`, verdict `50d6aa9`.

## 1. Current state and next authorized action

**F-POP-V1: DATA STAGE COMPLETE, READY FOR KAGGLE, NO TRAINING RESULT (2026-12-30).** Does POP909-CL (906 pop songs as MIDI, rendered to audio by us) help teacher F as a first phase before real songs? [Protocol](docs/teachers/F_POP_V1.md) ([Vietnamese](docs/teachers/F_POP_V1-VIE.md)), LOCKED by PhatLavar, [config](configs/teachers/f-pop-v1.json), [receipts](reports/teachers/f-pop-v1). **It is the last data trial for F. The project teacher is still the frozen F + HMM.**

- **Data stage done** at `exp/f-pop-v1-data` (`88972f9`): 13 of 13 checks pass; 904 of 906 songs, 49.32 h, 18,511 windows. `sus2` passed narrowly (71.1% against 70%); `aug`, `dim7`, `hdim7` and `minmaj7` are X. Check 8's numbers are in `timing.json`, because the main receipt lost them.
- **Draws, not a result:** P hears fewer hours of `7`, `min7` and `maj7` than S, and more of `sus2`, `sus4` and `dim`.
- **Correction to the locked note, section 7:** the download does hold song titles; none matches a Billboard title, but only 4 are in Latin letters.
- **Stage 2, Kaggle, covered by the lock:** arms R (present recipe), S (longer, same data) and P (POP909-CL first); 6 seeds, 18 runs, about 8.6 GPU-hours (estimate).
- **Rule:** P − S and P − R at least +1.0 on sevenths at equal count, the song interval of P − S above 0, no overall loss, ten limits. `sus`, `dim` and `maj7` are only reported.
- **Chance of success is low:** below 1 in 10 if the gain is like earlier trials (estimate).
- **Not approved:** other downloads, uploading RWC or rendered audio, protected data, teacher replacement, any further data run for F.

**Next step: PhatLavar runs [t09](notebooks/teachers/t09_f_pop.ipynb) on Kaggle** with `runs/exports/f-pop-v1-inputs.zip` (141,491,173 bytes, **PRIVATE**) and puts `f-pop-v1-results.zip` into `runs/imports/` ([steps](docs/teachers/F_POP_V1.md#13-run-steps)). The notebook uses tag `exp/f-pop-v1`. **The run has not started (2026-12-31):** PhatLavar has a little over 4 GPU-hours left this week and waits for the weekly quota, expected around 2 January 2027.

**Order after that:** F-POP-v1's result, its verification, then T10.

**T10, TEACHER REPLACEMENT: LOCKED BY PHATLAVAR (2026-12-31), AMENDED (2027-01-01), CODE READY, CANDIDATE NOT RUN, NO RESULT.** May a newer F with its own HMM replace the frozen F + HMM? [Protocol](docs/teachers/T10_TEACHER_REPLACEMENT.md) ([Vietnamese](docs/teachers/T10_TEACHER_REPLACEMENT-VIE.md)), identity `t10-teacher-replacement-v1`. **The project teacher does not change now.**

- **One candidate, named by F-POP-v1's verified verdict:** ADOPT means arm P, seed 20330110; NOT ADOPTED means F-MIX-v1's arm R, seed 20320110. F-LEN-v1's L8 at seed 20280110 is superseded.
- **Protected data:** PhatLavar explicitly allowed ONE more opening of the 111 Billboard test songs, only for this comparison and only after the dev gate has passed. `train_hidden` and GuitarSet player 04 stay sealed.
- **Rule:** Tetrads at least +1.0 and sevenths at least +2.0, both intervals above 0; no clear loss in boundaries or common chord types. **The `maj` limit is 3.0:** the lock had relaxed it to 5.0, and amendment 1 (PhatLavar, 2027-01-01) took that back before any candidate score, because the 3.1-point gap behind it mixed two ways of counting; in one count it is 2.1. Both systems are counted with T1's comparison.
- **After REPLACE,** PhatLavar still gives the final yes. Every student of a new teacher is non-commercial and may claim no result on the 111 songs.
- **Code:** `src/acr/experiments/t10/`, [config](configs/teachers/t10-teacher-replacement-v1.json), committed in `32fba7b`, which still holds 5.0; amended config and tests follow and must be committed before any run.
- **The run waits** for F-POP-v1's verdict and for the verifier's file `reports/teachers/f-pop-v1/result-verification.json` ([run steps](docs/teachers/T10_TEACHER_REPLACEMENT.md#run-steps)). CPU only.

**IDEA, NOT LOCKED, NOTHING AUTHORIZED (PHATLAVAR, 2027-01-01): three phases for F,** single chords, then machine-made music, then real songs. [Page](docs/teachers/F_THREE_PHASE_IDEA.md) ([Vietnamese](docs/teachers/F_THREE_PHASE_IDEA-VIE.md)). Planning starts only after F-POP-v1's final result. It would reopen the stopping rule below, which only PhatLavar can do; not done. Do not design or run it now.

**F-MIX-V1: SONGS + RWC, VERIFIED; BPSD NOT ADOPTED; THE TEACHER DOES NOT CHANGE (2026-12-30).** Which data goes into teacher F's official training set? [Results, limits and locked protocol](docs/teachers/F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted) ([Vietnamese](docs/teachers/F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd)), [config](configs/teachers/f-mix-v1.json), [verdict](reports/teachers/f-mix-v1/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Official training set for F: songs + RWC-Pop, as in arm R.** Per update 16 song windows, 4 RWC windows and 4 replayed song windows, for 8,000 updates. It replaces "L8 on songs" as the data recipe; the training length stays L8's. It does not replace the teacher.
- **RWC:** R − C0 is +5.89 on sevenths at equal count (song interval [3.21, 8.79], +2.0 required) and +1.84 overall; all ten limits hold. R − C0 alone cannot separate RWC from eight extra windows; that rests on F-RWC-v1.
- **BPSD: closed for F.** RB − R is +0.88 (+1.0 required), song interval [−1.44, 3.26], and `min7` recall falls by 2.84 (limit 2.0). P1, P2 and P5 fail. The interval was wider than planned, so this is "no gain shown", not "BPSD does nothing". That does not reopen the decision.
- **No other ratio, mask, seed or training follows** from this study.
- **Candidate:** arm R, seed 20320110, update 8,000, state `00b4da46efa8…`, **non-commercial** (as is every student of it). It follows F-RWC-v1's candidate, which stays as a record. The [conditions for replacing the teacher](docs/teachers/F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) are not scheduled (since 2026-12-31 tested by T10, above).
- **Limit:** seventh study on the same 110 exposed songs; it says nothing about new songs.
- **NOT verified:** GPU training was not repeated; the effect with an HMM; chroma was not made again from audio ([list](docs/teachers/F_MIX_V1.md#not-verified)).

**Next step recorded then (since decided, 2026-12-30):** F-POP-v1, see above. Do not run t08 again.

**STOPPING RULE FOR F'S DATA (PHATLAVAR, 2026-12-30).** POP909-CL is the last data trial for F. If it helps, it joins the recipe; if not, the recipe stays songs + RWC-Pop, and no further data search or trial for F follows. Major, minor and dominant 7 must keep their present level. Then come the [three existing conditions](docs/teachers/F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) for a new teacher, including the recalibrated HMM; not scheduled yet (since 2026-12-31 locked as T10, above). F need not recognise `dim` or `sus` first. [Rule](docs/baselines/F_AUXILIARY_DATA_PLAN.md#stopping-rule-for-fs-data-phatlavar-30-december-2026) ([Vietnamese](docs/baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026)). Idea for the thesis, not authorized: [stage 1 without human labels](docs/student/S2B_SKETCH.md#14-later-idea-stage-1-without-human-labels-30-december-2026).

**Survey for `maj7`, `dim` and `sus` (2026-12-30), nothing admitted or downloaded:** no ready-made set with legal audio, real songs and many of these chords was found. First candidate for an audit is POP909-CL (MIDI and labels, MIT, no audio, would have to be rendered). [Survey](docs/baselines/F_AUXILIARY_DATA_PLAN.md#survey-for-maj7-dim-and-sus--30-december-2026) ([Vietnamese](docs/baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-tìm-maj7-dim-và-sus--30-december-2026)). PhatLavar chose it as the last data trial, see above.

**AUX-AUDIT-v4: BPSD v3 ADMIT; JAZZSAMBA INCONCLUSIVE; BOTH VERIFIED (2026-12-29).** Do their chord labels fit the audio, and are their sevenths really played? [Results, limits and locked protocol](docs/baselines/AUX_AUDIT_V4.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V4-VIE.md)), [config](configs/auxaudit/aux-audit-v4.json), [receipts](reports/aux-audit-v4). **The project teacher is still the frozen F + HMM.**

- **BPSD v3: admitted to the combined training (F-MIX-v1, above, which did not adopt it).** 124 of 127 recordings, all 32 works; 3.550 h with each work counted once, `7` 0.987 h; `maj7` masked. P1 88.2% (80% needed). A pass does not show that it helps F.
- **JazzSAMBA: not on the list, not rejected.** P1 by the pianist's notes 60.6% (70% pass, 50% fail); 45 songs, 2.056 h against 3.0 h needed.
- **JazzSAMBA's "together" songs:** the piano MIDI of all 25 runs on a wrong clock. Do not score them against their labels with a corrected clock before a new version is locked.
- **Reference check after the audit, no new verdict:** the P1 rule gives 86.9% on the hand-made jazz voicings of Chord-Jazzification. By the reading fixed beforehand this says nothing about whether 70% is fair for played jazz, so the limits stay and no v5 is drafted on this basis. Not independently verified ([details](docs/baselines/AUX_AUDIT_V4.md#reference-check-after-the-audit-29-december-2026)).
- **Known code fault, no effect on either verdict:** `v4_decide.collect`; fix before any reuse, but a change voids the receipts ([details](docs/baselines/AUX_AUDIT_V4.md#5-for-the-record)).
- **Datasets for F now (2026-12-30):** RWC-Pop is in F's official training set; BPSD v3 passed the audit but is closed for F; JazzSAMBA inconclusive. `maj7` is still the scarcest type.
- **NOT verified:** any benefit for F; whether the labels are musically right ([list](docs/baselines/AUX_AUDIT_V4.md#not-verified)).

**Next step recorded then (since decided, 2026-12-29):** the combined training is F-MIX-v1, run and verified, see above.

**DIRECTION FOR F'S TRAINING DATA (PHATLAVAR, 2026-12-29; CARRIED OUT IN F-MIX-V1, ABOVE).** The direction then: find and check more datasets first, then combine those that qualify and train together; RWC-Pop was not adopted yet, and L8 on songs was the base recipe meanwhile. [Decision and survey update](docs/baselines/F_AUXILIARY_DATA_PLAN.md#direction-and-survey-update--29-december-2026) ([Vietnamese](docs/baselines/F_AUXILIARY_DATA_PLAN-VIE.md#hướng-đi-và-cập-nhật-khảo-sát--29-december-2026)).

- **Audited since:** JazzSAMBA (CC BY-NC-SA 4.0) and BPSD v3 (CC BY 3.0), see AUX-AUDIT-v4 above.
- **Not usable now:** FaiSonic MMD, JAAH, JSIR, Jazz Trio Database.

**Next step recorded then (since done, 2026-12-29):** AUX-AUDIT-v4 is locked, run and verified, see above.

**F-RWC-V1: RWC HELPS, VERIFIED; ARM R IS A CANDIDATE ONLY, THE TEACHER DOES NOT CHANGE (2026-12-29).** Does RWC-Pop help teacher F to hear sevenths (`7`, `min7`, `maj7`)? [Results, limits and locked protocol](docs/teachers/F_RWC_V1.md#training-29-december-2026-rwc-helps-candidate-only) ([Vietnamese](docs/teachers/F_RWC_V1-VIE.md#train-29122026-rwc-helps-chỉ-là-ứng-viên)), [config](configs/teachers/f-rwc-v1.json), [verdict](reports/teachers/f-rwc-v1/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Main result:** compared at equal count (the other arm is made to say "seventh" as often as R), R gets 4.31 points more of the sevenths right than C1 (song interval [1.75, 7.17], +2.0 required, 6 of 6 seeds) and 4.83 more than C0. All ten limits hold.
- **Overall Tetrads:** C0 53.42, C1 53.32, R 55.22. Extra replay alone does not explain the gain: C1 − C0 is +0.62 on sevenths at equal count.
- **Where:** mostly `min7` (recall 11.00 / 15.29 / 30.02). `7` barely moves against C1 (+0.69), `maj7` has little data, and N recall swings by seed (−3.31 to +4.03 against C0).
- **Candidate then (kept as a record; followed by F-MIX-v1's):** arm R, seed 20310110, update 8,000, state `e6b822aa08aa…`, **non-commercial** (as is every student of it), kept apart from the current F. The [conditions for replacing the teacher](docs/teachers/F_RWC_V1.md#11-what-happens-next-fixed-now) are not scheduled.
- **Limit:** sixth study on the same 110 exposed songs, so promising on these songs only.
- **NOT verified:** GPU training was not repeated; starting-weight hashes differ between this PC and Kaggle, cause not proven ([list](docs/teachers/F_RWC_V1.md#not-verified)).

**Next step recorded then (since decided, 2026-12-29):** RWC-Pop was first held back, and is now in F's official training set through F-MIX-v1, see above. Do not run t07 again.

**AUX-AUDIT-v3: RWC-POP ADMIT, CANDIDATE ONLY, VERIFIED (2026-12-28).** Do RWC-Pop's chord labels fit its audio, and are its sevenths really there? [Results, limits and locked protocol](docs/baselines/AUX_AUDIT_V3.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V3-VIE.md)), [config](configs/auxaudit/aux-audit-v3.json), [decision](reports/aux-audit-v3/g-decision.json). **The project teacher is still the frozen F + HMM.**

- **Kept:** 94 of 100 songs, 6.103 h labelled, 1.780 h of sevenths, no chord type masked (minimums 50 songs, 3.5 h, 0.9 h).
- **Weak point:** `min7` and `maj7` rest on the MIDI files alone; the sound meter is valid only for `7`. Without these two types the outcome would not be ADMIT. Pitch passes with 82.56% (80% required).
- **For a training protocol:** P030, P031, P041, P061, P062 and P093 stay out; P096's move is doubtful; plain minor labels have a sounding seventh in the MIDI for 33% of their time ([list](docs/baselines/AUX_AUDIT_V3.md#6-what-a-training-protocol-must-know)).
- **Licence, CC BY-NC 4.0:** every model trained on RWC-Pop, and every student of such a model, is labelled non-commercial.
- **Protected data:** nothing is opened; `train_hidden`, Billboard test and GuitarSet player 04 stay sealed.
- **NOT verified by the audit:** any benefit for training F (tested since in F-RWC-v1, above); whether labels and MIDI were made independently ([list](docs/baselines/AUX_AUDIT_V3.md#not-verified)).

**Next step recorded then (since done, 2026-12-29):** the training protocol for F with RWC-Pop is F-RWC-v1, run and verified, see above.

**SEARCH FOR TRAINING DATA FOR F: REOPENED BY PHATLAVAR; RWC-POP DOWNLOADED AND AUDITED (ABOVE) (2026-12-28).** After F-AAM-v1, PhatLavar decided to keep searching for datasets for F. [Survey, decisions and limits](docs/baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--28-december-2026) ([Vietnamese](docs/baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-dataset-mới--28-december-2026)). **No training is authorized, and the project teacher is still the frozen F + HMM.**

- **What to look for:** diverse chord qualities first; single-chord audio is acceptable; audio is preferred.
- **NonCommercial licences are accepted** for this non-commercial research. A model that has seen RWC (CC BY-NC 4.0) must stay non-commercial under Creative Commons' cautious guidance, be labelled as such, and be kept apart from the current F. Not legal advice. Ukulele and Chords1217 stay rejected.
- **Best candidates, scored on metadata and labels only:** RWC-Pop 10 of 12 (100 pop songs, 6.78 h labelled, sevenths 29.7%), BPSD v3 9 (provisional), JazzSAMBA 8.
- **RWC-Pop labels:** downloaded and hash-checked, in `data/raw/aux/rwc-pop/` (ignored by Git).
- **RWC-Pop audio status, final:** downloaded and checked. 310 files with the labels and the MIDI, 4,078,785,359 bytes, all published hashes match.

A new training study needs its own protocol and approval.

**F-AAM-v1: RUN AND VERIFIED; VERDICT NO USEFUL GAIN; STUDY CLOSED, BASE RECIPE STAYS L8 ON SONGS (2026-12-28).** Do AAM's synthetic songs help teacher F on real songs? [Results, limits and locked note](docs/teachers/F_AAM_V1.md#training-28-december-2026-no-useful-gain) ([Vietnamese](docs/teachers/F_AAM_V1-VIE.md#train-28122026-no-useful-gain)), [config](configs/teachers/f-aam-v1.json), [verdict](reports/teachers/f-aam-v1/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Billboard dev Tetrads, 6 seeds, last checkpoint:** C0 (L8, songs only) 53.59, C1 (plus replayed songs) 53.79, A (plus AAM) 53.93. A − C1 +0.144 and A − C0 +0.344 (+1.0 required for both), song interval of A − C1 [−0.489, 0.828].
- **Limits:** two of nine fail. `min7` recall −6.08 (limit −2.0), down in all 6 seeds; time under sevenths −2.510 (limit −2.5), by 0.010, a coin toss. The verdict comes from E1 and does not depend on them. The verdict AAM HURTS does not apply. `min` recall rises by 5.83.
- **Data stage:** passed 8 of 8 steps on 2026-12-28 ([details](docs/teachers/F_AAM_V1.md#18-results)).
- **Exposure:** Billboard dev has now been used by five studies in this series, always the same 110 exposed songs. Nothing here is a claim about new songs.
- **Closed by the locked rules (FAAM-D9):** auxiliary data for F; no ratio sweep, second ZIP, extra seed or rescue by the selected checkpoint. Do not run t06 again. PhatLavar reopened the search for other data later the same day (above); the verdict and rules are unchanged.
- **Protected data:** nothing is opened; `train_hidden`, Billboard test and GuitarSet player 04 stay sealed.
- **NOT verified:** GPU training replay, starting weights, Kaggle song caches, session log ([list](docs/teachers/F_AAM_V1.md#17-not-verified)).

**HMM recalibration protocol: offered and not taken up on 2026-12-28; back in the plan since 2026-12-30, after the POP909-CL trial (stopping rule, above); NOT approved and not the next step.** Section 6 of the locked note names it: recalibrate the HMM for the new F, F-LEN-v1's L8 at seed 20280110, and compare it with the frozen F + HMM. It needs PhatLavar's own approval. **Update, 2026-12-31: approved in another form as T10, above, with a newer candidate.** The frozen F + HMM stays the project teacher ([details](docs/teachers/F_AAM_V1.md#next-step)).

**F-LEN-v2: RUN AND VERIFIED; VERDICT NO USEFUL GAIN; BASE RECIPE STAYS L8 (8,000 UPDATES), F NOT TO BE CALLED CONVERGED (2026-12-27).** [Results, limits and locked note](docs/teachers/F_LEN_V2.md#14-results-27-december-2026) ([Vietnamese](docs/teachers/F_LEN_V2-VIE.md#14-kết-quả-27122026)), [config](configs/teachers/f-len-v2.json), [verdict](reports/teachers/f-len-v2/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Billboard dev Tetrads, 6 seeds:** L8 (8,000 updates) 53.84, L16 (16,000) 54.08; 110 exposed songs only. L16 − L8 +0.239 (+0.5 required), song interval [−0.335, 0.859].
- **Guards:** all nine pass, `min` recall only by 0.09 points.
- **Late gain, observation only:** at the last checkpoint L16 is +0.87 above L8, in all 6 seeds. The locked rules forbid a rescue by the last checkpoint. `min` recall there is 51.60 against 55.66.
- **Early stopping, report only:** SAFE, SAVES LITTLE; fragile, not cleared for use.
- **Closed for this study by the locked rules:** extra seeds, lengths, schedules, margins or patience values. No 32,000-update study before AAM (FLEN2-D5). Do not run t05 again.
- **Representative:** still F-LEN-v1's L8 at seed 20280110 (superseded since 2026-12-31, see T10 above).
- **NOT verified:** GPU training replay, initial weights, Kaggle song caches, session log ([list](docs/teachers/F_LEN_V2.md#not-verified-after-the-run)).

**Next step recorded then (since done, 2026-12-27):** the AAM protocol at 8,000 updates with a fresh control is F-AAM-v1, run and verified on 2026-12-28, see above.

**F-LEN-v1: RUN AND VERIFIED; VERDICT LONGER HELPS, STILL IMPROVING; BASE RECIPE L8 (8,000 UPDATES), NOT SHOWN TO HAVE CONVERGED (2026-12-26).** [Results, limits and locked note](docs/teachers/F_LEN_V1.md#12-results-26-december-2026) ([Vietnamese](docs/teachers/F_LEN_V1-VIE.md#12-kết-quả-26122026)), [config](configs/teachers/f-len-v1.json), [verdict](reports/teachers/f-len-v1/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Billboard dev Tetrads, 6 seeds:** C0 (2,000 updates) 49.62, L4 (4,000) 51.87, L8 (8,000) 53.48; 110 exposed songs only. L4 − C0 +2.257, L8 − L4 +1.611, all guards hold.
- **Base recipe for later data comparisons: L8.** The AAM comparison with a fresh control at that length is F-AAM-v1, see above.
- **Limit for earlier studies:** F-AUX-v1 and F-AUX-v2 were compared with the 2,000-update recipe. Their results are not shown to hold for L8; their verdicts stay as recorded.
- **Weak spot:** N recall varies between seeds; two single seeds are more than 3 points below C0 at the selected checkpoint, not at the last.
- **Closed for this study by the locked rules:** extra seeds, lengths, learning-rate schedules or margins. Do not run t04 again.
- **Protected data:** nothing is opened; `train_hidden`, Billboard test and GuitarSet player 04 stay sealed.
- **Teacher:** replacing the frozen F + HMM still needs a check on unexposed songs (or PhatLavar's explicit choice to skip it), a recalibrated HMM and PhatLavar's decision. Representative then: L8, seed 20280110, superseded since 2026-12-31 by T10, above ([details](docs/teachers/F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher)).
- **NOT verified:** GPU training replay, initial weights, Kaggle song caches ([list](docs/teachers/F_LEN_V1.md#not-verified-after-the-run)).

**Next step recorded then (since done, 2026-12-27):** the run beyond 8,000 updates was studied in F-LEN-v2, run and verified, see above.

**F-AUX-v2: RUN AND VERIFIED; VERDICT SCHEDULE; CLIPS-FIRST PRETRAINING (P) NOT CONFIRMED, NO CANDIDATE (2026-12-25).** [Results, limits and locked note](docs/teachers/F_AUX_V2.md#11-results-25-december-2026) ([Vietnamese](docs/teachers/F_AUX_V2-VIE.md#11-kết-quả-25122026)), [config](configs/teachers/f-aux-v2.json), [verdict](reports/teachers/f-aux-v2/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Billboard dev Tetrads, 6 seeds:** P (clips first) 51.46, S (same schedule with songs) 50.74, C0 49.74; 110 exposed songs only.
- **"Not confirmed" is firm:** P − S is +0.721 against the required +1.0, and fails without any one seed or song.
- **The label SCHEDULE is not:** S − C0 is +1.0011, a margin of 0.0011. NOT CONFIRMED would also keep the current F.
- **F-AUX2-D5:** its condition, a pass, was not met. `train_hidden` stays sealed; there is nothing to ask about it now.
- **Closed for this study by the locked rules:** extra seeds, other pretraining lengths or clip ratios, changed margins. Do not run t03 again.
- **NOT verified:** GPU training replay, initial weights, Kaggle song caches ([list](docs/teachers/F_AUX_V2.md#not-verified-after-the-run)).

**Next step recorded then (since done, 2026-12-26):** the longer schedule on songs only was studied in F-LEN-v1, run and verified, see above.

**F-AUX-v1 STAGE 1: RUN AND VERIFIED; MIXING (M, PRIMARY) HARM, PRETRAINING (P, SECONDARY) PASS AS A LEAD ONLY; NO CANDIDATE (2026-12-25).** Teacher F trained with jazznet and isolated-guitar-chords. [Results, limits and locked notes](docs/teachers/F_AUX_V1.md#10-results-25-december-2026) ([Vietnamese](docs/teachers/F_AUX_V1-VIE.md#10-kết-quả-25122026)), [config](configs/teachers/f-aux-v1.json), [verdict](reports/teachers/f-aux-v1/verdict.json). **The project teacher is still the frozen F + HMM.**

- **Billboard dev Tetrads, 3 seeds:** C0 49.74, C1 50.24, M 49.37, P 51.40 (exposed dev sets, development claim only).
- **M: HARM** by guard G5, N recall 52.58 to 27.73. The mixed clips are dropped.
- **P: PASS**, +1.168 against C1 (limit +1.0) and +1.663 against C0. Thin: 0.9997 without song 0533; 2,500 weight updates against 2,000. An exploratory lead that needs its own confirmation protocol.
- **Stage 2 (AAM):** never approved under this protocol; replaced by F-AAM-v1, see above. SECD is on hold by PhatLavar's decision of 2026-12-24.
- **isolated-guitar-chords:** internal research only, rights questions unanswered; keep the Kaggle dataset and notebook private.
- **NOT verified:** GPU training replay, initial weights, Kaggle song caches ([list](docs/teachers/F_AUX_V1.md#not-verified-after-the-run)).

**Next step recorded then (since done, 2026-12-25):** the confirmation protocol F-AUX-v2 was locked, run and verified, see above.

**AUX-AUDIT-v2.2: SECD STRICT ADMIT-WITH-MASK, CANDIDATE, VERIFIED, WITH A KNOWN LABEL ERROR; v2.3 INCONCLUSIVE, NOTHING REMOVED (2026-12-24).** [Results, limits and locked protocols](docs/baselines/AUX_AUDIT_V2_2.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V2_2-VIE.md)), [config](configs/auxaudit/aux-audit-v2.2.json), [receipts](reports/aux-audit-v2.2). It supersedes v2 for SECD; v2's INCONCLUSIVE stays on record. Not blind.

- **Results (confirmation clips):** P1 97.73%, P4 96.10% / 94.03%, K4 200/200. 10,727 clips, 1.442 h with a 0.50 s cap; train side only, never for scoring F.
- **Known label error, caught by no gate:** at least 18 source notes sound 55–240 cents from their listed pitch, in at least 510 of 10,727 kept clips; P1 on those clips is 52.13% (development) and 66.67% (confirmation). Ad hoc check, cause unknown.
- **AUX-AUDIT-v2.3 (rule to remove those clips): INCONCLUSIVE, verified.** Its synthetic validation failed (false alarms 24 of 2,094 = 1.15%, at most 0.5% allowed), so SECD audio was not measured and nothing was removed ([details](docs/baselines/AUX_AUDIT_V2_2.md#7-follow-up-aux-audit-v23-inconclusive)). Known defect in `open_offsets` (`src/acr/data/auxaudit/source_pitch.py`): not fixed, fix before any reuse; it does not change the decision.
- **For later training:** only 0.335 h have the NNLS window fully inside the span.
- **NOT verified:** see [section 6](docs/baselines/AUX_AUDIT_V2_2.md#not-verified).

**Next step recorded then (since decided, 2026-12-24):** SECD is on hold and the training protocol F-AUX-v1 is locked, see above.

**AUX-AUDIT-v2: COMPLETE AND VERIFIED; ISOLATED-GUITAR-CHORDS ADMIT-WITH-MASK (CANDIDATE), SECD INCONCLUSIVE UNDER v2 (SUPERSEDED BY v2.2 ABOVE) (2026-12-24).** [Results, limits and locked protocols](docs/baselines/AUX_AUDIT_V2.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V2-VIE.md)), [config](configs/auxaudit/aux-audit-v2.json), [receipts](reports/aux-audit-v2). A7 passed on Kaggle, 10/10 clips for each dataset (import `e64f826`).

- **isolated-guitar-chords:** ADMIT-WITH-MASK, candidate only, 735 clips, 1.030 h. A4 is not applicable (never call it a pass).
- **SECD strict:** INCONCLUSIVE under v2, because control K4 was invalid (174/200 = 87.0%, needs 90%); no code error found. Superseded by v2.2 above.
- **Both:** train side only, never for scoring F.
- **For any later cache protocol:** the rollon 1 transform hash is `f93d582b…` on Kaggle (LF) and `a5c362ec…` in F's local caches (CRLF); only line endings differ, so a pin must allow for both.
- **NOT verified:** the items in [section 5](docs/baselines/AUX_AUDIT_V2.md#not-verified), including the A7 chroma values and extraction beyond the 10 clips.

**AUX-AUDIT-v1.2.1/v1.2.2: A8 PASS FOR AAM AND JAZZNET; AAM ADMIT, JAZZNET ADMIT-WITH-MASK, CANDIDATES ONLY; VERIFIED (2026-12-23).** [Results, limits and locked protocols](docs/baselines/AUX_AUDIT_V1_2.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V1_2-VIE.md)), [config](configs/auxaudit/aux-audit-v1.2.1.json), [receipts](reports/aux-audit-v1.2.1). An automated audio-pitch check replaced A8 listening. v1.2 stopped before its gate (jazznet MIDI goes up to 133); v1.2.1 excludes 1,766 of 18,571 jazznet segments (11.31 h to 10.27 h).

- **Results:** AAM 94.88%, jazznet 99.88% (threshold 80%; jazznet 90.06% if every excluded segment counts as a loss); no file or group flagged; all controls valid.
- **AAM:** **ADMIT**, full maj/min labels, no mask, candidate only. `aux-audit-v1.2.2` (LOCKED by PhatLavar 2026-12-23) corrected A4 by skipping the Demo mixdowns of 2,003 songs: 81.60% fit, 0.10% hidden extensions, verified ([details](docs/baselines/AUX_AUDIT_V1_2.md#correction-run-aux-audit-v122)). No rule changed; old receipts unchanged. For 18.40% of label time the chord and bass tracks do not support the label (unsupported, not wrong); leaving out or down-weighting it is an open option for the training protocol.
- **jazznet:** ADMIT-WITH-MASK, candidate only. Two masks: notes within MIDI 21–116; X before the onset or below −40 dB. `checks.json` names only the first. Splits must group by audio hash.
- **For the later training protocol (nothing decided or trained):** notes above about MIDI 104 give F no NNLS input; use one NNLS recipe (F used rollon 1, A7 rollon 0); clips of a single chord need a mixing or pretraining design with a control F ([section 6](docs/baselines/AUX_AUDIT_V1_2.md#6-notes-for-the-later-training-protocol-nothing-decided-nothing-trained)).
- **NOT verified:** A7 replay, full jazznet audio rescore (519 of 8,824 files done), absence of earlier unrecorded runs, Zenodo pages beyond the saved API JSON, the 2,980 AAM mixes.

**Direction confirmed by PhatLavar (2026-12-23):** teacher F keeps NNLS24 chroma and the agreed architecture; the work now is enough accessible datasets; the student is deferred. (F-AAM-v1 closed on 2026-12-28 without a gain; PhatLavar then reopened the search for data, see above.) [New dataset survey](docs/baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--23-december-2026): SECD strict and isolated-guitar-chords are now audited (AUX-AUDIT-v2 and v2.2, above).

**Standing rule (PhatLavar, 2026-12-23):** no step may need PhatLavar to listen or check by hand. What cannot be settled automatically is recorded as inconclusive.

### Previous state (22 December 2026, AUX-AUDIT-v1.1 joint A7)

**AUX-AUDIT-v1.1: JOINT A7 PASS FOR AAM AND JAZZNET, VERIFIED; A8 PENDING, NOTHING ADMITTED (2026-12-22).** [A7 results and limits](docs/baselines/AUX_AUDIT_V1_1.md#8-joint-a7-results-22-december-2026). 10/10 extractions per dataset, all frame differences 0; results ZIP sha256 `9fab6468ad70dd97ee1426155224714072e9a8823de58d51ef5f799cd8212204`; receipts merged in `6bc0af8`. NOT verified: chroma values and quality, the run's own flags and frame counts (chroma not returned, no Linux replay), self-reported commit and tools. The first Kaggle run of a02 failed in setup with no result; fixed in `ec32f44`, tag not moved, so use a02 from `main`, never the copy at the tag. **Constraint for any later training protocol:** A7 probed the base rollon-0 transform (`src/acr/data/nnls.py`), but the current teacher F (B13) was trained on rollon-1 caches (`src/acr/data/chroma.py`); fix one recipe across sources. Rollon 1 is untested on AAM and jazznet.

**AUX-AUDIT-v1.1 audit background (A0–A6 implemented and locally checked).** [Bilingual protocol and audit results](docs/baselines/AUX_AUDIT_V1_1.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V1_1-VIE.md)), [config](configs/auxaudit/aux-audit-v1.1.json), [setup receipt](reports/aux-audit-v1.1/setup-verification.json), reports in [reports/aux-audit-v1.1/](reports/aux-audit-v1.1). Post-hoc amendment of AUX-AUDIT-v1 that re-audits jazznet and Guitar-TECHS with new label and boundary rules under the unchanged v1 thresholds; LOCKED by PhatLavar on 2026-12-22 (D1–D7, D3 = (b) "agree"; handoff sha256 `8c71538e…cd6e`, pinned in the config with the v1 sha256). The v1 REJECTs stay recorded; no download. Commit `9ec2d58`, tag `exp/aux-audit-v1.1` (pushed). Main session: 278 tests OK (2 skipped before the tag; the pin tests pass after it), `tools/verify_structure.py` passes, v1 receipts and config unchanged. Mechanical statuses from the receipts: **jazznet A0–A6 pass** (J3 fresh probe 30/30; J4 all class D, R census 0); **Guitar-TECHS REJECT at A5′** (403/456 = 88.4%, threshold 90%); **AAM** C1a recomputed A5 identical to v1 (92.06%), its A7/A8 are part of the joint run (D5). The A8 session has 20 excerpts, not 30, because Guitar-TECHS failed. Implementer choices the protocol did not fix (J4 test written after looking at the 3 clips; G3 blocks by file order, with MIDI showing 12 chords per block for P1 and 13 for P2 against assumption V1, decision unchanged; numeral map reading; A4′ fit definition; gate placement; jazznet A8 pool) are in section 4 of the doc. Not gated: 1,602 groups of byte-identical jazznet chord clips carry different labels (doc section 5); relevant to any later training protocol. The v1.1 A0–A6 results have not been verified by the result-verifier.

**Superseded v1.1 next action, kept as a record; do not do the listening:** (1) answer A8 for the 20 excerpts: `runs/aux-audit-v1.1/listening/session/`, order in `reports/aux-audit-v1.1/listening-session.csv`; fill `answer` (agree / disagree / unsure) in `reports/aux-audit/aam/listening.csv` and `reports/aux-audit-v1.1/jazznet/listening.csv`, and explain every disagree in `note`; (2) rerun the merge with the same ZIP: `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage merge --results runs/imports/aux-audit-v1.1-nnls-probe-results.zip`; (3) check the `note` column by hand, because the locked rule fails A8 on <8/10 agree OR any unexplained disagree and the merge code checks only the count. Then the result-verifier (mode B) checks AAM (v1) and jazznet (v1.1) through A8. No admission, training, Guitar-TECHS v1.2 without a new reason, or download is authorized.

**AUX-AUDIT-v1 (2026-12-22; its AAM A7/A8 step is replaced by the joint v1.1 run above, decision D5; the v1 results stand).** **AUX-AUDIT-v1 IMPLEMENTED, LOCALLY CHECKED (2026-12-22; the A7/A8 pending notes in this block predate the joint A7 result above).** [Bilingual protocol and audit results](docs/baselines/AUX_AUDIT_V1.md) ([Vietnamese](docs/baselines/AUX_AUDIT_V1-VIE.md)), [config](configs/auxaudit/aux-audit-v1.json), [setup receipt](reports/aux-audit/setup-verification.json), per-dataset reports in [reports/aux-audit/](reports/aux-audit). Admission audit of AAM, jazznet and Guitar-TECHS for teacher F; protocol LOCKED by PhatLavar on 2026-12-21 (D1–D7 as proposed; handoff sha256 `6383ee3a…c1b1`, pinned in the config). Commit `f7a54a4`, tag `exp/aux-audit-v1` (pushed; a tag briefly mis-created on `207ef8f` was deleted locally and on the remote first). 14 files downloaded (4,639,465,041 B, MD5 14/14). Main session re-ran the full unittest suite (OK) and `tools/verify_structure.py` (exit 0). Mechanical statuses from the receipts: **AAM** A0–A6 pass, A4 MASK (hidden-extension rate 19.1% → root+triad-only loss), A7/A8 pending; **jazznet REJECT at A5** (probe boundary hits 58.3%, threshold 90%); **Guitar-TECHS REJECT at A4** (exact + superset 28.7%, threshold 80%). jazznet licence now verified as `cc-by-4.0` in its Zenodo record. The implementer declared added rules (AAM beat overrun; jazznet progression labels undeclared → OOV; Guitar-TECHS chromatic root rule, likely mismatching the data; jazznet clip-initial boundary) recorded as reported facts in section 4 of the doc; any rescue of a REJECT needs a separately approved protocol amendment. Nothing has been verified by the result-verifier. NOT verified: A7 NNLS on Kaggle, A8 listening, Kaggle upload.

**Superseded v1 next action, kept as a record; do not run a01:** PhatLavar runs A7 on Kaggle CPU (import `notebooks/auxaudit/a01_aux_nnls_probe.ipynb`, pinned to `exp/aux-audit-v1`; Input `runs/exports/aux-audit-v1-nnls-probe.zip`, sha256 `4b5b91f3468dbc981c875b76907a6e42b7004f275e99aaca9f2216f7863ad2a2`; CPU with Internet; download `aux-audit-v1-nnls-probe-results.zip`) and fills A8 (`answer` column of `reports/aux-audit/aam/listening.csv`, excerpts in `runs/aux-audit-v1/listening/aam/`). Then the result-verifier (mode B) checks A0–A8 and applies the locked decision rule. No admission, training, rescue of jazznet/Guitar-TECHS, or download for SECD/isolated-guitar-chords/CASD is authorized.

**F AUXILIARY-DATA SOURCE SURVEY (2026-12-21, docs only; its next step, the audit decision, was taken: see AUX-AUDIT-v1 above).** At PhatLavar's request, candidate chord datasets for expanding teacher F's training data were surveyed and scored (6 criteria × 0–2, approved by PhatLavar) in [F_AUXILIARY_DATA_PLAN.md](docs/baselines/F_AUXILIARY_DATA_PLAN.md#source-survey-and-scoring--21-december-2026) ([Vietnamese](docs/baselines/F_AUXILIARY_DATA_PLAN-VIE.md)). Shortlist for audit: AAM, jazznet, Guitar-TECHS (9 each), SECD, isolated-guitar-chords, CASD (evaluation only) (8 each); licence status marked per source (several NOT verified). No dataset admitted, downloaded or trained; not a locked protocol; S2b remains out of scope. **Next step: PhatLavar decides whether to audit the shortlist (AAM, jazznet, Guitar-TECHS first).** No admission, download or training is authorized. The report-writing step below is unchanged.

**S2b DECISION D1 (2026-12-13, docs only).** PhatLavar decided D1 of the [S2b sketch](docs/student/S2B_SKETCH.md): S2b is deferred to the graduation thesis (not part of the specialized-project report's experiments); it is still not authorized to start; D2–D10 remain open. Recorded in the sketch (EN + VIE) and report outline Chapter 7 (EN + VIE). PhatLavar's costs and prerequisites before S2b can run (download approval ~8 GB audio estimate + licence policy D3; Linux-only NNLS to solve; CPU pilot then lock; ~6 Kaggle GPU-h estimate; then verification and documentation) are in [S2B_SKETCH.md §13](docs/student/S2B_SKETCH.md#13-costs-and-prerequisites-before-s2b-can-run). Next step unchanged: PhatLavar writes the report.

**S2b SKETCH RECORDED (2026-12-13, docs only; S2b still not authorized).** At PhatLavar's request the S2b sketch (protocol-designer stage, gitignored handoff) is preserved in [S2B_SKETCH.md](docs/student/S2B_SKETCH.md) ([Vietnamese, complete](docs/student/S2B_SKETCH-VIE.md)) and summarized in Chapter 7.1 of the [report outline](docs/report/REPORT_OUTLINE.md) ([Vietnamese](docs/report/REPORT_OUTLINE-VIE.md)). Status: SKETCH, not locked; no download, training or lock performed. Content: Q1 domain (CC vs Billboard pool), Q2 scale at fixed budget (CC ladder 4.5/18/72 h), Q3 budget (optional); proposed `billboard-v2` split of the 146 `train_hidden` songs into 73 H-pool + 73 H-test; Billboard test not rescored; GuitarSet player 04 stays protected; licence recommendation CC BY/BY-SA/CC0 only (not legal advice); decisions D1–D10 pending. The sketch is NOT the locked protocol note recorded at `.claude/handoff/01-protocol-designer.md` by the T1/S2a/S2a-test configs. Plan-table status changes in the outline: S2b "sketched, not authorized"; soft/forward-backward targets "deferred (to S2c per the S2b sketch)". No code, config, notebook, test or report changed. **Next step unchanged: PhatLavar writes the report** (see below). No S2b download, training, split change or lock is authorized.

**REPORT OUTLINE CREATED (2026-12-13, docs only).** PhatLavar decided to write the specialized-project report (đồ án chuyên ngành): idea + small feasibility experiment + results + plans for the graduation thesis. Outline: [REPORT_OUTLINE.md](docs/report/REPORT_OUTLINE.md) ([Vietnamese, complete](docs/report/REPORT_OUTLINE-VIE.md)). Seven chapters plus a reproducibility appendix and a "claim → source file → commit" table. It adds no new result: every result statement is copied from the verified Step 0, T1 and S2a documents and receipts with a link; items not recorded before are labelled "proposed in this outline" (CRF/semi-CRF, deployment plan, more corpora/seeds); the student-versus-teacher Tetrads numbers are placed side by side and labelled NOT verified as a comparison. No code, config, notebook, test or report changed.

**Next step: PhatLavar's, by hand.** Write the report prose (probably in Vietnamese, from the VIE outline), choose the figures (λ curve, timelines 0010/1182, optional per-seed plot) and collect the references marked TODO. S2b planning remains PhatLavar's decision and is not authorized. No S2b download, extra training, further test scoring or re-run of `acr.experiments.s2a.heldout` or T1 is authorized.

### Previous state (13 December 2026, S2a one-shot test verified)

**S2a ONE-SHOT BILLBOARD TEST VERIFIED — CONFIRMED (b − a) (2026-12-13).** [Bilingual results, section 7](docs/student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026) ([Vietnamese](docs/student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)), [config](configs/student/s2a-test-scoring.json), [ledger](reports/student/s2a-pseudo-labels/test/test-ledger.json), [setup receipt](reports/student/s2a-pseudo-labels/test/setup-verification.json), [result receipt](reports/student/s2a-pseudo-labels/test/result-verification.json). Run `s2a-billboard-test-once-v1`, a held-out evaluation of the locked S2a adaptation (no training, CPU only), code `acr.experiments.s2a.heldout` on `main`. Protocol LOCKED by PhatLavar on 2026-12-12 with D1–D6 as recommended (handoff sha256 `8f9eb0d1…9f27`, pinned in the config): primary contrast b − a; CONFIRMED needs mean ≥ +0.3 and ≥ 2 of 3 seeds ≥ +0.3; Sevenths report-only; T1 test cache reused with hashes checked; main session runs once after PhatLavar's go; code on `main` with pins and a dev validity check. Commits: implementation `aaaa6ea`, run outputs `6647e0d`, verification `66740e7`.

- Order: clean tree at `aaaa6ea`; dev validity V passed (18/18 endpoints within 1.4e-14, dev gate PARTIAL) before the ledger; ledger opened once; 0 test files read before it; 111 test representatives scored; a second run is refused.
- Billboard test (111), 3 seeds, mean Tetrads: a 44.95, b 46.58, c 46.07, d 46.27, a+HMM 45.19, d+HMM 46.48 (report-only row).
- Primary b − a +1.63 (per seed +1.95 / +1.53 / +1.40, 3/3; bootstrap 95% CIs all above 0): **CONFIRMED**. Secondary: c − a +1.12, d − a +1.32, d − (a+HMM) +1.08 replicate (3/3 each); d − b −0.31 (0/3, CIs below 0) and d − c +0.20 (0/3) do not reach the margin. Dev b − a was +2.04.
- Allowed claim: frozen-F pseudo-labels improve the student on held-out Billboard test (111, one shot, 3 seeds). Not allowed: any segment-structure benefit (rejected on dev and test); generalization beyond Billboard test; claims from d+HMM/BF1/Seg/Sevenths; significance beyond the locked reading; any S2b decision.
- Teacher remains frozen B13 F + HMM (T1, λ 3.0344).
- NOT verified: GPU/CUDA replay; training and bank replay (earlier receipts); `references.json` against raw `full.lab`; the audit-hook access record (the run's own); V not re-run by the verifier; BTC architecture reused.

**Next actions recorded at that time (both PROPOSED; (a) since done: outline created in `docs/report/`, see above; (b) still open).**

- (a) Draft the specialized-project report outline in `docs/report/` (directory does not exist yet), following the evidence chain Step 0 → T1 → S2a dev → S2a test.
- (b) S2b planning is PhatLavar's decision; it is not authorized.

No S2b download, extra training, further test scoring or re-run of `acr.experiments.s2a.heldout` or T1 is authorized.

### Previous state (12 December 2026, S2a dev verified)

**S2a VERIFIED — PARTIAL on exposed Billboard dev (2026-12-12).** [Bilingual protocol and results](docs/student/S2A_INSTRUCTION.md#6-returned-results) ([Vietnamese](docs/student/S2A_INSTRUCTION-VIE.md)), [config](configs/student/s2a-pseudo-labels.json), [verifier receipt](reports/student/s2a-pseudo-labels/result-verification.json), [independent receipt](reports/student/s2a-pseudo-labels/independent-verification.json). Run `s2a-segment-structured-pseudo-labels-v1` (adaptation), executed on Kaggle (Tesla T4) at tag `exp/s2a-pseudo-labels-v1` (`3208916`). Commits: verifier `acr.experiments.s2a.verify` `5887ca5`, verification `e2c34cb`, independent verification `4e9413d`; both receipts report PARTIAL and agree on every check. Results ZIP sha256 `178d8258…5a85`, checkpoints ZIP `fa58b36b…389e` (local `runs/imports/`).

- Billboard dev (110), 3 seeds, mean Tetrads: a 46.36, b 48.40, c 47.93, d 48.18, a+HMM 46.58, d+HMM 48.50 (report-only control row, not a gate result).
- Gate: d − a +1.82 (3/3), d − (a+HMM) +1.60 (3/3) hold; d − b −0.22 (0/3) and d − c +0.25 (0/3) fail; b − a +2.04, c − a +1.58; guards pass (BF1 +2.46, GuitarSet drop −0.11, SWD drop −0.76); S1 replication flag not raised (0.005). Verdict **PARTIAL**.
- Allowed claim: pseudo-labels from frozen F improve the student on exposed Billboard dev by about 1.6–2.0 Tetrads, stable over 3 seeds. Not allowed: that the Viterbi/segment structure of the labels causes the gain (hard argmax labels b are slightly better than d in all seeds); anything beyond dev.
- Locked consequence: PARTIAL authorizes scoring Billboard test exactly once (a, b, c, d, all seeds) in a separate locked step that has **not been designed or run**. PhatLavar decides on S2b.
- Teacher remains frozen B13 F + HMM (T1, λ 3.0344).
- Per the [registry](docs/EXPERIMENTS.md), S2a banks and results validate only at tag `exp/s2a-pseudo-labels-v1`; the notebook is pinned to that tag.
- NOT verified: GPU training replay, bitwise CUDA reproduction, Kaggle feature bytes, `references.json` against `full.tar.xz`, terminal checkpoints, bootstrap intervals, per-quality recall; Billboard test not opened by either verifier.

**Next actions recorded at that time (both PROPOSED; (a) since done: designed, locked, run and verified as `s2a-billboard-test-once-v1`, see above; (b) still open).**

- (a) protocol-designer designs the one-shot Billboard test scoring of S2a (a, b, c, d, all seeds; confirm rule as locked). The design must handle validating the S2a bank and run identity from code on `main`, given that S2a banks and results validate only at tag `exp/s2a-pseudo-labels-v1`.
- (b) Draft the specialized-project report outline in `docs/report/` (directory does not exist yet).

No S2b download, extra training, test scoring before (a) is locked, or re-run of T1 is authorized.

### Previous state (11 December 2026, T1 verified)

**T1 FROZEN-TEACHER BASELINE VERIFIED — KEEP-HMM (2026-12-11).** [Bilingual protocol and results](docs/teachers/T1_FROZEN_TEACHER_BASELINE.md) ([Vietnamese](docs/teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)), [config](configs/teachers/t01-frozen-teacher-baseline.json), [setup receipt](reports/teachers/t01-frozen-teacher-baseline/setup-verification.json), [result receipt](reports/teachers/t01-frozen-teacher-baseline/result-verification.json). Run `t01-frozen-teacher-baseline-v1`, an adaptation; zero training, CPU only, no Kaggle step. Commits: implementation `4e78cb2`, run outputs `8e7bf61`, verification receipt `6c17fda`. Protocol locked by PhatLavar with D1–D8 as recommended (handoff sha256 `abfddf12…`; the committed config repeats D1–D8).

- **Teacher for the project: frozen B13 +Billboard F + HMM (Viterbi), λ = 3.0344 on Billboard** (3.034423828125, recomputed from train only). σ for the count-matched Gaussian control S1: 4.30517578125.
- Billboard test, 111 representatives, scored once (ledger, 111 `full.lab` members read). Tetrads / BF1@0.2 / Seg: A0 47.30/43.90/74.17, S1 47.50/40.60/75.32, H1 47.73/51.29/76.97.
- Gate: G1 ΔTet(H1 − A0) +0.42; G2 ΔBF1@0.2 +7.39 [paired 95% CI 5.82, 8.96], ΔSeg +2.81 (song-wise mir_eval Seg: +1.40, also passes); G3 vs S1 ΔBF1@0.2 +10.69, ΔTet +0.23. **KEEP-HMM**, the only matching row; verifier rescored independently (max |diff| 1.4e-13). Locked consequence: the premise of S2a arm d is supported; no S2a setting changes (D5: T1 did not consume S2a's test shot).
- Dev rows reproduce Step 0 (A0 49.80, H1 50.14 Tetrads). GuitarSet/SWD dev rows are selection-exposed, report only, NOT independently verified.
- The Step 0 doc now carries a dated correction: arXiv 2512.22621 uses a fixed self-transition probability (β = 0.15), not count matching; count matching is this project's adaptation. Step 0 results unchanged.
- NOT verified: GuitarSet/SWD numbers and λ/σ, λ-curve points and per-quality recall, independent BTC implementation, re-audit of the content-equivalent cache decision, process-level proof of no earlier test read, GPU replay. One frozen F, one seed.

**Next actions recorded at that time (both PROPOSED; (a) since done: S2a ran on Kaggle, the verifier was written and S2a verified, see above; (b) still open).**

- (a) Checkpoint H3: PhatLavar runs S2a on Kaggle. Upload the bank ZIP `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip` (sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2`) and run `notebooks/student/s02a_pseudo_labels.ipynb`, pinned to tag `exp/s2a-pseudo-labels-v1` ([steps](docs/student/S2A_INSTRUCTION.md#4-kaggle-steps-for-phatlavar-checkpoint-h3)). Then S2a verification; the S2a verifier (`acr.experiments.s2a.verify`) does not exist yet and must be written first.
- (b) Draft the specialized-project report outline in `docs/report/` (directory does not exist yet).

No S2b download, extra training, re-run of T1 or further test scoring is authorized.

### Previous state (11 December 2026, refactor and T1 lock)

**REFACTOR PHASE 2 (2a–2f) LOCALLY CHECKED; T1 PROTOCOL LOCKED BY PHATLAVAR (2026-12-11).** Maintenance approved by PhatLavar; not an experiment, no result changed. The experiment registry is [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), and the layout guide is [PROJECT_STRUCTURE.md](docs/architecture/PROJECT_STRUCTURE.md).

- Tags: `legacy/pre-refactor-2026-12-11` (`8764dd1`), `exp/step0-f-hmm-control-v1` (`bcf1504`), `exp/s2a-pseudo-labels-v1` (`3208916`).
- `3208916`: every notebook pins `REVISION` to a tag instead of pulling `main` (p0/p1/p2/b01–b21/s01 at the legacy tag, s02a at the S2a tag).
- `1cc124a` (2a–2c): `acr.common`, `acr.evaluation.metrics`, `acr.decoding`, `acr.teachers.frame`. [Receipt](reports/refactor/phase2-abc/setup-verification.json).
- 2d–2e, uncommitted on base `1cc124a`:
  - 115 closed-experiment paths were removed from `src/`, `tools/` and `tests/`. They are listed with hashes at the legacy tag in [removed-files.json](reports/refactor/phase2-de/removed-files.json).
  - New packages: `acr.experiments.step0.run`, `acr.experiments.s2a.{targets,run}`, `acr.verification`, `acr.evaluation.quality` and `acr.training.loop`. `tools/` holds only `verify_structure.py`.
  - The hash-pinned data-recipe files are byte-identical.
  - [Receipt](reports/refactor/phase2-de/setup-verification.json).
- Golden checks at 2d–2e, all passed:
  - Step 0 re-run: `summary.json` (`39a994b6…`) and `recordings.csv` (`46daf335…`) are byte-identical.
  - S2a full bank: 146/146 `.npz` files are byte-identical, sigma is equal, and `full.tar.xz` was never opened.
  - S2a smoke: 3/3 bank `.npz` files are identical, and the `comparison.json` rows, gate, verdict, bootstrap and `metrics_sha256` are equal.
- 2f: the 57 broken documentation links now point to tag permalinks (removed files) or to new locations (moved files). Only link targets changed.
- NOT verified: any Kaggle/GPU run; the legacy worktree smoke; `tools/verify_structure.py --smoke` (expected to fail now, because it runs legacy cells against `main`); S2a `prepare_inputs` (NNLS) on this machine.

**Next authorized action recorded at that time (done: T1 implemented, run and verified above; the S2a verifier was not written): Phase 3, implement T1 (`t01-frozen-teacher-baseline`).** PhatLavar locked T1's protocol on 2026-12-11. The implementer writes `acr.experiments.t01` on the refactored code (`teachers.frame`, `decoding`, `evaluation.metrics`), with tests, a CPU smoke and the full CPU run. The result-verifier then re-scores independently and applies the locked gate. The doc-keeper records the result. Billboard test is scored exactly once. The T1 config and document do not exist yet. In the same phase, write `acr.experiments.s2a.verify`. The S2a Kaggle run (checkpoint H3, below) is unaffected by the refactor and can run at its tag whenever PhatLavar is ready.

### Previous state (11 December 2026, S2a)

**S2a IMPLEMENTED, LOCALLY CHECKED, PENDING KAGGLE (2026-12-11).** [Bilingual protocol and instructions](docs/student/S2A_INSTRUCTION.md) ([Vietnamese](docs/student/S2A_INSTRUCTION-VIE.md)), [config](configs/student/s2a-pseudo-labels.json), [notebook](notebooks/student/s02a_pseudo_labels.ipynb), [setup receipt](reports/student/s2a-pseudo-labels/setup-verification.json). Run `s2a-segment-structured-pseudo-labels-v1`, an adaptation: segment-structured pseudo-labeling / self-training (teacher = frozen B13 F + HMM decoding, not two-teacher KD). PhatLavar authorized the S2 design and locked the protocol on 2026-12-11 with all eight recommended decisions: S2a on Billboard `train_hidden` (146 songs) first, S2b not authorized; three seeds; arm e dropped; α 0.3 and 8 pseudo windows; c matched to d by change count without labels; margins 0.5/0.3, 2-of-3 seeds and the a+HMM condition; Billboard test scored once only after PASS/PARTIAL; NC-license question deferred. Arms a (human only), b (F argmax), c (Gaussian-smoothed F, σ 4.149 frames), d (F + Viterbi, λ 3.0344), plus a+HMM and d+HMM. Local evidence: pseudo bank 146 records / 9.00 h generated on CPU with `full.tar.xz` never opened; F replay on dev 49.80085 = Step 0 A0; 102 tests, 0 failures (23 new); main session re-ran 41 S2a/Step 0 and 24 S1 student tests (pass); CPU notebook smoke 30 stages, `SMOKE_ONLY`. Kaggle input ZIP `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip` sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2` (27,135,666 bytes), regenerated on 2026-12-11 after `locked.by` changed from "human" to "PhatLavar" (`70622bd`); pseudo-label `.npz` files byte-identical, the old ZIP `fee7abc8…2045` is superseded. NOT verified: CUDA training/runtime, Kaggle setup/upload, `export()`, full-train student λ band, test scoring (not implemented), S2 result verifier (not written).

**Next authorized action recorded at that time (still open): checkpoint H3, PhatLavar runs Kaggle.** Confirm GitHub `main` contains `70622bd`, upload the bank ZIP (sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2`) as a Dataset Input, run `notebooks/student/s02a_pseudo_labels.ipynb` with GPU and Internet (12 runs × 2,000 updates, 45-min cap per stage), and download `s2a-pseudo-labels-results.zip` and `s2a-pseudo-labels-results-checkpoints.zip` into `runs/imports/`. Steps: [S2a instructions section 4](docs/student/S2A_INSTRUCTION.md#4-kaggle-steps-for-phatlavar-checkpoint-h3). After the ZIPs return (separate stage): an S2 result verifier is still needed, and results are interpreted only after verification against the locked gate. No S2b download, test scoring or extra training is authorized.

### Previous state (11 December 2026, Step 0)

**STEP 0 F + HMM CONTROL VERIFIED — E BOUNDARY ROLE REFUTED (2026-12-11).** [Bilingual protocol and results](docs/baselines/STEP0_F_HMM_CONTROL.md) ([Vietnamese](docs/baselines/STEP0_F_HMM_CONTROL-VIE.md)), [config](configs/baselines/step0-f-hmm-control.json), [result receipt](reports/baselines/step0-f-hmm-control/result-verification.json). Run `step0-f-hmm-control-v1`: locked protocol, CPU only, no training. Viterbi on frozen B13 F with a train-calibrated penalty (H1, λ = 3.034) gives Billboard-dev Tetrads 50.14 (A0 argmax 49.80), boundary F1 ±0.2 s 52.12 and Seg 78.52, versus E13 25.13/4.66/24.52 and B21-B 48.25/39.67/70.15. Locked gate: **REFUTED for E13 and for B21-B**. Locked outcome: drop E's boundary role; future pseudo-label designs use F + HMM segmentation as default and mandatory control; any E role must be identity-only with new evidence. One seed on exposed dev: a screen, not significance. Local cache accepted by content equivalence (human decision), not byte SHA-256. Committed in `e1a18c8`. On 2026-12-11 the config `locked.by` changed to "PhatLavar"; the analysis was re-run and re-verified in `bcf1504` (summary.json and recordings.csv byte-identical; plan_sha256 now `eb478649…`; gate unchanged).

Next action recorded at that time (since authorized by PhatLavar and superseded by S2a above): design S2: segment-consistent pseudo-labels on unlabeled songs with F + HMM as the segmenter, plus preparation of a CC-licensed unlabeled audio source. Rationale from the 2026-12-11 discussion: frame/event complementarity must beat structured decoding of F; KD on fully labeled same songs carries no new information; Phan et al. (arXiv 2602.19778) gains come from ~1,000+ h of unlabeled audio (recorded from discussion, not re-read). The earlier proposals below (E13/B21 supervision comparison, privileged event teacher) are historical context; Step 0's locked outcome drops any E boundary role.

### Previous state (9 December 2026)

**S1 AUDITED — EXECUTION COMPLETE, FIXED IMPROVEMENT SCREEN FAILED.** The user submitted both ZIPs and authorized result checking plus research-based next-direction analysis. [Bilingual result/proposed follow-up](docs/student/S1_INSTRUCTION.md), [receipt](reports/student/s1-hard-transfer/result-verification.json), [verifier](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/verify_student.py).

All four students completed 2,000 updates and selected update 2,000. Billboard Tetrads human/F/E/FE: **46.606/46.752/46.343/46.567%**. FE−human/F/E: **−0.0386/−0.1848/+0.2244 percentage points**, below the fixed +1-point/all-control gate; FE also loses timing to F. Close the unchanged S1 recipe: no automatic extra seeds, loss/budget/data sweep or teacher promotion. This negative one-seed hard Root/Triad result does not disprove all two-teacher or soft KD.

Verified 4,607 manifested result files, four selected weights, six smoke/645 full train target records, source/split/teacher identities, draw/exposure/selection logs and **48 endpoint/corpus cases (1,488 recording endpoints)** against raw references. **56 related tests pass.** No numerical GPU forward/optimizer replay or external different-family reviewer is claimed. Local initialization under torch 2.15.0+cpu differs from recorded Kaggle 2.11.0+cu130; the mismatch is retained, not presented as exact initialization reproduction.

Train-only Billboard accepted/supported Root precision: F74.43%, E42.23%; coverage94.65%/84.88%. These conditional in-sample values use different accepted subsets, not calibrated confidence or held-out/matched-coverage teacher ranking. Weak E supervision is a plausible explanation, not an isolated causal finding.

Original outputs remain local and unchanged:

- `runs/imports/s1-hard-transfer-seed20261119-results.zip` — 52,327,352 bytes
- `runs/imports/s1-hard-transfer-seed20261119-results-checkpoints.zip` — 5,971,897 bytes

**Next proposed action, not yet executed:** no-training comparison of existing B13 E versus B21 B supervision, F fixed, same exposed dev recordings/native student grid; use B21's selected operational own-boundary outputs, never oracle cuts. Inspect component precision/coverage/complementarity before separately freezing a new student protocol. No E21 adapter, S2 notebook/config or new training is implemented in this review. The user subsequently requested a candid viability assessment and alternative ideas. The [post-S1 strategy discussion](docs/baselines/teacher-review/RESEARCH_DIRECTION_REVIEW.md) proposes role/granularity separation and a training-only privileged event teacher as an alternative, not an adopted replacement for this diagnostic. No new training or protocol has been selected; obtain the user's direction before implementation.

Latest user clarification: the intended mechanism is operational F fine-time evidence plus E coherent predicted regions. The [hypothesis critique](docs/baselines/teacher-review/RESEARCH_DIRECTION_REVIEW.md#challenge-to-the-frameevent-hypothesis--9-december-2026) separates this from agreement selection and from the optional privileged-training pivot. E timing superiority is unproven; S1 does not explicitly distill temporal structure. Numeric Billboard CSV can form HT windows; current projection/hard-cut adaptation differs from author code. Prior chroma/CQT and augmentation findings constrain explanations. Research-only review completed; no new training/adapter/notebook selected. Bibliography helper pending for all4 sources despite direct primary-source reading; [receipt](reports/baselines/teacher-review/hypothesis-literature-review.json).

The recent discussion reopened possible future use of B21 as teacher E. The user then explicitly chose to finish **existing S1 first**. B21 has not replaced B13; no revised student experiment was authorized by that discussion.

## 2. Application and research contribution

Application: **mixed-instrument song audio → timestamped chords for play-along accompaniment**, not guitar-only or isolated-chord classification.

Intended contribution: a compact student learns from **human annotations plus a frame-based teacher F and an event-based teacher E**. Complementary supervision is the hypothesis to test. Standalone teacher improvements support that goal; repeatedly optimizing baselines is not the main contribution. No student/KD benefit has been established yet.

The broader ACR/MSA plan discusses musical section timelines. Current implemented/evaluated work described here is ACR. Chord changes are not semantic music sections; do not claim completed MSA evaluation.

## 3. Read order and conflicting context

1. This file: current state, latest user decision and working conventions. Then the [experiment registry](docs/EXPERIMENTS.md) and the [structure guide](docs/architecture/PROJECT_STRUCTURE.md).
   Report outline: [REPORT_OUTLINE.md](docs/report/REPORT_OUTLINE.md) ([Vietnamese](docs/report/REPORT_OUTLINE-VIE.md)).
   Latest data audit: [AUX-AUDIT-v4](docs/baselines/AUX_AUDIT_V4.md) (BPSD v3 ADMIT, JazzSAMBA INCONCLUSIVE, verified). Before it: [AUX-AUDIT-v3](docs/baselines/AUX_AUDIT_V3.md) (RWC-Pop ADMIT, candidate only, verified). Before it: [AUX-AUDIT-v2.2](docs/baselines/AUX_AUDIT_V2_2.md) (SECD ADMIT-WITH-MASK, verified, with a known label error; its section 7 covers v2.3, INCONCLUSIVE), after [AUX-AUDIT-v2](docs/baselines/AUX_AUDIT_V2.md) (isolated-guitar-chords ADMIT-WITH-MASK, verified). Before it: [AUX-AUDIT-v1.2.1](docs/baselines/AUX_AUDIT_V1_2.md) (A8 PASS for AAM and jazznet, verified) with the v1.2.2 AAM A4 correction (AAM ADMIT, verified), amending [AUX-AUDIT-v1.1](docs/baselines/AUX_AUDIT_V1_1.md) and [AUX-AUDIT-v1](docs/baselines/AUX_AUDIT_V1.md).
   Pending experiment: [F-POP-v1](docs/teachers/F_POP_V1.md) (POP909-CL as a first phase; data stage complete, waiting for PhatLavar's Kaggle run). After it: [T10](docs/teachers/T10_TEACHER_REPLACEMENT.md) (teacher replacement; locked, code ready, not run).
   Latest teacher experiment: [F-MIX-v1](docs/teachers/F_MIX_V1.md) (verified: F's official training set is songs + RWC-Pop; BPSD not adopted; teacher unchanged).
   Before it: [F-RWC-v1](docs/teachers/F_RWC_V1.md) (verified: RWC-Pop helps on Billboard dev; candidate only, teacher unchanged).
   Before it: [F-AAM-v1](docs/teachers/F_AAM_V1.md) (verified: no useful gain from AAM's synthetic songs; study closed).
   Latest data survey: [30 December 2026](docs/baselines/F_AUXILIARY_DATA_PLAN.md#survey-for-maj7-dim-and-sus--30-december-2026) (`maj7`, `dim`, `sus`; nothing admitted). Before it: [29 December 2026](docs/baselines/F_AUXILIARY_DATA_PLAN.md#direction-and-survey-update--29-december-2026) (JazzSAMBA and BPSD v3; audited since, see AUX-AUDIT-v4). Before it: [28 December 2026](docs/baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--28-december-2026) (RWC-Pop first; audited since, see AUX-AUDIT-v3).
   Before it: [F-LEN-v2](docs/teachers/F_LEN_V2.md) (verified: no useful gain from 16,000 updates, base recipe stays L8).
   Before it: [F-LEN-v1](docs/teachers/F_LEN_V1.md) (verified: longer training helps, base recipe L8).
   Before it: [F-AUX-v2](docs/teachers/F_AUX_V2.md) (verified: SCHEDULE, arm P not confirmed).
   Before it: [F-AUX-v1](docs/teachers/F_AUX_V1.md) (stage 1 verified: mixing HARM, pretraining PASS as a lead only).
   Latest student experiment: [S2a pseudo-labels](docs/student/S2A_INSTRUCTION.md) (verified PARTIAL on dev, CONFIRMED on the one-shot test); previous: [T1 frozen-teacher baseline](docs/teachers/T1_FROZEN_TEACHER_BASELINE.md), [Step 0 F + HMM control](docs/baselines/STEP0_F_HMM_CONTROL.md).
2. [S1 instructions](docs/student/S1_INSTRUCTION.md), [Vietnamese](docs/student/S1_INSTRUCTION-VIE.md), [fixed config](configs/student/s1-hard-transfer.json).
3. [Student draft](docs/student/STUDENT_SUPERVISION_DRAFT.md): broader proposals, not all implemented.
4. [Teacher report](docs/baselines/teacher-review/TEACHER_F_E_REPORT.md) and [dated research log](docs/baselines/BASELINE_RESEARCH_LOG.md).
5. Referenced machine-readable receipts in `reports/`, then relevant implementation, tests and notebook.

Older documents contain superseded next-step statements. Latest explicit user instructions govern the next action. Protocols/configs describe intent; returned manifests, snapshots and verified outputs establish what ran. Resolve differences by date, run identity and scope. This summary cannot override evidence or silently resolve a material contradiction.

## 4. Completed S1 experiment — reference contract

Entry point: [s01_hard_transfer.ipynb](notebooks/student/s01_hard_transfer.ipynb), designed for a fresh Kaggle session.

| Item | Fixed contract |
|---|---|
| Teachers | B13 +Billboard BTC frame F and TE-DS/SPLIT event-sequence E, frozen |
| Student | Compact BTC, four blocks, width 64; 401,578 active parameters |
| Features | Whole-record rollon-1 NNLS24 chroma; preserve each model's preprocessing/grid |
| Data | Existing GuitarSet, SWD, Billboard and their frozen train/dev splits |
| Source draws | G/S/B 25/25/50; sampling allocation, not dataset retention percentages |
| Conditions | Human only / human+F / human+E / human+F+E |
| Supervision | Human complete-chord CE in every condition; hard teacher Root/Triad labels |
| Auxiliary coefficient | 0.1; FE averages two fixed teacher slots; available-label mass can differ |
| Budget | Seed 20261119; 2,000 updates per condition, 8,000 total; no early stopping |
| Selection | Earliest strict maximum operational Billboard dev Tetrads every 100 updates |
| Targets | Fresh train-only predictions; one shared target bank; teachers never updated |

S1 is **hard component transfer**, not soft KL or selective/agreement KD. No confidence/agreement/correctness filtering, new augmentation or teacher training. Teacher N/X abstains from component transfer. E predicts its own boundaries from features, without reference prefixes/cuts. Human annotations are separate supervision/evaluation inputs. Student inference needs neither teacher nor reference labels.

Primary metric: raw-reference duration-weighted Tetrads. Report all three corpora, Root/MajMin/Triads, per-quality support, chord-boundary P/R/F1 ±0.2 seconds, over/undersegmentation, selected/terminal outputs and resources. Old P1 frame accuracy and P2 event accuracy are not the same metric. The fixed FE screen requires Billboard +1 percentage point against each human/F/E control, no G/S drop above one point and no Billboard boundary-F1 loss. Exact definitions remain in the protocol/config; do not change rules after results.

[Initial setup receipt](reports/student/s1-hard-transfer/setup-verification.json): 49 related tests and real CPU teacher/student smoke. [Input repair receipt](reports/student/s1-hard-transfer/kaggle-input-verification.json): 52 related tests, exact ZIP/expanded restoration and a matching six-record CPU target replay. These are historical setup proofs; the new full-result receipt and limitations are summarized above. Development pools have been inspected repeatedly; no independent-test, annotation-saving or student benefit follows.

## 5. Kaggle Input and outputs

Recommended Input: **one** `runs/exports/s1-frozen-fe-teachers-v1.zip`, 87.88 MiB, uploaded as a Kaggle Dataset. Suggested title: `chord-practice-system-frozen-fe-teachers-v1`; lookup does not depend on the title.

The original B13 results ZIP has GuitarSet evaluation filenames containing `#`, rejected during Kaggle unpacking. The compact bundle copies nine unchanged original files: manifest, selected F/E weights and run/metrics/input metadata. It omits old evaluation `.lab`/`.npz` files, not training examples; IDs/weights remain unchanged. Original archives remain audit sources. Compact ZIP and expanded forms are verified against original pins. Local proof does not establish server upload success.

Original filenames begin `b5-billboard-fe-seed20261119`: **B13 is the notebook number; B5 is the historical run namespace**. Do not substitute a newer-looking B16/B20/B21 checkpoint. Exact pins are in the S1 config/evidence. Follow S1 instructions if rebuilding the bundle; packaging refuses an existing output. The two expected S1 output ZIPs in section 1 contain student results and selected student weights, not teacher Input.

## 6. Prior decisions and teacher E caveat

| Study | Verified finding and meaning |
|---|---|
| P0/P1/P2 | Historical data audit, TCN and oracle-event studies; not current BTC/TE-DS teachers |
| B13 | Three-corpus chroma reference; F/E Billboard Tetrads 49.80% / 25.13%; provisional, not proven optimal |
| B20 | TE-DS encoder warmup; matched recognition gain accompanies GuitarSet/timing losses; screen failed, no promotion |
| B21 | Boundary-aware segmental adaptation inspired by Harmony Transformer and the event paper; not a faithful reproduction of either full paper |
| B21 B / C | Billboard operational Tetrads 48.25% / 44.96%; both fail improvement screen versus B21 frame control A, 50.50% |
| Frozen-E selector | Mean useful-mass gain +0.488 points, below fixed +1-point gate; selective pilot deferred |
| S1 | Four-condition student outputs audited; fixed FE improvement screen failed, no automatic rerun |
| Step 0 | F + HMM (train-calibrated λ) matches or beats E13 and B21-B on Billboard-dev segmentation without losing Tetrads; locked gate refutes E's boundary role for both |

Details: [B13](docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md), [B20](docs/baselines/E_ENCODER_WARMUP.md), [B21](docs/baselines/E_SEGMENTAL.md), [selector](docs/student/E_SELECTOR_QUALIFICATION.md). B21 B pools predicted spans with a flat readout; C adds Root/Quality factorization. A remains a frame recognizer.

A failed B21 improvement screen does not prove it cannot teach a student. Architecture inspiration also does not prove usefulness. Cross-study training/objectives/selection differ, so B13-versus-B21 scores do not isolate architecture. S1 is now audited. The proposed next diagnostic concerns B21 supervision, not another teacher-training campaign or an already adopted checkpoint. Preserve historical failed screens rather than relabeling them as passes.

## 7. Data, repository and access

Billboard currently contributes official annotations and Chordino/NNLS chroma, not admitted raw song audio or recoverable CQT. GuitarSet/SWD provide audio and annotations used for CQT/chroma studies. Chroma cannot reconstruct lost CQT octave/spectral detail. No Isophonics/USPOP/Robbie Williams audio has been admitted here. JAAH and proposed isolated-chord sources have separate historical/deferred roles; they are not automatically in S1.

| Path | Purpose |
|---|---|
| `src/acr/common/` | JSON IO, hashing, safe archives |
| `src/acr/data/` | Source preparation, label/window contracts; hash-pinned recipe files stay byte-identical |
| `src/acr/models/`, `src/acr/training/`, `src/acr/evaluation/` | Architectures, optimization/losses (`training/loop.py`) and metrics (`evaluation/metrics.py`) |
| `src/acr/decoding/`, `src/acr/teachers/` | Viterbi/smoothing decoders; frozen teacher F |
| `src/acr/verification/` | Archive, identity and gate checks for experiment verifiers |
| `src/acr/experiments/<id>/` | One package per live experiment (`step0`, `s2a`), `python -m acr.experiments.<id>.<cmd>`; closed-experiment code (S1 included) is at tag `legacy/pre-refactor-2026-12-11` |
| `configs/`, `splits/` | Protocols and frozen partitions |
| `notebooks/`, `tests/`, `tools/` | Entry points pinned to tags (`REVISION`), checks, `tools/verify_structure.py` only |
| `docs/`, `reports/` | Human-readable documents / machine-readable evidence |
| `data/`, `runs/` | Local data, caches, ZIPs, weights, execution artifacts; not assumed in a clone |

Inspect base `requirements.txt` and optional audio/evaluation requirements. Install the local `acr` package as documented. Preserve notebook kernel `src`/site setup: editable installation alone may not refresh an already running kernel. GitHub does not include ignored weights/data.

Sources: [GitHub](https://github.com/PhatLavar/chord-practice-system), [Drive research folder](https://drive.google.com/drive/u/2/folders/1jWecGY5Pq4v2qKzv46DtPA3vje0tHMZ8), [ACR synthesis sheet](https://docs.google.com/spreadsheets/d/1Y8wUc8XaKuiAit_q-Je09pxsIWVyVc9S/edit). Verify access; do not claim unread materials were inspected. Original plans express intent, not completed milestones. Local roots: `C:/Users/ADMIN/Desktop/chord-practice-system` and `C:/Users/ADMIN/Documents/ChatGPT/ACR & MSA - Research Project`; map them explicitly elsewhere.

## 8. Workflow and research skills

- Discuss in Vietnamese. Program/docs are English-first; keep Vietnamese companions for major instructions/reports. This shared handoff is English.
- Before substantive work, state **analysis/planning** or **implementation**, scope and whether a notebook will change. Explain why so the user can steer.
- Before a new experiment, prespecify hypothesis, matched controls, data/splits, metrics, budget, stopping/selection and decision rule. Consult relevant papers/author code.
- Keep readable spacing, multiline statements and logical blank lines inside functions; follow Black settings. Avoid unnecessary files and one-line compound statements.
- Preserve raw evidence, failed findings and protocol history. Changed conditions need new run identities. Do not mix incompatible metrics or leak dev/test labels into fitting or operational targets.
- After code changes, run relevant checks and verify fresh-session notebook imports/module/config paths. Syntax/CPU smoke is not a completed GPU run. Documentation-only changes need link/consistency checks, not training.
- Use commit subjects `[DOCS]`, `[FIX]`, `[FEAT]`, `[EVAL]`; inspect checkout and authorization before publishing. Keep data/weights out of Git.
- Use applicable installed skills: `analyze-results`, `experiment-audit`, `experiment-plan`, `ablation-planner`, `research-lit`/citation checking; `safe-refactor` or `surgical-patch` for engineering. Read actual `SKILL.md` instructions. Prefixes such as `aris:` vary. Skills/tools/credentials do not transfer automatically; disclose missing capabilities and use an equivalent workflow without claiming a skill ran.
- Never design a step that needs PhatLavar to listen to audio or judge chords; automate it or record it as inconclusive.

## 9. Maintenance rule for every assistant

Update this file **in the same work unit** when user direction, active task, notebook release, received/verified results or teacher/config choice changes. This requires the next assistant to read/follow the instruction; it is not automatic synchronization.

1. Update date, current state and exact next authorized action. Distinguish proposed, implemented, locally checked, user running/reported, received, verified and deferred.
2. Link concrete config/report/notebook paths and code revisions. Record checks and pending evidence; never invent results or rewrite old receipts.
3. Update detailed experiment documents and Vietnamese companions; append significant decisions to the research log.
4. Add a short dated entry below. Keep this summary concise by linking history. Check links/consistency; never include secrets or binary artifacts.

| Date | Update |
|---|---|
| 2026-12-09 | Initial handoff: S1 unchanged with B13 F/E. B21 remains a future candidate discussion. Input repair baseline `421d83d`. |
| 2026-12-09 | Final presence check found both expected S1 ZIPs locally. Recorded audit-pending state. |
| 2026-12-09 | User authorized S1 audit: exported evidence verified, 48 endpoint sets/1,488 recording endpoints, 56 tests; fixed improvement screen fails. Closed unchanged recipe; proposed no-training E21 diagnostic only. |
| 2026-12-09 | Candid viability/ideation discussion: generic multi-teacher KD is insufficient novelty; consider distinct frame/region knowledge or training-only privileged E with matched F-region controls. Proposed only; no architecture/loss/teacher/protocol adopted. |
| 2026-12-09 | Frame/event mechanism critique: correct KD terminology, timing/agreement blind spots, frontend/metric/augmentation evidence and HT CSV/window contract. Original operational goal retained; no pivot adopted or training started. |
| 2026-12-11 | Step 0 F + HMM control (`step0-f-hmm-control-v1`) locked, implemented, run on CPU and verified: REFUTED for E13 and B21-B; E boundary role dropped. Next action (S2 pseudo-labels with F + HMM segmenter, CC-licensed unlabeled audio) proposed, awaiting human authorization. |
| 2026-12-11 | PhatLavar authorized and locked S2a (`s2a-segment-structured-pseudo-labels-v1`, all eight recommended decisions). Implemented in `e6a16d3`, locally checked (CPU bank, tests, smoke). State: pending Kaggle run by PhatLavar (checkpoint H3). |
| 2026-12-11 | PhatLavar asked that every lock attribution name "PhatLavar". S2a: config `locked.by` changed, banks, notebook pins and Kaggle ZIP regenerated (`70622bd`; new ZIP sha256 `4f99a20e…81a2`, labels byte-identical). Step 0: config changed, analysis re-run and re-verified (`bcf1504`; results and REFUTED gate unchanged). Docs updated. State unchanged: pending Kaggle run (checkpoint H3). |
| 2026-12-11 | Refactor (maintenance approved by PhatLavar): notebooks pinned to tags (`3208916`); shared modules 2a–2c (`1cc124a`); closed code retired and experiment packages added in 2d–2e; 57 doc links repointed, structure guide, registry and notebook README updated in 2f (2d–2f pending commit). Golden checks passed. T1 protocol locked by PhatLavar; next: implement T1. S2a Kaggle run (H3) still open. |
| 2026-12-11 | T1 frozen-teacher baseline (`t01-frozen-teacher-baseline-v1`) implemented (`4e78cb2`), run once on CPU (`8e7bf61`) and verified (`6c17fda`): **KEEP-HMM** on Billboard test (ΔBF1@0.2 +7.39 [5.82, 8.96], ΔTet +0.42; vs count-matched smoothing ΔBF1 +10.69). Project teacher: frozen F + HMM, λ 3.0344. Step 0 doc corrected (2512.22621 uses fixed β = 0.15). Next, both proposed awaiting PhatLavar: S2a Kaggle run (H3) then S2a verifier and verification; report outline in `docs/report/`. |
| 2026-12-12 | S2a returned from Kaggle and verified: verifier `acr.experiments.s2a.verify` (`5887ca5`), receipt (`e2c34cb`), independent receipt (`4e9413d`). **PARTIAL** on exposed Billboard dev, 3 seeds: d − a +1.82, d − (a+HMM) +1.60 hold; d − b −0.22, d − c +0.25 fail; b − a +2.04. Pseudo-labels help; segment-structure claim not supported. Teacher remains F + HMM. Next, both proposed awaiting PhatLavar: design the one-shot S2a Billboard test scoring; report outline. |
| 2026-12-13 | S2a one-shot Billboard test (`s2a-billboard-test-once-v1`), locked by PhatLavar 2026-12-12 (D1–D6), implemented (`aaaa6ea`), run once on CPU (`6647e0d`) and verified (`66740e7`): **CONFIRMED**, b − a +1.63 Tetrads (3/3 seeds, CIs above 0); c − a, d − a, d − (a+HMM) replicate; d − b −0.31 and d − c +0.20 fail the margin, segment-structure claim stays rejected. Teacher remains F + HMM. Next, proposed awaiting PhatLavar: report outline in `docs/report/`; S2b is PhatLavar's decision, not authorized. |
| 2026-12-13 | PhatLavar decided to write the specialized-project report (idea + feasibility experiment + results + thesis plans). Created `docs/report/REPORT_OUTLINE.md` and complete Vietnamese `REPORT_OUTLINE-VIE.md` (7 chapters, reproducibility appendix, claim → source → commit table); no new result, unrecorded plan items labelled "proposed in this outline". `docs/report/` added to PROJECT_STRUCTURE. Next: PhatLavar writes the prose and chooses figures; S2b not authorized. |
| 2026-12-13 | At PhatLavar's request the S2b sketch (SKETCH, not locked, not authorized) was preserved in `docs/student/S2B_SKETCH.md` + complete `-VIE.md` and summarized in report outline Chapter 7.1 (EN + VIE); plan rows updated (S2b "sketched, not authorized"; soft targets deferred to S2c per the sketch). No download, training or lock. The sketch is not the locked protocol note at the same handoff path. Next unchanged: PhatLavar writes the report; S2b not authorized. |
| 2026-12-13 | PhatLavar decided S2b D1: S2b deferred to the graduation thesis, not run for the specialized-project report; still not authorized; D2–D10 open. Added sketch §13 "Costs and prerequisites before S2b can run" (PhatLavar's list). Recorded in `S2B_SKETCH.md` + `-VIE.md` and report outline Chapter 7 (EN + VIE). Next unchanged: PhatLavar writes the report. |
| 2026-12-21 | At PhatLavar's request, recorded the F auxiliary-data source survey and scoring (docs only) in `docs/baselines/F_AUXILIARY_DATA_PLAN.md` + `-VIE.md`: criteria approved by PhatLavar, shortlist AAM/jazznet/Guitar-TECHS (9), SECD/isolated-guitar-chords/CASD-eval-only (8), conditional, rejected, open issues. No admission, download or training. Next: PhatLavar decides whether to audit the shortlist (AAM, jazznet, Guitar-TECHS first). |
| 2026-12-22 | AUX-AUDIT-v1 (LOCKED by PhatLavar 2026-12-21) implemented and run for A0–A6 (`f7a54a4`, tag `exp/aux-audit-v1`); locally checked, not verified by the result-verifier. AAM A0–A6 pass with root+triad mask (hidden extension 19.1%), A7/A8 pending; jazznet REJECT at A5; Guitar-TECHS REJECT at A4; jazznet licence verified `cc-by-4.0` on Zenodo. Docs: `docs/baselines/AUX_AUDIT_V1.md` + `-VIE.md`, F plan pointer, registry. Next: PhatLavar runs A7 on Kaggle CPU and fills A8; then result-verifier (mode B). |
| 2026-12-22 | AUX-AUDIT-v1.1 (post-hoc amendment of v1, LOCKED by PhatLavar 2026-12-22, D1–D7, D3 = (b)) implemented and run for A0–A6 (`9ec2d58`, tag `exp/aux-audit-v1.1`); locally checked, not verified by the result-verifier. jazznet A0–A6 pass, A7/A8 pending; Guitar-TECHS REJECT at A5′ (403/456 = 88.4%); AAM C1a identical to v1, AAM A7/A8 moved to the joint run; A8 session 20 excerpts. Not gated: 1,602 byte-identical jazznet chord-clip groups with different labels. Docs: `docs/baselines/AUX_AUDIT_V1_1.md` + `-VIE.md`, pointer in AUX_AUDIT_V1 (EN + VIE), F plan (EN + VIE), registry, notebook README, structure guide, research log. Next: PhatLavar runs a02 on Kaggle CPU, imports the results ZIP to `runs/imports/`, runs the merge stage and fills the 20 A8 answers; then result-verifier (mode B). |
| 2026-12-22 | AUX-AUDIT-v1.1 joint A7 returned from Kaggle, merged (`6bc0af8`) and verified by the result-verifier: **PASS** for AAM (10/10) and jazznet (10/10), frame differences all 0. First a02 run had failed in setup with no result; fixed in `ec32f44` (tag not moved; use a02 from `main`). A8 pending (20 excerpts, none answered); nothing admitted. Recorded constraint: A7 used rollon 0, teacher F was trained on rollon-1 caches. Docs: AUX_AUDIT_V1_1, AUX_AUDIT_V1 note and F plan (EN + VIE), registry, notebook README, structure guide, research log. Next: PhatLavar answers A8, reruns the merge with the same ZIP and checks the notes; then result-verifier (mode B). |
| 2026-12-23 | AUX-AUDIT-v1.2 (stopped before its gate) and v1.2.1 (LOCKED by PhatLavar 2026-12-23; `768080e`, `32e12a4`): automated pitch check replaces A8 listening; **A8 PASS** for AAM and jazznet, verified. jazznet ADMIT-WITH-MASK (two masks), candidate. AAM A4 error found (Demo mixdowns kept); final decision open. Direction confirmed: F keeps NNLS24 and its architecture, more datasets now, student deferred. New dataset survey recorded; SECD strict and isolated-guitar-chords downloaded, not audited. Next: PhatLavar decides on the AAM A4 correction, then an audit protocol for those two. |
| 2026-12-23 | AUX-AUDIT-v1.2.2 (LOCKED by PhatLavar 2026-12-23; `3194040`, `494e6a7`): AAM A4 corrected by skipping the Demo mixdowns and verified: 81.60% fit, 0.10% hidden, no mask. **AAM ADMIT**, full maj/min labels, candidate; this settles the open decision in the row above. Next: PhatLavar reviews the draft audit protocol for SECD strict and isolated-guitar-chords. |
| 2026-12-23 | AUX-AUDIT-v2 with v2.1 (both LOCKED by PhatLavar 2026-12-23; `e3196b8`, `2716ccd`, `ed7c6c1`): local audit verified. isolated-guitar-chords A8 PASS (A4 not applicable, 1.030 h), decision pending on A7. SECD A8 INCONCLUSIVE (K4 87.0%, needs 90%), cannot be admitted. Next: PhatLavar runs a03 on Kaggle and returns the ZIP, then `v2-import`. |
| 2026-12-24 | AUX-AUDIT-v2 A7 returned from Kaggle, imported (`e64f826`) and verified: PASS for both, 10/10 clips each. Final: isolated-guitar-chords ADMIT-WITH-MASK (candidate, train side only, 1.030 h); SECD INCONCLUSIVE, not admitted (K4). Next: PhatLavar decides on more AAM mixes and on a separate training protocol for F; neither is authorized yet. |
| 2026-12-24 | AUX-AUDIT-v2.2 (LOCKED by PhatLavar 2026-12-24; `709b975`, `4427855`, `8521fd7`): SECD strict re-audited and verified, **ADMIT-WITH-MASK**, candidate, train side only (P1 97.73%, K4 200/200, 1.442 h). Open finding: at least 18 mis-pitched source notes in 510 kept clips, caught by no gate. Next: PhatLavar decides on excluding those clips, then a training protocol for F and the AAM download; none is authorized. |
| 2026-12-24 | AUX-AUDIT-v2.3 (LOCKED by PhatLavar 2026-12-24; `e0a0750`, `9ef65e1`, `1346d92`): **INCONCLUSIVE**, verified. The rule to remove mis-pitched SECD notes failed its synthetic validation (false alarms 1.15%, at most 0.5% allowed); nothing removed, SECD stays under v2.2 with a known label error. Defect in `open_offsets` not fixed. Next, open: PhatLavar decides whether to put SECD on hold and start a training protocol for F (proposed, not approved). |
| 2026-12-25 | F-AUX-v1 stage 1 (LOCKED by PhatLavar 2026-12-24, amendment v1.0.1 LOCKED 2026-12-25; `c1bc9d6`, tag `exp/f-aux-v1`): teacher F with jazznet and isolated-guitar-chords, implemented and locally checked, not trained. SECD on hold (2026-12-24); AAM waits for stage 2, not authorized. Docs: `docs/teachers/F_AUX_V1.md` + `-VIE.md`. Next: PhatLavar runs t02 on Kaggle and returns the ZIP. |
| 2026-12-25 | F-AUX-v1 stage 1 returned from Kaggle and verified (`af2c6be`): **M (mixing, primary) HARM**, N recall 52.58 to 27.73; **P (clips first, secondary) PASS**, +1.168 against C1, exploratory lead only. No candidate; frozen F + HMM unchanged. Next, open: PhatLavar decides whether to draft a confirmation protocol for P (proposed, not approved); no training or download is authorized. |
| 2026-12-25 | F-AUX-v2 (LOCKED by PhatLavar 2026-12-25; `5202669`, tag `exp/f-aux-v2`): confirmation of arm P against a matched song schedule, implemented and locally checked, not trained. Nothing protected is opened; use of `train_hidden` is not agreed; the AAM download stays unauthorized. Docs: `docs/teachers/F_AUX_V2.md` + `-VIE.md`. Next: PhatLavar runs t03 on Kaggle and returns the ZIP. |
| 2026-12-25 | F-AUX-v2 returned from Kaggle and verified (`f4999ed`): **SCHEDULE**. P (clips first) not confirmed, +0.721 against S with +1.0 required; no candidate, frozen F + HMM unchanged. The label rests on S − C0 = +1.0011. `train_hidden` stays sealed. Next, open: PhatLavar decides whether to draft a protocol for a longer schedule on songs only (proposed, not approved); no training or download is authorized, AAM included. |
| 2026-12-26 | F-LEN-v1 (LOCKED by PhatLavar 2026-12-26; `ce12cf3`, tag `exp/f-len-v1`): training length of teacher F on the existing songs (2,000, 4,000 and 8,000 updates, 6 seeds), implemented and locally checked, not trained. Nothing protected is opened; the AAM download stays unauthorized. Docs: `docs/teachers/F_LEN_V1.md` + `-VIE.md`. Next: PhatLavar runs t04 on Kaggle with nothing attached and returns the ZIP. |
| 2026-12-26 | F-LEN-v1 returned from Kaggle and verified (`d4a6882`): **LONGER HELPS, STILL IMPROVING**. C0 49.62, L4 51.87, L8 53.48 Tetrads on Billboard dev; base recipe for later data comparisons is L8 (8,000 updates), not shown to have converged. Frozen F + HMM unchanged. Next, open: PhatLavar decides whether to draft a protocol for a run beyond 8,000 updates before any AAM comparison (proposed, not approved); no training or download is authorized, AAM included. |
| 2026-12-26 | F-LEN-v2 (LOCKED by PhatLavar 2026-12-26; `94ce7f7`, tag `exp/f-len-v2`): teacher F with 16,000 against 8,000 updates on the existing songs, 6 new seeds, early stopping recorded but never applied; implemented and locally checked, not trained. L8 stays the base recipe until a verdict; no 32,000-update study before AAM; the AAM protocol is not approved and its download stays unauthorized. Docs: `docs/teachers/F_LEN_V2.md` + `-VIE.md`. Next: PhatLavar runs t05 on Kaggle with nothing attached and returns the ZIP. |
| 2026-12-27 | F-LEN-v2 returned from Kaggle and verified (`928cf7e`): **NO USEFUL GAIN**. L8 53.84, L16 54.08 Tetrads on Billboard dev (+0.239, +0.5 required). Base recipe stays L8 (8,000 updates), F not to be called converged; early stopping SAFE, SAVES LITTLE, not cleared for use. Frozen F + HMM unchanged. Next: the AAM protocol at 8,000 updates with a fresh control, not written and not approved; the AAM download is not authorized. |
| 2026-12-27 | F-AAM-v1 (LOCKED by PhatLavar 2026-12-27; `2b6d11f`, tag `exp/f-aam-v1-data`): AAM's synthetic songs for teacher F, arms C0, C1 and A at 8,000 updates, 6 new seeds; implemented and locally checked, rehearsed on the 20 local mixes only. AAM is not downloaded, the input pins are empty, tag `exp/f-aam-v1` does not exist and nothing is trained. Docs: `docs/teachers/F_AAM_V1.md` + `-VIE.md`. Next, open: PhatLavar decides on the download (FAAM-D2, not approved). |
| 2026-12-28 | F-AAM-v1: AAM file downloaded (FAAM-D2 approved by PhatLavar 2026-12-27) and data stage passed, 8 of 8 steps (first try `2383610` stopped by the time forecast; `582acfc`): 95.16% of 69,647 segments win, 0 songs flagged, 34.14 h with labels in 984 songs. Seven input pins filled, tag `exp/f-aam-v1`; not trained, no result about F. Next: PhatLavar runs t06 on Kaggle and returns the ZIP. |
| 2026-12-28 | F-AAM-v1 returned from Kaggle and verified (`7d242b3`): **NO USEFUL GAIN**. C0 53.59, C1 53.79, A 53.93 Tetrads on Billboard dev; A − C1 +0.144, A − C0 +0.344 (+1.0 required). `min7` recall falls 6.08. Auxiliary data for F is closed, base recipe stays L8, frozen F + HMM unchanged. Next, open and not approved: a short protocol that recalibrates the HMM for F-LEN-v1's L8 and compares it with the frozen F + HMM. |
| 2026-12-28 | PhatLavar reopened the search for training data for F after F-AAM-v1 (its verdict and rules are unchanged), accepted NonCommercial data for this non-commercial research, and approved the RWC-Pop download. Labels downloaded and hash-checked; audio downloading, not yet checked. [Survey](docs/baselines/F_AUXILIARY_DATA_PLAN.md#new-dataset-survey--28-december-2026): RWC-Pop 10, BPSD v3 9 (provisional), JazzSAMBA 8; nothing audited or admitted. The HMM recalibration protocol was offered and not taken up; it stays open and unapproved. Next: draft an automatic audit protocol for RWC-Pop; no training is authorized. |
| 2026-12-28 | AUX-AUDIT-v3 (LOCKED by PhatLavar 2026-12-28; `614f5a3`, `4cb28b6`, tag `exp/aux-audit-v3`): RWC-Pop downloaded (310 files, all hashes match), audited and verified: **ADMIT**, candidate only. 94 songs, 6.103 h labelled, 1.780 h of sevenths, nothing masked; `min7` and `maj7` rest on the MIDI alone. Models trained on it, and their students, are labelled non-commercial. Docs: `docs/baselines/AUX_AUDIT_V3.md` + `-VIE.md`. Next, open and not approved: PhatLavar decides whether to have a training protocol for F with RWC-Pop drafted. |
| 2026-12-28 | F-RWC-v1 LOCKED by PhatLavar (FRWC-D1 to D7 as recommended), implemented (`e7bdae6`), data stage passed 7 of 7 and pinned (`ccb89e0`): 93 songs, 2,297 windows, 233,605 labelled frames, 6.027 h. Three arms (C0, C1, R), 6 new seeds; the main measure is sevenths at equal count, +2.0 required. Not trained. Docs: `docs/teachers/F_RWC_V1.md` + `-VIE.md`. Next: PhatLavar runs t07 on Kaggle. |
| 2026-12-29 | F-RWC-v1 returned from Kaggle and verified (`94a7fa6`): **RWC HELPS**, on the same 110 exposed songs. Sevenths at equal count: R − C1 +4.31 [1.75, 7.17], R − C0 +4.83; overall Tetrads +1.90 and +1.80; all ten limits hold. Mostly `min7`. Arm R, seed 20310110, update 8,000 is a candidate only, non-commercial; frozen F + HMM unchanged. Next: open, PhatLavar decides. |
| 2026-12-29 | PhatLavar: RWC-Pop qualified but is NOT adopted into F's official training set yet; first find and check more new datasets, then combine those that qualify and train together. L8 on songs stays the base recipe, frozen F + HMM unchanged. Survey update from metadata and labels only: [section](docs/baselines/F_AUXILIARY_DATA_PLAN.md#direction-and-survey-update--29-december-2026). Next: AUX-AUDIT-v4 (JazzSAMBA, BPSD v3) is being drafted; not locked, no download approved. |
| 2026-12-29 | AUX-AUDIT-v4 (LOCKED by PhatLavar 2026-12-29, both downloads approved; `c92fb86`, `9285d4d`, tag `exp/aux-audit-v4`), verified with separate code: **BPSD v3 ADMIT** (124 of 127 recordings, 32 works, 3.550 h with each work once, `7` 0.987 h, `maj7` masked), **JazzSAMBA INCONCLUSIVE** (P1 60.6%, 45 songs, 2.056 h of 3.0 h needed). Docs: `docs/baselines/AUX_AUDIT_V4.md` + `-VIE.md`. No training approved. Next: open, PhatLavar decides. |
| 2026-12-29 | Reference check after AUX-AUDIT-v4, no new verdict: Chord-Jazzification (50 Excel files, download approved by PhatLavar, measurement only) gives P1 86.9%. By the reading fixed beforehand it says nothing about the 70% limit for played jazz; JazzSAMBA stays INCONCLUSIVE, limits stay. [Details](docs/baselines/AUX_AUDIT_V4.md#reference-check-after-the-audit-29-december-2026). Next: open, PhatLavar decides. |
| 2026-12-29 | F-MIX-v1 LOCKED by PhatLavar (FMIX-D1 to D6 as recommended), implemented (`045d3b4`), data stage passed 7 of 7 and pinned (`21090b4`, tag `exp/f-mix-v1`): BPSD 124 recordings, 5,096 windows, 535,007 labelled frames. Arms C0, R, RB, 6 new seeds; the outcome names F's official training set and leads to no further run. Not trained. Docs: `docs/teachers/F_MIX_V1.md` + `-VIE.md`. Next: PhatLavar runs t08 on Kaggle. |
| 2026-12-30 | F-MIX-v1 returned from Kaggle and verified (`50d6aa9`): **SONGS + RWC**, on the same 110 exposed songs. Sevenths at equal count: R − C0 +5.89 [3.21, 8.79], RB − R +0.88 [−1.44, 3.26] (+1.0 required); `min7` recall of RB against R −2.84 (limit −2.0). F's official training set is songs + RWC-Pop as in arm R (data recipe, not the teacher); BPSD is closed for F; no further training follows. Candidate: arm R, seed 20320110, state `00b4da46efa8…`, non-commercial. Frozen F + HMM unchanged. Docs: `docs/teachers/F_MIX_V1.md` + `-VIE.md`. Next: open, PhatLavar decides. |
| 2026-12-30 | Survey for `maj7`, `dim` and `sus`, requested by PhatLavar: nothing admitted, downloaded or approved. No ready-made set with legal audio and real songs found; POP909-CL is the first candidate for an audit. Docs: `docs/baselines/F_AUXILIARY_DATA_PLAN.md` + `-VIE.md`. Waiting for PhatLavar's answer on downloading its labels and MIDI. |
| 2026-12-30 | PhatLavar's stopping rule for F's data: POP909-CL is the last data trial, otherwise the recipe stays songs + RWC-Pop; common chord types must keep their level; then the three conditions of F-LEN-v1, HMM step included, not scheduled. Nothing is approved for download or training. Docs: `docs/baselines/F_AUXILIARY_DATA_PLAN.md` + `-VIE.md`. Next: F-POP-v1 draft, then PhatLavar's lock. |
| 2026-12-30 | F-POP-v1 LOCKED by PhatLavar (FPOP-D1 to D6 as recommended): last data trial for F, POP909-CL rendered by us as a first phase. Approved: four downloads (170,159,110 bytes, plus licence texts), running `fluidsynth.exe` locally, and stage 2 without a new approval if stage 1 passes every rule. Implementation in progress, no result. Docs: `docs/teachers/F_POP_V1.md` + `-VIE.md`. |
| 2026-12-30 | F-POP-v1 data stage complete at `exp/f-pop-v1-data` (`88972f9`): 13 of 13 checks pass, 904 of 906 songs, 49.32 h, 18,511 windows, 2.42 h of computing. Stage 2 (code `f7587cc`, notebook t09, tag `exp/f-pop-v1`) waits for PhatLavar's Kaggle run: 18 runs, about 8.6 GPU-hours (estimate), cap 10 h. No training result. |
| 2026-12-31 | T10 (`t10-teacher-replacement-v1`) LOCKED by PhatLavar, T10-D1 to D7 as recommended: one candidate, named by F-POP-v1's verified verdict, against the frozen F + HMM. One more opening of the 111 Billboard test songs is allowed, only for this comparison and only after the dev gate; `maj` limit relaxed from 3.0 to 5.0 and approved as a relaxation. Nothing run. F-POP-v1's Kaggle run has not started; it waits for the weekly GPU quota, expected around 2 January 2027. Docs: `docs/teachers/T10_TEACHER_REPLACEMENT.md` + `-VIE.md`. |
| 2027-01-01 | T10 amendment 1 by PhatLavar: R4's `maj` limit back from 5.0 to 3.0, before any candidate score. The 3.1-point gap given for the relaxation mixed T1's count with the F studies'; in one count it is 2.1. T10's code, config and tests are in `32fba7b` (still 5.0; amended code follows). Nothing run on the candidate. |
| 2027-01-01 | PhatLavar's idea of three phases for F (single chords, machine-made music, real songs) written down as an idea only: `docs/teachers/F_THREE_PHASE_IDEA.md` + `-VIE.md`. Not locked, nothing authorized; planning waits for F-POP-v1's final result. The stopping rule of 2026-12-30 still holds. |

## 10. Copyable onboarding prompt

```text
Read AI_HANDOFF.md at the root of PhatLavar/chord-practice-system first,
then follow its reading order and verify the active config/evidence.
Discuss with me in Vietnamese; maintain English-first project documentation.
Do not assume access to ignored artifacts, Drive files or installed skills.
Summarize the application, research contribution, active experiment,
latest user decision, pending evidence and next authorized action.
Flag material contradictions. Do not edit code, replace teachers or launch
training during onboarding. Ask me for the next task after that summary.
Keep AI_HANDOFF.md current as later decisions or results change state.
```
