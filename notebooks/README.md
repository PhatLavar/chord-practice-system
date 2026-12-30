# Notebook entry points

## Pinned revisions (since 11 December 2026)

Every notebook runs the code of a fixed git tag, not the current `main`. Its setup cell sets `REVISION`, runs `git fetch --tags origin` and `git checkout --detach REVISION`, and prints the revision before installing the package. Refactoring `main` therefore cannot change what an existing notebook runs.

| Notebooks | `REVISION` |
|---|---|
| p0/, p1/, p2/, baselines/ (b01–b21), student/s01 | `legacy/pre-refactor-2026-12-11` |
| student/s02a | `exp/s2a-pseudo-labels-v1` |
| teachers/t02 | `exp/f-aux-v1`. Kaggle GPU T4, Internet on; Input `f-aux-v1-inputs.zip` as a **PRIVATE** dataset; output `f-aux-v1-results.zip`. Status: run and verified on 25 December 2026, do not run again ([results](../docs/teachers/F_AUX_V1.md#10-results-25-december-2026)) |
| teachers/t03 | `exp/f-aux-v2`. Kaggle GPU T4, Internet on; Input: the existing **PRIVATE** dataset with `f-aux-v1-inputs.zip`; output `f-aux-v2-results.zip`. Status: run and verified on 25 December 2026, do not run again ([results](../docs/teachers/F_AUX_V2.md#11-results-25-december-2026)) |
| teachers/t04 | `exp/f-len-v1`. Kaggle GPU T4, Internet on; no Input; output `f-len-v1-results.zip`. Status: run and verified on 26 December 2026, do not run again ([results](../docs/teachers/F_LEN_V1.md#12-results-26-december-2026)) |
| teachers/t05 | `exp/f-len-v2`. Kaggle GPU T4, Internet on; no Input on a first run; output `f-len-v2-results.zip`. Status: run and verified on 27 December 2026, do not run again ([results](../docs/teachers/F_LEN_V2.md#14-results-27-december-2026)) |
| teachers/t06 | `exp/f-aam-v1`. Kaggle GPU T4, Internet on; Input `f-aam-v1-inputs.zip` as a **PRIVATE** dataset; output `f-aam-v1-results.zip`. Status: run and verified on 28 December 2026, do not run again ([results](../docs/teachers/F_AAM_V1.md#training-28-december-2026-no-useful-gain)) |
| teachers/t07 | `exp/f-rwc-v1`. Kaggle GPU T4, Internet on; Input `f-rwc-v1-inputs.zip` as a **PRIVATE** dataset, notebook **PRIVATE**; about 7 to 8 hours; output `f-rwc-v1-results.zip`. Status: run and verified on 29 December 2026, do not run again ([results](../docs/teachers/F_RWC_V1.md#training-29-december-2026-rwc-helps-candidate-only)) |
| teachers/t08 | `exp/f-mix-v1`. Kaggle GPU T4, Internet on; Input `f-mix-v1-inputs.zip` as a **PRIVATE** dataset, notebook **PRIVATE**; about 7.6 hours (estimate); output `f-mix-v1-results.zip`. Status: run and verified on 30 December 2026, do not run again ([results](../docs/teachers/F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted)) |
| teachers/t09 | `exp/f-pop-v1`. Kaggle GPU T4, Internet on; Input `f-pop-v1-inputs.zip` as a **PRIVATE** dataset, notebook **PRIVATE**; about 8.6 hours of training (estimate), cap 10 h; output `f-pop-v1-results.zip`. Status: **waiting for PhatLavar's run** ([steps](../docs/teachers/F_POP_V1.md#13-run-steps)) |
| auxaudit/a01 | `exp/aux-audit-v1` (kept unchanged as the v1 record; A7 moved to a02 under AUX-AUDIT-v1.1 D5, do not run a01) |
| auxaudit/a02 | `exp/aux-audit-v1.1` (use the notebook on `main`: the copy at the tag fails in the setup cell, fixed in `ec32f44`) |
| auxaudit/a03 | `exp/aux-audit-v2` (use the notebook on `main`: the final manifest hash was added in `ed7c6c1`, after the tag). Kaggle CPU, Internet on; Input `aux-audit-v2-nnls-probe.zip`; output `aux-audit-v2-nnls-probe-results.zip`. Status: run and imported on 24 December 2026 (`e64f826`), A7 PASS for both datasets |

Code for closed experiments was removed from `main` on 11 December 2026 and exists only at the legacy tag. That includes the `tools/*.py` and `acr.experiments.*` commands named in the sections below. To run one outside Kaggle, use a `git worktree` at that tag, as described in the [structure guide](../docs/architecture/PROJECT_STRUCTURE.md#reproducing-a-retired-experiment). A new experiment notebook pins its own `exp/<id>-v<N>` tag. The [experiment registry](../docs/EXPERIMENTS.md) lists each experiment's notebook, tag and revision. Re-import a notebook into Kaggle after its setup cell changes; an older saved draft that still pulls `main` will run the wrong code.

## History

[b14 E waveform augmentation](baselines/b14_e_waveform_augmentation.ipynb) has verified GPU results in its [English](../docs/baselines/E_AUGMENTATION_INSTRUCTION.md) and [Vietnamese](../docs/baselines/E_AUGMENTATION_INSTRUCTION-VIE.md) instructions. The four E-only conditions complete 1,800 updates each; all 32 endpoints independently rescore and 24 selected-checkpoint sample sequences replay exactly. Chroma augmentation helps SWD but hurts GuitarSet, and premature EOS increases. Keep the fresh chroma control as the B6 reference. No next GPU run is launched; SECD/isolated-guitar remain a separate future F proposal.

The [E target-policy comparison](../docs/baselines/E_TARGET_POLICY_PLAN.md) is implemented in [B15](baselines/b15_e_target_policy.ipynb): two fresh chroma E runs on common crops, 1,800 updates each, one seed, no early stopping. GPU results are verified: backoff-minus-strict Tetrads is +4.093 points GuitarSet / −0.961 SWD. The instruction page records X, EOS and quality tradeoffs; no next run is launched.

The newest frontend study is [b11 CQT/chroma for F/E](baselines/b11_cqt_chroma_fe.ipynb), with [English](../docs/baselines/FRONTEND_COMPARISON_INSTRUCTION.md) and [Vietnamese](../docs/baselines/FRONTEND_COMPARISON_INSTRUCTION-VIE.md) instructions. Four fresh mixture-B runs compare native CQT with author NNLS-24; no Billboard or student. The one-seed result is verified: chroma improves selected Tetrads on both corpora for F/E, with weak event/rare-quality results and segmentation tradeoffs retained. See the instructions for independent scoring and checkpoint replay. The next entry point is [b12 paired seed confirmation](baselines/b12_cqt_chroma_fe_seed_repeat.ipynb), with [English](../docs/baselines/FRONTEND_REPEAT_INSTRUCTION.md) and [Vietnamese](../docs/baselines/FRONTEND_REPEAT_INSTRUCTION-VIE.md) instructions: seeds 20261120/20261121, eight fresh full runs. The imported GPU repeats are audited and independently rescored; see the instructions for three-seed results and checkpoint replay. F gains repeat on both corpora; E gains are inconsistent per corpus. Auxiliary datasets remain deferred.

Notebooks are grouped by phase and source. Import the desired file into Kaggle and run cells in order; use the current file rather than an old saved draft with flat script paths.

| Folder | Role |
|---|---|
| p0/ | Initial Billboard audit and timeline visualization |
| p1/ | Historical frame-teacher baselines/ablations |
| p2/billboard/ | Oracle event teacher and sampling/seed studies |
| p2/jaah/ | Auxiliary-source F/E experiments |
| p2/guitarset/ | Audio CQT, player split, augmentation and repeats |
| baselines/ | Stage B literature-baseline screening |
| teachers/ | Teacher F training with auxiliary data (F-AUX-v1, F-AUX-v2, F-AAM-v1) and training length (F-LEN-v1, F-LEN-v2) |

The latest historical repeat notebook is [02k](p2/guitarset/02k_guitarset_transposition_repeats.ipynb); its results are already verified. Current Stage B uses [b01 BTC](baselines/b01_btc_guitarset.ipynb): CPU smoke, GPU profile, one-seed GuitarSet screening and export. Read [B1 instructions](../docs/baselines/B1_BTC_INSTRUCTION.md) before running it; GPU/full-screening results do not exist yet. See [the structure guide](../docs/architecture/PROJECT_STRUCTURE.md) and [Stage B plan](../docs/baselines/BASELINE_AND_CORPUS_PLAN.md).

Setup checks out the pinned `REVISION` (see above), installs the acr package and activates project/src in the already running notebook kernel. The explicit activation is needed because a newly installed editable .pth is not automatically re-read in that process. Setup prints the imported package path; CLI subprocesses continue to use the installed package. Project CLI calls use python -m acr..., while reusable implementations stay under src/acr/. Historical run data/config hashes are not rewritten during the file migration. Existing saved Kaggle drafts need updated cells; see the [live-kernel import fix](../docs/baselines/B1_BTC_INSTRUCTION.md#fixing-a-missing-acr-import-in-an-existing-draft).

[B16 complete run plus diagnosis](baselines/b16_e_full_common_prefix.ipynb) now includes B15 setup/data/two fresh training runs followed by frozen full-prefix CPU diagnosis. Run it in a fresh Internet/GPU session; the diagnosis JSON is included in the two-file result export. Prior session assets are unnecessary. Full B16 results are verified: identical B15 selected states/scores, with new common-prefix EOS evidence on all 98/64 eligible validation crops. See the E target-policy instructions; this is the same seed, not a new independent seed.

[B17 frozen EOS screen](baselines/b17_frozen_eos_screen.ipynb) uses original B16 ZIPs as Kaggle Input in a fresh session, rebuilds validation features and runs inference only at alpha 0/0.5/1. Download one result ZIP. The returned sweep is verified: 332 exact zero replays and 12 rescored endpoints; recognition improves with EOS/fragmentation/quality tradeoffs. See EOS review instructions.

[B18 matched component probe](baselines/b18_matched_component_probe.ipynb) restores the original B16 ZIPs (including .zip.bin inputs) in a fresh session and probes train/development with shared strict prefixes. No training; download one result ZIP. See the component probe plan for conditional-metric limits.

B18 returned results are audited in the component-probe instructions: both incomplete training classification and matched development gaps remain, especially SWD. The probe is complete; no repeat notebook run is needed.

[B19 E source-loss control](baselines/b19_e_source_loss.ipynb) runs two fresh B16-backoff chroma models in a new session (1,800 updates each; one seed; no early stopping). No prior ZIP Inputs. Setup, smoke, fixed diagnostics and the B18 matched probe are included; download both result/checkpoint ZIPs. See [instructions](../docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md#implemented-b19--8-december-2026).

B19 returned results are [audited](../docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b19-gpu-result--8-december-2026): source_mean gains GuitarSet but regresses SWD and fails the joint screen. This experiment is complete; preserve both ZIPs and do not repeat the same notebook run.

Application clarified after B19: full mixed-instrument songs, not isolated guitar. The [current teacher decision/report](../docs/baselines/teacher-review/TEACHER_F_E_REPORT.md#current-decision-for-song-to-chord-accompaniment--8-december-2026) prioritizes read-only B13 Billboard reliability analysis next. No new training notebook is required for this consolidation.


## B20: bounded three-corpus E encoder warmup

[b20_e_encoder_warmup.ipynb](baselines/b20_e_encoder_warmup.ipynb) runs two fresh E conditions on Billboard + GuitarSet/SWD whole-record NNLS24. Each uses 400 prefix + 1,800 sequence updates; only the prefix objective changes. Frame-CE encoder warmup is inspired by released code, not a reproduction of paper MSE pretraining. Fresh-session setup prepares all inputs; no old ZIP Input is needed. Download both result/checkpoint ZIPs. See the [fixed screen, limits and stop rule](../docs/baselines/E_ENCODER_WARMUP.md). Returned [GPU results](../docs/baselines/E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026) fail the fixed screen: Billboard/SWD Tetrads improve but GuitarSet and Billboard timing regress. B20 is complete; preserve both ZIPs, do not repeat this unchanged run. Next is student-protocol design, not another E sweep.


## B21: boundary-aware segmental E′

The later [frozen-E selector qualification](../docs/student/E_SELECTOR_QUALIFICATION.md) runs locally with `python tools/qualify_e_selector.py`, **without a notebook or GPU**. It is complete: mean useful-mass gain+0.488 points, below its+1-point cost gate. Do not rerun B21 to proceed. The separate ordinary student pilot now has the S1 notebook below; full CUDA results remain pending.

[b21_e_segmental.ipynb](baselines/b21_e_segmental.ipynb) reproduces three Billboard + GuitarSet/SWD NNLS24 conditions: frame-flat, span-flat, span-factor. Each runs 1,800 updates, seed20261119, no early stopping; own-boundary Billboard Tetrads selects checkpoints. Gold-span training/oracle evaluation stay separate. Fresh session, no old ZIP Inputs; download both results/checkpoint ZIPs. [Verified result and limits](../docs/baselines/E_SEGMENTAL.md#verified-gpu-result--9-december-2026): Billboard Tetrads 50.50/48.25/44.96%, pooling and factorization fail the fixed admission screen. B21 is closed; rerunning is not the recommended next step. B20 remains closed too.


## S1: compact student with human annotations and both frozen teachers

[student/s01_hard_transfer.ipynb](student/s01_hard_transfer.ipynb) is ready for a fresh Kaggle session. Attach one `s1-frozen-fe-teachers-v1.zip` Dataset Input; its ZIP/expanded forms are verified. This nine-file original-byte subset avoids the full results archive's `#` filenames rejected by Kaggle. The notebook restores B13 F/E, prepares the existing three NNLS24 caches, generates a shared train-only target bank and profiles/trains human/F/E/FE students. Full:one seed,2000 updates/arm, no early stopping; smoke:two updates/arm, full topology. Download both `s1-hard-transfer-seed20261119-results.zip` and `s1-hard-transfer-seed20261119-results-checkpoints.zip` (four selected student weights only). [English protocol](../docs/student/S1_INSTRUCTION.md), [Vietnamese](../docs/student/S1_INSTRUCTION-VIE.md). Local49-test/real-CPU-smoke proof passes; full CUDA performance is pending.
