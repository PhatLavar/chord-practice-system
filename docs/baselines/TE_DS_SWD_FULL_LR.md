# SWD full-corpus TE-DS learning-rate comparison

Prepared 4 December 2026. Run [b08_ted_swd_full_lr3e5.ipynb](../../notebooks/baselines/b08_ted_swd_full_lr3e5.ipynb) on Kaggle with Internet and a GPU. This is the next development experiment after the [verified four-crop fitting probe](TE_DS_SWD_DIAGNOSTIC.md#verified-paired-gpu-result). Its passing LR 3e-5 result motivates testing recognition on held-out recordings; it does not establish that recognition will improve.

## Fixed question and recipe

Does changing only the initial Adam learning rate from 1e-5 to 3e-5 improve the selected model's full-SWD free-running recognition? The [candidate config](../../configs/baselines/ted-swd-lr3e5.json) is checked against the verified control config and rejected if any other setting differs. Both use:

- Composition fold 0, seed 20261119: 38 train recordings / 19 works; 10 validation recordings / 5 works. Both performances of a work stay together.
- The same native 257 × 144 log-CQT, explicit 289-token vocabulary, full-size encoder/decoder and weighted token CE. No augmentation, new architecture or pretraining.
- Global batch **32**, microbatch **4**, maximum **300 epochs**, patience **10**, original Adam betas/epsilon/weight decay and plateau-scheduler settings. This full-corpus batch differs from the four-crop fitting batch of 4.
- Fresh initialization, earliest strict minimum validation token CE selects the checkpoint, and no continuation from either memorized four-crop checkpoint.
- All 259 encodable train crops; validation CE uses the same 64 encodable targets. Final SOS-only greedy inference covers **all 66 validation audio crops**, including the two unencodable targets, against unquantized detailed references.

These are epochs over the full training subset, not the 300 optimizer updates in b07. Early stopping can finish before epoch 300. Do not force training to the cap, change stopping after inspecting scores, or reselect a checkpoint by Tetrads.

## Reuse control only when conditions match

[full-control.json](../../reports/baselines/b1-swd-fe/full-control.json) preserves the previously verified LR 1e-5 control: Tetrads 19.51%, selected epoch 93, stop 103, 837 selected / 927 total updates. It includes the original configuration, source/runtime/effective-policy identity, cache metadata, initialization hash and complete metrics. This is a versioned verified summary, not a replacement for the original archive/checkpoint.

After preparing the full cache, b08 runs an isolated candidate CUDA profile. The comparison helper checks the profile's fresh initialization, exact cache metadata hash, runtime (Torch, NumPy, mir_eval, Python and device), effective policy and every original source-file hash against the control. New experiment-only helper files may be present; none of the original model/trainer/data files may change for historical reuse.

- If all conditions match, control_mode is **verified_historical_control**. Reuse the verified control and train only the new candidate.
- If any condition differs, control_mode is **fresh_paired_control**. Automatically profile/train a fresh LR 1e-5 control, then train the candidate in the same environment. Their complete source/data/runtime/effective identities and initialization must match after allowing only the LR config difference. The old 19.51% is then context, not the matched comparator.

The matching decision is saved before training. A real code/data/runtime change is not silently treated as an LR-only comparison against old results. A changed source/config/device or incomplete prior stage cannot resume; inspect it and use a fresh run tag. Do not copy arbitrary old stage folders into this experiment.

## Run and return artifacts

Import b08 as a new Kaggle notebook and run cells in order:

1. Install/import the current project, run tests and verify the pinned author checkout.
2. Download SWD automatically; reuse its cache only after identity/artifact checks.
3. Run candidate CPU profile plus two-epoch smoke on four recording prefixes. Its short decode budget and scores are pipeline diagnostics, not recognition evidence.
4. Prepare all 48 recordings, profile on CUDA and record control matching. If required, run the fresh paired control automatically.
5. Train candidate LR 3e-5 from fresh weights. Print the matched control/candidate scores and percentage-point differences.
6. Verify four stages (historical reuse) or six (fresh control), exact inventories and profile links. Recompute comparison and check unchanged full-validation/CE coverage and scoring denominators. Export **swd-ted-full-lr3e5-seed20261119-results.zip**.

Download that ZIP into local runs/imports/. It includes all executed checkpoints, histories, predicted LABs/tokens, configuration/cache/index/reference metadata, the control snapshot, matching decision and comparison. It excludes original/derived audio, input features and author source. A fresh-control fallback can add a full control training job and checkpoint; the notebook prints which mode it chose.

## Evaluate the returned result

The principal recognition comparison is duration-weighted raw-reference Tetrads on the fixed validation recordings. Also retain Root/MajMin/Triads, per-quality eligibility/correct durations, segmentation, forced stops, CE coverage, selected epoch, optimizer updates, runtime and memory. Token CE remains the checkpoint criterion and is not a substitute for free-running recognition. A fixed max-epoch/patience recipe can produce different update totals as LR changes; this evaluates the declared training policy, not equal compute.

During import, independently reconstruct scores/timelines, replay the selected checkpoint and measure training-audio source fit as in the original screen. This post-hoc check should distinguish a train-only fit gain from held-out improvement. A positive one-seed development result warrants confirmation before broader corpus/student work; retain regressions and negative outcomes. No LR is declared universally optimal or selected as a final teacher from b07 memorization.

## Local proof and limits

[Preparation verification](../../reports/baselines/b1-swd-fe/full-lr-setup.json) records real b08 preparation/CPU smoke, control-snapshot provenance and regression/static checks. Tests execute the actual notebook matching/training/export cells with synthetic stages for both control modes, reject changed checkpoints and disallow altered configs, smoke comparisons, coverage or scoring denominators. Synthetic score differences are software fixtures, not empirical LR outcomes.

Full-corpus CUDA candidate/fallback training has **not run locally**. The original trainer, model, data and previous notebooks remain unchanged. No new dependency is added.

All 134 project tests pass; static checks cover 25 notebooks and 32 configurations. The actual preparation/CPU-smoke cells execute locally; both CUDA control-mode orchestration/export branches are tested with fixtures. If an existing cache fails its own identity check, choose a fresh cache path rather than overwriting it; matching/fallback compares valid caches only.
