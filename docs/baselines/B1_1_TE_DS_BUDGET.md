# B1.1: TE-DS budget and free-running learning curve

Prespecified on 4 December 2026 after the [B1 result](B1_TE_DS_RESULTS.md): validation Tetrads 19.53%, selected epoch 100, token CE still falling, train Tetrads 34.07% and substantial undersegmentation. This asks whether the declared budget constrained this adaptation and whether improved teacher-forced CE translates into better free-running recognition. No longer-budget GPU result has been observed.

## Fixed condition

Use [ted-b11-budget300.json](../../configs/baselines/ted-b11-budget300.json). Relative to original B1, only the epoch cap changes from 100 to **300**, the protocol name changes, and explicit milestone diagnostics are added. Seed 20261119, model, split, CQT, vocabulary, Adam/LR, global batch 32/microbatch 4, augmentation policy, greedy decoder and strict validation-token-CE selection stay fixed. The loader compares the original config with the verified control, then rejects undeclared differences in the budget recipe.

This is a **fresh run**, not checkpoint continuation. The existing best.pt lacks optimizer/RNG state. B1's 100-epoch output remains the control; its weights are not training initialization. Reuse only source-compatible feature caches. The isolated profile and training process must share matching fresh initialization.

Keep patience 10 and the original plateau scheduler active. Maximum is 3,900 optimizer updates if all 300 epochs complete; early stopping can end it sooner. No new corpus, decomposition, class weighting, architecture or confidence threshold is introduced.

## Predeclared observations

At epochs **100, 200 and 300**, if reached, retain the current model checkpoint and measure:

- Clean training token CE on all 394 admitted training targets.
- Full SOS-only validation decoding on all 100 crops / 60 recordings, with Root/MajMin/Triads/Tetrads, quality-duration support, segmentation and forced stops.
- Current epoch, optimizer updates, model-state hash and monitoring elapsed time.

Monitoring runs after that epoch's validation/selection/scheduler decision. It does not update weights, choose checkpoints, change LR or reset patience. It restores Python, NumPy, CPU Torch and active CUDA RNG streams plus the model mode, and checks unchanged model state. No reference tokens or boundaries enter decoding. The primary final checkpoint is still the earliest minimum validation token CE; the best Tetrads milestone is not substituted as the primary outcome.

If early stopping prevents a milestone, report it as **unreached**, with no fabricated zero score. Milestones are points on one correlated optimization trajectory, not independent seeds; do not average them or report their standard deviation as seed uncertainty. Selected-checkpoint clean train CE and ordinary full validation output are also retained. These monitors do not compute full training-audio recognition; post-hoc full-train inference can follow archive verification when needed.

## Check the original endpoint

The committed [control100.json](../../reports/baselines/b1-ted-guitarset/control100.json) carries the verified B1 history, metrics, initialization and runtime/feature identities. The run identity binds its checksum. If epoch 100 is reached, the notebook reports initial-weight match, epoch-100 state match, runtime match, feature-byte match, first-100 validation-CE maximum difference and the raw epoch-100 Tetrads alongside the original control.

These checks are observations, not a promise of bitwise reproducibility across hardware/software. A material change in the repeated first-100 trajectory weakens attribution to the extra budget and must be discussed before claiming a clean budget effect. The original control and all milestone outcomes remain visible. No unseen test set or published-paper equivalence is implied by reuse of this development split.

## Kaggle execution

1. Import [b05_ted_budget300.ipynb](../../notebooks/baselines/b05_ted_budget300.ipynb) as a new notebook. Enable Internet and a GPU. Keep original b04 for the original B1 condition.
2. Keep the new RUN_TAG b11-ted-budget300-seed20261119 and run setup/preparation. The notebook clones/verifies the same pinned author source and downloads/verifies the same original archives. Cache preparation remains CPU; existing matching caches are checked before reuse.
3. Run CPU smoke: four recordings, two epochs, batch 5/microbatch 2, decode limit 8 and observations at epochs 1/2. It exercises both observation branches; its scores are pipeline diagnostics.
4. Run the fresh CUDA profile, then budget screening. The notebook preserves the original selection rule and requires matching profiles. Read milestone/current-state results separately from CE-selected final results.
5. Run export after the endpoint comparison cell. Download **b11-ted-budget300-seed20261119-results.zip** into local runs/imports/.

Milestone snapshots live in screening/milestones/epoch100/, epoch200/ and epoch300/, each with model.pt, metrics.json and raw validation predictions. screening/milestones.json lists reached observations. Root budget-comparison.json records the original-endpoint check and is required for export. Parent manifests seal all nested snapshots and predictions. Export retains the four-stage/profile/source guards and excludes raw audio/features/author source.

The archive can be substantially larger than B1 because it retains multiple full-model snapshots. Monitoring adds cost; its elapsed time is recorded and must not be presented as pure optimizer throughput. No exact Kaggle duration is promised. Interrupted training remains nonresumable; preserve evidence and use a fresh RUN_TAG. Milestone model.pt files are evaluation snapshots, not optimizer/RNG continuation checkpoints.

## Local proof and limits

Executed the actual b05 preparation/smoke cells against the native model and admitted cache, with only project location/RUN_TAG redirected. Both smoke milestones complete and checkpoint-selected weights/loss history match the original B1 two-epoch CPU smoke. Tests cover stochastic training/RNG preservation, restoration after diagnostic failure, CE selection independent of milestone Tetrads, explicit unreached epochs, config-control guards, endpoint comparison and positive/incomplete ZIP export. Evidence is recorded in [local verification](../../reports/baselines/b11-ted-budget-local-check/verification.json).

No 300-epoch GPU run, runtime fit, generalization improvement or teacher promotion is claimed. After the returned archive is verified, inspect both fitting and recognition curves before choosing another recipe. Continue SWD admission separately; this condition provides the single-source control for future per-source/cross-source/mixture experiments.
