# B1.1: TE-DS budget and free-running learning curve

Prespecified on 4 December 2026 after the [B1 result](B1_TE_DS_RESULTS.md): validation Tetrads 19.53%, selected epoch 100, token CE still falling, train Tetrads 34.07% and substantial undersegmentation. This asks whether the declared budget constrained this adaptation and whether improved teacher-forced CE translates into better free-running recognition. The subsequently returned GPU run is verified below: **23.04% validation Tetrads at selected epoch 128**, with patience-based stopping at 138.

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

That local implementation proof did not execute CUDA training. The returned long-budget screen now supplies the following result; epochs 200/300 were not reached because the retained stopping rule fired. Additional seeds, other GPU runtimes and a qualified final teacher remain unverified. Continue SWD admission separately; this condition provides a provisional single-source control for future per-source/cross-source/mixture experiments.

## Verified GPU result

Verified on 4 December 2026 from b11-ted-budget300-seed20261119-results.zip, SHA-256 4f60602e8f1bbe98f95aa90ebcf290135bea8d742ed6377a81151bd7a91666ab. All stages record revision 63720498fbbe50b32602eff123b6b06b30e392f0. ZIP CRC and 159 export hashes, all four stage/child inventories, 64 source hashes, config/control binding, fresh initialization/profile links and input metadata/target/reference hashes pass. The Windows control-report hash is verified against its LF-normalized Git representation; no input or historical artifact is modified.

The repeated **entire first-100 history is identical** to original B1. Initial weights, epoch-100 state, runtime and feature bytes match. All 100 epoch-100 validation token sequences and metrics match B1. Exact tensor comparison of the saved epoch-100 snapshot with original B1 best.pt also passes. This supports the within-seed budget comparison; it does not create an independent replication seed.

| Metric | Original epoch-100 B1 | CE-selected epoch 128 | Gain |
|---|---:|---:|---:|
| Root | 29.95% | 34.96% | +5.01 points |
| MajMin | 35.21% | 41.27% | +6.05 points |
| Triads | 22.59% | 26.47% | +3.88 points |
| Tetrads | 19.53% | 23.04% | +3.52 points |

The best validation token CE is 1.315343 at epoch 128, versus 1.418265 at 100. The selected checkpoint has 1,664 optimizer updates; training completes 138 epochs / 1,794 updates and 54,372 crop presentations. Epochs 129–138 contain no new CE minimum, giving stale=10. LR reductions occur after epochs 117 (1e-5→5e-6), 132 (→2.5e-6) and 136 (→1.25e-6). Every scheduler/selection/patience/token/update decision is independently replayed. Milestone 100 is reached; 200/300 are explicitly unreached, not zero-scored or missing due to export failure. No claim is possible about their recognition scores.

The result was selected by CE before its recognition score was known, not by choosing a favorable Tetrads milestone. Independent reconstruction rescored the selected 60 timelines/100 crops and every returned smoke/full milestone. There are zero forced stops for both full epoch-100 and selected-128 outputs.

Same-seed BTC batch 16 reaches 24.08% Tetrads, leaving TE-DS **1.04 points lower**; Root also remains lower (34.96% versus 44.13%). Different native inputs, OOV supervision, objectives, selection and compute prevent an architecture-only comparison. The observed +3.52-point gain applies to this one matched seed on the exposed GuitarSet development split, not an established multi-seed or untouched-test improvement.

Segmentation improves but remains limited: predicted merged segments rise from 402 to 435 against 736 references; weighted over/under becomes 0.92350/0.58213 versus 0.92148/0.53356. Forty-nine crops still predict fewer events than their target and 26 collapse a multi-event target to one predicted event. Undersegmentation remains a concern. Gain is mostly on maj/min; min7 gains 3.73 correct seconds, while dominant seventh, maj7, both sixth qualities, hdim7 and dim7 have zero correct validation Tetrads duration. More predicted quality labels alone do not establish useful precision/coverage.

The T4 screening reports 752.90 seconds (12.55 minutes), including the epoch-100 monitor's 12.16 seconds; initialization/cache preparation are excluded. Peak allocated CUDA memory is 605,014,528 bytes. Monitoring/checkpoint I/O is included, so this is not an isolated optimizer-throughput comparison.

## Read-only source-fit check

CPU replay of the selected epoch-128 checkpoint reproduces all **100/100 validation token sequences** and all four CUDA scores exactly. Clean train/validation token CE is 0.39935632/1.31534305, consistent with the GPU exports within the recorded numerical differences. Local native CQT comes from a different Torch environment; exact token/score agreement is tested rather than assuming bitwise feature identity.

Post-hoc full training-audio inference covers 240 recordings / 400 crops, including six audio-only feature crops whose targets were excluded by admission. No targets or optimizer steps are added. It gives train Tetrads **46.18%**, versus B1's 34.07%, while validation improves from 19.53% to 23.04%. The train–validation gap therefore grows from **14.54 to 23.14 percentage points**. Model/checkpoint hashes remain unchanged, and train decoding has zero forced stops. CPU replay takes approximately 323.13 seconds, not a GPU throughput estimate.

The extra budget improves source fit and validation recognition at this seed, but much more of the gain is on training audio. Generalization and complex-quality recognition remain limiting. This supports investigating data diversity and source admission rather than assuming that another cap increase solves the problem. Full training-audio scores are post-hoc CPU diagnostics, not the validation-selected objective or original GPU train exports.

Evidence: [verification](../../reports/baselines/b11-ted-budget300/verification.json), [independent scoring](../../reports/baselines/b11-ted-budget300/diagnostics.json), [checkpoint replay](../../reports/baselines/b11-ted-budget300/checkpoint-replay.json) and [comparison](../../reports/baselines/b11-ted-budget300/comparison.json). Imported artifacts remain under runs/b11-ted-budget300-seed20261119/. No training code/config/notebook is changed by result verification; the matching-source 120-test proof is reused.

Retain this budget recipe as a provisional event candidate and preserve original B1/BTC/TCN controls. Do not keep raising the cap to force 300 epochs after valid patience stopping. The effect needs matched additional seeds before being presented as stable; SWD composition/timing/feature admission remains the next data-diversity dependency for both F/E and the declared per-source/cross-source/mixture matrix. This result neither proves that mixing will help nor qualifies a final teacher.
