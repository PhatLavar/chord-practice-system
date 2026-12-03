# B1: TE-DS GuitarSet screening results

Verified on 4 December 2026 from b1-ted-guitarset-seed20261119-results.zip, SHA-256 4f6ce79b0e7a04d9b8366d5f87e47bc8da4ee64edd68a286c24782a102542d40. All four stages record revision e7d21254e5574d7311cd2d2e3be057865ddb1a60. This is the first single-seed event baseline under the [prespecified protocol](B1_TE_DS_INSTRUCTION.md), not a final teacher or paper-benchmark reproduction.

**Validation Tetrads is 19.53%, below same-seed BTC batch 16 at 24.08%.** The archive is valid and independently rescored; preserve this result. The run reaches its 100-epoch budget while validation token CE is still improving. It does not stop because early-stopping patience was exhausted.

## Integrity and protocol

ZIP CRC, all 80 export-manifest hashes, exact archive inventory, all four complete stage manifests and their child hashes pass. Verified all 64 source hashes, the unchanged config, smoke overrides, cache metadata/index/reference hashes, matching profile/training initial states and profile links. All 500 crop decisions and original references match the independently admitted local source: 394 train targets, six excluded train targets and all 100 validation crops across the 240/60 recording split. No outer-test recordings or SWD examples are used.

Replayed every epoch's strict-minimum selection, earliest-tie policy, patience, scheduler, update count and supervised token accounting. The full condition has 13 updates, 7,900 train target tokens and 1,906 validation target tokens per epoch. The selected epoch is 100, with 1,300 selected/total updates and 39,400 train crop presentations. The LR remains 1e-5 throughout; 98 epochs set a new validation best and maximum stale count is one. The plateau LR scheduler never triggers.

Validation CE falls from 4.73065 at epoch 1 to 2.02068 at 50, 1.50146 at 90 and 1.41827 at 100. This supports examining the declared budget rather than treating this endpoint as a converged run. It does not show that longer training will improve free-running recognition: CE and recognition are distinct, and intermediate checkpoints were not retained for recognition-curve reconstruction.

Tesla T4 / PyTorch 2.11.0+cu130 profile passes. Peak allocated memory is 448,336,896 bytes for the isolated profile and 605,014,528 bytes for screening. Reported screening elapsed time is 501.34 seconds (8.36 minutes), excluding initialization and cache preparation but including training, validation and final decoding. These are this run's measurements, not guaranteed session duration or matched-compute comparisons.

## Recognition and segmentation

| Raw-reference metric | TE-DS | BTC batch 16, same seed | Difference |
|---|---:|---:|---:|
| Root | 29.95% | 44.13% | −14.18 points |
| MajMin | 35.21% | 49.50% | −14.29 points |
| Triads | 22.59% | 31.93% | −9.35 points |
| Tetrads | 19.53% | 24.08% | −4.56 points |

Both systems use the same GuitarSet development recording split and raw-reference denominators. Front ends, losses, unknown supervision, decoder, checkpoint criterion, parameter count and optimization budgets differ. This is a baseline-system comparison, not an isolated architecture or matched-compute ablation. It is not a comparison with Billboard P1 frame accuracy or old oracle-boundary E accuracy.

Independent reconstruction of all generated crop tokens reproduces all 60 saved LAB timelines, per-recording/corpus correct/eligible/excluded seconds, per-quality Tetrads durations and segmentation scores. All 100 crops end naturally, with **zero forced stops**.

After merging identical adjacent labels, the predictions contain 402 segments versus 736 raw-reference segments. Duration-weighted over/under scores are 0.92148/0.53356 (higher is better), consistent with undersegmentation as a concern. Of 100 crops, 56 predict fewer events than their mapped target, 29 the same number and 15 more. Forty-three crops predict a single event; 28 of those have multi-event targets, so the count is not explained entirely by short single-chord tails. These are descriptive diagnostics, not statistical significance or gold-prefix inference.

Prediction durations are approximately 787.00 seconds maj, 742.01 X, 220.41 min, 68.86 dominant seventh, 6.60 maj7 and 3.20 min7. There is no predicted maj6/min6/hdim7/dim7 duration. Raw-reference Tetrads correct duration is zero on maj7, min7, both sixth qualities, hdim7 and dim7; dominant seventh contributes only 1.25 correct seconds. Weak complex-chord behavior therefore remains unresolved.

## Unknown supervision and post-hoc label diagnostics

The CE target maps unsupported complete chords to X, whereas raw-reference Tetrads can score some of those detailed chords. This is a declared objective/evaluation difference, not a reason to exclude difficult reference regions from the headline score.

On the reference-supported subset, TE-DS reaches 28.83% Tetrads versus BTC's 36.68%. TE-DS predicts X during 408.95 of 1,165.52 supported-reference seconds (35.09%), and during 333.05 of 662.55 unknown-target seconds. Thus weak recognition is not explained solely by treating OOV as unknown. Unquantized mapped-target duration equality, including X, is 36.60% for TE-DS; this post-hoc training-label diagnostic must not replace the 19.53% raw-reference result or be used for checkpoint selection.

See [comparison.json](../../reports/baselines/b1-ted-guitarset/comparison.json) for counts and clearly separated definitions. No calibrated component-confidence, precision/coverage or rare macro-event-recall claim is made from these duration measures.

## Checkpoint and remaining interpretation

The selected state loads strictly into the full native unknown-289 model. Read-only CPU validation replay reproduces all 100 complete token sequences and all four duration scores exactly. Local native CQT feature bytes differ from the exported Kaggle feature-file hash across PyTorch environments; token/score agreement is verified despite that difference, not assumed or described as bitwise feature reproduction. Clean CPU token CE is 0.64802 on the 394 training targets and 1.41826509 on validation, versus exported GPU validation CE 1.41826511. No optimizer step or checkpoint reselection is involved.

Post-hoc free-running inference on **all 240 training recordings / 400 audio crops** gives train Tetrads **34.07%**, Root 43.42%, MajMin 54.29% and Triads 37.51%, with zero forced stops. This leaves a **14.54-point train–validation Tetrads gap**. Six audio-only feature crops were extracted for this diagnostic because their targets were excluded by the training grid gate; their original audio is scored without creating training targets or performing any update. Training-token CE still uses only the original 394 encodable targets. The model-state hash and original checkpoint file hash remain unchanged after all 500 train/validation crop decodes.

Both limited source fit/free-running behavior and a material generalization gap are present. A passing two-clip fitting gate is not sufficient evidence of full-source fitting. The declining CE at the cap motivates a controlled budget diagnostic, but does not establish pure undertraining or guarantee that extra epochs will help. A future extension must start fresh with the declared optimizer/RNG protocol: best.pt contains model weights and selection metadata, not a restorable optimizer/RNG continuation state. Preserve the original 100-epoch outcome and compare predeclared recognition checkpoints rather than choosing a favorable endpoint afterward.

Detailed proof: [protocol verification](../../reports/baselines/b1-ted-guitarset/verification.json), [independent diagnostics](../../reports/baselines/b1-ted-guitarset/diagnostics.json) and [CPU checkpoint replay](../../reports/baselines/b1-ted-guitarset/checkpoint-replay.json). Raw imported evidence remains under runs/b1-ted-guitarset-seed20261119/. The matching-source 114-test implementation proof is reused; this verification changes documentation/reports only.

Keep this single-seed outcome as the event baseline, retain BTC/TCN controls and do not promote TE-DS as a successful teacher upgrade. A prospective source-fit/budget diagnostic can investigate the still-improving endpoint and free-running failure modes before unchanged seed repeats or an architecture substitution. Continue SWD composition/timing/feature admission separately before the declared single-source/cross-source/mixture matrix. Neither longer training nor additional data is proven to repair the current result.
