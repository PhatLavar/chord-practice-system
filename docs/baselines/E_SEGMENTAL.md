# B21 — Boundary-aware segmental teacher E′

## Material Passport

- Date: 2026-12-09. Skills: installed `brainstorming-research-ideas` (failure analysis, simplicity, decomposition), ARS `experiment-agent` plan template, and `lean-build` for implementation scope.
- Status: local setup verified; no full GPU result. This new architectural study follows the user's choice, not a retry of failed B20. The alternative frozen-selector/student study is deferred while B21 is evaluated.
- [Vietnamese](E_SEGMENTAL-VIE.md), [plan](../../configs/baselines/e-segmental.json), [notebook](../../notebooks/baselines/b21_e_segmental.ipynb).

## Research question and controlled conditions

Does explicit segmentation plus one prediction per region improve recognition and timing on the existing three-corpus NNLS24 route? Does Root/Quality sharing add anything beyond region pooling?

| Condition | Recognition training | Operational recognition |
|---|---|---|
| A `frame_flat` | 170-class CE at each observed grid frame | Frame argmax; boundary head is auxiliary only |
| B `span_flat` | Mean-pool encoder embeddings over each gold mapped-label run, flat170 readout | Pool over its own predicted spans, one chord per span |
| C `span_factor` | Same gold spans, factorized Root/Quality scores over 170 legal symbols | Same own-boundary pooling and factor readout |

All three use the same native TE-DS **encoder only**: four layers, width512, eight heads, inner1024, native input LayerNorm; unused sequence-decoder parameters are not retained. Encoder/boundary initialization is identical; A/B also share the initial flat head. Head shapes/parameter counts differ for C and are reported. No previous trained weights, sequence decoder, time tokens or EOS are used. F remains unchanged.

The [Harmony Transformer mechanism, §§3.3–3.4](https://archives.ismir.net/ismir2019/paper/000030.pdf) motivates boundary supervision and regional aggregation. [Event-model SPLIT, §2.2](https://arxiv.org/html/2604.24386v1) motivates Root/Quality sharing. This adaptation uses neither complete original architecture nor paper MSE pretraining. It is not a reproduction or a published novel method merely because two ideas are combined. The pinned author encoder is loaded dynamically through the existing adapter, without vendoring its implementation.

C produces joint logits `root_score[root(c)] + quality_score[quality(c)]`, normalized over only legal project classes: N0, 12×14 supported chords1…168, X169. Root has13 scores (12 roots plus shared special), Quality has16 (project 14-quality order plus N/X). Independent illegal component combinations cannot be emitted. This is a factorized readout, not autoregressive SPLIT tokens or calibrated independent component probabilities. A future KD design can align full chord symbols more directly, but BTC/project integer orders still require explicit mapping and boundary uncertainty/calibration remain unmeasured; these exports are not soft student targets.

## Fixed data and target semantics

Reuse B13 whole-record rollon1 NNLS24, admission, raw archives and splits: GuitarSet240/60, SWD38/10, Billboard367/110 train/dev representatives. Training uses the same strict event-eligible, feature-covered crop pools as B13 E for every condition. Source-example sampling is uniform with replacement within each source, exact G/S/B25/25/50 draws; it does not discard percentages of any corpus. No new corpus, augmentation, target backoff, scalar fitting or student.

Features stay257×24 on E's 0.1-second grid. Only frames strictly inside the observed crop are supervised (256 for a complete25.6-s crop); the endpoint is context, not another target. Raw annotations sampled at grid times map exact supported chords/N to their project IDs; OOV/X/gaps map to X169, distinct from unobserved padding. Gold spans are runs of those mapped frame labels. Short changes lost on this grid and changes between two unsupported chords are not recoverable by this target contract; retain full raw-reference scoring rather than relabeling references to hide them.

Boundary targets mark mapped-label changes between adjacent observed frames. Crop start and padding are ignored, not negative boundary examples. Positive BCE weight is `expected negative frames / expected positive frames` under train-only source-weighted crop sampling. No development labels fit that weight.

## Training contract and inference

`L = observed-frame-mean chord CE170 + weighted boundary BCE` (boundary coefficient1). All conditions use the same frame-based denominators per global batch. Pooled logits are repeated over span frames, so longer spans receive their number of observed grid frames; this does **not** silently switch to equal-event weighting. Partial last frames receive the same grid-unit convention across all arms; evaluation uses actual duration. Microbatch sums use whole-global-batch denominators.

This is shared-encoder multitask training with a **gold-span recognizer**. Chord loss updates encoder/readout; boundary BCE updates encoder/boundary head. There is no chord-loss gradient through hard span cuts. We do not claim fully differentiable recognition-through-segmentation or faithful HT binary-neuron optimization. Gold→predicted-span mismatch is an explicit limitation, measured by the separate oracle diagnostic; this first study does not add scheduled span mixing or another training stage.

Operational inference receives only features and crop geometry. Boundary sigmoid uses fixed threshold `>0.5`, radius-one local peaks, earliest plateau tie; no grid search/minimum-duration tuning. These weighted-BCE outputs are not calibrated confidence scores. There is always a crop-start edge; predicted internal cuts determine pooled spans. Repeat the span label over its duration, stitch crops, merge adjacent identical labels, fill uncovered tails with X. A ignores its boundary cuts for recognition. Raw boundary-head P/R/F1 and final merged-chord-boundary P/R/F1 are reported separately; the latter governs admission. Crop-start boundaries themselves are not learned; seam effects stay in the operational timeline.

Only B/C receive an additional **selected-checkpoint mapped-reference-grid oracle-span diagnostic**. It supplies reference cuts, never reference chord labels to the readout. It is stored under `oracle/`, never used for selection, admission, operational timing claims or student targets. It is a diagnostic, not a guaranteed numerical upper bound. A has no oracle result. Weak oracle recognition means a boundary-only explanation is insufficient; a large oracle/operational gap indicates span mismatch/localization matters, without proving it is the sole cause.

## Budget, selection and prespecified decision

One seed20261119, **1,800 updates per condition: 5,400 total**, plus three isolated one-update profiles. Global/microbatch32/4. Fresh Adam LR1e-4, betas(0.9,0.98), eps1e-9, weight decay0; half LR after900, quarter after1,350. LR follows the existing frame-classification scale, not historical sequence-E LR1e-5. Identical training RNG start/draws and budgets; no early stopping or sweep. Different heads/pooling cost mean equal updates/crops are not equal FLOPs/time. Historical TE-DS is context, not a matched architecture-only comparator.

Select each arm by **earliest strict maximum own-boundary Billboard dev Tetrads** every100 updates, same18 opportunities. Oracle never selects. Report selected and terminal Root/MajMin/Triads/Tetrads, per-quality eligible/correct duration, N/X predictions in saved timelines, over/undersegmentation, boundary P/R/F1 ±0.2s and resource cost on all three corpora.

Compute pooling B−A, factorization C−B and combined C−A. A span condition qualifies as a development candidate relative to A only if Billboard Tetrads ≥+1 point, neither G/S falls >1 point and Billboard final-timeline boundary F1 does not fall. Prefer simpler B if admitted; choose C instead only if B is not admitted or C also clears those same safeguards with ≥+1-point Tetrads gain relative to B. Report all conditions/contrasts; do not retrospectively hide a failed factorization. A positive one-seed result requires matched-seed confirmation before teacher promotion; if neither span model qualifies, preserve the negative result and stop this architectural screen. No automatic longer run, threshold/loss search or dataset expansion.

These are practical cost gates on repeatedly exposed development, not independent-test significance. Sparse rare-quality results, parameter differences, oracle mismatch and the unavailable Billboard audio path remain limitations. Teacher usefulness for KD must be measured separately even if E′ improves its own scores.

## Execution, outputs and monitoring

Open B21 on Kaggle, Internet + one GPU. Fresh setup clones/pulls the repo, installs requirements and adds `src` to the already running kernel, verifies pinned NNLS/author source, and downloads existing raw sources. No old ZIP Input or retained Kaggle session is required. Prepare three smoke caches, run all three CPU profile/train chains, then prepare full caches and run the CUDA matrix. The full encoder topology is used in smoke with two updates/arm, batch4/micro2; smoke has no performance meaning.

Example full stage commands from repository root (after data setup):

```bash
python -m acr.experiments.baselines.segmental --condition span_flat --stage profile --device cuda --output runs/b21-example/profile
python -m acr.experiments.baselines.segmental --condition span_flat --stage train --device cuda --profile runs/b21-example/profile --output runs/b21-example/train
```

The notebook runs all conditions separately with matching profiles. `history.json` logs selection/exposure/loss every100 updates; `run.json` records completion/error/time/memory and input/source/checkpoint linkage. Training may take time before the first100-update log; profile time provides the first resource measurement, not a runtime promise. Review a stage with no progress for30 minutes or a full arm exceeding two GPU-hours; preserve its state/log and investigate rather than silently increasing the budget or auto-retrying. Failed/partial paths are refused; a deliberate retry uses a new run tag. Completed stages are reused only with matching identities and hashes.

Download **both** `b21-e-segmental-seed20261119-results.zip` and `b21-e-segmental-seed20261119-results-checkpoints.zip`, then place them in local `runs/imports/`. Results contain smoke/full comparisons, operational selected/terminal and explicit oracle timelines, crop decisions, logs and code/config/data-metadata snapshots. The checkpoint ZIP contains exactly three selected full weights. Raw audio/features and last/smoke weights are omitted; stage hashes preserve their recorded linkage. Models infer their own boundaries; no teacher is promoted by export alone.

## Setup and results ledger

Target tests cover endpoint/coverage/X/N, train-only class balancing, legal factor scores, peak picking, pooling gradients, global/microbatch equivalence, GT-free operational inference, admission gates, fresh-session notebook routing and separate result/checkpoint manifests. Real full-topology smoke on the three existing caches is required before publishing the setup. Full GPU results remain pending; append returned outcomes without changing the prespecified rules.


Local release proof: **44 focused tests pass** (11 B21), and the actual notebook matrix completes six full-encoder CPU smoke stages on all three caches. Encoder/boundary initialization, A/B flat-head initialization, source draws/frame exposure, earliest operational selection, finite selected states with no decoder weights, and separate B/C oracle outputs verify. Repeated smoke selected/terminal state hashes reproduce after the metadata clarification. Active parameter counts: A/B **8,504,539**, C **8,432,206**; this is not a GPU latency claim. The recorded `model_config` is the full upstream construction config used to extract/reproducibly initialize the encoder, including unused decoder/289-token fields; the retained model has no decoder and its active readout has170 project symbols.

Full existing-cache/target preflight also passes without a model update: G/S/B eligible train crops394/260/2870, full validation crops100/66/985 retained; train-only positive boundary weight22.8811847423. [Setup receipt](../../reports/baselines/e-segmental/setup-verification.json) records provenance and exact scope. Full GPU runs and their admission decision remain pending; smoke scores are not evidence that the architecture works.
