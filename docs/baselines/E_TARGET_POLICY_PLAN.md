# B6 follow-up: teacher E target-policy audit and proposed control

[Tiếng Việt](E_TARGET_POLICY_PLAN-VIE.md) · [B14 result](E_AUGMENTATION_INSTRUCTION.md#verified-b14-gpu-result--7-december-2026) · [Machine-readable audit](../../reports/baselines/e-augmentation/target-policy-audit.json)

Status, 7 December 2026: **GPU results imported and audited; see the verified B15 result below**. Use [notebook B15](../../notebooks/baselines/b15_e_target_policy.ipynb). The strict/backoff adapter is isolated from historical notebooks and original annotations.

## What the evidence establishes

B14's frozen augmentation package increases gold-prefix premature EOS on both corpora/representations and has opposite chroma Tetrads effects across corpora. This does not identify label policy as the cause, or exclude other recipe/optimization/domain effects. We investigate target semantics because a concrete difference is visible and can be tested without another architecture or corpus sweep.

The [paper, sections 2.2 and 3.1](https://arxiv.org/html/2604.24386v1), defines 14 qualities with separate N/X, a 289-token SPLIT interface and 0.1-second times. Its text does not completely specify handling of every added/omitted degree. Our 289-token interface follows that vocabulary; it does not establish reproduction of the paper's preprocessing.

In the [pinned public loader](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py#L49), root comes from `mir_eval.chord.encode`; quality comes from `split(..., reduce_extended_chords=True)`. The returned degree modifications and bass do not enter quality tokens. That template has 288 tokens and special-cases N, without a complete X/unsupported-quality policy. Thus an author-style base projection is supported by inspected code, but calling it the exact paper mapping would overstate the evidence. The loader's SHA is checked against [the existing pin](../../reports/baselines/ted-source.json).

Our [strict mapper](../../src/acr/data/guitarset/labels.py) instead builds the relative pitch set including added/omitted degrees, folds degrees modulo 12 and checks exact equivalence to the 14 templates. Bass is already ignored by this task. Nonmatching sets become complete-label X; genuine gaps remain X. For example, `C:7(*5)` is strict X versus base `C:7`. Conversely, `C:maj(*3,2)` is exactly `C:sus2` under the pitch-set mapper but would become `C:maj` under unconditional base projection.

SWD exposes a second hazard: its normalized extended labels use explicit degrees, e.g. `C:(3,5)`. The strict mapper recognizes C major, while the base-quality string is empty. Blind base projection with unsupported→X would make **100% of SWD annotated duration X**. This is a notation incompatibility of that projection, not missing musical information or a SWD annotation defect.

## Proposed candidate: preserve exact matches, back off only from X

Use the following policy in a future isolated adapter, preserving original symbols separately:

1. Keep strict supported chord labels and N unchanged, including exact equivalents written with explicit degrees. Do not overwrite a supported sus/extended quality with a shorthand base.
2. For a strict-X annotated chord, parse its root and reduced base quality. If that quality is one of the same 14 and root is valid, propose its root/quality label. Ignore degree modifications only in this backoff.
3. Keep explicit X, annotation gaps and unsupported base qualities X. Malformed syntax fails loudly; never convert it to N. No nearest-template/majority/root-only guess is added.
4. Preserve interval geometry, crop duration and the existing 289 token IDs/grammar. Merge adjacent identical output labels by the existing rule. Any change in event count/token exposure is an effect of this policy and must be reported.

This is a conservative **project backoff policy**, not an exact author implementation or a seven-component decomposition. It deliberately changes the intended target for some detailed chords; lower X support alone does not mean better ground truth.

The read-only [auditor](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/audit_e_target_policy.py) uses only the source-bound B14 train/development references and control index, checks the pinned loader hash, rederives strict targets and runs representative mapping/failure assertions. It writes no feature cache and reads no protected player/test annotation. Percentages below use annotated interval duration, excluding annotation gaps; they are not train-crop exposure or recognition scores.

| Corpus/partition | Strict X | Backoff X | X→known seconds |
|---|---:|---:|---:|
| GuitarSet train | 31.946% | 14.450% | 1,279.393 |
| GuitarSet development | 36.243% | 2.982% | 608.037 |
| SWD train | 10.115% | 10.115% | 0 |
| SWD development | 8.455% | 8.455% | 0 |

The proposed backoff changes no previously supported label. It protects 4.034 seconds of GuitarSet training labels that unconditional base projection would change, and all supported SWD labels. SWD targets remain identical; mixed-source training can still change its predictions through shared weights.

## Admission changes must be controlled

| Corpus | Raw train/dev crops | Strict eligible train/dev | Backoff eligible train/dev | Common train/dev |
|---|---:|---:|---:|---:|
| GuitarSet | 400 / 100 | 394 / 100 | 392 / 98 | 392 / 98 |
| SWD | 274 / 66 | 260 / 64 | 260 / 64 | 260 / 64 |

Two GuitarSet train and two development tail crops gain distinct events whose onsets collapse or leave the clip on the 0.1-second grid. All are crop 1, duration 3.706394558 s, of `02_BN2-131-B_{comp,solo}` in train and `05_BN2-131-B_{comp,solo}` in development. The audit lists exact geometry/rejection messages. Do not shift/delete boundaries or silently keep different rosters.

For the first paired experiment, freeze the **intersection**: 392/260 train slots and 98/64 CE-development crops. Both branches use those same IDs. Recognition and free-running failure counts still include **all 100/66 original development crops**, including these four CE-ineligible development crops across G/S. This intersection is determined by encodability before fitting, not prediction quality.

On common slots, GuitarSet reference event counts change 2,500→2,800 train and 600→756 CE-development; SWD stays 3,445/814. Increased event/token density is explicit. Existing B14 control is historical context only: its roster/selection pool differs, so a fresh strict control is required.

## Bounded future experiment

Two fresh **chroma TE-DS/E** conditions: `strict_common` and `exact_then_base_common`. Reuse the B14 crop-first original-waveform frontend definition, splits, raw detailed references, seed 20261119, shared full initialization, 289-token architecture/grammar, optimizer/LR, 1,800 updates, global/microbatch 32/4 and 50/50 source examples. Pair logical draws over the common frozen roster. No augmentation, new data, balancing, pretraining, budget expansion or F training enters this comparison.

Each branch selects its earliest minimum equal-corpus CE every 100 updates on the same CE crop IDs, using that branch's declared target policy. The two CE numbers have different objectives and must **not** be read as comparable recognition quality. Export selected and terminal results. Diagnostic continuation positions can differ with label merging, so report counts/denominators and a common raw-boundary analysis rather than equating their EOS percentages directly.

Before GPU execution, implementation must pass mapper/geometry/identity regression checks, exact paired-roster/draw checks and actual-model smoke with each branch. Require immutable source/reference hashes and a separate policy/cache identity; never overwrite B14 caches. B14 features are absent from the returned ZIP: reuse a surviving Kaggle bank only if all feature/source/context seals match, otherwise rebuild the original paired frontend. This document is not a runnable notebook.

Evaluation remains **unchanged detailed raw-reference** duration-weighted Root/MajMin/Triads/Tetrads, per-quality support/recall and segmentation on each corpus. Retain generated X duration, single-X crops, first-root errors, premature EOS under gold prefixes, target event/token exposure, time and memory. A projected-reference score may be supplemental and explicitly labeled; it cannot replace the primary raw-reference result or be compared to historical raw scores.

Promote only if raw-reference gains and failure diagnostics support the intended teacher role across corpora without hiding quality regressions. One seed can motivate confirmation, not establish a final teacher or paper-benchmark superiority. If lower X support fails to improve recognition/continuation, preserve that negative result and reconsider optimization/sequence behavior before additional data sweeps. F auxiliary-data proposals and student/KD remain separate.

Reproduce the read-only audit from the repository root with the original B14 results ZIP and pinned author checkout present:

```console
python tools/audit_e_target_policy.py
```

The completed report is protected against overwrite; preserve it before rerunning. Run without Python `-O`. The audit establishes mapping/exposure feasibility, not trainability or accuracy.

## Running B15 on Kaggle

Import `b15_e_target_policy.ipynb`, enable Internet and GPU T4, and run every cell in order. Setup pulls main and activates `acr` in the live kernel. It downloads the same pinned source audio/author model/NNLS tools as B14. Preparation reuses B14 sealed banks only when identity matches; otherwise it fails rather than silently mixing versions. A fresh session rebuilds those banks. This currently also prepares the unused augmented/CQT views; B15 training reads only original chroma views. That costs preprocessing time, not additional training exposure.

Two isolated CPU profiles/two-update smokes precede the two fresh GPU profiles/runs. Full runs use 1,800 updates each, no early stopping and one seed. Recognition retains all original development crops; policy-specific CE uses the common eligible crop IDs. The B14 configuration file supplies the fixed frontend recipe, while the separate runner records protocol `b6-e-target-policy-paired-v1`, target policy, training target summary and train/selection slots in run identity. No old trained B14 control substitutes for this pair.

Download both `b6-e-target-policy-seed20261119-results.zip` and `b6-e-target-policy-seed20261119-results-checkpoints.zip` into `runs/imports/`. Results contain selected/terminal predictions, original references, source/feature metadata snapshots, exposure/history and selected CPU diagnostics in the summaries. The other ZIP contains exactly two selected full checkpoints; feature arrays/raw audio/terminal weights are excluded. Export refuses an existing destination or input snapshot; preserve failed/partial output and use a fresh run tag rather than overwriting it. No optimizer resume is supplied.

[Local setup evidence](../../reports/baselines/e-augmentation/target-policy-setup.json) binds the source used for real-model CPU smoke and exhaustive original-reference pairing. Four focused tests cover supported-label preservation, gaps, common-eligibility masking and ZIP manifest/checkpoint separation. Static checks compile notebook cells and resolve CLI/doc paths. Full GPU results remain unmeasured locally. Diagnostics currently use each policy's own target events: continuation denominators differ and do not constitute the proposed common-raw-boundary comparison. Keep that limitation when interpreting EOS; detailed raw-reference recognition remains primary.

Final local regression gate: **198 tests pass**, with static checks for 32 notebooks.

## Verified B15 GPU result — 8 December 2026

Both uploaded archives pass [the artifact audit](../../reports/baselines/e-augmentation/target-policy-result.json), bound to revision `07ab7df`. Manifest hashes, CRC/safe paths, pinned source snapshots, all original/augmented bank target rows, common strict/backoff eligibility, training draws/exposure, selection history and both selected checkpoint states pass. All **16 smoke/full × policy × selected/terminal × corpus endpoints** independently rescore from exported token timelines and raw references. This review does not rerun checkpoint forward inference or numerical all-crop gold-prefix probabilities; diagnostic counts, denominators and checkpoint binding are checked.

Both full runs select update 1,800, with identical selected/terminal states and scores. This is the fixed budget cap, not early stopping or established convergence. Strict training takes 743.58 s and backoff 758.28 s (25.03 minutes total), excluding preparation/profiles/CPU diagnostics. Peak allocated CUDA memory is 668,742,656 bytes for each.

Selected raw-reference duration-weighted Tetrads (%):

| Corpus | Strict | Backoff | Delta, percentage points |
|---|---:|---:|---:|
| GuitarSet | 11.860 | 15.952 | +4.093 |
| SWD | 19.198 | 18.237 | −0.961 |

The equal-corpus mean improves by 1.566 points; it does not pool seconds across corpora. GuitarSet Root rises 16.707→29.843%, MajMin 22.007→34.273%, Triads 14.115→21.983%. SWD Root/MajMin/Triads rise slightly while Tetrads falls. Thus the positive GuitarSet effect survives unchanged detailed references, but the policy is not uniformly better across corpora. Policy-specific CE 2.3775 versus 2.3514 is not a comparable objective and is not evidence of superior recognition.

### X, continuation and quality tradeoffs

GuitarSet single-X crops fall 38→13/100 and predicted X duration 48.814→8.170%. Prediction segments increase 285→449 versus 736 reference segments; the undersegmentation score improves 0.381→0.525 while the oversegmentation score worsens 0.927→0.868 (higher scores are better). SWD single-X crops fall 4→2/66 and X duration 9.495→5.010%, yet Tetrads declines. Fewer X predictions are therefore not sufficient for better complete-chord recognition.

Gold-prefix premature EOS is 231/502 strict versus 234/658 backoff on GuitarSet. The denominator/event identities change, so this is not evidence of improvement on the same continuation decisions. SWD targets remain identical: 339/750→326/750 is a small conditional improvement while recognition Tetrads falls. GuitarSet initial-known-root probes also change populations (70→94); their raw percentages must not be treated as paired errors. No claim that label policy completely explains or fixes EOS follows.

Per-quality complete-chord recall improves on GuitarSet major 28.63→36.70%, minor 26.60→36.75% and dominant-7 0→3.84%. SWD minor drops 19.29→14.48%, major rises 29.70→31.76%, dominant-7 drops 11.06→10.16%. Supported min7/dim7/hdim7 still have zero correct complete-chord duration. This has not solved rare-chord recognition.

Both policies see 28,800 examples per source and matching logical draws. GuitarSet supervised token units increase 582,723→649,722; SWD remains 1,168,644. The target policy changes supervision density as well as X support. Preserve this fresh strict control rather than substituting B14 scores from a different roster.

Decision: retain backoff as a promising **GuitarSet E candidate**, retain strict as the paired reference, and preserve the SWD regression. One seed on reused development splits does not establish final teacher/paper performance. Before a new GPU/data sweep, the next recommended check is frozen inference/conditional diagnosis of these same checkpoints using a common strict target prefix and common continuation positions, keeping native-policy diagnostics alongside it. That check is not executed in this import review. No new training, corpus admission or student/KD starts.

Reproduce the artifact audit with `python tools/verify_target_policy.py` and the original ZIPs in `runs/imports/`. It requires the recorded source revision and local pinned-source/data metadata. Preserve the completed report before rerunning; do not use Python `-O`.

## Frozen common-strict-prefix probe — 8 December 2026

The [bounded CPU probe](../../reports/baselines/e-augmentation/common-prefix-probe.json), implemented in [the read-only tool](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/probe_target_policy.py), loads the two audited selected checkpoints and reconstructs audio features for 12 common-eligible development crops per corpus. Selection precedes inference: first six lexicographic crop IDs in each strict first-root stratum (known chord or X). This includes multiple crops/paired performances from some recordings and is not an independent-song or representative-rate sample. Both checkpoints see identical local chroma arrays, strict token sequences and continuation positions. Weights remain unchanged, no gradients/optimizer/reselection occur.

| Corpus | Shared continuation positions | Strict premature EOS | Backoff premature EOS | Corrected by backoff | New EOS errors |
|---|---:|---:|---:|---:|---:|
| GuitarSet | 38 | 22 | 18 | 4 | 0 |
| SWD | 191 | 103 | 101 | 2 | 0 |

The paired table counts grammar-constrained EOS top-1 at positions where the same strict reference requires another event. A corrected EOS decision means the model continues; it does not guarantee the predicted onset time is correct. Both models wrongly end at 18 GuitarSet and 101 SWD positions. GuitarSet's four corrected positions divide equally after X/non-X strict events; both SWD corrections follow non-X events. This gives limited matched evidence of improvement beyond changing denominators, but the large shared failure remains. It does not establish full-validation improvement or a causal proof that label backoff fixes sequence termination.

On the same six known-first GuitarSet crops, first-root correct predictions increase 1→4 and special-root predictions fall 4→1; SWD stays 4/6 correct. All 48 checked first-root decisions (24 crops × two models) match the saved GPU outputs. This verifies those initial decisions, not complete generated sequences. Mean allowed-EOS probability at required continuations is GuitarSet 0.153→0.116 and SWD 0.226→0.229; the SWD top-1 improvement is not a uniform probability improvement. Teacher-forced strict-target CE increases 2.248→2.304 GuitarSet / 2.797→2.812 SWD. These are comparable conditional strict objectives on the same sample, distinct from native-policy CE or free-running accuracy.

GuitarSet waveform hashes match all 12 exported hashes; SWD resampled waveforms differ for all 12 across runtimes. Both checkpoints nevertheless use the exact same reconstructed local arrays, whose hashes and retained NPZ seals are recorded. Archive/tool/source checks pass. No full-corpus feature-byte equivalence or calibrated confidence claim follows. The local arrays are retained under `runs/b15-common-prefix-probe/`; original archives/caches are unchanged.

Decision: retain the B15 conclusion—backoff is a GuitarSet candidate with an SWD complete-chord regression. This probe supports a small paired continuation/initial-root benefit, not final teacher promotion. Before any new training sweep, a useful next step is the same frozen common-prefix comparison on the complete development set using the original Kaggle feature bank. That would avoid the stratified sample and local feature reconstruction limits, while still being development diagnosis rather than an independent benchmark. It is recommended, not run here. No new GPU-training notebook, architecture change, data addition or student is started.

Reproduce with `python tools/probe_target_policy.py` using original ZIPs, pinned tools/source/audio and the completed B15 audit. The tool protects existing report/work paths; preserve them before rerunning. Windows NNLS extraction requires WSL access to temporary audio. This takes CPU preprocessing/inference time but performs no training.

## B16: complete notebook for a fresh session

The current [B16 notebook](../../notebooks/baselines/b16_e_full_common_prefix.ipynb) includes the complete B15 pipeline and the common-prefix diagnosis. Import B16 into a new Kaggle session, enable Internet + GPU T4, and run cells in order. It clones/pulls the project, installs requirements, downloads pinned data/tools/source, prepares feature banks, runs CPU smokes, and trains strict/backoff for 1,800 updates each (one seed, no early stopping). It then freezes the newly selected models and runs CPU diagnosis on the 98/64 common-eligible development crops before export.

This repeats training; it does not recover the historical B15 weights. The run tag is `b16-e-target-policy-full-prefix-seed20261119`. `--fresh-run` binds the diagnostic to those new completed run manifests/checkpoint hashes, checks paired initialization/rosters and preserves the original audited-checkpoint mode for historical diagnosis. Original feature/reference seals are checked, and weights remain unchanged during diagnosis. Preparation and CPU inference add time beyond the two training runs.

Download only these two files into local `runs/imports/`:

- `b16-e-target-policy-full-prefix-seed20261119-results.zip`
- `b16-e-target-policy-full-prefix-seed20261119-results-checkpoints.zip`

The results ZIP includes `full-common-prefix.json` alongside histories, selected/terminal predictions, native-policy diagnostics, original references and input/source snapshots. The second ZIP contains two selected full checkpoints. No previous session files or separate JSON download is required; after both downloads, the session can end. The previous CPU-only B16 instructions required the old B15 working output; this complete version supersedes that workflow.

Local proof exercises both frozen models using the fresh-run path on original smoke caches; four focused tests include a check that the diagnosis JSON is included in the results ZIP. Notebook/static path checks pass. Full combined GPU execution was pending at preparation; the verified returned result is recorded below.

## Verified complete B16 result — 8 December 2026

Both B16 ZIPs pass [the import audit](../../reports/baselines/e-augmentation/b16-result.json): manifest/CRC/source/target/eligibility/draw/history checks, both selected checkpoint states and all 16 independently rescored recognition endpoints. `full-common-prefix.json` is present in the results ZIP. Its script hash matches the recorded revision `6139266`; checkpoint/run-manifest/feature-metadata hashes bind to the exported runs. Per-position keys, strict previous-X flags, paired counts and continuation denominators are rebuilt and checked. All diagnostic states report unchanged. No local full-checkpoint forward/probability replay was performed in this import review.

The full strict-prefix comparison uses **98 GuitarSet / 64 SWD crops**, and excludes the same target-invalid crops from conditional probes while original recognition still scores all 100/66 crops:

| Corpus | Strict EOS / common positions | Backoff EOS / common positions | EOS rate change | Strict-only EOS removed | Backoff-only new EOS |
|---|---:|---:|---:|---:|---:|
| GuitarSet | 231/502 (46.02%) | 190/502 (37.85%) | −8.17 points | 48 | 7 |
| SWD | 339/750 (45.20%) | 326/750 (43.47%) | −1.73 points | 19 | 6 |

This confirms a conditional continuation benefit on identical positions, beyond the earlier native-policy denominator change. A removed EOS error only means the model continues; the chosen time token may still be wrong. Shared early-stop errors remain at 183 GuitarSet and 320 SWD positions. On GuitarSet, all seven new EOS errors follow strict X; after non-X, backoff removes 38 early stops and introduces none. SWD removes 19 after non-X but introduces three after non-X and three after X. Strict X prefixes may be less typical for backoff supervision; report both strata rather than hiding those regressions.

On the same 70 known-first GuitarSet crops, first-root correct rises 22→36 and special-root predictions fall 37→17. SWD correct rises 16→17/50, special-root falls 11→6. Shared strict-target CE improves GuitarSet 2.00781→1.93421 but worsens SWD 2.74724→2.75450. These comparable conditional results replace the ambiguous comparison of different native objectives; they are not calibrated confidence or free-running scores.

Recognition reproduces B15 exactly: strict/backoff Tetrads is GuitarSet **11.860/15.952%** and SWD **19.198/18.237%**. Both selected model-state hashes also match the original B15 states, despite separately serialized checkpoint files. Therefore B16 supplies full conditional diagnosis and same-seed execution reproducibility, **not an additional independent seed**. Lower EOS does not remove the SWD complete-chord regression or establish rare-chord learning.

Decision: preserve backoff as the GuitarSet candidate and the paired strict baseline. The evidence supports a real but incomplete continuation/root benefit; universal teacher promotion remains premature. The next proposed research step is a bounded stopping/sequence-length investigation grounded in the author implementation/literature before another training change. No stopping rule, label policy, architecture, dataset or student is modified by this review; B16 does not need another identical run.

Reproduce with `python tools/verify_target_policy.py --results runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip --output reports/baselines/e-augmentation/b16-result.json`. Preserve completed evidence before rerunning and use Python without `-O`.

The subsequent [EOS/length code and literature review](E_EOS_REVIEW.md) is complete. It proposes a frozen decoding sensitivity screen; no new decoder or notebook is implemented.
