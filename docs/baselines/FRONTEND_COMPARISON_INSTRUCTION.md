# B4: CQT versus NNLS chroma for F/E

[Tiếng Việt](FRONTEND_COMPARISON_INSTRUCTION-VIE.md) · [Notebook](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb)

## Question and status

Can the established BTC/F and TE-DS/E families use a common 24-dimensional chroma frontend without an unacceptable loss on GuitarSet/SWD? This is a new experiment authorized on 2026-12-06, after the [frozen teacher review](teacher-review/TEACHER_F_E_REPORT.md). It does not replace that snapshot or implement student supervision. **The imported GPU result is verified on 2026-12-07; see the result section below.** Local acceptance evidence is recorded separately, not counted as a benchmark result.

The product remains audio → chords: a deployed chroma condition runs audio → NNLS chroma → model → timeline. Raw audio is not required for every training iteration after a validated feature cache exists.

## Prespecified four-run matrix

| Family | Control | Adapted condition | Updates | Global / microbatch |
|---|---|---|---:|---:|
| F: BTC, 8 layers, hidden 128, 4 heads | 144D native log-CQT | 24D NNLS bass/treble | 2,000 each | 16 / 16 |
| E: TE-DS, 4 encoder + 4 decoder layers, hidden 512, 8 heads | 144D native log-CQT | 24D NNLS bass/treble | 1,800 each | 32 / 4 |

- One paired screening seed: **20261119**. Every run starts fresh; no pretrained model or old selected weights.
- Reuse [B2 mixture](B2_MIXTURE_INSTRUCTION.md): exactly equal GuitarSet/SWD counts per global batch, uniform sampling with replacement within each source. No augmentation, early stopping, doubled-budget arm, new corpus or student.
- GuitarSet: player 00–03 train, 05 development validation; protected player 04 remains excluded. SWD: frozen composition-grouped fold 0, 38 train / 10 validation recordings. Both performances of each composition stay together.
- Preserve each family's original timestamps, frame labels, admissible crop roster, X/N policy, vocabulary, optimizer and absolute learning-rate milestones. F and E retain their different native temporal contexts; compare each family against itself.
- Change input width to 24 only for chroma: BTC embedding projection; TE-DS input LayerNorm/projection. Keep F's 170 logits and E's 289-token event grammar/decoder. The chroma condition is an adapted baseline, not an unchanged author model.
- Copy every same-shaped backbone/decoder initial tensor from the corresponding fresh CQT initialization. Input-dependent tensors differ; parameter counts and initialization provenance must be considered. Same seed does not guarantee identical dropout realizations or CUDA trajectories.
- F selects earliest strict maximum equal-corpus validation Tetrads; E selects earliest strict minimum equal-corpus token CE. Report terminal results as well. Keep E's CE/recognition mismatch visible rather than selecting a new favorable metric after viewing results.

The CQT controls are rerun under the current software. Historical B2 scores are context, not substitutes for these paired controls. This first screen tests the **joint mixture**, with results per corpus; it does not estimate separate single-source training effects or five-fold generalization.

## Feature contract

Use the [author NNLS Chroma plugin](https://github.com/c4dm/nnls-chroma), pinned at `4c5f214a75cb354f8d8c933e161377c5b4d83713`, through [Sonic Annotator](https://www.vamp-plugins.org/sonic-annotator/) 1.7. The downloaded host archive is SHA-256 pinned in [nnls.py](../../src/acr/data/nnls.py). Its AppImage is extracted once to run without FUSE. The plugin is built from pinned source using the Vamp SDK; external source and binaries stay ignored under `runs/external/`. Record their actual hashes and generated RDF transform.

Use `vamp:nnls-chroma:nnls-chroma:bothchroma`, 44,100 Hz, block 16,384, step 2,048. Keep author defaults: NNLS on, global tuning, whitening 1, spectral shape 0.7, roll-on 0, chroma normalization none. Preserve the plugin's 24-bin order. Do not use Chordino's estimated chord labels as supervision, duplicate a 12D vector, or call folded-CQT chroma the same extractor.

F: extract each complete admitted waveform, map nearest native NNLS frame to the existing F timestamp grid, then fit one pooled scalar mean/std on mixture **train values only**, separately for CQT and chroma. Apply the frozen scalar to validation. Padding remains zero in normalized feature space.

E: use the same admitted 25.6-second crops and right-padded audio tails as CQT. Extract each padded crop independently, align nearest NNLS frames to the existing 257-point 0.1-second grid, and keep raw NNLS values before the existing model input LayerNorm. Preserve targets and original durations; all validation audio is decoded, including crops without encodable CE targets. No gold token prefix or reference event boundary is supplied at inference.

A local real-audio probe found that the host/plugin omits final frames without extra analysis padding. Append one zero analysis block (16,384 samples) during NNLS extraction, then discard frames outside the original input duration. This does not extend reference labels, alter source audio, or mark the tail as N. Record the maximum nearest-frame displacement; refuse missing temporal coverage. NNLS global tuning and its analysis window mean this is an **offline frontend comparison**, not streaming latency evidence or pure octave-folding ablation. Native log-CQT and raw NNLS also differ in extraction, tuning and normalization. A positive/negative result cannot be attributed solely to feature dimensionality.

Harmony Transformer 2019 is precedent for [24D NNLS input, §4.1.1](https://archives.ismir.net/ismir2019/paper/000030.pdf), not the architecture being reproduced here. Its major/minor/others/N task differs from our extended vocabulary. Cite Mauch and Dixon (ISMIR 2010) for NNLS and Cannam et al. (JNMR 2010) for Sonic Annotator; retain their software attribution/licensing.

## Run on Kaggle

1. Import the current **b11** notebook, enable Internet and select a GPU. Run setup/source cells in order. The editable install explicitly activates `src` in the current kernel.
2. Install compiler/SDK dependencies and validate the pinned NNLS tools. Download the original admitted GuitarSet and SWD archives using existing project helpers.
3. Prepare four native CQT caches in `data/processed/frontend-comparison/native/`. These dedicated paths protect historical caches; do not rewrite old metadata to bypass provenance checks.
4. Prepare separate chroma smoke caches, then execute four isolated CPU profiles and four two-update smoke runs. Full topologies and actual extracted features are used; eight-token event decode is only a plumbing check.
5. Prepare full chroma caches, then execute four isolated GPU profile/train pairs. Training uses fixed update caps, not epochs or early stopping. Inspect profile memory/time and retain any failure. Existing complete stages are checked before reuse; partial/mismatched outputs are rejected rather than overwritten. Interrupted training has no optimizer resume: preserve the failed directory and choose a fresh run tag.
6. Read selected and terminal metric deltas, expressed as **chroma minus CQT in percentage points**, independently on each corpus. No run has been declared successful in advance.
7. Export the small `b4-cqt-chroma-fe-seed20261119-results.zip` and separate `...-results-checkpoints.zip`. The first supports quick inspection; the second contains four selected checkpoints for replay. Preserve the Kaggle saved version until review. No source audio, feature caches, plugin binaries or external TE-DS source are exported.

The first preparation can take time: NNLS is CPU feature extraction even when GPU training is enabled. Cache matching features to avoid extraction on every run. Only extraction completion and runtime measurements can establish actual Kaggle cost.

## What to inspect before another direction

Report Root, MajMin, Triads and Tetrads duration-weighted scores per corpus; supported/OOV coverage and per-quality results; E segmentation, predicted event count, X behavior and forced stops. Preserve selected update, CE, terminal score, wall time and peak CUDA memory. Verify paired sampling hashes, learning-rate history, exposure, timestamps/targets and reference domains. Do not interpret a lower token CE as an automatic recognition gain.

This is one seed on reused development validation. A promising tradeoff motivates paired seed confirmation before adding Billboard. A large E-only drop requires inspecting boundary/quality errors rather than assuming event-based modeling cannot use chroma. If both degrade, retain native CQT and evaluate whether extra chroma-only corpus supervision justifies separate input adapters. No automatic promotion, Billboard admission or student training follows this screen.

## Implementation

- [Feature extraction/cache integrity](../../src/acr/data/nnls.py)
- [Paired experiment and export](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/experiments/baselines/frontends.py)
- [Prespecified config](../../configs/baselines/frontend-comparison.json)
- [Regression and full-model checks](../../tests/test_frontends.py)

Update this document and its Vietnamese companion with actual setup evidence and imported results. Keep proposals, executed checks and measured accuracy separate.


## Local setup evidence — 2026-12-06

[Machine evidence](../../reports/baselines/frontend-comparison/setup-verification.json): 165 unit/regression tests pass, including six focused frontend checks. Two kernel-activation notebook checks pass; static checks cover 28 notebooks and 37 configs. Linux WSL runs the pinned author plugin and extracted host; repeated bootstrap works. Actual GuitarSet/SWD train-audio prefixes produce finite nonnegative 24D chroma with full requested F time coverage. An E geometry probe pads the same two-second prefix to 25.6 seconds, producing aligned 257x24 features with maximum displacement 0.023175 s. These probes and full-model backward/decode tests establish technical compatibility, not recognition accuracy. Those steps were pending at setup; the result section below records the subsequently completed Kaggle run and verification.


## Verified GPU result — 7 December 2026

Both b11 ZIPs are present and independently checked. The executed revision is `362462da2f5fc62676580b6607bd7737ba5ee337`. This is the prespecified seed **20261119**, fresh F/E models, 50/50 GuitarSet/SWD mixture, fixed updates and the original selectors. No early stopping, auxiliary corpus, student, gold event prefix or protected GuitarSet player-04 evaluation was added.

### Selected checkpoints

Duration-weighted raw-reference Tetrads, percentages; deltas are chroma minus CQT, calculated before rounding.

| Teacher | Validation corpus | CQT | NNLS chroma | Delta (points) |
|---|---|---:|---:|---:|
| F / BTC | GuitarSet | 23.44 | 26.12 | +2.67 |
| F / BTC | SWD | 48.58 | 53.06 | +4.48 |
| E / TE-DS | GuitarSet | 8.33 | 10.92 | +2.59 |
| E / TE-DS | SWD | 16.46 | 18.70 | +2.24 |

The equal-corpus Tetrads mean is **36.01 → 39.59% (+3.58 points)** for F and **12.39 → 14.81% (+2.42 points)** for E. This averages the two corpus scores equally; it is not pooled-duration scoring or a song-average score. Root/MajMin/Triads also favor chroma in all four family/corpus pairs in this seed; [comparison.json](../../reports/baselines/frontend-comparison/comparison.json) preserves the full metrics. Different metrics can have different reference eligibility denominators.

Both F conditions select update **1,800 of 2,000**, using joint-development Tetrads. Both E conditions select update **1,800 of 1,800**, using joint-development token CE (2.399636 for CQT, 2.378126 for chroma); selected and terminal E models coincide. At the terminal F checkpoint, chroma still improves Tetrads by **+2.70 / +5.23 points** on GuitarSet/SWD. This is not only a favorable selected-checkpoint comparison.

### What improved, and what remains weak

- F's common major/minor and dominant-seventh recognition improves, but many less-supported qualities retain zero recall. GuitarSet min7 is an exception to improvement: its quality-conditioned Tetrads falls from approximately 1.02% to zero. The experiment does not establish rare-chord learning.
- F predicts more merged segments: GuitarSet **1,673 → 1,885** versus 736 reference segments; SWD **1,092 → 1,197** versus 812. Its mir_eval overseg score falls while underseg rises on both corpora. Both are scores where higher is better: fewer missed changes coexist with more fragmentation. Higher Tetrads does not imply universally better segmentation.
- E remains substantially weaker than F. On GuitarSet it predicts **151 → 281** segments versus 736 references, and predicted-X duration falls **76.70 → 57.55%**; severe undersegmentation/abstention remains. SWD predicted-X duration rises **5.63 → 10.72%**. SWD minor-conditioned Tetrads falls from approximately **23.90% to 15.13%**, despite the aggregate improvement. All 100 GuitarSet/66 SWD validation crops terminate without forced stops in both E conditions.
- Recording-level Tetrads improves/worsens/ties on **26/12/22** GuitarSet and **8/2/0** SWD recordings for F; **12/4/44** and **6/4/0** for E. These counts are descriptive: recordings share player/progression/composition structure and are not independent significance evidence.

### Verification evidence

[Artifact/protocol audit](../../reports/baselines/frontend-comparison/result-verification.json) verifies ZIP CRCs, 1,129 export-manifest files, all four selected weight files, executed source/config snapshots, complete profile/train linkage across **16 stages**, fixed budgets and earliest-best selection. Paired histories match in learning rate, sampling hashes, examples and supervised-unit exposure; shared backbone/decoder initial hashes match. Raw references and split membership match, and normalization metadata identifies train-only fitting. Chroma source counts and native metadata are checked. Actual train-array moments were not recomputed from all raw training chroma.

Independent rescoring covers **32 endpoints**, including smoke/full and selected/terminal results. Saved F argmax decisions, event CSV diagnostics, E tokens, LAB timelines and per-song/per-quality scores agree. Twelve intentionally omitted terminal/smoke weight files are accounted for; only the four selected full checkpoints were exported for replay.

[CPU replay](../../reports/baselines/frontend-comparison/checkpoint-replay.json) reproduces **36,765 frame decisions for each F condition**, with zero changed decisions or metric deltas. E/chroma reproduces all **166** crop token sequences/forced-stop flags. E/CQT has the identical selected checkpoint, identical CQT cache hashes/references and 150 selected/terminal output files as the previously verified B2 control; the existing CPU proof of 166 unchanged crop sequences is reused. Models remain unchanged during inference. Reconstructed feature files are not universally byte-identical across the local/Kaggle runtime, resampling and container implementations; record exact hashes and small logit differences rather than claiming bitwise numerical replay. All decoded decisions agree.

The replay re-extracts only validation audio using the pinned NNLS tools. GuitarSet E features match 100/100 original NPY hashes; SWD E matches 1/66 and F NPZ files do not match byte-for-byte. Actual host/plugin/transform hashes match the declared toolchain. This is a decoded-decision replay under the documented local runtime, not proof of universal cross-platform feature identity.

The new E/CQT control reproduces B2 exactly. F/CQT is close but not bitwise identical to B2: selected Tetrads differs by only +0.003883 / +0.006616 points. Use the new paired control, not the historical rounded score, for every frontend delta. No causal explanation of the small cross-run numerical difference is established here.

### Cost and interpretation

Reported GPU training time, including validation/endpoints, is approximately **375.86 / 376.08 s** for F CQT/chroma and **722.34 / 726.15 s** for E. Peak allocation is **428.89 / 427.13 MiB** and **639.65 / 637.76 MiB**, respectively. Parameter counts are 3,036,842 / 3,021,482 for F and 21,377,089 / 21,315,409 for E. These timings exclude standalone cache extraction; do not claim end-to-end speedup from the smaller input width.

**Decision: chroma is a promising candidate for paired seed confirmation, not a finalized replacement.** This one-seed, reused-development, mixture-training screen supports technical feasibility and positive recognition deltas on both domains. It is not formal non-inferiority evidence, a single-corpus training ablation, a literature-matched benchmark, proof that chroma is universally superior, or evidence of improved F/E agreement/KD. The experiment also changes extraction/normalization/input layers, not solely octave information.

Before admitting Billboard, resolve extractor compatibility: this screen uses author-default roll-on 0, whereas the [official Billboard feature release](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/) documents 1% rolloff. Matching 24-dimensional shapes alone does not establish identical feature recipes.

Following user authorization, [b12 paired-seed confirmation](FRONTEND_REPEAT_INSTRUCTION.md) for seeds 20261120/20261121 has now been imported, audited and independently rescored. The three-seed analysis supports repeatable F recognition gains; E corpus-specific gains are inconsistent. The historical b11 notebook/config remain intact. The [SECD/isolated-guitar proposal](F_AUXILIARY_DATA_PLAN.md) remains documentation only, and the pre-presentation teacher snapshot remains historical. No extra training is started by this result review.

Reproduce the archive audit with `python tools/verify_frontends.py`. Selected replay uses [replay_frontends.py](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/replay_frontends.py): `prepare`, then `extract`, then `score`; it requires existing admitted raw audio/local CQT validation caches, pinned external E/NNLS sources, and Linux or the documented Ubuntu WSL toolchain. These commands verify existing models and contain no optimizer/training path.
