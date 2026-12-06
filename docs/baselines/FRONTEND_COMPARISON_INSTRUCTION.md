# B4: CQT versus NNLS chroma for F/E

[Tiếng Việt](FRONTEND_COMPARISON_INSTRUCTION-VIE.md) · [Notebook](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb)

## Question and status

Can the established BTC/F and TE-DS/E families use a common 24-dimensional chroma frontend without an unacceptable loss on GuitarSet/SWD? This is a new experiment authorized on 2026-12-06, after the [frozen teacher review](teacher-review/TEACHER_F_E_REPORT.md). It does not replace that snapshot or implement student supervision. **GPU training and accuracy deltas are pending.** Local acceptance evidence is recorded separately, not counted as a benchmark result.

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
- [Paired experiment and export](../../src/acr/experiments/baselines/frontends.py)
- [Prespecified config](../../configs/baselines/frontend-comparison.json)
- [Regression and full-model checks](../../tests/test_frontends.py)

Update this document and its Vietnamese companion with actual setup evidence and imported results. Keep proposals, executed checks and measured accuracy separate.


## Local setup evidence — 2026-12-06

[Machine evidence](../../reports/baselines/frontend-comparison/setup-verification.json): 165 unit/regression tests pass, including six focused frontend checks. Two kernel-activation notebook checks pass; static checks cover 28 notebooks and 37 configs. Linux WSL runs the pinned author plugin and extracted host; repeated bootstrap works. Actual GuitarSet/SWD train-audio prefixes produce finite nonnegative 24D chroma with full requested F time coverage. An E geometry probe pads the same two-second prefix to 25.6 seconds, producing aligned 257x24 features with maximum displacement 0.023175 s. These probes and full-model backward/decode tests establish technical compatibility, not recognition accuracy. Full admitted-corpus cache preparation, the complete smoke/profile/export matrix, GPU training and checkpoint replay still need Kaggle execution.
