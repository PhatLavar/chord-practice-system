# SWD: composition admission and single-corpus F/E screen

Admission and first GPU result verified on 4 December 2026. SWD is the second paired-audio source for the Stage B development screen: **BTC for frame F and native TE-DS for event E**. [b06_swd_fe.ipynb](../../notebooks/baselines/b06_swd_fe.ipynb) preserves the executed condition. The [verified result](#verified-swd-result) is a single-corpus development comparison, not evidence of multi-corpus benefit.

## Source and observed pairs

Use the authors' [Schubert Winterreise Dataset v2.1](https://zenodo.org/records/10839767), described in the [dataset paper](https://doi.org/10.1145/3429743). The ignored local archive is data/raw/swd/Schubert_Winterreise_Dataset_v2-1.zip. Its 517,380,038 bytes match the published MD5 591c377c6d3db522fd159b8b70180978. Local SHA-256 is 774b9b874a82af042ee76f38260acab16bf6ef275c6d67363f96ce63167b99f5. CRC verification passes for all 2,317 file members.

The archive contains **48 unique mono WAV recordings at 22,050 Hz**, with 48 corresponding audio-chord annotations: two performances (HU33/SC06) of each of 24 compositions. Total audio is approximately 8,123.51 seconds (135.39 minutes). Another 168 annotation files have no bundled matching audio and are not usable audio examples here.

The internal README still calls itself version 2.0; use the pinned v2.1 release and checksum. It also documents an artificial repeat in the bundled HU33 first song. Keep that audio paired with its bundled annotation rather than substituting an original recording with a different structure.

SWD is classical voice/piano, with correlated performances of the same works. **Group by composition before splitting**, keeping both performances together. There are 24 composition groups, not 48 independent works. The [frozen manifest](../../splits/swd-composition-v1.csv) hash-orders composition IDs with a fixed salt and assigns them round-robin to five groups, without consulting labels or model outcomes. It records five potential rotations; this notebook runs **only fold 0: 19 train works / 38 recordings, 5 validation works / 10 recordings**. This is not a five-fold result, and there is no separate final test in this development condition.

## Detailed labels and conversion

CSV files use semicolons and provide start/end, shorthand, extended, majmin and majmin_inv. Use **extended** as the conservative candidate reference, preserving explicit added/omitted degrees. Shorthand can be a separate diagnostic: its root/pitch set differs from extended on 12 of 4,328 events, spanning 31.12 seconds. A shorthand seventh can have an omitted fifth in extended. Do not silently substitute the major/minor reduction or shorthand.

SWD's slash bass uses absolute notes. The source normalizer preserves chord tones while converting bass to a root-relative Harte degree, e.g. B:dim7/C → B:dim7/b2 and A#/D → A#/3. The existing conservative pitch-set mapper then supplies project targets. Both columns parse without failures after conversion. This does not add bass supervision to the current models or justify dropping bass from raw references.

Observed extended-label durations over the bundled recordings are:

| Quality | Annotated seconds |
|---|---:|
| maj | 2,785.14 |
| min | 2,561.64 |
| 7 | 1,452.92 |
| hdim7 | 218.70 |
| dim7 | 186.60 |
| aug | 40.50 |
| dim | 24.64 |
| maj7 | 2.98 |
| Outside the existing complete-label vocabulary | 642.38 |

These are inventory annotation durations, including tiny out-of-audio tails, not train counts or recognition results. Dim/aug/dim7 complement missing GuitarSet train qualities, but SWD remains uneven: little maj7 and no observed min6/minmaj7/sus2. Repeated compositions remain correlated.

## Timing and event admission

There are no annotation overlaps, but **153.030 seconds of audio margins/gaps are unannotated**. Those regions are X, never N. Six SC06 tracks have final annotation overruns of 3.67–24.08 milliseconds, totaling 83.27 milliseconds. Admission clips only a final endpoint within a declared 30-ms tolerance, records its original value and correction, and rejects larger/interior errors. Source annotations/audio remain unchanged. Both front ends receive the same canonical references, with bass and detailed tones preserved for raw-reference scoring.

Exact WAV-file SHA-256 comparison finds no collisions within SWD or against the 300 admitted GuitarSet train/validation recordings. This is not a near-duplicate or musical-similarity test. Composition grouping is additionally required within SWD.

Native event crops use 564,480 original samples (25.6 s), including every tail. Durations are computed from integer sample lengths, not subtraction of large global timestamps: the latter produced a false `25.60000000000001` overrun in an initial audit. The corrected audit retains real grid failures rather than changing their labels.

| Partition | Audio seconds | Audio crops | Encodable 289 targets | CE / training duration retained |
|---|---:|---:|---:|---:|
| Train | 6,540.170 | 274 | 259 | 94.346% |
| Validation | 1,583.337 | 66 | 64 | 96.766% |

All 17 rejected targets fail the unchanged 0.1-s onset grid (collapsed onsets or a rounded onset leaving the clip), not the decoder-length limit. The [per-crop audit](../../reports/baselines/swd-admission/crops.json) preserves exact decisions/errors. TE-DS trains on 259 encodable crops, including explicit X tokens for unsupported/gap regions. Validation token CE selects on 64 encodable targets, with coverage written to metrics. **Free-running recognition uses all 66 validation audio crops, including both invalid-target crops, and full unquantized references.** No validation input is filtered by its label quality. This CE subset is a declared SWD policy; old GuitarSet conditions still require all their validation targets.

Long-recording inference also exposed an ulp-scale endpoint mismatch when adding crop offsets to local durations. The evaluator checks continuity/domain within 1e-8 s, then snaps only roundoff to the exact audio domain required by mir_eval; larger holes/overruns still fail. This changes neither annotation boundaries nor target quantization. A regression covers the real 123.39083900226757-s case and rejection of a 1-ms overrun.

BTC has no event-grid restriction. Unsupported frame targets use the existing ignore policy; evaluation retains detailed raw symbols and reports metric-specific eligible/excluded duration. A Tetrads score is not accuracy over every possible source chord. Bass and chords outside the project vocabulary remain representation limits; inspect per-quality support before judging rare-chord coverage.

## Recipe and execution

The shared SWD adapter creates two distinct caches. BTC uses its existing full-recording centered log-CQT (22,050 Hz, hop 2,048, 144 bins / 24 bins per octave, C1), followed by scalar normalization fitted on the 38 train recordings only. TE-DS resamples each original audio crop with `soxr_hq` to 44,100 Hz, pads tails to 25.6 s, then uses the pinned author's native 257 × 144 log-CQT. It has no scalar normalization. Upsampling cannot restore absent bandwidth. Caches verify source, configuration, fold, artifact hashes and smoke/full identity before reuse.

Both models start from fresh weights at seed 20261119. BTC retains the batch-16 recipe: up to 100 epochs, patience 10, checkpoint selection by validation Tetrads. TE-DS retains the budget-300 candidate: up to 300 epochs, patience 10, checkpoint selection by validation token CE and the existing plateau scheduler. No further cap increase or model redesign is introduced. These are different system recipes, not a controlled architecture-only comparison. Epochs expose different numbers of examples across corpora; compare updates, duration and compute before claiming an added-data effect.

Import **b06_swd_fe.ipynb** into a new Kaggle notebook, enable Internet and a GPU, then run cells in order:

1. Install/import the project and run tests; verify the pinned TE-DS author checkout.
2. Download the checksum-pinned SWD archive automatically. No Kaggle Input attachment is required.
3. Prepare four 25.6-s prefixes and run separate CPU profile + two-epoch smoke stages for both full-size models. Smoke scores are not source performance.
4. Prepare both full caches; profile each on CUDA, then train in fresh subprocesses. A completed matching stage can be verified/reused; incomplete or changed stages require a fresh run tag/path, not partial optimizer resume.
5. Verify all eight stages, profile linkage and metadata, then export **b-swd-fe-seed20261119-results.zip**. Download it to local runs/imports/ for review. The ZIP contains model-output NPZ/checkpoints and metadata, not input CQT/audio or external author code.

Local CPU smoke and full-cache setup checks remain recorded in [admission verification](../../reports/baselines/swd-admission/verification.json). The returned Kaggle/CUDA run is verified separately below; the setup record is preserved as historical evidence. Keep the old notebooks as separate conditions.

Retain Stage B controls: GuitarSet-only, SWD-only and a declared mixture for each model, with per-source evaluation and matched budgets where possible. This inventory does not show that mixing improves recognition.

The release states CC-BY-3.0 with separate recording licenses and a stated restriction against redistribution of modified SC06 audio. Original archives and derived audio remain ignored locally. Include attribution and source conditions in any future release.

## Reproduce and evidence

From the repository root with the pinned archive:

```powershell
.venv/Scripts/python.exe -m acr.data.swd --output runs/swd-inventory-fresh
```

The command reads directly from the archive and rejects a wrong release or existing output directory. Inventory reports: [summary](../../reports/baselines/swd-inventory/summary.json), [48 recordings](../../reports/baselines/swd-inventory/recordings.json), [symbol conversions/counts](../../reports/baselines/swd-inventory/symbols.json) and [inventory verification](../../reports/baselines/swd-inventory/verification.json).

Reproduce admission with `python -m acr.data.swd --admit --output runs/swd-admission-fresh`. Training uses the committed [admission](../../reports/baselines/swd-admission/admission.json), [canonical references](../../reports/baselines/swd-admission/references.json) and crop decisions. Full features can be prepared independently with:

```powershell
python -m acr.data.swd_cache --model btc --config configs/baselines/btc-swd.json --cache data/processed/swd-btc
python -m acr.data.swd_cache --model ted --config configs/baselines/ted-swd.json --cache data/processed/swd-ted
```

Before B2 adds cross-source and declared mixture conditions for **both** F and E, review the SWD-only result and source-fit limitations below. Their per-corpus validation timelines must remain fixed. Additional seeds/folds test different uncertainties; one fold/seed cannot establish general improvement.

## Verified SWD result

The returned b-swd-fe-seed20261119-results.zip runs the prescribed commit 5b44e48, fold 0 and seed 20261119 on a Tesla T4. ZIP CRC, all 95 export hashes, eight exact stage inventories, 65 source hashes per stage, frozen composition roles, detailed references, target index and profile/training initialization links pass verification. Configurations match the prespecified Git snapshots. The archive and checkpoints stay under ignored runs/; no original audio or upstream source is republished.

| Validation metric / selection | BTC frame F | TE-DS event E |
|---|---:|---:|
| Root | 63.24% | 40.80% |
| MajMin | 60.03% | 25.77% |
| Triads | 53.92% | 23.14% |
| Tetrads | **47.32%** | **19.51%** |
| Selected epoch | 37 | 93 |
| Early-stop epoch | 47 | 103 |
| Selected / total optimizer updates | 1,517 / 1,927 | 837 / 927 |

Both stop after ten consecutive non-improving epochs. BTC selects by validation Tetrads; TE-DS selects by minimum token CE (2.74756071), with LR reductions after epochs 97 and 101. All 66 event validation crops are decoded, including the two whose targets cannot be encoded; checkpoint CE still uses 64 targets / 96.766% duration. There are zero forced stops. The event model receives no gold boundaries during inference.

The scoring pool is the same 10 recordings / 1,583.337 seconds. Root/Triads/Tetrads exclude 28.588 X-reference seconds; MajMin excludes 187.148 seconds according to its reduction. Project OOV chords are not automatically excluded by mir_eval: some remain eligible under a metric reduction. Report both eligibility and per-quality support. BTC's separate gold-interval diagnostic is 48.94% over 756 supported events; it is not the full-timeline Tetrads score.

Independent rescoring reproduces all exported BTC argmax labels, supported-event decisions and quality metrics, and all TE-DS token-derived LABs, raw-reference metrics, per-song results and segmentation. E predicts 242 merged segments versus 812 reference segments, with duration-weighted over/under scores 0.89828/0.35595: successful EOS termination has not solved undersegmentation. Both systems remain weak on complex qualities; E has zero correct duration on dim/aug/min7/hdim7/dim7. BTC has zero supported-event successes for those qualities, though frame scoring gives a small 0.186 correct hdim7 seconds.

Time-aligned complementarity gives an oracle-union Tetrads of 52.70%: E adds 83.65 eligible seconds beyond F, about 5.38 percentage points. This assumes access to correctness and is not an implemented fusion or student score. Unfiltered exact-symbol agreement covers 23.95% of eligible duration with only 58.99% Tetrads precision. The pair is not qualified for automatic pseudo-labeling by agreement alone.

Read-only CPU replay uses locally regenerated features because input CQT arrays were not exported. Cache hashes differ across Torch/NumPy/platform environments; no byte-identical-input claim is made. Despite that, all BTC validation argmax frames and all 66 TE-DS token sequences match Kaggle exactly, reproducing all four scores. Selected BTC training Tetrads is 64.99%, a 17.67-point train–validation gap. TE-DS reaches only 26.16% on full training audio, a 6.65-point gap; its clean train/validation token CE is 2.36002/2.74756. All 38 train recordings / 274 audio crops are included, with 15 target-excluded crops featurized solely for post-hoc inference. No targets, optimizer updates or checkpoint reselection are added. Both model-state/checkpoint hashes remain unchanged. Low event accuracy already on training audio indicates a source-fit/free-running limitation alongside generalization; these observations do not isolate its cause.

T4 screening elapsed time is 1,097.82 seconds for BTC and 369.78 seconds for TE-DS, with peak allocated memory 449,722,880 / 671,069,696 bytes. BTC includes per-epoch full-train recognition monitoring, while TE-DS uses per-epoch token CE and selected-checkpoint free-running evaluation. These times are not matched optimizer-throughput measurements.

Decision: retain the SWD source and both recorded baselines, including the negative event result. Do not promote TE-DS as a final teacher, force further epochs after valid early stopping, or infer a GuitarSet benefit from these SWD-only scores. Diagnose the event model's source fit and autoregressive segmentation before an unchanged event repeat or expensive mixture sweep. A later B2 experiment must compare fixed GuitarSet-only / SWD-only / mixture controls on both fixed evaluation domains and report updates/exposure; these results cannot establish dataset or architecture superiority.

Evidence: [archive and protocol verification](../../reports/baselines/b1-swd-fe/verification.json), [independent diagnostics and complementarity](../../reports/baselines/b1-swd-fe/diagnostics.json), [checkpoint replay and source fit](../../reports/baselines/b1-swd-fe/checkpoint-replay.json). The matching-source 127-test setup proof is reused; this verification changes no model, trainer, configuration or notebook.


The [subsequent frozen-checkpoint and long-sequence diagnostic](TE_DS_SWD_DIAGNOSTIC.md) now separates timing from label learning. Oracle onsets alone give only a 0.60-point same-subset gain; a fresh train-only long-fit gate reaches 3/4 exact sequences at the unchanged 300-update cap and fails. Next use the declared paired training-only LR check before an unchanged full-corpus repeat or mixture sweep. The original SWD recognition results and checkpoint remain unchanged.
