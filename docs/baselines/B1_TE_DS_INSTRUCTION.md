# B1: TE-DS unknown-289 GuitarSet screening

Implemented and checked locally on 4 December 2026. This runs the [prespecified B1 recipe](../../configs/baselines/ted-b1-guitarset.json) after [admission](B0_1_TE_DS_ADMISSION.md) and [unknown-aware fitting](B0_2_TE_DS_UNKNOWN_FIT.md). Full native features, CPU profiling, actual notebook smoke cells and integrity/selection/export checks pass locally. The subsequently returned [Kaggle run is now verified](B1_TE_DS_RESULTS.md): 19.53% validation Tetrads at the 100-epoch cap. Read the results before launching another condition.

## What this experiment measures

One seed (20261119), full native 21,377,089-parameter unknown-289 model, frozen GuitarSet player development split. There are 240 train recordings and 60 validation recordings; player 04 is not read. The cache retains all 500 crop decisions, six excluded train targets and 494 feature crops: 394 train and all 100 validation crops. SWD is not mixed into this condition. Its [admission stream](SWD_CORPUS_ADMISSION.md) remains separate, followed by the Stage B per-source/cross-source/mixture matrix for both systems.

Each 25.6-second crop receives native 44,100-Hz log-CQT at hop 4,410, 144 bins/24 bins per octave. Partial waveforms are right-padded before extraction; target/decode duration stays unpadded. No augmentation, pretraining or scalar normalization. Cache files are features.npy, index.json, references.json, admission.json and metadata.json; the feature array is memory-mapped. Metadata binds source code, split/release hashes, author pin and every cache artifact. Partial or changed caches are rejected, not overwritten.

Global batch 32 with microbatch 4 gives **13 optimizer updates per full epoch**, including the final ten-example partial global batch. CE includes X and EOS and ignores only PAD=288. Microbatch summed losses are divided by the actual non-PAD token count of the entire global batch, rather than averaging microbatch means. A numerical test compares these accumulated updates with true variable-length global batches, including a partial tail.

Use Adam 1e-5, betas (0.9, 0.98), eps 1e-9; at most 100 epochs, ten stagnant epochs for stopping, earliest strict minimum validation token CE for selection. The plateau scheduler is as frozen in the config. Token CE is teacher-forced; recognition scores are measured separately after reloading the selected checkpoint. No train metric selects the checkpoint.

## Kaggle steps

1. Import [b04_ted_guitarset.ipynb](../../notebooks/baselines/b04_ted_guitarset.ipynb) as a **new notebook**, enable Internet and select a GPU. Restart the kernel when replacing an older draft; the old draft is not automatically changed by git pull.
2. Run setup, then experiment preparation. Setup installs the project and activates src in the running kernel. Preparation obtains the pinned external TE-DS checkout and checks all source hashes, downloads/verifies GuitarSet, and loads the B1 config. Author source stays external and is not included in this project or output ZIP.
3. Run CPU smoke. It prepares four recordings/four feature crops, runs an isolated native profile and a fresh two-epoch training process, reloads the best checkpoint and exports full validation timelines. Smoke overrides global batch/microbatch to 5/2 and decode budget to 8; forced stops and smoke metrics are not B1 performance evidence.
4. Prepare the full native cache on CPU and run the isolated CUDA profile. Native extraction processes 494 crops and can take time; the cache is reused after verification. Profiling uses the four longest admitted training token sequences (up to 50 tokens), full 257-frame features and one Adam update. Check finite loss and peak memory. A profile failure prevents the training stage. Do not silently reduce global batch or architecture; any microbatch amendment must be recorded and use a fresh run tag.
5. Run full screening. It starts from fresh seed-initialized weights, checks equality with the profile's initial state hash, trains with the fixed CE selection rule, then decodes all validation audio crops from SOS alone. The profile's updated weights are not training initialization. Preserve the complete history and all outcomes.
6. Run export and download **b1-ted-guitarset-seed20261119-results.zip** into local runs/imports/. It requires all four stages, revalidates their source/config/cache/runtime identities and profile links, rejects unexpected root files, writes a checksum manifest and checks ZIP CRC.

Do not launch unchanged seed repeats until this first result is inspected. Do not change learning settings based on smoke scores. Save the executed notebook version and retain the complete exported archive.

## Outputs and interruption behavior

```text
runs/b1-ted-guitarset-seed20261119/
  smoke-profile/              # Isolated CPU profile
  smoke/                      # Two-epoch CPU pipeline proof
  profile/                    # Isolated CUDA microbatch profile
  screening/
    best.pt
    history.json
    metrics.json
    run.json                  # Sealed artifacts and exact run identity
    validation/
      *.lab                   # Merged complete predicted timelines
      crops.json              # Raw generated tokens, offsets and forced-stop flags
      per_song.json
  cache_metadata.json
  cache_index.json
  cache_references.json       # Original detailed annotations, not rounded targets
  config.json
  export_manifest.json
```

Completed matching stages can be reused without modifying them. Changed/missing/extra files, a different device/runtime/source/config/cache, an incomplete stage or changed profile linkage are rejected. There is **no optimizer/RNG checkpoint resume**. Preserve interrupted runs and choose a fresh RUN_TAG; the cache can still be reused when its own identity remains valid. The selected best.pt is an evaluation checkpoint, not a continuation checkpoint. Do not delete a partial stage to label a restart as resumed training.

Audio, feature arrays and external source are excluded from export. Cache identities, crop decisions, references, profile/training manifests, checkpoints and predictions remain available for independent result verification.

## Recognition and segmentation interpretation

Inference reads features, audio offsets and actual crop durations; it does not use target tokens, reference events or gold boundaries. Predicted intervals are offset into recording time, checked for full audio coverage, then merged across equal adjacent labels, including crop seams. A token-budget stop closes a complete event and remains marked forced_stop.

Root/MajMin/Triads/Tetrads use unchanged raw-reference timelines and mir_eval metric-specific exclusions. Corpus scores sum correct/eligible seconds. Predicted X remains an error on eligible references. quality_tetrads reports raw reference/eligible/correct seconds by mapped quality, including OOV; it is not precision, event recall or calibrated confidence.

Segmentation reports per-song mir_eval.chord.overseg/underseg, after merging identical annotation holds, and their audio-duration-weighted corpus means. Higher is better. No published-paper SQ equivalence is claimed. BTC and TE-DS use different native front ends, OOV supervision and checkpoint selection, so compare declared baseline systems, not an isolated architecture effect. Both use the shared development recording split; this is not the 471-song/five-fold paper benchmark or a final teacher qualification.

## Local proof and limits

Prepared all 494 native feature crops and retained all 500 decisions locally. Executed the actual notebook preparation/smoke cells against the installed project, original archives and pinned checkout, with only project location/RUN_TAG redirected. Full native CPU profiling also checks the full-cache longest-token microbatch geometry. Local smoke verifies selection/reload, free-running timelines, sealed artifacts, profile linkage and matching fresh initialization. Fixture tests exercise full-mode selection/earliest ties/early stopping/reuse, corrupt/partial artifacts and positive/incomplete export paths.

Machine evidence is under [reports/baselines/b1-ted-local-check](../../reports/baselines/b1-ted-local-check/verification.json). Local CPU smoke uses two validation recordings and short decoding; its scores are not corpus results. The CPU profile is not a VRAM measurement. The returned Kaggle archive now provides verified T4 profile, full screening and prediction evidence under e7d2125; see [results and limits](B1_TE_DS_RESULTS.md). Other GPU environments and any amended budget remain untested.
