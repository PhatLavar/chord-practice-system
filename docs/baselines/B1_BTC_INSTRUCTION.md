# Running B1 BTC on GuitarSet

Prepared on 3 December 2026. Trainer, evaluation and notebook are checked locally on CPU; the returned Kaggle T4 profile and first screening are now independently verified. Read the [B1 results](B1_BTC_RESULTS.md): selected epoch 45, validation Tetrads 17.89%, below the historical TCN control. This is a single-seed GuitarSet development experiment under the [frozen protocol](B1_BTC_PROTOCOL.md), not a published benchmark reproduction or an established teacher upgrade.

For the next batch-size diagnostic, use the separate [B1.1 protocol and b02 instructions](B1_1_BTC_OPTIMIZATION.md). This page and b01 retain the original batch-128 condition. New trainer source intentionally invalidates reuse of older sealed stages; preserve those runs and choose a fresh tag when rerunning under new source.

## Entry points

| File | Responsibility |
|---|---|
| [b01_btc_guitarset.ipynb](../../notebooks/baselines/b01_btc_guitarset.ipynb) | Kaggle setup, cache checks, CPU smoke, GPU profile, screening and export |
| configs/baselines/btc-b1-guitarset.json | BTC architecture and B1 optimization/selection settings |
| src/acr/training/btc.py | Global-batch accumulation, profile identity, fresh initialization and checkpoint selection |
| src/acr/evaluation/btc.py | Raw frame metrics and separately labeled gold-interval diagnostics |

The B1 config refers to the existing configs/p2/p2-guitarset-cqt-player.json for cache identity. That historical config contains TCN training fields; BTC does not use its width, batch size or learning rate. BTC model/training settings come from the B1 config. Feature values, normalization, 240 training recordings and 60 validation recordings remain unchanged. The smoke cache contains two train and two validation recordings. No outer-test recordings are loaded.

## Kaggle sequence

1. Import the new b01 notebook from the repository. Enable Internet and a CUDA GPU. Start at its setup cell so the current package, audio/evaluation dependencies and tests are available. PyTorch uses the preinstalled Kaggle GPU build; the setup does not replace it. Only one GPU, CUDA device zero, is used.
2. Set a fresh RUN_TAG. Its default is b1-btc-guitarset-seed20261119. Changing the tag changes output names, not the configured seed. MICROBATCH defaults to 16; global batch remains 128.
3. Run the data and CPU-smoke cells. Original ZIPs are reused or downloaded; cache preparation reads them without extracting a duplicate WAV tree. Existing caches are checked by source identity, hashes, frozen roles and train-only normalization. The CPU smoke runs two short epochs with global batch 5, microbatch 2 and at most two global batches per epoch. Its score is not full-validation performance.
4. Run the GPU-profile cell. It uses one real training microbatch, allocates Adam state and checks loss/gradients. Read actual allocated/reserved memory and runtime from the printed profile. These are PyTorch process measurements, not total GPU usage across all processes. No validation inference occurs in this step. If memory fails, preserve that attempt, choose a fresh tag and a smaller MICROBATCH before any screening.
5. Run the full-screening cell. It launches a separate process with fresh model, optimizer and RNG state. The initial weight hash must match the pre-update profile. Code, commit, config, cache, device, PyTorch/Python/NumPy/mir_eval identity and profile-artifact hashes must also match. Training performs at most 100 epochs, selects full-validation duration Tetrads, keeps the earliest tied checkpoint and stops after 10 stagnant epochs. Follow the exact LR rules in the protocol.
6. Inspect the final metrics/history, then run export. Save the executed notebook version and download **b1-btc-guitarset-results.zip** into local runs/imports/ for independent checking. Matplotlib is optional for the learning-curve display; JSON histories and export do not require it.

Run All includes the GPU profile and the full-screening cell. A complete stage is reused only after its identity and recorded artifacts are verified. A failed/partial or incompatible stage is preserved and rejected. There is no resume mode for a partially trained model; use a fresh tag rather than deleting files to bypass the checks. The best checkpoint and completed-epoch histories are saved while training, even before the final export.

## Fixing a missing acr import in an existing draft

Editable installation runs in a subprocess. Its .pth file is normally processed at interpreter startup, so installing successfully does not add the source directory to an already running notebook kernel. A subprocess test can therefore pass while the next notebook cell fails with ModuleNotFoundError: No module named acr. The updated setup explicitly activates project/src with site.addsitedir, invalidates import caches and prints the imported acr package path before continuing.

If setup has completed in an older Kaggle draft, run this once before the failing import cell:

```python
import site
site.addsitedir("/kaggle/working/chord-practice-system/src")

from acr.training.btc import identity, validate_complete
```

This activates the checkout in the current kernel; the editable install remains necessary for subprocess CLI calls. Reimport the updated notebook for future sessions, because git pull does not replace cells in a saved Kaggle draft. The regression was reproduced with a real editable pip install in a child process, then fixed using the actual notebook bootstrap in the same parent process. Tests also exercise every Kaggle setup cell in a fresh isolated kernel fixture. Model code, features and optimization settings are unchanged.

## Loss, selection and interpretation

Global batch 128 is processed through microbatches, normally eight passes of 16. Sum supervised-frame cross entropy and divide by the total supervised frames in that actual global batch. Do not average microbatch means when their masks contain unequal counts. The final partial global/microbatch uses its actual counts. Unit tests compare the accumulated update with one global valid-frame loss and exercise ignored frames and a partial microbatch.

Primary Root/MajMin/Triads/Tetrads use complete raw frame timelines and pool correct/eligible seconds across recordings. Prediction requires no gold boundary. The separately named supported_oracle_event_accuracy averages flat probabilities within gold intervals, so it is an oracle diagnostic. Per-quality complete-chord recall/precision is restricted to scored supported-reference events, including N; events without frames are counted separately. Prediction confidence in this diagnostic is a mean flat-label probability, not a calibrated four-head F/E confidence.

Unknown BTC predictions are exported as X, and remain errors on eligible reference intervals. The NPZ prediction array uses project −100 to represent predicted X for interchange; it must never define the reference scoring mask. Use btc_prediction and LAB symbols to retain the unknown/N distinction. Reference −100 remains an ignored/unsupported reference target. This adaptation supplies no positive unknown targets, so the unknown output is not claimed to be a trained detector.

## Artifacts

All stages are grouped under runs/RUN_TAG/:

```text
config.json
smoke/                    # Explicit subset/CPU mode
profile/                  # GPU microbatch evidence, initial-weight hash
screening/
  run.json                # Identity, effective settings, roles, artifact hashes
  config.json
  cache_metadata.json
  validation_references.json
  history.json            # Loss, metric denominators, LR, windows/frames/updates
  best.pt
  metrics.json
  predictions/
    <recording>.npz       # btc_logits, btc_prediction, project prediction, times, reference
    <recording>.lab       # Full-duration symbols, including X
    per_song.json
    reference_events.csv
learning_curves.png       # Optional derived plot
```

Archive the experiment folder, not data/raw or data/processed. Completed run.json hashes its own stage artifacts; it does not hash itself. A new plot in the experiment root does not modify the sealed screening stage. Smoke results are visibly labeled and must not be aggregated as screening results. Historical TCN results provide context but use different optimization budgets; they are not a matched-compute causal comparison.

## Local commands

Use the installed project environment from the repository root. CPU smoke requires the previously prepared smoke cache:

```powershell
.venv/Scripts/python.exe -m acr.training.btc --cache data/processed/guitarset-cqt-player-smoke --output runs/b1-btc-local/smoke --device cpu --smoke
```

GPU profile and full screening, with fresh output paths:

```powershell
python -m acr.training.btc --cache data/processed/guitarset-cqt-player --output runs/b1-btc-gpu/profile --device cuda --profile-only
python -m acr.training.btc --cache data/processed/guitarset-cqt-player --output runs/b1-btc-gpu/screening --device cuda --profile runs/b1-btc-gpu/profile
```

The default config is configs/baselines/btc-b1-guitarset.json. Use --config for the notebook's recorded microbatch amendment. A CPU profile cannot authorize a CUDA run, and a smoke profile cannot authorize a full-cache screening.

## Local proof and limits

Actual notebook configuration/data/CPU-smoke cells were executed locally with only RUN_TAG and project location redirected. The full BTC completed its short training, raw-timeline scoring, earliest-tie selection, selected-checkpoint reload and artifact writing. An independent CPU profile of 16 real full-cache training windows covered 955 supervised frames with finite loss/gradients. Profile and fresh smoke initialization hashes matched. Completed-stage reuse, archive integrity and tests are recorded in [local verification](../../reports/baselines/b1-btc-local-check/verification.json).

That local proof alone did not establish remote setup or CUDA behavior. The subsequently returned `b1-btc-guitarset-results.zip` now supplies verified T4 profile/screening evidence under revision ce1c0d3: 55 epochs, 330 updates, approximately 7.50 minutes and 442.35 MiB peak allocated CUDA memory. Its 60 validation predictions were rescored and the selected checkpoint was replayed on CPU. See the [results and interpretation](B1_BTC_RESULTS.md) before planning another run. Other GPU environments, the unexhausted 100-epoch limit, seed repeats and amended conditions remain untested. TE-DS corpus/crop admission and a second raw-audio source remain separate ongoing work.
