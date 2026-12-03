# B0.2: Unknown-aware TE-DS sequence fitting

Verified locally on 4 December 2026. **Both complete free-running sequences pass at update 70**, including time, root, quality and natural EOS. This closes the short unknown-aware learning gate following [full-corpus admission](B0_1_TE_DS_ADMISSION.md); it does not establish event recognition accuracy on unseen recordings.

## Fixed condition and selection

Reuse the existing fitting pipeline in acr.experiments.baselines.ted_check and the pinned native model, with the explicit 289-token vocabulary. [ted-b0-unknown289.json](../../configs/baselines/ted-b0-unknown289.json) declares seed 20261119, the full 21,377,089-parameter architecture, dropout 0.1, native log-CQT, two two-second clips, Adam 1e-5 with betas (0.9, 0.98), eps 1e-9 and at most 100 updates. Check update 1 and every ten updates; stop at the first complete passing check. No threshold, update cap or seed was changed after seeing the result.

Select only frozen-manifest training recordings, verifying the original archive hashes. Scan in deterministic recording/time order for adjacent annotations with one conservatively supported chord and one OOV chord, with sufficient audio context. Require one example in each transition direction, rather than two arbitrary unknown-containing examples. The OOV chord becomes X in this declared representation; its original symbol remains recorded. It is not a no-chord label or fabricated silence.

Each target is SOS followed by time/root/quality triples and EOS. Teacher forcing is used for optimization only. The passing criterion decodes each audio from SOS alone, using the project grammar and no supplied reference tokens or boundaries. Both entire generated token sequences must match, with no forced token-budget stop. Loss reduction or one correct sequence is insufficient.

## Observed result and preservation

The two clips and raw symbols, PCM hashes, quantized targets, check history and generated intervals are retained in [verification.json](../../reports/baselines/ted-unknown289-fit/verification.json). The model first matches one sequence at update 50, still matches only one at 60, and matches both at 70. A synthetic full-size 257-frame forward/backward check also passes separately from the short real-audio fit.

Checkpoint reload in a fresh process reproduces both exact sequences without forced stopping. Read-only replay of the original template-288 B0 checkpoint also reproduces its original two sequences, and the default selector yields the original clip metadata. Checkpoint files are unchanged by replay. See [replay.json](../../reports/baselines/ted-unknown289-fit/replay.json).

Raw model artifacts remain under runs/b0-ted-unknown289-fit/. The shared selector/decoder APIs retain vocabulary_size=288 by default. The old config, native-mask probe and old notebook cells are unchanged; the legacy probe is not applied to the separately bound 289 vocabulary. All **107 project tests pass**, including unknown transition selection and full-sequence success/failure checks.

## Prespecified B1 recipe

[ted-b1-guitarset.json](../../configs/baselines/ted-b1-guitarset.json) records the initial development-screen recipe before any event B1 validation result. It is not a command to pass to the B0 fitting CLI. The subsequent [B1 implementation](B1_TE_DS_INSTRUCTION.md) now provides its cache, trainer, evaluator and notebook; full GPU results remain pending.

- Full native unknown-289 model and the admitted GuitarSet split: 394 encodable train crops, all 100 validation audio crops; fixed 25.6-second crops with declared right-padded tails, no augmentation/pretraining/scalar normalization.
- Global batch 32, proposed microbatch 4 subject to an isolated GPU profile. Accumulate summed CE and normalize by the actual non-PAD target-token count per global batch, including X and EOS; keep the final partial batch.
- Adam 1e-5, betas (0.9, 0.98), eps 1e-9, no weight decay. Development budget at most 100 epochs, distinct from the author's much larger YAML maximum.
- Select the earliest strict minimum validation token CE. Stop after ten epochs without improvement. ReduceLROnPlateau uses minimum loss, factor 0.5, patience 3, threshold 0 and minimum LR 1e-6. Training scores never select checkpoints.
- After best-checkpoint reload, decode every validation recording without gold context. Stitch crop intervals by audio offset and merge adjacent equal symbols. Report raw-reference duration Root/MajMin/Triads/Tetrads, under/over segmentation, forced-stop counts and quality support. Token CE remains a separate diagnostic.

Initial Adam/batch/plateau-loss choices follow the pinned author's template. Fixed crops, no augmentation, explicit token ordering/grammar, tail handling and the smaller budget are project adaptations. BTC selects by Tetrads and uses a different front end/OOV supervision, so comparison is between declared systems rather than an isolated architecture ablation. Amend the executable protocol explicitly if profiling requires a microbatch change; retain global batch and record the final measured condition.

## Reproduce and next gate

```powershell
.venv/Scripts/python.exe -m acr.experiments.baselines.ted_check --config configs/baselines/ted-b0-unknown289.json --output runs/b0-ted-unknown289-fit-fresh
.venv/Scripts/python.exe -m unittest discover -s tests
```

Use the existing audio environment, pinned external checkout and original GuitarSet archives. Outputs must be fresh. No CUDA profile, full feature cache, B1 optimizer run, event validation score or Kaggle notebook execution has occurred. Two training sequences do not establish N recognition, arbitrary event-layout learning or generalization. Next implement the native crop cache, isolated profile, trainer, full free-running evaluator and notebook under the prespecified recipe. SWD's [composition/timing admission](SWD_CORPUS_ADMISSION.md) remains a separate prerequisite for multi-corpus training.
