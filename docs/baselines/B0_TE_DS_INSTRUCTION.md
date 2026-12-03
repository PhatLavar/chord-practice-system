# B0 TE-DS template compatibility

Verified locally on 3 December 2026. This is a source/runtime and train-only fitting check, not a validation benchmark. The pinned author encoder/decoder has 21,376,064 parameters. No pretrained checkpoint or validation recording is used.

## Source and execution boundary

The [author repository](https://github.com/KimLeekyung/ACR_seq2seq/tree/96f5d8c15eacff7da7f24eff61252393f205e5d6) is pinned at 96f5d8c15eacff7da7f24eff61252393f205e5d6. [ted-source.json](../../reports/baselines/ted-source.json) records LF-normalized hashes for its 25 files. No root license file or explicit license declaration was found at this revision. Author code remains in an ignored local checkout, not in the published project source.

The loader in src/acr/models/ted.py checks the revision and every source hash before execution. It executes the original transformer layers and model class, replacing only model import bindings. Vocabulary assignments are isolated from the legacy dataset imports. It also loads the original CqtLayer and its helper functions, leaving out the unused SignalProcessor wrapper and base.utils import. Model computations and CQT computations are unchanged. The author's data pipeline, Lightning wrapper, path configuration and pretrained-checkpoint loader are not executed or certified by this check.

## Token and time contract

The [paper](https://arxiv.org/html/2604.24386v1) describes a 289-token SPLIT vocabulary with an unknown-quality token. The pinned full_train template defines 288 tokens, with no unknown quality. B0 explicitly tests the **template-288 supported-label condition**, not a claim that these two vocabularies are equivalent.

| Tokens | Meaning |
|---|---|
| 0–256 | Absolute clip onset on a 0.1-second grid |
| 257–268 | C through B roots |
| 269 | N root |
| 270–283 | 14 supported qualities in the author's order |
| 284 | N quality |
| 285 / 286 / 287 | SOS / EOS / PAD |

Author quality order is maj, min, dim, aug, maj7, min7, 7, dim7, hdim7, minmaj7, maj6, min6, sus2, sus4. It differs from project complete-chord IDs. The project codec checks all 168 supported complete chords plus N against this ordering.

The project sequence is SOS, then time/root/quality triples, then EOS. PAD may follow EOS for batching. Require an event at time zero, strictly increasing onsets below the declared duration, paired N root/quality, and a final interval extending to the exact clip duration. Encode rounds onsets to one decimal place; it rejects collapsed onsets, empty sequences and unsupported targets instead of changing them to N. Round-trip fidelity refers to this quantized timeline, not exact recovery of unquantized annotation times. Gaps and OOV reference regions must be handled explicitly by future dataset admission.

## Native decoder findings and project adaptation

The diagnostic calls the actual native decoding method with controlled logits. For batch size two it returns SOS, C-root, EOS without a time/quality triple: the grammar mask is conditional on batch size one. Native masks also allow EOS immediately after SOS and allow a major-quality token after the N root. These are executable counterexamples, not observations of a trained model's error rate.

Project greedy inference therefore uses the original neural encoder/decoder with a separate strict grammar. It starts from SOS alone, permits time zero for the initial event, pairs N correctly, requires strictly increasing times, and permits EOS only after a complete event. No reference tokens or boundaries are supplied. Decode one clip at a time. A token-budget stop closes a complete event, sets forced_stop=True and remains visible in outputs; it must not be reported as natural EOS termination. This inference policy is an adaptation, not an assertion of equivalence to author decoding.

## Audio contract

Use the verified GuitarSet mono microphone archive at 44,100 Hz. Native CqtLayer uses 144 bins, 24 bins/octave, its default fmin=32.70, hop 4,410 and centered reflection padding. B0 explicitly chooses apply_log=True, matching the paper's amplitude description while differing from full_train/hparams.yaml's False. No project scalar normalization or old 22,050-Hz/2,048-hop cache is passed to this path.

Two seconds of audio produce 21 centered frames with timestamps 0.0 through 2.0 seconds; the endpoint frame is retained by this native extractor. A 25.6-second crop has 257 frames. The synthetic full-size forward/backward check uses 1×257×144 input. Its seven decoder positions produce 1×7×288 logits; the decoder length is determined by the token prefix, not the audio-frame count.

## Reproduction

Install the project and audio requirements as described in the [structure guide](../architecture/PROJECT_STRUCTURE.md). PyTorch must already be installed; requirements-audio.txt currently supplies the audio/evaluation additions.

From the repository root, obtain the pinned external checkout once:

```powershell
git clone https://github.com/KimLeekyung/ACR_seq2seq.git runs/external/ACR_seq2seq
git -C runs/external/ACR_seq2seq checkout --detach 96f5d8c15eacff7da7f24eff61252393f205e5d6
.venv/Scripts/python.exe -m acr.experiments.baselines.ted_check --output runs/b0-ted-check-fresh
```

Skip clone when that checkout already exists; verify its pin rather than replacing it. An existing diagnostic output is rejected. The command requires the original verified GuitarSet annotation/audio ZIPs under data/raw/guitarset. It creates no corpus cache and writes the checkpoint/history evidence under the selected ignored run directory.

## Verified result

The final diagnostic selects two two-second training clips using the frozen player manifest. Each contains one chord change, and the pair covers four qualities. Selection is deterministic, requires adjacent annotations with supported labels and different qualities, and never reads validation/test audio to select examples.

| Recording | Clip start | Chords | Quantized change |
|---|---:|---|---:|
| 00_BN1-129-Eb_comp | 13.8 s | D#:maj7 → A#:maj | 1.1 s |
| 00_BN2-166-Ab_comp | 0.4 s | C#:min6 → F#:7 | 1.0 s |

With the full template architecture, original dropout 0.1, seed 20261119 and Adam at 0.00001 with betas (0.9, 0.98), both complete sequences are generated exactly at the first passing check, update 40. Neither sequence needs forced termination. Checkpoint reload reproduces both. The first event-changing CPU diagnostic took about 22.75 seconds; this is not a GPU throughput estimate. The final verification record reports its own observed replay time. [verification.json](../../reports/baselines/b0-ted/verification.json) preserves input identities, hashes, raw/quantized onsets, model configuration, native counterexamples and learning history. Final raw artifacts are in runs/b0-ted-verified/.

An earlier constant-chord trial fitted two maj7 clips at update 10. It was superseded because it did not exercise chord changes or multiple qualities; only the final event-changing diagnostic is retained as the fitting gate. Two short training sequences cannot establish generalization, rare-chord reliability, N/unknown recognition, arbitrary clip decoding or full-recording stitching quality. The selected clips contain no N supervision.

All 76 project tests pass after this addition, including six token/decoder/source-integrity tests and the predicted-X metric regression. Static validation passes for 17 existing notebooks, 20 configs and 237 local documentation links. No existing notebook cell was changed by this B0 addition, and no remote Kaggle/GPU replay is claimed.

## Remaining work before event B1

The subsequent [B0.1 full-corpus admission](B0_1_TE_DS_ADMISSION.md) now audits all 500 development crops: template-288 would retain only 20.44% of train duration, while an explicit unknown-289 adaptation retains 99.70%. Its native full-model interface and original-template checkpoint replay pass locally. Keep this B0 condition as template-288; the full-corpus event screen will use the separately named adaptation. Unknown-aware sequence fitting now passes in B0.2. The subsequent [event B1 execution path](B1_TE_DS_INSTRUCTION.md) now implements crop/tail stitching, free-running evaluation and the trainer/notebook; full GPU results remain pending. Teacher-forced token accuracy and old oracle-E results are separate diagnostics. Original paper preprocessing/training equivalence, the native legacy runner, GPU memory and unseen-recording performance remain unverified.
