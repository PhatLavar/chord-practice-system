# B0.1: TE-DS full-corpus admission and unknown-289 interface

Verified on 3–4 December 2026. This gate audits the complete frozen GuitarSet development split and checks the required model interface on real training audio. It does not train an event baseline or report recognition accuracy.

## Decision and source basis

Use the explicitly named **TE-DS unknown-289 adaptation** for the first full-corpus event screening. Keep [B0 template-288](B0_TE_DS_INSTRUCTION.md) unchanged as its historical condition. Filtering unsupported targets under template-288 would retain only **20.44% of training audio duration** with the declared crop policy. Adding unknown retains **99.70%**, without pretending that unsupported chords are no-chord.

The [paper's SPLIT representation](https://arxiv.org/html/2604.24386v1) already specifies separate no-chord/unknown qualities and a shared root token for those cases. The [pinned author template](https://github.com/KimLeekyung/ACR_seq2seq/tree/96f5d8c15eacff7da7f24eff61252393f205e5d6) omits the unknown quality. This implementation follows the paper's token categories; it does not claim to recover an unpublished exact token order, preprocessing pipeline or published benchmark result.

`acr.data.event_tokens` keeps 288 as the default. The opt-in vocabulary_size=289 inserts X quality before the special tokens:

| IDs | Meaning |
|---|---|
| 0–256 | Absolute crop time on the existing 0.1-second grid |
| 257–268 | C through B roots |
| 269 | Shared N/X root |
| 270–283 | The existing 14 qualities in author order |
| 284 / 285 | N quality / X quality |
| 286 / 287 / 288 | SOS / EOS / PAD |

Project event label -100 represents X only when this explicit codec condition is selected. Token padding is ID 288, not -100. Supported labels retain project IDs 1–168 and N retains 0. Inferred X must later be exported as X and counted as an error on eligible raw references; it must never create an evaluation mask. Unsupported added/omitted-degree chords become X for this target condition, while their original detailed annotations remain the evaluation reference.

The loader validates the original source vocabulary and all pinned files first, then changes vocabulary bindings in the isolated model module for the opt-in condition. Native embedding/projection dimensions become 289 and native padding_idx becomes 288; leaving the old padding ID at 287 would incorrectly freeze the EOS embedding. No external file is edited or redistributed. The encoder/decoder computations remain the pinned native implementation. Parameter count is **21,377,089**, versus 21,376,064 for template-288. Checkpoints from the two conditions are not interchangeable.

## Corpus and crop contract

Read the pinned annotation.zip and audio_mono-mic.zip directly, with release SHA-256 verification. Reuse [guitarset-player-v1.csv](../../splits/guitarset-player-v1.csv): 240 train recordings from players 00–03 and 60 development-validation recordings from player 05. No player-04 audio or annotations are read. Audio headers, per-recording hashes and duplicate-audio checks across partitions pass. This is a known-repertoire development split, not an untouched test or a five-fold paper reproduction.

Use performed sheet-informed labels, the conservative existing pitch-set mapper and exact audio sample counts at 44,100 Hz. Reconcile annotation seams only within one audio sample (22.68 microseconds); record every adjustment. All 300 recordings need only a final sample-scale adjustment in this release. No real annotation gaps remain after that tolerance. The implementation nevertheless represents any genuine uncovered interval as X, never N, and rejects malformed/out-of-range/overlapping annotations. Original annotations remain unchanged on disk and must be used unquantized for scoring.

Tile each recording into nonoverlapping **1,128,960-sample / 25.6-second** crops and retain the final partial crop. Carry the active chord into crop time zero and merge adjacent equal mapped output IDs, including adjacent X regions. Round event onsets using the same existing codec; reject two distinct events that collapse onto one tick, an onset rounded outside the crop, or a target exceeding the 512-token budget. No automatic boundary deletion, relabeling or crop shift repairs such failures.

| Partition | Recordings | All crops | Template-288 encodable crops | Unknown-289 encodable crops |
|---|---:|---:|---:|---:|
| Train | 240 | 400 | 108 | 394 |
| Development validation | 60 | 100 | 34 | 100 |

Training contains 7,312.291 seconds: template-288 retains 1,494.977 seconds (20.44%), unknown-289 retains 7,290.052 seconds (99.70%). Validation contains 1,828.073 seconds: template-288 can encode only 496.566 seconds (27.16%), while unknown-289 encodes all of it. These are target-feasibility figures, not recognition scores; validation inputs are never selected or filtered using their labels.

Six train tails, each 3.70639 seconds, remain unencodable: comp/solo versions of BN2-131-B from players 00, 01 and 03. Their change at crop-relative 0.04885496 seconds rounds to the same zero tick as the carried initial chord. Exclude those six targets from the initial training pool and preserve their reasons in the manifest. They total only 22.238 seconds. Keep every validation crop. Maximum target length is 50 tokens in train and 47 in validation, so decoder length causes no exclusions here.

On the 289-encodable crops, boundary rounding changes mapped-label duration by 50.205 train seconds (0.689%) and 12.072 validation seconds (0.660%); maximum onset displacement is 0.04973 seconds. This compares mapped labels with their quantized counterparts, not raw-label WCSR or an oracle upper bound for all metric vocabularies.

## Native feature and interface proof

Use the B0 native log-CQT recipe: 44,100 Hz, hop 4,410, 144 bins, 24 bins/octave, default fmin=32.70, centered reflection and apply_log=True. There is no project scalar normalization. This is distinct from BTC's existing 22,050-Hz/2,048-hop cache, and the log choice differs from the author's YAML template as already documented in B0.

Right-pad partial waveforms with zeros to 25.6 seconds **before** native extraction. This avoids reflection-padding failure on short tails and always produces 257 frames. The encoder sees the complete padded context; the native model has no added audio-padding mask. Supply the actual unpadded crop duration to the target codec and free-running grammar, and score only that duration. This tail policy is a declared adaptation whose performance still needs measurement.

The executed training-only probes are:

- Full crop: 00_BN2-131-B_comp, starting at 0, duration 25.6 seconds, containing unknown supervision.
- Shortest admitted train tail: 00_Rock3-148-C_comp, starting at 25.6, duration 0.34079 seconds, with 1,113,931 right-padding samples.

Native features are finite with shape 2×257×144. The full native unknown-289 model returns 2×28×289 logits for these teacher-forced prefixes, with finite cross-entropy and gradients. The X-quality embedding receives a nonzero gradient; the padding embedding receives zero. A separate untrained greedy call starts with SOS alone and produces a valid complete timeline, with token-budget termination explicitly marked. This is syntax/interface proof, not learned recognition or a successful fitting gate.

Read-only replay of the original B0 template-288 checkpoint still produces both exact event-changing sequences, without forced termination. Its checkpoint hash and native padding index 287 are unchanged. All **104 project tests pass**, including the original codec tests and new unknown/gap/grid/crop/SWD tests. No existing notebook cell, BTC recipe or historical run artifact is modified.

## Reproduce and inspect

From the project root, using the existing audio environment and pinned external checkout:

```powershell
.venv/Scripts/python.exe -m acr.experiments.baselines.ted_admission --output runs/b0-ted-admission-fresh
.venv/Scripts/python.exe -m unittest discover -s tests
```

Use a fresh output directory. Raw execution evidence is retained under runs/b0-ted-admission-verified/. Versioned machine reports are [summary](../../reports/baselines/ted-guitarset-admission/summary.json), [all 500 crop decisions](../../reports/baselines/ted-guitarset-admission/crops.json), [native interface proof](../../reports/baselines/ted-guitarset-admission/interface.json), [execution provenance](../../reports/baselines/ted-guitarset-admission/verification.json) and [template-288 replay](../../reports/baselines/ted-guitarset-admission/template288-replay.json). The summary includes per-quality durations, per-recording audio hashes, all sample-boundary corrections and source/split identities.

## Next event B1 contract

The subsequent [B0.2 fitting gate](B0_2_TE_DS_UNKNOWN_FIT.md) now passes both X transition directions. Use this unknown-289 condition and admitted training pool for B1. Prepare native per-crop features, then implement an isolated GPU profile, trainer, full-recording free-running evaluator and Kaggle export. The initial screen should preserve the author's full model, Adam 1e-5 with betas (0.9, 0.98) and eps 1e-9, global batch 32 with a profiled microbatch, validation-token-loss selection, ten stagnant epochs for stopping and the declared plateau scheduler. Freeze the executable budget/config before observing screening results. Start without pretraining or augmentation and name those differences from the paper.

Stitch predicted crop timelines using audio offsets and merge adjacent identical symbols; never supply reference events or tokens at inference. Report duration Root/MajMin/Triads/Tetrads against unchanged raw references, segmentation under/over measures, forced-stop counts and quality support. Teacher-forced token loss/accuracy remains a separate diagnostic. All validation recordings and durations remain in evaluation, regardless of whether a target could be encoded. Comparison with BTC is a baseline-system comparison: native front ends and OOV supervision differ, so it does not isolate architecture.

Data diversity remains a separate requirement. Before crop filtering, train has no dim/aug/dim7 or N examples; validation has dim7 but train does not. Unknown occupies approximately 31.95% of train and 36.24% of validation audio. A new token cannot supply missing chord examples or guarantee calibration. Continue second-corpus audio/annotation admission and retain the Stage B single-source/cross-source/multi-source matrix. This gate provides no event B1 accuracy, GPU memory, full feature-cache preparation, second-corpus admission or qualified final teacher.
