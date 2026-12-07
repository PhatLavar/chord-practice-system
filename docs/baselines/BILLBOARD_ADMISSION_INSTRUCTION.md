# B5: Billboard admission and a common NNLS frontend for F/E

Follow-up: [b13 common-chroma training setup](BILLBOARD_MIXTURE_INSTRUCTION.md) is now implemented and locally checked. The initial admission counts below remain a historical snapshot; stable relative crop duration corrects floating-point eligibility errors in the new runtime. See the new instructions for current counts, cache readiness and pending GPU execution.

[Tiếng Việt](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md) · [Admission plan](../../configs/baselines/billboard-admission.json)

## Status and scope — 7 December 2026

The source/target audit and six real-audio feature probes are complete. Billboard is a **candidate for a declared feature-compatible multicorpus pilot for both F and E**. This is not proof of identical historical extractor binaries, waveform alignment or model improvement. **No full new feature cache, three-corpus trainer, Kaggle training notebook or model training is produced in this admission step.** Those are the next implementation slice after the findings below, not completed work.

Reuse the reviewed [P0 source release and frozen groups](../p0/P0_INSTRUCTION.md). Do not train from the historical P1 cache: it normalizes each 12-bin block separately and uses the older label path. The new study requires raw official chroma and the conservative exact-pitch-set mapper already used by the audio baselines.

## Source and split accounting

The [official release](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/) supplies annotations/features, without original audio. P0 found 890 paired slots, 883 eligible slots and 734 grouped representatives. This gate preserves all groups and the existing manifest; it does not resplit or relabel hidden data.

| Frozen role | Representatives | Used here |
|---|---:|---|
| train_labeled | 367 | Feature/target admission; future auxiliary training |
| validation | 110 | Admission diagnostics; future secondary development scoring |
| train_hidden | 146 | No annotation content read; not converted into supervised data |
| test | 111 | No annotation content read or evaluation |

Checksums of index, LAB archive and Chordino archive match P0. The manifest is LF-hash pinned. Artist/title metadata agrees with the index; normalized credits do not cross frozen partitions. No semantic feature duplicate is found among the 477 selected representatives. This is not a new deduplication of every unavailable or unselected recording.

**Cross-corpus limits:** GuitarSet provides improvised performances rather than matching commercial song catalog IDs; admitted SWD is the Schubert D911 cycle. Available catalog/provenance information does not establish a matching Billboard recording. Without Billboard audio, waveform hashes/acoustic fingerprints cannot certify that every recording, arrangement or underlying work is distinct. The audit reports this as unavailable evidence, not a proven absence of overlap.

## What passed for the current F/E interfaces

| Measurement | Train labeled | Validation |
|---|---:|---:|
| Annotation extent | 22.0117 h | 6.6442 h |
| Native 24D feature frames | 1,705,222 | 514,764 |
| F frames after preserving its native hop | 852,611 | 257,382 |
| F scored complete-label/N frames | 748,250 | 228,016 |
| E candidate 25.6-s crops | 3,276 | 985 |
| E token- and feature-admissible crops | **2,389** | **753** |
| E feature-uncovered crops | 277 | 80 |
| E grid/endpoint-invalid crops | 616 | 157 |
| Original duration retained in admitted E crops | **16.6847 h (75.80%)** | **5.2442 h (78.93%)** |

Rejection categories overlap: six train and five validation crops fail both checks. They must not be added as disjoint counts. All selected records parse; none is excluded wholesale for malformed labels/features. Raw references stay unchanged. Grid rejection means an onset collides or rounds outside the clip on the strict 0.1-s interface; it does not prove the source annotation is wrong.

For F, the native NNLS hop is approximately 0.046439909 s. Select every second frame to preserve the established F hop of 2048/22050 s and the duration covered by its 108-frame window. N remains N; OOV and annotation gaps remain ignored targets rather than N. The audit's supported frame count includes N and is not an accuracy score.

For E, reuse unknown-289 encoding with the same 14 qualities, shared N/X Root and separate N/X qualities. No new Bass or extension heads are introduced. Input has 257×24 values on the 0.1-s grid; an observed full-crop endpoint may be included, and values after actual duration are zero-padded. Missing feature observations **inside** annotation extent are not padding/silence. Such crops fail the feature gate for train/CE. Do not shift onsets, drop a distinct chord or invent features to make them pass.

After grid quantization, mapped-label disagreement is 631.04 s / 1.0506% of retained train duration and 202.76 s / 1.0740% of retained validation duration. This measures rounding against supplied labels, not error against true audio boundaries. The official source explains that only the first chord of each phrase is manually aligned; subsequent timings are interpolated. That limits precise-boundary claims for E.

The [summary](../../reports/baselines/billboard-admission/admission.json) records raw and E-retained seconds for each quality. Billboard adds supported major/minor/seventh examples and N intervals; it does not automatically solve rare-chord recognition. Filtering changes class support, including reducing retained train N duration from 3,587.67 to 2,080.67 s.

## Common extraction recipe and measured differences

The release documents author NNLS defaults except **1% rolloff**. The [pinned NNLS source](https://github.com/c4dm/nnls-chroma/tree/4c5f214a75cb354f8d8c933e161377c5b4d83713) calls that parameter `rollon`; its default is 0. Earlier b11/b12 used 0. Matching width alone is insufficient.

Prepare a separate transform with rollon 1, NNLS on, global tuning, whitening 1, shape 0.7, no chroma normalization, bass then treble in A-first order. Proposed new extraction uses the pinned plugin at 44,100 Hz, block 16,384, hop 2,048, one right analysis block and trimming to real duration. Historical Billboard host/plugin versions and block/sample-rate details are not fully supplied by the release; matching documented parameters and observed timestamp ratio is not exact binary/numerical reproduction.

**Extract each admitted GuitarSet/SWD recording once, then sample both families' grids.** Earlier E NNLS was extracted separately from each padded crop, which changes tuning/analysis context. Therefore the old b12 scores cannot be the direct control for the proposed data-addition experiment.

[Real probes](../../reports/baselines/billboard-admission/recipe-probes.json) use predetermined train recordings `00_BN1-129-Eb_comp` and `Schubert_D911-01_HU33`, never protected GuitarSet player 04. Raw waveform hashes match admission. Six pinned-host/plugin executions compare whole-record rollon 0/1 and crop-first rollon 1:

- Rollon mean absolute feature change: 0.02980 GuitarSet / 0.12394 SWD; maximum change 1.9290 / 2.4009. These are feature units, not accuracy deltas.
- Whole-record versus crop-first change on the first E window: mean 0.0000001204 GuitarSet / 0.013335 SWD. The GuitarSet recording is only 22.324 s, so its comparison mostly changes trailing padding, not a long-record tuning context. Do not generalize that small difference to all guitar recordings.
- Both new whole-record outputs are finite/nonnegative, preserve F timing and form actual 257×24 E inputs. GuitarSet has 224 observed/33 zero-padded E frames; SWD has all 257 observed. Nearest-grid displacement is at most 23.175 ms.

Old NNLS code, transform, binaries and b11/b12 caches remain unchanged. New probe files live under ignored `runs/billboard-recipe-probes/`; machine reports live under `reports/`, and documentation stays Markdown under `docs/`.

## Proposed training screen — not implemented or run

After full common caches and adapters are prepared/validated, use four fresh runs: each of F/E receives (a) GuitarSet+SWD control and (b) that pair+Billboard. Hold architecture, loss, seed, input width, update cap and checkpoint rule fixed. Both arms must use the new whole-record rollon-1 recipe; reusing old rollon-0 control scores would confound data and frontend changes.

For the initial screen, propose seed 20261119, F 2,000 and E 1,800 updates. Control sampling is 50/50 GuitarSet/SWD; candidate sampling is 25/25/50 GuitarSet/SWD/Billboard (F batches 4/4/8; E 8/8/16). This deliberately reallocates fixed compute and halves old-source exposure: it tests a practical fixed-budget recipe, not additional data at identical old-source exposure. Report examples, scored frames and supervised tokens per corpus; equal examples are not equal tokens.

Fit F's scalar normalization on **control GuitarSet/SWD training values only**, then freeze/share it across both arms; no Billboard or validation statistics select that scale. E keeps raw chroma and its native input LayerNorm. Preserve original GuitarSet/SWD model-selection criteria on those two development pools; Billboard validation is secondary diagnostic evidence, not an extra selection source. Select only the labeled Billboard train representatives.

Before training, explicitly implement full validation coverage: grid-invalid targets may be excluded from CE but must still receive free-running predictions when features exist. Unobserved feature tails need an explicit X coverage mask; do not silently drop their raw reference duration or extend a predicted chord through missing evidence. Full recognition must not be reported only on the easy 753 token/feature-admissible validation crops.

The pilot does not establish multicorpus benefit versus every single-corpus control, five-fold generalization or benchmark equivalence. Repeat seeds only after the bounded screen merits confirmation. Auxiliary clip datasets, E architecture/loss changes, final teacher promotion and student/KD remain separate work.

## Reproduce and inspect

From repository root with the existing local sources:

```powershell
.venv/Scripts/python.exe -m acr.data.billboard.admission --output runs/billboard-admission-check
.venv/Scripts/python.exe -m unittest discover -s tests -p test_billboard_admission.py
.venv/Scripts/python.exe tools/probe_billboard_recipe.py prepare --work runs/billboard-probes-check
.venv/Scripts/python.exe tools/probe_billboard_recipe.py extract --work runs/billboard-probes-check
.venv/Scripts/python.exe tools/probe_billboard_recipe.py score --work runs/billboard-probes-check --output runs/billboard-probes-check/result.json
```

Use unused audit/probe directories. Probe extraction requires the already pinned Sonic Annotator/plugin installation: Linux x86_64 or the existing Ubuntu WSL toolchain on Windows, with the local admitted GuitarSet/SWD archives/caches. It installs/downloads nothing and runs no model optimizer. Full regression passes **175 tests**; five new tests cover feature tails, F hop/E geometry, N/OOV/gap separation, strict quantization, duplicate-group leakage and isolated transform changes. Existing notebook setup/import checks remain included.

[Verification record](../../reports/baselines/billboard-admission/verification.json) binds the source/config/report hashes and checks report arithmetic, retained duration, crop eligibility and input geometry. [Recording ledger](../../reports/baselines/billboard-admission/recordings.json) and [crop ledger](../../reports/baselines/billboard-admission/crops.json) retain each decision. No full-cache or trainer readiness is inferred from these checks. Nearest-grid coverage permits at most one native NNLS hop of displacement; it does not permit arbitrary extrapolation across a missing tail.
