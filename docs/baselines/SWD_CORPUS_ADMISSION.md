# SWD: paired-audio inventory before corpus admission

Inventory completed on 4 December 2026. **SWD is downloaded and inspected locally, but is not yet admitted to training.** It is a concrete second audio-source candidate for both BTC and TE-DS, using each system's declared front end.

## Source and observed pairs

Use the authors' [Schubert Winterreise Dataset v2.1](https://zenodo.org/records/10839767), described in the [dataset paper](https://doi.org/10.1145/3429743). The ignored local archive is data/raw/swd/Schubert_Winterreise_Dataset_v2-1.zip. Its 517,380,038 bytes match the published MD5 591c377c6d3db522fd159b8b70180978. Local SHA-256 is 774b9b874a82af042ee76f38260acab16bf6ef275c6d67363f96ce63167b99f5. CRC verification passes for all 2,317 file members.

The archive contains **48 unique mono WAV recordings at 22,050 Hz**, with 48 corresponding audio-chord annotations: two performances (HU33/SC06) of each of 24 compositions. Total audio is approximately 8,123.51 seconds (135.39 minutes). Another 168 annotation files have no bundled matching audio and are not usable audio examples here.

The internal README still calls itself version 2.0; use the pinned v2.1 release and checksum. It also documents an artificial repeat in the bundled HU33 first song. Keep that audio paired with its bundled annotation rather than substituting an original recording with a different structure.

SWD is classical voice/piano, with correlated performances of the same works. **Group by composition before splitting**, keeping both performances together. There are 24 composition groups, not 48 independent works. No split is created by this inventory.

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

## Remaining admission gates

There are no annotation overlaps, but **153.030 seconds of audio margins/gaps are unannotated**. Those regions are X, never N. Six SC06 tracks have final annotation overruns of 3.67–24.08 milliseconds, totaling 83.27 milliseconds. The next admission must record bounded final-end clipping against exact sample counts, preserve the original source and reject larger/interior errors. No timing repair was applied by this inventory.

Before training, implement a composition-group split; cross-source overlap checks; canonical normalized extended references; explicit gap/end handling; and model-specific crop/grid/OOV audits. Then prepare features and run train-only fitting checks. BTC can use its declared 22,050-Hz front end; TE-DS requires explicit resampling to 44,100 Hz. Upsampling cannot restore absent bandwidth.

Retain Stage B controls: GuitarSet-only, SWD-only and a declared mixture for each model, with per-source evaluation and matched budgets where possible. This inventory does not show that mixing improves recognition.

The release states CC-BY-3.0 with separate recording licenses and a stated restriction against redistribution of modified SC06 audio. Original archives and derived audio remain ignored locally. Include attribution and source conditions in any future release.

## Reproduce and evidence

From the repository root with the pinned archive:

```powershell
.venv/Scripts/python.exe -m acr.data.swd --output runs/swd-inventory-fresh
```

The command reads directly from the archive and rejects a wrong release or existing output directory. Reports: [summary](../../reports/baselines/swd-inventory/summary.json), [48 recordings](../../reports/baselines/swd-inventory/recordings.json), [symbol conversions/counts](../../reports/baselines/swd-inventory/symbols.json) and [verification](../../reports/baselines/swd-inventory/verification.json).

No SWD features, folds, training, validation accuracy or multi-corpus result are claimed. Executable corpus admission is the next gate.
