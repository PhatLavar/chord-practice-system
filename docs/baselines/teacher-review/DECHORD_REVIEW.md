# DeChord: product reference and model-source review

Reviewed 8 December 2026. [Vietnamese](DECHORD_REVIEW-VIE.md). [Pinned source receipts](../../../reports/baselines/teacher-review/dechord-source-review.json). **Static code/document review only:** no app execution, listening test, dependency installation, downloaded weights, model training or accuracy benchmark.

## Conclusion for this project

DeChord is a relevant **song-to-practice product reference** and a route to an established component-based recognizer. Reuse the product/interface lessons; keep our two-teacher/student hypothesis as a separate measured research contribution. The reviewed code does not establish that DeChord is more accurate than our systems, that a third teacher is needed, or that current F/E can supervise a larger vocabulary.

Versions matter: DeChord `aaca21a10a67088a761b75c54f5ab217e9e984df`; lv-chordia tag v1.1.0 `990f00177029f043be24478f867005a52c6c304e` (also named in DeChord verification notes); original research code `481f4ce703f8822b99f4037e9104ba1760e21ea3`. DeChord's dependency range is `lv-chordia>=1,<2`, not an exact version pin. Its adapter supports a resident session when an installed release provides it and a one-shot API otherwise. Current upstream master must not silently stand in for the installed package.

## What actually recognizes chords?

| Layer | Observed implementation | Meaning |
|---|---|---|
| DeChord application | Browser React/TypeScript + local Python backend, with a Tauri desktop shell; legacy PyQt retained separately | Do not infer the current stack from the older repository description alone |
| Preferred chord engine | `LvChordiaEngine` delegates to pretrained lv-chordia | The app is primarily an inference/product integration, not a teacher/student training implementation |
| Alternative chord engine | madmom CNN feature processor → CRF chord recognition | Separate recognizer/provenance; its major/minor/N scope is not the same as the richer engine |
| Harmony output | Timed labels, then deterministic parsing into root, quality, notes, intervals and bass fields | Parsed fields are not independently predicted/calibrated neural component probabilities |

Sources: [engine adapter](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/engines/chord.py), [requirements](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/requirements-analysis.txt), [domain records](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/domain/models.py), [madmom source](https://github.com/CPJKU/madmom/blob/main/madmom/features/chords.py). The normal adapter supplies no model confidence; the field stays nullable. Do not convert a parsed chord or successful analysis status into a 0.9 confidence target.

The pinned lv-chordia inference path is **audio → wide CQT → CNN + bidirectional LSTM → six component probability groups → averaging across five pretrained networks → dictionary-constrained HMM → timed chord labels**. Its extractor builds 288 bins for the shift-compatible representation and the network consumes the central 252-bin slice. This is not our 24-channel NNLS input, not our 144-bin CQT, and not a frame/event teacher pair. Five-model inference averaging is not knowledge distillation into a student. [Inference implementation](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/chord_recognition.py), [network](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/chordnet_ismir_naive.py), [extractor](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/extractors/cqt.py).

Conceptual factors are Root, Triad, Bass, Seventh, Ninth, Eleventh and Thirteenth. The network combines **Root + Triad** in its first categorical group; the remaining groups are Bass/7/9/11/13. Therefore “seven musical factors” does not imply seven independent heads. The author's original representation is closely related to the user's earlier fallback proposal; decomposition itself should be credited as prior art. The code retains loss classes for compatibility, but the packaged live path loads weights, not a training dataset/optimizer loop. [Original training entry point](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition/blob/481f4ce703f8822b99f4037e9104ba1760e21ea3/chordnet_ismir_naive.py).

The original paper reports 1,217 songs from Isophonics/Billboard/MARL, five-fold 60/20/20 splits, 252-bin model features, pitch-shift augmentation −5…+6 semitones, multitask classification and an optional class-reweighting study. These are original research settings, **not training run by DeChord or reproduced here**. [Paper §§3–4](https://archives.ismir.net/ismir2019/paper/000078.pdf). The original code's flags/variants need a reproduction audit before copying a training command. No advertised approximate accuracy percentages are adopted as our benchmark.

The chosen dictionary also matters. Pinned `submission` contains 25 non-N chord templates before root transposition; the decoder expands templates and deduplicates component tuples. Do not trust approximate README vocabulary counts or assume its label set equals our 14-quality task. A larger `full` dictionary is not proof that every chord is learned reliably. [Dictionary](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/data/submission_chord_list.txt), [decoder](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/extractors/xhmm_ismir.py).

## UX/UI ideas to carry forward

| Product behavior | Relevance to our full mixed-song goal | Priority |
|---|---|---|
| Import a recording; visible queued/analyzing/completed/failed state | Keep expensive recognition separate from playback and make failures clear | First usable interface |
| Timeline proportional to seconds, current/upcoming chord, click-to-seek and A–B loop | Let a player anticipate and repeat changes; derive display position from the actual audio clock | First usable interface |
| Independent tempo/pitch controls; consistent transposed labels and exports | Slower practice without accidental pitch changes; keep original analysis distinct from the displayed arrangement | Follow the basic player |
| Edit a timed chord while preserving raw inference | Useful correction workflow and provenance; corrections are not automatically trusted training labels | Early follow-up |
| Voicing/capo/instrument diagrams | Translate harmony into a playable choice; a chosen guitar shape is not a detected instrument/bass transcription | Later, after timing and labels work |
| Lyrics, movable widgets, saved layouts, desktop packaging | Useful product polish, but they do not validate model quality | Defer until the practice loop is reliable |

Source anchors: [timeline](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/timeline/Timeline.tsx), [playback](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/playback/usePlayback.ts), [frontend types](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/types/music.ts), [guitar constraints](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/guitar/model/guitar.ts).

The useful engineering boundary is an inference adapter returning absolute `start/end/label/source` segments, independently of the UI. Our future student could implement that interface; F/E need not both execute in the player's deployed app. Keep model/preprocessing identity, raw versus edited/display labels, X versus N, optional confidence and actual supported components explicit. An optional bass field must remain unavailable when the selected recognizer does not estimate it.

DeChord defaults to full-song context; its progressive mode uses overlap/context and trims to absolute time. That is relevant to our crop-seam analysis, but it is a different inference recipe requiring a controlled comparison. Its batched path also suppresses short leading N segments and extends the following chord. Do not copy that heuristic into scoring or silently erase real silence. [Analysis orchestration](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/services/analysis_service.py). BPM alone is not a detected beat/bar grid. Static UI code and generated-tone smoke tests do not certify audible playback or recognition on full songs.

## Consequences for F/E and the proposed student

Our research axis remains **human annotation + frame teacher F + event teacher E → one student**, with supervised-only and ordinary-KD controls under a frozen student/data/budget contract. DeChord packages a recognizer/ensemble for a product; this reviewed path does not answer our selective frame/event supervision question. We should not claim novelty for a chord player, ensemble averaging or the seven-factor representation, nor claim our KD method is novel/beneficial before a focused literature and experiment comparison.

The current BTC flat vocabulary and TE-DS Root/Quality tokens do not provide Bass/9/11/13 supervision. They can support only the components actually encoded in their outputs. If a future student expands the vocabulary, unavailable teacher components need masks/unknown targets, not fabricated zero/absence labels. E's gold-prefix diagnostics are not deployable soft targets; align free-running event predictions to frames with explicit timing/eligibility before any KD. UI-parsed tones are also not soft distributions. Changing heads, vocabulary, decoder and KD simultaneously would confound the experiment.

Potential uses, in order:

1. Record product patterns and the output-interface boundary now; do not implement an app in this review.
2. Keep the already planned **B13 Billboard reliability/complementarity audit** as the immediate research task.
3. Park a **pinned lv-chordia external reference** and a **component-representation ablation** as separate future studies, not automatic teacher replacements or a third teacher.

The external model requires native CQT from audio. Billboard's supplied NNLS24 cannot reconstruct that input, and cloning DeChord does not provide the 1,217-song audio corpus. Its pretrained ensemble has a Billboard-containing training history: audit track/version/fold overlap before treating any Billboard score as unseen performance. Use identical raw references, vocab projections, timing and metric definitions for a later comparison; record pretrained-data advantage and ensemble cost. A qualitative demo is not a benchmark.

Project code is [MIT](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/LICENSE); preserve notices if reusing code and inspect dependency/model/sample licenses separately. No third-party source or assets are copied into our implementation by this review. Only review documentation/provenance is added; teacher/student code, dependencies, datasets and training notebooks remain unchanged.
