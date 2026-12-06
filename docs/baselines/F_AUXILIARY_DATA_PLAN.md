# Proposed auxiliary chord data for teacher F

[Tiếng Việt](F_AUXILIARY_DATA_PLAN-VIE.md)

**Status: documentation only; deferred by the user on 2026-12-06. The [b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb) result is verified on 2026-12-07; see the status update below. No auxiliary dataset admission/download, code, configuration, notebook or training is to be started now.**

## Question and proposed controls

After the [B4 CQT/chroma comparison](FRONTEND_COMPARISON_INSTRUCTION.md), investigate whether extra chord-labelled audio improves F beyond GuitarSet/SWD. Keep one declared frontend, architecture and training recipe within this later comparison. This concerns F only; it does not extend E or student training.

| Proposed arm | Training sources | Purpose |
|---|---|---|
| Control | GuitarSet + SWD | Fresh baseline under the same recipe |
| +SECD | Control sources + SECD | Measure string-mixture data contribution |
| +Isolated guitar | Control sources + isolated-guitar-chords | Measure isolated guitar data contribution |
| +Both | Control sources + both auxiliary sources | Measure their combined contribution |

These are proposed arms, not scheduled runs. Historical scores are context rather than substitutes for the fresh control. Feature selection and data addition are separate questions; do not change both and attribute all differences to extra data.

## Candidate sources and supervision limits

- [SECD](https://huggingface.co/datasets/ageroul/SECD): approximately two-second mixtures created by superposing recorded string notes, with root, quality and inversion metadata. These are not live ensemble performances or natural chord progressions. Check vocabulary mapping and audible support. Any auxiliary evaluation split must consider constituent source-note reuse; the Hub's single `train` pool is not a prescribed evaluation protocol.
- [Isolated guitar](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords): chord labels per clip; the card describes one player/one guitar and leading silence. The clip's chord label does not establish labels for silence, strumming gaps or decaying tails. Do not automatically map its `Noise` class to project `N`. Check recording/session grouping and duplication; this source alone cannot establish unseen-player generalization.
- F could benefit from clip-labelled audio, but labels must not simply be copied to every frame. Later choose and document justified frame masks or a clip-level auxiliary objective. An added objective/masking policy is part of the intervention.
- Keep main evaluation on the same real GuitarSet/SWD development recordings, with separate per-corpus scores. Auxiliary clip accuracy cannot independently establish timeline/segmentation quality. Neither candidate has been admitted to the project.

## Decisions reserved for later

Read b11 results before choosing the frontend. Then audit small samples, provenance, annotation semantics, vocabulary coverage, timing/silence handling and overlap. Prespecify source sampling, loss/masks, paired seeds/initialization, normalization, optimizer updates, checkpoint selection and primary metrics. Large clip pools must not silently dominate real recordings.

Control compute and exposure: fixed-budget replacement of core examples is a source-replacement study. Increasing updates to add examples changes compute too, requiring a suitable core-data replay control before attributing gains solely to diversity. Report Root/MajMin/Triads/Tetrads per corpus, per-quality support, X/N behavior and runtime. Overall recognition is primary; rare-quality gains must not conceal general degradation. Confirm promising findings with paired seed repeats before promotion.

## Current next action

**The b11 result review is complete; this auxiliary-data proposal awaits a later decision.** There is no executed auxiliary-data result or finalized sampling/budget choice. The frozen teacher report and existing b11 protocol remain unchanged while waiting.


## Status update — 7 December 2026

The [b11 result is now verified](FRONTEND_COMPARISON_INSTRUCTION.md#verified-gpu-result--7-december-2026): chroma improves overall recognition in this one-seed mixture screen, while E/rare-quality and segmentation limitations remain. The earlier waiting step is complete. This auxiliary-data study **remains deferred and documentation only**; no implementation, dataset admission or training follows automatically. Consider paired seed confirmation before reopening the data-addition design.
