# Frozen teacher E: matched train/development root-quality probe plan

[Tiếng Việt](E_COMPONENT_PROBE_PLAN-VIE.md) · [Selection manifest](../../reports/baselines/e-augmentation/component-probe-plan.json) · [Remaining B17 errors](B17_ERROR_ANALYSIS.md)

Status, 8 December 2026: **implemented with local smoke checks; full matched Kaggle probe pending**. The manifest contains addresses of selected existing events, not model results or new supervision.

## Question and frozen scope

On the same root/quality/sequence-position support, does a frozen E checkpoint classify known chords well on training audio but poorly on held-out development audio, or is it already weak on its own training examples? This is a fitting/generalization diagnostic, not causal proof of an encoder defect. Use both original B16 selected checkpoints and strict prefixes with EOS penalty zero; no checkpoint reselection, gradient update or new data. B16 reproduces B15 states, so it does not provide a second seed.

Reuse the original common strict rosters (392/260 train crops, 98/64 eligible development crops) and detailed references. Inspect known strict-supported events only for root/quality scoring; keep X/N and unsupported/absent classes in a separate support ledger. Both checkpoints receive the same audio, token prefixes and selected event positions. Backoff's native prefixes can differ earlier in a sequence; record preceding-X/first-vs-later strata and interpret shared-strict-prefix training scores as a controlled conditional probe, not the native training objective.

## Selection fixed before inference

The [read-only planner](../../tools/plan_teacher_component_probe.py) verifies the original B16 archive against its audit, reconstructs common strict targets and addresses each known event by recording/crop/event index. Match **corpus × quality × root pitch class × first/later event**. In each cell select at most two events per partition, with at most one event per recording within that cell, ordered by SHA-256 of seed 20261119 and event identity. Take the same smaller count in train/development. Cells without support on either side are listed, not filled, relabeled or resampled. No prediction or correctness enters selection.

| Corpus | Matched cells | Train/dev events each | Train/dev crops | Train/dev recordings |
|---|---:|---:|---:|---:|
| GuitarSet | 66 | 132 | 105 / 71 | 94 / 47 |
| SWD | 69 | 111 | 90 / 50 | 34 / 10 |

Thus 486 selected events across partitions, evaluated by both checkpoints. Feature extraction must deduplicate the 316 distinct corpus/partition crop addresses; this is bounded sampling, not necessarily a cheap few-second job. Multiple cells can reuse recordings/crops and comp/solo or SWD performances can share musical material. Counts are not independent songs or statistical replicates. First/later selected events per partition are 36/96 GuitarSet and 26/85 SWD.

Matched per-quality event support **per partition**:

| Corpus | maj | min | 7 | min7 | maj7 | maj6 | hdim7 | dim7 | aug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GuitarSet | 42 | 26 | 10 | 22 | 20 | 2 | 10 | 0 | 0 |
| SWD | 30 | 31 | 29 | 5 | 0 | 0 | 7 | 6 | 3 |

All other qualities have zero matched cells. In the complete strict-common target pool, GuitarSet dim7 has 0 train/2 development events, and min6 2/12; SWD dim7 has 107/17. Therefore missing within-corpus support is not missing joint-training support. Exact matching leaves no GuitarSet min6 cell; the probe cannot diagnose its learning. Rare-class support and cross-corpus availability must remain visible, not pooled into a claim of universal rare-chord failure.

## Measurements and controls for future implementation

Restore/check the two original B16 ZIPs, selected checkpoint hashes and pinned audio/source/frontend recipe. Rebuild only manifest crop features, once per crop, retaining raw source/feature hashes. Run eval/no-grad without optimizer and check state before/after. Prefix token hashes in the manifest must match reconstructed tokens. Never pass the future target token to its prediction input.

For event index j, root is predicted from logits at position **1 + 3j**, with gold time/history available; quality from **2 + 3j**, also receiving the **gold current root**. Report root top-1 including special-root mistakes, quality top-1, triad/extension implied by the quality token, unmasked target CE, and confusion tables. Record correct-root AND correct-quality-under-gold-root only as a joint conditional indicator: it is not actual free-running complete-chord accuracy when a wrong predicted root would change the quality input. These remain E's root/quality tokens, not new component heads.

Report train/development separately by model, corpus, quality, root and first/later stratum. Include matched-cell means and per-quality macros with explicit denominators, raw event counts and recording support. Do not substitute duration weights or mix them with B17's timeline error buckets. Add preceding-X and prefix-length summaries to expose remaining context differences. No general significance test assumes selected events are independent.

A control must verify first-event root decisions against saved development predictions where available; model initial time/root prefixes coincide before feedback. Later gold-prefix decisions are not expected to equal free-running predictions. This study does not rerun boundary search, pick alpha or replace raw-reference recognition metrics.

## How the result will guide the next decision

- Strong training classification with a sizable matched development drop supports a generalization/data/domain concern, subject to prefix-context confounds and tiny rare support. Consider representation/pretraining/augmentation or exposure changes only after inspecting per-source/quality evidence.
- Weak training AND development under correct prefixes supports investigating fitting/optimization/representation before blaming autoregressive decoding alone. It does not prove a software bug or mandate a Transformer replacement.
- Strong conditional classification on both partitions with weak free-running recognition makes temporal localization/predicted-history effects more prominent. It still does not isolate exact boundary causality without a separate intervention.
- Mixed patterns require a corpus/quality-specific account rather than a single pooled recommendation. No universal percentage threshold will be invented after seeing outcomes.

This is the final planned diagnostic before choosing a concrete improvement experiment; if the evidence remains ambiguous, retain that uncertainty and propose the smallest discriminating control instead of extending diagnostics indefinitely. The original design preceded implementation; use B18 instructions below. A later notebook must work in a fresh session by restoring verified ZIP inputs and rebuilding selected features; it must not require retained B16 working files or retrain models just for this probe.

Reproduce support/selection only with `python tools/plan_teacher_component_probe.py`; preserve the completed manifest before rerunning and enable assertions. Corpus rosters, paired target reconstruction and event-address uniqueness are checked. No recognition result is generated.

## Implemented B18 — 8 December 2026

Use [B18](../../notebooks/baselines/b18_matched_component_probe.ipynb) in a fresh Kaggle session with Internet and GPU T4 recommended for inference. Add the same two original B16 ZIPs used for B17 as Input, retaining archive bytes (the `.zip.bin` copies are supported). You can attach the existing private input dataset again; no B17 result ZIP or previous session files are needed. Import the updated B18 notebook rather than reusing B17 cells: pulling Git updates package files but does not replace saved notebook cells.

Run cells in order. Setup installs dependencies, downloads pinned original audio/NNLS/author source, verifies B16 input hashes and restores both selected checkpoints. The runner checks every manifest event's strict token hash, source partition and position, reconstructs only the **316 distinct selected crop addresses** and reuses each feature array between both models. The paired extractor also computes/discards CQT while retaining chroma; this costs preparation time but does not train anything. There is no optimizer, EOS penalty, checkpoint selection or model update. Model-state hashes before/after must match; first-root development replay checks are included when applicable, with any deviations explicitly counted rather than hidden.

Output includes per-event root and gold-root-conditioned quality predictions/CE, triad/extension and joint conditional indicators, full selection, input/feature hashes and recording/crop support. Summaries include corpus/partition totals, per-quality/root/first-later/cell and previous-X strata, macro-quality and matched-cell means, prefix lengths and special-root mistakes. These conditional metrics do not replace audio-to-chord recognition or isolate acoustic classification from all history/context effects.

Download **one** `b18-matched-component-probe.zip` into local `runs/imports/`. It contains `summary.json`, `selection.json` and a hash manifest, with no new weights. Keep the original checkpoint ZIP inputs; after the download the session may end. Existing outputs/ZIPs are protected; partial feature preparation or inference has no resume support, so preserve failures and use a fresh output path for a deliberate retry.

Local validation includes a scripted test proving root prefixes stop before the target root and quality prefixes include the true root rather than the wrong predicted root; no target/future token leaks. Eight real selected-model event probes cover strict/backoff × GuitarSet/SWD × train/development on sealed smoke features, with finite logits and unchanged states. These are execution checks, not the complete manifest or performance results. Full feature reconstruction and the 486-event matched study remain pending Kaggle. [Setup proof](../../reports/baselines/e-augmentation/component-probe-setup.json) records the local scope.
