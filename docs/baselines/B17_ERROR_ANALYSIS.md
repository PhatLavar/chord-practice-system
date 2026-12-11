# B17 remaining errors: components and timing

[Tiếng Việt](B17_ERROR_ANALYSIS-VIE.md) · [Machine-readable analysis](../../reports/baselines/e-augmentation/b17-error-analysis.json) · [B17 result](E_EOS_REVIEW.md#verified-b17-result--8-december-2026)

Status, 8 December 2026: analysis of saved outputs only. No feature extraction, checkpoint forward, decoder/model change, training or new notebook.

## Protocol and denominators

The [read-only analysis tool](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/analyze_eos_errors.py) verifies the B17/B16 archive hashes against existing audits and aligns saved LAB predictions with original detailed references. Component errors form a disjoint, ordered duration partition **only on strictly supported reference chords**: predicted X, predicted N, wrong root, correct-root/wrong-triad, correct-root/triad-but-wrong-extension, or all components correct. Each earlier category takes precedence; quality errors behind wrong roots are not separately counted. Reference OOV/N/X are retained in separate duration buckets, never silently discarded from the complete analysis.

Supported-reference duration is **1,165.523 s GuitarSet / 1,449.469 s SWD**. These denominators differ from official raw-reference metric denominators: the component-exact percentages below are **not Tetrads scores** and must not replace them. Errors measured on aligned predicted timelines can result from incorrect boundaries as well as acoustic classification; this is not a causal decomposition.

| Configuration / corpus | Predicted X | Wrong root | Root right, triad wrong | Root/triad right, extension wrong | All components right |
|---|---:|---:|---:|---:|---:|
| Strict 0 / GuitarSet | 44.45% | 33.51% | 0.86% | 3.09% | 18.08% |
| Strict 0.5 / GuitarSet | 38.18% | 38.08% | 1.33% | 3.70% | 18.71% |
| Backoff 0 / GuitarSet | 7.63% | 57.53% | 2.91% | 8.21% | 23.72% |
| Backoff 1 / GuitarSet | 8.34% | 55.26% | 3.63% | 6.89% | 25.88% |
| Strict 0 / SWD | 9.05% | 57.57% | 9.26% | 3.69% | 20.43% |
| Strict 0.5 / SWD | 5.90% | 57.15% | 10.30% | 4.30% | 22.35% |
| Backoff 0 / SWD | 4.28% | 62.41% | 9.46% | 4.60% | 19.26% |
| Backoff 1 / SWD | 3.85% | 60.99% | 10.55% | 4.65% | 19.95% |

Predicted-N duration is zero for these configurations; rounding may prevent displayed rows summing to 100%. All twelve configurations, including the other screened alphas, remain in the JSON report. Backoff removes much of strict GuitarSet X behavior but does not convert all that time into correct chords. After EOS correction, wrong-root overlap remains the largest category on both corpora. This supports neither a root-only architectural fix nor the claim that extension learning is unimportant.

## Quality errors when root matches

For backoff alpha 1, quality is wrong on **28.89% GuitarSet / 43.24% SWD of the correctly rooted supported duration**. GuitarSet confusions include maj7→maj (23.12 s), maj→7 (22.57 s), maj6→maj (13.78 s), min7→min (8.96 s). SWD includes min→maj (70.12 s), 7→maj (52.42 s), min→7 (31.72 s). These are conditional duration totals, not per-quality normalized recalls or independent events. Quality remains a material weakness despite its smaller share in the ordered root-first partition.

Existing B16 common-prefix first-root results offer separate evidence: backoff is correct on only 36/70 known-first GuitarSet crops and 17/50 SWD crops, even before any predicted chord history. Thus autoregressive continuation errors alone cannot explain every recognition deficit. These are crop-level first-event probes, not interchangeable with duration-based root accuracy above.

## Boundary localization

Match **internal boundaries of full-song merged timelines**, excluding song endpoints, chronologically one-to-one within ±0.1/0.2/0.5 s. Reference boundaries use exact raw-label merging consistent with prior segmentation scoring, including X/gap transitions. Predicted boundaries ignore chord identity during matching. This maximizes matched count in one-dimensional ordered tolerance matching, not minimum total timing distance. No boundary label or onset is repaired. The following table uses **±0.2 seconds**:

| Configuration / corpus | Boundary precision | Boundary recall | Missed reference | Extra predicted |
|---|---:|---:|---:|---:|
| Strict 0 / GuitarSet | 35.11% | 11.69% | 597 | 146 |
| Strict 0.5 / GuitarSet | 35.00% | 13.46% | 585 | 169 |
| Backoff 0 / GuitarSet | 35.99% | 20.71% | 536 | 249 |
| Backoff 1 / GuitarSet | 36.55% | 24.11% | 513 | 283 |
| Strict 0 / SWD | 20.75% | 9.60% | 725 | 294 |
| Strict 0.5 / SWD | 21.38% | 10.85% | 715 | 320 |
| Backoff 0 / SWD | 19.56% | 9.98% | 722 | 329 |
| Backoff 1 / SWD | 20.31% | 11.60% | 709 | 365 |

There are 676 GuitarSet / 802 SWD internal reference boundaries. Backoff alpha 1 has 446/458 predicted internal boundaries; 36/49 lie exactly at crop seams. At ±0.5 s its recall reaches 31.80%/23.82%, still incomplete. More emitted events recover some boundaries but also add unmatched changes. This tolerance-based diagnostic differs from duration-weighted over/undersegmentation scores, and neither should be presented as an external benchmark score.

## Research decision

EOS correction is a useful auxiliary decoding control, not a sufficient teacher improvement strategy. The remaining evidence points jointly to classification/root-quality weakness and boundary localization, with no identified single causal source. Do not widen the penalty grid or assume a stop-aware loss alone will recover the missing accuracy.

The next bounded **design** should compare frozen training versus development root/quality predictions under correct prefixes, with explicit support/source strata, before choosing a new training objective or encoder. This separates poor fitting from generalization more directly than free-running totals. A later boundary-conditioned/oracle analysis must be labeled as such and cannot replace audio-to-chord evaluation. That next probe is not implemented or run here; no new Kaggle work is required for this analysis. All findings remain from one seed and reused development sets.

Reproduce with `python tools/analyze_eos_errors.py`, retaining the original B17/B16 ZIPs and their verified reports. Preserve the completed report before rerunning; Python assertions must be enabled. Representative mapping and one-to-one boundary assertions execute before the full analysis.

The [matched train/development probe design](E_COMPONENT_PROBE_PLAN.md) and support manifest are complete; model inference and notebook implementation remain pending.
