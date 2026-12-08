# Literature comparison: what the current teacher results establish

Reviewed 4 December 2026; final E result verified 5 December 2026 for the supervisor presentation. Read with the [teacher implementation report](TEACHER_F_E_REPORT.md), its [Vietnamese version](TEACHER_F_E_REPORT-VIE.md), and the [verified final E result](../TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026). Both checkpoint criteria select the same state at update 1,800: GuitarSet/SWD Tetrads 8.33%/16.46%, with zero gain. The presentation snapshot now includes the last planned teacher experiment; literature-relative limitations remain unchanged.

## Paper dataset/access verification — 8 December 2026

The [English corpus-access review](PAPER_DATA_ACCESS_REVIEW.md) and [Vietnamese](PAPER_DATA_ACCESS_REVIEW-VIE.md) verify BTC §4.1 directly: 221 Isophonics + 65 Robbie Williams + 185 USPOP2002 songs; separately acquired audio and manual timing adjustment. TE-DS §3.1 says it uses the same 471-song dataset, not Billboard. Public annotation sources are not an audio/CQT release, and pretrained weights do not remove target-input requirements. The BTC large-vocabulary Tetrads 65.5±0.9% row is also present in its original Table 1; matching that number does not make our development protocol comparable.

## Reference results and comparability

| Primary source and exact location | Reported setting/result | Relationship to this project |
|---|---|---|
| [Kim and Park, ICASSP 2026, §3.1 and Table 2](https://arxiv.org/html/2604.24386v1) | 471 pop songs, five-fold evaluation. Tetrads: BTC 65.5%, TE-DS 72.0%, pTE-DS 73.2%. pTE-DS adds encoder pretraining. | Main frame/event methodological reference. Our GuitarSet/SWD development protocols differ; pTE-DS is not implemented here. |
| [Byambatsogt et al., Sensors 2020, §3.3.2 and §5.1/Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC7663498/) | GuitarSet performed labels, five players train/one test. CNN CQT Tetrads 63.1%; CQT + derivatives 63.4%. Labels discard added/omitted notes and use a reduced 98-class mapping, including maj6→maj and dim→dim7. | Same dataset name and WCSR family, but not the same task, split or label contract. These are relevant reference scores, not matched controls. |
| [Ishikawa and Nakashika, IEICE 2025, §6.1–6.3](https://globals.ieice.org/en_transactions/information/10.1587/transinf.2025EDP7029/_f) | SWD 48 recordings, six-subset cross-validation, train/validation/test 4:1:1, compositions grouped. Uses 25 major/minor/N categories, the majmin annotation column and frame accuracy. | Same corpus, different target and metric. Its accuracy cannot be ranked against our detailed-reference Tetrads. Do not copy a percentage without the task definition. |

The BTC 65.5% entry above is the row reported by the event paper; the 8 December review also verifies the original BTC large-vocabulary Table 1 value, 65.5±0.9%. Original BTC architecture/provenance is established separately by the [ISMIR 2019 author repository](https://github.com/jayg996/BTC-ISMIR19) and [our pinned source record](../../../src/acr/vendor/btc/UPSTREAM.md).

Published percentages are numerically higher than our current detailed-reference GuitarSet results. We should state that gap openly. The differences below prevent attributing its size to architecture quality alone; they do not demonstrate that our task is universally harder, explain away weak performance, or imply our implementation matches the papers' accuracy.

## Protocol differences that must accompany a score

| Dimension | Current project | Consequence for interpretation |
|---|---|---|
| Data domain | Acoustic guitar and classical voice/piano; the event reference uses pop recordings | No common test distribution across these studies |
| Train/test roles | GuitarSet four train players and player-05 development validation; SWD 19/5 composition development split | Different training support, grouping and validation exposure; not the cited fold averages |
| Label semantics | Conservative exact pitch-set targets; raw detailed references for scoring; X and OOV explicit | The Sensors paper's simplified labels and the IEICE paper's 25 classes answer different questions |
| Features | Author-family native CQT recipes; F/E have different hops/normalization | Not a common-input architecture-only comparison |
| Initialization/augmentation | Fresh weights; no augmentation in B2; no E encoder pretraining | Do not label this pTE-DS or assume the published augmentation/pretraining was reproduced |
| Optimization | Fixed updates and joint-development selection in B2 | Differs from epoch/fold/early-stopping recipes |
| Evaluation | Duration-weighted raw-reference Tetrads, per-source results; E free-running | Frame accuracy, CE, oracle-event accuracy and Tetrads are not interchangeable |

Avoid a cross-paper table headed "our improvement" with differences such as project minus 72.0%. A numerical subtraction is possible, but it is not an estimate of method improvement under these unmatched conditions. A defensible direct comparison would require common audio/annotation mapping, split, metric implementation and selection policy, plus declared differences in compute/pretraining. Reproducing those benchmarks is outside this last bounded teacher run.

## Directly comparable evidence already available

The main direct comparisons are **inside our fixed protocol**, not against a different paper's test set:

- B2 same-family source controls versus source mixture at B, scored on the same held-out corpus and reference scope. F's selected mixture changes GuitarSet/SWD Tetrads by +1.24/-0.04 points. E changes them by -1.90/-0.80. These are one-seed development results, not statistically established improvements.
- Mixture B versus 2B is an added-exposure/compute comparison. The larger F execution does not reproduce the exact B numerical prefix; do not call it exact continuation. [Complete outcomes and audit](../B2_MIXTURE_INSTRUCTION.md#verified-gpu-results)
- Whole-chord versus component agreement uses the same frozen teacher pair and reference pools. GuitarSet Triad precision/coverage changes 97.06%/12.65%→93.32%/21.82%. This supports a partial-coverage tradeoff, not better overall chord recognition or a student gain. [B3 findings](../B3_COMPONENT_AGREEMENT.md)
- The final E selection experiment compares two criteria over exactly the same weights/observation grid and selects the same endpoint, with no gain. This rules out a benefit from that selection change among the 18 observed states, not every possible checkpoint or event architecture. Its development metric is optimized by construction; independent generalization remains untested. [Prespecified interpretation](../TE_DS_SELECTION_INSTRUCTION.md#interpretation-fixed-before-results)

These comparisons provide an appropriate basis for a specialized research project: implementing literature methods, defining compatible data/label contracts, testing a focused hypothesis with controls, and reporting failures honestly. New architectures or a score above every cited paper are not prerequisites for an informative study. They are also not achievements we can claim from the current evidence.

## What is supported, and what is not

| Presentation claim | Status |
|---|---|
| Implemented and exercised both a frame Transformer and an event encoder–decoder based on author code | Supported by source pins, fitting gates, actual training artifacts and checkpoint replay |
| Built common raw-reference evaluation and source-specific/mixed-source controls | Supported; different front ends remain explicit |
| Component agreement recovers additional partial-label coverage for some common components | Supported on reused development data, with measured precision loss |
| Event-model X/initial-Root/continuation failures have been localized with frozen-checkpoint diagnostics | Supported; the ultimate cause and effective training remedy are not isolated |
| Current E matches the cited TE-DS recognition performance | Not established; the observed results are weak and protocols differ |
| Current teachers reliably recognize rare chords or provide calibrated supervision | Not established; rare complete accepted correctness is zero in the frozen agreement analysis |
| The method outperforms published systems or student KD improves generalization | Not established; no matched external benchmark or student experiment has run |

For the presentation, use separate panels: **published reference results**, **our controlled results**, and **hypothesis/remaining work**. This allows an honest statement of both strengths and deficits without presenting the project as a benchmark competition or treating protocol differences as proof of success.

## Later frozen-E evidence — 7 December 2026

The [b13 diagnostic](../BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-e-diagnosis-and-paper-alignment--7-december-2026) reproduces initial-root/X and premature-continuation failures on the later shared-chroma/additional-Billboard recipe, including train/gold-prefix probes. It also quantifies conservative target versus base-quality differences. This strengthens localization of the current fitted system's failures; it does not show that the published TE-DS architecture fails, that missing pretraining explains the gap to unpretrained TE-DS, or that any proposed recipe change is already effective.


## Current application and evidence addendum — 8 December 2026

The user has confirmed full mixed-instrument song audio → timestamped chords for accompaniment. The [updated teacher report](TEACHER_F_E_REPORT.md#current-decision-for-song-to-chord-accompaniment--8-december-2026) consolidates B11–B19 and preserves the earlier CQT snapshot. In the historical tables above, “current project” describes that B2-era protocol, not every later chroma/backoff experiment. No external paper result is newly reproduced or reverified by this documentation update.

For the song-domain question, matched B13 Billboard development Tetrads is F 42.34→49.80% and E 17.94→25.13% with the added-source recipe. The supplied official chroma is not proof of a validated raw-audio Billboard pipeline, published five-fold reproduction or generalization across all mixed-song genres. B13 checkpoints were selected on G/S; Billboard development has since been inspected. B19's GuitarSet gain/SWD regression remains a failed joint screen and does not measure Billboard. Keep published-reference tables, these internal controlled results, and future full-song validation as separate evidence. The existing warning against attributing all score differences to architecture remains in force.
