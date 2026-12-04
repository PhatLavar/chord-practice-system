# B3: Frozen-pair component agreement

Protocol fixed on 4 December 2026 before inspecting component-agreement results. This is a development analysis of existing predictions, not a new teacher/student training run or a claim of untouched evaluation.

## Fixed pair and question

Use **selected BTC/F mixture B + selected TE-DS/E mixture B** from the verified b09 export, seed 20261119. Both select update 1,800 under their original rules. This pair shares the admitted training sources and base-budget condition; no 2B or source-only pair is searched for a favorable agreement result. The teachers use different architectures/selection criteria and are not yet qualified. Archive/checkpoint/state hashes and decisions are fixed in [component-agreement.json](../../configs/baselines/component-agreement.json).

Question: does accepting F/E agreement separately for gate, Root, Triad and Extension improve the precision/coverage tradeoff compared with accepting only whole-chord agreement? Measure actual complementary successes before deciding whether to generate student-training pseudo-labels.

The protocol/pair was committed at **ac53658** before this agreement analysis. The existing checkpoint/validation results were already known; this is bookkeeping for a development analysis, not prospective untouched-test evidence.

The alternative of favoring a historically stronger teacher during disagreement remains a parked hypothesis. This analysis does not implement routing, weighting, a new confidence threshold or a learned gate.

## Operational decisions before reference scoring

Read the two saved full-validation LAB timelines for all 60 GuitarSet and ten SWD recordings. Merge identical holds and align their predicted intervals continuously. The union of **predicted** boundaries defines decision intervals. Neither true labels nor true boundaries are supplied to this decision function. Reference boundaries may split intervals later only to calculate duration-weighted correctness.

Decompose each teacher's existing hard complete-chord decision through the project's fixed vocabulary; do not change decoding to component-marginal argmax. Gate is chord/N; Root has 12 classes; Triad and Extension use existing COMPONENTS. Complete chord remains the 169 supported IDs including N. Bass/ninth/eleventh/thirteenth are not added.

Compare four fixed operating points:

| Policy | Accepted component |
|---|---|
| F_only | Any defined component in F's prediction |
| E_only | Any defined component in E's prediction |
| whole_agreement | Defined F components only when the supported complete F/E labels match |
| component_agreement | Each defined component only when its F/E labels match |

Two X predictions never count as accepted agreement. N/N accepts gate and complete N only, not Root/Triad/Extension. Any component agreement on a chord requires both teachers to emit a chord with that component defined. No forced chord is reconstructed from partially accepted components. Consequently, complete-chord acceptance must be identical for whole/component agreement; potential extra coverage concerns **partial supervision** only.

No comparable calibrated per-component confidence is available from the saved hard E token outputs. These four points are not a confidence sweep or calibrated precision–coverage curve. Agreement alone does not establish correctness, especially for frequent default labels such as extension none.

## Reference masks, support and denominators

Reuse the conservative raw-reference mapper: X/gaps are unscorable; N has known gate/complete and absent chord components; unsupported pitch sets retain annotated Root/gate only, masking Triad/Extension/complete. Do not invent a seventh or a triad reduction for unsupported reference labels. Bass remains outside the evaluated decomposition.

For every policy/component, report:

- Precision: correct selected seconds divided by selected seconds with known component truth, **plus selected chord-component labels on known N as errors**.
- Eligible coverage: selected seconds on valid reference components divided by all eligible component seconds.
- Correct coverage: correct selected seconds divided by eligible seconds.
- Audio coverage: selected seconds divided by all audio, plus selected-unscorable seconds and known-N errors separately.
- Recording/pair-group support. Undefined precision/coverage remains null, never perfect or zero by default.

On eligible reference components, count both-correct, F-only-correct, E-only-correct and both-wrong duration. Their sum must recover the eligible duration. Separately report known-label disagreement and both-known agreement. An oracle union of correct components is a diagnostic ceiling requiring ground truth, not a usable selection policy.

Produce per-corpus and per-reference-quality tables. Reference quality is a reporting group, never an input to selection. Rarity is fixed from **each corpus's training annotations**: positive quality duration below 1% of supported-chord duration is rare; zero training duration is unseen and kept separate. N/X/OOV are outside that denominator. This is a new descriptive rule for this analysis, not the old Billboard event-rarity definition or historical rare macro event recall. Small validation support cannot certify reliable pseudo-labels.

Unseen means absent from that corpus's training references; the mixed teachers may have seen it in the other source. Support durations include explicit X gaps in the canonical timeline; event counts refer to supplied annotation rows, so a generated gap can have duration without an annotation event.

GuitarSet comp/solo recording pairs and SWD two-performance composition pairs are counted together for support. These descriptive groups are not proof of statistical independence; historical progression and validation exposure remain. No threshold is fitted or final-test score claimed.

## Execution and exit condition

Implement one local evaluation entry point with focused synthetic tests for alignment, partial masks, N/X handling, weighted denominators and reference-independent selection. Verify all consumed ZIP artifacts against the already verified archive/export manifests. Output compact machine tables under reports/baselines/b3-agreement and detailed decisions under ignored runs, with source/config/pair hashes.

Stop after reporting whether component agreement adds measurable partial-label coverage, what precision it retains and where E contributes correct information that F lacks. Do not automatically train another teacher, select a new teacher pair, tune a confidence threshold, train on these validation predictions or launch student experiments. A later small student ablation is a separate decision after this evidence.

## Verified development results

Analysis covers all 70 fixed validation recordings. The archive, selected pair, consumed metadata/LAB hashes and reference pools match the frozen plan. Six focused tests and the full **149-test suite** pass. A second scorer independently intersects 3,253 prediction-derived decision intervals with references and reproduces all **800 policy/component/quality metric rows**, including reference masks, missing truths and known-N errors. It verifies that no gold-only boundary or reference column entered the operational decisions.

Precision below is over selected seconds whose component truth is known, with known-N false positives counted as errors. Coverage is over eligible reference-component duration. Unsupported reference Triad/Extension/complete and X remain explicitly unscorable; they are not silently counted correct. [All policies](../../reports/baselines/b3-agreement/metrics.csv), [quality tables](../../reports/baselines/b3-agreement/quality_metrics.csv) and [support](../../reports/baselines/b3-agreement/quality_support.csv) retain those denominators.

| Corpus | Component | Whole-chord agreement: precision / coverage | Component agreement: precision / coverage |
|---|---|---:|---:|
| GuitarSet | Root | 84.53% / 9.44% | 79.87% / 10.24% |
| GuitarSet | Triad type | 97.06% / 12.65% | 93.32% / 21.82% |
| GuitarSet | Extension category | 90.58% / 12.65% | 81.75% / 29.60% |
| SWD | Root | 70.61% / 20.25% | 69.03% / 37.43% |
| SWD | Triad type | 78.31% / 20.73% | 75.07% / 52.40% |
| SWD | Extension category | 75.41% / 20.73% | 74.60% / 74.55% |

Component agreement recovers extra partial supervision at a precision cost. The strongest measured tradeoff is not uniform across components: GuitarSet Triad gains 9.17 coverage points while losing 3.74 precision points; SWD Root gains 17.18 coverage points while losing 1.58 precision points. These are fixed operating points, not calibrated thresholds or evidence that a student benefits.

**Complete-chord acceptance is unchanged**, as required: both agreement policies yield precision/coverage 83.88/12.65% on GuitarSet and 62.32/20.73% on SWD, under the conservative complete-reference mask. They do not create extra full chord labels. These numbers are not the previous raw-reference Tetrads/WCSR: Triad here is the root-independent type, Extension is a category, and complete accuracy ignores bass and masks unsupported pitch sets.

### Compare to individual teachers and simple default predictions

F-only component coverage is 100% on the eligible pools. Its Root/Triad/Extension precision is 43.05/71.15/63.92% on GuitarSet and 63.36/72.12/74.74% on SWD. E-only coverage is 23.30% for GuitarSet Root and 29.78% for Triad/Extension, versus roughly 94.7–94.9% on SWD. E's higher selective precision on some GuitarSet components does not prove superiority on the same inputs: its covered subset is much smaller. Complementarity is evaluated on the common full eligible pool instead.

E emits X over **76.70% of GuitarSet audio** and 5.63% of SWD audio. No input crop was omitted. This abstention explains much of its limited GuitarSet label coverage; its cause is not isolated here. The output mask is not a calibrated correctness probability.

Extension agreement is strongly dominated by `none`: **100% of accepted Extension duration on GuitarSet**, and **98.50% on SWD**. On SWD, F-only Extension has both higher precision (74.74%) and coverage (100%) than component agreement (74.60%/74.55%) on the same eligible scope. Thus that filtering policy adds no measured precision–coverage benefit over F-only for this component. Ground-truth gate precision is 100% on known labels, but neither validation pool contains N references; this cannot certify no-chord/silence detection.

The selected Triad/Extension agreements also include 54.70/75.15 seconds of unscorable GuitarSet references and 69.24/101.60 seconds on SWD. All-audio coverage, selected-scorable fractions and unknown durations are retained. Precision on the scoreable subset is not established reliability on those unscorable regions.

### Rare qualities and complementary errors

GuitarSet rare-in-source qualities are sus4/min6/minmaj7, totaling 33.98 validation seconds. Component Root agreement is correct on only **0.09288 seconds**, with 0.27% eligible coverage; its nominal 100% precision is not a reliable class result. Rare complete-chord accepted correctness is zero. Rare Extension agreement is wrong on every scored selection.

SWD rare-in-source qualities are dim/aug/sus4/maj6/min7/maj7; those present in validation total 21.08 seconds. Root precision/coverage is 26.30/23.45%; Extension is 66.75/72.40%, but full-chord correct acceptance remains zero. That Extension result must be read alongside the `none` dominance, not as demonstrated rare-extension recognition. The current teachers do not qualify a rare-chord pseudo-label policy.

| Corpus | Component | E-correct/F-wrong share of eligible duration |
|---|---|---:|
| GuitarSet | Root / Triad type / Extension | 2.06% / 3.15% / 0.11% |
| SWD | Root / Triad type / Extension | 6.63% / 10.79% / 4.52% |

These subsets establish some complementary hard-label successes, but identifying them in unlabeled audio is unproven. The [four-cell table](../../reports/baselines/b3-agreement/complementarity.csv) includes both-correct and both-wrong durations, abstentions and an oracle selector union. The oracle uses ground truth, cannot be deployed, and is not an upper bound on a trained student.

## Reproduction and decision

```powershell
.venv/Scripts/python.exe -m acr.evaluation.agreement --output runs/b3-agreement-reproduction --decisions runs/b3-agreement-reproduction-decisions.csv
.venv/Scripts/python.exe tools/verify_agreement.py --report runs/b3-agreement-reproduction --decisions runs/b3-agreement-reproduction-decisions.csv
```

Use fresh paths. [Summary/provenance](../../reports/baselines/b3-agreement/summary.json), [sealed artifacts](../../reports/baselines/b3-agreement/run.json) and [independent verification/output distributions](../../reports/baselines/b3-agreement/verification.json) are versioned. Detailed decisions stay under ignored runs/b3-agreement and contain no reference labels; they nevertheless belong to exposed validation recordings and must not enter student training.

Decision: the partial-coverage part of the hypothesis has measured support for some common-label components, with explicit precision loss. Rare-quality reliability and a student gain are unproven; Extension agreement often repeats a default and can be dominated by a single teacher. Preserve these negative findings and the frozen pair. No routing/weighting change, threshold selection, new teacher, pseudo-label training dataset, student run or extra GPU experiment is introduced by this analysis. Any next experiment must justify the reliable component/class subset and keep a comparable single-teacher control.

Follow-up: [frozen mixed-source E diagnosis](TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md) investigates its excessive GuitarSet X output before student work. It finds incorrect first-Root decisions and premature EOS even with gold history; it does not change this agreement analysis or reselect its teachers.
