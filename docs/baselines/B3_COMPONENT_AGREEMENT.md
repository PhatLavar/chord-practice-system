# B3: Frozen-pair component agreement

Protocol fixed on 4 December 2026 before inspecting component-agreement results. This is a development analysis of existing predictions, not a new teacher/student training run or a claim of untouched evaluation.

## Fixed pair and question

Use **selected BTC/F mixture B + selected TE-DS/E mixture B** from the verified b09 export, seed 20261119. Both select update 1,800 under their original rules. This pair shares the admitted training sources and base-budget condition; no 2B or source-only pair is searched for a favorable agreement result. The teachers use different architectures/selection criteria and are not yet qualified. Archive/checkpoint/state hashes and decisions are fixed in [component-agreement.json](../../configs/baselines/component-agreement.json).

Question: does accepting F/E agreement separately for gate, Root, Triad and Extension improve the precision/coverage tradeoff compared with accepting only whole-chord agreement? Measure actual complementary successes before deciding whether to generate student-training pseudo-labels.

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

GuitarSet comp/solo recording pairs and SWD two-performance composition pairs are counted together for support. These descriptive groups are not proof of statistical independence; historical progression and validation exposure remain. No threshold is fitted or final-test score claimed.

## Execution and exit condition

Implement one local evaluation entry point with focused synthetic tests for alignment, partial masks, N/X handling, weighted denominators and reference-independent selection. Verify all consumed ZIP artifacts against the already verified archive/export manifests. Output compact machine tables under reports/baselines/b3-agreement and detailed decisions under ignored runs, with source/config/pair hashes.

Stop after reporting whether component agreement adds measurable partial-label coverage, what precision it retains and where E contributes correct information that F lacks. Do not automatically train another teacher, select a new teacher pair, tune a confidence threshold, train on these validation predictions or launch student experiments. A later small student ablation is a separate decision after this evidence.
