# Frozen E selector qualification before two-teacher student supervision

[Vietnamese](E_SELECTOR_QUALIFICATION-VIE.md). Date: 9 December 2026.

## Research scope and claim map

The project contribution remains **a student learning from frame teacher F, event teacher E and human annotations**, rather than inventing two state-of-the-art teachers. This first cheap study qualifies one possible role of E: selecting partial supervision from F. A positive result is not yet student improvement, conventional soft KD or direct transfer of E-only labels. A negative result concerns this agreement selector, not every way to use two teachers.

Skills applied: installed `aris:experiment-plan` for claim/evidence/control/run-order/stopping design, `aris:analyze-results` for aligned units and interpretation, and `lean-build` for implementation scope. The existing [direction review](../baselines/teacher-review/RESEARCH_DIRECTION_REVIEW.md) fixed the substantive design before implementation. Planning/tracker artifacts live together here to fit the project's documentation structure; machine outputs live in `reports/`, detailed masks in ignored `runs/`. This is not an external peer review or a novelty certification.

| Claim / concern | Minimum evidence | Scope |
|---|---|---|
| H1: E supplies temporal selection information beyond target mix and amount | More correctly retained component duration than quota-matched randomized F-target masks | This study |
| Anti-claim: agreement helps only by accepting less or preferring majority predicted chords | Match each recording × component × full F chord's accepted operational duration | This study |
| Student learns usefully from F/E plus annotation | Same-student human-only, F-only, E-only, ordinary F+E and selective F+E comparisons | Future training; not established here |

No further teacher architecture search, new corpus, teacher inference, GPU training or semantic MSA is part of this implementation. B20/B21 stay closed. Reference pair: B13 +Billboard BTC F and TE-DS/SPLIT E, both frozen. F/E raw prediction timelines infer their own boundaries; gold boundaries/history are not inference inputs.

## Fixed experiment

Use all **110 existing Billboard development representatives**, grouped by the frozen split's duplicate/work IDs. The pool is exposed development, not an independent test. Reuse original ZIPs and their prior audited hashes/checkpoint identities. G/S transfer analysis is optional future work, not silently folded into this primary screen.

| Policy | Component value supplied | Accepted time |
|---|---|---|
| `F_all` | F Root or Triad | Every defined F component |
| `real_E` | Same F component | F and E agree on that component |
| `matched_F_<seed>` | Same F component | Randomized blocks, exact real-E quota by recording/component/full F chord |

Root/Triad only. N supplies no Root/Triad value; X abstains. OOV references retain root where the existing conservative mapper permits it, but unknown triads are unscored. Accepted chord components on known N count as precision errors. No confidence threshold is introduced and no logits are fabricated from compact argmax exports. Agreement does not recover E-only corrections when F disagrees.

Generate masks from predictions first. Split F's defined-label intervals at the **absolute one-second grid**, group by its full chord symbol, shuffle blocks, take enough blocks to meet real E's operational duration in that stratum, and accept only the left prefix of the last block if necessary. Never split null blocks at reference or E timing boundaries. Quotas, unlike block timing, intentionally retain E's aggregate information. These are randomized F-target ablations, **not deployable E-free selectors or a compute-saving comparator**.

Use 31 mask seeds **20261119…20261149**; they are mask draws, not teacher/student training repeats. Per-stratum PCG64 uses the uint64 little-endian first eight SHA256 bytes of `seed:recording:component:F_symbol`; stable under traversal order changes. No best mask is chosen. Check full-symbol quotas within 1e-8 seconds, including zero/full acceptance and partial blocks. Keep original time coverage and unknown tails.

## Measures, uncertainty and stop rule

Primary component measure: **U = correctly accepted seconds / all eligible reference-component seconds**. Average Root/Triad differences equally against the mean matched-null U. This fixes the reference denominator; precision × reported coverage is not assumed valid. Also report scored precision, eligible coverage, operational accepted duration, N false positives, unscorable mass, supported non-major results, each quality, train-defined rare/unseen support, and variability across the 31 null draws.

Paired work-group bootstrap: 1,000 draws, seed **20261209**, keep Root/Triad together, use each group's real/mean-null correct seconds and eligible seconds. Recompute pooled duration ratios each draw. Report the percentile95% interval as descriptive uncertainty conditional on these exposed recordings/teachers. Neither frames, components nor masks are independent songs. A source-conditional interval does not certify new-song generalization.

The cost gate was fixed in the direction review and is copied unchanged into [the executable plan](../../configs/student/e-selector.json):

- Mean ΔU at least **+1 percentage point**.
- Lower descriptive95% bound strictly above0.
- Neither component loses more than0.5 point of U.
- Neither component precision falls more than1 point below its mean matched null.

Pass → justify a bounded student selection pilot; require ordinary F/E and E-only controls before a broader two-teacher-KD claim. Fail → do not claim E-specific agreement value or automatically tune masks; retain the negative mechanism result. Other direct E/KD objectives remain separate hypotheses, rather than being declared impossible. Missing scored support is inconclusive, never evidence of usefulness. No student training starts as a side effect of this command.

## Implementation and execution

- [Evaluation module](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/evaluation/selector.py): prediction-only masks, quota randomization, interval-integral scorer, paired bootstrap and gate.
- [Local runner](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/qualify_e_selector.py): read/verify pinned artifacts, analyze all recordings and write results; no model forward.
- [Known-answer tests](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tests/test_selector.py): fractional/full/empty quotas, full chord matching, deterministic reference-free masks, direct interval intersections, N/X/OOV, bootstrap pairing and unchanged gates.

```bash
python -m unittest discover -s tests -p test_selector.py
python tools/qualify_e_selector.py
```

No notebook, Kaggle Input upload or GPU is required. Existing source ZIPs must remain at the paths in the B13 audit config. New output/mask paths are required if a previous run exists; failures are preserved, not overwritten. Analysis cap:30 minutes, inspect rather than automatically extend/retry.

After checking out this completed study, reproduce into fresh ignored paths rather than overwriting the committed report:

```bash
python tools/qualify_e_selector.py --output runs/e-selector-recheck/reports --masks runs/e-selector-recheck/masks.npz
```

Outputs: `reports/student/e-selector-qualification/{plan,run,summary,bootstrap-inputs}.json`, `metrics.csv`, `quality_metrics.csv`, `per_recording.csv`, `quotas.csv`; detailed development masks at `runs/e-selector-qualification/masks.npz`. Masks are **evaluation artifacts, never student training targets**. A future pilot must generate predictions on train only, with annotation CE in every arm. `run.json` seals source/input/archive hashes, consumed ZIP members, exact teacher states, output hashes and runtime.

## Execution tracker

| Block | Purpose | Compute | Status before full analysis |
|---|---|---|---|
| Q0 | Lock existing hypotheses, controls and gates | Documentation | Complete |
| Q1 | Known-answer mask/scoring/bootstrap tests | Local CPU | Complete:10 tests pass |
| Q2 | All110 recordings ×2 components ×31 null draws | Local CPU; zero updates | Complete:90.23 seconds |
| Q3 | Interpret gates, non-major support and limits | Documentation | Complete; practical cost gate fails |
| S | Human/F/E/ordinary-FE/selective-FE student controls | Future separately frozen training protocol | Not implemented |

Returned findings will be appended below without changing the plan or the gate.

## Verified result — 9 December 2026

[Summary](../../reports/student/e-selector-qualification/summary.json), [verification](../../reports/student/e-selector-qualification/verification.json), [all-scope metrics](../../reports/student/e-selector-qualification/metrics.csv), [per-quality results](../../reports/student/e-selector-qualification/quality_metrics.csv). All110 recordings/110 frozen groups,31 mask draws and1,000 group-bootstrap draws complete in90.23 seconds on CPU, **zero model updates/forwards**.

| Component | Matched-null mean precision | Real-E precision | Matched-null mean U | Real-E U | ΔU points |
|---|---:|---:|---:|---:|---:|
| Root | 73.74% | 75.04% | 32.96% | 33.54% | **+0.581** |
| Triad | 84.40% | 84.90% | 65.38% | 65.77% | **+0.394** |

Mean ΔU **+0.488 percentage points**; descriptive group-bootstrap95% interval **[+0.276,+0.710] points**. Per-mask U sample standard deviations are0.054/0.047 points for Root/Triad. Both component and precision safeguards pass; the interval lower bound passes. **Only the prespecified ≥+1-point mean-gain gate fails**, so `screen_pass=false`.

This is a **small positive conditional selection signal, below the declared practical threshold**. It is not evidence that E contains no useful information. It also does not establish student improvement, causal necessity of event architecture, superiority to F-confidence filtering or performance on unseen songs. The interval conditions on exposed development and fixed teachers;31 masks are not31 trained systems.

The unfiltered F precision context is71.51/80.41% Root/Triad. Comparing agreement only to those values suggests gains of3.53/4.49 points; with accepted duration/full-F-chord composition controlled, the precision differences shrink to1.30/0.50 points. Thus a substantial part of the headline contrast is already reproduced by the quota-matched control. This is a controlled contrast, not an exact causal decomposition of the precision gain.

The matched operational mass is10,146.32 seconds for Root and16,955.40 seconds for Triad. Real-E eligible coverage is43.53/75.76%; selected scored/unknown/N mass remains separately reported. Do not multiply that coverage by precision to infer U. On supported **non-major** references (8,054.84 eligible seconds/component), ΔU is Root+0.155, Triad−0.144 points; the mean is near zero. On train-defined rare qualities (481.77 seconds/component), ΔU is−0.319/−0.006 points; real-E correctly accepts only0.311 seconds of rare Triad supervision. No unseen-quality eligible duration is present. These findings do not support rare-chord supervision or a broad non-major gain.

Verification checks all7,260 stored masks,7,040 per-symbol quota comparisons (real+null), source/archive/output hashes and exact frozen teacher identities. ALL tallies for real-E and unfiltered F reproduce the prior full-cohort audit. An independent half-open interval sweep checks all33 policies ×2 components on four fixed recordings (`0022`, `0055`, `0614`, `1286`):264 rows agree, and the serialized gate recomputes correctly. Ten new tests and20 related tests in total pass;38 notebooks parse and564 local links in updated docs validate. Other per-recording scores use the tested integral scorer; no student or independent-song evaluation is implied. A floating residual in final-block construction was caught during setup, fixed below quota tolerance and regression-tested; the failed setup receipt is preserved under ignored `runs/e-selector-qualification/failed-initial-report/`.

## Decision aligned with the project contribution

Keep F BTC and E TE-DS as **different frozen reference approaches**, not two newly certified optimal teachers. Do not reopen baseline optimization, move the+1 threshold, search masks or launch the conditional selective pilot as if the gate passed. Do not use these development masks for student training.

The user's clarification separates the broader contribution from this selector hypothesis: **ordinary two-teacher transfer remains a valid next experiment even when agreement selection misses its cost gate**. Proposed next step is a separately frozen, matched student pilot with human-only, human+F, human+E and human+F+E. Human annotation CE remains in every arm; auxiliary loss type/weight, preprocessing, initialization, source exposure and selection opportunities must match. Generate predictions from frozen teachers on **train only**, never these development outputs. Compact exports have hard labels, so an initial hard-transfer pilot must be named as such; soft KD needs newly exported, explicitly aligned distributions, especially for autoregressive E. No soft-logit equivalence is assumed.

Selective F+E and its matched-mask control stay deferred under this screen; revisiting them would require a new justified question, not changing this negative admission outcome. The four-arm pilot is **not implemented or run here**. It would test learning from both approaches plus real annotations directly, without requiring another teacher-improvement stage first.


Subsequent implementation: [S1](S1_INSTRUCTION.md) now provides the ordinary four-arm student code and [fresh-session notebook](../../notebooks/student/s01_hard_transfer.ipynb), with real train-only target/CPU smoke proof. The selector gate above stays failed and selective training deferred; the new pilot does not reuse these development masks. Full student CUDA results remain pending.
