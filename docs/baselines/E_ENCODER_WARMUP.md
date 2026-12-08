# B20 — Three-corpus E encoder warmup

[Vietnamese](E_ENCODER_WARMUP-VIE.md) · [Notebook](../../notebooks/baselines/b20_e_encoder_warmup.ipynb) · [Fixed plan](../../configs/baselines/e-encoder-warmup.json) · [Implementation](../../src/acr/experiments/baselines/encoder_warmup.py)

Status, 8 December 2026: protocol and runnable setup prepared; full GPU results pending. This is one bounded E investigation before student supervision, as requested. F stays frozen.

## Why this experiment

B14–B19 did not establish a joint improvement that fixes E. Frozen augmentation hurt the paired G/S recipe; target backoff and EOS changes traded recognition against other failures; B18 found weak Root/Quality predictions even with correct history on training data. B19 source-normalized loss improved GuitarSet but regressed SWD and failed its joint screen. These are development findings, not evidence that event recognition generally fails.

Most post-B13 interventions used GuitarSet/SWD only. B13 did include Billboard, but its E still had weak recognition and boundary coverage. The [frozen Billboard audit](BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-b13-teacher-reliability-audit--completed-8-december-2026) motivates an encoder-learning test on the actual three-corpus song-oriented route. The native E already applies LayerNorm to each input frame before projection; simply adding scalar normalization is not an established fix.

The [event paper, §2.3](https://arxiv.org/html/2604.24386v1#S2.SS3) describes chord-similarity MSE encoder pretraining. The [released `pre_train/modules.py`](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/pre_train/modules.py) instead uses frame-classification cross-entropy. These are different objectives. **B20 is a released-code-inspired frame-CE warmup adaptation, not a reproduction of paper MSE pretraining or its published scores.** It uses the exact current four-layer encoder from the full E model; it does not transfer a differently configured standalone upstream encoder.

## Two fresh conditions

| Stage | `sequence_prefix` control | `frame_prefix` candidate |
|---|---|---|
| Initialization | Same fresh seed 20261119, full E | Same full E state |
| Prefix, 400 updates | Ordinary event-token CE; whole model | Frame-chord CE; encoder + temporary 170-class linear head only |
| Transition | Discard Adam state, retain full weights | Discard head and Adam state; retain encoder and untouched decoder |
| Common stage, 1,800 updates | Whole-model event-token CE | Same objective and schedule |
| Checkpoint selection | Earliest strict minimum ordinary Billboard dev token CE, every 100 common-stage updates | Same 18 opportunities |

Each condition receives **2,200 optimizer updates and 70,400 sampled crops**: 17,600 GuitarSet, 17,600 SWD, 35,200 Billboard. Total full matrix: **4,400 updates**, plus two isolated one-update profiles. CPU smoke is separate: one prefix and two common-stage updates per condition. There is no early stopping or automatic seed search.

This matches crop draws and update count, **not supervised units, FLOPs or wall time**. The control spends its prefix training the decoder too. Loss values measured per frame and per token cannot be compared as if they were the same quantity. Each stage records elapsed time, units and exposure. The temporary classifier consumes some additional candidate-prefix parameters but is absent from final inference.

The prefix LR is 1e-5 for both. The common stage resets Adam for both, starts at 1e-5, halves after update 900 and quarters after 1,350. Adam uses betas (0.9, 0.98), eps 1e-9, weight decay 0. The source samplers restart at the common stage with the same seed for both conditions; this deliberately repeats the prefix draw-stream start. This is a staged training strategy comparison, not an isolated claim about encoder quality at equal decoder exposure.

## Fixed data and representation

Reuse B13's pinned sources, admission checks, splits and whole-record NNLS24 extraction: bass12 + treble12, A-first, rollon 1%, raw values for E. GuitarSet/SWD provide audio-derived features; Billboard provides official feature/annotation archives and needs no audio reconstruction. The complete admitted roster remains available: GuitarSet 240/60 train/dev, SWD 38/10, Billboard 367/110 representatives. Uniform sampling with replacement within sources allocates **25%/25%/50% of crop draws**, not 25%/25%/50% retention of each dataset.

Use the same strict event-eligible training crop pool for both conditions. Frame targets are sampled from its original raw annotation at 0.1-second intervals: N=0, 168 supported chords=1…168, X=169 for unsupported labels/gaps. Missing native feature coverage, crop endpoint and padding are ignored (-100); they do not become N. Only training references may supply prefix targets. No augmentation, backoff, source-normalized CE, EOS penalty, new dataset or decoder modification is introduced. Full E still predicts the same 289 SPLIT tokens and its own event boundaries.

Billboard-only selection is intentional because the application targets full songs. It differs from B13's G/S selection, so **the newly trained `sequence_prefix` is the matched control**; old B13 checkpoint scores are historical context. GuitarSet/SWD remain transfer diagnostics. All development sets have already been inspected; these are not independent test results or published benchmark reproductions.

## Decision fixed before GPU results

Compare selected candidate minus selected fresh control:

1. Billboard duration-weighted raw-reference Tetrads gain at least **1 percentage point**.
2. Neither GuitarSet nor SWD Tetrads falls by more than **1 point**.
3. Billboard internal-boundary F1 at ±0.2 seconds does not fall.

Report Root/MajMin/Triads/Tetrads, full reference eligibility, per-quality recall, token CE, selected update, terminal metrics and boundary counts too. Boundary matching is chronological one-to-one over merged complete timelines; exclude recording endpoints, retain N/X boundaries. High oversegmentation score alone is insufficient.

This is a **practical development screen**, not a significance test. Fail: preserve the negative result, stop this E branch and proceed to the [student controls](../student/STUDENT_SUPERVISION_DRAFT.md), keeping E provisional. Pass: confirm with matched additional seeds before promoting E, then repeat frozen F/E reliability and complementarity evaluation. A pass does not itself establish useful KD supervision. Smoke `screen_pass` has no scientific meaning.

## Run on Kaggle

1. Open the B20 notebook. Enable Internet and a GPU; run cells in order. No previous ZIP is required as Input.
2. Setup clones/pulls the project, installs its editable package and adds `src` to the live kernel path. It verifies pinned TE-DS/NNLS sources and downloads the existing official raw inputs.
3. Prepare all three smoke caches; run both prefix → profile → train smoke chains. Smoke uses the full model topology with small budgets and short decoding.
4. Prepare full caches and run the two GPU chains. Every stage has a separate process/output folder. Completed stages are reused only after identity and artifact verification. Failed/partial output is preserved and refused; use a new run tag after resolving a failure.
5. Download **both** `b20-e-encoder-warmup-seed20261119-results.zip` and `b20-e-encoder-warmup-seed20261119-results-checkpoints.zip`; add both to local `runs/imports/`. The first contains logs, comparisons, timelines, source/config/data-metadata snapshots and hashes; the second contains the two selected full E weights. Raw audio, feature arrays, temporary heads and intermediate prefix weights are excluded.

The notebook prepares its own inputs after ending an older Kaggle session. GPU runtime is not promised in advance; profile and stage logs record measured time. Do not treat CPU smoke as full convergence or evaluate student benefit from this run.

## Verification and results ledger

Local verification is recorded under [setup evidence](../../reports/baselines/e-encoder-warmup/setup-verification.json). It covers targets, microbatch gradients, unchanged non-encoder weights, exact prefix transfer, source quotas, paired streams, selection scope, notebook routing and real full-topology smoke on all three existing caches. Full GPU recognition and the decision above remain pending.

Append imported results and the resulting decision here and in the Vietnamese companion. Preserve the original screen and failed conditions; do not retrospectively replace thresholds or hide a corpus regression.

Local setup completed: **41 focused tests passed**, including ten B20 tests; all **37 notebooks** compile and **44 configs** pass static reference checks. Both real full-topology CPU smoke chains finished (six stages), with matching initialization/draw streams, unchanged candidate non-encoder prefix weights, exact transfer, and Billboard-only common-stage selection. See the setup receipt for hashes and scope. No full GPU result is inferred from this proof.
