# SWD event-model diagnosis: token learning and long-sequence fitting

Started 4 December 2026 after [the verified SWD screen](SWD_CORPUS_ADMISSION.md#verified-swd-result). The selected TE-DS checkpoint has 19.51% validation Tetrads and 26.16% full-training-audio Tetrads, with 242 predicted versus 812 reference segments. Investigate these symptoms before another unchanged seed or a large mixture sweep. This work does not change the original checkpoint, data, decoder, score or selection policy.

## Frozen-checkpoint questions

Separate three hypotheses: poor next-onset/EOS learning; poor root/quality classification; and error accumulation from feeding predicted rather than reference prefixes. The following measurements use the existing epoch-93 checkpoint, local native features and the existing grammar. Its CPU replay already matches every Kaggle validation sequence. Model/checkpoint hashes remain unchanged and there are no optimizer updates during these measurements.

Teacher forcing supplies the true previous tokens. For each next token, report ordinary 289-way CE and top-1 accuracy after the declared valid-token grammar. Root accuracy is conditional on the current gold onset and previous gold events; quality accuracy additionally has the gold current root. These are optimistic token-level diagnostics, not deployable recognition scores. Initial time zero and EOS are reported separately to avoid inflating next-onset accuracy.

| Token group | Train CE | Validation CE | Train grammar accuracy | Validation grammar accuracy |
|---|---:|---:|---:|---:|
| Next onset, excluding initial zero/EOS | 4.8204 | 5.5205 | 6.02% | 0.93% |
| Root | 1.7183 | 1.9470 | 43.15% | 35.50% |
| Quality, conditioned on gold root | 0.9620 | 1.2773 | 66.86% | 48.03% |
| EOS at the actual reference ending | 1.6195 | 1.8685 | 99.23% | 96.88% |

The train analysis covers 259 encodable crops / 10,507 target tokens; validation covers 64 / 2,506. EOS is also top-1 at 56.41% / 55.73% of gold-prefix positions where another onset is required. This is evidence of weak continuation modeling, not proof that a decoder penalty alone will improve recognition. Exact 0.1-s onset accuracy is stricter than a boundary tolerance metric; among non-EOS onset guesses the mean absolute error is 2.17 / 1.96 seconds.

## Oracle-onset test on an identical subset

Keep the same 64 encodable validation crops in every row below. Force only the quantized reference onset times and event count; root and quality are still predicted autoregressively, using predicted label history. The decoding function receives no reference chord identities. Also reconstruct the gold target tokens to expose mapping/quantization loss against the original detailed references.

| Conditional validation | Root | Tetrads |
|---|---:|---:|
| Original free-running predictions on these 64 crops | 40.59% | 19.79% |
| Reference onsets/count, predicted root and quality | 38.51% | 20.39% |
| Gold-token reconstruction against detailed raw labels | 92.22% | 90.32% |

The oracle-onset Tetrads increase is only 0.60 percentage points. Better boundaries alone do not rescue this checkpoint. The reconstruction row is a reference diagnostic, not a model result or theoretical upper bound: X mapping, quality reduction and time quantization affect it, and metric reductions can score some alternative simple predictions on raw OOV labels. The official full-validation result still includes all 66 audio crops; neither invalid-target crop is removed from that score.

On already generated prefixes, 52/64 crops have fewer events than their targets and 61/64 terminate while a reference onset remains after the last predicted tick. In 62/64 cases, summed valid-continuation probability exceeds EOS probability even though EOS is the highest individual token; mean EOS probability within the valid set is 0.08894. This describes the greedy decision, not a calibrated confidence or a proposed EOS threshold. The first exact prefix divergence is root in 46 crops, quality in 6 and time in 11; one sequence matches exactly. A first error in a token sequence does not by itself establish a causal failure mechanism.

Decision from the frozen analysis: both chord classification and temporal continuation are weak. Do not attribute the full deficit to exposure bias, infer that a beam/EOS penalty fixes it, or replace reference boundaries in the official score. A small training-only fitting gate is the next falsification check: can the unchanged architecture and loss learn realistic full-length sequences at all?

## Prespecified train-only long-sequence gate

The original [B0.2 gate](B0_2_TE_DS_UNKNOWN_FIT.md) fits two 2-s X-transition clips. Its success does not certify full 25.6-s multi-event learning. The new [long-fit config](../../configs/baselines/ted-swd-long-fit.json) and [CLI](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/experiments/baselines/ted_fit.py) reuse the existing full-size native model, Adam recipe, weighted token loss and strict SOS-only decoder.

Selection is deterministic before observing fitting outputs: full-duration encodable train crops, 8–20 events, at least three supported roots and two supported qualities, hash-order salt/seed 20261119, four distinct compositions. The selected crops have 14, 10, 17 and 17 events. No validation data or recognition outcome chooses them. The model starts from fresh weights, with no pretrained/selected checkpoint, global batch 4 / microbatch 2 and original dropout/LR. Maximum 300 updates; observe update 1 and every 25. Stop only at the first 4/4 exact complete token sequences without forced termination. There is no validation scheduler, reselection or adaptive cap increase. Use the full 512-token budget; the old short-fit helper's 32-token limit would be inappropriate here.

```powershell
python -m acr.experiments.baselines.ted_fit --cache data/processed/swd-ted --output runs/swd-long-fit-fresh --device cpu
```

The command rejects existing output paths and saves selection, history, generated sequences and the final diagnostic checkpoint, including failures. This is memorization on four clips, not evidence of validation improvement or an accepted final teacher.

The local CPU run reaches the fixed cap with **3/4 exact sequences**, so the gate **fails**. Training-mode CE falls from 5.7543 at update 1 to 0.3426 at 300. Exact matches first reach 1/4 at 225, 2/4 at 250 and 3/4 at 275, remaining 3/4 at 300. The remaining crop (D911-16 SC06, crop 2) has a quality error and a missing later event: 17 expected versus 16 generated events. No forced termination occurs. Final checkpoint reload and a fresh-process replay reproduce every sequence. The run takes 511.16 CPU seconds; this is not a GPU throughput estimate.

This is evidence that the full architecture can memorize several realistic sequences, while the prespecified complete gate remains unmet. It does not prove that the architecture is incapable of fitting the fourth clip or that LR is the cause. Preserve the failed 300-update result; no adaptive extension or teacher promotion follows. [Long-fit evidence](../../reports/baselines/b1-swd-fe/long-fit.json) retains all selected targets, histories and outcomes.

## Bounded experiment: training-only LR comparison

Use [b07_ted_swd_long_fit_lr.ipynb](../../notebooks/baselines/b07_ted_swd_long_fit_lr.ipynb). Run **both** control and candidate afresh on the same Kaggle GPU/runtime; do not compare a new GPU arm only against the local CPU fit. Configs are the existing long-fit control and [LR 3e-5 candidate](../../configs/baselines/ted-swd-long-fit-lr3e5.json). They differ only in learning_rate. Same four train crops, initialization seed, full architecture, dropout, weighted CE, global batch 4/microbatch 2, maximum 300 updates and check every 25 remain fixed.

The question is whether a larger step size reaches the exact fitting gate sooner within the **same update cap**, not whether it improves validation. The candidate LR is a project optimization probe, not a reported paper result. The author Adam/LR 1e-5 recipe is the control. Do not add architecture, augmentation, shorter crops or different loss in this comparison. If either arm fails at the cap, retain it; if it succeeds, stop at its first scheduled 4/4 check. Neither result chooses a final teacher hyperparameter without a later separate validation-controlled experiment.

The notebook downloads/prepares SWD automatically, launches two isolated fitting subprocesses, checks matching fresh initial weights and identical training selection, and exports both checkpoints/histories/outcomes. A cap failure deliberately returns CLI status 1 after writing evidence; the notebook recognizes only that complete expected outcome and continues to the other arm. Other errors/incomplete folders stop execution. Download **swd-ted-long-fit-lr-seed20261119-results.zip** to local runs/imports/.

The paired GPU runs are now verified below. Original setup verification covers the real 300-update CPU control, fresh checkpoint replay and tests for selection, full 512-token decoding, preserving a failed arm, independent candidate execution and export integrity. Mocked positive test fixtures remain software checks, separate from the returned empirical GPU result.

## Verified paired GPU result

The returned swd-ted-long-fit-lr-seed20261119-results.zip runs commit 9dba1c1 on a Tesla T4 with Torch 2.11.0+cu130 / NumPy 2.1.3. CRC, all 11 export hashes, the exact 12-file inventory, 66 source hashes, pinned configs, fixed selection, all history checks, checkpoint tensors/state hashes and comparison output pass verification. Both arms use the exact same Kaggle cache metadata as the already verified full SWD screen. Source and runtime are matched between arms; their initial weights and first-step loss are exactly identical. The only config difference is training.learning_rate.

| Arm | First scheduled 4/4 check | Final exact sequences | Gate | GPU screening elapsed |
|---|---:|---:|---|---:|
| LR 1e-5 control | Not reached within 300 updates | 3/4 at 300 | Failed at cap | 35.08 s |
| LR 3e-5 candidate | 125 updates | 4/4 at 125 | Passed | 15.41 s |

The control reaches 1/4 at 225, 2/4 at 250 and 3/4 at 275/300. The candidate reaches 3/4 at 100 and 4/4 at 125, with no earlier passing scheduled check. Neither arm has forced termination in its saved final predictions. The candidate reproduces all 58 target events across the four clips, including mapped X targets. Checkpoint reload and independent CPU replay reproduce all eight final sequences exactly, despite locally regenerated feature bytes/runtime differing from Kaggle. No optimizer update or reselection occurs during verification. A pass could have occurred between observation points; 125 is the first observed passing check, not a measurement of the exact first possible update.

The control's expected cap-failure traceback did not abort the notebook: its complete failed outcome and the independently initialized candidate are both present in the ZIP. No cap, clip, seed or passing criterion was changed. The four clips are training data, so this establishes improved fitting within this small-task budget, not better unseen-recording recognition, a stable multi-seed effect or a final-teacher configuration. In particular, the fitting global batch is 4 while the full SWD recipe uses 32; the LR effect need not transfer unchanged.

Decision: preserve both results. LR 3e-5 is a justified candidate for a **separately declared full-SWD validation-controlled comparison**, keeping split, feature recipe, seed, model, global/microbatch, optimizer settings other than LR, scheduler, patience and evaluation unchanged. Start fresh rather than continuing either memorized checkpoint; retain the original LR 1e-5 full-corpus control. No full-corpus LR 3e-5, cross-source/mixture or student experiment has run during this verification.

[Paired-fit verification and replay](../../reports/baselines/b1-swd-fe/lr-fit-verification.json) retains exact counts, histories, configurations, target/predicted sequences, hashes and limits. The matching-source 130-test setup proof is reused; no model/trainer/config/notebook changes are made during import. Documentation/static checks are recorded separately.

## Sources and evidence

The [pinned author model](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/model.py) uses autoregressive greedy decoding, and [modules.py](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/modules.py) uses teacher-forced shifted cross-entropy. The [template](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/hparams.yaml) and [dataset code](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py) also include pitch augmentation/random cropping; our fixed-crop/no-augmentation recipe remains an explicit adaptation. Its log-CQT differs from the full-training YAML as already documented in B0. These are candidate ablations, not newly discovered bugs or proven causes.

[Frozen-checkpoint diagnostic](../../reports/baselines/b1-swd-fe/event-diagnostic.json) retains phase counts, conditional score denominators and termination cases. Local raw diagnostic work is under ignored runs/swd-event-diagnostic/. No mixture, student, new validation-selected teacher or architecture replacement is claimed.

The setup's 130-test proof, 24 compiled notebooks and 31 config checks remain preserved in the long-fit evidence. Paired GPU fitting and fresh CPU checkpoint replay are now complete; full-corpus validation at the candidate LR remains unrun.


The next [full-corpus protocol and b08](TE_DS_SWD_FULL_LR.md) are now prepared. They retain the original batch of 32, fixed split/seed and CE-based early stopping, with matched-control checks and fresh-control fallback. This adds no new full-corpus result to the fitting evidence above.


The subsequent [full-corpus LR comparison](TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) is verified and negative: candidate 3e-5 reaches 17.20% validation Tetrads versus matched control 19.51%, despite slightly lower CE. The four-crop fitting result remains valid as memorization evidence and does not qualify the candidate as a better full-corpus teacher.
