# Teacher E: EOS/length review and proposed bounded decoding control

[Tiếng Việt](E_EOS_REVIEW-VIE.md) · [B16 evidence](E_TARGET_POLICY_PLAN.md#verified-complete-b16-result--8-december-2026)

Status, 8 December 2026: the review/design below is followed by implemented B17 instructions. The default decoder remains the zero-penalty condition; historical checkpoints and annotations are preserved.

## Code findings

The inspected author files match commit `96f5d8c15eacff7da7f24eff61252393f205e5d6` and the hashes in [the source manifest](../../reports/baselines/ted-source.json). [Author decoder](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/model.py#L132) allows EOS in the time phase (after a quality, and initially after SOS), uses greedy argmax and enforces its maximum token length. It allows a repeated time token up to its repetition rule. It does not apply a minimum number of chords, EOS logit penalty or explicit duration-coverage loss. The [paper](https://arxiv.org/html/2604.24386v1), sections 2.1 and 3.1, describes autoregressive generation with EOS/length termination and masked highest-probability decoding. It does not establish an author EOS penalty recipe.

Project [grammar](../../src/acr/data/event_tokens.py) requires initial time zero, strictly increasing onsets strictly inside the clip, complete root/quality triples and paired N/X root/quality. EOS is allowed only after a complete event; the [greedy decoder](../../src/acr/models/ted.py) also keeps a finite token cap. These restrictions differ from the public template and must remain explicit. There is no evidence here of EOS being forcibly emitted early by a token-ID/PAD mixup. This read-through is not an exhaustive equivalence proof of the two decoders.

Author `full_train/modules.py` uses next-token cross entropy ignoring PAD. Project [token loss](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/training/ted.py) also uses shifted next-token CE over the vocabulary, excluding PAD=288 in unknown-289 mode, with sum/global-nonpadding-token normalization for accumulated microbatches. SOS is context only; EOS contributes one target per admitted crop. Inference grammar is not a stop/continue loss. The author default mean CE and project accumulation are not evidence of identical complete optimization trajectories. Both B16 conditions selected the final 1,800-update state; longer-budget generalization is unknown, not automatically the next remedy.

EOS closes the symbolic sequence: **the last chord holds until clip end**. A first event followed immediately by EOS can be correct for a sustained chord. The last onset need not approach 25.6 seconds. Requiring a late final onset, a minimum chord count from reference, or banning EOS until near clip end would force invented chord changes or leak labels. Clip duration itself is known input geometry, not evidence that another chord occurs.

## Ranked hypotheses and limits

1. **Competition between one stop token and many time tokens is plausible.** Under common gold prefixes, backoff chooses EOS at 190/502 GuitarSet and 326/750 SWD required continuations. Aggregate non-EOS probability exceeds EOS on 463/502 and 644/750 respectively. By count intersection, at least 151 GuitarSet and 220 SWD positions have both facts. Thus a low stop probability can still be the largest individual token; EOS top-1 does not mean stop probability exceeds 0.5. This is not calibrated confidence, and aggregate time mass can also be spread over incorrect onsets.
2. **Model/supervision limitations remain.** Backoff improves shared-prefix continuation/root decisions, yet SWD Tetrads declines. Wrong roots/qualities/times cannot be fixed simply by delaying EOS. Greedy predicted prefixes also differ from gold-prefix probes.
3. **Training length/stop modeling may matter, but is not isolated.** A different budget, stopping-specific loss or representation would need fresh matched controls. Finite cap termination alone does not explain errors observed under correct prefixes far before the cap.

Relevant external work informs hypotheses, not ACR claims:

- [Murray & Chiang, 2018, Correcting Length Bias in Neural Machine Translation](https://aclanthology.org/W18-6322/) investigates brevity bias and length rewards in translation decoding. It motivates controlled score adjustments, not an automatic choice of beam search or an ACR parameter.
- [Newman et al., 2020, The EOS Decision and Length Extrapolation](https://arxiv.org/abs/2010.07174) examines EOS/length behavior in sequence models. Length extrapolation is not established as our failure mode: these clips have bounded, familiar durations.
- [Kulikov et al., 2022, Characterizing and addressing the issue of oversmoothing in neural autoregressive sequence modeling](https://aclanthology.org/2022.aacl-main.82/) studies overly probable short outputs and a training regularizer in translation. This makes an EOS-sensitive training objective a later candidate, not an already validated ACR fix.

## Recommended next experiment, not implemented

Start with a **frozen-checkpoint EOS-logit screen** before a new training loss or architecture. Keep both B16 selected checkpoints, raw features, vocabulary, grammar, cap and evaluation unchanged. At legal continuation decisions only, score EOS as `logit(EOS) - alpha`, leave all time logits unchanged, and use a prespecified small grid **alpha = 0, 0.5, 1.0**. Zero is the exact greedy control. This is a project sensitivity test inspired by length-bias literature, not reproduction of a paper method. Do not select alpha separately for each song or using gold future events.

First prove alpha=0 reproduces all saved sequences (explain numerical-runtime deviations before interpretation). Then report all three alphas for each checkpoint on both corpora, including selected raw-reference Root/MajMin/Triads/Tetrads, per-quality support/recall, segment counts, over/undersegmentation, predicted X, forced-cap frequency, time and memory. At correct strict prefixes also measure premature EOS and EOS recall at true terminal positions. Reduced early stops alone is not success: missing true stops, wrong onsets and fragmentation may increase. Keep output cap and only-EOS-legal cases unchanged. Original checkpoint selection and probabilities remain recorded; adjusted scores are not calibrated model probabilities.

This is **inference**, not gradient training. All arms use reused development data and every screened setting must remain visible. A setting selected here is a development candidate requiring later confirmation; no benchmark/test or general teacher claim follows. Raw beam search is not the first control because expanding search can prefer shorter sequences under an uncorrected score. Dividing one-step logits by a positive temperature cannot change greedy ranking, and sequence-length normalization cannot be implemented as a common scalar on the same prefix's candidate logits.

If no setting improves raw-reference recognition without unacceptable fragmentation/cap failures or corpus regressions, retain the negative result rather than extending the grid blindly. Only then design an EOS-aware training objective based on the cited work, with a fresh unmodified-loss control. The design stage did not add that training-loss experiment; B17 below implements only frozen decoding. Any future Kaggle implementation must support the user's end-session workflow: restore verified selected ZIP checkpoints and rebuild/validate features, or explicitly include fresh training and label that provenance; it must not assume the old session persists.

## Implemented B17 — 8 December 2026

Use [B17](../../notebooks/baselines/b17_frozen_eos_screen.ipynb) in a fresh Kaggle Internet session, with GPU T4 recommended for inference. Add the two byte-identical original B16 result/checkpoint ZIPs as Kaggle Input **files retaining their ZIP names**. The notebook searches `/kaggle/input/` for exactly one copy of each; directories of extracted contents are insufficient because original archive hashes are checked. Resolve an input-file error before running the screen. No old working session or new training is required.

B17 installs the project/dependencies, downloads pinned source audio/author source and NNLS tools, and reconstructs only original validation crops (100 GuitarSet / 66 SWD). The shared paired feature extractor also computes then discards CQT during preparation; this adds CPU cost but no training. Original duration/padding/rollon context and source hashes are checked. Both frozen weights receive identical reconstructed arrays. Each zero-penalty corpus sequence must exactly reproduce saved B16 tokens and forced-stop flags. A deviation writes `control-replay-failure.json` and stops; preserve that output/log rather than bypassing the gate. Cross-runtime resampling can differ even with the same audio archive, so this gate is a material reproducibility check, not a promise.

The six checkpoint/alpha combinations export raw-reference recognition/quality/segmentation, X duration, event/cap counts and inference time/memory. Common strict-prefix stop probes use the same 98/64 eligible crops, measuring premature EOS and true-terminal EOS recall counts for every alpha. Scores adjusted by the penalty are not calibrated probabilities. Model hashes before/after and input archive hashes are retained; there is no optimizer or checkpoint reselection.

Download **one** `b17-frozen-eos-screen.zip` into local `runs/imports/`. It contains summary, timelines, per-song/per-quality metrics and a hash manifest; it contains no new weights because input checkpoints were frozen. All settings are exported, with no automatic best-alpha promotion. Failed/partial runs and existing ZIP destinations must be preserved.

[Local setup proof](../../reports/baselines/e-augmentation/eos-screen-setup.json): 200 regression tests pass; scripted cases prove zero-control identity, a controlled EOS-rank change, only-EOS geometry, invalid penalties and existing cap contracts. Four real selected-model sample controls match saved B16 sequences; alpha 0.5/1 smoke uses an eight-token cap and does not establish full recognition quality. Static notebook/CLI/doc checks pass. Those full-execution gates were pending at preparation; the verified returned B17 result is recorded below.


For Kaggle Dataset uploads, use copies with an added `.bin` suffix (`.zip.bin`) to avoid ZIP auto-extraction. B17 accepts either `.zip` or `.zip.bin`; exact original content hashes are still required. Choose a private Dataset, not Model.

## Verified B17 result — 8 December 2026

The [B17 audit](../../reports/baselines/e-augmentation/b17-result.json) passes archive CRC/safe paths, all manifest/source/input hashes, checkpoint binding, 166 crop-feature identities and all **12 independently rescored recognition endpoints**. All **332 alpha-zero sequences** (166 crops × two models) reproduce B16 tokens and forced-stop flags exactly. All reconstructed waveform hashes match the exported original crop hashes. The two model states are reported unchanged. No local model forward or numerical all-prefix logit replay is claimed by this import review; conditional denominators/count bounds, zero-EOS counts and monotonic penalty behavior are checked.

Raw-reference Tetrads (%), all screened settings retained:

| Checkpoint | Alpha | GuitarSet | SWD | Equal-corpus mean |
|---|---:|---:|---:|---:|
| Strict | 0 | 11.860 | 19.198 | 15.529 |
| Strict | 0.5 | 12.263 | 21.075 | 16.669 |
| Strict | 1 | 12.526 | 20.565 | 16.546 |
| Backoff | 0 | 15.952 | 18.237 | 17.095 |
| Backoff | 0.5 | 16.143 | 19.114 | 17.629 |
| Backoff | 1 | 17.329 | 18.976 | 18.153 |

Each positive penalty improves Tetrads over its own checkpoint's zero control on both corpora. Strict prefers alpha 0.5 by equal-corpus mean; backoff alpha 1 has the highest mean in this grid (+1.058 points over backoff zero). These are descriptive development-screen candidates, not independently validated optimums, extra seeds or proof that a larger penalty is better. Strict alpha 0.5 has the highest SWD score, while backoff alpha 1 has the highest GuitarSet score; there is no single best setting on every corpus.

### Stopping and fragmentation tradeoffs

On common strict prefixes, premature EOS at alpha 0/0.5/1 is strict GuitarSet **231/190/147 of 502**, strict SWD **339/315/277 of 750**; backoff **190/160/131 of 502** and **326/297/270 of 750**. True-terminal EOS correct counts simultaneously change strict GuitarSet **92/87/87 of 98**, strict SWD **60/57/53 of 64**, backoff GuitarSet **91/91/86 of 98**, and backoff SWD **60/57/50 of 64**. Thus discouraging early EOS also delays some correct stops; neither metric alone is sufficient.

For backoff, generated pre-merge event counts rise 489→515→549 GuitarSet and 528→567→598 SWD. Undersegmentation scores improve, but oversegmentation scores worsen: at alpha 1, GuitarSet under 0.525→0.577 / over 0.868→0.853; SWD under 0.528→0.567 / over 0.820→0.798. All twelve recognition conditions have **zero forced-cap crops**. More events do not prove more correct boundaries; reference gold prefixes are used only for conditional probes, never free-running inference.

Backoff alpha 1 raises GuitarSet complete-chord major recall 36.70→41.71% but lowers minor 36.75→33.99%; dominant-7 stays 3.84%. SWD dominant-7 improves 10.16→11.68%. Supported min7/dim7/hdim7 remain zero correct complete-chord duration. Predicted GuitarSet X duration actually rises 149.36→171.71 s despite higher Tetrads. This is partial recognition recovery with quality and stopping tradeoffs, not a rare-chord or calibration solution.

Decision: retain the unchanged greedy control plus strict-alpha-0.5 and backoff-alpha-1 as documented development candidates; do not replace the historical baselines or promote a final teacher from this sweep. Frozen inference demonstrates that decoding contributes to the deficit, while the remaining root/quality/time errors and true-stop losses limit what EOS penalties can repair. Do not extend the grid blindly. A next design should separate those remaining error components before deciding between a stopping-aware loss and broader model training; no new training, dataset, student or notebook is launched in this review.

Reproduce with `python tools/verify_eos_screen.py` using B17 and the original B16 ZIPs in `runs/imports/`. Preserve the completed audit before rerunning and use Python without `-O`.

The subsequent [saved-output root/quality/boundary analysis](B17_ERROR_ANALYSIS.md) is complete; classification and localization remain weak beyond EOS. No new training is launched.
