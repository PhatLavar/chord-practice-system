# SWD full-corpus TE-DS learning-rate comparison

Prepared and first GPU result verified 4 December 2026. [b08_ted_swd_full_lr3e5.ipynb](../../notebooks/baselines/b08_ted_swd_full_lr3e5.ipynb) preserves this development experiment after the [four-crop fitting probe](TE_DS_SWD_DIAGNOSTIC.md#verified-paired-gpu-result). The [full-corpus result](#verified-full-corpus-result) is negative: faster small-set fitting did not transfer to better selected-checkpoint recognition.

## Fixed question and recipe

Does changing only the initial Adam learning rate from 1e-5 to 3e-5 improve the selected model's full-SWD free-running recognition? The [candidate config](../../configs/baselines/ted-swd-lr3e5.json) is checked against the verified control config and rejected if any other setting differs. Both use:

- Composition fold 0, seed 20261119: 38 train recordings / 19 works; 10 validation recordings / 5 works. Both performances of a work stay together.
- The same native 257 × 144 log-CQT, explicit 289-token vocabulary, full-size encoder/decoder and weighted token CE. No augmentation, new architecture or pretraining.
- Global batch **32**, microbatch **4**, maximum **300 epochs**, patience **10**, original Adam betas/epsilon/weight decay and plateau-scheduler settings. This full-corpus batch differs from the four-crop fitting batch of 4.
- Fresh initialization, earliest strict minimum validation token CE selects the checkpoint, and no continuation from either memorized four-crop checkpoint.
- All 259 encodable train crops; validation CE uses the same 64 encodable targets. Final SOS-only greedy inference covers **all 66 validation audio crops**, including the two unencodable targets, against unquantized detailed references.

These are epochs over the full training subset, not the 300 optimizer updates in b07. Early stopping can finish before epoch 300. Do not force training to the cap, change stopping after inspecting scores, or reselect a checkpoint by Tetrads.

## Reuse control only when conditions match

[full-control.json](../../reports/baselines/b1-swd-fe/full-control.json) preserves the previously verified LR 1e-5 control: Tetrads 19.51%, selected epoch 93, stop 103, 837 selected / 927 total updates. It includes the original configuration, source/runtime/effective-policy identity, cache metadata, initialization hash and complete metrics. This is a versioned verified summary, not a replacement for the original archive/checkpoint.

After preparing the full cache, b08 runs an isolated candidate CUDA profile. The comparison helper checks the profile's fresh initialization, exact cache metadata hash, runtime (Torch, NumPy, mir_eval, Python and device), effective policy and every original source-file hash against the control. New experiment-only helper files may be present; none of the original model/trainer/data files may change for historical reuse.

- If all conditions match, control_mode is **verified_historical_control**. Reuse the verified control and train only the new candidate.
- If any condition differs, control_mode is **fresh_paired_control**. Automatically profile/train a fresh LR 1e-5 control, then train the candidate in the same environment. Their complete source/data/runtime/effective identities and initialization must match after allowing only the LR config difference. The old 19.51% is then context, not the matched comparator.

The matching decision is saved before training. A real code/data/runtime change is not silently treated as an LR-only comparison against old results. A changed source/config/device or incomplete prior stage cannot resume; inspect it and use a fresh run tag. Do not copy arbitrary old stage folders into this experiment.

## Run and return artifacts

Import b08 as a new Kaggle notebook and run cells in order:

1. Install/import the current project, run tests and verify the pinned author checkout.
2. Download SWD automatically; reuse its cache only after identity/artifact checks.
3. Run candidate CPU profile plus two-epoch smoke on four recording prefixes. Its short decode budget and scores are pipeline diagnostics, not recognition evidence.
4. Prepare all 48 recordings, profile on CUDA and record control matching. If required, run the fresh paired control automatically.
5. Train candidate LR 3e-5 from fresh weights. Print the matched control/candidate scores and percentage-point differences.
6. Verify four stages (historical reuse) or six (fresh control), exact inventories and profile links. Recompute comparison and check unchanged full-validation/CE coverage and scoring denominators. Export **swd-ted-full-lr3e5-seed20261119-results.zip**.

Download that ZIP into local runs/imports/. It includes all executed checkpoints, histories, predicted LABs/tokens, configuration/cache/index/reference metadata, the control snapshot, matching decision and comparison. It excludes original/derived audio, input features and author source. A fresh-control fallback can add a full control training job and checkpoint; the notebook prints which mode it chose.

## Evaluate the returned result

The principal recognition comparison is duration-weighted raw-reference Tetrads on the fixed validation recordings. Also retain Root/MajMin/Triads, per-quality eligibility/correct durations, segmentation, forced stops, CE coverage, selected epoch, optimizer updates, runtime and memory. Token CE remains the checkpoint criterion and is not a substitute for free-running recognition. A fixed max-epoch/patience recipe can produce different update totals as LR changes; this evaluates the declared training policy, not equal compute.

During import, independently reconstruct scores/timelines, replay the selected checkpoint and measure training-audio source fit as in the original screen. This post-hoc check should distinguish a train-only fit gain from held-out improvement. A positive one-seed development result warrants confirmation before broader corpus/student work; retain regressions and negative outcomes. No LR is declared universally optimal or selected as a final teacher from b07 memorization.

## Local proof and limits

[Preparation verification](../../reports/baselines/b1-swd-fe/full-lr-setup.json) records real b08 preparation/CPU smoke, control-snapshot provenance and regression/static checks. Tests execute the actual notebook matching/training/export cells with synthetic stages for both control modes, reject changed checkpoints and disallow altered configs, smoke comparisons, coverage or scoring denominators. Synthetic score differences are software fixtures, not empirical LR outcomes.

The setup proof did not execute full-corpus CUDA training. The returned Kaggle candidate is verified below; the original setup evidence is preserved. The original trainer, model, data and previous notebooks remain unchanged. No new dependency is added.

All 134 project tests pass; static checks cover 25 notebooks and 32 configurations. The actual preparation/CPU-smoke cells execute locally; both CUDA control-mode orchestration/export branches are tested with fixtures. If an existing cache fails its own identity check, choose a fresh cache path rather than overwriting it; matching/fallback compares valid caches only.

## Verified full-corpus result

The returned swd-ted-full-lr3e5-seed20261119-results.zip uses commit cf58d14 and control_mode **verified_historical_control**. All runtime/cache/original-source/effective-policy/initialization checks match the verified LR 1e-5 control; no fresh fallback control is needed. Only initial LR differs. CRC, all 38 export hashes, the exact 39-file inventory, four sealed stages with 67 source files each, cache/reference/index/split identities and both profile/training links pass verification.

| Validation result | LR 1e-5 control | LR 3e-5 candidate | Candidate minus control |
|---|---:|---:|---:|
| Root | 40.80% | 36.96% | -3.84 pp |
| MajMin | 25.77% | 23.62% | -2.15 pp |
| Triads | 23.14% | 21.21% | -1.93 pp |
| Tetrads | **19.51%** | **17.20%** | **-2.31 pp** |
| Selected epoch / stop epoch | 93 / 103 | 40 / 50 | |
| Selected / total updates | 837 / 927 | 360 / 450 | |
| Selected validation token CE | 2.74756071 | 2.74306457 | -0.00449614 |

Reconstructed every strict-best/tie, token count, optimizer-update, scheduler and patience decision. Candidate LR reductions occur after epochs 37, 44 and 48; ten non-improving epochs stop training at 50. Both checkpoints are selected by CE, not retrospectively by chord scores. Slightly lower CE does not establish better free-running recognition. Update totals differ because this evaluates the fixed cap/patience training policy, not an equal-update budget.

Independent decoding of exported tokens reproduces all 66 crop predictions, ten raw LAB timelines, per-song/per-quality scores, eligibility/excluded durations and segmentation. Both unencodable-target audio crops remain in recognition; CE retains exactly 64 targets and its unchanged duration coverage. Candidate final predictions have zero forced stops. It produces 266 merged segments versus control 242 and reference 812. Weighted over/under becomes 0.88944/0.38212 versus 0.89828/0.35595: somewhat better undersegmentation coexists with worse labels and overall recognition.

Per-quality behavior is mixed: candidate correct minor-reference duration rises 125.78→146.74 seconds and dominant-7 rises 13.58→18.94, while major falls 161.41→101.71 and project-OOV correct duration falls 2.52→0. Dim/aug/min7/hdim7/dim7 remain at zero correct duration. A higher overall or rare-quality claim is not supported. T4 screening takes 177.79 seconds, with peak allocated memory 671,069,696 bytes. Its shorter stopping time is not an isolated optimizer-throughput comparison.

Read-only CPU replay matches all 66 saved validation token sequences and all four CUDA scores exactly. Cache bytes/runtime differ from Kaggle, so this is demonstrated outcome replay, not an identical-input assumption. Model state and archive hashes remain unchanged; no optimizer updates or reselection occur. Source-fit inference includes all 38 train recordings / 274 audio crops, including 15 target-excluded crops whose extra features are generated solely for this post-hoc measurement. The expanded CPU features are byte-identical to those used for the earlier control's source-fit check.

| Post-hoc CPU source fit | LR 1e-5 control | LR 3e-5 candidate |
|---|---:|---:|
| Full-training-audio Tetrads | 26.16% | 24.95% |
| Clean train-token CE | 2.36002 | 2.27356 |
| Train–validation Tetrads gap | 6.65 pp | 7.75 pp |

Recognition is lower on training audio as well as validation, despite lower CE. These measurements do not support a simple conclusion that the candidate learned better chords and only overfit held-out works. The token objective/free-running recognition mismatch remains material; its cause is not isolated by this LR comparison. Validation Tetrads declines on four of the five held-out compositions (paired by work), with one improving. This is still one seed on a repeatedly used development split.

Decision: **retain LR 1e-5 as the original full-SWD control; do not promote LR 3e-5 from its four-crop success.** This is one seed on five held-out development works, not proof of universal LR superiority or architectural incapacity. Do not force additional epochs after valid early stopping, reselect by Tetrads post hoc or launch a broad validation-driven LR sweep. Preserve the negative result before choosing another controlled intervention. No new mixture, student or model-training condition is introduced during verification.

Evidence: [protocol/history and independent scoring](../../reports/baselines/b1-swd-fe/full-lr-verification.json), [frozen checkpoint replay and source fit](../../reports/baselines/b1-swd-fe/full-lr-replay.json). The matching-source 134-test setup proof is reused; this import changes only reports/documentation.
