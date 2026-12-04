# Mixed-source E diagnosis: initial X prediction and premature EOS

4 December 2026. Continue teacher research after [B3 component agreement](B3_COMPONENT_AGREEMENT.md); no student has been implemented or trained. This diagnosis uses the frozen mix-B E checkpoint at update 1,800, seed 20261119. It changes no model, tokenization, supervision, decoder, checkpoint selection or training budget.

## Questions and evidence

Separate four explanations: legitimate unknown targets; incorrect initial classification; early termination holding the final label; and errors accumulated from predicted history. Use saved outputs first, then a read-only teacher-forcing probe on the same checkpoint. Teacher forcing supplies reference prefixes and is an optimistic diagnostic, never an end-to-end recognition result.

The [frozen pair config](../../configs/baselines/component-agreement.json) binds the original archive and checkpoint hashes. [Machine measurements](../../reports/baselines/b3-agreement/ted-unknown-diagnosis.json) contain target counts, continuous raw-reference confusion durations, all eight archived E endpoints per corpus, and the conditional probe. [Verification](../../reports/baselines/b3-agreement/ted-unknown-verification.json) records independent checks. Detailed per-crop observations stay under ignored `runs/b3-agreement/ted-unknown-crops.json`.

Full free-running validation includes all 100 GuitarSet and 66 SWD audio crops. The conditional probe covers 394/259 encodable train crops and 100/64 validation crops, respectively: 817 crops total. The two invalid-target SWD validation crops remain in every saved-output audio statistic; they cannot supply gold prefixes. Train excludes six GuitarSet and fifteen SWD invalid-target crops exactly as the original protocol did. Player 04/test data are not used.

## What X represents in this interface

The [unknown-289 codec](../../src/acr/data/event_tokens.py) uses special Root token 269 followed by quality X token 285. N uses the same special Root but quality N token 284. X is not silence. The inference grammar permits X/N quality only after that special Root; after a supported Root, only the fourteen supported qualities are legal.

The conservative [reference mapper](../../src/acr/data/guitarset/labels.py) retains Root for a chord whose full pitch set is outside the fourteen-quality vocabulary. However, its complete label becomes -100, and the current event codec encodes it as special-Root/X, losing that available Root supervision. Raw annotation X, unsupported chords with known roots, and missing annotation therefore need separate analysis. This is a project adaptation limitation, not a claim about every event model or the original paper's vocabulary.

| Encodable targets | GuitarSet train | GuitarSet validation | SWD train | SWD validation |
|---|---:|---:|---:|---:|
| Crops | 394 | 100 | 259 | 64 |
| All-X crops | 40 | 10 | 4 | 1 |
| First event X | 104 | 30 | 57 | 14 |
| X events / total events | 506/2,502 | 138/602 | 313/3,416 | 70/814 |
| X share of quantized target duration | 32.05% | 36.18% | 9.93% | 8.56% |
| N events | 0 | 0 | 0 | 0 |

Target duration here uses admitted quantized crop sequences; it is not raw annotation duration or a recognition denominator. Neither corpus supplies N targets in these admitted pools, so the experiment cannot demonstrate learned no-chord detection.

## Saved predictions: X erases supported chords too

| Frozen selected E output | GuitarSet | SWD |
|---|---:|---:|
| Audio crops | 100 | 66 |
| Predicted X duration / audio | 1,402.07/1,828.07 s (76.70%) | 89.08/1,583.34 s (5.63%) |
| Crops consisting of one X event | 72 | 2 |
| X on supported raw chords | 818.44 s | 76.64 s |
| Supported raw chord duration erased by X | 70.22% | 5.29% |
| X on raw OOV chords with known Root | 583.62 s | 3.00 s |
| X on explicit raw annotation X | 0 s | 9.44 s |
| Forced stops at token cap | 0 | 0 |

GuitarSet has approximately 0.000078 s of uncovered annotation at recording tails; the report keeps this separate from explicit X. There are no raw N references in these validation pools. Most GuitarSet predicted X is on supported chords: 58.37% of its X duration. Thus the behavior is not explained by legitimate unrepresentable chords alone. On SWD, 86.03% of the much smaller X duration also covers supported chords.

The final predicted X interval contributes 1,393.17 s of GuitarSet X duration (99.37%). This is the final label being held to crop end after EOS, not forced termination or a dropped crop. In 77/100 encodable GuitarSet and 53/64 SWD crops, a target onset remains after the last predicted onset. These counts describe undergeneration; equal event counts or better timing alone would not establish correct chord labels.

Short GuitarSet crops have 85.69% predicted X duration and 45/58 all-X crops; full 25.6-s crops have 70.40% and 27/42. Short crops correlate with more X, but full crops also fail. Duration, padding, content and source statistics co-vary; this is not a causal padding test.

Every archived E arm has substantial GuitarSet X output: selected GuitarSet-only 67.28%, SWD-only 66.66%, mix B 76.70%, mix 2B 60.87%. Selected/terminal distinctions remain in the report. Inspecting these fixed endpoints is context, not a new teacher selection or evidence that another endpoint is qualified.

## Conditional probe: failure begins before predicted chord history

The initial time is forced to zero. The first Root is then predicted from exactly `[SOS, time=0]` in both free and teacher-forced decoding. There is no earlier predicted chord that could cause exposure bias at that position. The probe reproduces all 164 saved encodable validation first-Root decisions exactly.

| Known-Root target positions | GuitarSet train | GuitarSet validation | SWD train | SWD validation |
|---|---:|---:|---:|---:|
| First Root correct | 85/290 (29.31%) | 18/70 (25.71%) | 78/202 (38.61%) | 10/50 (20.00%) |
| First Root wrongly special (N/X path) | 173/290 (59.66%) | 49/70 (70.00%) | 38/202 (18.81%) | 9/50 (18.00%) |
| Later Root correct, given gold history/onset | 1,168/1,706 (68.46%) | 191/394 (48.48%) | 1,474/2,901 (50.81%) | 252/694 (36.31%) |

GuitarSet first-X predictions split into 27 with a genuinely X first target and 49 with a supported first target. Only 30/100 first targets are X. Weak initial supported-Root learning already appears on training examples; an explanation consisting solely of validation overfitting or accumulated decoding errors is insufficient. This does not isolate why acoustic evidence is weak, prove causal class imbalance, or measure how much the decoder uses audio.

| Gold-prefix token diagnostic | GuitarSet train | GuitarSet validation | SWD train | SWD validation |
|---|---:|---:|---:|---:|
| Ordinary non-PAD token CE | 1.67294 | 2.06621 | 2.20609 | 2.73306 |
| All Root grammar accuracy | 63.15% | 47.67% | 47.89% | 33.29% |
| Quality accuracy, conditioned on gold Root | 76.50% | 64.95% | 71.17% | 49.88% |
| Next-onset exact grid-token accuracy | 24.05% | 14.54% | 6.97% | 0.93% |
| Premature EOS top-1 when another onset is required | 47.44% | 60.36% | 43.33% | 46.27% |
| EOS top-1 at the actual reference ending | 98.98% | 97.00% | 98.84% | 95.31% |

Initial forced zero and final EOS are excluded from the next-onset row. Exact grid-token accuracy is stricter than boundary tolerance. The quality row has the true current Root and cannot choose X after a supported Root; it cannot certify independent quality recognition or deployed confidence.

Summed continuation probability exceeds EOS at 413/502 GuitarSet and 669/750 SWD validation positions where another onset is needed, despite frequent EOS top-1. One EOS competes with many possible time tokens. This is a known ambiguity of individual-token greedy decisions, not proof that summing continuation mass, beam search, a minimum length or an EOS penalty improves recognition. No such decoder change is made here. Later gold-prefix Root/quality accuracy also remains weak.

## Source basis, limits and next decision

Reuse the reviewed [Kim and Park author implementation](https://github.com/KimLeekyung/ACR_seq2seq/tree/96f5d8c15eacff7da7f24eff61252393f205e5d6) rather than inventing a replacement architecture. Its [model](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/model.py) exposes teacher-forced logits and greedy token generation; its [training module](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/modules.py) uses ordinary PAD-ignored CE. The local diagnostic also follows the earlier [SWD frozen-checkpoint investigation](TE_DS_SWD_DIAGNOSTIC.md), while keeping this mixed-source checkpoint and its results separate.

The CPU probe uses local native caches with exact exported index/reference equality. Runtime/feature bytes differ from Kaggle; [prior full checkpoint replay](../../reports/baselines/b2-mixture/checkpoint-replay.json) reproduced all validation sequences. This probe additionally reproduces every initial Root and the selected equal-corpus validation CE (2.39963635, within 0.000001 of the exported selection). State hash before/after remains `d344c6f9575d79f89dcab8af49c538a4b587d79abe5a982e6215fca645863cf8`; no optimizer, gradients or updates are created. One seed and repeatedly exposed development validation cannot support a benchmark claim or final teacher qualification.

Decision: continue teacher E research before a student experiment. There are at least two observable weaknesses: initial supported-Root classification, especially on GuitarSet, and temporal continuation even under true history. Keep OOV Root loss as a separate representation limitation. Do not treat confidence thresholds, banning X, forcing more events, adding rare data or changing Transformer depth as demonstrated remedies.

The next proposed bounded experiment is **recognition-based checkpoint selection for E**, with the existing CE selection retained as a control on the same fixed training trajectory. Prespecify equal-corpus free-running Tetrads at the existing evaluation updates, earliest strict best, and retain the CE-selected and terminal models. Hold architecture, unknown-289 targets, source sampling, seed, LR and update budget fixed. This tests whether selection aligned with deployment recognition improves the chosen teacher; it does not fix training by itself, and a negative result is informative. Existing intermediate weights were not all exported, so this cannot be reported as already run or retroactively reselected. Free-running evaluation adds runtime and must be profiled before preparing its Kaggle run. This proposal is a project ablation, not a published-result reproduction or a new architecture claim. It is not implemented by this diagnostic commit.

## Reproduce the diagnosis

From the repository root, with the verified ZIP, local native caches and pinned external checkout available:

```powershell
.venv/Scripts/python.exe -m acr.evaluation.ted_unknown --output runs/ted-unknown-reproduction/summary.json --details runs/ted-unknown-reproduction/crops.json --probe
.venv/Scripts/python.exe -m unittest discover -s tests -p test_ted_unknown.py
```

Use fresh paths. Omit `--probe` for a saved-output/target-only analysis without loading a model. No new Kaggle notebook or GPU training is needed for this diagnosis; existing notebooks and their entry points are unchanged.

Subsequent decision, 4 December 2026: the user requested the [bounded selection comparison](TE_DS_SELECTION_INSTRUCTION.md) as the final teacher experiment before presenting to the supervisor. Its b10 implementation is separate from this frozen diagnostic; full GPU results remain pending. Student supervision starts after that presentation. See the [teacher report](teacher-review/TEACHER_F_E_REPORT.md) and [literature comparison](teacher-review/LITERATURE_COMPARISON.md) for the presentation scope.

Result update, 5 December 2026: [b10 is verified](TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026). CE and recognition selection choose the same update-1,800 state and byte-identical selected outputs as this diagnostic's E. There is no recognition gain, so the existing X/Root/EOS findings remain valid. The final teacher presentation snapshot is closed; student supervision remains after the presentation.
