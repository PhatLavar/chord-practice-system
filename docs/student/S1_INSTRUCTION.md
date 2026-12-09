# S1 — Student learning from annotations, frame F and event E

[Vietnamese](S1_INSTRUCTION-VIE.md). Plan fixed before implementation on9 December2026; base commit `8c00725f4e713032ef07eb07f8442e9417672368`.

## Purpose, claims and limits

Test the project's central proposal: a smaller student learns from both a frame-based BTC teacher F and an event-sequence TE-DS teacher E **alongside real human annotations**. The teachers stay frozen; this is not another teacher architecture study. The preceding [selector analysis](E_SELECTOR_QUALIFICATION.md) missed its practical gate, so this pilot uses ordinary transfer, without agreement or confidence filtering.

Installed skills: `aris:experiment-plan` (claim/controls/stopping), `lean-build` (reuse and bounded implementation). Existing project conventions adapt the skill artifacts into this bilingual plan, assumption ledger and append-only tracker; Git and run manifests preserve versions. New code is implementation, not proof of a positive research result. No external reviewer or novelty certification is claimed.

Primary question: does human+F+E outperform the same student with human labels alone and with either teacher alone on Billboard development recognition, without unacceptable transfer/timing loss? Supporting question: what compact-model/resource and component-coverage tradeoffs occur? This first stage is **hard component transfer/distillation**, not soft-temperature KL, label saving or an independent-song benchmark. New seeds confirm any positive one-seed screen before promotion.

## Assumptions locked before code

| ID | Choice | Source / meaning |
|---|---|---|
| A1 | Freeze B13 +Billboard BTC F and TE-DS/SPLIT E, exact selected bytes/state IDs | Existing reviewed pair; user wants two different approaches, not further baseline search |
| A2 | Same compact BTC student:4 blocks, width/key/value/filter64,4 heads, NNLS24,108 frames,170 BTC symbols | Default from the reviewed pilot draft; parameter count must be measured |
| A3 | Human CE in all four arms; hard Root/Triad auxiliary targets, no N/X component target | User contribution + existing label contract; full chord/higher-extension or soft KD is not tested |
| A4 | Human / human+F / human+E / human+(F+E)/2; coefficient0.1 on auxiliary term | Default: same maximum auxiliary coefficient; actual available-label mass can differ, and must be logged |
| A5 | All feature-derived nonoverlapping train windows, including human-unknown-only windows | Default: sampling does not condition on teacher correctness or annotation eligibility |
| A6 | Actual frame-interval duration weights; padding has weight0 | Default: half-open native F/student grid, no gold-boundary pooling |
| A7 | Student/F use the exact frozen F full-train G/S scalar; E raw NNLS with native LayerNorm | Existing checkpoint preprocessing; never refit on smoke/dev/Billboard |
| A8 |2000 updates/arm, seed20261119, G/S/B25/25/50 windows, no early stopping or augmentation | Draft controller policy, same RNG/init/draw/schedule/selection opportunities |
| A9 | Generate teacher targets freshly on every admitted **train** recording/crop, never development/test | User-authorized compression/transfer setting; teachers have already learned these labels, so no annotation-saving claim |
| A10 | Own-boundary E greedy, SOS only,512-token cap, no target tokens/target eligibility used at inference | Preserve B13 operational decoder; record forced stops/unknown coverage |
| A11 | Fresh-session notebook accepts original B13 ZIPs or Kaggle's expanded directories | Interface default; exact consumed-member/weight pins still required |
| A12 | Select earliest strict maximum Billboard dev Tetrads every100 updates, report terminal too | Same20 opportunities; repeatedly exposed development, not untouched test |

The ledger is part of the experiment meaning, not post-hoc tuning. A4 does **not** match realized auxiliary mass because E may abstain more; a positive pilot would need a later mass/weight control before attributing every gain to E's information. Teacher disagreement is allowed; teacher targets are not corrected or removed using truth.

## Objectives and controls

| Condition | Objective | Purpose |
|---|---|---|
| `human` | `L_human` | Same compact supervised baseline |
| `F` | `L_human + 0.1 L_F` | Single frame-teacher transfer |
| `E` | `L_human + 0.1 L_E` | Single event-teacher transfer |
| `FE` | `L_human + 0.1 (L_F + L_E)/2` | Ordinary two-teacher transfer |

`L_human` is summed complete-chord CE weighted by observed frame duration, divided by total duration with valid human N/supported labels. Human OOV/X is ignored; known N remains a real class. If a batch has no eligible human duration its human term is differentiable zero, without replacing targets or changing the sample stream.

For each teacher, derive Root/Triad values from its **predicted** full chord; N/X abstain. Sum student chord probabilities for each component value using stable log-sum-exp; all170 symbols, including N/X, remain in the softmax denominator. Average the two component losses over **all observed transfer duration**, not only accepted duration. Unknown teacher targets contribute0. FE averages fixed teacher slots, never renormalizes to whichever teacher is available. Microbatch numerators use global denominators. No extra student heads, teacher-quality preference, confidence or gold-correctness filtering.

Same teacher-target bank is reused by all four arms, but only the arm's declared targets enter its loss. Every arm has identical human targets, windows, source draws, initialization, optimizer and maximum budget. Adam LR1e-4, betas(0.9,0.98), eps1e-9, weight decay0; halve after1000 updates, quarter after1500. Full global/microbatch16/16. Smoke uses two updates,4/2 and the full student/teacher topology on first108 native frames of the existing small smoke cohort; smoke has no performance meaning.

## Data, inference and integrity

Use the existing B13 whole-record rollon1 NNLS24 caches and splits: GuitarSet240/60 train/dev, SWD38/10, Billboard367/110. Student feature grid is F's decimated native NNLS grid (~0.09288s). E operates on its0.1s grid and nonoverlapping25.6s crops. Align its **predicted intervals** to student timestamps with left-inclusive/right-exclusive lookup; retain seams/unknown tails. E sees only geometry/features; do not filter inference crops by gold encodability or pass annotation events/prefixes. Real reference labels are used separately for human CE and evaluation.

Targets and component availability are measured on the student grid by left-endpoint sampling. Duration weights account for partial final frames/padding; they do not integrate label changes inside a frame. Continuous raw-reference evaluation remains separate from this training discretization.

Exported dev masks/predictions from the selector analysis are not read. Target generation records roles, timestamps, source-cache metadata hashes, code/config/teacher identities and per-record hashes, and may resume only a compatible partially generated target bank. Student training does not resume partial optimizer states; preserve failed stages and use a deliberate fresh run path. Completed stages are reusable only with identical identities/artifact hashes. Source split checks and feature/waveform-overlap checks remain in force; absence of unavailable Billboard waveform/work overlap is not certified.

## Metrics and decision

Operational raw-reference duration-weighted Tetrads is primary on Billboard. Report Root/MajMin/Triads, per-quality eligible/correct duration, final internal-boundary precision/recall/F1±0.2s, duration-weighted over/undersegmentation, selected/terminal outputs and all three source scoreboards. Student inference never needs teachers, reference boundaries or labels. Log human eligible duration, F/E component availability, sample-stream hashes, source exposure, losses, update/selection, time, parameters and peak CUDA allocation.

One-seed practical screen for FE: Billboard Tetrads≥+1 point against **each** of human/F/E; neither G/S drops>1 point against any comparator, and Billboard boundary F1 does not decline. Keep every contrast, not only a favorable one. Pass requires two additional paired seeds for relevant controls before a broader claim; fail preserves the outcome and does not start a teacher/lambda/data sweep. This is neither independent-test significance nor proof of E-specific information at matched realized coverage. Selective FE remains deferred under its failed earlier gate.

## Execution order and budget

1. Known-answer checks: vocabulary marginalization, N/X/padding, duration denominators, microbatch gradients, reference-free target alignment and input handling.
2. Pin/restore frozen F/E from existing Inputs before expensive preparation; prepare existing smoke caches.
3. Actual teacher forward on train-only smoke; four isolated one-update profiles and four two-update student smoke runs.
4. Kaggle: prepare full caches, generate one shared full train-only target bank, then profile/train all four arms. Target-generation cap2 GPU-hours, training cap90 minutes/arm; inspect failures without automatic cap extensions. Runtime is measured, not promised from update counts.
5. Export compact results and **four selected student weights** separately; original teacher weights/audio/features are excluded. Review returned evidence before any seed expansion.

Full compute:8000 student updates plus four profile updates and one teacher target-generation pass. No local full GPU training. Compact output avoids downloading raw feature banks or duplicate teacher checkpoints. Fresh notebook details and measured local release proof will be appended after implementation.

## Tracker (append-only)

| Step | Status at plan freeze | Evidence |
|---|---|---|
| Protocol and assumptions | Fixed | This file and config |
| Data/target/loss/controller implementation | Pending | No performance claim |
| Known-answer and real smoke checks | Pending | Must pass before release |
| Full Kaggle target generation/training | Not run | User executes released notebook |
| Paired seed confirmation / soft KD / selective extension | Deferred | Conditional on measured evidence and separate protocol |

## Released notebook and local setup proof

Open the updated [s01_hard_transfer.ipynb](../../notebooks/student/s01_hard_transfer.ipynb) on Kaggle with Internet and one GPU. Upload **one** `s1-frozen-fe-teachers-v1.zip` as Dataset Input. Suggested Dataset name: `chord-practice-system-frozen-fe-teachers-v1`. The Dataset name does not affect lookup.

The original full results ZIP contains GuitarSet evaluation filenames with `#`, which Kaggle rejects when unpacking. It remains the immutable local audit source, **not the recommended upload**. The compact bundle copies only nine required files: original export manifest, BTC/TE-DS `run.json`, `metrics.json`, `inputs.json` and each selected `best.pt`. No record IDs, annotations, weights or original member bytes are renamed/changed; `#` inside JSON text is retained. Evaluation `.lab`/`.npz` files are omitted.

Create the bundle locally from repository root (already generated for this release under ignored `runs/exports/`):

```bash
python -m acr.experiments.student --stage pack-inputs --output runs/exports/s1-frozen-fe-teachers-v1.zip
```

The notebook accepts this compact ZIP or Kaggle's expanded folder and verifies the pinned original manifest, consumed metadata and exact selected weights. Compact archive hash is recorded separately from the original ZIP hashes; expanded folders have no archive-level hash. Original two-archive restoration remains supported for local reproduction. No previous Kaggle working session or old feature bank is required. Setup installs the package and adds `src` to the running kernel before imports.

Run cells in order. The notebook restores the frozen pair, prepares the existing smoke caches, generates train-only targets, profiles/trains four CPU smoke conditions, then prepares full caches and runs the CUDA pilot. Each full arm executes all2000 updates even if its selected checkpoint is earlier; there is **one training seed**, no early stopping. The teacher-target bank is generated once and shared, not regenerated per arm. Dropouts remain the pinned F settings (all0.2); only the declared five width/depth fields change for the student.

At completion download `s1-hard-transfer-seed20261119-results.zip` and `s1-hard-transfer-seed20261119-results-checkpoints.zip` into local `runs/imports/`. Results include compact train-only target traces, selected/terminal student decisions, logs and source/config/data-metadata snapshots. Four selected **student** weights are in the separate checkpoint ZIP; original teacher weights, raw audio, feature arrays and terminal/smoke weights are omitted. Recorded hashes retain their linkage. The returned results still need verification before interpreting improvements.

Local release evidence: [setup-verification.json](../../reports/student/s1-hard-transfer/setup-verification.json). **49 focused tests pass, including17 new S1 checks**. The actual notebook orchestration completes one real frozen-teacher target pass on six train recordings and eight full-topology CPU student stages (four profiles/four two-update runs). F/E state hashes remain exact; initial student weights/draws/exposure/target availability match across arms; selected states are finite and reload. CPU target arrays and selected/terminal hashes repeat exactly after recording explicit runtime/precision metadata. No smoke score is a quality claim.

Measured active parameters: student **401,578**, frozen F **3,021,482**, E **21,315,409**. This is parameter reduction, not an inference-speed or accuracy benchmark. Full-cache preflight, without teacher inference or optimizer updates, confirms G/S/B848/666/8079 windows and400/274/3276 E inference crops. All361 human-unknown-only windows remain admitted; no gold-token eligibility filters teacher inference. Full645-record target generation,8000-update CUDA training, real GPU memory/runtime and student benefit remain **pending Kaggle**.


## Input transport correction — 9 December 2026

Assumption A11's original-upload recommendation is superseded by the compact transport above after an observed Kaggle `#` filename rejection. All data, weights, preprocessing, losses, sampling, selection and budgets remain fixed. [Transport verification](../../reports/student/s1-hard-transfer/kaggle-input-verification.json) supplements the historical setup receipt; it does not reinterpret any score or introduce a new training experiment. The compact bundle has87.88MiB and nine ASCII-safe member paths. Kaggle server-side acceptance is confirmed only by the user's upload; local checks establish the forbidden paths are absent and exact original teachers/targets are retained.
