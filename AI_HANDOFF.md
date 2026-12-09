# AI handoff — Chord Practice System

**Read this first when joining or resuming the project.** This is the maintained context entry point for Codex, Claude or another assistant. It routes readers to protocols and evidence; it does not replace them.

Last updated: **9 December 2026**, Asia/Bangkok. Implementation baseline: `421d83d` (S1 Input repair); initial S1 implementation: `65ba0ea`. This handoff changes documentation only.

## 1. Current state and next authorized action

**S1 OUTPUT FILES PRESENT — AUDIT PENDING. Keep S1 unchanged with frozen B13 F/E.** During this handoff task, both expected ZIPs appeared in local `runs/imports/`. Only file presence/names/sizes were checked, not contents, completeness, provenance or scores. Do not infer a completed/successful run yet. Finish this documentation; the next research action is verification of these outputs before another experiment, teacher replacement or seed expansion.

Files observed in local `runs/imports/` on 9 December 2026:

- `s1-hard-transfer-seed20261119-results.zip` — 52,327,352 bytes
- `s1-hard-transfer-seed20261119-results-checkpoints.zip` — 5,971,897 bytes

Next, verify integrity/manifests, run/config/source/checkpoint identities, execution completeness, selection and exported metrics before interpreting scores. Compare all four conditions, retain negative findings and update this handoff and S1 documentation. Received, verified and successful are different states.

The recent discussion reopened possible future use of B21 as teacher E. The user then explicitly chose to finish **existing S1 first**. B21 has not replaced B13; no revised student experiment was authorized by that discussion.

## 2. Application and research contribution

Application: **mixed-instrument song audio → timestamped chords for play-along accompaniment**, not guitar-only or isolated-chord classification.

Intended contribution: a compact student learns from **human annotations plus a frame-based teacher F and an event-based teacher E**. Complementary supervision is the hypothesis to test. Standalone teacher improvements support that goal; repeatedly optimizing baselines is not the main contribution. No student/KD benefit has been established yet.

The broader ACR/MSA plan discusses musical section timelines. Current implemented/evaluated work described here is ACR. Chord changes are not semantic music sections; do not claim completed MSA evaluation.

## 3. Read order and conflicting context

1. This file: current state, latest user decision and working conventions.
2. [S1 instructions](docs/student/S1_INSTRUCTION.md), [Vietnamese](docs/student/S1_INSTRUCTION-VIE.md), [fixed config](configs/student/s1-hard-transfer.json).
3. [Student draft](docs/student/STUDENT_SUPERVISION_DRAFT.md): broader proposals, not all implemented.
4. [Teacher report](docs/baselines/teacher-review/TEACHER_F_E_REPORT.md) and [dated research log](docs/baselines/BASELINE_RESEARCH_LOG.md).
5. Referenced machine-readable receipts in `reports/`, then relevant implementation, tests and notebook.

Older documents contain superseded next-step statements. Latest explicit user instructions govern the next action. Protocols/configs describe intent; returned manifests, snapshots and verified outputs establish what ran. Resolve differences by date, run identity and scope. This summary cannot override evidence or silently resolve a material contradiction.

## 4. Active S1 experiment

Entry point: [s01_hard_transfer.ipynb](notebooks/student/s01_hard_transfer.ipynb), designed for a fresh Kaggle session.

| Item | Fixed contract |
|---|---|
| Teachers | B13 +Billboard BTC frame F and TE-DS/SPLIT event-sequence E, frozen |
| Student | Compact BTC, four blocks, width 64; 401,578 active parameters |
| Features | Whole-record rollon-1 NNLS24 chroma; preserve each model's preprocessing/grid |
| Data | Existing GuitarSet, SWD, Billboard and their frozen train/dev splits |
| Source draws | G/S/B 25/25/50; sampling allocation, not dataset retention percentages |
| Conditions | Human only / human+F / human+E / human+F+E |
| Supervision | Human complete-chord CE in every condition; hard teacher Root/Triad labels |
| Auxiliary coefficient | 0.1; FE averages two fixed teacher slots; available-label mass can differ |
| Budget | Seed 20261119; 2,000 updates per condition, 8,000 total; no early stopping |
| Selection | Earliest strict maximum operational Billboard dev Tetrads every 100 updates |
| Targets | Fresh train-only predictions; one shared target bank; teachers never updated |

S1 is **hard component transfer**, not soft KL or selective/agreement KD. No confidence/agreement/correctness filtering, new augmentation or teacher training. Teacher N/X abstains from component transfer. E predicts its own boundaries from features, without reference prefixes/cuts. Human annotations are separate supervision/evaluation inputs. Student inference needs neither teacher nor reference labels.

Primary metric: raw-reference duration-weighted Tetrads. Report all three corpora, Root/MajMin/Triads, per-quality support, chord-boundary P/R/F1 ±0.2 seconds, over/undersegmentation, selected/terminal outputs and resources. Old P1 frame accuracy and P2 event accuracy are not the same metric. The fixed FE screen requires Billboard +1 percentage point against each human/F/E control, no G/S drop above one point and no Billboard boundary-F1 loss. Exact definitions remain in the protocol/config; do not change rules after results.

[Initial setup receipt](reports/student/s1-hard-transfer/setup-verification.json): 49 related tests and real CPU teacher/student smoke. [Input repair receipt](reports/student/s1-hard-transfer/kaggle-input-verification.json): 52 related tests, exact ZIP/expanded restoration and a matching six-record CPU target replay. These are setup proofs, not full GPU scores. Development pools have been inspected repeatedly; no independent-test, annotation-saving or student benefit follows.

## 5. Kaggle Input and outputs

Recommended Input: **one** `runs/exports/s1-frozen-fe-teachers-v1.zip`, 87.88 MiB, uploaded as a Kaggle Dataset. Suggested title: `chord-practice-system-frozen-fe-teachers-v1`; lookup does not depend on the title.

The original B13 results ZIP has GuitarSet evaluation filenames containing `#`, rejected during Kaggle unpacking. The compact bundle copies nine unchanged original files: manifest, selected F/E weights and run/metrics/input metadata. It omits old evaluation `.lab`/`.npz` files, not training examples; IDs/weights remain unchanged. Original archives remain audit sources. Compact ZIP and expanded forms are verified against original pins. Local proof does not establish server upload success.

Original filenames begin `b5-billboard-fe-seed20261119`: **B13 is the notebook number; B5 is the historical run namespace**. Do not substitute a newer-looking B16/B20/B21 checkpoint. Exact pins are in the S1 config/evidence. Follow S1 instructions if rebuilding the bundle; packaging refuses an existing output. The two expected S1 output ZIPs in section 1 contain student results and selected student weights, not teacher Input.

## 6. Prior decisions and teacher E caveat

| Study | Verified finding and meaning |
|---|---|
| P0/P1/P2 | Historical data audit, TCN and oracle-event studies; not current BTC/TE-DS teachers |
| B13 | Three-corpus chroma reference; F/E Billboard Tetrads 49.80% / 25.13%; provisional, not proven optimal |
| B20 | TE-DS encoder warmup; matched recognition gain accompanies GuitarSet/timing losses; screen failed, no promotion |
| B21 | Boundary-aware segmental adaptation inspired by Harmony Transformer and the event paper; not a faithful reproduction of either full paper |
| B21 B / C | Billboard operational Tetrads 48.25% / 44.96%; both fail improvement screen versus B21 frame control A, 50.50% |
| Frozen-E selector | Mean useful-mass gain +0.488 points, below fixed +1-point gate; selective pilot deferred |
| S1 | Ordinary four-condition student pilot implemented; output ZIPs present, audit pending |

Details: [B13](docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md), [B20](docs/baselines/E_ENCODER_WARMUP.md), [B21](docs/baselines/E_SEGMENTAL.md), [selector](docs/student/E_SELECTOR_QUALIFICATION.md). B21 B pools predicted spans with a flat readout; C adds Root/Quality factorization. A remains a frame recognizer.

A failed B21 improvement screen does not prove it cannot teach a student. Architecture inspiration also does not prove usefulness. Cross-study training/objectives/selection differ, so B13-versus-B21 scores do not isolate architecture. Possible later B21 teacher evaluation remains open, **after existing S1 is audited**. Preserve historical failed screens rather than relabeling them as passes.

## 7. Data, repository and access

Billboard currently contributes official annotations and Chordino/NNLS chroma, not admitted raw song audio or recoverable CQT. GuitarSet/SWD provide audio and annotations used for CQT/chroma studies. Chroma cannot reconstruct lost CQT octave/spectral detail. No Isophonics/USPOP/Robbie Williams audio has been admitted here. JAAH and proposed isolated-chord sources have separate historical/deferred roles; they are not automatically in S1.

| Path | Purpose |
|---|---|
| `src/acr/data/` | Source preparation, label/window contracts |
| `src/acr/models/`, `src/acr/training/`, `src/acr/evaluation/` | Architectures, optimization/losses and metrics |
| `src/acr/experiments/` | Orchestration; `student.py`, `student_targets.py` route S1 |
| `configs/`, `splits/` | Protocols and frozen partitions |
| `notebooks/`, `tests/`, `tools/` | Entry points, checks and audit utilities |
| `docs/`, `reports/` | Human-readable documents / machine-readable evidence |
| `data/`, `runs/` | Local data, caches, ZIPs, weights, execution artifacts; not assumed in a clone |

Inspect base `requirements.txt` and optional audio/evaluation requirements. Install the local `acr` package as documented. Preserve notebook kernel `src`/site setup: editable installation alone may not refresh an already running kernel. GitHub does not include ignored weights/data.

Sources: [GitHub](https://github.com/PhatLavar/chord-practice-system), [Drive research folder](https://drive.google.com/drive/u/2/folders/1jWecGY5Pq4v2qKzv46DtPA3vje0tHMZ8), [ACR synthesis sheet](https://docs.google.com/spreadsheets/d/1Y8wUc8XaKuiAit_q-Je09pxsIWVyVc9S/edit). Verify access; do not claim unread materials were inspected. Original plans express intent, not completed milestones. Local roots: `C:/Users/ADMIN/Desktop/chord-practice-system` and `C:/Users/ADMIN/Documents/ChatGPT/ACR & MSA - Research Project`; map them explicitly elsewhere.

## 8. Workflow and research skills

- Discuss in Vietnamese. Program/docs are English-first; keep Vietnamese companions for major instructions/reports. This shared handoff is English.
- Before substantive work, state **analysis/planning** or **implementation**, scope and whether a notebook will change. Explain why so the user can steer.
- Before a new experiment, prespecify hypothesis, matched controls, data/splits, metrics, budget, stopping/selection and decision rule. Consult relevant papers/author code.
- Keep readable spacing, multiline statements and logical blank lines inside functions; follow Black settings. Avoid unnecessary files and one-line compound statements.
- Preserve raw evidence, failed findings and protocol history. Changed conditions need new run identities. Do not mix incompatible metrics or leak dev/test labels into fitting or operational targets.
- After code changes, run relevant checks and verify fresh-session notebook imports/module/config paths. Syntax/CPU smoke is not a completed GPU run. Documentation-only changes need link/consistency checks, not training.
- Use commit subjects `[DOCS]`, `[FIX]`, `[FEAT]`, `[EVAL]`; inspect checkout and authorization before publishing. Keep data/weights out of Git.
- Use applicable installed skills: `analyze-results`, `experiment-audit`, `experiment-plan`, `ablation-planner`, `research-lit`/citation checking; `safe-refactor` or `surgical-patch` for engineering. Read actual `SKILL.md` instructions. Prefixes such as `aris:` vary. Skills/tools/credentials do not transfer automatically; disclose missing capabilities and use an equivalent workflow without claiming a skill ran.

## 9. Maintenance rule for every assistant

Update this file **in the same work unit** when user direction, active task, notebook release, received/verified results or teacher/config choice changes. This requires the next assistant to read/follow the instruction; it is not automatic synchronization.

1. Update date, current state and exact next authorized action. Distinguish proposed, implemented, locally checked, user running/reported, received, verified and deferred.
2. Link concrete config/report/notebook paths and code revisions. Record checks and pending evidence; never invent results or rewrite old receipts.
3. Update detailed experiment documents and Vietnamese companions; append significant decisions to the research log.
4. Add a short dated entry below. Keep this summary concise by linking history. Check links/consistency; never include secrets or binary artifacts.

| Date | Update |
|---|---|
| 2026-12-09 | Initial handoff: S1 unchanged with B13 F/E. B21 remains a future candidate discussion. Input repair baseline `421d83d`. |
| 2026-12-09 | Final presence check found both expected S1 ZIPs locally (sizes recorded above). Updated state to audit pending; no result interpretation or new training. |

## 10. Copyable onboarding prompt

```text
Read AI_HANDOFF.md at the root of PhatLavar/chord-practice-system first,
then follow its reading order and verify the active config/evidence.
Discuss with me in Vietnamese; maintain English-first project documentation.
Do not assume access to ignored artifacts, Drive files or installed skills.
Summarize the application, research contribution, active experiment,
latest user decision, pending evidence and next authorized action.
Flag material contradictions. Do not edit code, replace teachers or launch
training during onboarding. Ask me for the next task after that summary.
Keep AI_HANDOFF.md current as later decisions or results change state.
```
