# Chord Practice System

**AI collaborators: read [AI_HANDOFF.md](AI_HANDOFF.md) first.** Current state (9 December 2026): S1 with frozen B13 F/E is audited: all four conditions completed, but the fixed FE improvement screen failed. See [S1 results](docs/student/S1_INSTRUCTION.md). The handoff provides the reading order, latest decisions and maintenance rules. Historical next-step statements below may be superseded.

The target is **mixed-instrument song audio → timestamped chords for play-along accompaniment**. [Current teacher decisions and evidence](docs/baselines/teacher-review/TEACHER_F_E_REPORT.md#current-decision-for-song-to-chord-accompaniment--8-december-2026) distinguish the Billboard song-domain candidates from GuitarSet/SWD diagnostics.

[B19 results](docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b19-gpu-result--8-december-2026) are audited: source-normalized E loss improves GuitarSet Tetrads 15.95% → 18.77% but reduces SWD 18.24% → 16.85%. The +0.72-point equal-corpus mean fails the prespecified joint screen. Retain pooled-token E as the G/S diagnostic reference; no B19 rerun is needed.

B17 frozen EOS decoding is [verified](docs/baselines/E_EOS_REVIEW.md#verified-b17-result--8-december-2026): 332 zero-control sequences match, and all 12 endpoints rescore. Penalties improve Tetrads over each frozen checkpoint control with true-stop, fragmentation and quality tradeoffs; no final teacher promotion.

B16 full common-prefix diagnosis is verified in the [E target-policy results](docs/baselines/E_TARGET_POLICY_PLAN.md): premature EOS falls 231→190/502 GuitarSet and 339→326/750 SWD on identical strict positions. Same-seed weights/scores reproduce B15; the SWD Tetrads regression remains.

The [b14 E-only waveform augmentation result](docs/baselines/E_AUGMENTATION_INSTRUCTION.md#verified-b14-gpu-result--7-december-2026) is verified: four fresh CQT/chroma × control/augmented conditions on GuitarSet/SWD, one seed and fixed updates. Chroma augmentation changes Tetrads by −3.49/+2.88 points on GuitarSet/SWD; premature EOS increases with both representations. Retain the fresh chroma control as the B6 reference; no universal augmentation promotion, auxiliary-data admission or student run follows. All 32 endpoints independently rescore and all 24 selected-checkpoint sample sequences replay exactly; audio byte-hash limitations are documented.

The [E target-policy audit and proposed control](docs/baselines/E_TARGET_POLICY_PLAN.md) now has an implemented paired notebook: retain exact pitch-set matches and back off only from X to a supported base quality. This reduces annotated GuitarSet development X support from 36.24% to 2.98% without changing supported SWD targets, but reveals two additional grid-invalid development crops. The fresh paired common-roster control is implemented in [B15](notebooks/baselines/b15_e_target_policy.ipynb), with verified GPU results: Tetrads improves by 4.093 points on GuitarSet and falls by 0.961 on SWD. Backoff remains a corpus-dependent candidate; see the linked results and EOS limitations.

The [verified B4 frontend repeats](docs/baselines/FRONTEND_REPEAT_INSTRUCTION.md#imported-gpu-result--7-december-2026), run with [b12](notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb), combine historical seed 20261119 with two new paired seeds. Mean selected Tetrads improves with chroma for F: +2.70/+6.36 points on GuitarSet/SWD, positive in 3/3 seeds per corpus. E averages +1.64/+0.99 points but improves in only 2/3 seeds per corpus and remains weak. These are reused-development mixture results, not an independent benchmark; no new corpus or student is started.

**English** · [Tiếng Việt](docs/README-VIE.md)

This project aims to help musicians practice with a recording by providing two independent timelines. One shows the chords and when they change. The other marks boundaries between musical sections. The P0 audit and exploratory F/E experiments are documented. Current work is Stage B: literature baselines and corpus generalization. [Original Model Architecture Plan v1.2, sections 7 and 13](https://drive.google.com/file/d/1gmz-JaN6I_5oCi65DYxmTpX5nlbG2_tO/view)

## Windows setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Select the interpreter from `.venv` in your IDE. Place the detailed McGill Billboard annotations and Chordino features in `data/raw/`. Configure input and output paths when moving to Kaggle so the same code runs in both environments.

## Run the first P0 audit

From the project root, run `python -m acr.data.billboard.audit 0003 --output runs/p0-0003` or open [the audit notebook](notebooks/p0/00_data_audit.ipynb) in Jupyter. The CLI uses only the Python standard library. The demo reads one recording directly from the official archives. See the [P0 instructions](docs/p0/P0_INSTRUCTION.md) for downloads and the full corpus command.

Open `timeline.svg` in the output directory to inspect interval and frame coverage. `frames.csv` retains all 24 chroma bins and assigns each timestamp the reference label at that instant (start inclusive, end exclusive). A blank label means no annotation covers the frame. `N` is an annotated no-chord label. `summary.json` records the counts.

The full CPU audit is complete. See the [P0 report](docs/p0/P0_REPORT.md) for data sources, exclusions, vocabulary and reproduction steps, and the [frozen song split](splits/billboard-v1.csv) for P1.

## P1 training

The first Kaggle baseline is complete: 57.11% whole-chord validation frame accuracy. See the [P1 report](docs/p1/P1_REPORT.md) for the verified results and rare-quality limitations. Follow [P1 instructions](docs/p1/P1_INSTRUCTION.md) and import [the Kaggle notebook](notebooks/p1/01_teacher_f.ipynb). Store each run under a new name in `runs/`.

## P2 oracle event teacher

The three-seed oracle-event comparison is verified: natural E averages 63.33% overall accuracy; the 25% mixture averages 60.58% overall accuracy and 7.88% rare macro recall. The report records precision and support limitations. See [P2 instructions](docs/p2/P2_INSTRUCTION.md), [P2 report](docs/p2/P2_REPORT.md) and [the oracle notebook](notebooks/p2/billboard/02_teacher_e_oracle.ipynb).

## Current stage B · Literature baselines and corpus generalization

New baseline work is separate from the historical P2 oracle-event experiments. Follow the [Stage B plan](docs/baselines/BASELINE_AND_CORPUS_PLAN.md), [baseline review](docs/baselines/FRAME_EVENT_BASELINE_REVIEW.md) and [research log](docs/baselines/BASELINE_RESEARCH_LOG.md). B0 defines protocols and compatibility, B1 measures single-corpus baselines, B2 tests cross-corpus transfer and multi-corpus training, and B3 consolidates teacher policies. Existing datasets, code, checkpoints and negative results are preserved; a planning reset does not erase previous validation exposure. The original P3/student milestones remain separate and have not been completed by this reorganization.

Local compatibility checks pass for author BTC and the TE-DS template. Follow [B0 BTC instructions](docs/baselines/B0_BTC_INSTRUCTION.md) and [B0 TE-DS instructions](docs/baselines/B0_TE_DS_INSTRUCTION.md) for source, vocabulary and train-only fitting evidence. The [BTC B1 protocol](docs/baselines/B1_BTC_PROTOCOL.md) and [B1 instructions](docs/baselines/B1_BTC_INSTRUCTION.md) define the implemented [b01 Kaggle notebook](notebooks/baselines/b01_btc_guitarset.ipynb). Its first T4 screening is independently verified: **17.89% validation Tetrads**, below the historical TCN control under different optimization budgets. Read the [B1 results](docs/baselines/B1_BTC_RESULTS.md) before another run. TE-DS uses a documented project grammar; its admission, fitting and first event B1 results are recorded below.

[B1.1, BTC global batch 16](docs/baselines/B1_1_BTC_OPTIMIZATION.md), using [b02_btc_guitarset_batch16.ipynb](notebooks/baselines/b02_btc_guitarset_batch16.ipynb), is verified on Kaggle: **24.08% validation Tetrads and 39.22% train Tetrads**, a 6.20-point validation gain over batch 128 for one seed. Both BTC runs use matching GuitarSet inputs and initialization. This is near the historical GuitarSet TCN's 24.45%, with different architecture/optimization budgets, and motivated B1.2 confirmation below. The old b01 remains the original condition.

[B1.2 paired seed confirmation](docs/baselines/B1_2_BTC_SEED_REPEATS.md), using [b03_btc_guitarset_seed_repeat.ipynb](notebooks/baselines/b03_btc_guitarset_seed_repeat.ipynb), is verified: batch 16 improves Tetrads on both new seeds, averaging **25.00% versus 17.32%** (+7.68 points). The descriptive three-seed result is **24.70% ± 0.53 points**, near the historical GuitarSet TCN's 24.67%. Keep batch 16 as the current BTC recipe; final teacher qualification remains pending; event-screening results are below.

[B0.1 TE-DS corpus admission](docs/baselines/B0_1_TE_DS_ADMISSION.md) audits all 500 GuitarSet development crops. The explicit unknown-289 interface retains **99.70% of train duration**, versus 20.44% with template-288 filtering, and passes native real-audio/full-model checks. The original 288-token checkpoint still replays exactly. Event B1 execution and its first verified result are recorded below.

[The verified SWD-only screen](docs/baselines/SWD_CORPUS_ADMISSION.md#verified-swd-result), using [b06_swd_fe.ipynb](notebooks/baselines/b06_swd_fe.ipynb), gives **47.32% Tetrads for BTC/F and 19.51% for TE-DS/E**. Fold 0 groups compositions (38 train / 10 validation recordings), seed 20261119. BTC selects/stops at epochs 37/47; TE-DS at 93/103. E scores all 66 audio crops, including two unencodable targets. CPU replay matches all frame decisions and event token sequences. Preserve the weak event/complex-quality result; this is not a five-fold, multi-corpus or final-teacher result.

[B0.2 unknown-aware fitting](docs/baselines/B0_2_TE_DS_UNKNOWN_FIT.md) passes both complete sequences at update 70 and preserves the original template checkpoint replay. The event B1 recipe and its first verified GPU result are recorded below.

[TE-DS event B1 results](docs/baselines/B1_TE_DS_RESULTS.md) are verified: **19.53% validation Tetrads**, versus same-seed BTC batch 16 at 24.08%. All 100 validation crops terminate naturally. The run reaches epoch 100 while token CE is still improving; it has not reached its patience limit. Preserve this event baseline and investigate budget/source-fit and free-running undersegmentation before teacher promotion or unchanged repeats. [b04](notebooks/baselines/b04_ted_guitarset.ipynb) retains the original condition.

[TE-DS B1.1 budget result](docs/baselines/B1_1_TE_DS_BUDGET.md#verified-gpu-result) is verified: **23.04% validation Tetrads**, +3.52 points over the exactly reproduced epoch-100 control. CE selects epoch 128; patience stops training at 138, leaving 200/300 explicitly unreached. It remains below same-seed BTC batch 16 (24.08%) and is a single-seed event candidate, not a final teacher. [b05](notebooks/baselines/b05_ted_budget300.ipynb) preserves the condition.

[SWD event diagnostics and verified LR comparison](docs/baselines/TE_DS_SWD_DIAGNOSTIC.md#verified-paired-gpu-result) retain the failed 1e-5 control (3/4 exact train sequences at 300 updates). In [b07](notebooks/baselines/b07_ted_swd_long_fit_lr.ipynb), LR 3e-5 reaches **4/4 at the first passing check, update 125**, with the same four crops and fresh initialization. CPU replay matches both GPU checkpoints. The matched [full-corpus b08 result](docs/baselines/TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) is negative: LR 3e-5 gives **17.20% validation Tetrads versus 19.51%** at 1e-5, despite slightly lower selected token CE. Retain the original full-SWD control; small-set fitting did not establish generalization.

[B2 frozen cross-corpus inference](docs/baselines/B2_CROSS_CORPUS.md) is verified for both families, seed 20261119. GuitarSet→SWD Tetrads is **22.29% for BTC/F and 4.46% for TE-DS/E**; SWD→GuitarSet is **17.42% and 1.95%**. Native diagonals remain 24.08/23.04% on GuitarSet and 47.32/19.51% on SWD. E severely undersegments foreign audio. No training or target normalization fitting occurs; reused development pools and the one-frame CPU/GPU BTC replay difference are explicit. A source-mixture training protocol remains the next separate experiment, not an established improvement.

[B2 mixed-source training](docs/baselines/B2_MIXTURE_INSTRUCTION.md) is implemented in [b09_fe_multicorpus.ipynb](notebooks/baselines/b09_fe_multicorpus.ipynb). It prepares eight fresh runs at seed 20261119: GuitarSet-only, SWD-only, 50/50 mixture and doubled-budget mixture for each family. BTC uses 2,000/4,000 updates; TE-DS 1,800/3,600. No early stopping. All arms share joint-development selection and report selected/terminal results separately on each corpus. The [verified GPU result](docs/baselines/B2_MIXTURE_INSTRUCTION.md#verified-gpu-results) gives F mixture B 23.44/48.57% Tetrads on GuitarSet/SWD versus native controls 22.20/48.60%; E mixture B gives 8.33/16.46% versus 10.23/17.25%. The doubled budget is a separate exposure/compute condition; BTC fails exact mixed-prefix reproduction. Preserve selected/terminal differences and the negative event result. Historical early-stopped runs remain context rather than matched controls.

[B3 component agreement](docs/baselines/B3_COMPONENT_AGREEMENT.md) is measured on the frozen mix-B pair without retraining. On GuitarSet, Triad-type agreement increases eligible coverage from 12.65% to 21.82%, with precision 97.06%→93.32%. SWD Extension agreement is dominated by `none` and offers no precision–coverage gain over F-only. Rare complete-chord correct acceptance remains zero. These are duration-based partial-label diagnostics, not calibrated confidence or a student result.

[Teacher E's mixed-source diagnosis](docs/baselines/TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md) keeps teacher research active before a student run. E emits one X event for 72/100 GuitarSet validation crops; only ten targets are entirely X. Its first Root takes the X path on 49/70 crops with supported initial chords, before any predicted chord history. Gold-prefix premature EOS occurs at 60.36%/46.27% of required GuitarSet/SWD continuation positions. Those read-only findings separate initial classification and continuation weaknesses; they do not modify the original models.

For the supervisor presentation, use the completed [teacher F/E report](docs/baselines/teacher-review/TEACHER_F_E_REPORT.md) and [literature comparison](docs/baselines/teacher-review/LITERATURE_COMPARISON.md). The [final bounded E result](docs/baselines/TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026) is verified: CE and free-running Tetrads select the same update-1,800 state, giving GuitarSet/SWD Tetrads 8.33%/16.46% and zero gain. All observed trajectory states and selected outputs reproduce the previous E mixture; its limitations remain. The teacher presentation snapshot is closed; student supervision and KD start after the presentation.

The [student supervision/KD draft](docs/student/STUDENT_SUPERVISION_DRAFT.md) proposes a compact BTC, a supervised/F-soft-KD pilot, and matched F-only/whole-chord/component hard-supervision controls. It separates compression from a later label-budget SSL study and carries forward teacher limitations. This is a discussion draft only; no student code, configuration, transfer labels or training run has been added.

## Project layout

| Path | Purpose |
|---|---|
| `docs/` | Markdown guides and written reports. |
| `reports/p0/` | Versioned P0 audit tables and summary. |
| `src/acr/` | Dataset readers, time alignment, label mapping, models, and evaluation. Add modules as each milestone begins. |
| `src/acr/data/`, `models/`, `training/`, `evaluation/` | Readers/datasets, model families, optimizer loops and scoring have separate ownership. |
| `src/acr/experiments/<id>/` | One package per live experiment, run as `python -m acr.experiments.<id>.<cmd>`. Closed-experiment code lives at tag `legacy/pre-refactor-2026-12-11`; see the [experiment registry](docs/EXPERIMENTS.md). |
| `notebooks/p0/`, `p1/`, `p2/` | Phase/corpus entry points; notebooks call package modules rather than duplicating implementations. |
| `notebooks/baselines/` | Stage B screening, starting with the BTC GuitarSet notebook. |
| `configs/p1/`, `p2/`, `baselines/`, `splits/` | Experiment settings grouped by stage; frozen song/player manifests remain in splits. |
| `data/raw/`, `data/processed/` | Original data and local caches. |
| `runs/<run_id>/` | Configuration, Git commit, data version, metrics, figures, and checkpoints for one run. |

Read [the structure guide](docs/architecture/PROJECT_STRUCTURE.md) for module ownership, migration and notebook verification. After installation, run commands from the repository root, for example `python -m acr.experiments.step0.run --help`. Every notebook pins the git tag it runs at (`REVISION`); the [experiment registry](docs/EXPERIMENTS.md) lists experiments, tags and revisions. Import updated notebooks into Kaggle; old saved drafts that pull `main` require updating. Historical run metadata and checkpoints are preserved rather than rewritten to appear current.

Kaggle setup also activates the source path in the running kernel after editable installation. If an older draft reports `No module named acr`, use the [kernel import fix](docs/baselines/B1_BTC_INSTRUCTION.md#fixing-a-missing-acr-import-in-an-existing-draft).

## Implementation milestones

1. **P0 · Data audit.** Pair annotations with `bothchroma.csv` by recording ID and timestamp. Plot one recording to check alignment before processing the corpus. Group duplicate songs and freeze the split. For each chord quality, count events, total duration, and distinct songs in the training set before augmentation. Use the audit to define the vocabulary and the criterion for rarity.
2. **P1 · Frame teacher F.** Overfit a small temporal convolutional network on a few training songs to check the pipeline. Then train on the labeled split and evaluate on unseen validation songs. Record per-quality scores and support, timelines, runtime, and memory use.
3. **P2 · Event teacher E with reference boundaries.** Train E with independent weights by averaging hidden features within each reference interval. At evaluation, aggregate F’s probabilities over the same intervals. For each quality and chord component, count where both teachers are correct, only F is correct, only E is correct, or both are wrong.
4. **P3 · Predicted boundaries.** Train E’s boundary head. Repeat the comparison using a fixed event-matching rule and measure any drop in performance from P2.
5. **Student experiments.** Compare S0 (human labels only), S1 (one teacher), S2 (two teachers agreeing on the whole chord), and S3 (agreement on individual components). Hold the labeling budget, dataset, and student capacity fixed. The primary metric is macro event recall across rare qualities, scored on complete chords. Selective knowledge distillation (S4) and encoder substitutions are optional experiments.

The music structure analysis (MSA) branch identifies practice sections independently of chord changes. The demo will identify whether each timeline comes from annotations or predictions.

## Commit conventions

Give each commit one verifiable purpose. Examples include `[DOCS] document the Billboard split protocol`, `[FEAT] align Billboard features for one recording`, and `[FIX] handle the final chord interval`. Record the commit ID for each experiment run.

## Documentation language

English is the primary language for project documentation. Place new documents under `docs/` and group them by topic as needed. Give Vietnamese translations the suffix `-VIE.md` and link them to the English original. Update both READMEs in the same commit when instructions or plans change.


The user-requested [B20 E encoder-warmup study](docs/baselines/E_ENCODER_WARMUP.md) now precedes student implementation: two fresh E runs on unchanged Billboard/GuitarSet/SWD NNLS24, comparing a 400-update sequence prefix with encoder-only frame supervision before the same 1,800 sequence updates. [Fresh-session notebook](notebooks/baselines/b20_e_encoder_warmup.ipynb), no previous ZIP Input required. Returned GPU results are [verified](docs/baselines/E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026): Billboard/SWD Tetrads +1.13/+1.33 points, GuitarSet −1.08, Billboard boundary F1 8.00% → 4.41%. The fixed screen fails; stop this E branch, preserve the frozen pair and return to student-protocol design. No B20 checkpoint promoted.


The [B21 boundary-aware E′ result](docs/baselines/E_SEGMENTAL.md#verified-gpu-result--9-december-2026) is verified: frame-flat / span-flat / span-factor Billboard Tetrads **50.50 / 48.25 / 44.96%**, final boundary F1 **32.62 / 39.67 / 38.58%**. Pooling trades recognition for timing; factorization adds no admitted gain. Both candidates fail the fixed screen, so B21 closes without promotion or an automatic rerun. [Audit](reports/baselines/e-segmental/result-verification.json), [reproducible notebook](notebooks/baselines/b21_e_segmental.ipynb). The subsequent [frozen-E selector qualification](docs/student/E_SELECTOR_QUALIFICATION.md) is complete: mean useful-mass gain+0.488 points, descriptive95% interval[+0.276,+0.710], below the prespecified+1-point cost gate. Keep selective training deferred; the next proposed study directly compares human-only, human+F, human+E and human+F+E on the same student. No further teacher optimization is required by this plan; the ordinary [S1 pilot](docs/student/S1_INSTRUCTION.md) is now implemented with local smoke proof; full CUDA training remains pending.


Student implementation now starts at [S1 hard transfer](docs/student/S1_INSTRUCTION.md): one compact BTC student architecture, four human/F/E/FE supervision controls, fresh **train-only** frozen B13 targets and annotation CE in every arm. [Kaggle notebook](notebooks/student/s01_hard_transfer.ipynb), one Kaggle-safe `s1-frozen-fe-teachers-v1.zip` Dataset Input (ZIP or expanded); the full original results archive has `#` paths and is not the recommended upload. Full:one seed,2000 updates per arm, no early stopping, Billboard operational selection;49 focused tests and actual CPU smoke pass. Student401,578 parameters. [Setup receipt](reports/student/s1-hard-transfer/setup-verification.json). Full S1 exports are audited: human/F/E/FE Billboard Tetrads **46.606/46.752/46.343/46.567%**; the fixed FE screen fails. [Audit](reports/student/s1-hard-transfer/result-verification.json), 56 related tests pass. No dual-teacher, soft-KD or independent-test benefit is established; the proposed next step is a no-training E21 supervision comparison before considering a new student protocol.
