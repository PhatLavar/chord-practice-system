# Project structure and refactor contract

Updated 11 December 2026 after refactor Phase 2 (steps 2a–2e). Live code on `main` serves only the experiments that are still open: Step 0, S2a and the next one, T1. Code for closed experiments was removed from `main` and is preserved at tag `legacy/pre-refactor-2026-12-11`. The registry of every experiment, its tag and its revision is [EXPERIMENTS.md](../EXPERIMENTS.md).

The refactor changes file ownership, imports and invocation. It does not change architectures, mathematical kernels, training hyperparameters, split membership or recorded results. Golden checks prove this for the live experiments (see "Verification" below).

## Source ownership

```text
src/acr/
  vocabulary.py          # Shared complete-chord vocabulary and decomposition; no data/model imports
  provenance.py          # Repository paths shared by current commands and historical run readers
  common/                # No research-layer dependencies
    io.py                # JSON/CSV reading and atomic writing
    hashing.py           # sha256_file, lf_sha256 (line-ending-normalized sources), model-state hashes
    archives.py          # Safe ZIP reading: member names, CRC, pinned manifests, safe extraction
  data/                  # Billboard/GuitarSet/SWD readers, caches, windows; S1/S2a student windows; clip_cache.py (F-AUX-v1 auxiliary clips)
  models/
    btc.py               # Project I/O for the pinned author BTC
    ted.py               # TE-DS loader; kept because hash-pinned recipe files import it
  decoding/
    hmm.py               # Fixed-penalty Viterbi on frame posteriors (moved from evaluation/hmm.py)
    smoothing.py         # Gaussian smoothing of posteriors, then argmax
  teachers/
    frame.py             # Frozen frame teacher F (B13 +Billboard BTC): restore bundle, predict, decode
  evaluation/
    metrics.py           # The one timeline scorer: mir_eval metrics, multi-tolerance boundaries, Seg
    quality.py           # Per-quality recall/precision of frame-aligned decisions
    agreement.py, btc.py, student.py
  training/
    loop.py              # Fixed-update helpers: source sampler, LR schedule, observation, completion
    btc.py, student.py   # BTC loop; S1 objective (kept: the S2a test proves arm a matches S1)
    pseudo.py            # S2a objective
    two_stream.py        # F-AUX-v1 loss: songs and extra windows, weighted separately
  verification/          # Generic checks for experiment verifiers
    archives.py          # Integrity of returned result archives and selected checkpoints
    identity.py          # Compare a local cache or run against pinned identities and hashes
    gates.py             # Paired bootstrap intervals for pooled per-song statistics
  experiments/
    step0/run.py         # Step 0 F + HMM control
    s2a/{targets,run}.py # S2a pseudo-label bank and student stages
    auxaudit/            # AUX-AUDIT-v1 to v4 auxiliary-data admission audit (run, probe, amend, pitch_check, note_range, aam_content, v2_audit, v2_pitch, v2_decide, v22_validation, v22_secd, v22_decide, v23_worlds, v23_notes, v23_decide, v3_common, v3_meters, v3_audit, v3_decide, v4_common, v4_data, v4_meters, v4_download, v4_audit, v4_decide); readers in data/auxaudit/
    f_aux/               # F-AUX-v1 and v2: teacher F with auxiliary clips; F-LEN-v1 and v2: training length (protocol, cache, check, run, score, confirm = F-AUX-v2 scorer, length = F-LEN-v1 scorer, length_v2 = F-LEN-v2 scorer, export, toy)
    f_aam/               # F-AAM-v1: AAM songs for teacher F (run = local data stage, mixes, labels, inputs = input ZIP and pins, score); training runs through f_aux/run.py with configs/teachers/f-aam-v1.json. Notebook t06, receipts in reports/teachers/f-aam-v1/
    f_rwc/               # F-RWC-v1: RWC-Pop for teacher F (run = local data stage and pins, relabel = second label reader, equal_count, score); training runs through f_aux/run.py with configs/teachers/f-rwc-v1.json. Notebook t07, receipt in reports/teachers/f-rwc-v1/
    f_mix/               # F-MIX-v1: songs, songs + RWC, or songs + RWC + BPSD for teacher F (run = local data stage and pins, relabel = second BPSD label reader, draws = BPSD by work and length, score); training runs through f_aux/run.py with configs/teachers/f-mix-v1.json. Notebook t08, receipts in reports/teachers/f-mix-v1/
    f_pop/               # F-POP-v1: POP909-CL, rendered to audio, as a first phase for teacher F (run = local data stage, labels, relabel = second label reader, render, pins, draws, rare = rare types, score); training runs through f_aux/run.py with configs/teachers/f-pop-v1.json. Notebook t09, receipts in reports/teachers/f-pop-v1/
    t10/                 # T10: may the F named by F-POP-v1 replace the frozen F + HMM teacher? (candidate = name and pin it, sources, rules, scoring, sealed = access to the 111 test songs, run, export), CPU only, config configs/teachers/t10-teacher-replacement-v1.json. No notebook, not run yet
  vendor/btc/            # Pinned upstream code and MIT/provenance files, unchanged
tools/verify_structure.py  # The only tool left in tools/
```

Layering rules:

- `common/` imports nothing from the research layers.
- `data/` and `models/` must not import `acr.training`; `tests/test_repository_layout.py` checks this.
- Scoring lives in `evaluation/metrics.py` only. Do not write another mir_eval or boundary scorer inside an experiment.
- Decoders (`decoding/`) and frozen teachers (`teachers/`) never read reference labels at inference.
- Package `__init__.py` files mark boundaries and do not eagerly import GPU or audio dependencies.

### Hash-pinned data-recipe files stay byte-identical

Cache and bank identities hash some source files. If those bytes change, existing caches and banks no longer validate. The 2d–2e receipt confirms these files are unchanged: `src/acr/data/chroma.py`, `nnls.py`, `swd.py`, `swd_cache.py`, `event_tokens.py`, `billboard/admission.py`, `guitarset/cqt.py`, `guitarset/labels.py`, `guitarset/event_crops.py`, `guitarset/ted_cache.py` and `src/acr/models/ted.py` ([receipt](../../reports/refactor/phase2-de/setup-verification.json), key `frozen_data_recipe_files_unchanged`). Do not reformat, rename or "clean up" these files. A change to one of them needs a new cache identity, which means a new run identity. The S2a bank also hashes its own `IDENTITY_FILES` (see `src/acr/experiments/s2a/targets.py`). Banks built before the refactor validate only at tag `exp/s2a-pseudo-labels-v1`.

## Experiment packages

Each live experiment is a package `src/acr/experiments/<id>/` with one module per command. Possible modules are `plan`, `targets`, `run` and `verify`; every package has at least `run.py`, which a layout test enforces. Run from the repository root:

```powershell
.venv/Scripts/python.exe -m acr.experiments.step0.run --output <fresh folder>
.venv/Scripts/python.exe -m acr.experiments.s2a.targets --stage generate ...
.venv/Scripts/python.exe -m acr.experiments.s2a.run --stage train ...
```

Experiment modules compose the shared library (`teachers`, `decoding`, `evaluation.metrics`, `training.loop`, `verification`). They do not copy its functions. A verifier for a new experiment lives in `experiments/<id>/verify.py` and uses `acr.verification`.

### Adding a new experiment

A new experiment consists of:

1. a config `configs/<stage>/<id>.json` holding the locked protocol;
2. a package `src/acr/experiments/<id>/` with its tests;
3. a notebook `notebooks/<stage>/<id>_*.ipynb` whose `REVISION` is the experiment's `exp/` tag (only when it needs Kaggle; CPU-only experiments have no notebook);
4. an instruction document, English plus `-VIE.md`;
5. a row in [EXPERIMENTS.md](../EXPERIMENTS.md).

Naming: new IDs use a zero-padded stage prefix, `t01-…` for teacher studies and `s02a-…` for student studies. The tag is `exp/<id>-v<N>`. It is created on the commit the notebook pins, and it is never moved; a changed condition needs a new run identity and a new tag. Older IDs (`b13`, `b21`, `s1`, `step0`) keep their names.

## Notebooks pinned to tags

Every notebook's setup cell sets `REVISION = "<tag>"`, runs `git fetch --tags origin` and `git checkout --detach REVISION`, and prints the revision. It no longer pulls `main`. Refactoring `main` therefore cannot break a notebook. The notebooks pin these tags:

| Notebooks | `REVISION` |
|---|---|
| p0, p1, p2, b01–b21, s01 | `legacy/pre-refactor-2026-12-11` (`8764dd1`) |
| s02a | `exp/s2a-pseudo-labels-v1` (`3208916`) |
| t02 (teachers) | `exp/f-aux-v1` (`c1bc9d6`) |
| t03 (teachers) | `exp/f-aux-v2` (`5202669`) |
| t04 (teachers) | `exp/f-len-v1` (`ce12cf3`) |
| t05 (teachers) | `exp/f-len-v2` (`94ce7f7`) |
| t06 (teachers) | `exp/f-aam-v1` (`582acfc`); its data stage ran locally at `exp/f-aam-v1-data` (`2b6d11f`) |
| t07 (teachers) | `exp/f-rwc-v1` (`ccb89e0`); its data stage ran locally at `e7bdae6` |
| t08 (teachers) | `exp/f-mix-v1` (`21090b4`); its data stage ran locally at `045d3b4` |
| t09 (teachers) | `exp/f-pop-v1`; its data stage ran locally at `exp/f-pop-v1-data` (`88972f9`) |
| a01 (auxaudit) | `exp/aux-audit-v1` (`f7a54a4`); superseded: A7 moved to a02 (v1.1 D5), do not run a01 |
| a02 (auxaudit) | `exp/aux-audit-v1.1` (`9ec2d58`); use the notebook on `main` (setup cell fixed in `ec32f44`, tag not moved) |
| a03 (auxaudit) | `exp/aux-audit-v2` (`e3196b8`); use the notebook on `main` (manifest hash added in `ed7c6c1`, tag not moved) |

`tools/verify_structure.py` (static check) and `tests/test_notebook_setup.py` require exactly one `REVISION` per notebook. They also check that every `acr` module and `tools/` script the notebook calls exists at that tag (`git ls-tree`). Setup still installs the package editable and activates `src` in the running kernel with `site.addsitedir`, because a running kernel does not re-read a new `.pth`. See [notebooks/README.md](../../notebooks/README.md).

## Reproducing a retired experiment

Closed-experiment code is not on `main`. Every removed path and its blob/sha256 at the legacy tag is listed in [removed-files.json](../../reports/refactor/phase2-de/removed-files.json). Old documents link to it with GitHub permalinks of the form `https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/<path>`. To run it locally, check out the tag in a separate worktree. Do not check out the tag in the main checkout:

```powershell
git fetch --tags origin
git worktree add ../cps-legacy legacy/pre-refactor-2026-12-11
cd ../cps-legacy
$env:PYTHONPATH = "src"   # put the worktree's src ahead of the editable main install
<path-to-main>/.venv/Scripts/python.exe -m <legacy module> ...
```

Write outputs to a fresh folder. Remove the worktree afterwards with `git worktree remove ../cps-legacy`. On Kaggle, the pinned notebook already does the equivalent. Status: this recipe is documented but not yet exercised. The legacy worktree smoke is NOT verified (see the 2d–2e receipt).

## Experiments, instructions and evidence

```text
configs/{p1,p2,baselines,student,teachers}/   # Locked protocols; never edited after a run
notebooks/{p0,p1,p2/...,baselines,student,teachers}/
docs/
  EXPERIMENTS.md         # Registry: id, status, config, notebook, doc, report, tag, revision
  architecture/          # This guide
  evaluation/, p0/, p1/, p2/, baselines/, student/, teachers/
  report/                # Specialized-project report outline (English + -VIE.md); outline only, no results of its own
reports/                 # Versioned machine evidence, grouped by experiment
  refactor/phase2-abc/, refactor/phase2-de/   # Refactor receipts
data/{raw,processed}/    # Local sources/caches, ignored by Git
runs/                    # Local immutable run artifacts, ignored by Git
```

Configs, notebooks, reports and documents of closed experiments stay on `main` as evidence. Historical report JSON/CSV, split manifests and recorded hashes are never rewritten. In historical documents, only the link targets to removed files were changed, to tag permalinks; links to moved files were changed to their new location. The earlier 28 November 2026 migration map remains in [structure-migration.json](../../reports/maintenance/structure-migration.json) and [structure-verification.json](../../reports/maintenance/structure-verification.json).

## Python readability

Use four-space indentation, spaces around operators and after commas, and one statement per line. Expand inline if/else/raise/continue bodies. Inside functions, separate meaningful steps with a blank line. Wrap long expressions instead of compressing them. Black settings in `pyproject.toml` set a 100-character line and Python 3.11 syntax, and exclude pinned vendor code. Run `python -m black src/acr tests tools` (`--check` to check only), but never on the hash-pinned recipe files listed above.

## Install and verify

From the repository root:

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-audio.txt
.venv/Scripts/python.exe -m pip install --no-deps -e .
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe tools/verify_structure.py
```

Use `requirements.txt` instead of `requirements-audio.txt` when audio processing is unnecessary. The static check compiles every notebook's code cells. It also checks each notebook's `REVISION` and modules at that tag, current config references and local Markdown links in `README.md`, `docs/` and `notebooks/`. `tools/verify_structure.py --smoke` executes smoke notebook cells against the working tree. Since the T1 implementation (`4e78cb2`) it skips, with a message, every notebook pinned to a legacy tag, because those modules exist only at that tag; currently all 5 smoke notebooks are legacy-pinned, so nothing is executed and the check passes. Running a legacy notebook requires its tag (see the legacy worktree recipe above).

Refactor golden checks were run after each step:

- Step 0 re-run gives byte-identical `summary.json` and `recordings.csv`.
- The regenerated S2a bank matches 146/146 `.npz` files byte for byte.
- S2a smoke comparison rows are equal.

Evidence: [phase 2a–2c](../../reports/refactor/phase2-abc/setup-verification.json) and [phase 2d–2e](../../reports/refactor/phase2-de/setup-verification.json). These are CPU checks, not Kaggle runs.
