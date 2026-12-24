# Experiment registry

One row per experiment identity. Code for closed experiments was removed from `main` on
2026-12-11 and is preserved at tag `legacy/pre-refactor-2026-12-11`; every notebook pins the
tag it must run at (`REVISION` in its setup cell). Live experiments are packages
`src/acr/experiments/<id>/`, run from the repository root as `python -m acr.experiments.<id>.<cmd>`.
Layout, naming, the rule for adding an experiment and how to reproduce a retired one from its
tag: [project structure](architecture/PROJECT_STRUCTURE.md). Notebook pinning: [notebooks/README.md](../notebooks/README.md).

Status words follow the project rules: proposed, implemented, locally checked, user running,
received, verified, deferred.

| ID | Protocol | Status | Config | Notebook | Document | Report | Code tag | Original revision |
|---|---|---|---|---|---|---|---|---|
| `b13` | `b5-three-corpus-nnls1-v1` | verified, closed | [billboard-mixture.json](../configs/baselines/billboard-mixture.json) | [b13](../notebooks/baselines/b13_billboard_chroma_fe.ipynb) | [instruction](baselines/BILLBOARD_MIXTURE_INSTRUCTION.md) | [billboard-mixture](../reports/baselines/billboard-mixture) | `legacy/pre-refactor-2026-12-11` | `d46707d` (verified run) |
| `b21` | `b21-boundary-segmental-chroma-v1` | verified; development screen failed, closed | [e-segmental.json](../configs/baselines/e-segmental.json) | [b21](../notebooks/baselines/b21_e_segmental.ipynb) | [E segmental](baselines/E_SEGMENTAL.md) | [e-segmental](../reports/baselines/e-segmental) | `legacy/pre-refactor-2026-12-11` | `ae0c8db` (verified run) |
| `s1` | `s1-frozen-frame-event-hard-transfer-v1` | verified; FE improvement screen failed, closed | [s1-hard-transfer.json](../configs/student/s1-hard-transfer.json) | [s01](../notebooks/student/s01_hard_transfer.ipynb) | [S1](student/S1_INSTRUCTION.md) | [s1-hard-transfer](../reports/student/s1-hard-transfer) | `legacy/pre-refactor-2026-12-11` | `421d83d` (verified run) |
| `step0` | `step0-f-hmm-control-v1` | verified (CPU, no Kaggle step) | [step0-f-hmm-control.json](../configs/baselines/step0-f-hmm-control.json) | none (CPU only) | [Step 0](baselines/STEP0_F_HMM_CONTROL.md) | [step0-f-hmm-control](../reports/baselines/step0-f-hmm-control) | `exp/step0-f-hmm-control-v1`; live as `acr.experiments.step0` | `9b62336` (verified run) |
| `s2a` | `s2a-segment-structured-pseudo-labels-v1` | verified; PARTIAL on exposed Billboard dev (3 seeds); Billboard test scored once as `s2a-billboard-test-once-v1` (next row) | [s2a-pseudo-labels.json](../configs/student/s2a-pseudo-labels.json) | [s02a](../notebooks/student/s02a_pseudo_labels.ipynb) | [S2a](student/S2A_INSTRUCTION.md) | [s2a-pseudo-labels](../reports/student/s2a-pseudo-labels) | `exp/s2a-pseudo-labels-v1`; live as `acr.experiments.s2a` | `3208916` (run revision), `5887ca5` (verifier), `e2c34cb` (verification), `4e9413d` (independent verification) |
| `s2a` (test) | `s2a-billboard-test-once-v1` | verified; CONFIRMED on held-out Billboard test (111, one shot, 3 seeds; primary b − a +1.63 Tetrads, 3/3) | [s2a-test-scoring.json](../configs/student/s2a-test-scoring.json) | none (CPU only) | [S2a section 7](student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026) | [s2a-pseudo-labels/test](../reports/student/s2a-pseudo-labels/test) | none; live as `acr.experiments.s2a.heldout` | `aaaa6ea` (implementation), `6647e0d` (run outputs), `66740e7` (verification) |
| `auxaudit` | `aux-audit-v1` | implemented, locally checked; A0–A6 run (AAM A4 MASK; jazznet REJECT at A5; Guitar-TECHS REJECT at A4), not verified. A7 moved to a02 (v1.1 D5): AAM A7 PASS, verified; A8 replaced by v1.2.1. AAM A4 is superseded by v1.2.2 (no mask). Do not run a01 | [aux-audit-v1.json](../configs/auxaudit/aux-audit-v1.json) | [a01](../notebooks/auxaudit/a01_aux_nnls_probe.ipynb) (A7 NNLS probe, Kaggle CPU) | [AUX-AUDIT-v1](baselines/AUX_AUDIT_V1.md) | [aux-audit](../reports/aux-audit) | `exp/aux-audit-v1`; live as `acr.experiments.auxaudit` | `f7a54a4` (implementation and A0–A6 run) |
| `auxaudit` (v1.1) | `aux-audit-v1.1` (post-hoc amendment of `aux-audit-v1`) | joint A7 PASS for AAM and jazznet (verified); A8 replaced by v1.2.1. A0–A6: jazznet pass (verified with v1.2.1); Guitar-TECHS REJECT at A5′ (locally checked, not verified); AAM C1a identical to v1 | [aux-audit-v1.1.json](../configs/auxaudit/aux-audit-v1.1.json) | [a02](../notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb) (joint A7 NNLS probe, Kaggle CPU; use the copy on `main`, the one at the tag fails in setup) | [AUX-AUDIT-v1.1](baselines/AUX_AUDIT_V1_1.md) | [aux-audit-v1.1](../reports/aux-audit-v1.1) | `exp/aux-audit-v1.1`; live as `acr.experiments.auxaudit` | `9ec2d58` (implementation and A0–A6 run); `ec32f44` (a02 setup fix); `6bc0af8` (A7 merge) |
| `auxaudit` (v1.2) | `aux-audit-v1.2` (replaces A8 listening with an automated pitch check) | stopped before its gate: assumption W2 failed (jazznet MIDI goes up to 133); superseded by v1.2.1 | [aux-audit-v1.2.json](../configs/auxaudit/aux-audit-v1.2.json) | none (CPU only) | [AUX-AUDIT-v1.2](baselines/AUX_AUDIT_V1_2.md) | [aux-audit-v1.2](../reports/aux-audit-v1.2) | none | `768080e` (implementation) |
| `auxaudit` (v1.2.1) | `aux-audit-v1.2.1` (note-range amendment of `aux-audit-v1.2`) | verified; A8 PASS for AAM (94.88%) and jazznet (99.88%). jazznet ADMIT-WITH-MASK, candidate; AAM decided in v1.2.2 | [aux-audit-v1.2.1.json](../configs/auxaudit/aux-audit-v1.2.1.json) | none (CPU only) | [AUX-AUDIT-v1.2](baselines/AUX_AUDIT_V1_2.md) | [aux-audit-v1.2.1](../reports/aux-audit-v1.2.1) | `exp/aux-audit-v1.2.1`; live as `acr.experiments.auxaudit` | `768080e` (implementation), `32e12a4` (run outputs) |
| `auxaudit` (v1.2.2) | `aux-audit-v1.2.2` (AAM A4 correction: skips Demo mixdowns, no rule changed) | verified; AAM A4 81.60% fit, 0.10% hidden, no mask. AAM ADMIT, full maj/min labels, candidate | [aux-audit-v1.2.2.json](../configs/auxaudit/aux-audit-v1.2.2.json) | none (CPU only) | [AUX-AUDIT-v1.2, section 4](baselines/AUX_AUDIT_V1_2.md#4-aam-an-error-in-a4) | [aux-audit-v1.2.2](../reports/aux-audit-v1.2.2) | `exp/aux-audit-v1.2.2`; live as `acr.experiments.auxaudit` | `3194040` (implementation), `494e6a7` (run outputs) |
| `auxaudit` (v2) | `aux-audit-v2` with amendment v2.1 (SECD strict, isolated-guitar-chords) | verified, including A7 (10/10 each). isolated-guitar-chords ADMIT-WITH-MASK, candidate, train side only; SECD INCONCLUSIVE (K4 invalid), superseded by v2.2 | [aux-audit-v2.json](../configs/auxaudit/aux-audit-v2.json) | [a03](../notebooks/auxaudit/a03_aux_nnls_probe_v2.ipynb) (A7 NNLS probe, Kaggle CPU; use the copy on `main`) | [AUX-AUDIT-v2](baselines/AUX_AUDIT_V2.md) | [aux-audit-v2](../reports/aux-audit-v2) | `exp/aux-audit-v2`; live as `acr.experiments.auxaudit` | `e3196b8` (implementation), `2716ccd` (run outputs), `ed7c6c1` (a03 manifest hash), `e64f826` (A7 import) |
| `auxaudit` (v2.2) | `aux-audit-v2.2` (SECD strict re-audit: note-based tuning, 0.50 s cap) | verified; SECD ADMIT-WITH-MASK, candidate, train side only. Open: clips with mis-pitched source notes (510 of 10,727) | [aux-audit-v2.2.json](../configs/auxaudit/aux-audit-v2.2.json) | none (CPU only; A7 carried from v2) | [AUX-AUDIT-v2.2](baselines/AUX_AUDIT_V2_2.md) | [aux-audit-v2.2](../reports/aux-audit-v2.2) | `exp/aux-audit-v2.2`; live as `acr.experiments.auxaudit` | `709b975` (implementation), `4427855` (validation, cap choice), `8521fd7` (confirmation, decision) |
| `t01` | `t01-frozen-teacher-baseline-v1` | verified (CPU, no Kaggle step); KEEP-HMM on Billboard test (one shot) | [t01-frozen-teacher-baseline.json](../configs/teachers/t01-frozen-teacher-baseline.json) | none (CPU only) | [T1](teachers/T1_FROZEN_TEACHER_BASELINE.md) | [t01-frozen-teacher-baseline](../reports/teachers/t01-frozen-teacher-baseline) | none; live as `acr.experiments.t01` | `4e78cb2` (implementation), `8e7bf61` (run outputs), `6c17fda` (verification) |

## Live commands

| ID | Command | Purpose |
|---|---|---|
| `step0` | `python -m acr.experiments.step0.run --output <fresh folder>` | Re-run the Step 0 analysis (CPU) |
| `t01` | `python -m acr.experiments.t01.run --accept-content-equivalent-cache` | The single T1 run (CPU). Refuses to start if `test-ledger.json` or the test cache already exists; a re-run needs a new run ID |
| `s2a` | `python -m acr.experiments.s2a.targets --stage generate\|package ...` | Build or package the train-only pseudo-label bank |
| `s2a` | `python -m acr.experiments.s2a.run --stage profile\|train\|hmm ...` | One isolated S2a stage; the notebook runs these at its pinned tag |
| `s2a` | `python -m acr.experiments.s2a.verify --results runs/imports/s2a-pseudo-labels-results.zip --checkpoints runs/imports/s2a-pseudo-labels-results-checkpoints.zip --output <fresh receipt path>` | Verify the returned S2a ZIPs against the locked gate (CPU rescoring). Refuses to overwrite a receipt; exit 0 only on `passed`; `--smoke` for a smoke export |
| `s2a` | `python -m acr.experiments.s2a.heldout` | The single one-shot Billboard test scoring of S2a (CPU), run at `aaaa6ea`. Refuses to start once `reports/student/s2a-pseudo-labels/test/test-ledger.json` exists (preflight raises `TestAlreadyOpened`); a re-run needs a new run ID |
| `auxaudit` | `python -I -m acr.experiments.auxaudit.run --stage audit --dataset aam\|jazznet\|guitar-techs` | Run checks A0–A6 for one dataset (CPU); data in ignored `data/raw/aux/<ds>/` |
| `auxaudit` | `python -I -m acr.experiments.auxaudit.run --stage package --output runs/exports/aux-audit-v1-nnls-probe.zip` | Package the A7 NNLS probe Input for Kaggle |
| `auxaudit` (v1.1) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage audit --dataset jazznet\|guitar-techs\|aam` | Run the v1.1 checks (jazznet, Guitar-TECHS) or the AAM C1a report (CPU) |
| `auxaudit` (v1.1) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage package --output runs/exports/aux-audit-v1.1-nnls-probe.zip` | Package the joint A7 Input; refuses to overwrite |
| `auxaudit` (v1.1) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage session` | Build the joint A8 listening session; refuses to overwrite. Retired: v1.2.1 replaced listening |
| `auxaudit` (v1.1) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage merge --results <results zip>` | Merge the returned A7 results ZIP after its pins are checked; refuses to overwrite a different result. The A8 rerun is retired: v1.2.1 replaced listening |
| `auxaudit` (v1.2.1) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.2.1.json --stage pitch-count\|pitch-smoke\|pitch` | Automated A8 (CPU): range-exclusion counts; time and shapes only; controls and gates. `pitch` needs the tag |
| `auxaudit` (v1.2.2) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.2.2.json --stage aam-content` | Corrected AAM A4 (CPU); needs the tag |
| `auxaudit` (v2) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v2.json --stage v2-import --results <results zip>` | Import the returned A7 results ZIP; the other `v2-*` stages are listed in `run.py` |
| `auxaudit` (v2.2) | `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v2.2.json --stage v22-jazznet\|v22-strings\|v22-development\|v22-confirmation\|v22-decide` | SECD re-audit stages, in this order (CPU); need the tag |

The S2a notebook runs `python -m acr.experiments.s2a` at tag `exp/s2a-pseudo-labels-v1`, where
S2a was still a single module. Banks and results produced there validate only at that tag.

## Shared library used by live experiments

| Package | Role |
|---|---|
| `acr.common` | JSON IO, hashing, safe archives |
| `acr.data` | Billboard/GuitarSet/SWD caches and loaders (recipe files are hash-pinned in cache identities and must stay byte-identical) |
| `acr.decoding` | Viterbi with a change penalty, Gaussian smoothing |
| `acr.teachers.frame` | Frozen F teacher: restore, predict, decode |
| `acr.evaluation` | `metrics` (mir_eval timelines, boundaries, segmentation), `quality`, `agreement`, `btc`, `student` |
| `acr.training` | BTC student loop, S1/S2a objectives, `loop` (sampling, schedule, observation) |
| `acr.verification` | Archive integrity, identity pins, paired-bootstrap intervals for verifiers |
