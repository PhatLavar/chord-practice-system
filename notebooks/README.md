# Notebook entry points

[b13 shared-chroma Billboard controls](baselines/b13_billboard_chroma_fe.ipynb) are complete and audited; see [English](../docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b13-gpu-result--7-december-2026) and [Vietnamese](../docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#kết-quả-gpu-b13-đã-kiểm-chứng--7122026) results. Fixed-compute Billboard addition gains on Billboard but has corpus-specific regressions and weak E behavior. All endpoints independently rescore; selected CPU samples match. No next GPU notebook or student run is scheduled by this review.

The newest frontend study is [b11 CQT/chroma for F/E](baselines/b11_cqt_chroma_fe.ipynb), with [English](../docs/baselines/FRONTEND_COMPARISON_INSTRUCTION.md) and [Vietnamese](../docs/baselines/FRONTEND_COMPARISON_INSTRUCTION-VIE.md) instructions. Four fresh mixture-B runs compare native CQT with author NNLS-24; no Billboard or student. The one-seed result is verified: chroma improves selected Tetrads on both corpora for F/E, with weak event/rare-quality results and segmentation tradeoffs retained. See the instructions for independent scoring and checkpoint replay. The next entry point is [b12 paired seed confirmation](baselines/b12_cqt_chroma_fe_seed_repeat.ipynb), with [English](../docs/baselines/FRONTEND_REPEAT_INSTRUCTION.md) and [Vietnamese](../docs/baselines/FRONTEND_REPEAT_INSTRUCTION-VIE.md) instructions: seeds 20261120/20261121, eight fresh full runs. The imported GPU repeats are audited and independently rescored; see the instructions for three-seed results and checkpoint replay. F gains repeat on both corpora; E gains are inconsistent per corpus. Auxiliary datasets remain deferred.

Notebooks are grouped by phase and source. Import the desired file into Kaggle and run cells in order; use the current file rather than an old saved draft with flat script paths.

| Folder | Role |
|---|---|
| p0/ | Initial Billboard audit and timeline visualization |
| p1/ | Historical frame-teacher baselines/ablations |
| p2/billboard/ | Oracle event teacher and sampling/seed studies |
| p2/jaah/ | Auxiliary-source F/E experiments |
| p2/guitarset/ | Audio CQT, player split, augmentation and repeats |
| baselines/ | Stage B literature-baseline screening |

The latest historical repeat notebook is [02k](p2/guitarset/02k_guitarset_transposition_repeats.ipynb); its results are already verified. Current Stage B uses [b01 BTC](baselines/b01_btc_guitarset.ipynb): CPU smoke, GPU profile, one-seed GuitarSet screening and export. Read [B1 instructions](../docs/baselines/B1_BTC_INSTRUCTION.md) before running it; GPU/full-screening results do not exist yet. See [the structure guide](../docs/architecture/PROJECT_STRUCTURE.md) and [Stage B plan](../docs/baselines/BASELINE_AND_CORPUS_PLAN.md).

Setup pulls current source, installs the acr package and activates project/src in the already running notebook kernel. The explicit activation is needed because a newly installed editable .pth is not automatically re-read in that process. Setup prints the imported package path; CLI subprocesses continue to use the installed package. Project CLI calls use python -m acr..., while reusable implementations stay under src/acr/. Historical run data/config hashes are not rewritten during the file migration. Existing saved Kaggle drafts need updated cells; see the [live-kernel import fix](../docs/baselines/B1_BTC_INSTRUCTION.md#fixing-a-missing-acr-import-in-an-existing-draft).
