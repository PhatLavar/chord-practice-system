# S2b sketch: CC-licensed pseudo-label pool, domain and scale

**Status: SKETCH, not locked; S2b not authorized; no download, training or lock performed (2026-12-13, requested by PhatLavar).** **D1 decided by PhatLavar on 2026-12-13: S2b is deferred to the graduation thesis; still not authorized to start; D2–D10 remain open.**

[Vietnamese](S2B_SKETCH-VIE.md) (complete companion).

This document preserves, in a tracked file, the S2b sketch written by the protocol-designer stage on 2026-12-13 as input for Chapter 7 of the [report outline](../report/REPORT_OUTLINE.md). The source handoff (`.claude/handoff/01-protocol-designer.md`, first line "SKETCH — not for lock; S2b not authorized") is gitignored and temporary (project rule 20: handoff notes are not evidence). Its sha256 at the time of recording was `1ed78e2b7ad38021237a2ee9427b7a0916d4ddd0c9adcb1fef7ea1cb5774794e`.

**Not a locked protocol note.** The T1, S2a and S2a-test configs record `.claude/handoff/01-protocol-designer.md` as their protocol note path (`configs/teachers/t01-frozen-teacher-baseline.json`, `configs/student/s2a-pseudo-labels.json`, `configs/student/s2a-test-scoring.json`; the last pins sha256 `8f9eb0d1…9f27`). This sketch was written later at the same path. It is **not** any of those locked notes, and its hash differs.

Nothing here authorizes a download, training, a split change or a test read. It is not a draft for lock. Every number below comes from the sketch; numbers the sketch marks as estimates or unverified keep that label. This document adds no conclusion.

## 1. Questions and anti-claims

S2a established one thing: frozen-F argmax pseudo-labels on 146 Billboard `train_hidden` songs (9.00 h) improve the student. Billboard test b − a = +1.63 Tetrads, 3/3 seeds, CONFIRMED ([S2a §7](S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026)). Segment-structured labels did not beat argmax (d − b = −0.22 on dev, −0.31 on test). S2b asks only questions that this evidence raises:

- **Q1 (domain).** Does the b − a gain survive when the unlabeled pool is CC-licensed web audio instead of Billboard? At equal pool size, is CC worse than, equal to or better than Billboard?
- **Q2 (scale).** At a fixed training budget, does the gain change as the CC pool grows over a 16× range?
- **Q3 (budget, secondary).** If Q2 is flat, is the student limited by compute rather than by data?

Anti-claims to rule out:

- "More data helps" could be **more training**. A bigger pool at a larger budget confounds data with updates, and S1/S2a selected the 2,000-update cap (A7), so the students may be undertrained.
- "CC is as good as Billboard" could be **domain-irrelevance of a small effect**: a null at a ±0.3 margin is not equivalence.
- Overlap or leakage: CC covers of Billboard songs, or CC recordings of the Winterreise songs in SWD.

## 2. Prior evidence (no closed branch re-proposed)

| Item | Source | Bearing on S2b |
|---|---|---|
| S2a dev PARTIAL; test CONFIRMED b − a | [S2a §6–7](S2A_INSTRUCTION.md) | Motivates Q1 and Q2; gives the a/b recipe |
| Segment-structure claim rejected on dev and test | same, §6–7 | Drop d and c by default (D7) |
| S2a outcome text: "about 0.7% of Phan et al.'s scale"; decision 1: S2b needs separate download approval; decision 8: NC licence deferred | same, §1 | This sketch answers decision 8 with a recommendation only |
| T1 D2: learned transition matrix (H3) deferred to the thesis | [T1](../teachers/T1_FROZEN_TEACHER_BASELINE.md) | Out of scope for S2b (teacher change) |
| T1 D4: GuitarSet player 04 test protected, unscored | same | An evaluation option (D2) |
| Step 0 proposed a CC-licensed unlabeled source | [Step 0 §4](../baselines/STEP0_F_HMM_CONTROL.md) | Origin of the S2b idea |
| Phan et al. use FMA (~100k 30-s clips), MAESTRO and DALI, "over 1,000 hours"; their Table 1 varies the source mix, not the hours of one source | arXiv 2602.19778 (HTML, partly read) | A clean single-source scale curve is not in that paper (novelty NOT checked beyond it) |

## 3. Data

### 3.1 Candidate CC sources and licences (URLs read by the sketch on 2026-12-13)

| Source | URL | Audio licence | Size and form | Issues |
|---|---|---|---|---|
| **FMA** (Defferrard et al.) | https://github.com/mdeff/fma ; paper https://arxiv.org/abs/1612.01840 | Per track, "the license chosen by the artist". Metadata CC BY 4.0, code MIT; "meant for research purposes" | fma_large: 106,574 30-s clips, 93 GiB. fma_full: same tracks untrimmed, 879 GiB, about 8,100 h | Mostly NC/ND (below). The official fma_full is one archive, so subset access needs a mirror or range reads (blocker B3) |
| FMA full, third-party mirror card | https://huggingface.co/datasets/benjamin-paine/free-music-archive-full | Per-licence duration table (third party, NOT verified against the official `tracks.csv`) | 106,199 untrimmed tracks, 8,104 h; card says 524 or 593 GB (inconsistent) | Mirror provenance is not FMA's own |
| **MTG-Jamendo** | https://github.com/MTG/mtg-jamendo-dataset | Audio: "Creative Commons licenses, see individual licenses"; metadata CC BY-NC-SA 4.0; the dataset is "made available solely for non-commercial research and academic use" | 55,525 full tracks; raw_30s audio 508 GB (156 GB low-bitrate) | A dataset-level NC restriction applies regardless of track licence. The per-track licence file could not be fetched (404) |
| Jamendo API v3 | https://developer.jamendo.com/v3.0/tracks | Per track (`license_ccurl`); filters `ccnc`, `ccnd`, `ccsa`; `audiodownload_allowed` per track | Per-track download, so a subset is easy | Needs a `client_id`; the API Terms of Use were NOT read |

FMA full licence mix (mirror card, **NOT verified**): CC BY (all versions) about 497 h, CC BY-SA about 182 h, CC0 10.5 h, so about **690 h without NC or ND**. NC variants are about 7,300 h and ND-only variants about 64 h. The largest rows are BY-NC-SA 3.0 (34.2%) and BY-NC-ND 3.0 (28.3%).

**NC/ND flags (from the sketch; not legal advice).** The thesis is academic, so NC terms plausibly permit the research use. The project's application, however, is a practice system, and whether trained weights inherit NC or ND terms is legally unsettled. ND adds a question: are chroma features or pseudo-labels "adaptations"?

**Licence recommendation (sketch, not legal advice).** Use only CC BY, CC BY-SA and CC0 tracks. That leaves NC and ND out entirely and still exceeds the largest rung (about 690 h available, unverified, against at most 72 h needed). Keep a per-track attribution manifest (track ID, artist, title, licence URL) to meet BY. Never redistribute audio or features (SA would then apply); keep them out of Git (project rule 16).

### 3.2 Pool construction (label-free, to be fixed before any download)

| Step | Rule |
|---|---|
| Licence filter | BY, BY-SA and CC0 only (D3) |
| Genre filter | FMA `genre_top` in an a-priori pop-like list close to Billboard (e.g. Rock, Pop, Folk, Country, Blues, Soul-RnB). Exclude Classical (SWD overlap risk), Experimental, Spoken and Sound Effects. Metadata only, no chord labels. Whether each rung can be filled after filtering is NOT verified |
| Dedup vs Billboard | Normalised artist/title match against `data/raw/index.csv` and `splits/billboard-v1.csv`, all partitions. Also a key-invariant chroma near-duplicate check against Billboard features, with the threshold fixed before running. Matches are dropped |
| Dedup vs SWD/GuitarSet | Drop titles matching Winterreise/Schubert. GuitarSet consists of studio excerpts recorded for that dataset, so overlap is implausible; run the chroma check anyway |
| Internal dedup | Same chroma check within the CC pool (FMA has known duplicates) |
| Rungs | Nested random subsets (seeded, track-level) of the filtered pool: s, 4s, 16s hours (D5) |
| Features | Existing pinned recipe in `src/acr/data/nnls.py`: Sonic Annotator 1.7 plus the nnls-chroma Vamp plugin at commit `4c5f214a…`, 44.1 kHz, step 2048, rollon 1. Linux only, so Kaggle or WSL. Then the S2a stride-2 frame grid and the train normalization pinned in the S2a config |
| Pseudo-labels | Frozen B13 F (S1/S2a pins), argmax only, generated on CPU. Feature extent as A6 |

Size estimate (from the mirror ratio of about 73 MB/h, **NOT verified**): 72 h ≈ 5.3 GB; with about 1.5× over-fetch for the filters, about **8 GB of audio** (estimate). Features: about 5.6 M frames × 24 × 4 B ≈ 0.55 GB (estimate). Downloads need PhatLavar's explicit approval (project rule 12).

## 4. Arms and controls (reduced set)

The human stream, student, α 0.3, 8 pseudo windows per update, seeds and selection rule are all as in S2a. Only the pseudo pool changes.

| ID | Pseudo pool | Role |
|---|---|---|
| a | none | human-only control (fresh re-run, not reused, D9) |
| bB_s | Billboard pool, size s | **in-domain anchor**; separates domain from scale |
| bC_s | CC, s hours | Q1 domain contrast at equal size |
| bC_4s | CC, 4s hours | Q2 ladder |
| bC_16s | CC, 16s hours | Q2 ladder |
| a-long, bC_16s-long (secondary, optional, D6) | as above, 8,000 updates | Q3: is a flat Q2 caused by compute? Each long arm is matched to a long human-only control |

With s = 4.5 h (assumption S4), the CC ladder is 4.5 / 18 / 72 h.

**Budget fact.** 2,000 updates × 8 windows × 108 frames (about 10 s each) ≈ **44.6 h of pseudo audio drawn** per run, whereas S2a's pool was about 9 h. A 4.5 h pool is seen about 10 times, 18 h about 2.5 times, 72 h about 0.6 times. At a fixed budget, a larger pool therefore tests diversity at equal compute, not "more training". Q3 is the only place where the budget changes, and a matched long control is required there.

**Dropped:** **c** (it existed only to explain away d) and **d** (rejected on dev and test). Re-test segment structure only together with soft or forward-backward targets in a later step (**S2c**), so that two factors do not change at once. Soft or forward-backward targets do not belong in S2b.

## 5. Evaluation

The Billboard test set is spent: scored once by S2a, and also scored by T1. It cannot confirm anything new. **Do not score S2b on Billboard test, not even as a report-only row.**

**Note, 31 December 2026:** Billboard test gets one more scoring, of two teachers only, in [T10](../teachers/T10_TEACHER_REPLACEMENT.md#3-protected-songs-what-phatlavar-allowed) (LOCKED by PhatLavar, not run yet). The rule above stays. A student of the new teacher may claim no result on these songs, because they helped to choose its teacher.

| Option | For | Against |
|---|---|---|
| **E-A (recommended): fresh Billboard H-test.** Split `train_hidden` 146 → H-pool 73 (≈4.5 h, the anchor pool, so s = 4.5 h) + H-test 73. Seeded and group-wise, fixed before any label read | In-domain mixed songs (the application); F never trained on them; their labels were never opened (S2a read features only, `full.tar.xz` never opened) | Needs a new split version (`billboard-v2`) locked by PhatLavar. 73 songs gives wider CIs than 111. S2a students saw H-test features with F labels, so S2a checkpoints must never be scored on it |
| E-B: GuitarSet player 04 test (60), protected by T1 D4 | Fresh; second corpus | Solo/comping guitar, not mixed songs. S2a GuitarSet dev effects were about +0.1, so likely underpowered. Spends the thesis's protected set |
| E-C: dev-only with a locked gate | No new split | Billboard dev is exposed and drives checkpoint selection, so this is a screen, not confirmation (project rule 8) |

**Recommendation (sketch):** E-A for confirmation, Billboard dev (110) for selection and the screen. Keep GuitarSet player 04 protected for the final thesis system.

| Item | Draft |
|---|---|
| Primary | Raw-reference duration-weighted Tetrads, student argmax, on H-test (once) |
| Secondary | Root/MajMin/Triads, BF1 ±0.2 s, Seg, changes per song. GuitarSet/SWD dev guard rows. Label-free pool diagnostics: F mean max-probability, N fraction and change rate per minute, CC vs H-pool |
| Seeds | 20261119/20/21 (3; one seed = screen) |
| Selection | As S2a: earliest strict maximum of Billboard dev Tetrads every 100 updates; terminal also reported |
| Uncertainty | Paired recording bootstrap, 10,000 resamples, non-gating |

### 5.1 Gate draft (margins inherited a priori from S2a, not derived from any S2b output)

Δ = mean over seeds of the paired per-seed Tetrads difference. "k/3" = seeds meeting the margin.

| Check | Dev screen rule | H-test (once, only for contrasts that pass the screen) |
|---|---|---|
| Validity | F replay A0 on dev = 49.80 (±0.05). a(20261119) within ±0.5 of S2a a = 46.60 (flag only). Dedup report shows 0 retained overlaps. Licence manifest complete. H-test labels unread | INVALID/STOP if any pin fails |
| Q1a domain survival | Δ(bC_s − a) ≥ +0.5, ≥ 2/3 | Confirmed if Δ ≥ +0.3 and ≥ 2/3 |
| Q1b domain gap | Δ(bC_s − bB_s): ≥ +0.3 "CC ≥ Billboard"; ≤ −0.3 "domain cost"; otherwise "no difference detected at ±0.3" (not equivalence) | Same labels; descriptive unless it passes the screen |
| Q2 scale | Δ(bC_16s − bC_s) ≥ +0.3, ≥ 2/3, and mean bC_4s ≥ mean bC_s → "grows". \|Δ\| < 0.3 → "flat at fixed budget". ≤ −0.3 → "declines" | Confirmed if Δ ≥ +0.3, ≥ 2/3 |
| Q3 (if run) | Δ(bC_16s-long − a-long) vs Δ(bC_16s − a): read only as "gain persists or changes with budget", margin 0.3 | Report-only |
| Guards | BF1 ≥ a − 1.0; GuitarSet/SWD drop ≤ 1.0 vs a | — |
| Stopping rule | No automatic extension, no α/λ/σ sweep, no extra rung after results | H-test opened once; a second run is refused |

| Outcome (draft) | Leads to |
|---|---|
| Q1a confirmed, Q2 grows | Pseudo-labelling scales on CC audio. Propose S2c (soft or forward-backward targets, d re-tested) and a larger pool |
| Q1a confirmed, Q2 flat | Data is not the limit at this budget. Q3 decides whether compute is; next lever = target quality (S2c), not more audio |
| Q1a fails, bB_s passes | Domain cost. Prefer in-domain or genre-closer pools; the CC route needs a better source |
| All pseudo arms fail vs a | Preserve the result. The S2a gain does not transfer to this setup |

## 6. Compute estimate and CPU pilot

| Stage | Content | Estimate (from the sketch) |
|---|---|---|
| P0 pilot (CPU/Kaggle CPU) | About 50 tracks (≈4 h): download path, licence manifest, NNLS throughput, dedup, F diagnostics. **Stop and report** if extraction fails, if F's N fraction on CC is > 2× H-pool, or if the rungs cannot be filled. No training | Throughput NOT measured |
| P1 full features and bank | ≤ 72 h CC + H-pool: NNLS, then F argmax | F on 9 h took 784 s CPU in S2a, so ≈ 1.7 h for 72 h (estimate); NNLS NOT measured |
| P2 main matrix | 5 arms × 3 seeds = 15 runs × 2,000 updates | S2a estimate ≈ 22 min/run on a T4 (cap 45) → ≈ 6 GPU-h; cap 8 GPU-h (estimate, not measured runtime) |
| P3 optional (D6) | a-long, bC_16s-long × 3 seeds × 8,000 updates | ≈ 6 × 90 min ≈ 9 GPU-h (estimate) |
| P4 scoring | Dev verification, then H-test once, CPU | < 1 h CPU (S2a test took ≈ 55 min) |

Storage (estimates): ≈ 8 GB audio (deletable after features), ≈ 0.6 GB features, about 20 checkpoints × 1.5 MB. Kaggle quota and dataset limits NOT verified.

## 7. Risks

| Risk | Note |
|---|---|
| "Domain" is confounded | CC vs Billboard differs in content, source (MP3 vs CD) and pipeline (our Sonic Annotator vs the official Chordino release). Billboard audio is unavailable, so these cannot be separated. Report it as one composite factor |
| F off-domain | F's errors on CC audio may be systematic, so labels get worse; the pilot diagnostics see this only partly |
| Power | 73 H-test songs and 3 seeds. S2a test per-seed b − a ranged 1.40–1.95, so the 0.3 margins are near the seed spread. A flat Q2 is weak evidence |
| Licence mix unverified | The 690 h figure comes from a third-party card; genre × licence availability is unknown until the official metadata is read |
| Pin collision | `configs/student/s2a-test-scoring.json` pins the sha256 of a file at the sketch's handoff path (`8f9eb0d1…`). The sketch is NOT that locked note (see the top of this document) |

The sketch notes that negative results still bound the claim: a Q1a fail would say the S2a gain is in-domain only; a flat Q2 would say the 2,000-update recipe cannot use more data.

## 8. Assumption ledger

| ID | Choice | Source / meaning |
|---|---|---|
| S1 | Argmax labels only (arm b recipe) | S2a: b ≥ d on dev and test |
| S2 | α 0.3, 8 windows, 2,000 updates, S2a selection | Comparability with S2a; A7 convergence caveat carried over |
| S3 | Rungs s, 4s, 16s (log-spaced, 16× span) | Brackets the 44.6 h drawn-audio budget (≈10×, 2.5×, 0.6× passes) |
| S4 | s = 4.5 h (half of `train_hidden`) | Follows from E-A; under E-B or E-C, s = 9 h and the rungs become 9/36/144 h |
| S5 | BY, BY-SA, CC0 only | Avoids the NC and ND questions; ≈ 690 h available (unverified) |
| S6 | Margins +0.5 (pseudo vs a) and +0.3 (between pseudo arms, confirmation) | Inherited from S2a A8 and the S2a test rule |
| S7 | Genre list a priori, metadata-based | Label-free; closer to Billboard's domain |

## 9. Decisions pending for PhatLavar (D1–D10)

| ID | Decision | Sketch recommendation |
|---|---|---|
| D1 | Authorize S2b design at all (thesis timing) | PhatLavar's; the sketch assumes "later". **Decided by PhatLavar on 2026-12-13: S2b is deferred to the graduation thesis; still not authorized to start; D2–D10 remain open.** |
| D2 | Confirmatory set | E-A (split `train_hidden` into H-pool and H-test, new split `billboard-v2`); keep player 04 protected |
| D3 | Licence policy | BY, BY-SA and CC0 only; no NC, no ND |
| D4 | Source and access | FMA full tracks via a verified per-file path; fall back to the Jamendo API only after reading its terms |
| D5 | Ladder | 4.5 / 18 / 72 h |
| D6 | Budget arms | Fixed 2,000 updates primary; long pair only if Q2 is flat (pre-declared now, run conditionally) |
| D7 | Arms c and d | Drop; segment structure moves to S2c with soft targets |
| D8 | Seeds | 3 (5 only if the GPU quota allows; decide before lock) |
| D9 | Reuse S2a checkpoints for a/bB | No: fresh runs, one code revision. S2a students saw H-test features |
| D10 | Download cap and location | ≤ 10 GB audio, on Kaggle or WSL, never in Git |

## 10. Blockers before a real lock

Must exist before a real lock: D1–D10 answered; download approval; the official FMA `tracks.csv` licence × genre counts (metadata download, also needs approval); a verified subset-access path; the `billboard-v2` split locked; pilot P0 reported.

| ID | Blocker | Path / URL |
|---|---|---|
| B1 | No CC audio or FMA metadata locally | none under `data/raw/` (only `full.tar.xz`, `index.csv`, `billboard-2.0-chordino.tar.xz`) |
| B2 | No GuitarSet player-04 features cached (relevant only for E-B) | `data/processed/` has no p04 NNLS cache |
| B3 | Subset access to fma_full not verified | https://github.com/mdeff/fma (single archive) |
| B4 | Jamendo API terms unread | https://developer.jamendo.com/v3.0/tracks |
| B5 | NNLS extraction is Linux only | `src/acr/data/nnls.py` (`bootstrap` raises off Linux x86_64) |

## 11. Literature read and not read (by the sketch)

- Read partly: arXiv 2602.19778 (abstract plus the HTML data sections via a fetch summary); the FMA repo README; the FMA arXiv abstract; the MTG-Jamendo README; the Jamendo API tracks page; the FMA mirror card.
- Not read: the full Phan et al. paper and its Table 1 numbers; the FMA paper body; `audio_licenses.txt` (404); the Jamendo API terms; the DALI and MAESTRO licences.
- Not run: the `experiment-plan`, `ablation-planner`, `research-lit` and `novelty-check` skills. No novelty claim for a single-source scale curve.

## 12. NOT verified

- The FMA licence and genre hour counts (third-party card); MB/h; the 8 GB estimate.
- NNLS extraction throughput; the GPU minutes per run (the S2a estimate is reused, not measured runtime); Kaggle quota.
- Artist or song overlap between `train_hidden` and the other Billboard partitions; whether H-test power is enough.
- The sketch author did not run `git status` (no Bash; the caller's snapshot, main clean at `9927a6b`, was used). At recording time the scribe ran `git status`: main clean at `9927a6b`.
- No URL in this document was re-opened when it was recorded; the descriptions are the sketch's.

## 13. Costs and prerequisites before S2b can run

Recorded on 2026-12-13 at PhatLavar's request. PhatLavar's list, kept in order; numbers keep the sketch's labels. This is a list of prerequisites, not an authorization (D1: S2b is deferred to the graduation thesis and still not authorized to start).

1. PhatLavar must approve downloading about 8 GB of audio (estimate, NOT verified; §3, §12; cap ≤ 10 GB per D10) and decide the licence policy (D3).
2. NNLS feature extraction currently runs on Linux only (`src/acr/data/nnls.py`; blocker B5 in §10). This must be solved.
3. A pilot run first (P0: CPU, about 50 tracks; §6), then the protocol must be locked.
4. About 6 GPU-hours on Kaggle (estimate from S2a, not measured runtime; cap 8 GPU-h; §6).
5. Afterwards, independent verification and documentation are still required.

## 14. Later idea: stage 1 without human labels (30 December 2026)

**An idea for the thesis, not authorized and not locked.** It was added after the sketch and is not part of it. The paper's facts were read by the main session.

| | Stage 1 | Stage 2 |
|---|---|---|
| Phan et al. ([arXiv 2602.19778v5](https://arxiv.org/abs/2602.19778v5)) | **no human labels:** hard teacher labels on 100% of frames | human labels plus selective KD (α 0.3, τ 3.0), learning rate 1e-5 against a peak of 3e-4 |
| Our framework figure (PhatLavar, specialized project) | teacher labels (hard pseudo-labels, α 0.3) together with human labels (1 − α) | human labels plus selective KD (planned) |

*(The row on our figure was corrected on 30 December 2026.)*

- **Idea:** stage 1 learns from teacher labels only, on a large unlabeled pool. Stage 2 learns from human labels with a low learning rate and selective KD. Compare it with the verified joint recipe ([S2a](S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026), Billboard test b − a +1.63) at equal update counts.
- **In v5** the BTC student reaches Tetrads 63.54 after stage 1, against the teacher's 63.72, and 67.00 after stage 2. On clean labels, the paper does not separate what KD brings from what stage 1 brings.
- **Proposal on rare chords:** in stage 2, F does not teach `dim` and `sus`; human labels do ([PhatLavar's stopping rule for F](../baselines/F_AUXILIARY_DATA_PLAN.md#stopping-rule-for-fs-data-phatlavar-30-december-2026)).
