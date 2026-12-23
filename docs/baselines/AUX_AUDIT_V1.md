# AUX-AUDIT-v1: admission audit of auxiliary chord data for teacher F (`aux-audit-v1`)

[Vietnamese](AUX_AUDIT_V1-VIE.md)

**Status: implemented, locally checked (22 December 2026). A7 (NNLS probe, Kaggle CPU) and A8 (listening) for AAM are pending on PhatLavar. Nothing here has been verified by the result-verifier yet.** Audit only: no dataset is admitted, and no training is authorized by this document.

> **Update, 22 December 2026.** A post-hoc amendment, [AUX-AUDIT-v1.1](AUX_AUDIT_V1_1.md) (LOCKED by PhatLavar on 2026-12-22), re-audited jazznet and Guitar-TECHS under new label and boundary rules with the unchanged thresholds: jazznet passes A0–A6 (A7/A8 pending); Guitar-TECHS is REJECT at A5′. The v1 results below stay as recorded. The AAM A7/A8 step in section 5 is replaced by the joint v1.1 run (decision D5): the v1.1 Kaggle Input carries the same 10 AAM probes, and AAM A8 is part of the joint listening session. See [AUX_AUDIT_V1_1.md §6](AUX_AUDIT_V1_1.md#6-next-authorized-action-manual-phatlavar).
>
> **A7 returned, 22 December 2026.** The joint run gave A7 PASS for AAM (10/10 probes), verified by the result-verifier; details and limits are in [AUX_AUDIT_V1_1.md §8](AUX_AUDIT_V1_1.md#8-joint-a7-results-22-december-2026). A8 is still pending, so AAM is not admitted. The "A7 pending" entries above and below are the state before that run.
>
> **A8 replaced and passed, 23 December 2026.** The listening step was replaced by an automated audio-pitch check, [AUX-AUDIT-v1.2.1](AUX_AUDIT_V1_2.md). AAM passes it, so AAM passes A0–A8. The listening sheets stay unanswered as a record; do not follow the A8 step in section 5.
>
> **Correction to AAM A4, 23 December 2026.** The A4 figures for AAM in section 3 (82.34% fit, 19.15% hidden extensions) and the mask they trigger include `<id>_Demo.mid` mixdowns, shipped with 2,003 of 3,000 songs, which contain the drums and melody that the locked rule excludes. Without them the result-verifier measured 81.60% and 0.10%, which triggers no mask. The figures below and the receipts stay as recorded. The correction run `aux-audit-v1.2.2` confirms this, and AAM is ADMIT without a mask, as a candidate ([details](AUX_AUDIT_V1_2.md#4-aam-an-error-in-a4)).

Mechanical per-check statuses from the receipts (not a final decision for AAM):

| Dataset | A0 | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | Decision so far |
|---|---|---|---|---|---|---|---|---|---|---|
| AAM | pass | pass | pass | pass | MASK | pass | pass | pending | pending | pending (A7/A8 not returned); mask triggered: root+triad-only loss (hidden extensions) |
| jazznet | pass | pass | pass | pass | pass | **fail** | not run | not run | not run | **REJECT at A5** |
| Guitar-TECHS | pass | pass | pass | pass | **fail** | not run | not run | not run | not run | **REJECT at A4** |

Context: [F auxiliary-data plan, survey of 21 December 2026](F_AUXILIARY_DATA_PLAN.md#source-survey-and-scoring--21-december-2026). Templates the protocol follows: [SWD admission](SWD_CORPUS_ADMISSION.md), [Billboard admission](BILLBOARD_ADMISSION_INSTRUCTION.md).

| Item | Path |
|---|---|
| Config | [configs/auxaudit/aux-audit-v1.json](../../configs/auxaudit/aux-audit-v1.json) |
| Data readers | [src/acr/data/auxaudit/](../../src/acr/data/auxaudit/) |
| Audit stages and probe CLI | [src/acr/experiments/auxaudit/](../../src/acr/experiments/auxaudit/) (`run.py`, `probe.py`) |
| Kaggle notebook (A7) | [notebooks/auxaudit/a01_aux_nnls_probe.ipynb](../../notebooks/auxaudit/a01_aux_nnls_probe.ipynb), pinned to tag `exp/aux-audit-v1` |
| Tests | [tests/test_aux_audit.py](../../tests/test_aux_audit.py), [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py) |
| Setup receipt | [reports/aux-audit/setup-verification.json](../../reports/aux-audit/setup-verification.json) |
| Per-dataset reports | [aam](../../reports/aux-audit/aam), [jazznet](../../reports/aux-audit/jazznet), [guitar-techs](../../reports/aux-audit/guitar-techs) |

The package and folder names are `auxaudit` because Git for Windows refuses an `aux` path segment.

## 1. Locked protocol (LOCKED by PhatLavar on 2026-12-21)

The protocol was drafted in a temporary, gitignored handoff note (`.claude/handoff/01-protocol-designer.md`, sha256 `6383ee3a3d12139be28834a10538f2aa8c148693575dd5bb4384c9dc7ab7c1b1`, pinned in the config). This section is its durable transcription. It was not edited after results.

**Question.** For each candidate (first AAM, jazznet, Guitar-TECHS; later SECD, isolated-guitar-chords, CASD-as-eval), do the files, labels, timing and grouping meet the project's admission standard (SWD/Billboard precedent) for F training under N + 12×14, and which loss mask would be needed? One fixed checklist, one decision per dataset.

**Anti-claim.** "It is admissible because the paper or card says so." Labels that misdescribe the audio (AAM maj/min over sounding sevenths, clip labels copied onto silence or decay) or that overlap with evaluation data must be found before any training.

A later training protocol is a separate step and is not designed here (fresh GuitarSet+SWD+Billboard control, sampling ratios, masks, paired seeds).

### Checklist (identical for every dataset)

| ID | Check | Measurement | Hard REJECT if | MASK trigger |
|---|---|---|---|---|
| A0 | Provenance | Record ID/version, licence string, file list + publisher MD5 captured *before* download; after download: MD5 match, local SHA-256, zip/tar integrity test, member count | MD5 mismatch; licence ≠ CC BY 4.0 or forbids training | — |
| A1 | Safe unpack | Each archive into its own new empty dir under ignored `data/raw/aux/<ds>/`; reject absolute paths, `..`, symlinks; readers run `python -I`, never inside the data dir | Path-traversal member (stop, report) | — |
| A2 | Inventory | Per file: duration from sample count, sample rate, channels, dtype, decode errors; audio↔label pairing; unpaired list | >2% of audio undecodable or unpaired | — |
| A3 | Label semantics | Every distinct raw symbol with seconds; declared raw→Harte conversion table (written from docs *before* counting); then `acr.vocabulary.mapping/encode`: per-quality seconds, N, X, OOV; bass/inversion kept in the raw reference and collapsed in the target | <1 h encodable (non-N, non-X, non-OOV) seconds | — |
| A4 | Label vs content | Where MIDI exists: pitch classes sounding ≥50% of each label segment (drums excluded; AAM melody track excluded, then also reported with it included). Classes: exact / label ⊂ MIDI (extra tones) / missing chord tone / disjoint | exact + superset <80% of labelled seconds | **Hidden-extension rate** ≥5% of maj/min seconds carry a sustained 6, b7 or 7 → root+triad-only loss |
| A5 | Timing | Derive or verify segment times; compare with audio onsets (spectral-flux peaks) on the probe set; silence = frames <−40 dB re clip max | <90% of derived boundaries within ±50 ms of a detected onset | Clip labels: frames before onset or below −40 dB → **X (ignored), never N** |
| A6 | Grouping & duplicates | Exact audio SHA-256 within the dataset and against local GuitarSet (all players incl. protected 04) and SWD; label-sequence duplicates; group key file | Any hash match with a GuitarSet/SWD recording | — |
| A7 | NNLS probe | Pinned `src/acr/data/nnls.py` (Linux x86_64: Kaggle CPU or WSL), soxr_hq to 44.1 kHz, 10 probe files/dataset: finite, non-negative, frame count = duration ±1 frame, CPU s per audio hour | Extraction fails on any probe | — |
| A8 | Listening | Fixed sample (seed 20261221) of 10 labelled segments per dataset; PhatLavar marks agree / disagree / unsure in `listening.csv` | <8/10 agree, or any disagree left unexplained | — |
| A9 | Outputs | `reports/aux-audit/<ds>/{provenance.json, inventory.csv, labels.json, content.json, timing.json, groups.csv, leakage.json, nnls_probe.json, listening.csv}`; data and caches stay out of Git | — | — |

**Decision rule.** REJECT if any hard criterion fails. ADMIT-WITH-MASK if no hard failure but any mask is triggered (mask named). ADMIT only if neither applies. Order A0→A8; stop the dataset at its first hard failure and mark the remaining checks "not run". Admission makes a dataset a candidate for a later protocol; it is not authorization to train. A fail is recorded as a negative result and not re-proposed without a new reason.

### Per-dataset parameters

| | AAM (Zenodo 5794629 v1.1.0) | jazznet (Zenodo 7192653 v1) | Guitar-TECHS (Zenodo 14963133) |
|---|---|---|---|
| Download | `{0001-1000,1001-2000,2001-3000}-annotations-v1.1.0.zip`, `…-midis.zip` ×3, `info.zip`, tinyAAM.zip (Zenodo 6771120) | metadata.tar.gz, midi.tar.gz, chords.tar.gz, progressions-small archive | P1_chords.zip, P2_chords.zip |
| Not downloaded | mixes (44 GB), multitracks | arpeggios, scales, progressions medium/large/full | singlenotes, scales, techniques, P3_music |
| Label source | .arff chords (maj/min + N per paper); 'BASS NOTE EXCEPTION' → X | metadata pattern + inversion | file/folder naming + per-string MIDI |
| A4 focus | hidden sevenths under maj/min (all 3,000 MIDI) | metadata vs MIDI pitch set; 'sixth' = maj6 assumed | MIDI pitch set vs named quality, all inversions |
| A5 timing | arff vs MIDI onsets (all tracks); audio check on tinyAAM only | chords: onset → −40 dB decay; progressions: 60 bpm, 2 chords/measure → derived per-chord times; clip length ≈ n×chord span | MIDI note-on of first string → end of last note; per-capture lag vs DI within ±20 ms or recorded as an offset |
| Group key (A6) | song ID (mix+stems+MIDI together); tinyAAM↔main overlap | (pattern, quality, inversion) across chords and progressions | (player, chord shape, position); all 4 captures of one performance together |
| A7 note | tinyAAM audio rate not known at lock | 16 kHz → 44.1 kHz | 48 kHz float32 multichannel; downmix = channel mean |

Assumptions at lock (S1–S8): AAM labels maj/min + N only (per arXiv 2508.05878); tinyAAM matches v1.1.0 (not verified at lock); jazznet progressions 60 bpm, 4/4, 2 chords per measure (2 s per chord); jazznet 'sixth' = maj6, 'seventh' = 7, min7b5 = hdim7; Guitar-TECHS 4 s per chord, 2 players, 4 capture paths; thresholds as in the checklist; silence/gap/exception → X; auxiliary data never used for main evaluation.

### Decisions at lock (all as proposed)

- D1: download exactly the list above (≈4.6 GB) from the named Zenodo records into ignored `data/raw/aux/<ds>/`; nothing else.
- D2: thresholds locked as written (2%, 1 h, 80%, 5%, 90%/±50 ms, −40 dB, ±20 ms, 8/10).
- D3: AAM `BASS NOTE EXCEPTION` rows and clip silence/decay → X, never N.
- D4: if tinyAAM is not compatible with v1.1.0, audit AAM without audio; no mixes zip.
- D5: A7 runs on Kaggle CPU (this machine is Windows).
- D6: PhatLavar is the A8 listener.
- D7: later order SECD → isolated-guitar-chords → CASD (evaluation only, with a Billboard-split check so it never touches test). Each later dataset needs its own download approval.

## 2. Implementation and local checks

Commit `f7a54a4` on `main`, tag `exp/aux-audit-v1` (pushed). Base revision `207ef8f`. The config pins the protocol sha256.

- Downloads: 14 files, 4,639,465,041 bytes; publisher MD5 captured from the Zenodo API at 2026-12-21T14:43:16Z before any download; MD5 matched 14/14. Three archives (progressions-small.tar.gz, P1_chords.zip, P2_chords.zip) were resumed after server disconnects and matched MD5 afterwards. Nothing else was downloaded ([setup receipt](../../reports/aux-audit/setup-verification.json)).
- Audit commands: `python -I -m acr.experiments.auxaudit.run --stage audit --dataset {aam,jazznet,guitar-techs}`, then `--stage package --output runs/exports/aux-audit-v1-nnls-probe.zip`.
- Implementer tests: 258 tests, 0 failures, 2 skipped (pending-tag checks before the tag existed); 33 new known-answer tests in `tests/test_aux_audit.py`; Black clean.
- CPU smoke: the probe CLI (smoke and full) and the export ran on the real Kaggle Input ZIP (install from ZIP, manifest pin, per-file SHA-256, decode and expected NNLS frame counts). NNLS itself was **not** executed: Sonic Annotator/nnls-chroma need Linux x86_64, so on Windows every probe took the recorded extraction-error path. No A7 result is claimed.
- Main session re-run after the implementer: full unittest suite OK (2 skipped before the tag; the pinned-tag notebook tests passed after the tag was created); `tools/verify_structure.py` exit 0.
- Kaggle Input: `runs/exports/aux-audit-v1-nnls-probe.zip`, sha256 `4b5b91f3468dbc981c875b76907a6e42b7004f275e99aaca9f2216f7863ad2a2`, manifest sha256 `f687f2fd65620675176b6c7ef624f00dc6b654d5edc842fcee95b3d14b235ff7`. Contents: 10 AAM probe mixes (tinyAAM mp3, seed 20261221). jazznet and Guitar-TECHS stopped before A7.
- Tag incident: a tag `exp/aux-audit-v1` was briefly created on `207ef8f` and pushed, then deleted locally and on the remote before the correct tag was created on `f7a54a4`.

## 3. Audit results (A0–A6, locally checked; not verified by the result-verifier)

All numbers are copied from `reports/aux-audit/<ds>/*.json`. Seconds are label seconds as defined in each receipt.

### AAM

- **A0** pass: Zenodo 5794629 v1.1.0 and 6771120 (tinyAAM), licence `cc-by-4.0` in the API record; MD5 match ([provenance.json](../../reports/aux-audit/aam/provenance.json)).
- **A1** pass: safe unpack, each archive into its own new directory.
- **A2** pass: 155 audio files (tinyAAM mixes and stems), 0 undecodable; 24,621.5 s of audio. 3,000 songs with labels; 2,980 are label-only because mixes were not downloaded (D1, by design). tinyAAM compatibility: 195 annotation/MIDI files of 20 song IDs are byte-identical to v1.1.0, so the D4 fallback was not needed ([checks.json](../../reports/aux-audit/aam/checks.json)).
- **A3** pass: 207,389 segments; maj 243,868.7 s, min 208,107.5 s, N (`N.C.`) 9,366.4 s, X 148.6 s, OOV 0; **125.55 encodable hours** ([labels.json](../../reports/aux-audit/aam/labels.json)).
- **A4** MASK: over all 3,000 songs (drums and melody-role instruments excluded), exact 208,454.5 s, superset 163,682.3 s, missing 78,456.2 s, disjoint 1,383.1 s; exact + superset **82.34%** (threshold 80%: pass). **Hidden-extension rate 19.15%** of maj/min seconds (threshold 5%) → mask **root+triad-only loss**. With the melody included: 82.47% and 20.41% ([content.json](../../reports/aux-audit/aam/content.json)).
- **A5** pass: MIDI, 204,389 chord-change boundaries, 99.98% within ±50 ms of a MIDI onset (median distance 0.06 ms). Audio, 10 tinyAAM probe songs, 655 boundaries, **92.06%** within ±50 ms of a spectral-flux onset (threshold 90%). Per song the lowest hit count is 33/56 (2828) and six songs hit every boundary; median signed offsets 14–19 ms ([timing.json](../../reports/aux-audit/aam/timing.json)).
- **A6** pass: 155 audio files hashed against 360 GuitarSet and 73 SWD references, 0 matches; 0 duplicates within the dataset; 0 label-sequence duplicate songs; tinyAAM↔main overlap is the 20 IDs above, byte-identical. Billboard overlap is n/a by construction per the paper (NOT verified) ([leakage.json](../../reports/aux-audit/aam/leakage.json), [groups.csv](../../reports/aux-audit/aam/groups.csv)).
- **A7** pending: Kaggle CPU run by PhatLavar ([nnls_probe.json](../../reports/aux-audit/aam/nnls_probe.json) records the 10 probe inputs).
- **A8** pending: 10 segments sampled from 1,368 candidates (seed 20261221); the `answer` column of [listening.csv](../../reports/aux-audit/aam/listening.csv) is blank. Excerpts are in ignored `runs/aux-audit-v1/listening/aam/`.

### jazznet

- **A0** pass: Zenodo 7192653 v1, licence **`cc-by-4.0` in the Zenodo API record** captured at 2026-12-21T14:43:16Z ([provenance.json](../../reports/aux-audit/jazznet/provenance.json)). This settles the "Licence NOT verified" mark of the 21 December survey.
- **A1** pass.
- **A2** pass: 11,401 audio files (5,876 progressions, 5,525 chords), all 16 kHz, 2 channels, 0 undecodable; 74,002.5 s; 0 metadata rows without audio.
- **A3** pass: **2.98 encodable hours** (10,714.2 s); OOV 51,529.3 s (progression labels and two-note interval modes); X 11,759.0 s (progression tails); inverted 7,653.0 s ([labels.json](../../reports/aux-audit/jazznet/labels.json)).
- **A4** pass (chord clips only): 3,570 chord clips, exact 100%; hidden-extension rate 0 (510 maj/min seconds). Progressions are a non-gating census only ([content.json](../../reports/aux-audit/jazznet/content.json)).
- **A5 FAIL**: 24 probe boundaries (5 chord clips + 5 progression clips), 14 hits = **58.3%** (threshold 90%). All 10 misses are the first, clip-initial boundary of each probe: 7 at 0.096 s from the nearest onset, 3 at 2.016 s (progression clips `C-6-I-i#-ii-V-188`, `F-4-I-i#-ii-V-102`, `F-4-ii-V-I-maj-18`). The 14 interior progression boundaries are all hits, within 48 ms. Other measurements: chord-clip mask leaves 1.49 labelled hours and 1.48 X hours; every one of the 5,876 progression clips is 2.0 s longer than n × 2 s ([timing.json](../../reports/aux-audit/jazznet/timing.json)).
- **A6–A8** not run (stopped at A5). Mechanical decision: **REJECT**.

### Guitar-TECHS

- **A0** pass: Zenodo 14963133, licence `cc-by-4.0` in the API record (version field null) ([provenance.json](../../reports/aux-audit/guitar-techs/provenance.json)).
- **A1** pass.
- **A2** pass: 224 audio files = 56 performances × 4 captures, 0 undecodable; 81 `__MACOSX` junk entries excluded; 36,563.2 s of audio.
- **A3** pass: 2,192 chords; **2.14 encodable hours** (7,703.0 s); X 1,425.2 s (gaps, and the 8 `aug` files that have no root anchor); inverted 698.4 s ([labels.json](../../reports/aux-audit/guitar-techs/labels.json)).
- **A4 FAIL**: exact 2,203.3 s, superset 10.7 s, missing 3,910.3 s, disjoint 1,578.7 s; exact + superset **28.74%** (threshold 80%). Reported alongside: the named quality fits the MIDI at *some* root for 1,954 of 2,192 chords (238 do not) ([content.json](../../reports/aux-audit/guitar-techs/content.json)).
- **A5–A8** not run (stopped at A4). Mechanical decision: **REJECT**.

## 4. Rules added by the implementer and possible deviations

The protocol left these choices open. The implementer declared them in the config before counting, and reported them. They are recorded here as reported facts. This document draws no new conclusion from them. Any rescue of a REJECT (for example a different root rule or boundary rule) would need a separately approved protocol amendment with a new run identity (RULES 2); it is not authorized.

1. **AAM beat-overrun reading rule** (found while reading 211 of 3,000 songs; 207 affected). Some song parts list more beats than they last, so the time column jumps back at the next part. Overrun beat rows are removed; where the overrun row and the later row at the same time (within 2 ms) disagree, that beat becomes X; rows at or after the `end` mark are dropped. Counts: 1,268 overrun rows (760 agree, 259 conflict → X, 249 unmatched or after end), 60 rows after end dropped.
2. **jazznet progression labels are undeclared → OOV.** No local documentation maps the roman-numeral pattern names (e.g. `I-VI-ii-V-maj`, `ii-triV-I`) to chord qualities, so progression labels are blocked (OOV in A3, excluded from A4 gating and A8) until PhatLavar approves a documented table. As a result, A3 and A4 gate on chord clips only. A MIDI pitch-class census of the progressions is reported as a non-gating diagnostic. Two-note interval modes (maj2, perf5, octave and others) are OOV.
3. **Guitar-TECHS chromatic-ascending root rule.** The file name gives only the quality, so roots were assigned in chromatic-ascending order from the first chord whose MIDI pitch-class set matches the named quality at exactly one root. The implementer reports that roots restart about every 12 chords, so this rule likely mismatches the data and the A4 FAIL probably reflects the rule. The receipt shows that the named quality fits the MIDI at some root for 1,954 of 2,192 chords.
4. **jazznet first-boundary offset.** The clip-initial derived boundary (MIDI note-on at 0 s) sits 0.096 s from the first detected onset in 7 of the 10 probes (2.016 s in the other 3). All 14 interior boundaries hit within 48 ms. The A5 failure comes from these clip-initial boundaries.

## 5. Next authorized action

1. PhatLavar runs **A7 on Kaggle CPU**: import [notebooks/auxaudit/a01_aux_nnls_probe.ipynb](../../notebooks/auxaudit/a01_aux_nnls_probe.ipynb) (pinned to `exp/aux-audit-v1`), attach `runs/exports/aux-audit-v1-nnls-probe.zip` (sha256 `4b5b91f3…d2a2`) as the Input, CPU with Internet on, and download `aux-audit-v1-nnls-probe-results.zip`.
2. PhatLavar fills **A8**: the `answer` column (agree / disagree / unsure) of [reports/aux-audit/aam/listening.csv](../../reports/aux-audit/aam/listening.csv), listening to `runs/aux-audit-v1/listening/aam/01.wav`–`10.wav`.
3. Then the result-verifier (mode B) checks A0–A8 and applies the locked decision rule for AAM.

Not authorized: training with any of these datasets, admission, a rescue of jazznet or Guitar-TECHS without an approved amendment, or downloads for SECD, isolated-guitar-chords or CASD (each needs its own approval, D7).

## 6. NOT verified

- A7 on Kaggle (NNLS was not executed anywhere); A8 listening; the Kaggle upload.
- No result-verifier pass over A0–A6.
- The receipts do not show how the returned A7 results ZIP is merged back into `nnls_probe.json`. `run.py` offers only the `audit` and `package` stages.
- Guitar-TECHS "roots restart about every 12 chords" comes from the implementer's handoff; no receipt field records it.
- AAM Billboard overlap (n/a by construction, per the paper); Guitar-TECHS player identities vs GuitarSet players (no hash can show it).
