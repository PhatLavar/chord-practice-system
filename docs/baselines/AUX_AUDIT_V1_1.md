# AUX-AUDIT-v1.1: post-hoc amendment that re-audits jazznet and Guitar-TECHS (`aux-audit-v1.1`)

[Vietnamese](AUX_AUDIT_V1_1-VIE.md)

**Status (22 December 2026): the joint A7 (NNLS probe, Kaggle CPU) is returned and verified by the result-verifier: PASS for AAM and for jazznet ([section 8](#8-joint-a7-results-22-december-2026)). The joint A8 (listening) is pending on PhatLavar, so neither dataset is admitted. A0–A6 are implemented and locally checked, not verified by the result-verifier.** Audit only: no dataset is admitted, and no training is authorized by this document.

> **Update, 23 December 2026.** A8 is no longer a listening step. [AUX-AUDIT-v1.2.1](AUX_AUDIT_V1_2.md) replaced it with an automated audio-pitch check, and AAM and jazznet both pass. Do not follow the listening steps in section 6; the 20 excerpts stay unanswered as a record. The result-verifier has now also checked A0–A6 for AAM and jazznet, not for Guitar-TECHS. jazznet is ADMIT-WITH-MASK as a candidate, with [two masks](AUX_AUDIT_V1_2.md#5-jazznet-two-masks-and-one-grouping-rule). AAM is ADMIT without a mask, as a candidate, after an [error in its A4](AUX_AUDIT_V1_2.md#4-aam-an-error-in-a4) was corrected in `aux-audit-v1.2.2`. The "A8 pending" entries below are the state on 22 December. On section 5: all 1,602 duplicate groups span more than one group key, so any split must group by audio hash.

This is a **post-hoc amendment** of [AUX-AUDIT-v1](AUX_AUDIT_V1.md). It was written after the v1 receipts were seen. The v1 REJECTs of jazznet (A5) and Guitar-TECHS (A4) stay recorded as negative results, and the v1 document, config and receipts are unchanged. All v1 thresholds are unchanged. AAM is not re-decided.

Mechanical per-check statuses from the receipts (not a final decision for jazznet):

| Dataset | A0 | A1 | A2 | A3′ | A4′ | A5′ | A6 | A7 | A8 | Decision so far |
|---|---|---|---|---|---|---|---|---|---|---|
| jazznet | pass | pass | pass | pass | pass | pass | pass | **pass** | pending | pending (A8 not answered); no mask triggered |
| Guitar-TECHS | pass | pass | pass | pass | pass | **fail** | not run | not run | not run | **REJECT at A5′** |
| AAM (C1a report only) | — | — | — | — | — | 92.06%, identical to v1 | — | **pass** (joint run) | pending (joint session) | stays under v1 |

| Item | Path |
|---|---|
| Config | [configs/auxaudit/aux-audit-v1.1.json](../../configs/auxaudit/aux-audit-v1.1.json) (pins the v1.1 and v1 protocol sha256 and the v1 config) |
| New readers | [src/acr/data/auxaudit/](../../src/acr/data/auxaudit/) (`timing.py`, `progression.py`, `blocks.py`) |
| New audit stages | [src/acr/experiments/auxaudit/](../../src/acr/experiments/auxaudit/) (`amend.py`, `jazznet_v11.py`, `guitar_techs_v11.py`; `run.py` gains the `session` and `merge` stages) |
| Kaggle notebook (A7) | [notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb](../../notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb), pinned to tag `exp/aux-audit-v1.1`; use the copy on `main`, not the one at the tag ([section 8](#first-kaggle-attempt-setup-failure-no-result)) |
| Tests | [tests/test_aux_audit_v11.py](../../tests/test_aux_audit_v11.py), [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py) |
| Setup receipt | [reports/aux-audit-v1.1/setup-verification.json](../../reports/aux-audit-v1.1/setup-verification.json) |
| Per-dataset reports | [jazznet](../../reports/aux-audit-v1.1/jazznet), [guitar-techs](../../reports/aux-audit-v1.1/guitar-techs), [aam C1a](../../reports/aux-audit-v1.1/aam/timing_initial_rule.json) |
| Listening session sheet | [reports/aux-audit-v1.1/listening-session.csv](../../reports/aux-audit-v1.1/listening-session.csv) |

## 1. Locked protocol (LOCKED by PhatLavar on 2026-12-22)

The protocol was drafted in a temporary, gitignored handoff note (`.claude/handoff/01-protocol-designer-v1.1.md`, sha256 `8c71538ef8221a0fbaa4a1b21d36d256a04988f26e3ded127199da03cf70cd6e`, pinned in the config). It amends the v1 note (sha256 `6383ee3a3d12139be28834a10538f2aa8c148693575dd5bb4384c9dc7ab7c1b1`). This section is its durable transcription. It was not edited after results.

**Question.** The v1 REJECTs came from the label and boundary rules that the implementer chose. If those rules are replaced with ones that the shipped MIDI and the primary sources support, do jazznet and Guitar-TECHS (GT) meet the unchanged v1 thresholds?

**Anti-claim.** "The new rules pass because they were fitted to the v1 failures." The amendment is post-hoc. The v1 REJECTs stay recorded. All thresholds are unchanged, AAM is not re-decided, and nothing new is downloaded. New criteria (marked NEW) were fixed before any v1.1 code ran.

**Reason to look again (primary sources, read 22 December).** The GT paper (arXiv 2501.03720) says each chord was played "in root position and with inversions … ascending chromatically up to the 12th fret … 4 seconds per chord". The counts fit inversion blocks: 624 = 16 triad files × 39 = 3 inversions × 13; 576 = 12 seventh files × 48 = 4 × 12. v1's single mod-12 chromatic run was therefore the wrong model. For jazznet, all 10 v1 A5 misses are clip-initial (t = 0), and t = 0 is not a chord change.

**Honesty limit.** v1 never gated progressions-small, but its `content.json` already published the full MIDI pitch-class census. No progression material on this machine is unseen. The mitigation is a fresh A5 probe seed and A8 listening.

### Run identity and order

| Item | v1.1 |
|---|---|
| ID / tag | `aux-audit-v1.1` / `exp/aux-audit-v1.1`; new config `configs/auxaudit/aux-audit-v1.1.json` pins this note's sha256 and v1's |
| Reports | `reports/aux-audit-v1.1/{jazznet,guitar-techs}/`. v1 folders are untouched. AAM A7/A8 go to `reports/aux-audit/aam/` |
| A0–A2 | Carried over from v1: re-hash the local archives and require them to equal v1 `provenance.json`; a mismatch stops the run |
| Order | A3′→A4′→A5′→A6 (v1 rule, first run)→A7 joint→A8 joint. Stop at the first hard fail |

### Changes

| ID | Dataset | Rule (fixed at lock) | Gate |
|---|---|---|---|
| C1 | all | A5 excludes a **clip-initial boundary**: a derived boundary less than one hop (512/sr) from the file start. Reported separately | v1 90% / ±50 ms on the remaining boundaries |
| C1a | AAM | Report the recomputed A5 (expected identical: 92.06%) in `reports/aux-audit-v1.1/aam/timing_initial_rule.json` | none; the AAM decision stays under v1 |
| J1 | jazznet progressions | Per-chord times from MIDI: note-on clusters (a new cluster starts more than 50 ms after the previous cluster start). Chord k = [t_k, t_{k+1}); the last chord ends at its last note-off; the rest is X. Energy-based −40 dB mask. Report max \|t_k − 2k\| against the 60 bpm assumption S3 | a clip whose cluster count ≠ numeral count → whole clip X. NEW: more than 2% such clips → FAIL |
| J2 | jazznet progressions | Label = the 14-quality template equal to the pitch classes sounding ≥ 50% of the chord span; no match → X. Ties (min7/maj6, hdim7/min6, sus2/sus4, dim7, aug): D3 | A4 not gated (circular). Report numeral-root agreement (I=0, #i/i#=1, triV=1, ii=2, ii#=3, iii=4, IV=5, V=7, V#=8, VI/vi=9) and relative-sequence consistency within (pattern, inversion) |
| J3 | jazznet | A5 gate set = a fresh probe of **10 progression clips, seed 20261222**, excluding the v1 probes; interior boundaries only (about 30). v1 probes re-scored and reported only | v1 90% / ±50 ms |
| J4 | jazznet | Investigate the 3 clips at 2.016 s: RMS dB in [0, 2) vs [2, 4), MIDI notes in [0, 2), onset envelope over the first 10 frames. Class D = detector miss with audio audible from the start; R = render-silent first chord; U = unexplained. Census of all 5,876 progression clips for R | any U → FAIL. NEW: R rate > 2% → FAIL. R frames are X through the mask |
| G1 | GT | Quality from the file name. Root candidates from MIDI: exact template = sounding set; if none, template ⊂ sounding set. No candidate → X, and the chord **stays in the A4 denominator** as a non-fit | A4′ = fit seconds / all named-quality seconds ≥ 80%; hidden-extension mask as in v1 |
| G2 | GT | Tie-break: (1) a unique candidate is taken; (2) otherwise the candidate equal to the block-consistent root (block start = modal (root − index) over unique-candidate chords only); (3) otherwise X. **aug stays X** | — |
| G3 | GT | NEW structural check (paper): blocks of 13 (triads) or 12 (sevenths) roots, each +1 semitone, restarting per inversion. Measure: share of resolved seconds whose root = block start + index. Report observed vs expected chord counts (2,192 vs 2,400) and bass-degree constancy within blocks | a performance below 80% → all its chords X. Pooled below 80% → FAIL |

### A7, A8 and merge

| Item | Rule |
|---|---|
| A7 package | One new Input, `runs/exports/aux-audit-v1.1-nnls-probe.zip`: the AAM 10 (bytes and sha256 identical to the v1 manifest) plus 10 per dataset that passes A3′–A6, drawn by the v1 seed-20261221 rule. If neither passes, run the v1 ZIP unchanged. Notebook pinned to `exp/aux-audit-v1.1`. The v1 ZIP is kept |
| Merge (new) | `run.py --stage merge --results <zip>`: checks the results ZIP sha256, that its manifest equals the pinned Input, that the tag commit matches, and per-input sha256. Writes `nnls_probe.json` (v1 A7 criteria) and the A7 field of `checks.json`. Refuses to overwrite a different existing result. Never edits the v1 receipts of jazznet/GT |
| A8 | One session, 30 excerpts, PhatLavar listening. Each dataset keeps its own `listening.csv` (v1 rule and seed; GT uses micamp). Play order shuffled with seed 20261222. The merge computes A8 status with the v1 rule (8/10) |
| Outcomes | Pass A3′–A8 → ADMIT or ADMIT-WITH-MASK as a *candidate* for a later training protocol. Fail → REJECT under v1.1 as well, recorded; no v1.2 without a new reason |

### Assumption ledger

| ID | Choice | Source |
|---|---|---|
| V1 | GT block structure 3×13 / 4×12, +1 steps | arXiv 2501.03720 §chords + Table II |
| V2 | GT MIDI is an independent per-string capture | paper: Fishman Triple Play |
| V3 | Zenodo says signals "may exhibit ≤100 ms misalignment" | Zenodo 14963133 page; a risk for GT A5 |
| V4 | jazznet audio rendered from the shipped MIDI | code note "TiMidity", not from the paper |
| V5 | 0.096 s is a detector edge effect, not render latency | interior distances 16–48 ms; tested by J4 |
| V6 | NEW thresholds reuse existing numbers (2%, 80%) | locked as D2 |

### Decisions at lock (PhatLavar, 2026-12-22, "Duyệt, khóa đi")

- D1: v1.1 locked as a post-hoc amendment; the v1 REJECTs stay recorded.
- D2: NEW criteria locked: J1 cluster-count mismatch > 2% of clips → FAIL; J4 render-silent rate > 2% → FAIL, any U → FAIL; G3 root-pattern share < 80% per performance → all X, pooled < 80% → FAIL.
- D3: option (b) **agree**: a tie is broken by the bass note, but X when the bass disagrees with the numeral root (numerals veto, never assign).
- D4: fresh A5 probe seed 20261222.
- D5: joint A7 (one Kaggle Input; AAM A7 waits for jazznet/GT).
- D6: one A8 session of 30 excerpts, play order shuffled with seed 20261222.
- D7: accepted: no unseen progression material without a new download; no new download in v1.1.

## 2. Implementation and local checks

Commit `9ec2d58` on `main`, tag `exp/aux-audit-v1.1` (pushed). Base revision `05f3cc4`. The config pins the v1.1 protocol sha256, the v1 protocol sha256 and the v1 config (sha256 LF `92adae63…777f`); dataset specs are read from the v1 config.

- Downloads: none (D7). Archives were re-hashed against `reports/aux-audit/<ds>/provenance.json` (A0 carry-over).
- Audit commands: `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage audit --dataset {guitar-techs,jazznet,aam}`, then `--stage package --output runs/exports/aux-audit-v1.1-nnls-probe.zip`, then `--stage session`.
- Re-run: the jazznet and Guitar-TECHS audits re-ran on the final, Black-formatted code; every v1.1 report file and jazznet excerpt was byte-identical to the first run.
- Implementer tests: 278 tests, 0 failures, 2 skipped (pending-tag checks before the tag existed); 20 new known-answer tests in `tests/test_aux_audit_v11.py`; `tools/verify_structure.py` passed (42 notebooks); Black clean.
- CPU smoke: the probe CLI (smoke and full) ran on the real v1.1 Kaggle Input (install from ZIP, `--input-name`, manifest pin, per-file SHA-256, decode and expected frames for all 20 probes); a wrong manifest pin was refused; the export and a merge into a scratch copy of the AAM/jazznet reports were accepted, and a wrong commit was refused; `package` and `session` refuse to overwrite. NNLS itself was **not** executed (Windows has no Sonic Annotator/nnls-chroma). No A7 result is claimed.
- Main session after the implementer: 278 tests OK (2 skipped before the tag; the pinned-tag tests pass after it); `tools/verify_structure.py` passes; the v1 receipts and the v1 config are unchanged.
- Kaggle Input: `runs/exports/aux-audit-v1.1-nnls-probe.zip`, sha256 `877ec4e97c906efc0f743d58b119b77503e159d6a4da337137a2cf6b3b560070`, manifest sha256 `4335769289e8212c1cb1704d8576c253e03c0e4dcd82a3d01b0e12e1e6629614`. Contents: AAM 10 (members and bytes identical to the v1 Input, v1 manifest `f687f2fd…5ff7`) + jazznet 10 (v1 seed-20261221 rule: 5 chord + 5 progression clips). Guitar-TECHS stopped at A5′, so it has no probes. Expected output: `aux-audit-v1.1-nnls-probe-results.zip`.

## 3. Audit results (locally checked; not verified by the result-verifier)

All numbers are copied from `reports/aux-audit-v1.1/<ds>/*.json` and the setup receipt.

### jazznet

- **A0–A2** pass (carry-over): 11,401 audio files (5,876 progressions, 5,525 chords), 0 undecodable, 74,002.5 s; equal to v1 ([checks.json](../../reports/aux-audit-v1.1/jazznet/checks.json)).
- **A3′** pass: J1 count mismatches 0 of 5,876 progression clips (0%); max \|t_k − 2k\| = 0.0 s. **11.31 encodable hours** (40,716.2 s); X 27,419.0 s; OOV 5,867.3 s; inverted 26,163.0 s. J2 rule counts: unique 12,404, tie-bass-agrees 2,597, tie-numeral-veto 3,048, tie-bass-not-candidate 4,782 ([labels.json](../../reports/aux-audit-v1.1/jazznet/labels.json)).
- **A4′** pass: chord clips keep the v1 gate (3,570 clips, exact 100%, hidden-extension rate 0). Progressions, not gated: 22,831 chords, 15,001 resolved (65.7%); numeral-root agreement 1.0; relative-sequence consistency 1.0 over 1,674 (pattern, inversion) groups ([content.json](../../reports/aux-audit-v1.1/jazznet/content.json)).
- **A5′** pass: J3 fresh probe (seed 20261222, 10 progression clips from 5,871 candidates): **30/30 interior boundaries = 100%** within ±50 ms; 10 clip-initial boundaries excluded (C1). v1 probes re-scored, not gated: 14 boundaries, 100%, 10 clip-initial excluded. J4: all 3 clips are class D, 0 U; R census 0 of 5,876 (0%). Progression energy mask: 6.64 labelled hours after the mask, 1.67 X hours inside labelled spans; chord-clip mask carried over from v1 (1.49 labelled hours, 1.48 X hours) ([timing.json](../../reports/aux-audit-v1.1/jazznet/timing.json)).
- **A6** pass (first run): 11,401 audio files hashed against 360 GuitarSet and 73 SWD references, 0 matches; 1,739 groups (median size 3) ([leakage.json](../../reports/aux-audit-v1.1/jazznet/leakage.json)). See section 5 for the within-dataset duplicates.
- **A7** pass, verified by the result-verifier: see [section 8](#8-joint-a7-results-22-december-2026).
- **A8** pending: 10 segments sampled from 18,571 candidates; the `answer` column of [listening.csv](../../reports/aux-audit-v1.1/jazznet/listening.csv) is blank.

### Guitar-TECHS

- **A0–A2** pass (carry-over): 224 audio files = 56 performances × 4 captures, 0 undecodable, 81 `__MACOSX` junk entries excluded, 36,563.2 s; equal to v1 ([checks.json](../../reports/aux-audit-v1.1/guitar-techs/checks.json)).
- **A3′** pass: 2,192 chords; G2 rule counts: unique 1,866, no candidate 226, aug stays X 100. **1.91 encodable hours** (6,877.1 s); X 2,251.1 s; OOV 0; inverted 4,480.8 s ([labels.json](../../reports/aux-audit-v1.1/guitar-techs/labels.json)).
- **A4′** pass, no mask: fit 7,236.3 s of 8,069.2 named-quality seconds = **89.7%** (threshold 80%); candidate kinds exact 7,199.2 s, subset 37.1 s, none 832.9 s; resolved-label fraction (diagnostic) 85.2%. Final labels: exact + superset 100%, hidden-extension rate 0.35%. G3 pooled share **96.1%** (file-order blocks; threshold 80%), 0 performances set to X; diagnostics: window-index assignment 94.6%, pause-delimited 78.5%, bass constancy within blocks 85.7%; chords observed 2,192 vs expected 2,400 (triads 1,000 vs 1,248, sevenths 1,192 vs 1,152) ([content.json](../../reports/aux-audit-v1.1/guitar-techs/content.json)).
- **A5′ FAIL**: 10 performances (v1 seed 20261221, DI capture), 456 boundaries after excluding 6 clip-initial ones, **403/456 = 88.4%** within ±50 ms (threshold 90%). 12 captures lie outside the ±20 ms lag tolerance and are recorded as offsets. DI mask: 1.87 labelled hours after the mask ([timing.json](../../reports/aux-audit-v1.1/guitar-techs/timing.json)).
- **A6–A8** not run (stopped at A5′). Mechanical decision: **REJECT** under v1.1 as well.

### AAM (C1a, report only)

Recomputed A5 with C1: audio 655 boundaries, 0 clip-initial, **92.06%**; MIDI 204,389 boundaries, 0 clip-initial, 99.98%. Both identical to v1 ([timing_initial_rule.json](../../reports/aux-audit-v1.1/aam/timing_initial_rule.json)). The AAM decision stays under v1; its A7 passed in the joint run ([section 8](#8-joint-a7-results-22-december-2026)) and its A8 is pending in the joint session (D5, D6).

### A8 session size

The joint session has **20 excerpts, not 30** (AAM 10 + jazznet 10), because Guitar-TECHS failed at A5′ and has no A8 sample. Play order: `numpy default_rng(20261222).permutation`. Excerpts are in ignored `runs/aux-audit-v1.1/listening/session/01.wav`–`20.wav`; answers go to the per-dataset sheets `reports/aux-audit/aam/listening.csv` and `reports/aux-audit-v1.1/jazznet/listening.csv`.

## 4. Choices the protocol did not fix (declared by the implementer in the config)

Recorded as reported facts; this document draws no new conclusion from them.

1. **J4 operational test written after looking at the 3 clips.** The protocol names D/R/U but fixes no numeric test. The implementer wrote the test (R: MIDI notes in the first span and every RMS frame of that span < −40 dB; D: first cluster < 1 hop from t = 0, MIDI notes in the first span, loudest of the first 10 RMS frames ≥ −40 dB, no detected onset within 50 ms of the first cluster; otherwise U) after a first look at the 3 clips' MIDI notes, RMS levels and onsets, before the census and the A5′ gate ran.
2. **G3 block assignment by file order.** The j-th chord of the file goes to block j // size, index j % size. The implementer chose this after listing the per-window root candidates of 7 performances. That listing shows 12 chords per block for player P1 (triads and sevenths, with one empty 4 s window between blocks) and 13 per block for P2 (triads without pauses, sevenths with pauses), so the protocol's 13/12 sizes (assumption V1) do not match P1 triads or P2 sevenths. All three assignments are reported (file order 96.1%, window index 94.6%, pause-delimited 78.5%); only file order gates. The implementer reports that this did not change the decision (GT stopped at A5′).
3. **Numeral map reading.** Numerals are read case-insensitively after removing a trailing `7` (so i = 0, IV7 = 5, VI7 = 9); a numeral outside the map vetoes every tie.
4. **A4′ fit definition.** "Fit" = at least one G1 candidate, so G2/G3/aug X chords that have candidates count as fit; the resolved-label fraction (85.2%) is reported as a diagnostic.
5. **Gate placement.** J1 is gated in A3′, G3 in A4′, J4 in A5′.
6. **jazznet A8 pool.** Progression chords, now labelled in v1.1, join the A8 candidate pool.
7. **GT A5′ probe seed.** GT A5′ keeps the v1 seed 20261221 (the fresh seed of J3 applies to jazznet).

## 5. jazznet within-dataset duplicates (not gated)

A6 found **1,602 groups (3,439 clips) of byte-identical audio within jazznet, all chord clips, whose file names carry different labels** (for example `A-1-aug-chord-0`, `C#-1-aug-chord-2`, `F-1-aug-chord-1`) ([leakage.json](../../reports/aux-audit-v1.1/jazznet/leakage.json), field `within_duplicates`). A6 gates only on matches with GuitarSet/SWD, so this does not change any status. It is recorded because it matters for any later training protocol.

## 6. Next authorized action (manual, PhatLavar)

Done on 22 December 2026: the Kaggle run of A7, the import of the results ZIP and the first merge (section 8). Remaining:

1. Fill **A8** for the 20 excerpts: listen to `runs/aux-audit-v1.1/listening/session/01.wav`–`20.wav` in the order of [listening-session.csv](../../reports/aux-audit-v1.1/listening-session.csv). Write agree / disagree / unsure in the `answer` column of the per-dataset sheets ([AAM](../../reports/aux-audit/aam/listening.csv), [jazznet](../../reports/aux-audit-v1.1/jazznet/listening.csv)), and explain every disagree in the `note` column.
2. Rerun the merge with the same ZIP: `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage merge --results runs/imports/aux-audit-v1.1-nnls-probe-results.zip`.
3. Check the `note` column by hand. The locked v1 rule fails A8 if fewer than 8/10 agree **or** any disagree is left unexplained. The merge code (`a8_status` in [amend.py](../../src/acr/experiments/auxaudit/amend.py)) checks only the count, so its A8 status and the decision it prints do not cover the second condition.
4. Then the result-verifier (mode B) checks AAM (v1) and jazznet (v1.1) through A8 and applies the locked decision rule.

Not authorized: training with any of these datasets, admission, a v1.2 of Guitar-TECHS without a new reason, or downloads (SECD, isolated-guitar-chords, CASD, progressions-medium).

## 7. NOT verified

- A8 listening. For A7, see the limits listed in [section 8](#not-verified-for-a7).
- No result-verifier pass over v1.1 A0–A6 or the C1a report.
- From the protocol: per-file GT root sequences, the order of inversions within a file, the cause of the 2,192 vs 2,400 gap, the TiMidity render latency, and the meaning of the jazznet progression inversion field.
- The implementer's per-window root listing of 7 GT performances (choice 2) is not itself a receipt; the receipt records the per-performance block sizes and shares.

## 8. Joint A7 results (22 December 2026)

Returned file: `runs/imports/aux-audit-v1.1-nnls-probe-results.zip`, sha256 `9fab6468ad70dd97ee1426155224714072e9a8823de58d51ef5f799cd8212204`. The merged receipts are in commit `6bc0af8`. The result-verifier checked them independently (mode B) with its own script. The gate is the locked v1 A7 rule: fail if extraction fails on any probe.

| A7 | AAM | jazznet |
|---|---|---|
| Extraction succeeded | 10/10 | 10/10 |
| NNLS frames − expected frames (tolerance ±1) | 0 on all 10 | 0 on all 10 |
| Finite / non-negative (reported) | 10/10 | 10/10 |
| CPU s per audio hour | 43.277 | 94.848 |
| Verdict | **PASS** | **PASS** |
| Receipt | [nnls_probe.json](../../reports/aux-audit/aam/nnls_probe.json), [checks.json](../../reports/aux-audit/aam/checks.json) | [nnls_probe.json](../../reports/aux-audit-v1.1/jazznet/nnls_probe.json), [checks.json](../../reports/aux-audit-v1.1/jazznet/checks.json) |

The verifier also confirmed that the results manifest is byte-identical to the one in the Kaggle Input, that the recorded commit equals the tag (`9ec2d58`), and that all 20 probe hashes match the Input members and the local source audio.

**A8 is still pending** (20 excerpts, none answered), so there is no admission decision for either dataset. In both `checks.json` files, `mechanical_decision_so_far` still reads "pending (A7/A8 not yet returned)"; that fixed string is out of date for A7.

### NOT verified for A7

- Chroma values, the finite/non-negative flags, the emitted frame counts and extraction success are as reported by the run: the chroma was not returned and there was no Linux replay.
- CPU timings were checked only for arithmetic.
- That the run used the stated commit and tools is self-reported. The ZIP does not record which notebook ran.
- Chroma quality was not assessed.

### First Kaggle attempt: setup failure, no result

The first Kaggle run of a02 failed in the setup cell, before NNLS ran, and produced no result. The cell ran `unittest` with dotted names (`tests.test_aux_audit`), which did not resolve because `tests/` has no `__init__.py`. The inferred cause is a foreign `tests` package on Kaggle that shadowed the folder; the failure was reproduced locally with such a package. Commit `ec32f44` fixes the cell by using test discovery and adds a check to [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py).

- The tag `exp/aux-audit-v1.1` was not moved. The copy of a02 at the tag keeps the old line and must not be used; use the copy on `main`. The code that a02 checks out is still the tag.
- a01 keeps the same defect by PhatLavar's decision, as the superseded v1 record.
- [setup-verification.json](../../reports/aux-audit-v1.1/setup-verification.json) was not regenerated. It still has the pre-fix hashes of a02 and `tests/test_notebook_setup.py`, and the pre-merge hashes of the jazznet `checks.json` and `nnls_probe.json`.

### Constraint for a later training protocol: NNLS recipe

- As locked, A7 probed the base transform of [nnls.py](../../src/acr/data/nnls.py) (rollon 0).
- The current teacher F (B13 +Billboard, checkpoint sha256 `8e0b61a3…0b10`) was trained on rollon-1 caches. [chroma.py](../../src/acr/data/chroma.py) derives a separate rollon-1 transform for GuitarSet and SWD and reads Billboard's supplied chroma as released. The [B13 config](../../configs/baselines/billboard-mixture.json) names this recipe, and the input metadata in the returned B13 results ZIP records `spectral_rollon_percent: 1` for the F run. The Billboard release documents a 1% setting ([admission instruction](BILLBOARD_ADMISSION_INSTRUCTION.md)). The earlier B11/B12 runs used rollon 0.
- A later training protocol must therefore fix one recipe across all sources. A7 did not test rollon 1 on AAM or jazznet.
