# Proposed auxiliary chord data for teacher F

[Tiếng Việt](F_AUXILIARY_DATA_PLAN-VIE.md)

**Status: documentation only; deferred by the user on 2026-12-06. The [b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb) result is verified on 2026-12-07; see the status update below. No auxiliary dataset admission/download, code, configuration, notebook or training is to be started now.** A source survey and scoring (documentation only) was added on 2026-12-21; see [the dated section below](#source-survey-and-scoring--21-december-2026). **Training: [F-AUX-v1](../teachers/F_AUX_V1.md) stage 1 is run and verified: mixing HARM, pretraining PASS as a lead only; its confirmation, [F-AUX-v2](../teachers/F_AUX_V2.md), is run and verified: not confirmed, verdict SCHEDULE (25 December 2026). The training-length study [F-LEN-v1](../teachers/F_LEN_V1.md) is run and verified: LONGER HELPS, STILL IMPROVING, base recipe L8 (26 December 2026). Its follow-up [F-LEN-v2](../teachers/F_LEN_V2.md), 16,000 against 8,000 updates, is run and verified: NO USEFUL GAIN, base recipe stays L8 (27 December 2026). The AAM study [F-AAM-v1](../teachers/F_AAM_V1.md) is run and verified: NO USEFUL GAIN (28 December 2026). That study is closed, and L8 on songs stays the base recipe. PhatLavar reopened the search for training data for F the same day: see the [survey of 28 December 2026](#new-dataset-survey--28-december-2026). Training F with RWC-Pop, [F-RWC-v1](../teachers/F_RWC_V1.md), is run and verified: RWC HELPS on the same 110 exposed songs, candidate only (29 December 2026). PhatLavar's direction since then: RWC-Pop is not adopted yet; first find and check more new datasets ([29 December 2026](#direction-and-survey-update--29-december-2026)). The combined training, [F-MIX-v1](../teachers/F_MIX_V1.md), is run and verified: F's official training set is songs + RWC-Pop, and BPSD is not adopted (30 December 2026).** **Latest state: BPSD v3 ADMIT and JazzSAMBA INCONCLUSIVE, [AUX-AUDIT-v4, 29 December 2026](#audit-of-jazzsamba-and-bpsd-v3--29-december-2026-aux-audit-v4); RWC-Pop [AUX-AUDIT-v3, 28 December 2026](#rwc-pop-audit--28-december-2026-aux-audit-v3), ADMIT, candidate only; SECD [AUX-AUDIT-v2.2, 24 December 2026](#re-audit-of-secd-strict--24-december-2026-aux-audit-v22); isolated-guitar-chords [AUX-AUDIT-v2](#audit-of-secd-strict-and-isolated-guitar-chords--23-december-2026-aux-audit-v2); AAM and jazznet: [v1.2.1 and v1.2.2](#a8-result-and-aam-correction--23-december-2026-aux-audit-v121).**

## Question and proposed controls

After the [B4 CQT/chroma comparison](FRONTEND_COMPARISON_INSTRUCTION.md), investigate whether extra chord-labelled audio improves F beyond GuitarSet/SWD. Keep one declared frontend, architecture and training recipe within this later comparison. This concerns F only; it does not extend E or student training.

| Proposed arm | Training sources | Purpose |
|---|---|---|
| Control | GuitarSet + SWD | Fresh baseline under the same recipe |
| +SECD | Control sources + SECD | Measure string-mixture data contribution |
| +Isolated guitar | Control sources + isolated-guitar-chords | Measure isolated guitar data contribution |
| +Both | Control sources + both auxiliary sources | Measure their combined contribution |

These are proposed arms, not scheduled runs. Historical scores are context rather than substitutes for the fresh control. Feature selection and data addition are separate questions; do not change both and attribute all differences to extra data.

## Candidate sources and supervision limits

- [SECD](https://huggingface.co/datasets/ageroul/SECD): approximately two-second mixtures created by superposing recorded string notes, with root, quality and inversion metadata. These are not live ensemble performances or natural chord progressions. Check vocabulary mapping and audible support. Any auxiliary evaluation split must consider constituent source-note reuse; the Hub's single `train` pool is not a prescribed evaluation protocol.
- [Isolated guitar](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords): chord labels per clip; the card describes one player/one guitar and leading silence. The clip's chord label does not establish labels for silence, strumming gaps or decaying tails. Do not automatically map its `Noise` class to project `N`. Check recording/session grouping and duplication; this source alone cannot establish unseen-player generalization.
- F could benefit from clip-labelled audio, but labels must not simply be copied to every frame. Later choose and document justified frame masks or a clip-level auxiliary objective. An added objective/masking policy is part of the intervention.
- Keep main evaluation on the same real GuitarSet/SWD development recordings, with separate per-corpus scores. Auxiliary clip accuracy cannot independently establish timeline/segmentation quality. Neither candidate has been admitted to the project.

## Decisions reserved for later

Read b11 results before choosing the frontend. Then audit small samples, provenance, annotation semantics, vocabulary coverage, timing/silence handling and overlap. Prespecify source sampling, loss/masks, paired seeds/initialization, normalization, optimizer updates, checkpoint selection and primary metrics. Large clip pools must not silently dominate real recordings.

Control compute and exposure: fixed-budget replacement of core examples is a source-replacement study. Increasing updates to add examples changes compute too, requiring a suitable core-data replay control before attributing gains solely to diversity. Report Root/MajMin/Triads/Tetrads per corpus, per-quality support, X/N behavior and runtime. Overall recognition is primary; rare-quality gains must not conceal general degradation. Confirm promising findings with paired seed repeats before promotion.

## Current next action

**The b11 result review is complete; this auxiliary-data proposal awaits a later decision.** There is no executed auxiliary-data result or finalized sampling/budget choice. The frozen teacher report and existing b11 protocol remain unchanged while waiting.


## Status update — 7 December 2026

The [b11 result is now verified](FRONTEND_COMPARISON_INSTRUCTION.md#verified-gpu-result--7-december-2026): chroma improves overall recognition in this one-seed mixture screen, while E/rare-quality and segmentation limitations remain. The earlier waiting step is complete. This auxiliary-data study **remains deferred and documentation only**; no implementation, dataset admission or training follows automatically. Consider paired seed confirmation before reopening the data-addition design.


## Source survey and scoring — 21 December 2026

**Status: documentation only. No dataset is admitted, downloaded or trained; the shortlist awaits audit; this is not a locked protocol.** Recorded at PhatLavar's request. Student work (S2b) is out of scope here; the aim is to expand F's training data first.

Context: teacher F is BTC on NNLS chroma with vocabulary N + 12 roots × 14 qualities (maj, min, dim, aug, sus2, sus4, maj6, min6, 7, min7, maj7, minmaj7, hdim7, dim7). Current F training sources: GuitarSet, SWD, Billboard (supplied chroma).

### Scoring criteria (approved by PhatLavar)

Each criterion is scored 0–2 (maximum 12):

1. Legally usable audio available.
2. Licence permits training.
3. Label type (time-aligned segments vs clip-level).
4. Coverage of F's 14 qualities.
5. Domain match to Billboard/GuitarSet/SWD.
6. Scale.

Hard vetoes: no legal audio, or a licence forbidding training.

Markings: "verified" means checked on the named source during the survey; "per paper" / "per HF metadata" means taken from that document only; "NOT verified" means not checked.

### Shortlist for audit

| Source | Audio | Licence | Labels | Vocab | Domain | Scale | Total |
|---|---|---|---|---|---|---|---|
| [AAM](https://zenodo.org/records/5794629) | 2 | 2 | 2 | 0 | 1 | 2 | 9 |
| [jazznet](https://arxiv.org/pdf/2302.08632.pdf) | 2 | 1 | 1 | 2 | 1 | 2 | 9 |
| [Guitar-TECHS](https://arxiv.org/pdf/2501.03720) | 2 | 2 | 1 | 1 | 2 | 1 | 9 |
| [SECD](https://huggingface.co/datasets/ageroul/SECD) | 2 | 2 | 1 | 1 | 0 | 2 | 8 |
| [isolated-guitar-chords](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) | 2 | 2 | 1 | 1 | 2 | 0 | 8 |
| [CASD](https://research-portal.uu.nl/en/publications/chordify-annotator-subjectivity-dataset/) (evaluation only) | 1 | 1 | 2 | 2 | 2 | 0 | 8 |

- **AAM** (Zenodo 5794629): CC BY 4.0 (verified on Zenodo). 3,000 synthetic tracks; labels exactly aligned to audio. Only maj/min + N labels (per [arXiv 2508.05878](https://arxiv.org/html/2508.05878v1)). That paper reports that AAM helps when mixed with a small real set but transfers poorly alone (e.g., BTC trained on AAM only: Root 51.74 on Winterreise vs 79.46 when trained on Winterreise). Mixes ~44 GB (3 × 14.7 GB); full release 209.6 GB.
- **jazznet** (arXiv 2302.08632): TiMidity-synthesized piano, 16 kHz. Covers 12 of 14 qualities (maj, min, aug, dim, sus2, sus4, 7, maj7, min7, hdim7 (min7b5), dim7, sixth); missing min6 and minmaj7. 146,880 progressions at fixed tempo (60 bpm, two chords per measure), so per-chord timing is derivable. The hours figures in the paper are internally inconsistent. Licence NOT verified.
- **Guitar-TECHS** (arXiv 2501.03720): CC BY 4.0 per paper (not checked on the dataset page). Electric guitar, home rooms, 4 capture perspectives, 2 players for chords; ~2 h 40 min of chord material (three-note 1:23:12, four-note 1:16:48); 8 qualities (maj, min, aug, dim, maj7, min7, 7, hdim7); 4 s per chord clip; per-string MIDI notes. Chromatic ascending, not natural progressions.
- **SECD** (HF ageroul/SECD): cc-by-4.0 per HF metadata. String-note superpositions; risk of source-note reuse across splits.
- **isolated-guitar-chords** (HF severyn-k): ~780 clips, one player; leading silence needs masking.
- **CASD**: evaluation only, not training. Adds 4 annotators' labels for 50 Billboard songs (usable with the existing chroma). Must check which billboard-v1 split these songs fall in to avoid test contact. Licence NOT verified (source page returned 403).

### Conditional / later

- [POP909](https://arxiv.org/pdf/2008.07142)-CL rendered to audio (~8): rich vocabulary, pop domain, but the rendering pipeline is itself an intervention; licence not checked. *(Update, 30 December 2026: checked, and first in the [new survey](#survey-for-maj7-dim-and-sus--30-december-2026).)*
- Slakh2100 (~6): chords derived from MIDI, noisy; licence not checked.
- RWC-Pop: only if the lab purchases RWC. *(Update, 28 December 2026: no purchase is needed any more. The audio is on Zenodo under CC BY-NC 4.0; see the [new survey](#new-dataset-survey--28-december-2026).)*

### Rejected

- Licence veto: [IDMT-SMT-Chords](https://www.idmt.fraunhofer.de/en/publications/datasets/chords.html) and [IDMT-SMT-Chord-Sequences](https://www.idmt.fraunhofer.de/en/publications/datasets/chord-sequences.html) (CC BY-NC-ND 4.0, "provided for evaluation purpose"; Chord-Sequences is a similarity set, not ACR labels).
- No legal audio: Isophonics, USPop2002, Robbie Williams, [JAAH](https://mtg.github.io/JAAH), Wagner Ring, BPS-FH; [Hooktheory/HLSD](https://arxiv.org/pdf/2212.01884) and [JSIR](https://arxiv.org/pdf/2610.15356) (YouTube audio only; conflicts with the CC BY/BY-SA/CC0 recommendation in the [S2b sketch](../student/S2B_SKETCH.md)); Filosax (restricted access, backing tracks must be purchased).
- Leakage risk: [guitar-chord-mix](https://huggingface.co/datasets/ryangowe/guitar-chord-mix) (partly derived from GuitarSet, may include protected player 04).
- Symbolic only, not for F training: [ChoCo](https://github.com/smashub/choco) symbolic partitions, [Chordonomicon](https://huggingface.co/datasets/ailsntua/Chordonomicon) (possible later HMM transition prior), DadaGP, Rock Corpus.

### Open issues before any training design

1. AAM's maj/min-only labels would teach F that sevenths are absent under 170-class CE. Options: a loss restricted to root+triad, or inspecting the MIDI for sevenths labelled maj.
2. Clip-label sources (jazznet, Guitar-TECHS, SECD, isolated-guitar-chords) need a silence/decay-tail masking policy, as already warned in this plan.
3. Fixed source-sampling ratios so that large synthetic pools do not dominate real data.

### Next step

PhatLavar decides whether to audit the shortlist (AAM, jazznet, Guitar-TECHS first). No admission, download or training is authorized.

### Audit update — 22 December 2026

PhatLavar approved the audit of AAM, jazznet and Guitar-TECHS. The locked protocol AUX-AUDIT-v1 (LOCKED by PhatLavar on 2026-12-21) was implemented and run for checks A0–A6: [AUX_AUDIT_V1.md](AUX_AUDIT_V1.md) ([Vietnamese](AUX_AUDIT_V1-VIE.md)). Status: implemented, locally checked; A7/A8 pending; nothing verified by the result-verifier yet. Mechanical statuses: AAM A0–A6 pass with the root+triad-only mask triggered (hidden-extension rate 19.1%), A7/A8 pending; jazznet REJECT at A5; Guitar-TECHS REJECT at A4. Licence update: jazznet is `cc-by-4.0` in the Zenodo API record (7192653), so its survey mark "Licence NOT verified" above is now settled; Guitar-TECHS is also `cc-by-4.0` in its Zenodo record (14963133). The survey entries above are left as written on 21 December. No dataset is admitted and no training is authorized.

### Audit amendment — 22 December 2026 (AUX-AUDIT-v1.1)

PhatLavar locked a post-hoc amendment, AUX-AUDIT-v1.1 (LOCKED by PhatLavar on 2026-12-22, decisions D1–D7), that re-audits jazznet and Guitar-TECHS with new label and boundary rules under the unchanged v1 thresholds: [AUX_AUDIT_V1_1.md](AUX_AUDIT_V1_1.md) ([Vietnamese](AUX_AUDIT_V1_1-VIE.md)). Code commit `9ec2d58`, tag `exp/aux-audit-v1.1`. Status: implemented, locally checked; the joint A7 (Kaggle CPU) and joint A8 (20 excerpts) are pending; nothing verified by the result-verifier yet. Mechanical statuses: jazznet passes A0–A6 (A7/A8 pending); Guitar-TECHS is REJECT at A5′ (403/456 = 88.4%, threshold 90%); AAM's recomputed A5 is identical to v1 and its A7/A8 wait for the joint run. Not gated but recorded for any later training protocol: 1,602 groups of byte-identical jazznet chord clips carry different labels. The v1 REJECTs stay recorded. No dataset is admitted and no training is authorized.

### A7 results — 22 December 2026 (AUX-AUDIT-v1.1)

This updates the A7 status in the two sections above. The joint A7 NNLS probe is back from Kaggle and verified by the result-verifier: **PASS for AAM (10/10) and for jazznet (10/10)**, with all frame differences 0 ([details and limits](AUX_AUDIT_V1_1.md#8-joint-a7-results-22-december-2026)). A8 is pending: 20 excerpts, none answered. Neither dataset is admitted and no training is authorized.

Constraint for a later training protocol: A7 probed the base NNLS transform (rollon 0), while the current teacher F was trained on rollon-1 caches. The protocol must fix one recipe across all sources; rollon 1 was not tested on AAM or jazznet.

### A8 result and AAM correction — 23 December 2026 (AUX-AUDIT-v1.2.1)

This updates the A8 status in the sections above. A8 is now an automated audio-pitch check instead of listening, and it is **PASS for AAM (94.88%) and for jazznet (99.88%)**, checked by the result-verifier ([results and limits](AUX_AUDIT_V1_2.md)).

- **jazznet:** ADMIT-WITH-MASK, as a candidate. Two masks apply: notes within MIDI 21–116, and X before the onset or below −40 dB. Any split must group by audio hash.
- **AAM:** ADMIT with full maj/min labels and no mask, as a candidate. The correction run `aux-audit-v1.2.2` gives 81.60% fit and 0.10% hidden extensions, reproduced by the result-verifier.
- **Correction:** the 19.1% hidden-extension rate and the root+triad-only mask quoted for AAM on 22 December include Demo mixdowns that the locked rule should have left out. Without them the result-verifier measured 0.10%, with fit 81.60% instead of 82.34%, and no mask ([details](AUX_AUDIT_V1_2.md#4-aam-an-error-in-a4)).

For 18.40% of AAM label time, the chord and bass tracks do not support the label. Whether to leave out or down-weight that time is an open option for the training protocol.

No training is authorized. Notes for the later training protocol are in [AUX_AUDIT_V1_2.md, section 6](AUX_AUDIT_V1_2.md#6-notes-for-the-later-training-protocol-nothing-decided-nothing-trained).

## Direction — 23 December 2026

Confirmed by PhatLavar: teacher F keeps NNLS24 chroma and the agreed architecture. The work now is to gather enough accessible datasets. The student is deferred.

## New dataset survey — 23 December 2026

Survey by the main session. **None of these datasets is audited or admitted.**

| Dataset | Status | Facts and reason |
|---|---|---|
| [SECD](https://huggingface.co/datasets/ageroul/SECD), strict subsets | **Next audit candidate** | 13,266 clips of about 2 s; 8 qualities; audible duration given per note. A label is valid only while all its notes sound |
| [isolated-guitar-chords](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) | **Next audit candidate** | 774 maj/min clips and 6 noise clips. The `rodriler/...` dataset is an identical copy |
| IDMT-SMT-Chord-Sequences | On hold | Licence conflict: Zenodo says CC BY 4.0; the IDMT page says CC BY-NC-ND, evaluation only. It was listed as rejected on 21 December |
| Audio Piano Triads ([Zenodo 5217057](https://zenodo.org/records/5217057)) | Later | CC BY 4.0, 4.21 GB; overlaps with jazznet |
| Lo-Fi Chords ([Zenodo 17819350](https://zenodo.org/records/17819350)) | Rejected | Its JSON has no chord labels |
| Ukulele | Rejected | Non-commercial licence |
| Chords1217 | Rejected | Non-commercial licence, and access is gated |

SECD strict, isolated-guitar-chords and the Lo-Fi JSON were downloaded with PhatLavar's approval: 789 files, 1,290,332,818 bytes, all published hashes matched. Receipts are in `data/raw/aux/<name>/download-receipt.json` (ignored by Git).

SECD strict and isolated-guitar-chords have since been audited; see the next section.

## Audit of SECD strict and isolated-guitar-chords — 23 December 2026 (AUX-AUDIT-v2)

**Updated on 24 December 2026:** the audit is complete and checked by the result-verifier, including A7 on Kaggle (10/10 clips for each dataset; [results and limits](AUX_AUDIT_V2.md)). This updates the status of both datasets in the survey table above. Both are for the train side only, never for scoring F.

- **isolated-guitar-chords: ADMIT-WITH-MASK**, candidate only. 735 clips, 1.030 h after masks. A4 is not applicable.
- **SECD strict: INCONCLUSIVE under v2**, because control K4 is invalid (174/200 = 87.0%, needs 90%). Superseded by v2.2, next section.

The next step is in the section below.

## Re-audit of SECD strict — 24 December 2026 (AUX-AUDIT-v2.2)

**SECD strict: ADMIT-WITH-MASK**, candidate only, train side only, checked by the result-verifier ([results and limits](AUX_AUDIT_V2_2.md)). With a new tuning measurement and a 0.50 s time cap, P1 is 97.73% and K4 is 200/200. 10,727 clips and 1.442 h are kept, of which 0.335 h have the NNLS window fully inside the span. The run was not blind.

**Open:** at least 18 source notes sound 55–240 cents from their listed pitch, in 510 kept clips (4.8%). No gate catches this.

**Follow-up, AUX-AUDIT-v2.3: INCONCLUSIVE.** A rule to find and remove clips with mis-pitched notes failed its synthetic validation (false alarms 1.15%, at most 0.5% allowed). SECD audio was not measured and no clip was removed, so these notes remain a known label error for any later training ([details](AUX_AUDIT_V2_2.md#7-follow-up-aux-audit-v23-inconclusive)).

**Decided by PhatLavar on 2026-12-24:** SECD is on hold, and a training protocol for F was started; see the next section.

## Training protocol F-AUX-v1 — 25 December 2026

**Run on Kaggle and verified.** [F-AUX-v1](../teachers/F_AUX_V1.md) stage 1 trains F with jazznet and isolated-guitar-chords. It replaces the proposed arms at the top of this plan. AAM is not downloaded; stage 2 needs its own go. The guitar set is for internal research only, because its rights questions are unanswered.

**Results (Billboard dev Tetrads, 3 seeds):** C0 49.74, C1 50.24, M 49.37, P 51.40.

- **M (clips mixed into song batches, primary): HARM.** N recall falls from 52.58 to 27.73. The mixed clips are dropped.
- **P (clips first, then songs, secondary): PASS**, +1.168 against C1 with a limit of +1.0. An exploratory lead, not a candidate; it also had 500 more weight updates than C1.
- The frozen F + HMM teacher is unchanged. [Results and limits](../teachers/F_AUX_V1.md#10-results-25-december-2026).

## Confirmation protocol F-AUX-v2 — 25 December 2026

**Run on Kaggle and verified.** [F-AUX-v2](../teachers/F_AUX_V2.md) compares P with S, the same schedule with songs instead of clips, and with C0, on 6 new seeds. It uses the same auxiliary data; nothing protected is opened and nothing new is downloaded. The AAM download stays unauthorized.

N labels in the training data, counted from the caches: 0.98 h of 19.3 h in Billboard (5.1%, all 367 songs); none in GuitarSet, SWD, jazznet or guitar.

**Results (Billboard dev Tetrads, 6 seeds):** P 51.46, S 50.74, C0 49.74. **Verdict: SCHEDULE.**

- P is not confirmed: +0.721 against S, with +1.0 required. It is not a candidate; the frozen F + HMM teacher stays.
- The label SCHEDULE rests on S − C0 = +1.0011, a margin of 0.0011. NOT CONFIRMED would also keep the current F.
- [Results and limits](../teachers/F_AUX_V2.md#11-results-25-december-2026).

## Training length F-LEN-v1 — 26 December 2026

**Run on Kaggle and verified.** [F-LEN-v1](../teachers/F_LEN_V1.md) trains F on the existing songs for 2,000, 4,000 and 8,000 updates, on 6 new seeds. Its verdict names the base recipe for later AAM comparisons, so that undertraining is not mistaken for a data effect. It uses no auxiliary data and opens nothing protected.

An AAM comparison still needs its own protocol, with a fresh control at the chosen length. The AAM download stays unauthorized.

**Results (Billboard dev Tetrads, 6 seeds):** C0 (2,000 updates) 49.62, L4 (4,000) 51.87, L8 (8,000) 53.48. **Verdict: LONGER HELPS, STILL IMPROVING.**

- The base recipe for later data comparisons is **L8**, stated as "not shown to have converged".
- The F-AUX-v1 and F-AUX-v2 comparisons were made with the 2,000-update recipe. Their results are not shown to hold for L8; their verdicts stay as recorded.
- The frozen F + HMM teacher does not change. [Results and limits](../teachers/F_LEN_V1.md#12-results-26-december-2026).

**Decided on 26 December 2026:** the run beyond 8,000 updates is F-LEN-v2, below.

## Training length F-LEN-v2 — 26 December 2026

**Run on Kaggle and verified on 27 December 2026.** [F-LEN-v2](../teachers/F_LEN_V2.md) compares 16,000 with 8,000 updates on the existing songs, on 6 new seeds. It also records, without applying it, where an early-stopping rule would have stopped. The study uses no auxiliary data and opens nothing protected.

**Results (Billboard dev Tetrads, 6 seeds):** L8 (8,000 updates) 53.84, L16 (16,000) 54.08. **Verdict: NO USEFUL GAIN.**

- The base recipe for later data comparisons stays **L8**. F must not be called converged.
- At the last checkpoint L16 is 0.87 points above L8, in all 6 seeds. This is an observation only; the locked rules forbid a rescue by the last checkpoint.
- Early stopping (report only): SAFE, SAVES LITTLE; the rule is not cleared for use.
- The frozen F + HMM teacher does not change. [Results and limits](../teachers/F_LEN_V2.md#14-results-27-december-2026).

**Order of work:**

1. F-LEN-v2: done. There is no 32,000-update study before AAM.
2. The AAM protocol, at 8,000 updates with a fresh control: done as F-AAM-v1, below.

## AAM training study F-AAM-v1 — 27 December 2026

**Run on Kaggle and verified on 28 December 2026.** [F-AAM-v1](../teachers/F_AAM_V1.md) asks whether 4 AAM windows per update help F more than 4 replayed song windows (C1) and more than the base recipe L8 (C0), on 6 new seeds. It takes up what F-AUX-v1 had planned as stage 2, under its own protocol.

- **Before any training,** eight automatic steps checked all 1,000 songs on PhatLavar's computer, with fixed stop rules. All 8 passed: 95.16% of 69,647 chord segments fit their label best (80% required), 0 songs flagged, 34.14 h with labels in 984 songs ([details](../teachers/F_AAM_V1.md#18-results)).
- **To be adopted as a candidate,** AAM had to gain at least 1.0 point on Billboard dev Tetrads over C1 and over C0, at the last checkpoint, and hold nine limits.

**Results (Billboard dev Tetrads, 6 seeds, last checkpoint):** C0 53.59, C1 53.79, A 53.93. **Verdict: NO USEFUL GAIN.**

- A − C1 is +0.144 and A − C0 is +0.344, with +1.0 required for both.
- `min7` recall falls by 6.08 points (limit 2.0), in all 6 seeds; `min` recall rises by 5.83. Time under sevenths misses its limit by 0.010. The verdict does not depend on these limits, and AAM HURTS does not apply.
- **Closed (FAAM-D9):** auxiliary data for F stops, and L8 on songs stays the base recipe. There is no ratio sweep, second ZIP or extra seed. *(PhatLavar reopened the search for other data later the same day: [survey](#new-dataset-survey--28-december-2026).)*
- These 110 songs have now been used by five studies in this series, so the result says nothing about new songs.
- The frozen F + HMM teacher does not change. [Results and limits](../teachers/F_AAM_V1.md#training-28-december-2026-no-useful-gain).

**Next step:** the [new dataset survey](#new-dataset-survey--28-december-2026) below. The HMM recalibration protocol for F-LEN-v1's L8 ([details](../teachers/F_AAM_V1.md#next-step)) was offered and not taken up; it stays open and unapproved.

## New dataset survey — 28 December 2026

**PhatLavar reopened the search for training data for F on 28 December 2026, after F-AAM-v1.** This replaces "auxiliary data for F is closed" as the next step. F-AAM-v1's verdict and rules do not change. **RWC-Pop has since been audited: ADMIT, candidate only ([AUX-AUDIT-v3](AUX_AUDIT_V3.md)). No other dataset below is audited or admitted, and no training is authorized.**

### Decisions (PhatLavar, 28 December 2026)

1. **Keep searching for datasets for F.** Diverse chord qualities come first. Single-chord audio is acceptable, and audio is preferred. Any new training study needs its own protocol and approval.
2. **Data under a NonCommercial (NC) licence is accepted** for this non-commercial research. Under [Creative Commons' cautious guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/), a model trained on such data must stay non-commercial. A model that has seen RWC must therefore be labelled as such and kept apart from the current F. This is not legal advice. The earlier NC rejections of Ukulele and Chords1217 are not reopened; Chords1217 is also gated.
3. **The RWC-Pop download is approved:** audio from Zenodo (about 4.1 GB) and labels from GitHub.
4. **The HMM recalibration protocol was offered and not taken up.** It stays open and unapproved, and it is not the next step.

### RWC-Pop download

- **Labels: downloaded and hash-checked.** 206 small files, 794,136 bytes, commit `0a1a6c31dbe73a7f5d44f7caef8cd0999402a4c2` of [rwc-annotations](https://github.com/rwc-music/rwc-annotations).
- **Audio:** [Zenodo record 18656623](https://zenodo.org/records/18656623), `RWC-P.zip`, 4,071,840,278 bytes, md5 `960a11a2d7fb603ad0dae8428f53d4f0`.
- **Audio status, final (28 December 2026): downloaded and checked.** The md5 matches. 100 WAV files, 44.1 kHz, stereo, 16-bit, 6.727 h, every CRC checked.
- **MIDI:** 102 files, 6,150,503 bytes, same commit as the labels. Approved with the audit protocol.
- **In total:** 310 files, 4,078,785,359 bytes, all published hashes match. The download receipt is `data/raw/aux/rwc-pop/download-receipt.json` (ignored by Git).

### Candidates

Scores use the [six approved criteria](#scoring-criteria-approved-by-phatlavar), 0–2 each, in this order: audio, licence, label type, coverage, domain, scale. They rest on metadata and label files only.

| Dataset | Score | Licence | Size | Labels | Not checked or known limits |
|---|---|---|---|---|---|
| **RWC-Pop** ([audio](https://zenodo.org/records/18656623), [labels](https://github.com/rwc-music/rwc-annotations), [paper](https://transactions.ismir.net/articles/10.5334/tismir.326)) | 2/1/2/2/2/1 = **10** | CC BY-NC 4.0 | 100 pop songs, 6.78 h labelled | start, end and chord; by Cho and Bello, converted in April 2026 | label timing against the 2026 audio; *checked since, in [AUX-AUDIT-v3](AUX_AUDIT_V3.md)* |
| **BPSD v3** ([data](https://zenodo.org/records/25488518), [paper](https://transactions.ismir.net/articles/10.5334/tismir.196)) | 2/2/2/1/1/1 = **9**, provisional | CC BY 3.0 | 32 Beethoven first movements × 4 public-domain recordings: 128 WAV, 1.99 GB zipped, about 14.6 h (sum of the paper's table) | chord files with Harte shorthand, derived from BPS-FH | chord shares not counted (Zenodo timed out); only 32 distinct works |
| **JazzSAMBA** ([data](https://zenodo.org/records/24626406), [paper](https://arxiv.org/html/2609.34931)) | 2/1/1/2/1/1 = **8** | CC BY-NC-SA 4.0 | 76 jazz standards; preferred mixtures 8.1 h, 2.57 GB | from written lead sheets, time-aligned, so players may differ from the label | 50 asynchronous songs not counted; some tunes may also occur in Billboard |

### Chords in RWC-Pop

Share of labelled time, counted by base quality:

| `maj` | `min` | `min7` | `maj7` | `7` | with modifiers | N | `maj6` | `sus4` | `dim` | `sus2` | `aug` | `hdim7` | `min6` | `dim7` | `minmaj7` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 44.3% | 14.4% | 14.3% | 8.2% | 7.2% | 2.9% | 2.5% | 2.3% | 1.4% | 0.8% | 0.6% | 0.4% | 0.4% | 0.3% | 0.1% | 0.0% |

The three sevenths together (`7`, `min7`, `maj7`) take 29.7%. Compared with the Billboard songs F already trains on:

| Source | `7` | `min7` | `maj7` |
|---|---|---|---|
| RWC-Pop, 6.78 h | 0.49 h | 0.97 h | 0.56 h |
| Billboard training songs (367), 22.0 h | 2.59 h (11.7%) | 1.96 h (8.9%) | 0.88 h (4.0%) |

**How this is counted:** ninths, elevenths and thirteenths count with their sevenths. The Billboard row also counts chords with modifiers under their base quality, and its 22.0 h include 2.7 h of chords that F has no class for. F gives those extended chords no label. By F's own classes the hours for `7`, `min7` and `maj7` are 0.47, 0.93 and 0.50 in RWC-Pop, and 2.12, 1.70 and 0.68 in Billboard ([Billboard receipt](../../reports/p0/qualities.csv), [RWC-Pop receipt](../../reports/aux-audit-v3/a-labels.json)).

**JazzSAMBA,** counted on its 26 synchronous songs only (2.53 h): `7` 33.0%, `min7` 25.2%, `maj7` 17.0%, plain `maj` 10.9%, plain `min` 7.7%, `hdim7` 2.4%, `dim7` 1.3%; sevenths 75.3%.

### Later or low value

| Dataset | Facts |
|---|---|
| MAPS | piano, about 31 GB, CC BY-NC-SA 2.0 FR, behind a form; chord types not stated |
| Multi-Keyboard 36-Class Piano Chord ([Zenodo 21077144](https://zenodo.org/records/21077144)) | CC BY 4.0; `maj`, `min` and `dim` in one octave |
| OGCP pilot (`Zaosusu/ogcp-pilot`) | 660 guitar clips, 14 chord classes, CC BY 4.0 |
| RWC Instruments ([Zenodo 17170844](https://zenodo.org/records/17170844)) | single notes, CC BY-NC 4.0 |
| IdolSongsJp | 15 songs, non-commercial; access not found |

### Not usable

| Dataset | Reason |
|---|---|
| IDMT-SMT-Chords | its page says "for evaluation purpose"; CC BY-NC-ND 4.0 |
| osu2017 | 142 tracks, labels only; the audio comes from third-party game mirrors |
| `SebastianBodza/decider-audio-pop909` | test split only; licence "other" |
| `Leon299/chords1217`, `GVDVET/Chords`, `Leon299/chords_dataset` | no dataset card, no licence |
| `Leon299/muse-cn-chord`, `ohollo/lmd_chords`, `PsiPi/captioned-ChordStream` | no audio |
| `ffatty/5000-chords` | empty |

Among single-chord sets on Hugging Face, none was found that is better than jazznet, which F-AUX-v1 and v2 already tested.

### Limits of the survey

- Only Zenodo, GitHub, Hugging Face and web search were used. It is not exhaustive.
- GitHub's search limit stopped one query, and the DAFx 2026 paper could not be opened.
- NNLS24 needs audio. A 12-bin chroma cannot be converted to it, and a CQT could at best approximate it.

### Next step

The audit of RWC-Pop is done; see the next section.

## RWC-Pop audit — 28 December 2026 (AUX-AUDIT-v3)

**RWC-Pop is ADMIT, as a candidate only, checked by the result-verifier.** Protocol LOCKED by PhatLavar on 2026-12-28 ([rules, results and limits](AUX_AUDIT_V3.md)).

- **Kept:** 94 of 100 songs, 6.103 h labelled, 1.780 h of sevenths; no chord type is masked. The minimums were 50 songs, 3.5 h and 0.9 h.
- **Timing:** 94 of 99 songs fit without a move. **Pitch:** the label fits best in 82.56% of segments (80% required).
- **Weak point:** `min7` and `maj7` rest on the MIDI files alone, because the sound meter failed its known-answer test for these two types.
- **For training:** six songs stay out, P096 is doubtful, and plain minor labels have a sounding seventh in the MIDI for 33% of their time ([what a training protocol must know](AUX_AUDIT_V3.md#6-what-a-training-protocol-must-know)).
- **Licence, CC BY-NC 4.0:** every model trained on it, and every student of such a model, is labelled non-commercial.
- **NOT verified:** any benefit for training F, and whether the labels and the MIDI were made independently.

**Next step then (since done):** a training protocol for F with RWC-Pop; see the next section.

## Training F with RWC-Pop — 28 December 2026 (F-RWC-v1)

**Run on Kaggle and verified on 29 December 2026: RWC HELPS, candidate only.** [F-RWC-v1](../teachers/F_RWC_V1.md) asks whether 4 RWC-Pop windows per update help F with sevenths more than 4 replayed song windows (C1) and more than the base recipe L8 (C0), on 6 new seeds.

- **Data stage:** 7 of 7 checks pass; 93 songs, 2,297 windows, 6.027 h with labels.
- **To pass,** RWC must bring at least 2.0 points more of the sevenths right than both other arms, compared at equal count, with no overall loss and ten limits kept.
- **Result:** +4.31 against C1 (song interval [1.75, 7.17]) and +4.83 against C0. Overall Tetrads rise by 1.90 and 1.80, and all ten limits hold.
- **The gain is mostly `min7`.** `7` barely moves against C1 (+0.69), and `maj7` has little data.
- **Limit:** this is the sixth study on the same 110 exposed songs, so it is promising on these songs only. The new F is a candidate; the frozen F + HMM does not change.
- **Licence:** every model trained on RWC, and every student of such a model, is non-commercial.

[Results and limits](../teachers/F_RWC_V1.md#training-29-december-2026-rwc-helps-candidate-only). What follows is in the next section.

## Direction and survey update — 29 December 2026

**Decision (PhatLavar, 29 December 2026): RWC-Pop qualified, but it is not adopted into F's official training set yet.** First find and check more new datasets. Once enough of them qualify, combine them and train together. Meanwhile L8 on songs stays the base recipe, and the frozen F + HMM is unchanged.

**Survey update,** by the main session, from published metadata and label files only. No audio was opened and nothing is admitted.

| Dataset | What is new | State |
|---|---|---|
| **JazzSAMBA** ([Zenodo 24626406](https://zenodo.org/records/24626406), CC BY-NC-SA 4.0) | all 76 songs counted: 8.03 h labelled in the preferred takes | next audit |
| **BPSD v3** ([Zenodo 25488518](https://zenodo.org/records/25488518), CC BY 3.0) | one of the four public-domain versions counted: 32 movements, 3.65 h | next audit |
| FaiSonic MMD ([GitHub](https://github.com/Kreuzter0421/FaiSonic-MMD), arXiv 2611.13503) | new lead: 500 pop songs (250 Chinese, 250 English), chords by professional musicians | not usable now: no audio, mel spectrograms only, no licence stated |
| JAAH | checked again: the public chroma has 12 bins, F needs 24; already tried in P2 | not usable for F |
| JSIR | 267 jazz recordings, 25.6 h; audio only as YouTube identifiers | not usable |
| Jazz Trio Database | audio restricted; the sources seen describe timing, not chord labels | not usable now |

**JazzSAMBA, hours by chord type:**

| Songs | Hours | `7` | `min7` | `maj7` | `hdim7` | `dim7` | Sevenths (`7`, `min7`, `maj7`) | Time with extensions or alterations |
|---|---|---|---|---|---|---|---|---|
| 26 synchronous | 2.53 | 0.84 | 0.64 | 0.43 | not given | not given | 75.3% | 10.5% |
| 50 asynchronous | 5.50 | 1.98 | 1.57 | 0.77 | 0.17 | 0.12 | 78.5% | 14.7% |

- F ignores chords with extensions or alterations, so the usable hours will be lower.
- One song shares its title with one of the 883 Billboard titles: "Almost Like Being in Love", in the protected test partition. The match is by title only. The song is to be left out.

**BPSD v3, one version:** `maj` 42.9%, `7` 27.6% (1.01 h), `min` 16.9%, `dim7` 6.7%, `dim` 2.3%, `min7` 1.5%, `hdim7` 1.0%, `maj7` 0.2%. The four versions together hold about 14.6 h, but only 32 different works.

**Next step then (since done):** the audit of JazzSAMBA and BPSD v3; see the next section.

## Audit of JazzSAMBA and BPSD v3 — 29 December 2026 (AUX-AUDIT-v4)

**BPSD v3 is ADMIT; JazzSAMBA is INCONCLUSIVE. Both were checked by the result-verifier with separate code.** Protocol LOCKED by PhatLavar on 2026-12-29 ([rules, results and limits](AUX_AUDIT_V4.md)).

- **BPSD v3: on the list for the later combined training.** 124 of 127 recordings and all 32 works are kept: 3.550 h with each work counted once, `7` 0.987 h. The labels fit the pitch in 88.2% of segments (80% needed). `maj7` is masked, because too few works have it.
- **JazzSAMBA: not on the list, not rejected.** The pianist's notes confirm 60.6% of the labels (70% pass, 50% fail). 45 songs and 2.056 h are left, against 3.0 h needed. The piano MIDI of all 25 "together" songs runs on a wrong clock ([details](AUX_AUDIT_V4.md#3-what-to-know-about-jazzsamba)).
- **A pass does not show that BPSD helps F.** AAM passed its audit and did not help.
- **For a combined training:** draw BPSD by work, and give credit (CC BY 3.0) ([list](AUX_AUDIT_V4.md#4-what-a-combined-training-must-know-about-bpsd)).

**Reference check after the audit, no new verdict:** on hand-made jazz voicings (Chord-Jazzification) the same rule gives 86.9%. By the reading fixed beforehand, this says nothing about whether 70% is fair for played jazz; JazzSAMBA stays INCONCLUSIVE ([details](AUX_AUDIT_V4.md#reference-check-after-the-audit-29-december-2026)).

**Datasets for F then** (now: [next section](#combined-training-f-mix-v1--29-december-2026))**:** RWC-Pop qualified and helped F in F-RWC-v1, adoption postponed; BPSD v3 qualified, never trained on; JazzSAMBA inconclusive. `maj7` is still the scarcest type.

**Next step then (since decided):** the combined training; see the next section.

## Combined training F-MIX-v1 — 29 December 2026

**Run on Kaggle and verified on 30 December 2026: SONGS + RWC; BPSD not adopted.** [F-MIX-v1](../teachers/F_MIX_V1.md), LOCKED by PhatLavar on 2026-12-29, asks which data goes into F's official training set: songs only (C0), songs + RWC-Pop (R), or songs + RWC-Pop + BPSD v3 (RB), on 6 new seeds.

- **Step 1:** R must beat C0 by at least 2.0 points on sevenths at equal count. If it fails, the set stays songs only.
- **Step 2:** BPSD is added only if RB beats R by at least 1.0 point.
- **No outcome leads to another training run.** The frozen F + HMM does not change.
- **BPSD is drawn by work and length,** `maj7` is ignored, and credit is needed. R, RB and their students are non-commercial because of RWC.

**Result:**

- **Step 1 passes:** R − C0 is +5.89 (song interval [3.21, 8.79]), and all ten limits hold.
- **Step 2 fails:** RB − R is +0.88, the song interval [−1.44, 3.26] includes 0, and `min7` recall falls by 2.84 (limit 2.0).
- For BPSD this means "no gain shown", not "BPSD does nothing": the interval was wider than planned. The decision stands.
- These are the same 110 exposed songs, for the seventh time.

| Dataset for F | State on 30 December 2026 |
|---|---|
| Songs + RWC-Pop | **F's official training set**, as in arm R; models and students are non-commercial |
| BPSD v3 | passed its audit; not adopted, closed for F |
| JazzSAMBA | inconclusive; not on the list |
| AAM | passed its audit; no useful gain, closed |

`maj7` is still the scarcest type. [Results and limits](../teachers/F_MIX_V1.md#training-30-december-2026-songs--rwc-bpsd-not-adopted).

**Next step: open, PhatLavar decides.** No training is approved. A new survey follows in the next section.

## Survey for maj7, dim and sus — 30 December 2026

**Survey only, requested by PhatLavar: nothing is admitted or downloaded, and no protocol or training is approved.** Two questions: which sets have many `maj7`, `dim` and `sus` chords, and what about the sets popular in chord-recognition papers? Work by the main session, from label files, metadata and web pages. The counts and shares have no receipt.

**Conclusion: no ready-made set with legal audio, real songs and many `maj7`, `dim` or `sus` was found.** Of the three, `dim` is the weakest: no usable real-song source was found. First candidate for an audit: POP909-CL, which has no audio and would have to be rendered.

### What the present labels hold

Hours, with the number of songs in brackets. Billboard means the 367 training songs only; protected partitions were not read. GuitarSet and SWD are not counted here. RWC-Pop means all 100 songs; F trains on 93 of them (6.027 h).

| Source | `maj7` | `sus4` | `sus2` | `dim` | `aug` | `dim7` | `hdim7` | No class in F |
|---|---|---|---|---|---|---|---|---|
| Billboard, 22.01 h | 0.68 (87) | 0.15 (54) | 0.05 (18) | 0.04 (30) | 0.01 (10) | 0.01 (3) | 0.04 (19) | 2.66 h |
| RWC-Pop, 6.78 h | 0.50 (74) | 0.10 (48) | 0.04 (15) | 0.05 (37) | 0.03 (16) | 0.01 (6) | 0.03 (14) | 0.31 h |

Chords without a class are ignored today. Some are close to `sus4` or `maj7`:

- **Billboard:** `sus4(b7,9)` 0.171 h, `sus4(b7)` 0.139 h, `sus4(b7,9,13)` 0.015 h, `maj9` 0.156 h, `maj13` 0.034 h.
- **RWC-Pop:** `sus4(b7)` 0.079 h in two spellings, `maj9` 0.062 h, `maj7(9)` 0.002 h.

If they were reduced to `sus4` and `maj7`, `sus4` would grow from about 0.25 to 0.65 h and `maj7` from about 1.18 to 1.43 h. `dim` would gain nothing. This needs no new data, but it changes training labels, and `sus4(b7)` would lose its seventh. It needs its own locked protocol. **It is noted here, not decided.**

### First candidate: POP909-CL

[Repository](https://github.com/AndyWeasley2004/POP909-CL-Dataset), commit `0e06063995ef237585c2ad48336cfae1b960beae`, MIT; [arXiv 2510.06528](https://arxiv.org/abs/2510.06528).

- **Content:** 906 Chinese pop songs as piano-arrangement MIDI (melody, bridge, piano). Professional musicians corrected the chords; the labels were then derived from the annotated chord notes by template matching.
- **Size:** `POP909_processed.zip`, 4,814,351 bytes. **There is no audio; it would have to be rendered.**

Share of duration in a sample, every 8th song's label file (114 songs), read online:

| `maj` | `min` | `min7` | `sus2` | `sus4` | `maj7` | `7` | N | `dim` | `aug` | `hdim7` | `dim7`, `minmaj7` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 51.3% | 33.5% | 4.6% | 2.4% | 2.3% | 2.1% | 1.6% | 1.4% | 0.6% | 0.1% | 0.1% | 0.0% |

Songs in the sample with the type: `sus4` 72, `maj7` 70, `sus2` 66, `dim` 26.

**Estimate for all 906 songs, not a count,** at the files' fixed 0.6 s per beat: about 49 h, with `sus2` 1.2 h, `sus4` 1.1 h, `maj7` 1.0 h, `dim` 0.3 h and `aug` 0.05 h.

**Correction, 30 December 2026:** the dataset's label function ignores the bass, so its split between `sus2` and `sus4` is unreliable. A recount of the same 114 files with the bass rule of [F-POP-v1](../teachers/F_POP_V1.md) gives `sus2` about 1.6 h and `sus4` about 0.7 h for all songs, instead of 1.2 and 1.1. About 0.1 h of `min7` may be `maj6`. These are estimates too, and the table above keeps the dataset's own names. **Measured later the same day** in F-POP-v1's [data stage](../teachers/F_POP_V1.md#data-stage-30-december-2026-all-13-checks-pass), after all its rules: `sus2` 1.27 h, `sus4` 0.68 h, `maj7` 0.96 h, `dim` 0.24 h; `aug` was too rare and is ignored.

**Risks:**

- **Rendered sound.** AAM, also synthetic, [gave F no useful gain](../teachers/F_AAM_V1.md#training-28-december-2026-no-useful-gain). A thesis ([arXiv 2512.22621](https://arxiv.org/abs/2512.22621)) saw no meaningful gain on real pop from generated audio.
- `sus2` and `sus4` can share the same notes; then only the bass tells them apart.
- Whether the labels match the notes is not audited. `dim7` and `aug` stay near zero.
- MIT covers the repository. The songs belong to others, so rendered audio must stay private.

**Reference for rendering:** [decider-audio-pop909](https://huggingface.co/datasets/SebastianBodza/decider-audio-pop909): 23 ensembles, 4 SoundFonts, tinysoundfont, 2,000 clips, 4.48 h, test split only. Its licence is "other"; it is no training data for F.

### Sets popular in chord-recognition papers

| Set | State |
|---|---|
| Billboard, RWC-Pop | already in F's training |
| Isophonics (Beatles, Queen, Carole King, Zweieck), Robbie Williams, USPOP2002 | labels public, no audio provided; PhatLavar has none. USPOP, 195 label files, 14.0 h: `maj7` 2.5%, `sus4` 1.3%, `sus2` 0.7%, so not richer in `sus` than POP909-CL; its `dim` share was not reported |
| [JSIR](https://github.com/MALerLab/JSIR), 267 jazz recordings | richest in `maj7` by share, **but blocked:** audio only as YouTube and MusicBrainz identifiers. About 22.1 h, counted below |
| JAAH | labels and 12-bin chroma only; it cannot become NNLS24 |
| [m-a-p/Chords1217](https://huggingface.co/datasets/m-a-p/Chords1217), CC BY-NC 4.0 | stays rejected. Gated, only folder names seen. The 1,217-song collection of this name [contains Billboard](teacher-review/PAPER_DATA_ACCESS_REVIEW.md), so it probably overlaps our protected songs. The uploader's right to share the audio is not shown |
| `Leon299/chords1217` | 5.27 GB ZIP without card or licence; not used |

**JSIR's shares:** `7` 32.1%, `min7` 26.6%, `maj7` 16.8% (203 recordings), `hdim7` 4.1%, `sus4(b7)` 1.8% (11 recordings), `dim7` 0.5%, `dim` 0.3%, `sus4` 0.1%. Each interval is capped at 30 s and the set's valid-segment masks are not applied, so the hours differ from the 25.6 h noted on 29 December.

### Others, not used

| Set | Reason |
|---|---|
| `audio-tau/pop909-with-songs` | gated; rights to the songs unknown |
| PIANO-AUG ([Zenodo 6327395](https://zenodo.org/records/6327395), CC BY 4.0) | too small: 29 min, one rendered piano, root position |
| Simple Chords ([Zenodo 7030288](https://zenodo.org/records/7030288)) | piano-roll vectors, no audio |
| `mrBird006/piano-chord-decting-dataset` | 12,261 synthesized isolated notes and chords, names made by detection; same family as jazznet |
| osu2017 (`instr3/osu-dataset`) | 142 tracks; audio only from game mirrors |
| MulTTiPop | evaluation only, YouTube links |
| GOAT (guitar) | on request; no chord symbols |
| UMA-Piano | no download page or licence found |

### Limits of the survey

- POP909-CL's shares come from a sample.
- Gated sets were not opened.
- GitHub's search limit stopped part of the first pass. Queries on datasets, guitar and jazz were repeated later and gave nothing new.

### Next step

PhatLavar chose POP909-CL as the last data trial for F, see below. **Its protocol, [F-POP-v1](../teachers/F_POP_V1.md), is LOCKED by PhatLavar (30 December 2026). Its data stage passed all 13 checks; the training waits for PhatLavar's Kaggle run, and there is no training result.** The lock approved four downloads.

### Stopping rule for F's data (PhatLavar, 30 December 2026)

1. **POP909-CL is the last data trial for F.** If it helps, it joins the recipe. If not, the recipe stays songs + RWC-Pop ([F-MIX-v1](../teachers/F_MIX_V1.md)). After it, no further dataset search or data trial for F.
2. **The common chord types** (major, minor, dominant 7) must keep their present level.
3. **Then the three [existing conditions](../teachers/F_LEN_V1.md#before-a-new-f-could-replace-the-frozen-teacher) for a new teacher:** a check on unexposed songs, or PhatLavar's choice to skip it; a recalibrated HMM compared with F + HMM; PhatLavar's decision. The HMM step, passed over on 28 December, is back in the plan after the POP909-CL trial. It is not scheduled yet. **Update, 31 December 2026:** these conditions now have a protocol, [T10](../teachers/T10_TEACHER_REPLACEMENT.md), LOCKED by PhatLavar. It runs after F-POP-v1's result is verified, with the candidate which that result names. PhatLavar did not skip the check on held-out songs: one more opening of the 111 Billboard test songs is allowed.
4. **F need not recognise `dim` or `sus` first.** Proposal for the later student, not a locked setting: in stage 2, human labels teach those types and F does not ([idea](../student/S2B_SKETCH.md#14-later-idea-stage-1-without-human-labels-30-december-2026)).

**Reasons:** RWC-Pop helped. AAM, BPSD and training twice as long gave no useful gain.

**Not approved by this decision:** any download, training, use of protected data or replacement of the teacher. F-POP-v1's own lock, later the same day, approves its four downloads and its training.

**Other open items:** JazzSAMBA and the other paused sets are not reopened. The idea of reducing `sus4(b7)` or `maj9` to F's classes stays noted; PhatLavar has not decided on it.

**Idea noted, 1 January 2027:** PhatLavar's [three phases for F](../teachers/F_THREE_PHASE_IDEA.md) (single chords, machine-made music, real songs). It is only an idea. The stopping rule above still holds; only PhatLavar can reopen it.
