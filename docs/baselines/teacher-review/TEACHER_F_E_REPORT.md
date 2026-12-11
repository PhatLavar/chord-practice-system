# Teacher F/E: implementation and evidence for the supervisor review

## Current decision for song-to-chord accompaniment — 8 December 2026

**Application confirmed by the user:** analyze a complete song recording containing multiple instruments and produce a timestamped chord timeline so a player can accompany it. The target is the song's harmony, not recognition of isolated guitar sounds. GuitarSet performance alone cannot select the application model. This section supersedes the current-status/next-step framing of the archived 4–5 December report below; it does not erase those experiments or change their success criteria.

[Tiếng Việt](TEACHER_F_E_REPORT-VIE.md) · [Machine-readable evidence and checkpoint identities](../../../reports/baselines/teacher-review/current-teacher-evidence.json) · [Research log](../BASELINE_RESEARCH_LOG.md)

### Paper data access clarification — 8 December 2026

The [BTC/TE-DS corpus-access audit](PAPER_DATA_ACCESS_REVIEW.md) separates paper datasets from public annotation releases. BTC uses Isophonics/Robbie Williams/USPOP2002 (471 songs), not Billboard; TE-DS states it reuses that corpus. Original audio was separately available to the researchers. Pretrained CQT F is conditional on admitted audio or native-compatible CQT, not a direct substitute for feature-only Billboard/chroma controls. No new run or teacher replacement follows from this audit.

### User-requested bounded E study — B20, 8 December 2026

Before student implementation, run [B20 encoder warmup](../E_ENCODER_WARMUP.md): two fresh E conditions on unchanged B13 Billboard/GuitarSet/SWD NNLS24, 400 sequence-CE versus encoder-only frame-CE prefix updates, then identical 1,800 sequence updates with fresh Adam. Same crop draws/update count is not equal tokens/FLOPs/time. Selection uses Billboard dev CE for both fresh conditions, unlike historical B13. This released-code-inspired frame objective differs from the paper's similarity MSE pretraining. F stays frozen; full GPU results pending. Require Billboard Tetrads +1 point, neither G/S regression beyond 1 point, and no Billboard ±0.2-s boundary-F1 drop. Failure ends this branch and returns to student controls; a pass needs matched-seed confirmation and renewed F/E qualification. This supersedes the immediate student-next wording below without changing any historical result.

### B20 returned result — 9 December 2026

The [independently verified B20 result](../E_ENCODER_WARMUP.md#verified-gpu-result--9-december-2026) **fails** the original screen. Fresh sequence/frame-prefix selected Tetrads: Billboard 23.98/25.11%, GuitarSet 9.18/8.10%, SWD 24.79/26.12%; Billboard boundary F1 ±0.2s 8.00/4.41%. Both select the common-stage cap at update 1,800. Billboard +1.13-point recognition gain accompanies GuitarSet −1.08 and boundary-F1 −3.59 points. Major recall improves, minor/dominant-7 regress, min7/maj7 remain zero. Token-derived timelines, scores, selected weights and paired draws audit correctly; this is a negative experiment, not runtime failure. End this warmup branch; no seed expansion, B20 promotion or combining gains from unrelated recipes. Frozen B13 F/E remains the provisional reference; next is the five-control student protocol. The design paragraph above is historical; its pending status is superseded here.

### Research direction review — 9 December 2026

The [new evidence/alternatives review](RESEARCH_DIRECTION_REVIEW.md) narrows “finalized architectures” to selected reference families, not qualified final teachers. It recommends a zero-training frozen-E selector qualification against duration/full-F-chord-matched F-only nulls before a conditional minimal student pilot. This separates temporal information from target mass and majority-class effects. A boundary-aware E′ inspired by Harmony Transformer is a separately scoped alternative if standalone E quality becomes the priority; no new E architecture or training is selected now. B20 remains failed/closed, the frozen pair is unchanged, and semantic MSA remains a separate branch. The proposed analysis and student conditions are not executed results.

### B21 verified architectural result — closed without promotion

The user-selected two-paper adaptation [B21](../E_SEGMENTAL.md#verified-gpu-result--9-december-2026) completes all three matched-encoder1,800-update conditions. Billboard selected Tetrads frame-flat/span-flat/span-factor **50.50/48.25/44.96%**; final boundary F1 **32.62/39.67/38.58%**. Pooling gains7.04 timing points but loses2.26 recognition points and5.06 on SWD; factorization worsens recognition further. Both candidates fail the prespecified screen. Span-flat oracle Billboard56.25% is privileged-cut diagnostic evidence, not deployed accuracy. Raw boundary-head F1 actually declines with pooling; merged-chord timing improves. [Audit](../../../reports/baselines/e-segmental/result-verification.json) validates manifests, draw/state linkage and timeline rescoring; numerical forward is not independently replayed. Close B21 without promotion/seed expansion. The B13 pair stays provisional; frame-flat A is a useful control, not a qualified event teacher. The subsequent zero-training selector qualification is now implemented and verified; see the completed study below. No student or fresh notebook is launched here.

### Completed E-selector test — 9 December 2026

[Frozen-E qualification](../../student/E_SELECTOR_QUALIFICATION.md) tests the proposed two-teacher selection mechanism directly, without training either baseline. Root/Triad useful-mass gains over31 recording/full-F-chord/duration-matched nulls are **+0.581/+0.394 points**; mean **+0.488**, descriptive95% group-bootstrap interval **[+0.276,+0.710]**. All safeguards pass except the original≥+1-point mean-gain criterion. This is a small positive conditional signal below the practical cost gate, not zero E information or a measured student improvement. Non-major mean gain is near zero; no rare-supervision gain. [Verified outputs](../../../reports/student/e-selector-qualification/verification.json):110 recordings,7,260 masks,264 independent raw-interval sweep rows,10 known-answer tests;90.23 CPU seconds, no inference/update/student training. Keep selective FE deferred and both teacher references frozen. The user's main contribution remains student+human annotations+two distinct teachers; proposed next is a separately frozen ordinary human/F/E/F+E pilot, rather than another teacher-improvement campaign. Hard transfer is not silently called soft KD.

### Product goal and evaluation priority

The intended interface is **mixed-instrument song audio → time-aligned chord names/holds/changes → play-along guidance**. Models must infer changes from audio; reference event boundaries and previous gold chords are unavailable at use time. Current offline, bidirectional/crop-context baselines do not establish a live/causal latency guarantee. We have not yet demonstrated a qualified full-song application or reliable rare-chord playback guidance.

The primary **domain** is mixed-instrument songs. Billboard is the closest currently admitted pop-song development proxy, but its available inputs are official chroma/annotations, not admitted raw audio. Its existing scores therefore validate recognition on supplied features, not the complete audio-extraction/alignment path for new songs. It covers part of the desired song domain, not all genres. GuitarSet remains an acoustic-guitar auxiliary domain; SWD remains a voice/piano/composition-transfer domain. Preserve all three separate scoreboards. Do not promote GuitarSet-only gains, a large SWD score or an equal-G/S average as the application's overall quality.

Keep raw-reference duration-weighted **Tetrads** as the primary research recognition metric. Root/MajMin/Triads and per-quality support/precision/recall expose simpler/complex chord behavior; they cannot replace Tetrads after looking at results. For play-along timing, retain over/undersegmentation and one-to-one internal-boundary precision/recall at declared ±0.1/0.2/0.5-s tolerances. Not every newer checkpoint has those tolerance scores yet. Unknown X/gaps and no-chord N remain distinct; do not invent a chord where input/reference coverage is missing. Bass/inversion/voicing and higher extensions are not separately modeled by the current baselines.

The old B19 screen remains **failed** (+0.72 equal-G/S points with SWD regression). Clarifying the application domain is a forward-looking design decision, not permission to turn that failed criterion into a pass. No new Billboard-selected checkpoint or threshold is retrospectively chosen here.

### Architecture, algorithm and frontend ledger

| Contract | F reference family | E reference family |
|---|---|---|
| Architecture | Author-family BTC bidirectional Transformer; 8 blocks, width 128, configured 4 attention heads | Author-family TE-DS; 4 encoder + 4 causal decoder layers, 8 heads, width 512, inner width 1,024 |
| Current chroma input | Whole-record NNLS24, bass 12 + treble 12; native-grid decimation to F timing | B13: whole-record NNLS24 sampled onto E crop grids. B16–B19: NNLS24 extracted from original 25.6-s waveform crops |
| Prediction | 170 categorical frame scores: 12 roots × 14 qualities, N and X | 289 tokens: 257 time bins, 13 roots (shared N/X special root), 16 qualities, SOS/EOS/PAD |
| Training | Frame CE, OOV ignored; Adam initial LR 1e-4; full runs 2,000 updates, batch/microbatch 16/16 | Teacher-forced non-PAD token CE, X/EOS retained; Adam initial LR 1e-5; 1,800 updates, 32/4 |
| Selection | Earliest strict maximum equal-G/S development Tetrads | Earliest strict minimum equal-G/S ordinary development token CE |
| Baseline inference | Frame argmax and timeline construction | Greedy grammar-constrained time/Root/Quality triples until EOS; full timeline reconstruction without gold boundaries |

The chroma conditions use **24 channels, not 144-bin CQT**. Rollon, audio context, normalization, timing and label semantics still distinguish experiments: equal input width is not an identical frontend. F's B13 scalar is fitted on G/S train and shared across arms; E has no such scalar. Their source quotas, learning-rate milestones, masks and fixed-update caps are part of each complete system. Family comparisons are not architecture-only ablations. Current baselines do not have Gate/Root/Triad/Extension classifier heads; those factors are derived from predicted chord labels for analysis. The old P1/P2 four-head TCN and oracle-event classifiers are historical experiments, not the current BTC/TE-DS pair. No pTE-DS encoder pretraining or new architecture is claimed.

Source/config anchors: [BTC provenance](../../../src/acr/vendor/btc/UPSTREAM.md), [E provenance](../../../reports/baselines/ted-source.json), [B13 config](../../../configs/baselines/billboard-mixture.json), [B19 config](../../../configs/baselines/e-source-loss.json). The evidence JSON records exact selected-state hashes and archive member names, rather than silently naming a folder “best teacher.”

### Datasets and limits that must accompany the scores

| Corpus | Current admitted training / development | Role and limitation |
|---|---|---|
| GuitarSet | Players 00–03: 240 recordings / player 05: 60 | Guitar excerpts; useful auxiliary domain, not complete multi-instrument song coverage. Current Stage B roles do not certify pristine evaluation after historical exposure. |
| SWD | 19 compositions, 38 recordings / 5 compositions, 10 recordings | Voice/piano; paired performances grouped by composition. Fold 0 development, not a five-fold benchmark. |
| Billboard | 367 train / 110 development representatives | Pop-song labels + supplied bass/treble chroma; B13 admitted all 477 representatives. Raw audio and a matched raw-audio CQT route are not available in this study. Full cross-corpus acoustic/work deduplication remains uncertified without that audio. |

B13 trains either G/S 50/50 source draws or G/S/Billboard 25/25/50, using all eligible pools with replacement at a fixed update budget. It is **not** 25%/25%/50% dataset retention. It reallocates old-source exposure; it does not isolate extra data at unchanged old-source exposure. E B13 sees every eligible crop; F sees 86.93% of Billboard windows. B16/B19 uses the paired common 392/260 train crops and 98/64 CE-development crops; free-running recognition still includes all 100/66 development audio crops. These are different units from recordings and from F windows.

Strict targets preserve exact pitch-set semantics; E backoff first preserves supported chords, then reduces supported base quality only for strict-X chords. Detailed raw references remain unchanged. B13 strict whole-record features cannot be compared with B19 backoff crop-first features as if only the architecture changed. JAAH belongs to historical feature studies; SECD/isolated-guitar remain future F auxiliary plans. Single-chord clips cannot substitute for a labeled full-song evaluation of boundary prediction and accompaniment.

### Main song-domain evidence: matched B13 controls

Selected duration-weighted Tetrads (%), seed 20261119, within the **same B13 contract**:

| Family / training arm | Billboard development | GuitarSet development | SWD development |
|---|---:|---:|---:|
| F, G/S control | 42.34 | 25.42 | 53.96 |
| F, +Billboard | 49.80 | 24.96 | 49.16 |
| E, G/S control | 17.94 | 9.58 | 18.98 |
| E, +Billboard | 25.13 | 7.01 | 26.07 |

Adding Billboard gains **+7.46 F / +7.19 E points on Billboard** in this fixed-budget recipe, with domain-specific regressions elsewhere. This is directly relevant to the clarified application; it is not proof that arbitrary extra datasets help. **Billboard development did not select B13 checkpoints**: F/E retained their G/S selection rules. Its scores have already been inspected and are not an untouched test. Keep both arms as the matched song-domain comparison, with +Billboard F/E as application-domain candidates, not qualified final teachers.

E is still substantially weaker than F in that B13 system comparison. A weaker E could provide some useful component corrections, but its usefulness requires measured E-only correct cases and precision/coverage on these exact Billboard outputs. Higher/lower overall accuracy alone neither proves nor disproves selective complementarity. The older CQT B3 agreement/calibration results cannot be transferred to this pair.

### E diagnostic evidence: separate from the song-domain table

| Experiment / condition | GuitarSet Tetrads | SWD Tetrads | Interpretation |
|---|---:|---:|---|
| B19 pooled-token backoff | 15.95% | 18.24% | Common G/S diagnostic reference; selected state exactly repeats B16 backoff |
| B19 source-normalized loss | 18.77% | 16.85% | Failed joint screen; GuitarSet-specific candidate, not the application's default |
| B17 strict, EOS alpha 0.5 | 12.26% | 21.07% | Frozen decoder candidate; no new weights |
| B17 backoff, EOS alpha 1 | 17.33% | 18.98% | Frozen decoder candidate; highest equal-G/S mean in that bounded grid, development-tuned |

These are not four arms of one architecture experiment. Do not add the B19 loss gain to a B17 decoder gain or assume it transfers to B13/Billboard: those combinations have not run. Retain the unchanged greedy controls and all negative outcomes.

The audited trail supports several specific findings:

- **Frontend:** B11/B12 matched repeats favor chroma for F on both G/S corpora in all three seeds; E gains are small/inconsistent by corpus. This was a different frontend/context/rollon recipe, not a Billboard result or a proof of universal chroma–CQT equivalence.
- **Targets:** B15/B16 backoff removes much GuitarSet strict-X behavior but trades against SWD recognition. B16/B19 reproduce one selected state; repeated notebooks are not independent seed evidence.
- **Decoder:** B17 reduces some early EOS and recovers boundaries, but correct stopping, oversegmentation and root/quality errors remain. EOS is a contributing mechanism, not the sole cause or a demonstrated architecture defect.
- **Fitting:** B18 finds weak root/quality classification even with correct prefixes, plus development gaps. B19 improves GuitarSet training and development while worsening SWD; source normalization is not a universal cure.
- **Coverage:** E has already seen all eligible pools. Pooled epochs would change source weighting as well as order/replacement; “use 100% data” is not evidence that coverage fixes E.
- **Unresolved reliability:** rare-quality recognition, N/silence robustness and confidence calibration remain unestablished. Current G/S development has zero N-reference duration; predicted-N behavior there cannot qualify silence detection.

Evidence: [B12 repeat](../FRONTEND_REPEAT_INSTRUCTION.md#imported-gpu-result--7-december-2026), [B13 audit](../BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b13-gpu-result--7-december-2026), [B16](../E_TARGET_POLICY_PLAN.md), [B17](../E_EOS_REVIEW.md#verified-b17-result--8-december-2026), [remaining boundary/errors](../B17_ERROR_ANALYSIS.md), [B18](../E_COMPONENT_PROBE_PLAN.md), [B19](../BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b19-gpu-result--8-december-2026). Earlier higher-LR, longer-budget, augmentation and checkpoint-selection controls remain in their reports; their conditions must not be collapsed into “we never tried augmentation” or “more epochs will fix it.”

### Decisions that are fixed, and questions that remain open

**Fixed for current reporting:** BTC and TE-DS are the implemented research families; current song-domain evidence is chroma-based B13; all controls/results remain immutable. GuitarSet is auxiliary to the full-song goal. B19 fails its original joint screen. No final teacher qualification, pretrained E, paper superiority, calibrated pseudo-label pipeline or student/KD benefit is claimed. No checkpoint is substituted across tables to manufacture a winning pair.

**Not fixed:** the final inference/fusion algorithm, final training corpus weights, acceptance thresholds, teacher qualification criteria on genuinely new mixed-song audio, and student supervision policy. The existing data pool has been examined repeatedly. A new seed, renamed phase or fold rotation does not create untouched evaluation. An admitted new full-song audio/annotation evaluation set is needed before a credible end-to-end new-song generalization claim; this review does not assert that a named external dataset has been obtained.

### Completed Billboard reliability audit — 8 December 2026

The [detailed B13 audit](../BILLBOARD_MIXTURE_INSTRUCTION.md#frozen-b13-teacher-reliability-audit--completed-8-december-2026) and [independent verification](../../../reports/baselines/billboard-mixture/teacher-audit/verification.json) cover all 110 development representatives for both selected pairs. All four raw-reference recognition scores reproduce; 840 precision/coverage and 210 complementarity rows, 45,114 prediction-derived intervals, independent boundary matching and 15 focused checks pass. No new weights or student training.

For +Billboard, Root/Triad component agreement precision is 75.04/84.90%, coverage 43.53/75.76%; whole agreement Triad is 85.93%/42.68%. E-only correct Root/Triad duration is 3.83/4.82% of eligibility, a diagnostic requiring ground truth to identify. Complete agreement precision is only 61.67%; rare complete accepted correctness is zero. Extension acceptance is 99.9878% none and does not outperform an always-none comparator on its selected subset. E boundary F1 at ±0.2 seconds is 4.66%, versus F 43.60%; E's high oversegmentation score hides severe undersegmentation. E predicts no N. These findings support only a provisional Root/Triad filter study, not final teacher qualification, reliable rare labels or a timing advantage.

**Next concrete work:** freeze the train-only supervised student pilot protocol (CE only, F only, E only, ordinary F/E, selective F/E) and specify teacher-target alignment/loss controls before implementation. No confidence threshold is inferred; a frozen-logit/calibration comparator is separate work. Keep F fixed and E as an unqualified filter candidate; do not automatically retrain E, expand datasets or deploy these hard pseudo-labels. The independent-song evaluation/audio admission limitation remains.

### Presentation narrative for the current state

1. Start with the product: a complete mixed-instrument song and a timed chord timeline for accompaniment.
2. Explain the frame/event hypothesis and actual BTC/TE-DS interfaces; distinguish conditional probes from audio-only inference.
3. Show the corpus/input contracts, including feature-only Billboard and the held-out-data limitation.
4. Present matched B13 song-domain controls first; keep the G/S and E diagnostic tables separate.
5. Show controlled lessons: frontend, target policy, stopping and loss effects, including failed screens and sparse chord failures.
6. State the present gap: reliable event predictions and calibrated useful complementarity on song audio are not yet demonstrated.
7. Present the completed Billboard reliability audit; keep the proposed student controls distinct from executed results.

A defensible closing: “We implemented and audited literature-based frame/event systems, showed that source composition and recipe choices have measurable domain-specific effects, and localized event-model weaknesses. The target is full-song accompaniment; current feature-based pop-song results motivate a focused reliability study, while qualified end-to-end teachers and student gains remain future evidence.”

The [literature comparison](LITERATURE_COMPARISON.md) retains published settings and protocol differences. Published scores and project development percentages must stay in separate panels; a shared model name or metric label is insufficient for a superiority claim.

## Related product/model reference — 8 December 2026

[DeChord review](DECHORD_REVIEW.md) and [Vietnamese](DECHORD_REVIEW-VIE.md) trace the product adapter to pretrained lv-chordia (CNN/BiLSTM ensemble + HMM) and the original structural representation. It is relevant to song-practice UX and the parked Root/Triad/Bass/7/9/11/13 idea, not evidence of F/E/student KD or an automatic teacher replacement. No new training or UI implementation is introduced. The B13 reliability audit is now complete in the current-status section above.

---

## Archived supervisor-review snapshot — 4–5 December 2026

The original report below is retained for provenance. Its CQT/current/final/next-step wording applies to that earlier snapshot, not the updated song-domain decisions above.

Protocol snapshot: 4 December 2026; **final teacher result verified 5 December 2026**. [Vietnamese version](TEACHER_F_E_REPORT-VIE.md).

This report closes the planned teacher-stage snapshot for the upcoming presentation. The chosen architecture families, implemented algorithms, admitted datasets and evaluation definitions are fixed for this report. Their accuracy and suitability for subsequent supervision remain research findings, not a claim of final teacher qualification. **The last bounded E checkpoint-selection experiment is verified: both criteria select the same update-1,800 state with no recognition gain. Student training, ordinary KD and selective supervision start after the presentation.** [Verified b10 result](../TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026). No favorable checkpoint is retrospectively selected from historical runs.

## 1. Research question and decision

Can frame-based and event-based audio chord recognizers provide complementary chord information, across different recording domains, that could later support component-level supervision?

| Item | Teacher F | Teacher E |
|---|---|---|
| Selected architecture family | BTC: Bi-Directional Transformer | TE-DS: Transformer encoder–decoder with SPLIT tokens |
| Prediction unit | One complete chord class per frame | Autoregressive time/Root/Quality event triples |
| Current audio datasets | GuitarSet and Schubert Winterreise Dataset (SWD) | Same admitted recordings and partitions |
| Architecture configuration | 8 bidirectional blocks; 4 attention heads per directional branch; hidden width 128; convolutional positionwise blocks | 4 encoder + 4 decoder layers; 8 heads; embedding width 512; feed-forward width 1,024 |
| Output interface | 170 logits: 12 roots × 14 qualities, X and N | 289 tokens: 257 times, 13 roots, 16 qualities and SOS/EOS/PAD |
| Implemented train objective | Frame cross entropy; unknown/OOV targets ignored | Teacher-forced token cross entropy; X/EOS included, PAD ignored |
| Main reported recognition metric | Duration-weighted Tetrads | Same metric on freely generated full timelines |

These are adaptations of reviewed author implementations, trained from fresh weights. They are not the earlier Billboard four-head TCN models, a generic custom Transformer, pretrained pTE-DS, or a reproduction of published benchmark scores. The four-factor Gate/Root/Triad/Extension decomposition is used for the current agreement analysis after prediction; neither baseline has four parallel factor heads.

Source anchors: [BTC paper, ISMIR 2019](https://zenodo.org/records/3527886), [pinned BTC provenance](../../../src/acr/vendor/btc/UPSTREAM.md), [Kim and Park event-model paper](https://arxiv.org/html/2604.24386v1), [pinned event source](../../../reports/baselines/ted-source.json). TE-DS source stays in a verified external checkout. Architecture reuse and project adaptations are distinguished in the [baseline review](../FRAME_EVENT_BASELINE_REVIEW.md).

## 2. Dataset contract

| Dataset | Why it is usable here | Current train | Current validation | Grouping and limits |
|---|---|---:|---:|---|
| GuitarSet | Bundled microphone audio and performed chord annotations | Players 00–03: 240 recordings | Player 05: 60 recordings | Player split, not unseen-repertoire generalization. Player 04 has 58 reserved manifest recordings after two exclusions; no Stage B score is reported for it. |
| SWD v2.1 | Bundled voice/piano audio with aligned chord annotations | 19 compositions / 38 recordings | 5 compositions / 10 recordings | Both performances of a composition stay together. Only fold 0 is run, not five-fold cross-validation. |

GuitarSet release inputs are the checksum-pinned microphone and annotation archives from [Zenodo record 3371780](https://zenodo.org/records/3371780). The source has 360 excerpts; the manifest marks two errata exclusions. Use performed chord annotations, whose construction uses note annotations and lead-sheet information; do not describe them as independent manual labels. [Official dataset description](https://guitarset.weebly.com/)

SWD uses [release v2.1](https://zenodo.org/records/10839767): 24 compositions with two bundled performances each. Use the detailed `extended` chord column after documented symbol conversion; preserve added/omitted tones for raw-reference scoring. Unannotated gaps are X, not silence/N. [Admission details](../SWD_CORPUS_ADMISSION.md)

The development manifests are [GuitarSet player roles](../../../splits/guitarset-player-v1.csv) and [SWD composition roles](../../../splits/swd-composition-v1.csv). Exact WAV hashes show no collisions across admitted sources; this does not rule out musical near-duplicates. Validation has been used repeatedly, and its history remains disclosed.

**Billboard and JAAH belong to earlier chroma-based experiments.** They are not audio inputs in this BTC/TE-DS experiment. Chordino 12/24-dimensional features cannot be silently substituted for these native audio CQT inputs. Expanding datasets is deferred during this presentation snapshot.

## 3. Preprocessing, targets and inference

```mermaid
flowchart LR
    A[Audio and aligned annotations] --> F1[F: full-record log-CQT, 144 bins]
    A --> E1[E: 25.6-second audio crops, native log-CQT]
    F1 --> F2[BTC frame logits]
    F2 --> F3[Frame argmax and full chord timeline]
    E1 --> E2[Transformer encoder and causal decoder]
    E2 --> E3[Time, Root, Quality tokens until EOS]
    E3 --> E4[Reconstructed full chord timeline]
    F3 --> V[Raw-reference recognition evaluation]
    E4 --> V
```

F uses 22,050-Hz audio, hop 2,048, C1 minimum frequency, 144 CQT bins at 24 bins/octave, and 108-frame windows. In B2, one scalar mean/std is fitted on raw training values from the arm's permitted sources and applied unchanged at inference. It predicts a class at each frame; the evaluated baseline uses frame argmax without an added HMM/CRF. [F adapter](../../../src/acr/models/btc.py)

E uses 44,100-Hz audio, hop 4,410, 144 native log-CQT bins and 257 input frames per 25.6-s crop. Short audio tails are right-padded; targets and reconstructed output retain the actual audio duration. There is no scalar normalization or encoder pretraining. [E adapter](../../../src/acr/models/ted.py)

The fourteen qualities are maj, min, dim, aug, sus2, sus4, maj6, min6, 7, min7, maj7, minmaj7, hdim7 and dim7. Bass/inversion is not a separate predicted component. The conservative target mapper accepts exact pitch-set equivalents; unsupported complete chords remain OOV. Raw detailed references are retained separately. [Vocabulary](../../../src/acr/vocabulary.py), [mapper](../../../src/acr/data/guitarset/labels.py)

E represents onsets on a 0.1-s grid. Its project unknown-289 adaptation separates X and N qualities but shares their special Root. Complete-OOV targets become X, losing otherwise available Root supervision. Invalid grid targets are excluded from train/CE, never repaired into another chord:

| E crop accounting | GuitarSet | SWD |
|---|---:|---:|
| Train audio crops / encodable training targets | 400 / 394 | 274 / 259 |
| Validation audio crops / encodable CE targets | 100 / 100 | 66 / 64 |

Free-running E inference starts with SOS and audio geometry, without reference boundaries or previous gold tokens. Strict greedy masks enforce valid token order and increasing times. EOS holds the last predicted chord to the real crop endpoint; adjacent identical labels merge after stitching crops. All validation audio is scored, including SWD's two invalid-target crops. Teacher-forced CE and oracle-boundary results are separate diagnostics. [Codec](../../../src/acr/data/event_tokens.py), [E evaluator](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/evaluation/ted.py)

## 4. Training algorithms and controls

The main matched-source comparison is the already executed [B2 protocol](../../../configs/baselines/mixture.json), implemented by [the shared controller](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/experiments/baselines/mixture.py) and [b09 notebook](../../../notebooks/baselines/b09_fe_multicorpus.ipynb).

| B2 setting | F | E |
|---|---|---|
| Initialization | Fresh weights; seed 20261119 | Fresh weights; same seed |
| Optimizer | Adam, LR 1e-4 | Adam, LR 1e-5 |
| Shared optimizer settings | betas (0.9, 0.98), eps 1e-9, weight decay 0 | Same |
| Global batch / microbatch | 16 / 16 | 32 / 4 |
| Base budget B | 2,000 updates | 1,800 updates |
| LR schedule | Initial LR through B/2; half through 3B/4; quarter afterward | Same absolute-update rule |
| Monitoring | Every 100 updates on both development corpora | Same |
| Executed checkpoint criterion | Earliest strict maximum of equal-corpus mean Tetrads | Earliest strict minimum of equal-corpus mean token CE |
| Stopping | Fixed B or 2B, no early stopping | Same |

Four arms per family: GuitarSet-only, SWD-only, 50/50 source-example mixture at B, and mixture at 2B. Sampling is uniform with replacement within each allowed source; mixed batches contain exactly equal source-example counts. E normalizes summed loss by actual non-PAD tokens, so equal examples do not mean equal source token weight: SWD supplies 66.80% of mixture-B supervised tokens. No pitch augmentation or rare-quality rebalancing is applied in B2.

Historical B1 screens used epoch caps, patience and source-specific selection. Do not mix their rules or scores into the matched-update B2 comparison. Different F/E front ends, capacity, objectives and budgets mean this is a comparison of complete systems, not an isolated architecture ablation.

## 5. Metrics fixed for reporting

Recognition uses mir_eval 0.8.2 on aligned full timelines. For each criterion, corpus score is total correct eligible seconds divided by total eligible reference seconds. It is not an unweighted mean over songs or over discrete chord events. [Project scorer](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/evaluation/intervals.py), [official metric definitions](https://mir-eval.readthedocs.io/stable/api/chord.html)

| Metric | What it answers | Role |
|---|---|---|
| Tetrads | Root and full chord-quality pitch-set agreement in closed voicing, without a bass requirement | Primary recognition result |
| Root | Correct chord root | Secondary |
| MajMin | Correctness under the metric's major/minor/no-chord reference scope | Secondary; eligibility differs from other metrics |
| Triads | Correct root and triad content through the altered fifth | Secondary |
| Overseg / Underseg scores | Fragmentation and missed changes on merged event timelines | E segmentation diagnostics; higher is better |
| Token CE | Likelihood of true next tokens given gold history | Executed E checkpoint criterion and learning diagnostic; not recognition accuracy |
| Per-quality duration recall | Correct eligible seconds for each reference quality | Common/complex/rare quality failure analysis |
| Component precision and coverage | Reliability and amount of accepted Root/Triad/Extension supervision | Agreement analysis, not a student result |

Show GuitarSet and SWD scores separately. An equal-corpus summary gives each corpus half the weight; pooled-duration scoring is a different aggregation. Every raw-reference metric keeps its own eligible/excluded seconds. Predicted X is an error on eligible truth; reference X/gaps are excluded. Project-OOV does not automatically imply exclusion from every mir_eval criterion. B3 component masks are more conservative and must not be equated with raw Tetrads.

Rarity in the current B3 analysis is defined per corpus from positive training quality duration below 1% of supported-chord duration; zero training support is reported separately. It differs from historical Billboard rare macro event recall. Neither current validation pool has N references, so gate accuracy cannot demonstrate silence detection. Confidence calibration, event/frame component-distribution alignment, and final pseudo-label policy are not settled.

## 6. Verified results to present

Main table: **B2 selected-checkpoint validation Tetrads (%), seed 20261119**. All arms monitor both development corpora under their family's declared selection rule.

| Training arm | F: GuitarSet | F: SWD | E: GuitarSet | E: SWD |
|---|---:|---:|---:|---:|
| GuitarSet-only, B | 22.20 | 22.28 | 10.23 | 9.98 |
| SWD-only, B | 18.66 | 48.60 | 2.76 | 17.25 |
| Mixture, B | 23.44 | 48.57 | 8.33 | 16.46 |
| Mixture, 2B | 24.50 | 48.71 | 12.13 | 16.39 |

At B, F mixture changes the native GuitarSet/SWD controls by +1.24/-0.04 percentage points. E changes them by -1.90/-0.80. Additional budget is additional exposure/compute, not an isolated data-diversity effect. Terminal outcomes and the failed exact F B/2B-prefix reproduction remain in the [verified B2 results](../B2_MIXTURE_INSTRUCTION.md#verified-gpu-results); do not present 2B as exact F continuation or hide those qualifications.

Historical source-specific anchors, reported separately: GuitarSet BTC batch-16 24.08% and TE-DS budget-300 23.04%; SWD BTC 47.32% and TE-DS 19.51%. Their early-stopped budgets and selection differ from the main table. [GuitarSet F](../B1_1_BTC_OPTIMIZATION.md), [GuitarSet E](../B1_1_TE_DS_BUDGET.md), [SWD](../SWD_CORPUS_ADMISSION.md#verified-swd-result)

The [frozen B3 pair](../../../configs/baselines/component-agreement.json) remains mixture-B F/E, both selected at update 1,800 under their respective rules. This is a fixed diagnostic reference pair, not a claim that it is the best pair. Archive and checkpoint hashes bind its identity.

Three findings support the discussion:

1. **Some common components gain partial coverage through agreement.** GuitarSet Triad-type precision/coverage changes from whole-chord agreement 97.06%/12.65% to component agreement 93.32%/21.82%. It gains coverage at a precision cost. [B3 evidence](../B3_COMPONENT_AGREEMENT.md)
2. **Agreement has clear failure modes.** Accepted Extension is `none` for 100% of GuitarSet and 98.50% of SWD accepted duration. Rare complete-chord correct acceptance remains zero. Current results do not establish reliable rare-chord supervision.
3. **E needs further investigation.** Mixture-B E emits a single X event on 72/100 GuitarSet validation crops; only ten targets are entirely X. It wrongly enters the X path at the first Root on 49/70 crops with supported initial chords. Even with gold history, premature EOS occurs at 60.36%/46.27% of required GuitarSet/SWD continuation positions. [Frozen-checkpoint diagnosis](../TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md)

The original event paper uses 471 pop songs and five-fold evaluation. Our domains, splits, front ends/adaptations and training policy differ, so its headline scores are literature context, not matched baselines. Do not claim to reproduce its scores, show state-of-the-art superiority, or infer that event modeling generally fails from this small development study.

The [literature comparison](LITERATURE_COMPARISON.md) includes published scores and relevant GuitarSet/SWD studies, with explicit label/split/metric differences and an assessment of what our results do and do not support. Published reference points are often numerically higher; this is a real limitation to discuss, not a direct estimate of an architecture deficit under matched conditions.

Final E check, verified 5 December: CE-selected, recognition-selected and terminal weights all equal the existing mixture-B E at update 1,800, giving GuitarSet/SWD Tetrads **8.33%/16.46%**, equal-corpus mean **12.39%**, and **0.00-point improvement**. Every observed B2 trajectory state/loss/exposure and all 75 selected output files reproduce exactly; prior E diagnosis and agreement findings remain applicable. SWD alone peaks at 18.34% at update 1,100, but its joint mean is lower, so no corpus-specific checkpoint is substituted. The 18 observations answer the bounded selection question; they do not repair E or establish independent generalization. [All endpoints, cost and audit](../TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026)

## 7. Presentation narrative and scope after this review

Suggested seven-slide sequence:

1. Research motivation: frame/event temporal behavior and potential component complementarity.
2. Literature basis and current F/E architecture diagram; distinguish original code from adaptations.
3. GuitarSet/SWD inputs, grouping, target mapping and excluded-label accounting.
4. Training objectives, source controls, checkpoint selection and free-running inference.
5. Metric definitions and the main matched B2 result table.
6. Agreement findings and E diagnosis, including negative results.
7. Decisions, limits and the student-supervision plan after this presentation.

Suggested closing statement: "We implemented and verified frame- and event-based literature architectures on two admitted audio corpora, measured source mixing and component agreement, and identified initial-label and continuation weaknesses in the event model. The infrastructure and negative results are established; reliable teacher supervision and student gains remain to be demonstrated."

The final bounded action [b10](../TE_DS_SELECTION_INSTRUCTION.md) is complete: one 1,800-update E trajectory, both criteria over the same 18 checkpoints, no gain. The teacher-stage presentation snapshot is closed without another sweep. The candidate maximized its displayed development metric by construction; this criterion does not create independent evaluation. Further seeds, calibrated confidence, a genuinely untouched evaluation protocol and qualification for supervision remain open research limitations, not additional pre-presentation work.

No student architecture/loss, KD transfer dataset, confidence threshold or pseudo-label training set is selected in this review. Current checkpoints, notebooks, data and historical documentation remain intact. The [b10 setup verification](../../../reports/baselines/ted-selection/setup-verification.json) records 159 passing tests and CPU notebook smoke; the [returned-result audit](../../../reports/baselines/ted-selection/result-verification.json) independently verifies full GPU outcomes. The same checkpoint state/output identity preserves the earlier frozen diagnosis. Student supervision remains deferred until after the supervisor presentation.

For discussion of future work, see the separate [student supervision/KD draft](../../student/STUDENT_SUPERVISION_DRAFT.md). Its proposals are not implemented teacher-stage decisions and do not reopen the completed teacher experiments.


## Student stage S1 implementation — 9 December 2026

Teacher optimization is paused as requested. [S1](../../student/S1_INSTRUCTION.md) implements human / human+F / human+E / human+F+E supervision on the same401,578-parameter BTC student, with fresh train-only hard component targets and frozen B13 F/E. Seventeen new checks /49 related tests and real CPU target/profile/train smoke pass. Dataset/source exposure and student initial weights are matched; actual available auxiliary-label duration is explicitly not matched. There is no soft-KL, selective-gate pass or student-quality result yet. [Notebook](../../../notebooks/student/s01_hard_transfer.ipynb), [setup verification](../../../reports/student/s1-hard-transfer/setup-verification.json); full Kaggle target generation and8000 student updates remain pending. This stage centers the student's use of both teachers and real annotations without relabeling either teacher as newly optimal.

### S1 student result — verified 9 December 2026

[Full S1 result](../../student/S1_INSTRUCTION.md), [artifact/raw-reference audit](../../../reports/student/s1-hard-transfer/result-verification.json). Four compact students complete 2,000 updates each. Billboard Tetrads human/F/E/FE46.606/46.752/46.343/46.567%; FE misses the fixed +1-point/all-control screen. No unchanged seed expansion or teacher promotion. This tests hard Root/Triad transfer from B13, not all KD. Recorded initialization matches across arms, but local torch2.15 CPU rebuild differs from Kaggle2.11; no numerical GPU/optimizer replay or cross-family review is claimed. Proposed next is a no-training supervision comparison of existing B13 E and B21 B with F fixed; neither B21's historical failed screen nor S1's negative outcome is reclassified. No new student notebook or training is launched. Current state: [AI handoff](../../../AI_HANDOFF.md).
