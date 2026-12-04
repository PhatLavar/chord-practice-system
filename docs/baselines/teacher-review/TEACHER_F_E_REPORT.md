# Teacher F/E: implementation and evidence for the supervisor review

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

Free-running E inference starts with SOS and audio geometry, without reference boundaries or previous gold tokens. Strict greedy masks enforce valid token order and increasing times. EOS holds the last predicted chord to the real crop endpoint; adjacent identical labels merge after stitching crops. All validation audio is scored, including SWD's two invalid-target crops. Teacher-forced CE and oracle-boundary results are separate diagnostics. [Codec](../../../src/acr/data/event_tokens.py), [E evaluator](../../../src/acr/evaluation/ted.py)

## 4. Training algorithms and controls

The main matched-source comparison is the already executed [B2 protocol](../../../configs/baselines/mixture.json), implemented by [the shared controller](../../../src/acr/experiments/baselines/mixture.py) and [b09 notebook](../../../notebooks/baselines/b09_fe_multicorpus.ipynb).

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

Recognition uses mir_eval 0.8.2 on aligned full timelines. For each criterion, corpus score is total correct eligible seconds divided by total eligible reference seconds. It is not an unweighted mean over songs or over discrete chord events. [Project scorer](../../../src/acr/evaluation/intervals.py), [official metric definitions](https://mir-eval.readthedocs.io/stable/api/chord.html)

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
