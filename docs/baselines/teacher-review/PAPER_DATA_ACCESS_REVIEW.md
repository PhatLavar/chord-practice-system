# BTC / TE-DS: published corpora versus accessible inputs

Reviewed 8 December 2026. [Vietnamese](PAPER_DATA_ACCESS_REVIEW-VIE.md). Source/document review only; no audio acquisition, feature download, training, checkpoint replacement or new notebook.

## Finding and correction

The original **BTC paper uses Isophonics + Robbie Williams + USPOP2002, not Billboard**. The TE-DS paper says it uses the same 471-song dataset as BTC. Neither statement means the public annotation release supplies the researchers' audio or their computed CQT. Do not confuse these papers with the Billboard-containing 1,217-song experiment behind lv-chordia/DeChord; see the [separate review](DECHORD_REVIEW.md).

The previous suggestion to prioritize pretrained F needs an access condition: it is a candidate for recordings with audio or verified native-compatible CQT, not a replacement for current feature-only Billboard experiments. The current chroma F/E controls remain intact. Missing audio is an input-access problem, not evidence that chroma or event modeling is intrinsically inadequate.

## What each paper actually used

| Paper | Reported corpus | Research input |
|---|---|---|
| Park et al., BTC, ISMIR 2019, §4.1 | Isophonics subset 221: Beatles 171, Carole King 12, Queen 20, Zweieck 18; Robbie Williams 65; USPOP2002 subset 185. Total 471. | Separately collected audio + timed chord labels → CQT: 22,050 Hz audio, 144 bins / 24 bins per octave from C1, hop 2,048; 10-s windows, 5-s overlap, log and training-set normalization. |
| Kim and Park, TE-DS, ICASSP 2026, §3.1 | Says it uses the same 471 pop songs as BTC; it does not publish a verified track-by-track manifest/alignment/fold match in the reviewed source. | Audio + aligned labels → CQT: 44,100 Hz, 144 bins / 24 bins per octave from C1, hop 4,410; 25.6-s segments, paper-described log scaling. |

Primary sources: [BTC paper §4.1](https://arxiv.org/pdf/1907.02698), [BTC README Data](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/README.md#data), [BTC three-source loader setup](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/train.py), [TE-DS paper §3.1](https://arxiv.org/html/2604.24386v1#S3.SS1).

BTC explicitly reports obtaining audio from online music services (example: Melon), then manually shifting labels to correct timing offsets. That operation was their alignment procedure, not proof that arbitrary versions can be aligned by one offset. A different edit, live version, tempo or internal cut may require another recording or piecewise realignment. Preserve original labels and version-specific alignment metadata if audio is admitted later. TE-DS describes manually aligned pairs but the reviewed sources do not establish exactly how its audio was obtained or that BTC's adjusted label files/folds are downloadable.

Same CQT width does not make the two paper frontends interchangeable: hop, sample rate, windows, scaling and normalization differ. The TE-DS public YAML is a template and even differs from the paper's log-scaling description; do not substitute it silently for an executable paper reproduction.

## What can actually be obtained from the cited sources?

| Source | Public material verified in this review | Missing prerequisite for the original CQT systems |
|---|---|---|
| Isophonics reference annotations | Timed chord LAB and other harmony/structure/beat annotations; CD editions/catalogue numbers identify reference recordings. | Matching audio acquired separately. No downloadable native BTC/TE-DS CQT bundle was verified on the reviewed pages. |
| Robbie Williams | Provider advertises chord/key/beat annotations for five albums; BTC uses 65 songs. | Matching audio acquired separately; no native CQT release verified. The provider's linked ZIP was not accessible through the web reader, so its full contents are not file-audited here. |
| USPOP2002 chord subset | MARL repository advertises 195 chord transcriptions in LAB/SVL, song lists, and explicitly no audio; BTC uses a subset of 185. | Obtain the appropriate recordings separately. The historic LabROSA pointer is not proof that audio access currently succeeds. No native CQT bundle verified. |
| McGill Billboard 2.0, context only | Metadata/index, structured annotations/LAB, Chordino `bothchroma.csv` + tuning, Echo Nest features. Provider explicitly excludes original audio. | These chroma features are not the 144-bin CQT required by pretrained BTC. No direct native-CQT admission follows from having this download. |

Provider sources: [Isophonics annotations and Audio/CD section](https://isophonics.net/content/reference-annotations.html), [Robbie Williams provider](https://ispl.deib.polimi.it/tools/), [USPOP/RWC README](https://github.com/tmc323/Chord-Annotations/blob/4b022ff5a95ff1d9ba1057ea4c982e45484d764f/README.txt), [Billboard Audio features](https://ddmal.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/).

The MARL repository also contains RWC-Pop annotations; this does **not** mean RWC-Pop was part of BTC's reported 471-song experiment. Likewise, 195 public USPOP annotations are not proof that all 195 were used by BTC. Counts/subsets and source identities must remain explicit.

The Billboard provider offers to consider requests for other non-invertible features under reasonable computation limits. This is a possible inquiry, not an available compatible CQT release or a promise of fulfillment. No one has been contacted by this review.

## Checkpoints do not supply the datasets

BTC publishes major/minor and large-vocabulary checkpoint files plus inference code. A pretrained recognizer does **not** require its original training audio to recognize a new recording; it requires audio of the **recording being analyzed**, or matching features. Annotation is needed for supervised training/evaluation, but not for merely producing predictions on that recording. Generating pseudo-labels for a feature-only target still requires a teacher that accepts those features.

TE-DS publishes `pre_train` / `full_train` code, YAML templates and local checkpoint-loading logic. At reviewed commit `96f5d8c15eacff7da7f24eff61252393f205e5d6`, no released checkpoint was verified. `dataset_list: [pop]` is a local loader name, not a downloadable data package. The full-training loader expects audio under `audio/pop` and labels under `label/chord/pop`; serialized `.pt` examples can also be preprocessing caches rather than learned weights. An encoder checkpoint alone would not constitute a fully trained event decoder.

Source anchors: [BTC inference/checkpoints](https://github.com/jayg996/BTC-ISMIR19/tree/2682317be668032e6e4b269ded36adaa2ad57df0/test), [TE-DS template](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/hparams.yaml), [TE-DS input loader](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py), [checkpoint loading](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/run.py).

## Consequence for the project

- Keep the chroma/Billboard controls as the presently executable song-domain study; complete the planned B13 reliability/complementarity audit before new training.
- Treat pretrained CQT BTC as an **optional external reference on admitted audio** (currently GuitarSet/SWD), not an input-compatible upgrade for Billboard or evidence of mixed-song quality. It does not require purchasing all 471 training songs merely to run inference.
- Native-compatible precomputed CQT could support inference without raw audio, but dimensionality alone is insufficient; verify extractor, frequency grid, hop, time origin, log/scaling and checkpoint normalization. Chroma cannot generally reconstruct the original CQT.
- For a credible new-song audio → chord claim, later admit matching mixed-instrument audio/labels or verified features under an explicit protocol. Audit edition/alignment and pretraining overlap. Chroma enables feature-only Billboard use but does not automatically make annotation-only Isophonics/USPOP/Robbie trainable.

This review changes the recommendation's prerequisites, not any weights, results, corpus roles or success criteria. No new teacher or student experiment is started.


## Follow-up: precomputed chroma leads — 8 December 2026

The annotation-only provider review above is not an exhaustive claim that Isophonics/USPOP have no distributed chroma. A wider search found two primary-source leads:

- [Columbia ELEN E4896, Chord Recognition practical](https://www.ee.columbia.edu/~dpwe/e4896/practicals.html) advertises `beatchromlabs.zip` (~8 MB), Beatles chroma and labels. The [generation notebook](https://github.com/dpwe/elene4896/blob/49e64315b7cd0da45449835d6e73f868e9b4268e/prac10/e4896_beat_sync_chroma.ipynb) processes 180 IDs in its saved output, uses audio-estimated beats and 12D `chroma_cqt` pooled by beat, and reduces most-overlapping raw labels to 25 categories, merging N/X and losing detailed qualities. This is a Beatles subset, not the complete Isophonics release, not NNLS24 and not pretrained BTC CQT. Raw detailed LAB references would have to be independently matched; the reduced labels cannot recover sevenths/rare-quality supervision or within-beat boundaries. Notebook output is not a verified archive inventory.
- [LabROSA timbre/chroma project](https://www.labrosa.org/projects/timbrechroma/) advertises `chromfeats.tgz` (~114 MB), beat-synchronous chroma for an 18-artist USPOP2002 subset used for artist identification. Its overlap with MARL's 195 annotated songs or BTC's 185-song subset, recording/timing correspondence and actual usable chord coverage remain unknown. Artist labels are not chord annotations.

The web reader could read the provider pages and Beatles generator but could not open either binary archive; neither archive has been downloaded, hash-checked, schema-audited or admitted. These are promising feature-access leads, not ready training corpora. Beat-averaged features may support a separately specified chroma experiment but cannot recreate missing CQT, bass-separated chroma or within-beat detail. No new training/adapter/notebook is introduced.
