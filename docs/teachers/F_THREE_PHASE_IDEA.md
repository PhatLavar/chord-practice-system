# Idea: teach F in three phases, from simple to complex

[Tiếng Việt](F_THREE_PHASE_IDEA-VIE.md)

**Status (1 January 2027): IDEA by PhatLavar. Not locked, nothing authorized, nothing run.** Planning starts only after [F-POP-v1](F_POP_V1.md)'s final result. This page sets no arms, seeds, training lengths, limits, budget or dates.

## The idea

F learns the way a beginner might: **single chords first, then music played by a machine, then real songs.** Each phase is harder than the one before, and different datasets fit different phases.

Only the order of the data changes. The network, the NNLS24 input and the chord vocabulary stay as they are. The general name for this is **curriculum learning**.

## Where it fits

```mermaid
flowchart TD
    subgraph NEW["New: three phases for teacher F"]
        A["Phase 1: single chords"] --> B["Phase 2: machine-made music"] --> C["Phase 3: real songs"]
    end
    C --> D["F is frozen"]
    subgraph OLD["Figure 5.5 of the submitted report, unchanged"]
        E["F labels songs"] --> G["Student learns: stage 1, stage 2"]
    end
    D --> E
```

**Phases belong to the teacher, stages to the student.** The report already uses "stage 1" and "stage 2" for the student, so the teacher's steps have another name.

## Candidate datasets (a proposal)

| Phase | Dataset | Labelled hours | What it offers |
|---|---|---|---|
| 1 | jazznet | 6.10 | many `7`, `maj7` and `min7`, a little `dim`; piano made by machine |
| 1 | isolated-guitar-chords | 1.03 | `maj` and `min` only; a real guitar |
| 2 | POP909-CL | 49.32 | real Chinese pop songs as written notes (MIDI), turned into sound by machine. Depends on F-POP-v1 |
| 3 | Billboard train | 19.3 | 367 real songs |
| 3 | RWC-Pop | 6.03 | the 93 songs F trains on; all 100 songs had 6.78 h before the audit |
| 3 | GuitarSet | not listed here | 240 recordings, players 00 to 03 |
| 3 | SWD | not listed here | 38 recordings |

- **jazznet is not only single chords.** Of the 6,163 clips used so far, 1,471 are single chords and 4,692 are short chord progressions ([receipt](../../reports/teachers/f-aux-v1/input-check.json)). Which clips belong in phase 1 is open.
- **PhatLavar first named AAM for phase 2.** The proposal replaces it with POP909-CL. AAM has only `maj` and `min` labels, and in [F-AAM-v1](F_AAM_V1.md#training-28-december-2026-no-useful-gain) F's `min7` recall was 5.49 with AAM against 16.41 for the matched control. There AAM was mixed into the songs, not used as a phase of its own.
- **Not used:** AAM and BPSD (tried, not adopted); SECD and JazzSAMBA (on hold). Billboard dev and test are only for scoring.

**The student's data stay as in the report:**

| Kind | Songs |
|---|---|
| Labelled | Billboard, GuitarSet and SWD: 645 recordings |
| Unlabelled | the 146 Billboard `train_hidden` songs, their labels unseen |
| Only a sketch | FMA, in [S2b](../student/S2B_SKETCH.md#31-candidate-cc-sources-and-licences-urls-read-by-the-sketch-on-2026-12-13); not downloaded, not approved |

Unlabelled songs must be songs that F never learned from.

**To reconcile first:** the [S2b sketch](../student/S2B_SKETCH.md#5-evaluation) would set aside half of the 146 `train_hidden` songs as a new test set. The two plans must be made to agree before either is locked.

## What is already known

- **Phase 1, then songs: not confirmed.** In [F-AUX-v2](F_AUX_V2.md#11-results-25-december-2026), F learned from both phase 1 sets first. Against the same number of updates on songs only it gained +0.721 points, interval [0.131, 1.400]; +1.0 was needed. Recall of `7` was 19.68 against 8.81. The song phase had 2,000 updates there and has 8,000 today, so the gain may shrink.
- **Phase 2, then phase 3:** [F-POP-v1](F_POP_V1.md) tests this. It waits for its Kaggle run.
- **All three phases in a row:** never tried.

## What it would have to show

That the **order** helps, not just more data. So it needs a comparison with the same data and the same number of updates, mixed from the start.

## When, and what must be decided first

- **If POP909-CL helps in F-POP-v1,** the idea is worth planning. **If not,** phase 2 loses its candidate and the case is weak.
- **It would reopen a rule.** On 30 December 2026 PhatLavar decided that POP909-CL is the [last data trial for F](../baselines/F_AUXILIARY_DATA_PLAN.md#stopping-rule-for-fs-data-phatlavar-30-december-2026). Only PhatLavar can reopen it, in words, with the reason recorded. **This has not been done.**
- **It also touches [T10](T10_TEACHER_REPLACEMENT.md#7-outcomes).** T10's locked text says that none of its outcomes leads to new training of F, and it allows the Billboard test songs to be opened only once more.

## Why it matters for a paper

PhatLavar wants to write a paper on chroma features and easily accessible datasets.

### Closest earlier work

Rowe and Tzanetakis, [Curriculum Learning for Imbalanced Classification in Large Vocabulary Automatic Chord Recognition](https://archives.ismir.net/ismir2021/paper/000073.pdf), ISMIR 2021. The main session read the abstract, sections 1 to 3 and the start of section 4. **The results tables were not checked.** Its [repository](https://github.com/RLuke22/curriculum-learning-acr) still says that the source code will be released.

| | The 2021 paper | PhatLavar's idea |
|---|---|---|
| Chord vocabulary | 170 chords, the same as F | 170 chords |
| Input | CQT | NNLS24 chroma |
| Data | one set of 1,217 real tracks (Billboard, RWC-Pop, Isophonics, MARL) | different sources, one kind per phase |
| What goes from easy to hard | chord types: common ones first, then more and more weight on rare ones in the loss | how complex the sound is: single chords, machine-made music, real songs |

The authors report that they recognise rare types better than existing methods.

- **Curriculum learning for chord recognition is not new, and we must not claim that it is.**
- **What may be new is narrower:** the order of easily accessible data sources, on chroma. The paper has no separate steps for single chords or machine-made music.
- **The paper must be cited,** and its way of weighting rare chords is a natural comparison. No comparison is designed here.

### Other findings

- **An earlier paper, [ISMIR 2011](https://archives.ismir.net/ismir2011/paper/000030.pdf):** it orders songs by how easy their online labels are. Only a search summary was read. The 2021 paper names McVicar et al. 2011 as the only earlier use of curriculum learning in chord recognition known to its authors.
- **A quick search on 1 January 2027 found nothing with these three phases. That does not prove the idea is new.** A full search is still needed.

## Rights

- **isolated-guitar-chords:** its [page](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) states CC BY 4.0 and says the recordings were made manually (checked 1 January 2027). The two public questions about recording rights in [our notes](../baselines/AUX_AUDIT_V2.md) are in the author's chord-detector repository: [issue 5](https://github.com/Severynson/chord-detector/issues/5) (open) and [issue 6](https://github.com/Severynson/chord-detector/issues/6) (closed), both from October 2026. They ask whether the author made the recordings and whether CC BY 4.0 covers the audio. **Neither has an answer** (0 comments, seen 1 January 2027). PhatLavar keeps the set for research use only. F-AUX-D9 stays: do not redistribute it, and recheck before releasing a model. The author must be credited.
- **RWC-Pop:** CC BY-NC 4.0. Every F trained on it, and every student of that F, is non-commercial.
