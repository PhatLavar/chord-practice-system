# T10: may a new F replace the frozen F + HMM teacher?

[Tiếng Việt](T10_TEACHER_REPLACEMENT-VIE.md)

**Status (1 January 2027): LOCKED by PhatLavar on 2026-12-31 as `t10-teacher-replacement-v1`, with amendment 1 of 2027-01-01 (`maj` limit back to 3.0). The code exists. Nothing has been run on the candidate and there is no result.** It waits for F-POP-v1's verified verdict. The locked protocol is copied in full in the [appendix](#appendix-a-locked-protocol).

**The teacher in use does not change now.** It is still the frozen F + HMM.

| Item | State |
|---|---|
| Config | [t10-teacher-replacement-v1.json](../../configs/teachers/t10-teacher-replacement-v1.json) |
| Code | `src/acr/experiments/t10/` |
| Tests | `tests/test_t10_rules.py`, `tests/test_t10_run.py` |
| Notebook | none; it runs on the CPU of PhatLavar's computer |
| Commits | `32fba7b`. **It still holds the `maj` limit of 5.0;** the amended config and tests follow in a later commit |
| Receipts | [setup-verification.json](../../reports/teachers/t10-teacher-replacement-v1/setup-verification.json), about the code only |

## 1. In short

- **Question:** does a newer F, with its own HMM, label songs better than the teacher in use, on songs that were never used to choose anything about F?
- **One candidate.** [F-POP-v1](F_POP_V1.md)'s verified verdict names it. Nobody picks the better-looking of two.
- **Two exams.** First the 110 familiar Billboard dev songs. Only if the candidate passes there are the 111 Billboard test songs opened, once.
- **Three outcomes:** REPLACE, KEEP or INVALID. After REPLACE, PhatLavar still has the final word.
- **A better teacher is not proof of a better student.** That needs its own experiment.

**Words used here.** **T** is the teacher in use, F + HMM. The **HMM** smooths F's chord sequence; its setting **λ** decides how strongly. **Argmax** means F without the HMM. **Dev** means the 110 Billboard development songs. A **clear loss** means that the mean is beyond the limit and the whole 95% interval lies on the bad side of 0.

Numbers marked * are estimates, arithmetic or guesses made before the lock and have **no receipt**.

## 2. The two systems

| | T, in use | Candidate |
|---|---|---|
| Network | B13 +Billboard F, seed 20261119 | named by F-POP-v1, see below |
| HMM | λ 3.0344 | the same code, its own λ |

| F-POP-v1's verified verdict | Candidate |
|---|---|
| ADOPT | arm P, seed 20330110, update 8,000 |
| NOT ADOPTED | F-MIX-v1's arm R, seed 20320110, update 8,000, state `00b4da46efa8…` |
| INVALID | none; this study waits |

The earlier representative, F-LEN-v1's L8 at seed 20280110, is **superseded** and is not a candidate.

**Known before the lock.** The protocol was written with these numbers in view, so dev is nearly decided for Tetrads and sevenths. No number exists yet for a candidate with an HMM, or for a candidate on the 111 songs.

| | T, dev (T1's count) | T, test (T1's count) | Arm R without HMM, dev, 6-seed mean (F studies' count) | Arm R, seed 20320110, dev (F studies' count) |
|---|---|---|---|---|
| Tetrads | 50.14 | 47.73 | 55.66 | 55.41 |
| Boundary F1 at 0.2 s / Seg | 52.12 / 78.52 | 51.29 / 76.97 | not measured | not measured |
| `maj` / `min` recall | 79.4 / 51.7 | 75.9 / 54.9 | 76.7 / 54.3 | 76.3 / 54.1 |
| `7` / `min7` recall | 2.0 / 0 | 1.5 / 0 | 30.3 / 34.6 | 28.0 / 36.3 |
| N recall | 53.4 | 58.4 | 58.1 | 59.7 |

Sources: [T1](T1_FROZEN_TEACHER_BASELINE.md) and [F-MIX-v1's verdict](../../reports/teachers/f-mix-v1/verdict.json).

### Two ways of counting

**The recall rows above must not be compared across T and R.** The two kinds of columns count differently:

- **T1's count** ignores the bass: `C:maj/2` answered `C:maj` is right.
- **The F studies' count** calls that answer wrong.

In one count, the F studies', on the 110 dev songs:

| | T | Arm R, seed 20320110, without HMM | Difference |
|---|---|---|---|
| `maj` | 78.4 | 76.3 | −2.1 |
| `min` | 51.1 | 54.1 | +3.0 |
| `7` | 2.0 | 28.0 | +26.0 |

**In this study both systems are counted with T1's comparison,** for every chord type. Arm R's `maj` in that count is not known yet. T's 78.4 and 51.1 come from the locked note and have no receipt.

## 3. Protected songs: what PhatLavar allowed

**PhatLavar explicitly allowed ONE more opening of the 111 Billboard test songs,** only for this comparison and only after the dev gate has passed.

| Data | State |
|---|---|
| 111 Billboard test songs | one more scoring, of the two teachers only |
| Billboard `train_hidden`, 146 songs | sealed |
| GuitarSet player 04 | sealed |

- **It will be the third scoring on these songs,** after [T1](T1_FROZEN_TEACHER_BASELINE.md) and [S2a](../student/S2A_INSTRUCTION.md#7-billboard-test-one-shot-13-december-2026). The report must name both. The honest wording is "held out from every choice about F", not "never seen".
- **The price:** a later student of the new teacher may claim no result on these songs, because they helped to choose its teacher.

## 4. Setting the HMM

**The candidate's λ is the smallest one with which it makes as many chord changes on dev as T does** (93.52 per song), within 1%. No label is read.

- **Why not the old rule?** It used songs that F had learned. The candidate trained four times longer, and on learned songs λ could come out too small.
- **If the candidate already changes less often than T without an HMM,** λ is 0 and the study continues. Any other mismatch is INVALID.
- The old rule is computed for the report only, on dev only. T keeps its λ.

## 5. Order of steps

1. **Pins and replay.** Hashes match, and T gives its recorded dev scores again: Tetrads 49.80 without and 50.14 with the HMM, within 0.05. The candidate must also repeat its recorded score.
2. **Set λ** as in section 4.
3. **Does the HMM still help the candidate?** It stays if, on dev, Tetrads falls by at most 0.5 and Seg by at most 1.0, and boundary F1 does not fall. Otherwise the candidate is judged without it.
4. **Dev gate:** rules R1 to R4 below, and no clear loss beyond 1.0 on GuitarSet or SWD dev without the HMM. **Any failure means KEEP, and the 111 songs stay closed.**
5. **Freeze.** λ and both models are hashed, and a ledger is written before the first sealed file is read.
6. **One shot on the 111 songs.** T must repeat 47.30 and 47.73 within 0.05, otherwise INVALID.
7. **Independent verification,** then PhatLavar's final word.

## 6. Decision rule

The candidate's system minus T, in points, on dev as the gate and on the 111 songs as the decision. The 95% interval comes from redrawing songs 10,000 times. All four must hold:

| Rule | Requirement |
|---|---|
| **R1, primary** | Tetrads at least **+1.0**, interval above 0 |
| **R2** | true `7`, `min7` and `maj7` time labelled exactly right: at least **+2.0**, interval above 0. Easy, because T has almost none |
| **R3** | no clear loss beyond 1.0 in boundary F1 at 0.2 s, or in Seg |
| **R4** | no clear loss beyond the limits below |

| Measure | May be lower by at most |
|---|---|
| `maj` recall | **3.0** (amendment 1; 5.0 at the lock) |
| Major chord right (`maj`, `7` or `maj7` on the right root) | 3.0, new |
| `min` recall | 5.0 |
| Minor chord right | 3.0 |
| `7` recall | 0; was 5.0, which could never fail because T has only 1.5 to 2.0% |
| N recall | 3.0 |
| False N | may **rise** by 1.0 |

A mean beyond its limit whose interval still reaches 0 is a **warning**. PhatLavar sees it before the final word.

### Short history of the `maj` limit

1. **At the lock (31 December 2026): relaxed from 3.0 to 5.0** (T10-D5). It was put to PhatLavar as a relaxation, proposed with the dev numbers known, and approved. The main reason: arm R seemed to lie 3.1 points below T.
2. **That gap was wrong.** It mixed the [two ways of counting](#two-ways-of-counting). Counted in one way, arm R lies 2.1 below T at the candidate seed (78.4 against 76.3), and 1.7 below in the mean of six seeds. That is inside 3.0.
3. **Amendment 1 (1 January 2027): back to 3.0,** changed by PhatLavar before any candidate score of this study existed. This is stricter. Nothing else changed; "major chord right" stays at 3.0.

This is how "major, minor and dominant 7 must keep their level" is tested here: against T. F-POP-v1 tests it against arm R, where the `maj` limit is also 3.0. That is a separate rule.

## 7. Outcomes

| Outcome | When | Next |
|---|---|---|
| **REPLACE** | the dev gate passes, R1 to R4 hold on the 111 songs, the result is verified, and PhatLavar says yes | export and pin the new teacher |
| **KEEP** | any rule fails, or PhatLavar declines | T stays the teacher |
| **INVALID** | a pin, replay, λ or time limit fails | T stays; the cause is reported. A technical fault is repaired and the run repeated under the same rules |

- **PhatLavar can turn REPLACE into KEEP. Nobody can turn KEEP into REPLACE.**
- **No outcome leads to** new training of F, new data, another seed, HMM rule, limit or candidate.
- **A fault found after the ledger exists** needs a new run identity and PhatLavar's yes. Both results are kept.
- The student study needs its own protocol in every case.

### If the verdict is REPLACE

- **Every student of the new teacher is non-commercial,** because the new F trained on RWC-Pop. This is a project rule, not legal advice.
- **T is archived unchanged** and stays usable.
- **S1 and S2a stay tied to T.** A student of the new teacher may not be compared with their numbers as if only the teacher had changed.
- The new teacher is exported as a private bundle, never into Git. Replaying it must give the dev result again.

## 8. Honest chances

| True Tetrads gain | 0 | +1 | +2 | +3 |
|---|---|---|---|---|
| R1 passes* | 2.5% | 26% | 74% | 97% |

- The designer guesses about 8 in 10 for REPLACE*. This is a guess, not a measurement.
- With no true change, at least one of the nine measures in R3 and R4 would still show a loss by luck in at most about 23% of cases*. The exact rate is not known.

## 9. Cost and waiting

| Item | Value |
|---|---|
| Computing | about 45 to 90 minutes on the CPU*, limit 4 h |
| Kaggle, downloads, checks by hand | none |
| Waits for | F-POP-v1's result **and** its verification |

**F-POP-v1's Kaggle run has not started.** On 31 December 2026 PhatLavar had a little over 4 GPU-hours left for the week, and the run needs about 8.6*. It waits for the weekly quota, expected around 2 January 2027.

### State of the code

- **Tests before the commit:** 43 new tests pass, and 11 of 11 deliberate breaks were caught ([receipt](../../reports/teachers/t10-teacher-replacement-v1/setup-verification.json)). They were run with the 5.0 limit.
- **T was replayed on dev** and gave T1's numbers again. Arm R was only loaded and hashed: no answer, no score.
- **One slip:** an existing test hashed the 114 files of the sealed Billboard test folder. Nothing in them was parsed or scored.
- The implementer's readings of open points are in `implementer_readings` in the [config](../../configs/teachers/t10-teacher-replacement-v1.json).

### Run steps

PhatLavar has nothing to run. Commands are run from the repository root.

| Step | What | Needs |
|---|---|---|
| 1 | F-POP-v1 is scored and verified | `reports/teachers/f-pop-v1/verdict.json` and **verification file 1** |
| 2 | `python -m acr.experiments.t10.candidate`, then commit the pins | step 1 |
| 3 | `python -m acr.experiments.t10.run --rehearsal 3 --output <new folder>` | step 2; dev songs stand in for the sealed ones |
| 4 | `python -m acr.experiments.t10.run --full`, the one real run | step 3 |
| 5 | independent verification | **verification file 2** |
| 6 | `python -m acr.experiments.t10.export --final-yes "<PhatLavar's words>" --date YYYY-MM-DD` | only after REPLACE, file 2 and PhatLavar's final yes |

**The verifier must write both verification files;** the programs refuse to continue without them.

| File | Must hold |
|---|---|
| 1. `reports/teachers/f-pop-v1/result-verification.json` | `protocol`, `status` = `verified`, `verdict`, `verdict_sha256_lf`; after ADOPT also `results_sha256` |
| 2. `reports/teachers/t10-teacher-replacement-v1/result-verification.json` | `protocol`, `status` = `verified`, `verdict`, `summary_sha256` |

## 10. Locked decisions

All seven were approved by PhatLavar as recommended.

| ID | Decision |
|---|---|
| **T10-D1** | Compare exactly one candidate, named by F-POP-v1, with T |
| **T10-D2** | Open the 111 Billboard test songs once more, only to compare the two teachers |
| **T10-D3** | Set the HMM so that the candidate changes chords as often as T, without reading labels |
| **T10-D4** | Replace only with at least +1 point, clearly beyond luck, and no clear loss elsewhere |
| **T10-D5** | `maj` may fall by up to 5 points (was 3) if "major chord right" falls by no more than 3. **Changed by amendment 1: `maj` by up to 3** |
| **T10-D6** | Every student of the new teacher is non-commercial |
| **T10-D7** | After REPLACE, PhatLavar confirms once more |

**The lock covers** code, tests, the CPU run and, after REPLACE and PhatLavar's final yes, the export.

**Not approved:** `train_hidden`, GuitarSet player 04, any download, any training of F or of a student.

## 11. What the result cannot show

- **That students get better.** In S2a, students taught by smoothed labels were not better than those taught by argmax labels.
- **That the recipe always gives a better teacher.** One model file is judged.
- Anything about other music or other audio features.
- That the 111 songs are fresh. T1's decision to keep the HMM was already made on them.

## 12. NOT verified

- The interval widths, the chances, the run time and "8 in 10".
- Whether the candidate over-learned its training songs, and what its λ will be.
- That this computer's data repeat the Kaggle model's scores within 0.05.
- That the 111 songs share no cover or artist with RWC-Pop or POP909-CL. The [POP909-CL title check](F_POP_V1.md#correction-the-download-does-hold-song-titles) was weak.
- The licence reading.
- The real run, its rehearsal on dev songs and arm P's checkpoint.
- Arm R's `maj`, `min` and `7` in T1's count.

## 13. Results

**Pending. The candidate has not been run or scored, and no sealed song has been read or scored.**

## Appendix A: locked protocol

Copied word for word from the gitignored note `.claude/handoff/01-protocol-designer-teacher-v2.md` (sha256 `f1d02d0de271ea822f49f95faca0067847a7336ebfd0a0c3623b9d82c04d1f33`). Only the title line is dropped and heading levels are shifted. It contains a summary in Vietnamese for PhatLavar.

**Amendment 1, section 14 at the end, overrides the `maj` limit of 5.0** wherever the older text names it. Before the amendment the note had sha256 `7acd58a16548d20ae9755c5823b7d501f2a93b7d1a0872d2c57b3e807feeb005`; only its status line changed and section 14 was added.

**Status: LOCKED by PhatLavar on 2026-12-31, see section 13. Amendment 1 of 2027-01-01, section 14, sets the `maj` limit back to 3.0 and overrides sections 6 and 13 there.** Written 2026-12-30 by protocol-designer. Identity `t10-teacher-replacement-v1` (section 11 says why not `t02`). At the lock nothing had been run, opened or scored, and F-POP-v1's result did not exist. It runs after that result.

#### Tóm tắt cho PhatLavar

**Câu hỏi:** F mới (học lâu hơn, có thêm RWC-Pop) có đủ tốt để thay "thầy" đang dùng không? Thầy chỉ có một việc: tự ghi hợp âm cho nhiều bài hát, để sau này model nhỏ (học trò) học theo.

**Vài từ cần biết:**

- **Thầy cũ (T):** F cũ + HMM. **Ứng viên:** F mới + HMM.
- **HMM:** bước làm mượt. F đoán nhiều lần mỗi giây nên hay nhảy hợp âm lung tung; HMM bỏ bớt những lần nhảy đó. Nó có một "núm vặn": vặn mạnh thì hợp âm đổi ít hơn.
- **110 bài quen:** đã dùng để so các bản F rất nhiều lần, nên điểm trên đó có thể đẹp hơn thực tế.
- **111 bài niêm phong:** chưa bao giờ được dùng để chọn F.

**Cách làm:**

1. F-POP-v1 quyết định ứng viên nào. Chỉ có một ứng viên, không chọn bản đẹp hơn trong hai.
2. Vặn núm HMM của ứng viên sao cho nó đổi hợp âm nhiều bằng thầy cũ. Bước này không xem đáp án.
3. So trên 110 bài quen. Không đạt thì dừng, không mở bài niêm phong.
4. Đạt thì mở 111 bài niêm phong **đúng một lần** và áp dụng luật đã chốt.

**Nên biết trước:**

- Tôi đoán khả năng "THAY" khoảng 8 trên 10. Đây là phỏng đoán, không phải số đo.
- "Thầy tốt hơn" **không** chứng minh "học trò tốt hơn". Điều đó cần một thí nghiệm khác.
- Máy của bạn tự chạy, ước tính dưới 1,5 giờ. Không cần Kaggle, không cần nghe hay kiểm tra bằng tay.
- Dù kết quả nào, không dạy lại F, không thêm dữ liệu, không thử HMM khác.

##### Các điều cần quyết định

| Số | Câu hỏi | Đề nghị |
|---|---|---|
| **T10-D1** | So đúng một ứng viên do F-POP-v1 chỉ định với thầy cũ? | Nên |
| **T10-D2** | **Cho mở 111 bài Billboard test thêm một lần, chỉ để so hai thầy?** Cần bạn nói rõ "đồng ý" | Nên. Kế hoạch học trò vốn đã không dùng các bài này để chấm, nên mất rất ít |
| **T10-D3** | Vặn HMM để ứng viên đổi hợp âm nhiều bằng thầy cũ, không xem đáp án? | Nên. Cách cũ dùng các bài F đã học, dễ cho núm vặn quá yếu |
| **T10-D4** | Chỉ thay nếu đúng hơn ít nhất 1 điểm, rõ hơn may rủi, và không mất rõ ràng ở phần khác? | Nên |
| **T10-D5** | Hợp âm trưởng được giảm tối đa 5 điểm (luật cũ là 3), nếu phần "trưởng, tính cả hợp âm bảy" không giảm quá 3? | Nên, nhưng đây là chỗ nới luật. Thầy cũ hầu như không gọi hợp âm bảy, nên điểm trưởng của nó cao hơn thực lực. Trên bài quen, ứng viên R (chưa có HMM) đang thấp hơn 3,1 điểm |
| **T10-D6** | Chấp nhận mọi học trò của thầy mới là **phi thương mại** (do RWC)? | Nên, nếu đồ án không bán sản phẩm. Thầy cũ vẫn được giữ nguyên |
| **T10-D7** | Khi kết quả là THAY, bạn còn một lần xác nhận cuối? | Nên. Bạn có thể từ chối thay; không ai được đổi GIỮ thành THAY |

---

Marks: [M] measured, in a doc or receipt; [A] arithmetic; [E] estimate; [J] judgement.

#### 1. Question and anti-claims

**Question.** On songs never used to choose anything about F, does the candidate with a recalibrated HMM label chords better than T, without a clear loss in boundaries or in the common chord types?

**Anti-claims to rule out**
- "It only looks better on the 110 songs used to choose it." Hence the sealed songs.
- "It wins or loses because its HMM smooths more or less." Both make equally many changes on dev.
- "It just says more sevenths." Wrong sevenths cost Tetrads and major or minor recall; all are judged.

#### 2. The two systems

| | T, in use | Candidate |
|---|---|---|
| Network | B13 +Billboard F, seed 20261119, checkpoint `8e0b61a3…` | **F-POP-v1 ADOPT:** arm P, seed 20330110, update 8,000. **NOT ADOPTED:** F-MIX-v1 arm R, seed 20320110, update 8,000, state `00b4da46…` |
| Decoder | Viterbi, λ 3.0344 | the same code, own λ (section 4) |
| Input scaling | its own pinned mean and std | its own pinned mean and std |

If F-POP-v1 is INVALID, this study waits. P's hash is copied from F-POP-v1's verified receipt first.

**Already known** [M]

| | T + HMM, dev | T + HMM, test | R without HMM, dev: 6-seed mean | R, the candidate seed |
|---|---|---|---|---|
| Tetrads | 50.14 | 47.73 | 55.66 | 55.41 |
| Boundary F1 at 0.2 s / Seg | 52.12 / 78.52 | 51.29 / 76.97 | not measured | not measured |
| `maj` / `min` | 79.4 / 51.7 | 75.9 / 54.9 | 76.7 / 54.3 | 76.3 / 54.1 |
| `7` / `min7` | 2.0 / 0 | 1.5 / 0 | 30.3 / 34.6 | 28.0 / 36.3 |
| N recall | 53.4 | 58.4 | 58.1 | 59.7 |

**Disclosure.** I saw these numbers while drafting. So dev is nearly decided for Tetrads and sevenths. No candidate + HMM number and no candidate number on the sealed songs exists.

#### 3. Which unexposed songs? (T10-D2)

| Option | For | Cost | Half-width of the 95% interval, Tetrads |
|---|---|---|---|
| **(a) 111 Billboard test songs. Recommended** | cache exists; never used to choose F; T's replay is a built-in check | third scoring on these songs, after T1 and S2a. S2B_SKETCH already bars them for new students | about ±1.5 [E] |
| (b) 73 of the 146 `train_hidden` | labels never opened | takes songs the student study needs for its final test (E-A), needs a new split; S2a students saw their features | about ±1.8 [E] |
| (c) GuitarSet player 04 | fresh | reserved for the thesis; solo guitar, not songs; needs a download | not known |
| (d) skip | free | the claim then rests on dev songs used by at least eight studies | none |

- **Basis of ±1.5:** L8 − C0, also long against short training, had ±1.23 on dev with six seeds averaged [M]. One checkpoint is noisier [J]. (b) is (a) times √(111/73) [A].
- **Honest wording for (a):** "held out from every choice about F", not "never seen". The report must name T1 and S2a.
- **Price of (a):** a later student of the new teacher must not claim a result on these songs, because they helped to choose its teacher.

#### 4. HMM calibration (T10-D3)

**The problem.** T's rule picks the smallest λ whose changes on 367 training songs match the labels. F had learned these songs. The candidate trained four times longer than T's recipe. On learned songs it may already change as rarely as the labels, and λ would come out too small for new songs.

| Rule | Role | Definition |
|---|---|---|
| **C-equal** | **primary** | the smallest λ with which the candidate makes as many changes on the 110 dev songs as T + HMM does there (93.52 per song, about 10,287 [A]), within ±1%. Same grid, 12 bisection steps. **No label is read** |
| C-train | report only, dev only | T's old rule for the candidate: 33,645 label changes on the train songs, ±1% |

**Why this is fair.** Neither network trained on dev, both must change equally often, and no score is used. Count matching has precedents here: Step 0's D2 and S2a's arm c. T keeps λ 3.0344: it is the teacher in use, and Step 0's curve shows that λ near its best on dev. Any advantage is T's.

**Unmatched**
- Candidate without HMM already changes less often than T + HMM: λ = 0, plain argmax. The study continues.
- Any other mismatch: INVALID. No grid extension, no switch to C-train.

Also reported: each network's changes without HMM, divided by the labels' changes, on train and dev. This shows whether the feared effect exists.

#### 5. Order

1. **Pins and replay.** Hashes of T, candidate, caches, splits, code and config. On dev, T must give 49.80 and 50.14, and the candidate without HMM its recorded Tetrads, each within 0.05. Otherwise INVALID.
2. **Calibration** by section 4.
3. **Does the HMM still help the candidate?** On dev, against its own argmax: it stays if Tetrads falls by at most 0.5, Seg by at most 1.0 (T1's margins) and boundary F1 does not fall. Otherwise the candidate's system is argmax, under the same rules against T + HMM. This one yes/no choice uses dev scores; T passed its own such test in Step 0. T1's +3.0 for boundary F1 is reported only: it was meant to prove a decoder, not to keep one.
4. **Dev gate:** R1 to R4 below, plus GuitarSet and SWD dev Tetrads without HMM: no clear loss beyond 1.0 against T (24.96 and 49.16 [M]; F-MIX-v1's margin). **Any failure: KEEP, the sealed songs stay closed.**
5. **Freeze and ledger.** λ, decoder choice and both states are hashed. The ledger is written before the first sealed file is read; hashing files is allowed earlier.
6. **One shot** on the 111 songs: T argmax, T + HMM, candidate argmax, candidate's system. T must reproduce 47.30 and 47.73 within 0.05, otherwise INVALID. No λ curve and no C-train here.
7. Independent verification, then PhatLavar's final word (T10-D7).

#### 6. Decision rule (T10-D4, T10-D5)

Candidate's system minus T + HMM, in points, on dev as gate and on the sealed songs as decision. Paired song bootstrap, 10,000 redraws, seed 20261119, 95%. The evaluator is T1's.

| Rule | Requirement | Margin from |
|---|---|---|
| **R1, primary** | Tetrads at least **+1.0**, interval above 0 | F-AAM-v1, F-LEN-v1 |
| **R2** | sevenths score at least **+2.0**, interval above 0 | F-MIX-v1 B1, there at equal count, here raw. Easy: T has almost none |
| **R3** | no clear loss beyond 1.0 in boundary F1 at 0.2 s, or in Seg | Step 0 |
| **R4** | no clear loss beyond the limits below | F-MIX-v1, except where marked |

| `maj` | Major chord right | `min` | Minor chord right | `7` | N | False N, may rise |
|---|---|---|---|---|---|---|
| 5.0 (new; was 3.0) | 3.0 (new) | 5.0 | 3.0 | 0 (new; was 5.0) | 3.0 | 1.0 |

- **Sevenths score:** share of true `7`, `min7` and `maj7` time labelled exactly right. It is not mir_eval's "sevenths" column in T1.
- **Major chord right:** in true `maj`, `7` and `maj7` time, the answer has the right root and one of these three types. Minor chord right is the same for `min` and `min7`.
- **Clear loss** means both: the mean is beyond the limit **and** the whole interval lies on the bad side of 0. A mean beyond the limit whose interval reaches 0 is a **warning**, shown before T10-D7.

**Why some limits differ**
- **`maj`:** T hardly ever says a seventh, so its `maj` recall is flattered. R lies 2.7 below T + HMM on dev in the mean and 3.1 at the candidate seed [A], before any HMM. A limit of 3.0 would be close to a coin toss for a better teacher [J]. `min` already has such a pair of limits. **This relaxation was proposed with the dev numbers known;** only the sealed songs are blind to it. PhatLavar can keep 3.0.
- **`7`:** T has 1.5 to 2.0%, so "at most 5 lower" could never fail.
- **`min7`, raw sevenths:** T has 0% `min7`; R2 replaces these limits.

PhatLavar's rule "major, minor and dominant 7 keep their level" is thus tested against T. Against arm R, F-POP-v1 tests it.

##### How often would luck decide?

| True Tetrads gain | 0 | +1 | +2 | +3 |
|---|---|---|---|---|
| R1 passes | 2.5% | 26% | 74% | 97% |

[A], normal noise, half-width 1.5 [E]; about +1.5 must then be observed. I expect a true gain of +3 to +5 [J].

In R3 and R4, a metric without any true change shows a clear loss in at most about 2.5% of cases. For all nine together that is at most about 23% [A], in practice less, because the margin must also be passed. **The exact joint rate is not known.** By the mean alone, Seg would fail far more often: its interval in T1's HMM test was [−0.44, +6.21] [M].

#### 7. Outcomes

| Outcome | When | Next step |
|---|---|---|
| **REPLACE** | dev gate passed, R1 to R4 hold on the sealed songs, verified, PhatLavar's final yes | export and pin the new teacher (section 8) |
| **KEEP** | any rule fails on dev or on the sealed songs, or PhatLavar declines | record it; T stays the teacher for the student protocol |
| **INVALID** | a pin, replay, calibration or time limit fails | T stays; report the cause to PhatLavar. A technical fault is fixed and repeated under the same rules |

- **No outcome leads to** new F training, data, seed, decoder, λ rule or margin, or to another candidate.
- **A fault found after the ledger exists** needs a new run identity and PhatLavar's yes. Both results are kept.
- The student study needs its own protocol in every case.

#### 8. If the verdict is REPLACE

**Export, private, never in Git:** state dict, model config, input mean and std, chord vocabulary, decoder choice and λ, feature recipe hashes, source receipt hash, `NON-COMMERCIAL.txt`, and a manifest with sha256. A replay from the bundle must equal the dev result.

- **Every student of the new teacher is non-commercial**, a project rule because of RWC.
- **S1 and S2a stay tied to T.** A student of the new teacher may not be compared with their numbers as if only the teacher had changed; that needs a control taught by T.
- **T is archived unchanged,** with its bundle `829b8fae…`, and stays usable.

#### 9. What this says about a teacher for students

- **Matter most:** Tetrads, sevenths, `maj` and `min`, the labels a student would copy; and N with false N, because wrong silence teaches silence.
- **Matter less:** boundaries. In S2a, students taught by smoothed labels were **not** better than those taught by argmax labels (−0.31 on test [M]), and S2B_SKETCH plans argmax labels. R3 only guards against a clear step back.
- **Reported, deciding nothing:** mean confidence and per-type recall.
- **No result here proves a better student.**

**One checkpoint.** The result covers this one file: "this model labels these songs better than T". It does not say that the recipe always gives a better teacher, nor anything about other music or audio front ends.

#### 10. Cost

CPU on this PC only; no Kaggle, download or manual check. T1 took 1,295 s [M]. Two networks and one extra calibration: **about 45 to 90 min [E], cap 4 h** (T1's cap), checked before the ledger is written.

#### 11. Identity, code and inputs

**Why not `t02-teacher-replacement-v1`?** The string is free, but `t02` already means F-AUX-v1's notebook and tag, and t03 to t09 are taken too. I found no study using `t10`. There is no notebook.

| Exists | Path |
|---|---|
| Viterbi and a `calibrate` that accepts any target count | `src/acr/decoding/hmm.py` |
| T's loader, replay, scorer, bootstrap | `src/acr/experiments/{step0,t01}/` |
| Ledger, access guard, reuse of the sealed cache with hash check | `t01/guard.py`, `s2a/heldout.py` |
| Loader for new checkpoints, minor chord right | `f_rwc/equal_count.py` |
| Sealed cache; R's results ZIP | `data/processed/t01-billboard-test-nnls1/`; `runs/imports/f-mix-v1-results.zip` |

**Missing, small:** a runner `src/acr/experiments/t10/` with config, candidate choice from F-POP-v1's verdict, C-equal, major chord right, song intervals for R2 and R4, export and tests. T1's runner refuses to start when the sealed cache exists, so it cannot be reused as it is. The rehearsal uses dev songs in place of sealed ones.

**Blocker:** F-POP-v1's verified verdict. **No new decoder:** by the coordinator's search, public code uses a CRF (BTC-ISMIR19, madmom) or a fixed self-transition Viterbi (arXiv 2512.22621), the family used here. I did not repeat it.

#### 12. NOT verified

- Interval widths, pass chances, run time, and "8 in 10".
- Whether the candidate over-learned the train songs, and its λ under either rule.
- Hashes and contents of the files in section 11; I only saw that they exist.
- That this PC's caches replay the Kaggle checkpoints within 0.05.
- That the 111 songs share no cover or artist with RWC-Pop or POP909-CL beyond the title checks. The POP909-CL check was weak: only 4 titles in Latin letters.
- The licence reading; not legal advice.

#### 13. Lock

> LOCKED by PhatLavar on 2026-12-31 ("Duyệt, khóa đi"). T10-D1 to T10-D7 as recommended, including `maj` at most 5.0 lower (T10-D5), which was named in the question as a relaxation proposed with dev numbers known. **PhatLavar explicitly allows one more opening of the 111 Billboard test songs, only for this comparison and only after the dev gate has passed.** The lock covers code, tests, the CPU run and, after REPLACE and PhatLavar's final yes, the export. Not approved: `train_hidden`, GuitarSet player 04, any download, any training of F or a student.

#### 14. Amendment 1 (2027-01-01)

> Changed by PhatLavar on 2027-01-01, before any candidate score of this study existed. Asked whether to use 3 points, PhatLavar answered: "vậy dùng mức 3 sẽ đảm bảo cân bằng giữa major và 7 nhỉ". **R4: `maj` may be at most 3.0 lower, not 5.0.** This is stricter. Everything else stays, "Major chord right" at 3.0 included.

**Why.** Section 6 said that R lies 3.1 below T + HMM in `maj` (2.7 in the six-seed mean). That mixed two ways of counting: 79.4 for T is T1's, which ignores the bass, and 76.3 for R is the F studies', which calls `C:maj/2` answered `C:maj` wrong. Counted as in the F studies [M]:

| Dev, 110 songs | T + HMM | R, candidate seed, without HMM | Difference |
|---|---|---|---|
| `maj` | 78.4 | 76.3 | -2.1 |
| `min` | 51.1 | 54.1 | +3.0 |
| `7` | 2.0 | 28.0 | +26.0 |

Against the six-seed mean of R (76.7) the difference in `maj` is -1.7 [A]. The candidate was therefore not beyond 3.0, and the main reason for the relaxation was wrong.

**Counting, made explicit.** Every per-type number of this study uses T1's comparison for both systems. R's `maj` in that count is not known. The other per-type numbers for T in section 2 are T1's count, those for R the F studies'.
