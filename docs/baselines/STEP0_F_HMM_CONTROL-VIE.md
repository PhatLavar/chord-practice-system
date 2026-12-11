# Step 0: control giải mã F + HMM (`step0-f-hmm-control-v1`)

[English](STEP0_F_HMM_CONTROL.md)

**Trạng thái: implemented, locally checked, đã chạy trên CPU, verified (11/12/2026).** Phân tích CPU không train; không có bước Kaggle. Kết luận theo gate đã khóa: **REFUTED với E13 và REFUTED với B21-B.** Một seed trên Billboard development đã bị xem nhiều lần: đây là screen, không phải significance hay generalization.

Đây là adaptation, không phải reproduction decoder của paper nào.

| Mục | Đường dẫn |
|---|---|
| Config | [configs/baselines/step0-f-hmm-control.json](../../configs/baselines/step0-f-hmm-control.json) |
| Viterbi, calibration, gate | [src/acr/evaluation/hmm.py](../../src/acr/decoding/hmm.py) |
| Điều phối | [tools/analyze_f_hmm_control.py](../../src/acr/experiments/step0/run.py) |
| Tests | [tests/test_f_hmm_control.py](../../tests/test_f_hmm_control.py) |
| Setup receipt | [setup-verification.json](../../reports/baselines/step0-f-hmm-control/setup-verification.json) |
| Result receipt | [result-verification.json](../../reports/baselines/step0-f-hmm-control/result-verification.json) |
| Output phân tích | [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json), [recordings.csv](../../reports/baselines/step0-f-hmm-control/analysis/recordings.csv), [run.json](../../reports/baselines/step0-f-hmm-control/analysis/run.json) |

Protocol khóa được soạn trong một handoff note tạm, bị gitignore (sha256 `c58f3314…5f32`, ghi trong result receipt). Mục dưới đây là bản chép lại lâu dài; không sửa sau khi có kết quả.

## 1. Protocol đã khóa (PhatLavar khóa ngày 11/12/2026)

Quyết định khi khóa: duyệt nguyên margins 1.0 / 0.5 / 2.0 điểm phần trăm; giữ và duyệt diagnostic D2 (F + HMM chỉnh theo số lần đổi hợp âm **dự đoán** của từng E trên dev, không dùng nhãn dev). Không thay đổi gì khác.

**Câu hỏi.** Giải mã Viterbi trên F +Billboard B13 đóng băng, với penalty tự chuyển cố định, có cho segmentation trên Billboard dev ít nhất tốt bằng E13 và B21-B mà không mất Tetrads không? Nếu có, đóng góp "biên/vùng" mà E được cho là mang lại đã có sẵn từ giải mã có cấu trúc của F.

**Anti-claim cần loại trừ.** "E bổ sung thông tin segmentation", trong khi độ mạch lạc của E chỉ phản ánh tần suất đổi hợp âm thấp hơn mà F + HMM cũng đạt được.

**Bằng chứng trước khi khóa (evaluator khác nhau).** Boundary F1 ±0.2 s của F argmax 43.60 so với E13 4.66 ([B13 audit](BILLBOARD_MIXTURE_INSTRUCTION.md)) và B21-B 39.67 ([B21](E_SEGMENTAL.md)). Over/under-segmentation của E13 94.67/24.52; F 76.03/84.66. Trước Step 0 chưa tìm thấy over/under của B21-B. Step 0 chấm lại mọi arm bằng một evaluator.

### Các arm

| ID | Hệ thống | Penalty | Vai trò |
|---|---|---|---|
| A0 | F argmax, replay CPU | không | baseline; kiểm tra replay |
| H1 | F + Viterbi, điểm Σlog softmax − λ·[y_t≠y_{t−1}], 170 state BTC, start đều | λ_count, calibrate trên train | **chính, có gate** |
| H2 | như trên | λ_stat = log(p/((1−p)/169)); p = tỉ lệ tự chuyển của reference Billboard train trên grid F | sensitivity phụ |
| E13 | timeline dev operational đã chọn của B13 TE-DS/SPLIT | n/a | đối chứng |
| B21B | timeline dev operational tự dự đoán biên của B21 span-flat đã chọn | n/a | đối chứng |
| D1 | quét λ trên dev cho F + HMM, cùng grid | chỉ diagnostic | Pareto frontier, không gate |
| D2 | F + HMM với λ khớp số lần đổi **dự đoán** của từng E trên dev (không nhãn) | diagnostic, đã duyệt | control giải thích thay thế |

### Dữ liệu, metric, ngân sách

| Mục | Giá trị |
|---|---|
| Đánh giá | 110 representative Billboard dev (`splits/billboard-v1.csv`), reference gốc, dev đã lộ |
| Calibration | chỉ 367 representative Billboard train; nhãn dev chỉ dùng để chấm |
| Metric chính | Tetrads theo thời lượng, reference gốc |
| Phụ | Root/MajMin/Triads; boundary P/R/F1 ±0.2 s (thêm ±0.1/0.5); over/under-segmentation, Seg = min(over, under); số lần đổi mỗi bài; recall theo quality |
| Evaluator | code B13 audit (`tools/analyze_billboard_teachers.py`) cho mọi arm: `match_events` một-một, bỏ endpoint, gộp nhãn giữ nguyên liên tiếp |
| Độ bất định | paired bootstrap theo recording, 10.000 lần, seed 20261119; không gate |
| Ngân sách | chỉ CPU, không train, ≤4 giờ CPU; grid λ {0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}, sau đó ≤12 bước chia đôi |

### Chọn λ

λ_count là λ nhỏ nhất sao cho tổng số lần đổi nội bộ của F + HMM trên train nằm trong ±1% số lần đổi của reference train (theo 2512.22621 §5.1, khớp số transition)\*. Không chọn dựa trên dev.

> \*Đính chính (11/12/2026, ghi khi viết tài liệu T1): chú thích trong ngoặc ở trên sai về nguồn. arXiv 2512.22621 §5.1 dùng xác suất tự chuyển **cố định** (β = 0.15), cho khoảng 102 lần đổi mỗi bài trong paper đó; paper không khớp số transition. Chọn λ bằng cách khớp số lần đổi trên train là adaptation của dự án này. Quy tắc chọn đã khóa, cách thực hiện và mọi kết quả Step 0 không đổi. Xem [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md).

### Gate (H1 so với từng E_k; điểm phần trăm)

ΔT = Tet(H1) − Tet(A0); ΔB = BF1(H1) − BF1(E_k); ΔS = Seg(H1) − Seg(E_k). E_k có **lợi thế mạch lạc** nếu over(E_k) − over(H1) > 2.0 **và** under(E_k) ≥ under(H1) − 2.0.

| Kiểm tra | Luật |
|---|---|
| Replay hợp lệ | A0 khớp nhãn frame với export F B13 ≥ 99.9% thời lượng và Tetrads lệch ≤ 0.05; nếu không thì STOP |
| REFUTED với E_k | ΔT ≥ −0.5 và ΔB ≥ −1.0 và ΔS ≥ −1.0 và không có lợi thế mạch lạc |
| NOT REFUTED | ΔT ≥ −0.5 và một điều kiện khác không đạt |
| INVALID | ΔT < −0.5: báo cáo H2; không chỉnh lại trên dev |

### Kết quả và bước tiếp theo đã định trước

| Kết quả | Tiếp theo |
|---|---|
| Refuted cả hai | Bỏ vai trò biên của E. Thiết kế pseudo-label dùng segmentation F + HMM làm mặc định và control bắt buộc. Mọi vai trò của E chỉ có thể là identity, cần bằng chứng mới. |
| Refuted một | Chỉ E_k còn lại là ứng viên segmentation. |
| Không refuted, D2 cũng không khớp E_k | Thiết kế protocol pseudo-label cho student so sánh pseudo-label phân đoạn bởi E_k và bởi F + HMM. |
| Không refuted, nhưng D2 khớp E_k | Chỉ khác operating point; người dùng quyết định. |
| Invalid | Người dùng quyết định; không tự quét. |

### Sổ giả định

| ID | Lựa chọn | Ý nghĩa |
|---|---|---|
| A1 | Posterior làm emission, off-diagonal đều | HMM 2512.22621 §5.1; không chia class prior |
| A2 | λ_count từ train in-sample | F đã thấy bài train nên λ_count có thể quá nhỏ cho dev; bất lợi cho H1, nên pass là bảo thủ |
| A3 | Margins 1.0/0.5/2.0 điểm | đặt trước mọi output Step 0 |
| A4 | Seg = min(over, under) | quy ước mir_eval; chặn E thoái hóa ít đổi |
| A5 | Dùng lại output E, không chạy lại | export operational đã chọn |
| A6 | Chỉ Billboard | một seed, dev đã lộ; screen, không phải significance |

## 2. Implementation và kiểm tra local

Quyết định của người dùng sau implementation (11/12/2026): chấp nhận cache Billboard local theo **tương đương nội dung** thay cho byte SHA-256, và chấp nhận bốn diễn giải của implementer bên dưới.

- Cache: protocol ghi `data/processed/whole-record-nnls1/` vắng mặt, nhưng thực tế đã có sẵn. Cả 477 file NPZ khác byte SHA-256 so với metadata cache B13 (numpy local 2.5.5, B13 trên Kaggle dùng numpy 2.1.3). Identity, sources, splits và roles khớp; JSON khớp sau chuyển LF; `times` và nhãn frame dev bằng export F đã ghi ở 110/110 recording. Smoke nghiêm (`--smoke 2 2`) dừng đúng thiết kế tại gate này; lần chạy đầy đủ dùng `--accept-content-equivalent-cache`.
- Diễn giải: "Tetrads within 0.05" là 0.05 điểm phần trăm; số lần đổi trên train tính trên grid frame của F; số đếm D2 là biên nội bộ của timeline đã gộp; `d2_matches` dùng điều kiện refute của H1 nhưng bỏ ΔT.
- Tests: 43 passed, 0 failed (18 test known-answer mới trong `tests/test_f_hmm_control.py` và sáu file test liên quan có sẵn). Lệnh và danh sách trong [setup receipt](../../reports/baselines/step0-f-hmm-control/setup-verification.json).

## 3. Kết quả đã verify (11/12/2026)

Nguồn: [result receipt](../../reports/baselines/step0-f-hmm-control/result-verification.json); số liệu từ [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json). Chấm lại độc lập (reference `full.lab` gốc, Viterbi riêng, mir_eval) khớp summary.json trong 5e-13 điểm cho cả sáu arm (lần verify lại sau khi đổi người khóa: trong 1e-13), gồm Root/MajMin/Triads và boundary F1 ở 0.1/0.5 s.

**Toàn vẹn.** Lần chạy hiện tại (sau khi đổi người khóa): HEAD và revision trong run.json `9b62336`; sha256 config `eb478649…` bằng `plan_sha256` trong run.json (lần chạy đầu: HEAD `e623835`, config `7d04fbd4…`); hash LF của 7 file code bằng run.json. Cohort 110 dev + 367 representative train_labeled; không dùng train_hidden hay test. ZIP kết quả và checkpoint B13/B21 bằng hash đã verify trước. Chạy CPU 1471.7 s (lần đầu 490.1 s; giới hạn 4 giờ CPU), exit 0, không train, không dùng input oracle khi suy luận.

**Đổi người khóa (11/12/2026).** Theo yêu cầu của PhatLavar, `locked.by` trong config đổi từ "human" thành "PhatLavar" (commit `bcf1504`); nội dung protocol không đổi. Phân tích được chạy lại và verify lại độc lập. summary.json và recordings.csv giống hệt từng byte lần chạy đầu; run.json chỉ khác revision (`e623835` → `9b62336`), plan_sha256 (`7d04fbd4…` → `eb478649…`) và thời gian chạy. Mọi điểm số và verdict của gate dưới đây không đổi. Output và receipt của lần chạy đầu được lưu ở `runs/step0-f-hmm-control/superseded-v1-by-human/` (không đưa vào Git).

**Replay.** Khớp frame 1.0; |ΔTetrads| = 2.8e-14 điểm. PASS.

**Calibration (chỉ train).** Số lần đổi reference train 33.645. λ_count = 3.0344 (33.981 lần đổi, trong +1%; 66.938 ở λ = 0; 34.089 ở λ = 3.0; 12 bước chia đôi). λ_stat = 8.3216 (p = 0.96052).

### Billboard dev, 110 recording (%)

| Arm | Root | MajMin | Triads | **Tetrads** | BF1 ±0.1 | BF1 ±0.2 | BF1 ±0.5 | Over | Under | Seg | Đổi/bài |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 70.67 | 69.86 | 63.26 | **49.80** | 27.93 | 43.60 | 58.08 | 76.03 | 84.66 | 76.03 | 176.09 |
| H1 (λ 3.034) | 71.04 | 70.43 | 63.78 | **50.14** | 31.42 | 52.12 | 71.54 | 85.21 | 78.52 | 78.52 | 93.52 |
| H2 (λ 8.322) | 70.00 | 69.57 | 63.00 | **49.60** | 30.32 | 49.87 | 68.71 | 89.51 | 71.57 | 71.57 | 69.78 |
| E13 | 37.52 | 34.03 | 30.81 | **25.13** | 2.23 | 4.66 | 10.39 | 94.67 | 24.52 | 24.52 | 13.18 |
| B21B | 68.30 | 65.53 | 59.34 | **48.25** | 23.85 | 39.67 | 57.47 | 70.15 | 83.95 | 70.15 | 174.65 |

Boundary P/R ±0.2 s: A0 34.32/59.77, H1 54.23/50.16, H2 61.06/42.14, E13 20.21/2.63, B21B 31.31/54.09.

### Gate

ΔT(H1 − A0) = +0.34 (ngưỡng ≥ −0.5): PASS.

| So sánh | ΔB (≥ −1.0) | ΔS (≥ −1.0) | Lợi thế mạch lạc | Kết luận |
|---|---|---|---|---|
| H1 vs E13 | +47.46 | +54.00 | không: over(E13) − over(H1) = 9.46 > 2.0, nhưng under(E13) 24.52 < 76.52 | **REFUTED** |
| H1 vs B21B | +12.45 | +8.37 | không: over(B21B) − over(H1) = −15.06 | **REFUTED** |

Tổng thể: **refuted cả hai.** Dòng kết quả đã khóa: bỏ vai trò biên của E; thiết kế pseudo-label dùng segmentation F + HMM làm mặc định và control bắt buộc; mọi vai trò của E chỉ có thể là identity, cần bằng chứng mới.

H2 (chỉ báo cáo): ΔT = −0.20; REFUTED với cả E13 và B21B.

### Diagnostic (không gate)

- **D2.** Mục tiêu E13 là 1.450 biên dự đoán, không đạt được trên grid (thấp nhất 3.679 ở λ = 32); không mở rộng grid, đúng như đã khóa. Mục tiêu B21B 19.212 khớp ở λ = 0 (19.370, +0.82%), nên D2-B21B trùng A0; so với B21B: ΔB +3.94, ΔS +5.88, không có lợi thế mạch lạc, `d2_matches` true.
- **D1 quét λ trên dev** (Tetrads / BF1 ±0.2 / Over / Under):

| λ | 0 | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tetrads | 49.80 | 49.95 | 50.02 | 50.12 | 50.14 | 50.05 | 49.96 | 49.66 | 48.76 | 47.75 | 45.65 | 43.80 |
| BF1 ±0.2 | 43.60 | 48.84 | 50.35 | 51.77 | 52.11 | 52.18 | 51.57 | 50.23 | 46.66 | 43.19 | 36.69 | 31.35 |
| Over | 76.03 | 79.51 | 81.06 | 83.64 | 85.19 | 86.42 | 88.13 | 89.32 | 90.84 | 91.98 | 93.96 | 94.84 |
| Under | 84.66 | 82.75 | 81.61 | 79.99 | 78.54 | 77.08 | 74.30 | 72.02 | 67.46 | 63.18 | 55.69 | 49.85 |

- **Bootstrap** (khoảng 95% paired theo recording, lấy từ summary.json; không gate; **chưa** tính lại độc lập): H1 − A0 Tetrads [+0.14, +0.55], BF1 [+6.95, +10.09]; H1 − E13 Tetrads [+22.65, +27.41], Seg [+50.97, +56.94]; H1 − B21B Tetrads [−0.75, +4.35], BF1 [+10.01, +14.83], Seg [+4.24, +12.72].

### Claim

- **Được hỗ trợ, trong phạm vi protocol:** trên Billboard dev, F + HMM calibrate trên train bằng hoặc hơn E13 và B21-B về segmentation mà không mất Tetrads.
- **Không được hỗ trợ:** significance hay generalization (một seed, dev đã lộ, không có test set). Không kết luận gì về thông tin identity của E.

### Chưa verify

- Identity ở mức byte của mảng NPZ trong cache local so với cache B13 trên Kaggle (chấp nhận theo tương đương nội dung qua cờ PhatLavar duyệt; lần chấm lại độc lập dùng cùng cache local; mảng `x` train chỉ được xác nhận qua hash recipe/source).
- Replay forward trên GPU; chỉ replay CPU torch 2.15.0.
- Khoảng bootstrap và recall theo quality chưa tính lại độc lập.
- Pin state đã chọn của E13 và B21B ngoài việc SHA-256 của ZIP kết quả bằng nhau (tool phân tích có kiểm, verifier chưa kiểm lại).
- Config đã đổi người khóa là bản đã commit: lúc verify lại nó chưa được commit (commit sau đó trong `bcf1504`); identity chỉ dựa trên hash. Lúc verify lần đầu, config, code và protocol chưa được track.
- Generalization: một seed, dev đã lộ, không có test set.

## 4. Hướng tiếp theo được đề xuất (chờ người dùng cho phép)

**Đề xuất, chưa được cho phép.** Thiết kế S2: pseudo-label nhất quán theo đoạn trên bài không nhãn, dùng F + HMM làm bộ phân đoạn, cùng với chuẩn bị nguồn audio không nhãn có giấy phép CC. Chưa có protocol, code, tải dữ liệu hay train cho S2.

Bối cảnh từ trao đổi ngày 11/12/2026: tính bổ sung frame-event phải thắng được giải mã có cấu trúc của F; KD trên chính các bài đã có nhãn đầy đủ không mang thông tin mới; mức cải thiện mà Phan et al. (arXiv 2602.19778) báo cáo đến từ khoảng 1.000+ giờ audio không nhãn. Nhận định cuối được ghi lại từ trao đổi; tài liệu này không đọc lại paper.
