# T1: baseline teacher đóng băng (`t01-frozen-teacher-baseline-v1`)

[English](T1_FROZEN_TEACHER_BASELINE.md)

**Trạng thái: implemented, locally checked, đã chạy một lần trên CPU, verified (11/12/2026). Kết luận theo gate đã khóa: KEEP-HMM.** Không train, chỉ CPU, không có bước Kaggle, không tải dữ liệu. Một F đóng băng, chấm một lần duy nhất trên Billboard test giữ lại (111 representative). Bootstrap cụm ghép cặp cho khoảng tin cậy, không phải significance.

Đây là adaptation, không phải reproduction decoder của paper nào.

| Mục | Đường dẫn |
|---|---|
| Config | [configs/teachers/t01-frozen-teacher-baseline.json](../../configs/teachers/t01-frozen-teacher-baseline.json) |
| Package thí nghiệm | [src/acr/experiments/t01/](../../src/acr/experiments/t01/__init__.py) ([run](../../src/acr/experiments/t01/run.py), [rules](../../src/acr/experiments/t01/rules.py), [scoring](../../src/acr/experiments/t01/scoring.py), [guard](../../src/acr/experiments/t01/guard.py), [equivalence](../../src/acr/experiments/t01/equivalence.py)) |
| Dựng cache test | [src/acr/data/billboard/holdout.py](../../src/acr/data/billboard/holdout.py) |
| Tests | [tests/test_t01_frozen_teacher.py](../../tests/test_t01_frozen_teacher.py) |
| Setup receipt | [setup-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json) |
| Result receipt | [result-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json) |
| Sổ mở test | [test-ledger.json](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) |
| Output phân tích | [summary.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/summary.json), [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv), [recordings.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/recordings.csv), [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv), [run.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/run.json) |
| Commit | implementation `4e78cb2`, output chạy `8e7bf61`, receipt verify `6c17fda` |

Protocol khóa được soạn trong một handoff note tạm, bị gitignore (`.claude/handoff/01-protocol-designer.md`, sha256 `abfddf1254ac2ce146e833e17712ee01694307c20177c0937e366d0c3ee41039`, ghi trong result receipt). Git không thể cho thấy trạng thái đã commit của file đó; config đã commit (sha256 `10a5c1ce…`, commit trong `4e78cb2` trước khi chạy) chép nguyên văn D1–D8 và các ngưỡng gate. Mục 1 là bản chép lại lâu dài; không sửa sau khi có kết quả.

## 1. Protocol đã khóa (PhatLavar khóa ngày 11/12/2026)

Quyết định khi khóa (cả tám, theo đề xuất của main session):

- D1. Control làm mượt S1 dùng Gaussian (cùng họ filter với arm c của S2a), σ chọn trên train theo quy tắc khớp số lần đổi.
- D2. LOẠI H3 (ma trận chuyển ước lượng từ train); để dành cho khóa luận.
- D3. Duyệt nguyên các margin: G1 Tetrads(H1 − A0) ≥ −0.5; G2 boundary F1@0.2 s (H1 − A0) ≥ +3.0 với cận dưới bootstrap 95% > 0 và Seg(H1 − A0) ≥ −1.0; G3 so với S1 với ±1.0 boundary F1 và −0.5 Tetrads.
- D4. Vai trò test của GuitarSet player 04 không chấm, giữ bảo vệ cho khóa luận (không tải).
- D5. Việc T1 chấm Billboard test không tiêu tốn lần chấm test student duy nhất của S2a.
- D6. Được thêm điểm test vào đường cong đánh đổi λ, chỉ để báo cáo.
- D7. Duyệt nguyên quy tắc chọn bài vẽ timeline.
- D8. T1 được chạy trước khi kết quả S2a trở về.

**Câu hỏi.** Trên Billboard test chưa từng được chấm, giải mã Viterbi calibrate trên train cho F +Billboard B13 đóng băng có cải thiện segmentation so với F argmax mà không mất khả năng nhận dạng hợp âm không? Mức lợi đó có lớn hơn mức mà một phép làm mượt theo thời gian đã khớp số lần đổi mang lại không?

**Anti-claim.** (1) "Lợi ích dev của Step 0 là tính chất của teacher" khi thật ra là may mắn do dev bị lộ. (2) "Cấu trúc HMM có ích" khi làm mượt khớp số lần đổi cũng làm được như vậy.

**Bằng chứng trước khi khóa.** [Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), chỉ trên dev: H1 − A0 = Tetrads +0.34, BF1@0.2 +8.52, Seg +2.49. Chưa annotation Billboard test nào từng được đọc ([Billboard admission](../baselines/BILLBOARD_ADMISSION_INSTRUCTION-VIE.md) §Source). Chưa có control làm mượt hay test giữ lại.

### Các arm (đều từ một F đóng băng; λ và σ Billboard chọn chỉ trên train)

| ID | Hệ thống | Tham số | Vai trò |
|---|---|---|---|
| A0 | F argmax | không | baseline, kiểm replay |
| S1 | Làm mượt Gaussian posterior F rồi argmax (cùng filter với arm c S2a: `gaussian_filter1d`, mode nearest, truncate 4) | σ: σ nhỏ nhất sao cho tổng số lần đổi trên train nằm trong ±1% tổng số lần đổi **reference** train (grid Step 0 + 12 bước chia đôi) | **control giải thích thay thế** |
| H1 | F + Viterbi, 170 trạng thái, off-diagonal đều, start đều, hòa thì giữ | λ Billboard = 3.0344 (đã ghi; tính lại phải khớp). GuitarSet/SWD: cùng quy tắc trên train riêng | **chính, có gate** |
| H3 | F + Viterbi với ma trận chuyển ước lượng từ train | — | bị loại (D2) |
| E13, B21B | chỉ số dev đã ghi của Step 0 | — | dòng tham chiếu dev; không bao giờ chạy trên test |

### Dữ liệu và split

| Corpus | Calibration | Báo cáo | Vai trò / mức lộ |
|---|---|---|---|
| Billboard | 367 `train_labeled` | dev 110 (đã lộ); **test 111 representative, một lần** | **chính, gate trên test** |
| GuitarSet | player 00–03 (240) | player 05 (60) | phụ, chỉ báo cáo; là tập chọn checkpoint của F. Player 04 `test` (60) được bảo vệ và **không chấm** (D4) |
| SWD | fold-0 train (38) | fold-0 validation (10) | phụ, chỉ báo cáo; là tập chọn của F. Manifest không có vai trò test |

### Metric (một evaluator cho mọi arm, code audit Step 0 / B13)

| Mục | Định nghĩa |
|---|---|
| Chính | Tetrads theo raw reference, weighted theo thời lượng (`mir_eval.chord.tetrads`), gộp theo corpus như Step 0. Giữ đuôi X; không bỏ bài nào trong 111 |
| Phụ | Root, MajMin, Triads, Sevenths. Boundary P/R/F1 ở 0.1/0.2/0.5 s: biên nội bộ, bỏ hai đầu, gộp các đoạn giữ giống nhau, ghép một-một, cộng dồn hit. Over/under/Seg (weighted theo thời lượng). Số lần đổi dự đoán và reference mỗi bài. Recall theo quality (hiếm < 1% Billboard train) |
| Bất định | Bootstrap cụm ghép cặp, 10.000 lần, seed 20261119, phân vị 2.5/97.5, tính lại tỉ lệ gộp mỗi lần. Đơn vị: representative Billboard, player × progression GuitarSet, composition SWD |

### Ngân sách, thứ tự, dừng

Chỉ CPU, trần 4 CPU-giờ. Thứ tự: (1) đóng băng hash config và code; (2) kiểm validity trên dev và train; (3) dựng cache Billboard test từ archive local, **chỉ đọc member test** trong `full.tar.xz` và ghi log mọi member đã đọc; (4) một lần chấm tất cả arm cùng đường cong λ; (5) receipt. DỪNG khi thiếu hoặc lệch nguồn, validity fail (chưa mở test), calibration không khớp (không mở rộng grid), hoặc vượt trần. Lỗi phát hiện sau khi chấm test cần run ID mới; giữ cả hai kết quả.

### Gate (Billboard test; điểm phần trăm; Δ = H1 − đối chứng)

| Kiểm tra | Quy tắc |
|---|---|
| V (trên dev, trước test) | A0 khớp frame ≥ 99.9% và Tetrads lệch ≤ 0.05 so với Step 0 49.80; H1 dev Tetrads lệch ≤ 0.05 so với 50.14; λ tính lại lệch ≤ một bước chia đôi so với 3.0344. Nếu không thì INVALID, dừng |
| G1 nhận dạng | ΔTet(H1 − A0) ≥ −0.5 |
| G2 segmentation | ΔBF1@0.2(H1 − A0) ≥ +3.0, cận dưới CI 95% ghép cặp > 0, và ΔSeg(H1 − A0) ≥ −1.0 |
| G3 so với làm mượt | ΔBF1@0.2(H1 − S1) và ΔTet(H1 − S1) |

### Kết cục

| Kết quả | Ý nghĩa cho báo cáo | Ý nghĩa cho S2a (đã khóa, không đổi) |
|---|---|---|
| KEEP-HMM: G1, G2 pass; G3 ΔBF1 ≥ +1.0 và ΔTet ≥ −0.5 | "F + HMM là teacher đã kiểm trên dữ liệu giữ lại; decoder của nó thắng làm mượt khớp số lần đổi" | Tiền đề của arm d được ủng hộ |
| KEEP-SMOOTH: G1, G2 pass; \|G3 ΔBF1\| < 1.0 và ΔTet ≥ −0.5 | Giữ F + HMM; claim thu hẹp thành "làm mượt theo thời gian khớp số lần đổi của F" | Đọc d − c như hiệu ứng operating point |
| SMOOTH-BETTER: G1, G2 pass; S1 hơn H1 ≥ 1.0 BF1 hoặc ≥ 0.5 Tet | Tạm giữ F + HMM; S1 thành ứng viên decoder teacher cho khóa luận | S2a không đổi; gắn cờ cho khóa luận |
| FAIL-SEG: G1 pass, G2 fail | Lợi ích segmentation trên dev không chuyển sang; kết quả âm | Tiền đề "segmentation tốt hơn" của d không được ủng hộ trên dữ liệu giữ lại |
| FAIL-REC: G1 fail | F + HMM làm mất nhận dạng trên dữ liệu giữ lại; mở lại lựa chọn teacher cho khóa luận | Cùng cờ |
| INVALID | Không diễn giải gì; test vẫn chưa đọc | — |

### Output báo cáo (đăng ký trước)

Bảng chính (arm × metric cho Billboard dev và test, sau đó GuitarSet/SWD ghi nhãn "selection-exposed dev"); đường cong λ (grid Step 0 theo số lần đổi trên train cùng điểm dev và test, đánh dấu λ_count, điểm test chỉ báo cáo); timeline cho (a) ID Billboard test đầu tiên theo thứ tự từ điển và (b) bài test ở trung vị ΔTet(H1 − A0) theo bài, hòa thì lấy ID nhỏ hơn.

### Sổ giả định

| ID | Lựa chọn | Ý nghĩa |
|---|---|---|
| A1 | Posterior làm emission, off-diagonal đều | A1 của Step 0. arXiv 2512.22621 §5.1 dùng ma trận β cố định |
| A2 | λ và σ từ train in-sample (F đã thấy các bài này) | Lệch về phía làm mượt quá ít; thận trọng cho G2 |
| A3 | S1 khớp số lần đổi với **reference** train; arm c S2a khớp với d trên bank hidden | Giá trị σ có thể khác; T1 không dùng lại 4.149 của S2a |
| A4 | Margin −0.5 / −1.0 / +3.0 / ±1.0 | Đặt trước mọi output test; +3.0 đòi khoảng một phần ba lợi ích BF1 trên dev |
| A5 | Chỉ representative Billboard | `splits/billboard-v1.csv` (131 dòng test → 111 representative) |
| A6 | Loại H3 | Korzeniowski & Widmer 2017: HMM bậc một học được chỉ hơn majority voting 0.6–0.8 WCSR. 2512.22621: ma trận cố định tốt gần bằng ma trận học được, CRF học được thì overfit. H3 sẽ thêm núm chỉnh |
| A7 | Chấm test của T1 là đánh giá teacher, không tiêu tốn lần chấm test student của S2a | PhatLavar xác nhận (D5) |

## 2. Implementation và kiểm tra local

Implement trong `4e78cb2` trên thư viện dùng chung đã refactor (`teachers.frame`, `decoding`, `evaluation.metrics`). Setup receipt: [setup-verification.json](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json).

- Code dùng chung đã sửa: `evaluation/metrics.py` (`score(names=...)`, mặc định không đổi), `verification/gates.py` (`unit_totals`), `tools/verify_structure.py` (`--smoke` bỏ qua notebook pin vào tag legacy), `tests/test_repository_layout.py`. Các file recipe dữ liệu bị pin hash không đổi.
- Tests: `unittest discover -s tests` chạy 199, 0 failure, 0 error (27 trong `tests.test_t01_frozen_teacher`). Kiểm cấu trúc tĩnh pass; `--smoke` bỏ qua cả 5 notebook pin tag legacy.
- Tương đương cache (`acr.experiments.t01.equivalence`) trên 477 bài Billboard train/dev: array, reference và byte NPZ bằng nhau giữa `holdout.build` và cache có sẵn. Không dùng ID test nào.
- Chạy validity-only trên toàn bộ train/dev, không mở test: V pass (A0 49.80084593914364, H1 50.142140345169175, λ 3.034423828125, khớp frame 1.0).
- Đường code test được chạy thử một lần với 5 ID dev đóng vai ID test (harness scratch).

**Quyết định của người sau implementation (11/12/2026).** PhatLavar chấp nhận cache B13 local theo tương đương nội dung (`--accept-content-equivalent-cache`, cùng ngữ nghĩa với Step 0). Main session chấp nhận hai lựa chọn implementation của implementer:

1. Biên được gate bằng `match_boundaries` tham lam của Step 0; số đếm `mir_eval.util.match_events` được ghi song song. Verifier thấy hai số đếm bằng nhau trên mọi bài ở 0.1/0.2/0.5 s.
2. Khi nhiều dòng kết cục cùng khớp, dòng khớp đầu tiên theo thứ tự bảng là kết luận và mọi dòng khớp đều được ghi. Lần chạy này chỉ có một dòng khớp.

Chạy đầy đủ (main session): `.venv/Scripts/python.exe -m acr.experiments.t01.run --accept-content-equivalent-cache`, 1294.9 s CPU, `dirty=false`, torch 2.15.0+cpu, numpy 2.5.5, mir_eval 0.8.2.

## 3. Kết quả đã verify (11/12/2026)

Nguồn: [result receipt](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json); số liệu từ [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv) và [summary.json](../../reports/teachers/t01-frozen-teacher-baseline/analysis/summary.json). Verifier chấm lại độc lập Billboard dev và test (`full.lab` gốc, forward F mới, decoder riêng, mir_eval, bootstrap riêng); chênh lệch tuyệt đối lớn nhất so với số báo cáo 1.4e-13 điểm.

**Toàn vẹn.** Config sha256 `10a5c1ce…` bằng `plan_sha256` của run; 17/17 nguồn có hash khớp `4e78cb2`; F bundle `829b8fae…` (CRC ok), `full.tar.xz` `718f870c…`, chordino `ad115a9a…`, split và summary Step 0 khớp pin; 12/12 artifact output và 113/113 artifact cache test khớp hash.

**Bảo vệ test.** Sổ ghi lúc 2026-12-11T16:03:26.175Z; NPZ test đầu tiên được ghi khoảng 1 s sau. Trước khi ghi sổ, run chỉ đọc tên header trong tar. V pass và được ghi trong sổ. Run đọc 111 member nhãn, đúng `full.lab` của các representative test. Không có tham số lấy từ test: λ và σ được tính lại độc lập chỉ từ train.

**Calibration (chỉ train).**

| Corpus | Bài train | Số lần đổi reference | λ_count | σ (frame) |
|---|---|---|---|---|
| Billboard | 367 | 33.645 | 3.034423828125 (33.981 lần đổi) | 4.30517578125 (33.980 lần đổi) |
| GuitarSet | 240 | 2.114 | 9.2490234375 | 10.1982421875 |
| SWD | 38 | 3.394 | 1.235107421875 | 2.8779296875 |

Giá trị Billboard được verifier tính lại độc lập; GuitarSet/SWD thì không.

### Billboard test, 111 representative, một lần (%)

| Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Đổi/bài |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 69.78 | 66.80 | 61.36 | 52.63 | **47.30** | 27.97 | 43.90 | 57.70 | 74.17 | 84.74 | 74.17 | 192.80 |
| S1 (σ 4.305) | 69.50 | 67.00 | 61.54 | 52.85 | **47.50** | 22.13 | 40.60 | 65.93 | 83.56 | 75.32 | 75.32 | 96.78 |
| H1 (λ 3.034) | 70.16 | 67.43 | 61.94 | 53.10 | **47.73** | 30.86 | 51.29 | 69.72 | 84.55 | 76.97 | 76.97 | 96.64 |

Số lần đổi reference mỗi bài: 107.62.

### Gate (Billboard test)

| Kiểm tra | Giá trị | Quy tắc | Kết quả |
|---|---|---|---|
| V (dev) | A0 49.80, H1 50.14, λ 3.0344, khớp frame 1.0 | xem §1 | PASS |
| G1 ΔTet(H1 − A0) | +0.42 | ≥ −0.5 | PASS |
| G2 ΔBF1@0.2(H1 − A0) | +7.39 | ≥ +3.0 | PASS |
| G2 CI 95% ghép cặp | [5.82, 8.96] | cận dưới > 0 | PASS |
| G2 ΔSeg(H1 − A0) | +2.81 | ≥ −1.0 | PASS |
| G3 ΔBF1@0.2(H1 − S1) | +10.69 | KEEP-HMM cần ≥ +1.0 | PASS |
| G3 ΔTet(H1 − S1) | +0.23 | KEEP-HMM cần ≥ −0.5 | PASS |

**Kết luận: KEEP-HMM**, dòng duy nhất khớp; verifier tái lập được, và CI của G2 tái lập chính xác.

Ghi chú Seg: Seg trong gate là min(over, under) gộp, theo config đã khóa. Seg `mir_eval` tính theo từng bài, weighted theo thời lượng, cho ΔSeg(H1 − A0) = +1.40, cũng pass G2 (≥ −1.0). Ghi cả hai.

Các khoảng 95% ghép cặp khác trên test lấy từ summary.json (receipt chỉ trích khoảng G2 và ΔTet(H1 − A0) trong claim): H1 − A0 Tetrads [+0.15, +0.71], Seg [−0.44, +6.21]; H1 − S1 Tetrads [+0.02, +0.45], BF1@0.2 [+9.32, +12.18].

### Billboard dev, 110 recording (đã lộ; tái lập Step 0) (%)

| Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Đổi/bài |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 70.67 | 69.86 | 63.26 | 55.65 | **49.80** | 27.93 | 43.60 | 58.08 | 76.03 | 84.66 | 76.03 | 176.09 |
| S1 | 70.26 | 69.90 | 63.29 | 55.63 | **49.78** | 22.33 | 40.49 | 67.36 | 84.21 | 76.31 | 76.31 | 93.65 |
| H1 | 71.04 | 70.43 | 63.78 | 56.03 | **50.14** | 31.42 | 52.12 | 71.54 | 85.21 | 78.52 | 78.52 | 93.52 |
| E13 (Step 0, đã ghi) | 37.52 | 34.03 | 30.81 | — | **25.13** | 2.23 | 4.66 | 10.39 | 94.67 | 24.52 | 24.52 | 13.18 |
| B21B (Step 0, đã ghi) | 68.30 | 65.53 | 59.34 | — | **48.25** | 23.85 | 39.67 | 57.47 | 70.15 | 83.95 | 70.15 | 174.65 |

Số lần đổi reference mỗi bài: 101.11. A0 và H1 tái lập Step 0 (Tetrads 49.80 / 50.14, BF1@0.2 43.60 / 52.12).

### GuitarSet và SWD (selection-exposed dev; chỉ báo cáo; CHƯA verify độc lập) (%)

Các split này là tập chọn checkpoint của F. Không rút ra claim generalization nào từ chúng.

| Split | Arm | Root | MajMin | Triads | Sevenths | **Tetrads** | BF1 0.1 | BF1 0.2 | BF1 0.5 | Over | Under | Seg | Đổi/bài |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GuitarSet player 05 (60) | A0 | 45.71 | 48.28 | 30.96 | 43.77 | **24.96** | 18.73 | 29.00 | 38.86 | 61.54 | 89.20 | 61.54 | 36.08 |
| | S1 | 44.65 | 49.22 | 31.57 | 45.61 | **26.01** | 12.30 | 24.12 | 45.85 | 83.56 | 68.83 | 68.83 | 9.60 |
| | H1 | 45.74 | 50.10 | 32.14 | 46.43 | **26.48** | 22.01 | 37.86 | 55.99 | 85.19 | 71.38 | 71.38 | 9.33 |
| SWD fold-0 validation (10) | A0 | 69.85 | 67.45 | 60.57 | 54.74 | **49.16** | 24.09 | 37.58 | 50.88 | 71.54 | 82.28 | 71.54 | 134.80 |
| | S1 | 69.53 | 67.61 | 60.72 | 55.12 | **49.50** | 20.10 | 34.93 | 56.00 | 78.95 | 76.76 | 76.76 | 83.00 |
| | H1 | 70.06 | 68.08 | 61.14 | 55.45 | **49.80** | 27.08 | 42.34 | 59.20 | 78.73 | 78.45 | 78.45 | 82.30 |

Số lần đổi reference mỗi bài: GuitarSet 11.27, SWD 80.20. Replay khớp frame 1.0 trên cả hai.

### Diễn giải được protocol cho phép

S1 và H1 được khớp số lần đổi trên Billboard train và trên test có số lần đổi gần như bằng nhau (96.78 so với 96.64 mỗi bài). Ở ±0.1 s và ±0.2 s, làm mượt Gaussian khớp số lần đổi **làm giảm** boundary F1 xuống dưới F argmax thô (BF1@0.2: 40.60 so với 43.90), trong khi F + HMM **làm tăng** nó (51.29). Ở ±0.5 s S1 cao hơn A0 (65.93 so với 57.70) nhưng vẫn thấp hơn H1 (69.72). Vì vậy lợi ích segmentation của H1 nằm ở vị trí đặt biên, không chỉ ở việc đổi hợp âm ít hơn. Thứ tự này cũng đúng trên Billboard dev.

### Claim

- **Được phép (receipt):** "Trên Billboard test giữ lại (111 representative, một lần), F + HMM calibrate trên train: KEEP-HMM; ΔBF1@0.2(H1 − A0) = +7.39 [bootstrap cụm ghép cặp 95% 5.82, 8.96]; ΔTet(H1 − A0) = +0.42 [0.15, 0.71]; ΔBF1@0.2(H1 − S1) = +10.69; ΔTet(H1 − S1) = +0.23."
- Hệ quả ghi trong bảng kết cục đã khóa: tiền đề của arm d S2a được ủng hộ. Không thiết lập nào của S2a thay đổi.
- **Không được phép:** significance vượt quá CI; generalization trên GuitarSet/SWD (selection-exposed dev); xếp hạng so với hệ thống đã công bố; "λ tối ưu" lấy từ đường cong test; E trên test; mọi claim vượt quá một F đóng băng và một seed.

### Mốc tài liệu (chỉ làm bối cảnh, không so sánh tiêu đề)

Các nguồn này khác T1 về corpus, split, từ vựng hợp âm và metric. Chúng là bối cảnh, không phải phép so sánh.

- arXiv 2512.22621 §5.1/§5.7 (corpus pop 1.213 bài có Billboard, chia 60/20/20): HMM dùng xác suất tự chuyển cố định (β), giữ nguyên accuracy/root/third/seventh và giảm số transition mỗi bài từ 167 xuống 102. Không khớp số lần đổi; việc khớp số lần đổi là adaptation của dự án này.
- Phan et al., arXiv 2602.19778 (tập trộn 600 bài có Billboard, test 120 bài): teacher BTC trọng số gốc Tetrads 64.25, Seg 80.43, không dùng HMM. Chưa rõ mức trùng giữa bài test của họ và dữ liệu train của BTC.
- Korzeniowski & Widmer, arXiv 1702.00178 (Billboard ID ≥ 1000, 171 bài test, WCSR majmin 25 lớp): ConvNet 77.6 không làm mượt, 78.1 với majority voting, 78.9 với HMM.
- Ghi chú trong repo [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md): BTC không train trên Billboard (Tetrads 65.5 trên 471 bài).

Protocol designer chỉ đọc một phần các nguồn này (xem sổ trong handoff); tài liệu này không đọc lại.

### Hình và timeline

- Đường cong đánh đổi λ: [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv) (grid Step 0 cùng λ_count; số lần đổi train, Tetrads/BF1@0.2/Over/Under/số lần đổi trên dev và test). Điểm test chỉ báo cáo (D6); không chọn λ nào từ chúng.
- Timeline đăng ký trước (`.lab` của reference, A0, S1, H1): ID test đầu tiên [0010](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/0010/reference.lab), bài trung vị ΔTet [1182](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/1182/reference.lab) (ΔTet theo bài +0.17). Verifier xác nhận cả hai ID.

### Chưa verify

- Số liệu dev GuitarSet và SWD cùng λ/σ của chúng (không tính lại độc lập; dòng chỉ báo cáo).
- Các điểm dev/test của đường cong λ và recall theo quality (không tính lại độc lập).
- Forward F dùng lớp model và loader của repo (đã kiểm pin state); không có implementation BTC độc lập.
- Việc chấp nhận cache B13 Billboard/GuitarSet/SWD theo tương đương nội dung chưa được audit lại (quyết định của người).
- Không có bằng chứng ở mức tiến trình rằng nhãn test chưa bị đọc trong một lần chạy trước không được ghi lại; bằng chứng là sổ, timestamp file và đường code.
- File handoff protocol không được track; trạng thái khóa dựa vào hash nội dung và config đã commit.
- Không có GPU replay; không có tập test nào ngoài Billboard test (GuitarSet player 04 không chấm theo D4).
- Chạy lại golden byte của Step 0 sau thay đổi `metrics.score(names=...)` (setup receipt).
