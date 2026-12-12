# S2a — Pseudo-label có cấu trúc đoạn trên Billboard train_hidden

**Trạng thái 13/12/2026: dev PARTIAL (đã verify) + test CONFIRMED (đã verify).** Billboard dev đã lộ (110), 3 seed: PARTIAL ([mục 6](#6-kết-quả-trả-về)). Billboard `test` held-out (111), một lần, 3 seed: CONFIRMED với contrast chính b − a, +1.63 Tetrads, 3/3 seed ([mục 7](#7-billboard-test-một-lần-13122026)). Pseudo-label có ích; claim cấu trúc đoạn bị bác bỏ trên cả dev và test. Trạng thái ngày 12/12/2026: đã verify, PARTIAL trên dev; test chưa chấm. Trạng thái ngày 11/12/2026: đã implement, đã kiểm tra local, chờ chạy Kaggle.

[English](S2A_INSTRUCTION.md). Run `s2a-segment-structured-pseudo-labels-v1`. Config [s2a-pseudo-labels.json](../../configs/student/s2a-pseudo-labels.json). Notebook [s02a_pseudo_labels.ipynb](../../notebooks/student/s02a_pseudo_labels.ipynb). Receipt [setup-verification.json](../../reports/student/s2a-pseudo-labels/setup-verification.json). Commit implement `e6a16d3`; đổi người khóa thành PhatLavar và sinh lại pin của bank trong `70622bd` (base revision trong receipt hiện tại: `9b62336`).

Loại: **adaptation, không phải reproduction.** Pseudo-label hard ở stage 1 của Phan et al. (arXiv 2602.19778) được chuyển sang train joint một stage với target có cấu trúc HMM (F + Viterbi). Thuật ngữ trong báo cáo: **segment-structured pseudo-labeling / self-training**, không gọi là two-teacher KD. Teacher là B13 F frozen cộng HMM decoding (một teacher cộng decode có cấu trúc).

Bằng chứng trước: S1 KD trên cùng bài đã có nhãn không có gain ([S1](S1_INSTRUCTION-VIE.md)). Step 0 bỏ vai trò boundary của E và đặt F + HMM làm segmenter bắt buộc ([Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md)). Billboard `train_hidden` (146 bài đại diện) được giữ cho pseudo-labeling từ P0; F chưa từng train trên tập này.

## 1. Protocol đã khóa (khóa bởi PhatLavar ngày 2026-12-11)

**Câu hỏi.** Khi student nhỏ học pseudo-label từ F frozen trên bài chưa từng thấy, nhãn được làm nhất quán theo đoạn bằng F + HMM (Step 0 H1, λ = 3.0344) có giúp hơn nhãn F argmax hoặc nhãn F làm mượt Gaussian có cùng tỉ lệ đổi hợp âm không? Gain có vượt student chỉ học nhãn người rồi decode bằng HMM không?

**Anti-claim cần loại trừ.** "Pseudo-label nhất quán theo đoạn có ích." Gain có thể chỉ đến từ (i) thêm feature in-domain hay self-training, (ii) giảm tỉ lệ đổi hợp âm nói chung, hoặc (iii) làm mượt output mà HMM lúc inference đã cho.

### Các arm

Luồng nhãn người giống hệt ở mọi arm: student S1, draw G/S/B 25/25/50 như S1, batch 16, CE full chord của người. Arm b–d thêm luồng pseudo: 8 window 108 frame không chồng lấn mỗi update, RNG riêng (seed + 1). Window giống nhau giữa b–d; chỉ nhãn khác. Loss L = (1−α)L_h + αL_p với α = 0.3, CE hard 170 class trên luồng pseudo, không lọc confidence, X pseudo bị bỏ qua, N giữ lại.

| ID | Pseudo-label | Vai trò |
|---|---|---|
| a | không | đối chứng chỉ nhãn người; lặp lại mới arm human của S1 (không dùng lại) |
| b | F argmax từng frame trên `train_hidden` | adapt từ Phan et al. |
| c | Posterior F làm mượt Gaussian (σ theo frame) rồi argmax | đối chứng làm mượt; σ chọn không dùng nhãn sao cho tổng số lần đổi trên `train_hidden` trong ±1% của d |
| d | F + Viterbi, λ = 3.0344 (Step 0 H1, calibrate trên train) | **treatment** |
| a+HMM, d+HMM | Viterbi trên posterior của student đã chọn; λ mỗi student calibrate trên Billboard train theo quy tắc Step 0 | loại trừ giải thích bằng làm mượt lúc inference (CPU, không train) |

Arm e (nhãn kiểu d trên bài `train_labeled`) **đã bị bỏ** khi khóa.

### Dữ liệu, metric, ngân sách, selection

| Mục | Giá trị |
|---|---|
| Pool không nhãn | 146 bài `train_hidden` (`splits/billboard-v1.csv`). Chỉ đọc feature: không bao giờ mở `full.tar.xz` cho hidden hay test. Cắt theo độ dài feature, không theo annotation (A6) |
| Sinh pseudo-label | CPU, local, B13 F frozen (pin S1). Một bank nhãn b/c/d, có hash từng record |
| Dev | GuitarSet 60, SWD 10, Billboard 110 (đã lộ nhiều lần) |
| Held-out | Billboard `test` 111, chấm **đúng một lần**, chỉ sau PASS hoặc PARTIAL trên dev |
| Chính | Tetrads Billboard theo raw reference, weighted theo thời lượng, student argmax |
| Phụ | Root/MajMin/Triads; BF1 ±0.2 s (và ±0.1/0.5); over/under-segmentation và Seg; số lần đổi mỗi bài; recall theo quality; Tetrads G/S; tỉ lệ đổi của pseudo-label và độ trùng b/c/d |
| Seed | 20261119, 20261120, 20261121. Một seed chỉ là screen |
| Ngân sách | 2.000 update mỗi run; 12 run (a–d × 3 seed). Ước tính ~22 phút/run pseudo trên T4, cap 45 phút/run, ≤ 6 GPU-giờ, không tự kéo dài |
| Selection | Như S1: maximum strict sớm nhất của Tetrads Billboard dev, kiểm mỗi 100 update. Báo cả output cuối |
| Bất định | Bootstrap theo recording, ghép cặp, 10.000 lần, không dùng làm gate |

### Gate (điểm phần trăm, cố định trước mọi output S2)

Mọi Δ là trung bình hiệu ghép cặp theo seed của Tetrads Billboard dev.

| Kiểm tra | Quy tắc |
|---|---|
| Validity | F replay CPU trên dev khớp Step 0 A0 (Tetrads lệch ≤ 0.05 điểm). Không có nhãn hidden, dev hay test trong target. a(seed 20261119) trong ±0.5 của S1 human 46.606; nếu ngoài khoảng thì **chỉ gắn cờ** |
| PASS (claim về đoạn) | Δ(d−a) ≥ +0.5, Δ(d−b) ≥ +0.3, Δ(d−c) ≥ +0.3 và Tet(d) ≥ Tet(a+HMM) + 0.3, mỗi điều kiện đúng ở ≥ 2/3 seed. Guard: BF1 của d ≥ BF1 của a − 1.0; G/S giảm ≤ 1.0 so với a |
| PARTIAL (pseudo-label có ích, phân đoạn thì không) | max(b, c) − a ≥ +0.5 nhưng d trượt một điều kiện d so với b/c |
| FAIL | Không arm pseudo nào đạt +0.5 so với a |
| Test (một lần) | Chỉ khi PASS hoặc PARTIAL: chấm a, b, c, d (mọi seed) trên `test`. Xác nhận nếu dấu của contrast đạt giữ nguyên và Δ ≥ +0.3 |

### Kết cục

| Kết quả | Tiếp theo |
|---|---|
| PASS và test xác nhận | Đề xuất S2b (mở rộng bằng audio CC, cùng arm) và target soft hoặc forward-backward |
| PARTIAL | Bác bỏ claim phân đoạn ở quy mô này; giữ pseudo-labeling như gain chung. PhatLavar quyết định S2b |
| FAIL | Giữ kết quả. Không sweep α, λ hay σ. Pool chỉ khoảng 0.7% quy mô của Phan et al., nên fail không đóng câu hỏi quy mô; S2b chỉ khi có quyết định mới của người |

### Sổ giả định

| ID | Lựa chọn | Nguồn / ý nghĩa |
|---|---|---|
| A1 | Pseudo-label hard 170 class ở b–d | Đường Viterbi là hard; Phan stage 1 dùng argmax hard. Nhãn soft hoãn lại |
| A2 | Không chọn theo confidence | Phan stage 1 giữ 100% frame; quy tắc selective-KD (0.1/0.9) của Phan là trọng số KD stage 2, không dùng |
| A3 | Train joint, α = 0.3 | Giá trị Eq. 3 của Phan, mượn cho vai trò khác (adaptation). Phan train hai stage |
| A4 | λ = 3.0344 cố định | Calibrate trên train ở Step 0; không tune trên dev |
| A5 | σ của c khớp số lần đổi của d trên dữ liệu không nhãn | Không dùng nhãn; tách Viterbi khỏi làm mượt ở cùng tỉ lệ đổi |
| A6 | Feature hidden cắt theo độ dài feature | Bài có nhãn cắt theo annotation nên hình học hơi khác; im lặng cuối bài có thể vào như N |
| A7 | 2.000 update, student và scaler của S1 | So sánh được với S1. S1 chọn đúng cap, nên chưa chứng minh hội tụ |
| A8 | Ngưỡng +0.5 / +0.3 | Chọn trước; nhỏ hơn +1.0 của S1 vì 3 seed và pool nhỏ. Không suy từ output S2 nào |

### Quyết định khi khóa (PhatLavar, 2026-12-11)

PhatLavar cho phép thiết kế S2 và khóa protocol với cả tám quyết định được đề xuất:

1. Chạy S2a trên Billboard `train_hidden` trước. S2b (audio CC) **chưa được phép**, cần duyệt download riêng.
2. Ba seed (20261119/20/21).
3. Bỏ arm e. Các arm: a, b, c, d cùng đối chứng HMM lúc inference a+HMM và d+HMM.
4. Giữ α = 0.3 và 8 window pseudo mỗi update.
5. Khớp c với d theo số lần đổi dự đoán, không dùng nhãn.
6. Giữ ngưỡng 0.5 / 0.3, quy tắc 2/3 seed và điều kiện a+HMM như đã viết.
7. Billboard `test` chỉ được chấm đúng một lần, chỉ sau PASS hoặc PARTIAL.
8. Câu hỏi giấy phép NC cho S2b hoãn lại (S2b chưa được phép).

Làm rõ khi khóa: teacher là F + HMM decoding (một teacher cộng decode có cấu trúc), train joint một stage, nhãn Viterbi hard, không lọc confidence. Lọc theo vùng, train hai stage và soft KD trung bình theo đoạn hoãn sang vòng sau.

## 2. Implementation

Mới: `src/acr/data/pseudo.py` (đọc feature hidden, không đọc nhãn), `src/acr/training/pseudo.py`, `src/acr/experiments/pseudo_targets.py` (sinh và đóng gói bank), `src/acr/experiments/s2a.py` (ma trận run, đối chứng HMM, so sánh, export), `tests/test_pseudo_labels.py`, notebook và setup receipt. Sửa thêm, không đổi mặc định: `src/acr/evaluation/btc.py` (hook `decode=`) và `src/acr/evaluation/student.py` (truyền decode; BF1 ở 0.1/0.2/0.5 s).

### Diễn giải và ghi chú của implementer (không đổi protocol)

1. RNG pseudo `seed + 1` trùng seed với generator luồng SWD của S1, nên các draw có tương quan; chúng giống hệt nhau giữa b–d.
2. Lưới σ, filter mode (`nearest`) và truncation (4.0) là chi tiết implementation, cố định trước khi sinh pseudo-label nào; đã ghi trong config.
3. Kết cục gate mà protocol không bao phủ trả về UNCLASSIFIED và được báo cho PhatLavar, không kèm verdict. Guard dùng hiệu trung bình.
4. Smoke dùng σ/λ gần nhất khi không đạt dải ±1% (bank smoke: 3 bài bị cắt, `skipped_band`).

## 3. Bằng chứng local (setup receipt)

| Kiểm tra | Kết quả |
|---|---|
| Chặn nhãn hidden | Reader chỉ mở `billboard-2.0-chordino.tar.xz`. Unit test dùng audit hook chứng minh `full.tar.xz` không bao giờ được mở; cả hai lần sinh thật được audit với `full_tar_xz_opened: false` |
| Bank pseudo (full) | 146 record, 9.00 giờ, 348.902 frame; CPU 784.2 s (lần sinh lại ngày 11/12/2026; lần sinh đầu 465.5 s); metadata sha256 `221b4a51bec05aeede4e21daa84601aa8cb4886573b535de53b29011fe68a6ad` (smoke `9c1e59999a06337cf788a427cab2bb000cb523654b82dede73ee08d7528f0e8f`) |
| Validity F replay | 110 bài Billboard dev, Tetrads 49.80085 so với Step 0 A0 49.80085, lệch 0.0 điểm: đạt |
| Calibrate σ | khớp: σ = 4.149 frame; c 14.568 lần đổi so với target d 14.424 |
| Pseudo-label gộp | số lần đổi b/c/d 28.209 / 14.568 / 14.424; độ trùng b–c 0.897, b–d 0.929, c–d 0.941 |
| Test (implementer) | Lần implement đầu: 102 chạy, 0 failure, 0 error; 23 test S2a mới; Black không đổi 7 file. Lần sinh lại: `tests.test_pseudo_labels` 23/23 OK; lệnh 102 test có 1 error, là kiểm tra link tài liệu `tests.test_repository_layout`, do lần chạy lại Step 0 song song (output analysis của nó đang bị xóa trong working tree lúc đó) |
| Test (main session chạy lại) | 41 test S2a/Step 0 và 24 test student S1 hiện có đều pass |
| Smoke notebook (CPU) | 30 stage hoàn tất (3 seed × 4 arm profile + train, cộng 6 HMM); verdict `SMOKE_ONLY`. Điểm smoke không mang ý nghĩa chất lượng. Chạy lại từ ZIP sinh lại: 375 s, các dòng giống hệt smoke trước |
| ZIP input Kaggle | `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip`, 27.135.666 byte, sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2` (sinh lại 11/12/2026; ZIP đầu tiên, 27.135.663 byte, `fee7abc8…2045`, đã được main session xác nhận độc lập và nay bị thay thế) |

`"committed": false` trong receipt phản ánh trạng thái lúc viết; các file đã được commit sau đó trong `e6a16d3` và, sau khi sinh lại, trong `70622bd`.

**Đổi người khóa (11/12/2026).** Theo yêu cầu của PhatLavar, `locked.by` trong config đổi từ "human" thành "PhatLavar"; nội dung protocol không đổi. Vì identity của bank pin hash của config, bank, ZIP Kaggle, pin metadata trong notebook và receipt được sinh lại bằng code không đổi (khối `regeneration` trong receipt). Cũ → mới: plan LF `f2361fc9…ee42` → `254fed56…9892`; notebook LF `4a52e80e…1e48` → `607b78e9…57db`; metadata bank full `fb9b240d…aea1` → `221b4a51…a6ad`; metadata bank smoke `4fc26386…3482` → `9c1e5999…0e8f`; ZIP Kaggle `fee7abc8…2045` → `4f99a20e…81a2`. Cả 146 file `.npz` full và 3 file smoke giống hệt từng byte; σ, record và F replay (49.80085, lệch 0.0) không đổi; `full.tar.xz` không bị mở. Bằng chứng cũ giữ ở `runs/s2a-pseudo-labels-v1/superseded-human-attribution/` (không đưa vào Git).

## 4. Các bước Kaggle cho PhatLavar (checkpoint H3)

1. Kiểm tra `main` trên GitHub có `70622bd` (đã push; HEAD `bcf1504`). Notebook lấy code từ GitHub, và identity của bank cần hash LF giống hệt.
2. Upload `runs/s2a-pseudo-labels-v1/kaggle-input/s2a-pseudo-bank-v1.zip` (sha256 `4f99a20e8559098cf7713edaffc70ac0b006abfac3e6163f7d9c99ece93281a2`, 27.135.666 byte; không dùng ZIP cũ `fee7abc8…2045` đã bị thay thế) làm Kaggle Dataset và gắn làm Input. Dạng ZIP và dạng Kaggle tự giải nén đều được nhận và kiểm theo pin metadata.
3. Mở `notebooks/student/s02a_pseudo_labels.ipynb` trên Kaggle, bật **GPU và Internet**. Chạy cell theo thứ tự: setup, chuẩn bị route NNLS, smoke, rồi ma trận full (12 run train, mỗi run 2.000 update, cap 45 phút/stage, không tự kéo dài; sau đó a+HMM và d+HMM).
4. Tải `s2a-pseudo-labels-results.zip` và `s2a-pseudo-labels-results-checkpoints.zip` về `runs/imports/` local.
5. Báo lại. Kết quả chỉ được diễn giải sau lượt verify theo gate đã khóa.

## 5. Chưa kiểm chứng

- Train CUDA full 2.000 update, thời gian GPU (ước ~22 phút/run) và cap 45 phút.
- Phía Kaggle: git clone/pip/apt/download và upload/giải nén Input.
- Tạo ZIP bằng `export()` (cần ma trận full).
- Calibrate λ của student đạt dải ±1% trên Billboard train full (smoke dùng penalty gần nhất).
- Chấm Billboard `test`: hoãn, chưa implement; phụ thuộc PASS hoặc PARTIAL trên dev.
- Chưa viết verifier kết quả S2 (tương tự `tools/verify_student.py`).
- Tài liệu: chưa chạy skill `novelty-check`, `ablation-planner` và `research-lit`; không chứng nhận novelty.

Cập nhật 12/12/2026: lượt chạy Kaggle đã trả về và được verify (mục 6). Train CUDA full, ZIP `export()` và dải λ của student trên Billboard train full (cả 6 student `matched`) nay đã được các receipt ở mục 6 bao phủ; verifier kết quả S2a nay đã có (`acr.experiments.s2a.verify`, `5887ca5`). Replay GPU vẫn chưa kiểm chứng. Chấm Billboard `test` vẫn chưa implement. Mục tài liệu không đổi.

## 6. Kết quả trả về

**Trạng thái 12/12/2026: đã nhận và đã verify. Verdict theo gate đã khóa: PARTIAL** trên Billboard dev đã lộ (110 bài), 3 seed. Đây là kết quả development, không phải kết quả test. Protocol đã khóa ở mục 1 không đổi.

Receipt (cả hai đều ra PARTIAL và khớp nhau ở mọi kiểm tra):

- [result-verification.json](../../reports/student/s2a-pseudo-labels/result-verification.json): verifier S2a `acr.experiments.s2a.verify` (implement trong `5887ca5`, LF sha256 của verifier `29ac4720…a17c`) chạy trên các ZIP thật; status `passed`; commit trong `e2c34cb`.
- [independent-verification.json](../../reports/student/s2a-pseudo-labels/independent-verification.json): result-verifier độc lập, không đọc receipt thứ nhất, code verifier hay handoff của implementer trước khi viết; status `verified`; commit trong `4e9413d`. Chỉ receipt này sinh lại toàn bộ 146 chuỗi pseudo-label b/c/d từ F frozen (348.902 frame, 0 lệch; σ calibrate lại ra 4.1489) và chạy lại toàn bộ calibrate λ của student trên 367 bài Billboard train (cùng 6 giá trị λ).

ZIP trả về (local `runs/imports/`, không đưa vào Git):

| File | sha256 | Byte |
|---|---|---|
| `s2a-pseudo-labels-results.zip` | `178d8258b8f07a0d34c7db6a8de941a53e9be3b9d28649ffdd613550b85d5a85` | 156.879.408 |
| `s2a-pseudo-labels-results-checkpoints.zip` | `fa58b36b3b23a617244bdd77125b7f318e80126c95a414ce9940d96dc306389e` | 17.918.679 |

Toàn vẹn và identity: 10.938/10.938 mục manifest khớp; không thiếu, không thừa; 12 checkpoint `best.pt` khớp record. 30 stage hoàn tất, không phải smoke (12 profile, 12 train, 6 HMM; Tesla T4). Revision `3208916` (tag `exp/s2a-pseudo-labels-v1`), 99 file nguồn khớp tag; config LF `254fed56…9892`; metadata bank `221b4a51…a6ad`. Mỗi seed: cùng khởi tạo và cùng luồng human giữa a–d, cùng cửa sổ pseudo giữa b–d; luật selection đúng ở cả 12 run. F replay trên dev 49.80085, lệch 0.0 (validity đạt). Chấm lại trên CPU 42 endpoint (12 checkpoint trên Billboard 110, GuitarSet 60, SWD 10, cộng a+HMM và d+HMM mỗi seed): lệch tuyệt đối tối đa 1.4e-14 điểm. Bảo vệ test: không có bài test trong archive hay cache local đã dùng; test không được chấm. Byte NPZ feature giữa Kaggle và local khác nhau (cùng recipe); chấm lại khớp cho thấy không ảnh hưởng số liệu.

### Billboard dev, checkpoint được chọn (chấm lại, điểm phần trăm)

Tetrads theo seed:

| Seed | a | b | c | d | a+HMM | d+HMM |
|---|---|---|---|---|---|---|
| 20261119 | 46.60 | 48.57 | 48.15 | 48.35 | 46.84 | 48.61 |
| 20261120 | 46.57 | 48.75 | 48.31 | 48.55 | 46.88 | 49.01 |
| 20261121 | 45.90 | 47.87 | 47.35 | 47.64 | 46.01 | 47.88 |

Trung bình 3 seed (tính từ endpoint chấm lại theo seed trong `result-verification.json`; BF1 = boundary F1 ±0.2 s):

| Arm | Root | MajMin | Triads | Tetrads | BF1 |
|---|---|---|---|---|---|
| a | 66.40 | 63.81 | 57.78 | 46.36 | 38.92 |
| b | 69.20 | 67.24 | 60.89 | 48.40 | 41.54 |
| c | 68.34 | 66.46 | 60.18 | 47.93 | 41.16 |
| d | 68.78 | 66.87 | 60.56 | 48.18 | 41.39 |
| a+HMM | 66.53 | 64.14 | 58.08 | 46.58 | 47.62 |
| d+HMM | 69.01 | 67.36 | 61.00 | 48.50 | 50.36 |

d+HMM là dòng đối chứng để báo cáo; không thuộc điều kiện gate nào.

### Gate (áp dụng cơ học luật đã khóa)

| Contrast | Δ trung bình | Ngưỡng | Số seed đạt | Kết quả |
|---|---|---|---|---|
| d − a | +1.82 | 0.5 | 3/3 | đạt |
| d − (a+HMM) | +1.60 | 0.3 | 3/3 | đạt |
| d − b | −0.22 | 0.3 | 0/3 | không đạt |
| d − c | +0.25 | 0.3 | 0/3 | không đạt |
| b − a | +2.04 | 0.5 | 3/3 | ≥ 0.5 |
| c − a | +1.58 | 0.5 | 3/3 | ≥ 0.5 |

Guard (đều đạt): BF1 d − a trung bình +2.46 (ngưỡng ≥ −1.0); mức giảm Tetrads GuitarSet của d so với a −0.11; mức giảm SWD −0.76 (ngưỡng ≤ 1.0). Cờ validity: a(20261119) 46.601 so với S1 human 46.606, lệch 0.005, **không bật**.

Các điều kiện PASS không đạt hết (d − b và d − c không đạt ở mọi seed). max(b, c) − a ≥ +0.5 và d không đạt một điều kiện d-so-với-b/c, nên verdict là **PARTIAL**.

### Dòng transfer (GuitarSet 60, SWD 10 dev; đã lộ qua selection, chỉ là đầu vào guard)

| Arm | Tetrads GuitarSet theo seed | TB | Tetrads SWD theo seed | TB |
|---|---|---|---|---|
| a | 23.18 / 23.90 / 23.35 | 23.48 | 43.41 / 43.01 / 41.53 | 42.65 |
| b | 23.22 / 24.02 / 23.39 | 23.54 | 43.07 / 44.17 / 43.19 | 43.48 |
| c | 23.22 / 24.06 / 23.51 | 23.60 | 42.92 / 43.83 / 42.79 | 43.18 |
| d | 23.17 / 24.07 / 23.50 | 23.58 | 43.05 / 44.05 / 43.14 | 43.41 |

### λ HMM của student (calibrate trên Billboard train theo luật Step 0; target số lần đổi trên train 33.645)

| Seed | a | d |
|---|---|---|
| 20261119 | 1.993408203125 | 2.9755859375 |
| 20261120 | 2.113037109375 | 3.000732421875 |
| 20261121 | 2.21240234375 | 2.9755859375 |

### Kết luận được phép

- **Được phép:** pseudo-label từ F frozen cải thiện student trên Billboard dev đã lộ khoảng 1.6–2.0 điểm Tetrads, ổn định qua 3 seed (b − a +2.04, d − a +1.82, c − a +1.58, mỗi cái 3/3 seed). Gain d − a không giải thích được bằng làm mượt HMM lúc inference cho a (d − (a+HMM) +1.60, 3/3).
- **Không được phép:** nói cấu trúc Viterbi/đoạn của pseudo-label gây ra gain. Nhãn argmax hard (b) tốt hơn nhẹ so với nhãn Viterbi (d) ở cả 3 seed, và d hơn bản làm mượt cùng số lần đổi (c) dưới +0.3 ở mọi seed. Không có kết luận ngoài dev đã lộ. Số của d+HMM không phải kết quả gate.
- Kết cục đã khóa cho PARTIAL: bác bỏ claim phân đoạn ở quy mô này; giữ pseudo-labeling như một gain chung; PhatLavar quyết định về S2b.

### Billboard test

Theo luật đã khóa (mục 1, Gate, "Test (once)"), PARTIAL cho phép chấm Billboard `test` (111) đúng một lần: a, b, c, d, mọi seed. Bước này phải được thiết kế và khóa riêng; **chưa được thiết kế và chưa chạy**. Cả hai verifier đều không mở hay chấm test.

Cập nhật trạng thái (13/12/2026): bước chấm test một lần đã được thiết kế, PhatLavar khóa, chạy và verify với run `s2a-billboard-test-once-v1`; xem [mục 7](#7-billboard-test-một-lần-13122026). Đoạn trên được giữ nguyên như đã viết ngày 12/12/2026.

Code trên `main` so với tag của run: theo [registry thí nghiệm](../EXPERIMENTS.md), notebook S2a chạy ở tag `exp/s2a-pseudo-labels-v1`, nơi S2a còn là một module duy nhất, và bank cùng kết quả sinh ra ở đó chỉ validate được tại tag đó. Bước chấm test phải tính đến điểm này.

### Chưa kiểm chứng (theo hai receipt)

`result-verification.json`:

- Không train lại; selection chỉ được replay từ history đã ghi.
- Tái lập CUDA từng bit (chấm lại trên CPU trong dung sai 0.05 điểm).
- Byte NPZ feature giống nhau giữa cache Kaggle và local.
- Không chạy lại toàn bộ bisection λ của student (replay trace đã ghi, đếm lại λ được chọn trên CPU).
- Không tính lại khoảng bootstrap ghép cặp (không thuộc gate).
- Không chấm lại metric checkpoint cuối (không export weight cuối).
- Cây smoke trong export full chỉ được kiểm manifest.
- Billboard test không được mở hay chấm.

`independent-verification.json`:

- Replay train GPU hoặc train lại bất kỳ arm nào; replay khởi tạo ngoài việc so hash trạng thái ban đầu.
- `references.json` so với `full.tar.xz` (không mở theo luật; đã kiểm parse giống hệt giữa cache local và snapshot Kaggle).
- Mảng feature phía Kaggle (feature local tái lập đúng mọi dự đoán).
- `last.pt` / metric cuối; khoảng bootstrap; recall theo quality.
- Tính đơn điệu của số lần đổi giữa các điểm trace khi bisection σ/λ.
- Billboard test không được mở hay chấm.

## 7. Billboard test (một lần), 13/12/2026

**Trạng thái 13/12/2026: đã verify. Kết cục theo luật đã khóa: CONFIRMED** (contrast chính b − a) trên Billboard `test` held-out (111 bài), một lần, 3 seed. Mục 1–6 không đổi; verdict dev vẫn là PARTIAL.

Run `s2a-billboard-test-once-v1`, đánh giá held-out của adaptation S2a đã khóa: không train, không tune, chỉ CPU. Config [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json) (LF sha256 `3c402f8f…4ab5`). Code `acr.experiments.s2a.heldout` trên `main` (không chạy ở tag của run). Commit: implement `aaaa6ea`, output của run `6647e0d`, verify `66740e7`.

Bằng chứng: [test-ledger.json](../../reports/student/s2a-pseudo-labels/test/test-ledger.json), [setup-verification.json](../../reports/student/s2a-pseudo-labels/test/setup-verification.json) (dry run trước ledger, status `stopped_before_ledger`), analysis [summary.json](../../reports/student/s2a-pseudo-labels/test/analysis/summary.json), [main-table.csv](../../reports/student/s2a-pseudo-labels/test/analysis/main-table.csv), [recordings.csv](../../reports/student/s2a-pseudo-labels/test/analysis/recordings.csv), [run.json](../../reports/student/s2a-pseudo-labels/test/analysis/run.json); receipt độc lập [result-verification.json](../../reports/student/s2a-pseudo-labels/test/result-verification.json) (status `verified`, outcome `CONFIRMED`, khớp với run).

### Luật đọc kết quả đã khóa

Ghi chú protocol `.claude/handoff/01-protocol-designer.md`, sha256 `8f9eb0d180abafdc2e4b7487a99345eb54a0e52b691598a0cac40ce3b3e29f27` (bị gitignore; identity được pin trong config). KHÓA bởi PhatLavar ngày 2026-12-12, áp dụng luật ở mục 1 "Test (once): confirm nếu dấu của contrast đạt giữ nguyên và Δ ≥ +0.3". Δ là trung bình qua các seed của hiệu Tetrads ghép cặp theo seed.

| Kết cục | Luật |
|---|---|
| CONFIRMED | Δ(b − a) ≥ +0.3 và ít nhất 2 trên 3 seed ≥ +0.3 |
| NOT CONFIRMED | 0 < Δ < 0.3, hoặc dưới 2 seed đạt ngưỡng |
| REVERSED | Δ ≤ 0 |
| INVALID / STOP | Lệch pin, kiểm tra validity trên dev không đạt, hoặc vượt ngân sách trước ledger: test không được mở |

Các contrast phụ (c − a, d − a, d − (a+HMM)) được gắn nhãn "replicates" hoặc "does not" theo cùng luật, chỉ để mô tả. d − b và d − c không thể khôi phục claim cấu trúc đoạn (gate của claim này nằm trên dev). d+HMM, BF1, Seg và Sevenths chỉ để báo cáo. Bootstrap (10.000 lần lấy mẫu, seed 20261119, theo từng seed) không thuộc gate.

Quyết định khi khóa (PhatLavar, 2026-12-12), tất cả theo khuyến nghị:

- D1: contrast chính b − a.
- D2: trung bình ≥ +0.3 và ≥ 2 trên 3 seed ≥ +0.3.
- D3: Sevenths chỉ để báo cáo.
- D4: dùng lại cache test của T1 `data/processed/t01-billboard-test-nnls1`, kiểm hash theo pin của T1.
- D5: main session chạy run CPU duy nhất chỉ sau khi PhatLavar cho phép.
- D6: code trên `main` với pin và kiểm tra validity trên dev, không chạy ở tag `exp/s2a-pseudo-labels-v1`.

### Thứ tự và bảo vệ test (theo receipt verify)

- `aaaa6ea` được commit lúc 2026-12-12T16:08:07Z với cây sạch; run bắt đầu khoảng 16:09Z với `dirty=false`; 70 hash file nguồn khớp `aaaa6ea`.
- Pin được kiểm trước ledger: 12/12 checkpoint (byte, state, update), 6/6 λ của student, chuẩn hóa (mean 0.4142470895443604, std 0.7744170711982774, 278 id train), cả hai ZIP, config S2a LF `254fed56…9892`, 113/113 file cache T1.
- Validity V trên dev: 18/18 endpoint Billboard dev lệch tối đa 1.4e-14 điểm so với receipt S2a (dung sai 0.05); gate dev tính lại ra PARTIAL với cùng số seed. V được ghi trong ledger.
- Ledger được mở lúc 16:32:49Z, sau V, khoảng 1.406 s kể từ đầu run (giới hạn 7.200 s). Bản ghi truy cập trước ledger: 114 file chỉ hash, 0 file đọc, không có lần mở bị chặn. Run kết thúc lúc 17:04Z (tổng khoảng 3.307 s; protocol ước tính dưới 30 phút).
- 111 ID được chấm = các bài đại diện test của split = cache = references; giao với `train_hidden` bằng 0.
- Hash tham số frozen `92dabbf8…f7d5` tính lại khớp. Run thứ hai bị từ chối (preflight raise `TestAlreadyOpened`).

### Billboard test, 111 bài (điểm phần trăm)

Trung bình 3 seed (BF1 = boundary F1 ±0.2 s; Sevenths chỉ để báo cáo; số lần đổi hợp âm mỗi bài):

| Hệ | Root | MajMin | Triads | Tetrads | Sevenths | BF1@0.2 | Seg | Đổi/bài |
|---|---|---|---|---|---|---|---|---|
| a | 65.30 | 62.41 | 57.33 | 44.95 | 50.01 | 40.18 | 72.28 | 205.25 |
| b | 68.39 | 65.14 | 59.83 | 46.58 | 51.83 | 42.93 | 73.01 | 201.65 |
| c | 67.53 | 64.33 | 59.09 | 46.07 | 51.26 | 42.48 | 74.03 | 190.89 |
| d | 67.93 | 64.67 | 59.40 | 46.27 | 51.48 | 42.80 | 73.65 | 195.33 |
| a+HMM | 65.53 | 62.82 | 57.70 | 45.19 | 50.28 | 47.52 | 73.50 | 95.34 |
| d+HMM | 68.15 | 65.08 | 59.77 | 46.48 | 51.72 | 49.98 | 75.14 | 95.68 |

Tetrads theo seed:

| Seed | a | b | c | d | a+HMM | d+HMM | b − a |
|---|---|---|---|---|---|---|---|
| 20261119 | 44.59 | 46.54 | 45.98 | 46.21 | 44.73 | 46.35 | +1.95 |
| 20261120 | 45.48 | 47.01 | 46.61 | 46.75 | 45.74 | 47.10 | +1.53 |
| 20261121 | 44.78 | 46.18 | 45.61 | 45.84 | 45.08 | 46.00 | +1.40 |

Chấm lại độc lập (script riêng, 18 hệ × 111 bài): lệch tuyệt đối tối đa 6.4e-14 điểm ở mọi metric; khoảng bootstrap khớp đến 1.6e-14.

### Contrast (Tetrads, áp dụng luật đã khóa)

| Contrast | Δ trung bình | Theo seed | Số seed ≥ +0.3 | Nhãn |
|---|---|---|---|---|
| **b − a (chính)** | **+1.63** | +1.95 / +1.53 / +1.40 | 3/3 | **ĐẠT → CONFIRMED** |
| c − a | +1.12 | +1.39 / +1.13 / +0.83 | 3/3 | replicates |
| d − a | +1.32 | +1.62 / +1.27 / +1.07 | 3/3 | replicates |
| d − (a+HMM) | +1.08 | +1.48 / +1.01 / +0.76 | 3/3 | replicates |
| d − b | −0.31 | −0.33 / −0.26 / −0.34 | 0/3 | không đạt ngưỡng; claim cấu trúc đoạn vẫn bị bác bỏ |
| d − c | +0.20 | +0.23 / +0.14 / +0.23 | 0/3 | không đạt ngưỡng; claim cấu trúc đoạn vẫn bị bác bỏ |

Khoảng bootstrap ghép cặp 95% theo seed (không thuộc gate):

| Seed | b − a | d − b |
|---|---|---|
| 20261119 | [1.40, 2.54] | [−0.44, −0.23] |
| 20261120 | [0.82, 2.30] | [−0.37, −0.16] |
| 20261121 | [0.81, 1.97] | [−0.42, −0.25] |

### Dev so với test (Δ Tetrads trung bình, chỉ ghi số)

| Contrast | Billboard dev (110, đã lộ) | Billboard test (111, một lần) |
|---|---|---|
| b − a | +2.04 | +1.63 |
| c − a | +1.58 | +1.12 |
| d − a | +1.82 | +1.32 |
| d − (a+HMM) | +1.60 | +1.08 |
| d − b | −0.22 | −0.31 |
| d − c | +0.25 | +0.20 |

### Kết luận (đúng như verifier nêu)

- **Được phép:** pseudo-label từ F frozen cải thiện student trên Billboard test held-out (111 bài, một lần, 3 seed): b − a Tetrads trung bình +1.63 điểm, 3/3 seed ≥ +0.3, khoảng bootstrap 95% theo seed đều trên 0.
- **Được phép (phụ, mô tả):** c − a, d − a và d − (a+HMM) lặp lại trên test (mỗi cái 3/3 seed).
- **Được phép:** d − b và d − c không đạt +0.3; claim cấu trúc đoạn vẫn bị bác bỏ.
- **Không được phép:** bất kỳ lợi ích nào của cấu trúc đoạn (d hơn b/c); d − b âm trên test (trung bình −0.31, CI dưới 0), chỉ báo cáo đúng sự thật, không có luật mới nào áp dụng cho nó.
- **Không được phép:** khái quát ra ngoài Billboard test (corpus khác, frontend khác, triển khai).
- **Không được phép:** bất kỳ claim nào từ d+HMM, boundary F1, Seg hay Sevenths ngoài các dòng chỉ để báo cáo.
- **Không được phép:** gọi đây là significance vượt quá cách đọc một lần, 3 seed đã khóa.
- **Không được phép:** bất kỳ quyết định nào về S2b (PhatLavar quyết định).

### Chưa kiểm chứng (theo receipt test)

- Replay forward GPU/CUDA của train hoặc selection; student chỉ được chấm trên CPU.
- Replay train/khởi tạo và identity của bank pseudo-label (đã được các receipt trước bao phủ, không kiểm lại ở đây).
- `references.json` so với `full.lab` thô trong archive thô (không mở archive; references lấy từ cache T1 đã pin hash).
- Bản ghi truy cập của audit hook (read_before_ledger 0, không có lần mở bị cấm) là bản ghi của chính run, không được replay; thứ tự chỉ được đối chứng bằng timestamp, log và nội dung ledger.
- Verifier không chạy lại validity V trên dev; chỉ so các dòng đã ghi với receipt S2a.
- Kiến trúc BTCFrame/BTC vendored được dùng lại từ repo, không tự cài đặt lại độc lập.
