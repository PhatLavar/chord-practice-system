# Phác thảo S2b: pool pseudo-label giấy phép CC, miền và quy mô

**Trạng thái: PHÁC THẢO (SKETCH), chưa khóa; S2b chưa được phép; chưa download, chưa train, chưa khóa gì (13/12/2026, theo yêu cầu của PhatLavar).** **D1 đã được PhatLavar quyết định ngày 13/12/2026: S2b để cho khóa luận tốt nghiệp; vẫn chưa được phép bắt đầu; D2–D10 vẫn mở.**

[English](S2B_SKETCH.md). Bản tiếng Việt đầy đủ.

Tài liệu này lưu lại, trong một file được Git theo dõi, phác thảo S2b do stage protocol-designer viết ngày 13/12/2026 làm đầu vào cho Chương 7 của [dàn ý báo cáo](../report/REPORT_OUTLINE-VIE.md). File handoff gốc (`.claude/handoff/01-protocol-designer.md`, dòng đầu "SKETCH — not for lock; S2b not authorized") bị gitignore và chỉ là tạm thời (quy tắc 20 của dự án: handoff không phải bằng chứng). sha256 của nó lúc ghi lại là `1ed78e2b7ad38021237a2ee9427b7a0916d4ddd0c9adcb1fef7ea1cb5774794e`.

**Không phải protocol note đã khóa.** Config của T1, S2a và S2a-test ghi `.claude/handoff/01-protocol-designer.md` là đường dẫn protocol note của chúng (`configs/teachers/t01-frozen-teacher-baseline.json`, `configs/student/s2a-pseudo-labels.json`, `configs/student/s2a-test-scoring.json`; file cuối pin sha256 `8f9eb0d1…9f27`). Phác thảo này được viết sau, ở cùng đường dẫn đó. Nó **không** phải bất kỳ note đã khóa nào trong số đó, và hash khác.

Không điều gì ở đây cho phép download, train, đổi split hay đọc test. Đây không phải bản nháp để khóa. Mọi con số dưới đây lấy từ phác thảo; số nào phác thảo ghi là ước lượng hoặc chưa kiểm chứng thì giữ nguyên nhãn đó. Tài liệu này không thêm kết luận nào.

## 1. Câu hỏi và anti-claim

S2a xác lập đúng một điều: pseudo-label argmax từ F frozen trên 146 bài Billboard `train_hidden` (9.00 h) cải thiện student. Billboard test b − a = +1.63 Tetrads, 3/3 seed, CONFIRMED ([S2a §7](S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)). Nhãn có cấu trúc đoạn không hơn argmax (d − b = −0.22 trên dev, −0.31 trên test). S2b chỉ hỏi những câu mà bằng chứng này đặt ra:

- **Q1 (miền).** Mức tăng b − a có còn khi pool không nhãn là audio web giấy phép CC thay vì Billboard không? Ở cùng kích thước pool, CC kém hơn, bằng hay tốt hơn Billboard?
- **Q2 (quy mô).** Với ngân sách train cố định, mức tăng có thay đổi khi pool CC lớn dần trên một khoảng 16× không?
- **Q3 (ngân sách, phụ).** Nếu Q2 phẳng, student bị giới hạn bởi compute chứ không phải dữ liệu?

Anti-claim cần loại trừ:

- "Thêm dữ liệu giúp ích" có thể là **train nhiều hơn**. Pool lớn hơn với ngân sách lớn hơn làm lẫn dữ liệu với số update, và S1/S2a đã chọn mức trần 2.000 update (A7), nên student có thể chưa train đủ.
- "CC tốt ngang Billboard" có thể chỉ là **hiệu ứng nhỏ không phân biệt được miền**: kết quả null ở ngưỡng ±0.3 không phải là tương đương.
- Trùng lặp hoặc rò rỉ: bản cover CC của bài Billboard, hoặc bản thu CC của các bài Winterreise có trong SWD.

## 2. Bằng chứng trước đó (không đề xuất lại nhánh đã đóng)

| Mục | Nguồn | Liên quan đến S2b |
|---|---|---|
| S2a dev PARTIAL; test CONFIRMED b − a | [S2a §6–7](S2A_INSTRUCTION-VIE.md) | Là động lực cho Q1 và Q2; cho công thức a/b |
| Claim cấu trúc đoạn bị bác bỏ trên dev và test | như trên, §6–7 | Mặc định bỏ d và c (D7) |
| Văn bản kết cục S2a: "chỉ khoảng 0.7% quy mô của Phan et al."; quyết định 1: S2b cần duyệt download riêng; quyết định 8: giấy phép NC hoãn lại | như trên, §1 | Phác thảo này chỉ trả lời quyết định 8 bằng một khuyến nghị |
| T1 D2: ma trận chuyển học được (H3) hoãn sang khóa luận | [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md) | Ngoài phạm vi S2b (thay đổi teacher) |
| T1 D4: GuitarSet player 04 test được bảo vệ, chưa chấm | như trên | Một phương án đánh giá (D2) |
| Step 0 đề xuất nguồn không nhãn giấy phép CC | [Step 0 §4](../baselines/STEP0_F_HMM_CONTROL-VIE.md) | Nguồn gốc ý tưởng S2b |
| Phan et al. dùng FMA (~100k clip 30 s), MAESTRO và DALI, "over 1,000 hours"; Bảng 1 của họ thay đổi tổ hợp nguồn, không thay đổi số giờ của một nguồn | arXiv 2602.19778 (HTML, đọc một phần) | Bài đó không có đường cong quy mô sạch trên một nguồn (tính mới CHƯA kiểm tra ngoài bài này) |

## 3. Dữ liệu

### 3.1 Nguồn CC ứng viên và giấy phép (URL do phác thảo đọc ngày 13/12/2026)

| Nguồn | URL | Giấy phép audio | Kích thước và dạng | Vấn đề |
|---|---|---|---|---|
| **FMA** (Defferrard et al.) | https://github.com/mdeff/fma ; bài báo https://arxiv.org/abs/1612.01840 | Theo từng track, "the license chosen by the artist". Metadata CC BY 4.0, code MIT; "meant for research purposes" | fma_large: 106.574 clip 30 s, 93 GiB. fma_full: cùng các track nhưng không cắt, 879 GiB, khoảng 8.100 h | Phần lớn là NC/ND (xem dưới). fma_full chính thức là một archive duy nhất, nên lấy tập con cần mirror hoặc đọc theo range (blocker B3) |
| FMA full, thẻ mirror bên thứ ba | https://huggingface.co/datasets/benjamin-paine/free-music-archive-full | Bảng thời lượng theo giấy phép (bên thứ ba, CHƯA đối chiếu với `tracks.csv` chính thức) | 106.199 track không cắt, 8.104 h; thẻ ghi 524 hoặc 593 GB (không nhất quán) | Nguồn gốc mirror không phải của FMA |
| **MTG-Jamendo** | https://github.com/MTG/mtg-jamendo-dataset | Audio: "Creative Commons licenses, see individual licenses"; metadata CC BY-NC-SA 4.0; dataset "made available solely for non-commercial research and academic use" | 55.525 track đầy đủ; audio raw_30s 508 GB (156 GB bitrate thấp) | Giới hạn NC ở cấp dataset áp dụng bất kể giấy phép track. Không tải được file giấy phép theo track (404) |
| Jamendo API v3 | https://developer.jamendo.com/v3.0/tracks | Theo từng track (`license_ccurl`); bộ lọc `ccnc`, `ccnd`, `ccsa`; `audiodownload_allowed` theo track | Download theo track, nên dễ lấy tập con | Cần `client_id`; Điều khoản sử dụng API CHƯA đọc |

Tổ hợp giấy phép FMA full (thẻ mirror, **CHƯA kiểm chứng**): CC BY (mọi phiên bản) khoảng 497 h, CC BY-SA khoảng 182 h, CC0 10.5 h, tức khoảng **690 h không có NC hay ND**. Các biến thể NC khoảng 7.300 h và biến thể chỉ ND khoảng 64 h. Các dòng lớn nhất là BY-NC-SA 3.0 (34.2%) và BY-NC-ND 3.0 (28.3%).

**Cờ NC/ND (theo phác thảo; không phải tư vấn pháp lý).** Khóa luận mang tính học thuật, nên điều khoản NC có vẻ cho phép việc dùng cho nghiên cứu. Tuy nhiên, ứng dụng của dự án là một hệ thống luyện tập, và việc trọng số đã train có kế thừa điều khoản NC hay ND hay không là chưa rõ về mặt pháp lý. ND thêm một câu hỏi: feature chroma hoặc pseudo-label có phải là "bản phóng tác" (adaptation) không?

**Khuyến nghị giấy phép (phác thảo, không phải tư vấn pháp lý).** Chỉ dùng track CC BY, CC BY-SA và CC0. Như vậy loại hẳn NC và ND mà vẫn vượt nấc lớn nhất (khoảng 690 h có sẵn, chưa kiểm chứng, so với tối đa 72 h cần dùng). Giữ một manifest ghi công theo từng track (track ID, nghệ sĩ, tên bài, URL giấy phép) để đáp ứng BY. Không bao giờ phân phối lại audio hay feature (khi đó SA sẽ áp dụng); để chúng ngoài Git (quy tắc 16 của dự án).

### 3.2 Xây dựng pool (không dùng nhãn, cố định trước mọi download)

| Bước | Quy tắc |
|---|---|
| Lọc giấy phép | Chỉ BY, BY-SA và CC0 (D3) |
| Lọc thể loại | FMA `genre_top` thuộc một danh sách kiểu pop chọn trước, gần với Billboard (ví dụ Rock, Pop, Folk, Country, Blues, Soul-RnB). Loại Classical (rủi ro trùng SWD), Experimental, Spoken và Sound Effects. Chỉ dùng metadata, không dùng nhãn hợp âm. Việc mỗi nấc có đủ dữ liệu sau khi lọc hay không CHƯA kiểm chứng |
| Khử trùng với Billboard | So khớp nghệ sĩ/tên bài đã chuẩn hóa với `data/raw/index.csv` và `splits/billboard-v1.csv`, mọi partition. Thêm kiểm tra gần trùng bằng chroma bất biến theo tông so với feature Billboard, ngưỡng cố định trước khi chạy. Bản trùng bị loại |
| Khử trùng với SWD/GuitarSet | Loại tên bài khớp Winterreise/Schubert. GuitarSet gồm các đoạn thu trong studio riêng cho dataset đó, nên khó trùng; vẫn chạy kiểm tra chroma |
| Khử trùng nội bộ | Cùng kiểm tra chroma trong pool CC (FMA có bản trùng đã biết) |
| Các nấc | Tập con ngẫu nhiên lồng nhau (có seed, theo track) của pool đã lọc: s, 4s, 16s giờ (D5) |
| Feature | Công thức đã pin trong `src/acr/data/nnls.py`: Sonic Annotator 1.7 cùng Vamp plugin nnls-chroma ở commit `4c5f214a…`, 44.1 kHz, step 2048, rollon 1. Chỉ chạy trên Linux, nên dùng Kaggle hoặc WSL. Sau đó dùng lưới frame stride-2 của S2a và chuẩn hóa train đã pin trong config S2a |
| Pseudo-label | F B13 frozen (pin của S1/S2a), chỉ argmax, sinh trên CPU. Phạm vi feature như A6 |

Ước lượng dung lượng (từ tỉ lệ của mirror khoảng 73 MB/h, **CHƯA kiểm chứng**): 72 h ≈ 5.3 GB; với khoảng 1.5× tải dư để lọc, khoảng **8 GB audio** (ước lượng). Feature: khoảng 5.6 M frame × 24 × 4 B ≈ 0.55 GB (ước lượng). Download cần PhatLavar duyệt rõ ràng (quy tắc 12 của dự án).

## 4. Các arm và control (tập rút gọn)

Luồng dữ liệu người gán nhãn, student, α 0.3, 8 cửa sổ pseudo mỗi update, seed và quy tắc chọn đều như S2a. Chỉ pool pseudo thay đổi.

| ID | Pool pseudo | Vai trò |
|---|---|---|
| a | không có | control chỉ dùng nhãn người (chạy lại mới, không tái dùng, D9) |
| bB_s | Pool Billboard, kích thước s | **mốc trong miền**; tách miền khỏi quy mô |
| bC_s | CC, s giờ | Contrast miền Q1 ở cùng kích thước |
| bC_4s | CC, 4s giờ | Thang Q2 |
| bC_16s | CC, 16s giờ | Thang Q2 |
| a-long, bC_16s-long (phụ, tùy chọn, D6) | như trên, 8.000 update | Q3: Q2 phẳng có phải do compute không? Mỗi arm dài được ghép với một control chỉ nhãn người cũng dài |

Với s = 4.5 h (giả định S4), thang CC là 4.5 / 18 / 72 h.

**Thực tế về ngân sách.** 2.000 update × 8 cửa sổ × 108 frame (mỗi cửa sổ khoảng 10 s) ≈ **44.6 h audio pseudo được rút** mỗi run, trong khi pool của S2a chỉ khoảng 9 h. Pool 4.5 h được xem khoảng 10 lần, 18 h khoảng 2.5 lần, 72 h khoảng 0.6 lần. Vì vậy, ở ngân sách cố định, pool lớn hơn kiểm tra độ đa dạng với cùng compute, không phải "train nhiều hơn". Q3 là chỗ duy nhất ngân sách thay đổi, và ở đó bắt buộc có control dài ghép cặp.

**Bỏ:** **c** (chỉ tồn tại để loại trừ giải thích cho d) và **d** (bị bác bỏ trên dev và test). Chỉ kiểm tra lại cấu trúc đoạn cùng với target soft hoặc forward-backward ở một bước sau (**S2c**), để không đổi hai yếu tố cùng lúc. Target soft hoặc forward-backward không thuộc S2b.

## 5. Đánh giá

Billboard test đã dùng hết: S2a đã chấm một lần, và T1 cũng đã chấm. Nó không thể xác nhận điều gì mới. **Không chấm S2b trên Billboard test, kể cả như một dòng chỉ để báo cáo.**

**Ghi chú ngày 31/12/2026:** Billboard test sẽ được chấm thêm một lần, chỉ cho hai teacher, trong [T10](../teachers/T10_TEACHER_REPLACEMENT-VIE.md#3-dữ-liệu-giữ-kín-phatlavar-đã-cho-phép-điều-gì) (LOCKED by PhatLavar, chưa chạy). Luật ở trên vẫn giữ nguyên. Student của teacher mới không được công bố kết quả trên các bài này, vì chúng đã góp phần chọn teacher.

| Phương án | Ủng hộ | Phản đối |
|---|---|---|
| **E-A (khuyến nghị): H-test Billboard mới.** Chia `train_hidden` 146 → H-pool 73 (≈4.5 h, pool mốc, nên s = 4.5 h) + H-test 73. Có seed và chia theo nhóm, cố định trước khi đọc nhãn nào | Bài hát mix trong miền (đúng ứng dụng); F chưa từng train trên chúng; nhãn của chúng chưa từng được mở (S2a chỉ đọc feature, chưa mở `full.tar.xz`) | Cần một phiên bản split mới (`billboard-v2`) do PhatLavar khóa. 73 bài cho CI rộng hơn 111. Student S2a đã thấy feature của H-test kèm nhãn F, nên không bao giờ được chấm checkpoint S2a trên nó |
| E-B: GuitarSet player 04 test (60), được bảo vệ theo T1 D4 | Mới; corpus thứ hai | Guitar solo/đệm, không phải bài hát mix. Hiệu ứng S2a trên GuitarSet dev khoảng +0.1, nên có thể thiếu power. Tiêu tốn tập được bảo vệ của khóa luận |
| E-C: chỉ dev với gate đã khóa | Không cần split mới | Billboard dev đã lộ và quyết định việc chọn checkpoint, nên đây là screen, không phải xác nhận (quy tắc 8 của dự án) |

**Khuyến nghị (phác thảo):** E-A để xác nhận, Billboard dev (110) để chọn checkpoint và làm screen. Giữ GuitarSet player 04 được bảo vệ cho hệ thống cuối của khóa luận.

| Mục | Bản nháp |
|---|---|
| Chính | Tetrads tham chiếu thô có trọng số thời lượng, argmax của student, trên H-test (một lần) |
| Phụ | Root/MajMin/Triads, BF1 ±0.2 s, Seg, số lần đổi hợp âm mỗi bài. Các dòng guard GuitarSet/SWD dev. Chẩn đoán pool không dùng nhãn: xác suất max trung bình của F, tỉ lệ N và tốc độ đổi hợp âm mỗi phút, CC so với H-pool |
| Seed | 20261119/20/21 (3; một seed = screen) |
| Chọn checkpoint | Như S2a: cực đại nghiêm ngặt sớm nhất của Tetrads trên Billboard dev, mỗi 100 update; checkpoint cuối cũng được báo cáo |
| Độ bất định | Bootstrap ghép cặp theo bản thu, 10.000 lần lấy mẫu, không dùng làm gate |

### 5.1 Bản nháp gate (ngưỡng kế thừa trước từ S2a, không suy ra từ output nào của S2b)

Δ = trung bình theo seed của hiệu Tetrads ghép cặp theo từng seed. "k/3" = số seed đạt ngưỡng.

| Kiểm tra | Quy tắc screen trên dev | H-test (một lần, chỉ cho contrast đã qua screen) |
|---|---|---|
| Tính hợp lệ | F replay A0 trên dev = 49.80 (±0.05). a(20261119) trong ±0.5 so với S2a a = 46.60 (chỉ gắn cờ). Báo cáo khử trùng cho thấy 0 bản trùng còn lại. Manifest giấy phép đầy đủ. Nhãn H-test chưa đọc | INVALID/STOP nếu có pin nào sai |
| Q1a miền còn giữ | Δ(bC_s − a) ≥ +0.5, ≥ 2/3 | Xác nhận nếu Δ ≥ +0.3 và ≥ 2/3 |
| Q1b khoảng cách miền | Δ(bC_s − bB_s): ≥ +0.3 "CC ≥ Billboard"; ≤ −0.3 "chi phí miền"; còn lại "không phát hiện khác biệt ở ±0.3" (không phải tương đương) | Cùng nhãn; chỉ mô tả trừ khi đã qua screen |
| Q2 quy mô | Δ(bC_16s − bC_s) ≥ +0.3, ≥ 2/3, và trung bình bC_4s ≥ trung bình bC_s → "tăng". \|Δ\| < 0.3 → "phẳng ở ngân sách cố định". ≤ −0.3 → "giảm" | Xác nhận nếu Δ ≥ +0.3, ≥ 2/3 |
| Q3 (nếu chạy) | Δ(bC_16s-long − a-long) so với Δ(bC_16s − a): chỉ đọc là "mức tăng giữ nguyên hay thay đổi theo ngân sách", ngưỡng 0.3 | Chỉ báo cáo |
| Guard | BF1 ≥ a − 1.0; GuitarSet/SWD giảm ≤ 1.0 so với a | — |
| Quy tắc dừng | Không tự động kéo dài, không quét α/λ/σ, không thêm nấc sau khi có kết quả | H-test chỉ mở một lần; run thứ hai bị từ chối |

| Kết cục (nháp) | Dẫn đến |
|---|---|
| Q1a xác nhận, Q2 tăng | Pseudo-labelling mở rộng được trên audio CC. Đề xuất S2c (target soft hoặc forward-backward, kiểm tra lại d) và pool lớn hơn |
| Q1a xác nhận, Q2 phẳng | Dữ liệu không phải giới hạn ở ngân sách này. Q3 quyết định compute có phải giới hạn không; đòn bẩy tiếp theo = chất lượng target (S2c), không phải thêm audio |
| Q1a thất bại, bB_s đạt | Chi phí miền. Ưu tiên pool trong miền hoặc gần thể loại hơn; hướng CC cần nguồn tốt hơn |
| Mọi arm pseudo thất bại so với a | Giữ lại kết quả. Mức tăng của S2a không chuyển sang được thiết lập này |

## 6. Ước lượng compute và pilot CPU

| Giai đoạn | Nội dung | Ước lượng (theo phác thảo) |
|---|---|---|
| P0 pilot (CPU/Kaggle CPU) | Khoảng 50 track (≈4 h): đường download, manifest giấy phép, throughput NNLS, khử trùng, chẩn đoán F. **Dừng và báo cáo** nếu trích xuất thất bại, nếu tỉ lệ N của F trên CC > 2× H-pool, hoặc nếu không lấp đủ các nấc. Không train | Throughput CHƯA đo |
| P1 feature đầy đủ và bank | ≤ 72 h CC + H-pool: NNLS, rồi F argmax | F trên 9 h mất 784 s CPU trong S2a, nên ≈ 1.7 h cho 72 h (ước lượng); NNLS CHƯA đo |
| P2 ma trận chính | 5 arm × 3 seed = 15 run × 2.000 update | Ước lượng của S2a ≈ 22 phút/run trên T4 (trần 45) → ≈ 6 GPU-h; trần 8 GPU-h (ước lượng, không phải thời gian chạy đã đo) |
| P3 tùy chọn (D6) | a-long, bC_16s-long × 3 seed × 8.000 update | ≈ 6 × 90 phút ≈ 9 GPU-h (ước lượng) |
| P4 chấm điểm | Verify dev, rồi H-test một lần, CPU | < 1 h CPU (S2a test mất ≈ 55 phút) |

Lưu trữ (ước lượng): ≈ 8 GB audio (xóa được sau khi có feature), ≈ 0.6 GB feature, khoảng 20 checkpoint × 1.5 MB. Quota Kaggle và giới hạn dataset CHƯA kiểm chứng.

## 7. Rủi ro

| Rủi ro | Ghi chú |
|---|---|
| "Miền" bị lẫn yếu tố | CC so với Billboard khác về nội dung, nguồn (MP3 so với CD) và pipeline (Sonic Annotator của dự án so với bản Chordino chính thức). Không có audio Billboard, nên không tách được các yếu tố này. Báo cáo như một yếu tố gộp |
| F ngoài miền | Lỗi của F trên audio CC có thể có hệ thống, làm nhãn kém đi; chẩn đoán pilot chỉ thấy được một phần |
| Power | 73 bài H-test và 3 seed. b − a theo seed trên S2a test dao động 1.40–1.95, nên ngưỡng 0.3 gần bằng độ phân tán giữa các seed. Q2 phẳng là bằng chứng yếu |
| Tổ hợp giấy phép chưa kiểm chứng | Con số 690 h lấy từ thẻ của bên thứ ba; số giờ theo thể loại × giấy phép chưa biết cho đến khi đọc metadata chính thức |
| Trùng pin | `configs/student/s2a-test-scoring.json` pin sha256 của một file ở đường dẫn handoff của phác thảo (`8f9eb0d1…`). Phác thảo KHÔNG phải note đã khóa đó (xem đầu tài liệu) |

Phác thảo ghi rằng kết quả âm vẫn giới hạn được claim: Q1a thất bại sẽ cho thấy mức tăng của S2a chỉ trong miền; Q2 phẳng sẽ cho thấy công thức 2.000 update không tận dụng được thêm dữ liệu.

## 8. Sổ giả định

| ID | Lựa chọn | Nguồn / ý nghĩa |
|---|---|---|
| S1 | Chỉ nhãn argmax (công thức arm b) | S2a: b ≥ d trên dev và test |
| S2 | α 0.3, 8 cửa sổ, 2.000 update, chọn checkpoint như S2a | So sánh được với S2a; mang theo lưu ý hội tụ A7 |
| S3 | Các nấc s, 4s, 16s (cách đều theo log, khoảng 16×) | Bao quanh ngân sách 44.6 h audio được rút (≈10×, 2.5×, 0.6× lượt) |
| S4 | s = 4.5 h (một nửa `train_hidden`) | Suy ra từ E-A; với E-B hoặc E-C, s = 9 h và các nấc thành 9/36/144 h |
| S5 | Chỉ BY, BY-SA, CC0 | Tránh câu hỏi NC và ND; ≈ 690 h có sẵn (chưa kiểm chứng) |
| S6 | Ngưỡng +0.5 (pseudo so với a) và +0.3 (giữa các arm pseudo, xác nhận) | Kế thừa từ S2a A8 và quy tắc S2a test |
| S7 | Danh sách thể loại chọn trước, dựa trên metadata | Không dùng nhãn; gần miền Billboard hơn |

## 9. Quyết định chờ PhatLavar (D1–D10)

| ID | Quyết định | Khuyến nghị của phác thảo |
|---|---|---|
| D1 | Có cho phép thiết kế S2b không (thời điểm trong khóa luận) | Của PhatLavar; phác thảo giả định "để sau". **PhatLavar đã quyết định ngày 13/12/2026: S2b để cho khóa luận tốt nghiệp; vẫn chưa được phép bắt đầu; D2–D10 vẫn mở.** |
| D2 | Tập xác nhận | E-A (chia `train_hidden` thành H-pool và H-test, split mới `billboard-v2`); giữ player 04 được bảo vệ |
| D3 | Chính sách giấy phép | Chỉ BY, BY-SA và CC0; không NC, không ND |
| D4 | Nguồn và cách truy cập | Track FMA full qua một đường truy cập theo file đã kiểm chứng; chỉ dùng Jamendo API làm phương án dự phòng sau khi đọc điều khoản |
| D5 | Thang | 4.5 / 18 / 72 h |
| D6 | Arm ngân sách | 2.000 update cố định là chính; cặp dài chỉ chạy nếu Q2 phẳng (khai báo trước bây giờ, chạy có điều kiện) |
| D7 | Arm c và d | Bỏ; cấu trúc đoạn chuyển sang S2c cùng target soft |
| D8 | Seed | 3 (5 chỉ khi quota GPU cho phép; quyết định trước khi khóa) |
| D9 | Tái dùng checkpoint S2a cho a/bB | Không: chạy mới, một revision code. Student S2a đã thấy feature của H-test |
| D10 | Trần download và nơi lưu | ≤ 10 GB audio, trên Kaggle hoặc WSL, không bao giờ vào Git |

## 10. Blocker trước khi khóa thật

Phải có trước khi khóa thật: D1–D10 được trả lời; duyệt download; số đếm giấy phép × thể loại từ `tracks.csv` chính thức của FMA (download metadata, cũng cần duyệt); một đường truy cập tập con đã kiểm chứng; split `billboard-v2` đã khóa; pilot P0 đã báo cáo.

| ID | Blocker | Đường dẫn / URL |
|---|---|---|
| B1 | Chưa có audio CC hay metadata FMA ở local | không có dưới `data/raw/` (chỉ có `full.tar.xz`, `index.csv`, `billboard-2.0-chordino.tar.xz`) |
| B2 | Chưa cache feature GuitarSet player 04 (chỉ liên quan E-B) | `data/processed/` không có cache NNLS p04 |
| B3 | Chưa kiểm chứng cách lấy tập con của fma_full | https://github.com/mdeff/fma (một archive) |
| B4 | Chưa đọc điều khoản Jamendo API | https://developer.jamendo.com/v3.0/tracks |
| B5 | Trích xuất NNLS chỉ chạy trên Linux | `src/acr/data/nnls.py` (`bootstrap` báo lỗi ngoài Linux x86_64) |

## 11. Tài liệu đã đọc và chưa đọc (bởi phác thảo)

- Đọc một phần: arXiv 2602.19778 (abstract và các mục dữ liệu bản HTML qua tóm tắt fetch); README repo FMA; abstract arXiv của FMA; README MTG-Jamendo; trang tracks của Jamendo API; thẻ mirror FMA.
- Chưa đọc: toàn văn bài Phan et al. và các số trong Bảng 1; thân bài báo FMA; `audio_licenses.txt` (404); điều khoản Jamendo API; giấy phép DALI và MAESTRO.
- Chưa chạy: các skill `experiment-plan`, `ablation-planner`, `research-lit` và `novelty-check`. Không có claim tính mới cho đường cong quy mô trên một nguồn.

## 12. Chưa kiểm chứng

- Số giờ theo giấy phép và thể loại của FMA (thẻ bên thứ ba); MB/h; ước lượng 8 GB.
- Throughput trích xuất NNLS; số phút GPU mỗi run (dùng lại ước lượng của S2a, không phải thời gian đã đo); quota Kaggle.
- Trùng nghệ sĩ hoặc bài hát giữa `train_hidden` và các partition Billboard khác; H-test có đủ power không.
- Người viết phác thảo không chạy `git status` (không có Bash; dùng snapshot của caller: main sạch ở `9927a6b`). Lúc ghi lại, scribe đã chạy `git status`: main sạch ở `9927a6b`.
- Không URL nào trong tài liệu này được mở lại khi ghi; các mô tả là của phác thảo.

## 13. Chi phí và điều kiện tiên quyết trước khi S2b có thể chạy

Ghi lại ngày 13/12/2026 theo yêu cầu của PhatLavar. Danh sách của PhatLavar, giữ nguyên thứ tự; các con số giữ nhãn của phác thảo. Đây là danh sách điều kiện tiên quyết, không phải sự cho phép (D1: S2b để cho khóa luận tốt nghiệp và vẫn chưa được phép bắt đầu).

Nguyên văn của PhatLavar: "bạn phải duyệt tải khoảng 8 GB audio và quyết định chính sách giấy phép; cần xử lý việc trích đặc trưng NNLS chỉ chạy trên Linux; phải chạy thử, rồi khóa protocol; cần khoảng 6 giờ GPU trên Kaggle; sau đó vẫn còn kiểm chứng và ghi tài liệu."

1. PhatLavar phải duyệt tải khoảng 8 GB audio (ước lượng, CHƯA kiểm chứng; §3, §12; trần ≤ 10 GB theo D10) và quyết định chính sách giấy phép (D3).
2. Việc trích đặc trưng NNLS hiện chỉ chạy trên Linux (`src/acr/data/nnls.py`; blocker B5 ở §10). Cần xử lý việc này.
3. Chạy thử trước (P0: CPU, khoảng 50 bài; §6), rồi mới khóa protocol.
4. Khoảng 6 giờ GPU trên Kaggle (ước lượng từ S2a, không phải thời gian đã đo; trần 8 GPU-h; §6).
5. Sau đó vẫn còn kiểm chứng độc lập và ghi tài liệu.

## 14. Ý tưởng thêm sau: giai đoạn 1 không dùng nhãn người (30/12/2026)

**Một ý tưởng cho luận văn, chưa được phép làm và chưa khóa.** Mục này được thêm sau, không thuộc bản phác thảo. Các thông tin về bài báo do phiên chính đọc.

| | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|
| Phan và cộng sự ([arXiv 2602.19778v5](https://arxiv.org/abs/2602.19778v5)) | **không dùng nhãn người:** học nhãn cứng (một đáp án duy nhất) của teacher trên 100% thời điểm | nhãn người cộng với KD có chọn lọc, tức học thêm từ teacher ở một số chỗ (α 0,3; τ 3,0), tốc độ học 1e-5 so với mức cao nhất 3e-4 |
| Hình framework của ta (PhatLavar, đồ án chuyên ngành) | nhãn cứng của teacher (α 0,3) cùng với nhãn người (1 − α) | nhãn người cộng với KD có chọn lọc (dự kiến) |

*(Dòng về hình của ta được sửa ngày 30/12/2026.)*

- **Ý tưởng:** giai đoạn 1 chỉ học nhãn của teacher, trên nhiều nhạc chưa có nhãn. Giai đoạn 2 học nhãn người với tốc độ học thấp, cộng KD có chọn lọc. So với cách train chung đã được kiểm chứng ([S2a](S2A_INSTRUCTION-VIE.md), Billboard test b − a +1,63), với số lượt học bằng nhau.
- **Trong bản v5,** student BTC đạt Tetrads 63,54 sau giai đoạn 1, so với 63,72 của teacher, và 67,00 sau giai đoạn 2. Trên nhãn sạch, bài báo không tách riêng phần nhờ KD và phần nhờ giai đoạn 1.
- **Đề xuất về hợp âm hiếm:** ở giai đoạn 2, F không dạy `dim` và `sus`; nhãn người dạy ([luật dừng của PhatLavar cho F](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026)).
