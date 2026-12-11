# Chord Practice System

**AI mới tiếp nhận: đọc [AI_HANDOFF.md](../AI_HANDOFF.md) trước.** Trạng thái 9/12/2026: S1 dùng F/E frozen từ B13 đã audit: bốn arm chạy hoàn tất, nhưng FE trượt screen cải thiện. Xem [kết quả S1](student/S1_INSTRUCTION-VIE.md); chưa đổi teacher. File bàn giao ghi thứ tự đọc, quyết định mới nhất và quy tắc cập nhật; các bước tiếp theo trong tóm tắt lịch sử có thể đã được thay thế.

Mục tiêu là **audio bài hát nhiều nhạc cụ → chuỗi hợp âm có thời gian để người chơi đánh theo**. [Quyết định teacher và bằng chứng hiện tại](baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md#quyết-định-hiện-tại-cho-phân-tích-hợp-âm-cả-bài-hát--8122026) phân biệt candidate miền Billboard với chẩn đoán GuitarSet/SWD.

[Kết quả B19](baselines/BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#kết-quả-gpu-b19-đã-kiểm-chứng--8122026) đã audit: loss E chuẩn hóa theo source tăng Tetrads GuitarSet 15,95% → 18,77% nhưng giảm SWD 18,24% → 16,85%. Mean hai corpus tăng 0,72 điểm, trượt tiêu chí chung. Giữ pooled-token E làm reference chẩn đoán G/S; không cần chạy B19 lại.

B17 decoding EOS cố định đã [kiểm chứng](baselines/E_EOS_REVIEW-VIE.md#kết-quả-b17-đã-kiểm-chứng--8122026): 332 chuỗi zero khớp và 12 đầu ra chấm lại khớp. Penalty tăng Tetrads so với control mỗi checkpoint nhưng có đánh đổi EOS đúng/fragmentation/quality; chưa chốt teacher.

B16 đã được kiểm chứng trong [kết quả nhãn E](baselines/E_TARGET_POLICY_PLAN-VIE.md): EOS sớm giảm 231→190/502 GuitarSet và 339→326/750 SWD trên cùng strict prefix. Weights/điểm cùng seed tái lập B15; Tetrads SWD vẫn giảm.

[Kết quả b14 waveform augmentation riêng cho E](baselines/E_AUGMENTATION_INSTRUCTION-VIE.md#kết-quả-b14-đã-kiểm-chứng--7122026) đã được kiểm chứng: bốn điều kiện CQT/chroma × control/augment trên GuitarSet/SWD, một seed và fixed updates. Chroma augment đổi Tetrads −3,49/+2,88 điểm trên GuitarSet/SWD; EOS sớm tăng ở cả hai representation. Giữ chroma control mới làm tham chiếu B6; chưa promote augmentation chung, thêm data phụ trợ hoặc chạy student. Chấm lại độc lập đủ 32 đầu ra và replay khớp 24 chuỗi mẫu selected checkpoint; tài liệu ghi rõ giới hạn byte hash audio.

[Audit nhãn E và thiết kế đối chứng](baselines/E_TARGET_POLICY_PLAN-VIE.md) đã có notebook đối chứng được triển khai: giữ ánh xạ pitch-set đã hợp lệ, chỉ backoff từ X sang base-quality được hỗ trợ. Tỷ lệ X trên annotation GuitarSet development giảm 36,24%→2,98%, target SWD đã hỗ trợ giữ nguyên; xuất hiện thêm hai crop development lỗi lưới. Đã triển khai đối chứng mới trên roster chung trong [B15](../notebooks/baselines/b15_e_target_policy.ipynb), đã kiểm chứng GPU: Tetrads tăng 4,093 điểm GuitarSet nhưng giảm 0,961 điểm SWD. Backoff vẫn là candidate có đánh đổi theo corpus; xem kết quả và giới hạn EOS trong tài liệu.

[B4 xác nhận frontend đã kiểm chứng](baselines/FRONTEND_REPEAT_INSTRUCTION-VIE.md#kết-quả-gpu-đã-kiểm-chứng--7122026), chạy bằng [b12](../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb), kết hợp seed lịch sử 20261119 với hai seed mới. Mean Tetrads selected của F tăng +2,70/+6,36 điểm trên GuitarSet/SWD, tăng 3/3 seed ở mỗi corpus. E tăng mean +1,64/+0,99 điểm nhưng chỉ tăng ở 2/3 seed mỗi corpus và còn yếu. Đây là kết quả mixture trên development validation đã dùng nhiều lần; chưa thêm corpus hay làm student.

[English](../README.md) · **Tiếng Việt**

Hệ thống phân tích bản thu để tạo hai dòng thời gian độc lập cho người luyện nhạc: hợp âm và ranh giới giữa các phần của bài. Đã có báo cáo P0 và các thí nghiệm thăm dò F/E. Công việc hiện tại chuyển sang Stage B: baseline từ literature và khả năng khái quát giữa các corpus. [Model Architecture Plan v1.2 ban đầu, mục 7 và 13](https://drive.google.com/file/d/1gmz-JaN6I_5oCi65DYxmTpX5nlbG2_tO/view)

## Khởi động trên Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Chọn interpreter trong `.venv` ở IDE. Đặt annotation chi tiết và Chordino features của McGill Billboard trong `data/raw/`. Khi chuyển lên Kaggle, truyền đường dẫn dữ liệu và đầu ra qua cấu hình để dùng lại cùng mã nguồn.

## Chạy P0 trên một bản thu

Từ thư mục gốc, chạy `python -m acr.data.billboard.audit 0003 --output runs/p0-0003` hoặc mở [notebook kiểm tra](../notebooks/p0/00_data_audit.ipynb) trong Jupyter. Lệnh Python chỉ dùng thư viện chuẩn. Demo đọc một bản thu trực tiếp trong các gói chính thức. Xem [hướng dẫn P0](p0/P0_INSTRUCTION.md) để tải dữ liệu và chạy toàn bộ corpus.

Mở `timeline.svg` trong thư mục đầu ra để xem phạm vi các khoảng nhãn và frame. `frames.csv` giữ đủ 24 giá trị chroma và gán nhãn theo timestamp, tính cả đầu khoảng và loại cuối khoảng. Nhãn trống là frame ngoài vùng chú giải. `N` là nhãn đã chú giải cho đoạn không có hợp âm. Số liệu tổng hợp nằm trong `summary.json`.

Đã hoàn tất P0 trên CPU cho toàn bộ corpus. Xem [báo cáo P0](p0/P0_REPORT.md) để kiểm tra nguồn dữ liệu, tiêu chí loại, bộ nhãn và lệnh chạy lại. P1 sẽ dùng [danh sách chia tập đã cố định](../splits/billboard-v1.csv).

## Huấn luyện P1

Đã kiểm chứng baseline đầu tiên trên Kaggle, đạt 57,11% frame hợp âm đúng trên validation. Xem [báo cáo P1](p1/P1_REPORT.md) để đọc kết quả và hạn chế với hợp âm hiếm. Xem [hướng dẫn P1](p1/P1_INSTRUCTION.md) và [notebook Kaggle](../notebooks/p1/01_teacher_f.ipynb). Dùng tên thư mục mới trong `runs/` cho mỗi lần chạy.

## P2 · Event teacher với biên chuẩn

Đã có teacher E và mốc so sánh F cố định. Xem [hướng dẫn P2](p2/P2_INSTRUCTION.md), [báo cáo P2](p2/P2_REPORT.md) và [notebook](../notebooks/p2/billboard/02_teacher_e_oracle.ipynb). Đã kiểm chứng ba seed P2: E natural đạt trung bình 63,33% event accuracy; mixture 25% đạt 60,58% accuracy và 7,88% rare macro recall với biên chuẩn. Báo cáo ghi rõ giới hạn precision và số bài hỗ trợ.

## Stage B hiện tại · Literature baselines và khái quát giữa các corpus

Hướng baseline mới được tách khỏi lịch sử thí nghiệm oracle event P2. Xem [kế hoạch Stage B](baselines/BASELINE_AND_CORPUS_PLAN.md), [đánh giá baseline](baselines/FRAME_EVENT_BASELINE_REVIEW.md) và [nhật ký nghiên cứu](baselines/BASELINE_RESEARCH_LOG.md). B0 chốt protocol và tính tương thích, B1 đánh giá riêng từng corpus, B2 kiểm tra chuyển corpus và train đa corpus, B3 tổng hợp chính sách teacher. Giữ lại dữ liệu, code, checkpoint và kết quả âm; reset kế hoạch không làm mất lịch sử sử dụng validation. P3/student trong kế hoạch gốc vẫn là các mốc riêng và chưa được hoàn thành bởi việc tổ chức lại này.

Đã kiểm tra tương thích cục bộ cho BTC của tác giả và template TE-DS. Xem [hướng dẫn B0 BTC](baselines/B0_BTC_INSTRUCTION.md) và [hướng dẫn B0 TE-DS](baselines/B0_TE_DS_INSTRUCTION.md) để đọc kiểm chứng source, vocabulary và khả năng học trên các đoạn train nhỏ. [Giao thức BTC B1](baselines/B1_BTC_PROTOCOL.md) và [hướng dẫn B1](baselines/B1_BTC_INSTRUCTION.md) mô tả [notebook Kaggle b01 đã triển khai](../notebooks/baselines/b01_btc_guitarset.ipynb). Đã kiểm chứng lượt screening đầu tiên trên T4: **17,89% Tetrads validation**, thấp hơn TCN trước đây với ngân sách tối ưu khác nhau. Xem [kết quả B1](baselines/B1_BTC_RESULTS.md) trước khi chạy tiếp. TE-DS dùng quy tắc tự sinh chuỗi đã điều chỉnh; admission, fitting và kết quả event B1 đầu tiên được ghi bên dưới.

[B1.1, BTC global batch 16](baselines/B1_1_BTC_OPTIMIZATION.md), dùng [b02_btc_guitarset_batch16.ipynb](../notebooks/baselines/b02_btc_guitarset_batch16.ipynb), đã được kiểm chứng trên Kaggle: **24,08% Tetrads validation và 39,22% Tetrads train**, tăng 6,20 điểm phần trăm validation so với batch 128 trên một seed. Hai lượt BTC có cùng đầu vào GuitarSet và trọng số khởi tạo. Kết quả gần TCN GuitarSet trước đây đạt 24,45%, với kiến trúc/ngân sách tối ưu khác nhau, và là cơ sở cho bước xác nhận B1.2 bên dưới. b01 vẫn là cấu hình gốc.

[B1.2 xác nhận bằng các cặp seed](baselines/B1_2_BTC_SEED_REPEATS.md), dùng [b03_btc_guitarset_seed_repeat.ipynb](../notebooks/baselines/b03_btc_guitarset_seed_repeat.ipynb), đã được kiểm chứng: batch 16 tăng Tetrads ở cả hai seed mới, trung bình **25,00% so với 17,32%** (+7,68 điểm phần trăm). Tổng hợp mô tả ba seed đạt **24,70% ± 0,53 điểm**, gần TCN GuitarSet trước đây đạt 24,67%. Giữ batch 16 làm công thức BTC hiện tại; chưa hoàn tất việc đánh giá teacher cuối cùng hay bổ sung corpus audio thứ hai; kết quả baseline event được ghi bên dưới.

[B0.1 kiểm tra dữ liệu cho TE-DS](baselines/B0_1_TE_DS_ADMISSION.md) đã xét toàn bộ 500 crop GuitarSet của split development. Giao diện 289 token có unknown giữ được **99,70% thời lượng train**, so với 20,44% nếu lọc bằng template 288 token, và đã qua kiểm tra audio thật/model gốc. Checkpoint 288 token trước đây vẫn replay đúng. Đường chạy B1 cho event và kết quả đầu tiên đã được ghi bên dưới.

[Lượt SWD riêng đã được kiểm chứng](baselines/SWD_CORPUS_ADMISSION.md#verified-swd-result), chạy bằng [b06_swd_fe.ipynb](../notebooks/baselines/b06_swd_fe.ipynb), đạt **47,32% Tetrads với BTC/F và 19,51% với TE-DS/E**. Fold 0 gom theo tác phẩm (38 bản thu train / 10 validation), seed 20261119. BTC chọn/dừng ở epoch 37/47; TE-DS ở 93/103. E vẫn chấm đủ 66 crop audio, kể cả hai crop không mã hóa được target. Replay CPU khớp toàn bộ dự đoán frame và chuỗi token event. Giữ cả kết quả E/chord phức tạp còn yếu; đây chưa phải kết quả five-fold, multi-corpus hay teacher cuối cùng.

[Chẩn đoán E và so sánh LR đã kiểm chứng](baselines/TE_DS_SWD_DIAGNOSTIC.md#verified-paired-gpu-result) giữ nguyên control 1e-5 chưa đạt gate (3/4 chuỗi train đúng ở 300 updates). Trong [b07](../notebooks/baselines/b07_ted_swd_long_fit_lr.ipynb), LR 3e-5 đạt **4/4 tại lần kiểm tra đạt đầu tiên ở update 125**, với cùng bốn crop và trọng số khởi tạo mới giống nhau. Replay CPU khớp cả hai checkpoint GPU. [Kết quả full-corpus b08 có đối chứng](baselines/TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) không cải thiện: LR 3e-5 đạt **17,20% Tetrads validation so với 19,51%** của 1e-5, dù token CE được chọn giảm nhẹ. Giữ control full-SWD ban đầu; học thuộc tốt hơn trên tập nhỏ chưa chứng minh khả năng tổng quát hóa.

[B0.2 fitting có unknown](baselines/B0_2_TE_DS_UNKNOWN_FIT.md) đã sinh đúng cả hai chuỗi ở update 70; checkpoint template cũ vẫn replay đúng. Cấu hình và kết quả GPU B1 event đầu tiên đã được ghi bên dưới.

[Kết quả B1 event TE-DS](baselines/B1_TE_DS_RESULTS.md) đã được kiểm chứng: **19,53% Tetrads validation**, so với BTC batch 16 cùng seed đạt 24,08%. Cả 100 crop validation kết thúc tự nhiên. Lượt train chạm giới hạn 100 epoch khi token CE vẫn giảm, chưa hết patience. Giữ kết quả này làm baseline và kiểm tra ngân sách/source-fit cùng hiện tượng gộp đoạn quá dài trước khi chốt teacher hoặc lặp nguyên cấu hình. [b04](../notebooks/baselines/b04_ted_guitarset.ipynb) vẫn giữ điều kiện gốc.

[Kết quả B1.1 TE-DS](baselines/B1_1_TE_DS_BUDGET.md#verified-gpu-result) đã được kiểm chứng: **23,04% Tetrads validation**, tăng 3,52 điểm so với mốc 100 tái lập chính xác. CE chọn epoch 128; early stopping dừng ở 138 nên chưa tới 200/300. Kết quả còn thấp hơn BTC batch 16 cùng seed (24,08%) và mới là ứng viên event trên một seed. [b05](../notebooks/baselines/b05_ted_budget300.ipynb) giữ nguyên điều kiện này.

[B2 inference chéo corpus với checkpoint cố định](baselines/B2_CROSS_CORPUS.md) đã được kiểm chứng cho cả hai hướng, seed 20261119. GuitarSet→SWD đạt **22,29% Tetrads với BTC/F và 4,46% với TE-DS/E**; SWD→GuitarSet đạt **17,42% và 1,95%**. Các ô cùng corpus giữ mức 24,08/23,04% trên GuitarSet và 47,32/19,51% trên SWD. E dự đoán quá ít lần đổi hợp âm khi chuyển miền. Không train hay fit normalization trên corpus đích; đây vẫn là validation đã dùng nhiều lần, và tài liệu ghi rõ sai khác một frame BTC giữa CPU/GPU. Thí nghiệm train trộn nguồn cần được khai báo riêng; chưa có bằng chứng việc trộn sẽ cải thiện.

[Train trộn nguồn B2](baselines/B2_MIXTURE_INSTRUCTION.md) đã được triển khai trong [b09_fe_multicorpus.ipynb](../notebooks/baselines/b09_fe_multicorpus.ipynb). Notebook chuẩn bị tám lượt train mới, seed 20261119: GuitarSet-only, SWD-only, mix 50/50 và mix gấp đôi ngân sách cho mỗi model. BTC chạy 2.000/4.000 updates; TE-DS chạy 1.800/3.600. Không dùng early stopping. Mọi nhánh chọn checkpoint bằng cả hai validation và báo riêng kết quả checkpoint được chọn/cuối ngân sách trên từng corpus. [Kết quả GPU đã kiểm chứng](baselines/B2_MIXTURE_INSTRUCTION.md#verified-gpu-results): F mix B đạt 23,44/48,57% Tetrads trên GuitarSet/SWD, so với đối chứng native 22,20/48,60%; E mix B đạt 8,33/16,46%, so với 10,23/17,25%. Nhánh gấp đôi ngân sách tăng cả lượng tiếp xúc và compute; BTC không khớp tuyệt đối hai quỹ đạo ở ngân sách đầu. Giữ rõ kết quả checkpoint được chọn/cuối lượt và kết quả E chưa cải thiện. Các lượt cũ dùng early stopping chỉ là tham khảo, không phải đối chứng cùng ngân sách.

[B3: agreement theo thành phần](baselines/B3_COMPONENT_AGREEMENT.md) đã được đo trên cặp mix-B cố định, không train thêm. Trên GuitarSet, agreement Triad tăng coverage đủ nhãn tham chiếu từ 12,65% lên 21,82%, precision giảm 97,06%→93,32%. Agreement Extension trên SWD chủ yếu là `none` và không có lợi thế precision–coverage so với F-only. Chưa có nhãn chord hiếm hoàn chỉnh được nhận đúng qua agreement. Đây là chẩn đoán partial label theo thời lượng, chưa phải confidence đã calibration hay kết quả student.

[Chẩn đoán teacher E sau train trộn nguồn](baselines/TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md) tiếp tục nghiên cứu teacher trước khi chạy student. E sinh một đoạn X duy nhất cho 72/100 crop validation GuitarSet, trong khi chỉ mười nhãn đích toàn X. Root đầu tiên đi sai vào nhánh X ở 49/70 crop có chord đầu hợp lệ, khi chưa có lịch sử chord dự đoán. Ngay khi cấp lịch sử nhãn đúng, E vẫn chọn EOS sớm ở 60,36%/46,27% vị trí cần sinh onset tiếp trên GuitarSet/SWD. Phân tích chỉ đọc này tách điểm yếu phân loại ban đầu và tiếp tục chuỗi, giữ nguyên các model gốc.

Bản thuyết trình teacher đã được chốt trong [báo cáo F/E tiếng Việt](baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md), [bản tiếng Anh](baselines/teacher-review/TEACHER_F_E_REPORT.md) và [đối chiếu bài báo](baselines/teacher-review/LITERATURE_COMPARISON.md). [Đối chứng E cuối đã kiểm chứng](baselines/TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026): CE và free-running Tetrads cùng chọn trạng thái update 1.800, Tetrads GuitarSet/SWD 8,33%/16,46%, tăng 0,00 điểm. Các trạng thái tại mốc quan sát và output selected tái lập chính xác E mixture cũ; các điểm yếu của teacher vẫn còn. Kết thúc các lượt teacher trước buổi báo cáo; student supervision/KD bắt đầu sau buổi thuyết trình.

[Bản thảo student supervision/KD tiếng Việt](student/STUDENT_SUPERVISION_DRAFT-VIE.md), kèm [bản tiếng Anh](student/STUDENT_SUPERVISION_DRAFT.md), đề xuất compact BTC, pilot supervised/F soft KD, rồi đối chứng hard supervision F-only/whole-chord/component agreement. Tách compression khỏi nghiên cứu label-budget SSL sau này và giữ rõ các điểm yếu teacher. Đây chỉ là bản thảo thảo luận; chưa thêm code/config student, nhãn transfer hoặc lượt train.

## Bố cục

| Đường dẫn | Nội dung |
|---|---|
| `docs/` | Hướng dẫn và báo cáo bằng Markdown. |
| `reports/p0/` | Các bảng và số liệu P0 đã chốt, lưu trên Git. |
| `src/acr/` | Reader, căn thời gian, ánh xạ nhãn, mô hình và đánh giá. Thêm từng module khi đến mốc tương ứng. |
| `src/acr/data/`, `models/`, `training/`, `evaluation/` | Tách reader/dataset, kiến trúc model, vòng tối ưu và phần đánh giá theo trách nhiệm. |
| `src/acr/experiments/<id>/` | Mỗi thí nghiệm đang mở là một package, chạy bằng `python -m acr.experiments.<id>.<cmd>`. Code của thí nghiệm đã đóng nằm ở tag `legacy/pre-refactor-2026-12-11`; xem [sổ đăng ký thí nghiệm](EXPERIMENTS.md). |
| `notebooks/p0/`, `p1/`, `p2/` | Notebook theo giai đoạn/corpus, gọi module chung thay vì sao chép implementation. |
| `notebooks/baselines/` | Thí nghiệm Stage B, bắt đầu bằng notebook BTC trên GuitarSet. |
| `configs/p1/`, `p2/`, `baselines/`, `splits/` | Cấu hình chia theo giai đoạn; manifest bài hát/người chơi cố định vẫn ở splits. |
| `data/raw/`, `data/processed/` | Dữ liệu gốc và cache cục bộ. |
| `runs/<run_id>/` | Cấu hình, Git commit, phiên bản dữ liệu, metrics, hình và checkpoint của một lần chạy. |

Xem [hướng dẫn cấu trúc](architecture/PROJECT_STRUCTURE.md) để biết trách nhiệm từng module, đường dẫn mới và cách kiểm tra notebook. Sau khi cài, chạy lệnh từ thư mục gốc, ví dụ `python -m acr.experiments.step0.run --help`. Mỗi notebook ghim vào git tag mà nó chạy (`REVISION`); [sổ đăng ký thí nghiệm](EXPERIMENTS.md) liệt kê thí nghiệm, tag và revision. Cần import notebook mới vào Kaggle; draft cũ còn pull `main` phải được cập nhật. Metadata và checkpoint của các lượt cũ được giữ nguyên lịch sử.

Cell setup Kaggle cũng kích hoạt đường dẫn source trong kernel đang chạy sau khi cài editable. Nếu draft cũ báo `No module named acr`, xem [cách sửa import trong kernel](baselines/B1_BTC_INSTRUCTION.md#fixing-a-missing-acr-import-in-an-existing-draft).

## Các mốc triển khai

1. **P0 · Kiểm dữ liệu.** Ghép annotation với `bothchroma.csv` theo recording ID và timestamp trên một bản thu. Vẽ timeline để kiểm tra căn chỉnh trước khi chạy toàn bộ corpus. Gom các bản trùng theo bài, cố định split, rồi đếm số event, thời lượng và số bài độc lập của từng quality trên train trước augmentation. Dùng kết quả để chốt vocabulary và tiêu chí hiếm.
2. **P1 · Frame teacher F.** Huấn luyện TCN nhỏ để overfit vài bài train nhằm kiểm tra pipeline. Sau đó train trên phần có nhãn và đánh giá trên bài validation chưa thấy. Lưu điểm theo quality, support, timeline, thời gian chạy và bộ nhớ.
3. **P2 · Event teacher E với biên chuẩn.** Huấn luyện E với trọng số riêng, lấy trung bình hidden features trong từng khoảng chuẩn. Khi đánh giá, gộp xác suất của F trên cùng khoảng với E. Đếm bốn trường hợp cả hai đúng, chỉ F đúng, chỉ E đúng, cả hai sai theo quality và thành phần hợp âm.
4. **P3 · Biên dự đoán.** Huấn luyện boundary head của E. Lặp lại so sánh theo quy tắc ghép event đã cố định và đo mức suy giảm so với P2.
5. **Student.** So sánh S0 (chỉ nhãn người), S1 (một teacher), S2 (hai teacher đồng thuận toàn hợp âm), S3 (đồng thuận từng thành phần). Giữ cố định ngân sách nhãn, tập dữ liệu và năng lực student. Chỉ số chính là macro event recall trên các quality hiếm, chấm đúng toàn hợp âm. S4 selective KD và thay encoder là thí nghiệm tùy chọn.

Nhánh MSA tạo các đoạn luyện tập độc lập với biên đổi hợp âm. Demo ghi rõ mỗi timeline lấy từ annotation hay dự đoán.

## Commit theo bước

Mỗi commit có một mục đích có thể kiểm tra. Ví dụ: `[DOCS] document the Billboard split protocol`, `[FEAT] align Billboard features for one recording`, `[FIX] handle the final chord interval`. Ghi lại mã commit cho mỗi lần chạy thí nghiệm.

## Ngôn ngữ tài liệu

Tiếng Anh là ngôn ngữ chính của dự án. Đặt tài liệu mới trong `docs/`, nhóm theo chủ đề khi cần. Bản dịch tiếng Việt dùng hậu tố `-VIE.md` và liên kết về bản tiếng Anh. Cập nhật hai bản README trong cùng commit khi hướng dẫn hoặc kế hoạch thay đổi.


Theo yêu cầu mới, [B20 warmup encoder E](baselines/E_ENCODER_WARMUP-VIE.md) chạy trước student: hai E mới trên NNLS24 Billboard/GuitarSet/SWD giữ nguyên, prefix 400 updates CE chuỗi so với CE frame chỉ encoder, rồi cùng 1.800 updates chuỗi. [Notebook session mới](../notebooks/baselines/b20_e_encoder_warmup.ipynb) tự chuẩn bị data, không cần ZIP Input cũ. Kết quả GPU [đã kiểm chứng](baselines/E_ENCODER_WARMUP-VIE.md#kết-quả-gpu-đã-kiểm-chứng--09122026): Billboard/SWD Tetrads +1,13/+1,33 điểm, GuitarSet −1,08; Billboard boundary F1 8,00% → 4,41%. Screen trượt; dừng nhánh E, giữ cặp frozen và quay về thiết kế protocol student. Không nâng checkpoint B20 thành teacher chính.


[B21 teacher E′ boundary-aware](baselines/E_SEGMENTAL-VIE.md) đã kiểm chứng: Billboard Tetrads frame-flat / span-flat / span-factor **50,50 / 48,25 / 44,96%**, boundary F1 cuối **32,62 / 39,67 / 38,58%**. Pooling đổi recognition lấy timing; factorization chưa giúp. Hai candidate đều trượt rule đã khóa; đóng screen B21, không promote/tự chạy lại. [Audit](../reports/baselines/e-segmental/result-verification.json), [notebook tái lập](../notebooks/baselines/b21_e_segmental.ipynb). [Qualification E frozen](student/E_SELECTOR_QUALIFICATION-VIE.md) sau đó đã xong: mean useful-mass gain+0,488 điểm, interval mô tả95%[+0,276;+0,710], chưa đạt cost gate+1 điểm gốc. Hoãn selective training; đề xuất tiếp là cùng student đối chứng human-only, human+F, human+E, human+F+E, chưa cần mở thêm tối ưu teacher. Pilot [S1](student/S1_INSTRUCTION-VIE.md) đã implementation và smoke local; training CUDA full còn chờ.


Implementation student bắt đầu ở [S1 hard transfer](student/S1_INSTRUCTION-VIE.md): cùng architecture BTC nhỏ, bốn control human/F/E/FE, target B13 frozen tạo mới **chỉ train**, mọi arm có annotation CE. [Notebook Kaggle](../notebooks/student/s01_hard_transfer.ipynb), Dataset Input một gói an toàn `s1-frozen-fe-teachers-v1.zip` hoặc folder tự giải nén; không upload results ZIP gốc có tên file chứa `#`. Full:một seed,2000updates/arm, không early stopping, selection operational Billboard;49 test liên quan và smoke CPU thật qua. Student401.578 parameters. [Receipt](../reports/student/s1-hard-transfer/setup-verification.json). Output S1 full đã audit: human/F/E/FE đạt Billboard Tetrads **46,606/46,752/46,343/46,567%**, FE trượt screen. [Audit](../reports/student/s1-hard-transfer/result-verification.json), 56 test liên quan qua. Chưa có lợi ích hai teacher/soft KD/independent test; bước đề xuất là so supervision E21 không train trước khi cân nhắc protocol student mới.
