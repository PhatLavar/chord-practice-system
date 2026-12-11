# Lỗi B17 còn lại: thành phần chord và vị trí đổi hợp âm

[English](B17_ERROR_ANALYSIS.md) · [Phân tích dạng JSON](../../reports/baselines/e-augmentation/b17-error-analysis.json) · [Kết quả B17](E_EOS_REVIEW-VIE.md#kết-quả-b17-đã-kiểm-chứng--8122026)

Trạng thái 8/12/2026: chỉ phân tích output đã lưu. Không trích feature, forward checkpoint, sửa decoder/model, train hoặc tạo notebook.

## Phương pháp và mẫu số

[Tool chỉ đọc](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/analyze_eos_errors.py) kiểm hash ZIP B17/B16 với audit đã có, align LAB dự đoán với detailed reference gốc. Chia thời lượng **chỉ trên chord reference được strict mapper hỗ trợ** theo thứ tự không trùng nhau: dự đoán X, N, sai root, đúng root/sai triad, đúng root+triad/sai extension, hoặc đúng cả thành phần. Nhóm trước ưu tiên; khi root sai thì chưa đếm thêm quality sai. Reference OOV/N/X được giữ riêng trong report, không âm thầm loại khỏi toàn phân tích.

Thời lượng reference được hỗ trợ là **1.165,523 giây GuitarSet / 1.449,469 giây SWD**. Mẫu số này khác metric raw reference chính thức: tỷ lệ đúng thành phần bên dưới **không phải Tetrads**, không dùng thay điểm đó. Boundary sai cũng có thể tạo overlap sai root/quality; đây chưa phải phân rã nguyên nhân độc lập.

| Cấu hình / corpus | Dự đoán X | Sai root | Đúng root, sai triad | Đúng root/triad, sai extension | Đúng thành phần |
|---|---:|---:|---:|---:|---:|
| Strict 0 / GuitarSet | 44,45% | 33,51% | 0,86% | 3,09% | 18,08% |
| Strict 0,5 / GuitarSet | 38,18% | 38,08% | 1,33% | 3,70% | 18,71% |
| Backoff 0 / GuitarSet | 7,63% | 57,53% | 2,91% | 8,21% | 23,72% |
| Backoff 1 / GuitarSet | 8,34% | 55,26% | 3,63% | 6,89% | 25,88% |
| Strict 0 / SWD | 9,05% | 57,57% | 9,26% | 3,69% | 20,43% |
| Strict 0,5 / SWD | 5,90% | 57,15% | 10,30% | 4,30% | 22,35% |
| Backoff 0 / SWD | 4,28% | 62,41% | 9,46% | 4,60% | 19,26% |
| Backoff 1 / SWD | 3,85% | 60,99% | 10,55% | 4,65% | 19,95% |

Thời lượng dự đoán N bằng zero ở các cấu hình này; làm tròn có thể khiến tổng khác 100%. Report JSON giữ cả 12 cấu hình, gồm các alpha còn lại. Backoff giảm X GuitarSet nhưng không chuyển hết phần đó thành chord đúng. Sau sửa EOS, sai root trên timeline là nhóm lớn nhất cả hai corpus. Chưa thể kết luận chỉ cần sửa architecture root hoặc extension không quan trọng.

## Quality khi root đã đúng

Với backoff alpha 1, quality sai ở **28,89% GuitarSet / 43,24% SWD trong thời lượng supported có root đúng**. GuitarSet có maj7→maj 23,12 giây, maj→7 22,57 giây, maj6→maj 13,78 giây, min7→min 8,96 giây. SWD có min→maj 70,12 giây, 7→maj 52,42 giây, min→7 31,72 giây. Đây là số giây conditional, chưa phải recall chuẩn hóa từng quality hoặc số event độc lập. Quality vẫn yếu dù bị che bởi nhóm root sai trong partition ưu tiên root.

Diagnostic first-root B16 cung cấp bằng chứng riêng: backoff chỉ đúng 36/70 crop GuitarSet và 17/50 SWD bắt đầu bằng chord đã biết, khi chưa có chord history tự dự đoán. Vì vậy continuation tự hồi quy không giải thích hết recognition yếu. Đây là probe đầu crop, không dùng thay accuracy root theo thời lượng ở bảng trên.

## Vị trí boundary

Ghép boundary nội bộ của timeline toàn bài đã merge, bỏ đầu/cuối bài, theo thứ tự một-một trong ±0,1/0,2/0,5 giây. Reference merge theo raw label giống segmentation trước, gồm cả chuyển X/gap. Matching bỏ qua chord identity, tối đa số cặp trong tolerance trên chuỗi thời gian; không tối thiểu hóa tổng sai lệch thời gian. Không sửa nhãn/onset. Bảng sau dùng **±0,2 giây**:

| Cấu hình / corpus | Precision boundary | Recall boundary | Reference bỏ lỡ | Dự đoán dư |
|---|---:|---:|---:|---:|
| Strict 0 / GuitarSet | 35,11% | 11,69% | 597 | 146 |
| Strict 0,5 / GuitarSet | 35,00% | 13,46% | 585 | 169 |
| Backoff 0 / GuitarSet | 35,99% | 20,71% | 536 | 249 |
| Backoff 1 / GuitarSet | 36,55% | 24,11% | 513 | 283 |
| Strict 0 / SWD | 20,75% | 9,60% | 725 | 294 |
| Strict 0,5 / SWD | 21,38% | 10,85% | 715 | 320 |
| Backoff 0 / SWD | 19,56% | 9,98% | 722 | 329 |
| Backoff 1 / SWD | 20,31% | 11,60% | 709 | 365 |

Reference có 676/802 boundary nội bộ GuitarSet/SWD. Backoff alpha 1 dự đoán 446/458 boundary; 36/49 nằm đúng mép crop. Nới tolerance ±0,5 giây, recall đạt 31,80%/23,82% nhưng vẫn thấp. Sinh thêm event vừa khôi phục một số boundary vừa thêm thay đổi không khớp. Metric tolerance này khác over/undersegmentation theo thời lượng; cả hai chưa phải điểm benchmark ngoài.

## Quyết định nghiên cứu

EOS penalty là đối chứng decoding phụ hữu ích, chưa đủ làm teacher tốt. Bằng chứng còn chỉ ra cả yếu classification root/quality và localization boundary, chưa cô lập một nguyên nhân duy nhất. Không mở grid penalty hoặc mặc định loss stopping-aware sẽ sửa hết accuracy.

Bước **thiết kế** tiếp nên so dự đoán root/quality trên train và development với prefix đúng, chia rõ support/nguồn, trước khi chọn objective hay encoder mới. Nó giúp tách chưa fit được với tổng quát hóa yếu rõ hơn điểm tự sinh tổng hợp. Nếu làm oracle/condition theo boundary sau này phải ghi rõ, không thay audio-to-chord evaluation. Chưa triển khai/chạy probe tiếp đó ở lượt này; không cần Kaggle mới cho phân tích hiện tại. Đây vẫn là một seed/development đã dùng nhiều lần.

Chạy lại bằng `python tools/analyze_eos_errors.py` khi có ZIP B17/B16 gốc và audit tương ứng. Giữ report hoàn tất trước khi chạy lại, bật Python assertion. Tool tự kiểm ví dụ mapping và ghép boundary một-một trước khi phân tích đầy đủ.

Đã hoàn tất [thiết kế probe train/development khớp support](E_COMPONENT_PROBE_PLAN-VIE.md) và manifest; chưa triển khai model inference/notebook.
