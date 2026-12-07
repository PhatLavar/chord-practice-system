# Bước sau B6: kiểm tra nhãn E và thiết kế đối chứng

[English](E_TARGET_POLICY_PLAN.md) · [Kết quả B14](E_AUGMENTATION_INSTRUCTION-VIE.md#kết-quả-b14-đã-kiểm-chứng--7122026) · [Audit dạng JSON](../../reports/baselines/e-augmentation/target-policy-audit.json)

Trạng thái ngày 7/12/2026: **đã triển khai và kiểm tra local; chờ chạy GPU Kaggle đầy đủ**. Dùng [notebook B15](../../notebooks/baselines/b15_e_target_policy.ipynb). Adapter strict/backoff dùng riêng, không sửa annotation gốc hoặc policy của notebook lịch sử.

## Đã xác nhận điều gì?

B14 tăng EOS sớm khi có gold prefix trên cả hai corpus/representation; chroma augmentation tăng Tetrads SWD nhưng giảm GuitarSet. Điều này chưa xác định nhãn là nguyên nhân, cũng chưa loại trừ vấn đề recipe/optimization/domain. Ta xét nhãn trước vì đã thấy khác biệt cụ thể có thể đối chứng mà chưa cần đổi architecture hoặc thêm corpus.

[Paper, mục 2.2 và 3.1](https://arxiv.org/html/2604.24386v1) dùng 14 quality, N/X riêng, 289 token SPLIT và lưới 0,1 giây. Phần chữ chưa quy định đủ cách xử lý mọi nốt thêm/bớt. Giao diện 289 token hiện tại theo vocabulary đó, chưa chứng minh preprocessing giống paper.

[Loader công khai tại commit đã pin](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py#L49) lấy root bằng `mir_eval.chord.encode`, quality bằng `split(..., reduce_extended_chords=True)`; phần degree modification và bass trả về không đi vào quality token. Template này có 288 token, xử lý riêng N nhưng chưa có đầy đủ policy X/quality ngoài vocabulary. Vì vậy có cơ sở nói code dùng base-quality, chưa thể gọi đây là mapper chính xác của paper. Audit kiểm tra SHA loader với [pin có sẵn](../../reports/baselines/ted-source.json).

[Mapper nghiêm ngặt hiện tại](../../src/acr/data/guitarset/labels.py) giữ tập nốt sau thêm/bớt, gộp bậc theo pitch class rồi xét tương đương chính xác với 14 template. Bass vốn đã không nằm trong output task. Tập nốt không khớp thành X; khoảng annotation thiếu vẫn X. Ví dụ `C:7(*5)` hiện là X, còn base-quality cho `C:7`. Ngược lại, `C:maj(*3,2)` tương đương chính xác `C:sus2`, nhưng lấy base vô điều kiện sẽ cho `C:maj`.

Một rủi ro khác là SWD dùng nhiều nhãn normalized dạng danh sách bậc, như `C:(3,5)`. Mapper hiện tại nhận C major; tên base-quality lại rỗng. Nếu chỉ lấy base và đổi unsupported thành X thì **100% thời lượng annotation SWD thành X**. Đây là projection không hợp cách viết nhãn, không phải SWD thiếu thông tin âm nhạc hoặc annotation sai.

## Candidate đề xuất: giữ exact, chỉ backoff từ X

Khi triển khai thí nghiệm riêng sau này, giữ symbol gốc và dùng luật:

1. Nhãn strict đã nhận biết được và N giữ nguyên, kể cả cách viết explicit degrees. Không đổi sus/chord mở rộng đã khớp sang base khác.
2. Chỉ với chord annotation đang thành strict X, parse root và base-quality đã giảm extended chord. Nếu quality thuộc cùng 14 loại và root hợp lệ, đề xuất root/quality đó. Chỉ nhánh backoff này bỏ qua degree modification.
3. Explicit X, khoảng annotation thiếu và base-quality ngoài vocabulary vẫn X. Cú pháp lỗi phải báo lỗi; không chuyển thành N, không đoán template gần nhất hoặc quality phổ biến.
4. Giữ thời gian interval/crop, token ID và grammar 289 hiện tại. Tiếp tục gộp các nhãn liên tiếp giống nhau theo luật cũ. Việc số event/token thay đổi là tác động của policy, phải báo cáo.

Đây là **policy backoff của project**, chưa phải bản sao code tác giả hoặc decomposition bảy thành phần. Với một số chord chi tiết, nó thay đổi target mà ta yêu cầu model học; giảm X chưa đồng nghĩa nhãn đúng hơn.

[Auditor chỉ đọc](../../tools/audit_e_target_policy.py) dùng reference/index control train/development của B14 đã kiểm chứng, kiểm tra hash loader, dựng lại strict target và tự kiểm các ví dụ/cú pháp lỗi. Không ghi cache và không đọc annotation player/test được bảo vệ. Bảng dưới tính trên thời lượng interval annotation, không gồm gap; đây chưa phải exposure crop hoặc accuracy model.

| Corpus/partition | Strict X | Backoff X | Số giây X→known |
|---|---:|---:|---:|
| GuitarSet train | 31,946% | 14,450% | 1.279,393 |
| GuitarSet development | 36,243% | 2,982% | 608,037 |
| SWD train | 10,115% | 10,115% | 0 |
| SWD development | 8,455% | 8,455% | 0 |

Backoff không thay nhãn đã được strict nhận biết. Nó bảo vệ 4,034 giây nhãn GuitarSet train mà base vô điều kiện sẽ đổi, cùng toàn bộ nhãn SWD đã nhận biết. Target SWD giữ nguyên; dự đoán SWD vẫn có thể đổi khi train trộn nguồn vì weights dùng chung.

## Cần kiểm soát thay đổi crop hợp lệ

| Corpus | Crop raw train/dev | Strict hợp lệ train/dev | Backoff hợp lệ train/dev | Giao hai tập train/dev |
|---|---:|---:|---:|---:|
| GuitarSet | 400 / 100 | 394 / 100 | 392 / 98 | 392 / 98 |
| SWD | 274 / 66 | 260 / 64 | 260 / 64 | 260 / 64 |

Hai tail crop GuitarSet train và hai development xuất hiện thêm event phân biệt, nhưng onset bị collapse hoặc ra ngoài clip sau lượng tử hóa 0,1 giây. Cả bốn là crop 1, dài 3,706394558 giây: `02_BN2-131-B_{comp,solo}` ở train và `05_BN2-131-B_{comp,solo}` ở development. Audit ghi geometry/lỗi cụ thể. Không dịch/xóa onset hoặc âm thầm dùng roster khác nhau.

Đối chứng đầu nên cố định **giao hai tập hợp lệ**: 392/260 slot train và 98/64 crop CE-development. Cả hai nhánh dùng cùng ID. Recognition và số đếm lỗi tự sinh vẫn xét **đủ 100/66 crop development gốc**, kể cả bốn crop không vào CE trên hai corpus. Chọn giao tập theo encodability trước train, không dựa vào dự đoán.

Trên tập chung, event target GuitarSet đổi 2.500→2.800 train, 600→756 CE-development; SWD giữ 3.445/814. Phải báo lượng token/event tăng. B14 control cũ chỉ là tham khảo lịch sử vì roster/CE pool khác; cần strict control mới.

## Thiết kế GPU giới hạn cho bước sau

Hai điều kiện **chroma TE-DS/E** khởi tạo mới: `strict_common` và `exact_then_base_common`. Giữ định nghĩa frontend waveform gốc/crop-first của B14, split, detailed raw reference, seed 20261119, full initialization giống nhau, architecture/grammar 289 token, optimizer/LR, 1.800 updates, global/microbatch 32/4 và source example 50/50. Ghép cặp lịch draw trên roster chung. Lượt này không thêm augmentation/data/balancing/pretraining/ngân sách hoặc train F.

Mỗi nhánh chọn minimum CE trung bình đều corpus đầu tiên, kiểm tra mỗi 100 updates trên cùng ID CE crop nhưng theo policy target riêng. Hai loss có objective khác nhau nên **không so trực tiếp CE để kết luận recognition tốt hơn**. Xuất cả selected/terminal. Số vị trí continuation có thể đổi do gộp nhãn, vì vậy báo mẫu số và thêm phân tích theo raw boundary chung; không coi hai tỷ lệ EOS là cùng tập vị trí.

Trước GPU cần test mapper/geometry/identity, roster/draw ghép cặp và smoke model thật cho từng nhánh. Reference/source phải có hash, policy/cache identity riêng; không ghi đè cache B14. ZIP trả về không có full feature array: chỉ reuse bank Kaggle còn giữ khi toàn bộ seal source/feature/context khớp, nếu không phải dựng lại frontend gốc. Tài liệu này chưa phải notebook chạy được.

Metric chính vẫn là **detailed raw-reference không đổi**: Root/MajMin/Triads/Tetrads theo thời lượng, support/recall từng quality và segmentation, báo riêng mỗi corpus. Giữ thời lượng X sinh ra, single-X crop, first-root, EOS sớm với gold prefix, exposure event/token, thời gian và memory. Điểm theo projected reference chỉ là phụ, phải ghi rõ; không thay metric chính hoặc so với điểm raw lịch sử.

Chỉ cân nhắc chọn candidate nếu raw-reference và diagnostic cùng hỗ trợ vai trò teacher, không che mất regression từng quality/corpus. Một seed chỉ mở đường xác nhận, chưa chốt teacher hoặc so thắng benchmark paper. Nếu giảm X nhưng recognition/continuation vẫn yếu, giữ kết quả âm và xét optimization/hành vi chuỗi trước khi thêm data. F auxiliary-data và student/KD vẫn là việc riêng.

Chạy lại audit chỉ đọc từ root khi có ZIP B14 gốc và checkout tác giả đúng pin:

```console
python tools/audit_e_target_policy.py
```

Report hoàn tất được bảo vệ khỏi ghi đè; giữ lại trước khi chạy lại. Không dùng Python `-O`. Audit xác nhận tính khả thi của mapping/exposure, chưa xác nhận model học tốt hoặc accuracy tăng.

## Chạy B15 trên Kaggle

Import `b15_e_target_policy.ipynb`, bật Internet và GPU T4, chạy lần lượt mọi cell. Cell setup pull main và activate `acr` trong kernel. Notebook tải đúng audio/source tác giả/NNLS đã pin như B14. Cache có sẵn chỉ reuse khi identity khớp; nếu khác sẽ báo lỗi. Phiên mới dựng lại bank B14. Hiện bước chuẩn bị còn tạo cả view augmented/CQT không dùng; train B15 chỉ đọc chroma gốc. Chi phí này thuộc preprocessing, không tăng exposure train.

Hai CPU profile/smoke hai update chạy trước hai GPU profile/train mới. Mỗi lượt full chạy 1.800 updates, một seed, không early stopping. Recognition giữ đủ crop development gốc, CE từng policy xét cùng ID crop hợp lệ. Config B14 cung cấp recipe frontend; runner riêng lưu protocol `b6-e-target-policy-paired-v1`, policy, thống kê target và roster train/CE trong identity. Không dùng weights control B14 cũ thay cho đối chứng mới.

Tải cả `b6-e-target-policy-seed20261119-results.zip` và `b6-e-target-policy-seed20261119-results-checkpoints.zip` vào `runs/imports/`. ZIP kết quả có dự đoán selected/terminal, reference gốc, snapshot source/metadata feature, history/exposure và diagnostic CPU selected trong summary. ZIP còn lại có đúng hai selected full checkpoint; không xuất feature array/audio/terminal weights. Export từ chối ghi đè archive hoặc input snapshot có sẵn; giữ output dở/lỗi và chọn run tag mới khi cần. Chưa có optimizer resume.

[Bằng chứng local](../../reports/baselines/e-augmentation/target-policy-setup.json) gắn source với smoke model thật và kiểm tra toàn bộ reference gốc. Bốn test tập trung xét giữ nhãn hợp lệ, gap, mask chung và tách checkpoint/manifest ZIP. Static check biên dịch cell, kiểm CLI/link docs. Chưa có điểm GPU full local. Diagnostic hiện dùng event target riêng từng policy: mẫu số continuation khác nhau, chưa phải đối chiếu trên raw boundary chung đã đề xuất. Giữ giới hạn này khi đọc EOS; recognition theo detailed raw reference vẫn là metric chính.

Kiểm tra local cuối: **198 tests qua**, static check cho 32 notebook.
