# Bước sau B6: kiểm tra nhãn E và thiết kế đối chứng

[English](E_TARGET_POLICY_PLAN.md) · [Kết quả B14](E_AUGMENTATION_INSTRUCTION-VIE.md#kết-quả-b14-đã-kiểm-chứng--7122026) · [Audit dạng JSON](../../reports/baselines/e-augmentation/target-policy-audit.json)

Trạng thái ngày 7/12/2026: **đã nhận và kiểm chứng kết quả GPU; xem kết quả B15 bên dưới**. Dùng [notebook B15](../../notebooks/baselines/b15_e_target_policy.ipynb). Adapter strict/backoff dùng riêng, không sửa annotation gốc hoặc policy của notebook lịch sử.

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

[Auditor chỉ đọc](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/audit_e_target_policy.py) dùng reference/index control train/development của B14 đã kiểm chứng, kiểm tra hash loader, dựng lại strict target và tự kiểm các ví dụ/cú pháp lỗi. Không ghi cache và không đọc annotation player/test được bảo vệ. Bảng dưới tính trên thời lượng interval annotation, không gồm gap; đây chưa phải exposure crop hoặc accuracy model.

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

## Kết quả B15 đã kiểm chứng — 8/12/2026

Hai ZIP qua [artifact audit](../../reports/baselines/e-augmentation/target-policy-result.json), gắn revision `07ab7df`: CRC/path an toàn, manifest hash, source snapshot, target bank gốc/augment, eligibility chung strict/backoff, lịch draw/exposure/chọn checkpoint và hai selected state đều khớp. Chấm lại độc lập đủ **16 đầu ra smoke/full × policy × selected/terminal × corpus** từ token timeline và raw reference. Lượt review này chưa forward lại checkpoint hoặc replay số học toàn bộ probability gold-prefix; đã kiểm số đếm, mẫu số và liên kết checkpoint của diagnostic.

Hai lượt đều chọn update 1.800; selected/terminal cùng state và điểm. Đây là chạm ngân sách, không phải early stopping hoặc đã hội tụ. Strict train 743,58 giây, backoff 758,28 giây, tổng 25,03 phút; chưa gồm prep/profile/diagnostic CPU. Peak CUDA allocated memory đều 668.742.656 byte.

Tetrads selected theo thời lượng raw reference (%):

| Corpus | Strict | Backoff | Delta, điểm phần trăm |
|---|---:|---:|---:|
| GuitarSet | 11,860 | 15,952 | +4,093 |
| SWD | 19,198 | 18,237 | −0,961 |

Trung bình đều hai corpus tăng 1,566 điểm, không gộp số giây hai corpus. GuitarSet Root 16,707→29,843%, MajMin 22,007→34,273%, Triads 14,115→21,983%. SWD Root/MajMin/Triads tăng nhẹ nhưng Tetrads giảm. Như vậy lợi ích GuitarSet xuất hiện khi vẫn chấm detailed reference gốc, nhưng chưa tốt đồng đều. CE 2,3775 và 2,3514 thuộc objective khác nhau, không dùng nó để chứng minh recognition tốt hơn.

### X, continuation và đánh đổi quality

GuitarSet single-X crop giảm 38→13/100; thời lượng X dự đoán giảm 48,814→8,170%. Số đoạn dự đoán tăng 285→449 so với 736 đoạn reference; undersegmentation score tốt hơn 0,381→0,525 nhưng oversegmentation score xấu hơn 0,927→0,868 (score cao hơn tốt hơn). SWD single-X giảm 4→2/66 và thời lượng X 9,495→5,010%, song Tetrads giảm. Ít X chưa đủ để nhận chord hoàn chỉnh tốt hơn.

EOS sớm với gold prefix là GuitarSet 231/502 strict và 234/658 backoff. Mẫu số/vị trí event khác nhau, chưa chứng minh tốt hơn trên cùng quyết định continuation. SWD target giữ nguyên: 339/750→326/750 là cải thiện conditional nhỏ trong khi recognition Tetrads giảm. Probe first-known-root GuitarSet cũng đổi nhóm 70→94; không so tỷ lệ như lỗi ghép cặp. Chưa kết luận policy nhãn giải thích hết hoặc chữa được EOS.

Recall chord hoàn chỉnh GuitarSet major 28,63→36,70%, minor 26,60→36,75%, dominant-7 0→3,84%. SWD minor giảm 19,29→14,48%, major tăng 29,70→31,76%, dominant-7 giảm 11,06→10,16%. Min7/dim7/hdim7 có support nhưng vẫn chưa có thời lượng chord hoàn chỉnh đúng. Chưa giải quyết chord hiếm.

Hai policy đều nhận 28.800 example mỗi nguồn và cùng lịch slot draw. Token unit GuitarSet tăng 582.723→649.722; SWD giữ 1.168.644. Policy đổi cả mật độ supervision và tỷ lệ X. Phải giữ strict control mới này; không thay bằng điểm B14 khác roster.

Quyết định: giữ backoff là **candidate E có triển vọng trên GuitarSet**, strict làm tham chiếu ghép cặp, lưu rõ SWD giảm. Một seed/development đã dùng nhiều lần chưa chốt teacher hoặc so thắng paper. Trước sweep GPU/data mới, đề xuất kiểm checkpoint cố định với cùng strict prefix và cùng vị trí continuation, song song diagnostic theo policy riêng. Lượt import này chưa thực hiện bước đó; chưa train mới, thêm corpus hoặc student/KD.

Chạy lại audit bằng `python tools/verify_target_policy.py` khi ZIP gốc ở `runs/imports/`. Cần source revision được ghi và metadata source/data pinned local. Giữ report hoàn tất trước khi chạy lại; không dùng Python `-O`.

## Probe checkpoint cố định với strict prefix chung — 8/12/2026

[Probe CPU giới hạn](../../reports/baselines/e-augmentation/common-prefix-probe.json), chạy bằng [tool chỉ đọc](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/probe_target_policy.py), load hai selected checkpoint đã audit và dựng feature audio cho 12 crop development hợp lệ chung mỗi corpus. Chọn trước inference: sáu crop ID đầu theo thứ tự chữ ở mỗi nhóm strict first-root (chord đã biết hoặc X). Một số crop/comp-solo cùng bản thu xuất hiện nhiều lần; đây không phải mẫu bài độc lập hay ước lượng tỷ lệ toàn corpus. Hai model dùng cùng array chroma local, chuỗi strict token và vị trí continuation. Weights giữ nguyên, không gradient/optimizer/chọn lại checkpoint.

| Corpus | Vị trí continuation chung | EOS sớm strict | EOS sớm backoff | Backoff sửa được | Lỗi EOS mới |
|---|---:|---:|---:|---:|---:|
| GuitarSet | 38 | 22 | 18 | 4 | 0 |
| SWD | 191 | 103 | 101 | 2 | 0 |

Bảng đếm EOS top-1 sau grammar mask tại vị trí cùng strict reference còn event tiếp theo. Sửa lỗi EOS nghĩa là model tiếp tục chuỗi, chưa bảo đảm time token dự đoán đúng onset. Cả hai model đều kết thúc sai tại 18 vị trí GuitarSet và 101 SWD. Bốn vị trí GuitarSet được sửa chia đều sau event X/non-X; hai vị trí SWD được sửa sau non-X. Như vậy có tín hiệu cải thiện ghép cặp nhỏ ngoài tác động đổi mẫu số, nhưng phần lỗi chung vẫn lớn. Chưa chứng minh tốt hơn trên toàn validation hoặc policy chữa được kết thúc chuỗi.

Trên cùng sáu crop GuitarSet bắt đầu bằng chord đã biết, first-root đúng tăng 1→4, dự đoán special-root giảm 4→1; SWD giữ 4/6 đúng. Đủ 48 quyết định first-root (24 crop × hai model) khớp output GPU đã lưu. Đây chỉ xác nhận quyết định ban đầu, chưa replay cả chuỗi tự sinh. Probability EOS trung bình trên continuation: GuitarSet 0,153→0,116; SWD 0,226→0,229. Vì vậy SWD giảm lỗi top-1 nhưng probability không tốt hơn đồng đều. CE cùng strict target tăng 2,248→2,304 GuitarSet / 2,797→2,812 SWD; đây là objective conditional có thể so trên cùng mẫu, khác CE policy riêng và accuracy tự sinh.

Hash waveform GuitarSet khớp cả 12 mẫu; waveform SWD sau resample khác hash cả 12 giữa runtime. Hai checkpoint vẫn dùng chính xác cùng array local đã dựng; hash array và seal NPZ được ghi lại. Archive/tool/source qua kiểm tra. Chưa xác nhận feature toàn corpus giống từng byte hoặc confidence đã calibration. Array local được giữ ở `runs/b15-common-prefix-probe/`; ZIP/cache gốc không đổi.

Quyết định: giữ kết luận B15—backoff là candidate GuitarSet, còn SWD giảm điểm chord hoàn chỉnh. Probe hỗ trợ lợi ích nhỏ về continuation/root ban đầu, chưa chốt teacher. Trước sweep train mới, bước đáng làm tiếp là kiểm prefix chung trên toàn development bằng feature bank Kaggle gốc, tránh giới hạn mẫu chọn tầng và tái dựng feature local. Đây vẫn là diagnostic development, không phải benchmark độc lập. Bước đó mới là đề xuất, chưa chạy trong lượt này. Chưa thêm notebook train GPU, architecture/data hoặc student.

Chạy lại bằng `python tools/probe_target_policy.py` khi có ZIP gốc, tool/source/audio pinned và audit B15 hoàn tất. Tool bảo vệ report/work đã có; giữ lại trước khi chạy lại. Trên Windows, NNLS cần WSL đọc được audio tạm. Cần thời gian CPU preprocessing/inference nhưng không train.

## B16: notebook đầy đủ cho session mới

[B16 hiện tại](../../notebooks/baselines/b16_e_full_common_prefix.ipynb) đã gồm toàn bộ pipeline B15 và diagnostic prefix chung. Import B16 vào session Kaggle mới, bật Internet + GPU T4, chạy lần lượt các cell. Notebook clone/pull project, cài requirements, tải data/tool/source pinned, chuẩn bị feature bank, chạy smoke CPU rồi train strict/backoff mỗi nhánh 1.800 updates (một seed, không early stopping). Sau đó nó cố định hai model mới được chọn và chẩn đoán CPU trên 98/64 crop development hợp lệ chung trước export.

Cách này train lại, không khôi phục weights B15 lịch sử. Run tag là `b16-e-target-policy-full-prefix-seed20261119`. Cờ `--fresh-run` gắn diagnostic với manifest/hash checkpoint của lượt mới, kiểm khởi tạo/roster ghép cặp; chế độ kiểm weights B15 đã audit vẫn giữ riêng. Seal feature/reference gốc được kiểm tra, weights không đổi trong diagnostic. Preprocessing và inference CPU cần thêm thời gian ngoài hai lượt train.

Chỉ cần tải hai file vào local `runs/imports/`:

- `b16-e-target-policy-full-prefix-seed20261119-results.zip`
- `b16-e-target-policy-full-prefix-seed20261119-results-checkpoints.zip`

ZIP kết quả đã chứa `full-common-prefix.json` cùng history, dự đoán selected/terminal, diagnostic policy riêng, reference gốc và snapshot source/input. ZIP kia chứa hai selected full checkpoint. Không cần file session trước hoặc tải JSON riêng; tải đủ hai ZIP rồi có thể end session. Hướng dẫn B16 CPU-only trước đây cần working output B15 đã được thay bằng workflow đầy đủ này.

Proof local đã chạy cả hai model cố định qua nhánh fresh-run trên smoke cache thật; bốn test tập trung có kiểm JSON diagnostic nằm trong ZIP kết quả. Static check notebook/đường dẫn qua. Tại lúc chuẩn bị còn chờ GPU; kết quả trả về đã được kiểm chứng bên dưới.

## Kết quả B16 đầy đủ đã kiểm chứng — 8/12/2026

Hai ZIP B16 qua [audit](../../reports/baselines/e-augmentation/b16-result.json): manifest/CRC/source/target/eligibility/draw/history, hai selected state và 16 đầu ra recognition được chấm lại độc lập. ZIP kết quả có `full-common-prefix.json`. Hash script khớp revision `6139266`; hash checkpoint/run manifest/metadata feature gắn đúng lượt đã xuất. Đã dựng lại và đối chiếu key từng vị trí, cờ strict previous-X, số đếm ghép cặp và mẫu số continuation. Diagnostic báo weights giữ nguyên. Lượt review import này chưa forward/replay probability toàn bộ checkpoint tại local.

Đối chiếu strict prefix chung trên **98 crop GuitarSet / 64 crop SWD**; crop target-invalid không vào conditional probe nhưng recognition gốc vẫn chấm đủ 100/66 crop:

| Corpus | EOS strict / vị trí chung | EOS backoff / vị trí chung | Đổi tỷ lệ EOS | Lỗi chỉ strict được loại | Lỗi EOS mới chỉ backoff |
|---|---:|---:|---:|---:|---:|
| GuitarSet | 231/502 (46,02%) | 190/502 (37,85%) | −8,17 điểm | 48 | 7 |
| SWD | 339/750 (45,20%) | 326/750 (43,47%) | −1,73 điểm | 19 | 6 |

Đã có bằng chứng continuation tốt hơn trên cùng vị trí, ngoài tác động đổi mẫu số ở diagnostic policy riêng. Loại lỗi EOS chỉ nghĩa là model tiếp tục, time token vẫn có thể sai. Hai model vẫn cùng EOS sớm tại 183 vị trí GuitarSet và 320 SWD. Cả bảy lỗi EOS mới GuitarSet đều sau strict X; sau non-X, backoff loại 38 lỗi và không thêm lỗi mới. SWD loại 19 lỗi sau non-X nhưng thêm ba lỗi sau non-X và ba sau X. Prefix strict X có thể ít quen thuộc hơn với supervision backoff; phải giữ cả hai nhóm và regression.

Trên cùng 70 crop GuitarSet bắt đầu bằng chord đã biết, first-root đúng tăng 22→36, special-root giảm 37→17. SWD đúng tăng 16→17/50, special-root giảm 11→6. CE cùng strict target tốt hơn GuitarSet 2,00781→1,93421 nhưng xấu hơn SWD 2,74724→2,75450. Đây là conditional objective có thể so công bằng, chưa phải confidence đã calibration hoặc accuracy tự sinh.

Recognition tái lập B15 chính xác: Tetrads strict/backoff GuitarSet **11,860/15,952%**, SWD **19,198/18,237%**. Hai selected model-state hash cũng khớp B15 gốc dù file checkpoint serialize riêng. Vì vậy B16 bổ sung diagnostic toàn validation và tính tái lập cùng seed, **không phải thêm một seed độc lập**. EOS giảm chưa loại regression chord hoàn chỉnh SWD hoặc giải quyết chord hiếm.

Quyết định: giữ backoff là candidate GuitarSet và strict là baseline ghép cặp. Có lợi ích continuation/root thật nhưng còn hạn chế, chưa promote teacher chung. Hướng nghiên cứu tiếp đề xuất là kiểm stopping/độ dài chuỗi có giới hạn, đối chiếu code tác giả/paper trước khi đổi training. Lượt review này không sửa luật dừng, policy nhãn, architecture, data hoặc student; không cần chạy lại B16 nguyên cấu hình.

Chạy lại bằng `python tools/verify_target_policy.py --results runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip --output reports/baselines/e-augmentation/b16-result.json`. Giữ report đã hoàn tất trước khi chạy lại, không dùng Python `-O`.

Đã hoàn tất [xem code/paper về EOS và độ dài](E_EOS_REVIEW-VIE.md). Đề xuất screen decoding trên checkpoint cố định; chưa triển khai decoder hoặc notebook mới.
