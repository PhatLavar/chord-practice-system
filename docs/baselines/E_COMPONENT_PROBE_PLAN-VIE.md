# Kế hoạch probe root/quality teacher E: train và development có support khớp

[English](E_COMPONENT_PROBE_PLAN.md) · [Manifest chọn mẫu](../../reports/baselines/e-augmentation/component-probe-plan.json) · [Lỗi B17 còn lại](B17_ERROR_ANALYSIS-VIE.md)

Trạng thái 8/12/2026: **đã nhận và audit probe Kaggle đầy đủ; xem kết quả B18 bên dưới**. Manifest chỉ có địa chỉ event hiện có, không phải kết quả model hoặc nhãn supervision mới.

## Câu hỏi và phạm vi

Với support root/quality/vị trí chuỗi tương ứng, checkpoint E có nhận tốt audio train nhưng yếu trên development, hay đã yếu trên chính dữ liệu train? Đây là diagnostic fitting/generalization, chưa chứng minh nguyên nhân encoder. Dùng hai selected checkpoint B16 gốc, cùng strict prefix và EOS penalty zero; không chọn lại weights, gradient hoặc data mới. B16 tái lập state B15 nên không tính là seed thứ hai.

Giữ roster strict chung: 392/260 crop train và 98/64 crop development encode được, cùng detailed reference. Chỉ chấm root/quality của event strict-supported đã biết; X/N, unsupported hoặc class thiếu vẫn có ledger riêng. Hai model nhận cùng audio/prefix/vị trí được chọn. Prefix native của backoff có thể khác từ trước; cần ghi nhóm previous-X/đầu-sau chuỗi. Điểm train với strict prefix chung là conditional control, không phải native training objective của backoff.

## Chọn mẫu trước inference

[Planner chỉ đọc](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/plan_teacher_component_probe.py) kiểm ZIP B16 với audit, dựng target strict chung và địa chỉ recording/crop/event. Khớp **corpus × quality × root pitch class × event đầu/sau**. Mỗi ô lấy tối đa hai event mỗi partition, tối đa một event mỗi recording trong ô, xếp SHA-256 của seed 20261119 và event ID. Lấy cùng số nhỏ hơn giữa train/development. Ô thiếu một phía ghi riêng, không fill/đổi nhãn/lấy lại để hợp kết quả. Không dùng dự đoán/độ đúng để chọn.

| Corpus | Ô khớp | Event mỗi bên train/dev | Crop train/dev | Recording train/dev |
|---|---:|---:|---:|---:|
| GuitarSet | 66 | 132 | 105 / 71 | 94 / 47 |
| SWD | 69 | 111 | 90 / 50 | 34 / 10 |

Tổng 486 event ở hai partition, mỗi checkpoint đều xét chúng. Trích feature cần deduplicate 316 crop theo corpus/partition; đây là mẫu có giới hạn, không hứa chỉ vài giây. Nhiều ô có thể dùng cùng recording/crop; comp/solo hoặc hai bản diễn SWD có thể cùng nội dung nhạc. Không coi số này là bài độc lập hoặc replicate thống kê. Event đầu/sau mỗi partition: GuitarSet 36/96, SWD 26/85.

Support quality khớp **ở mỗi partition**:

| Corpus | maj | min | 7 | min7 | maj7 | maj6 | hdim7 | dim7 | aug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GuitarSet | 42 | 26 | 10 | 22 | 20 | 2 | 10 | 0 | 0 |
| SWD | 30 | 31 | 29 | 5 | 0 | 0 | 7 | 6 | 3 |

Quality khác không có ô khớp. Trong toàn pool strict chung, GuitarSet dim7 có 0 train/2 development event, min6 có 2/12; SWD dim7 có 107/17. Thiếu support trong corpus không đồng nghĩa model chưa gặp ở joint training. Matching nghiêm ngặt không giữ được ô min6 GuitarSet, nên probe không kết luận nó học ra sao. Cần báo support hiếm và availability xuyên corpus, không gộp thành thất bại mọi chord hiếm.

## Metric và control cần triển khai sau

Restore/kiểm hai ZIP B16 gốc, hash selected checkpoint và audio/source/frontend pinned. Chỉ dựng feature crop trong manifest, một lần mỗi crop, ghi hash nguồn/feature. Eval/no-grad, không optimizer, kiểm state trước/sau. Hash token trong manifest phải khớp target dựng lại. Không đưa future token cần dự đoán vào input.

Với event index j, root lấy logits ở **1 + 3j**, đã có gold time/history; quality ở **2 + 3j**, còn được cung cấp **gold root hiện tại**. Báo root top-1 kể cả special-root sai, quality top-1, triad/extension suy từ quality token, CE target chưa mask và confusion. Chỉ gọi root đúng VÀ quality đúng dưới gold root là chỉ dấu conditional kết hợp; không phải complete-chord accuracy tự sinh, vì root dự đoán sai sẽ thay input quality. Đây vẫn là token root/quality E, không thêm head.

Báo riêng train/development theo model, corpus, quality, root, đầu/sau. Có mean ô khớp, macro quality với mẫu số rõ, số event và recording. Không thay bằng trọng số thời lượng hoặc trộn với error bucket timeline B17. Thêm thống kê previous-X và độ dài prefix để lộ khác biệt context còn lại. Không dùng kiểm định giả định các event độc lập.

Control so first-event root với prediction development đã lưu nếu có, vì trước feedback chúng dùng cùng prefix đầu. Root/quality sau đó với gold prefix không bắt buộc khớp tự sinh. Study này không chạy boundary search, chọn alpha hoặc thay raw-reference metric.

## Dùng kết quả để chọn hướng tiếp

- Train tốt, development giảm rõ trên mẫu khớp: có cơ sở xét generalization/data/domain, vẫn giữ giới hạn prefix context và support hiếm nhỏ. Chỉ cân nhắc representation/pretraining/augmentation/exposure sau khi xem từng nguồn/quality.
- Cả train và development yếu dưới prefix đúng: ưu tiên fitting/optimization/representation trước khi quy hết cho decoding tự hồi quy. Chưa chứng minh bug hoặc bắt buộc thay architecture.
- Conditional tốt cả hai nhưng tự sinh yếu: vai trò localization/predicted history nổi bật hơn; vẫn cần can thiệp riêng để xác định nguyên nhân boundary.
- Kết quả hỗn hợp: giải thích theo corpus/quality; không tự đặt một ngưỡng phần trăm phổ quát sau khi xem điểm.

Đây là diagnostic cuối đang lên kế hoạch trước khi chọn thí nghiệm cải thiện cụ thể. Nếu còn mơ hồ, giữ uncertainty và chọn control phân biệt nhỏ nhất, không kéo dài diagnostic vô hạn. Phần thiết kế ban đầu có trước triển khai; xem hướng dẫn B18 bên dưới. Notebook sau này phải chạy session mới bằng ZIP input đã xác minh và dựng feature được chọn, không yêu cầu working B16 cũ hoặc train lại chỉ để probe.

Chạy lại support/selection bằng `python tools/plan_teacher_component_probe.py`; giữ manifest hoàn tất trước lượt khác và bật assertion. Tool kiểm roster, dựng target chung và địa chỉ event duy nhất, không tạo kết quả recognition.

## B18 đã triển khai — 8/12/2026

Dùng [B18](../../notebooks/baselines/b18_matched_component_probe.ipynb) trong session Kaggle mới có Internet; nên bật GPU T4 cho inference. Add Input cùng hai ZIP B16 gốc đã dùng cho B17, giữ nguyên byte archive (hỗ trợ bản `.zip.bin`). Có thể gắn lại private dataset input đã tạo; không cần ZIP kết quả B17 hoặc session trước. Import notebook B18 mới, không dùng lại cell B17: git pull cập nhật file project nhưng không tự thay nội dung cell notebook đã lưu.

Chạy lần lượt các cell. Setup cài dependency, tải audio gốc/tool NNLS/source tác giả đã pin, kiểm hash ZIP B16 và restore hai selected checkpoint. Runner kiểm hash strict token, partition và vị trí từng event trong manifest; dựng chỉ **316 crop được chọn**, cùng array feature dùng lại cho hai model. Extractor còn tính rồi bỏ CQT, giữ chroma; tốn preprocessing chứ không train. Không optimizer, EOS penalty, chọn lại checkpoint hoặc cập nhật model. Hash state trước/sau phải khớp. Có replay first-root development khi phù hợp; nếu khác sẽ đếm rõ, không giấu.

Output có dự đoán/CE root và quality dưới gold root từng event, triad/extension và chỉ dấu joint conditional, selection đầy đủ, hash input/feature và support recording/crop. Summary báo corpus/partition, quality/root/đầu-sau/cell và nhóm previous-X, macro quality, mean matched cell, độ dài prefix và lỗi special-root. Đây là metric conditional, không thay audio-to-chord recognition hoặc tách hết ảnh hưởng history/context khỏi acoustic classification.

Chỉ tải **một file** `b18-matched-component-probe.zip` vào local `runs/imports/`. ZIP gồm `summary.json`, `selection.json`, manifest hash; không có weights mới. Giữ ZIP checkpoint input gốc; tải xong có thể end session. Output/ZIP cũ được bảo vệ; chưa resume feature prep hoặc inference dở, nên giữ lỗi và chọn output path mới khi chủ động chạy lại.

Kiểm local gồm test scripted chứng minh prefix root dừng trước target root; prefix quality chứa root thật thay vì root vừa dự đoán sai, không lộ target/future token. Tám probe event với model thật phủ strict/backoff × GuitarSet/SWD × train/development trên smoke feature đã seal; logits finite, weights không đổi. Đây là kiểm thực thi, chưa phải chạy đủ manifest hoặc kết quả hiệu năng. Dựng feature và study 486 event đầy đủ còn chờ Kaggle. [Setup proof](../../reports/baselines/e-augmentation/component-probe-setup.json) ghi rõ phạm vi local.

## Kết quả B18 đã kiểm chứng — 8/12/2026

[Audit B18](../../reports/baselines/e-augmentation/b18-result.json) kiểm CRC/path, manifest/input/checkpoint/source hash, đủ **972 lượt model–event** (486 event × hai model), **316 crop feature**, đúng thứ tự event, hash target strict, grammar và vị trí prefix. Tính lại khớp correctness/triad/extension, mọi strata, confusion, CE trung bình, macro quality và mean matched cell. Đủ 124 quyết định first-root development được đối chiếu đều khớp output cũ. Lượt review này chưa replay logits hoặc byte feature local; state không đổi được gắn với source/checkpoint báo cáo producer, không phải một forward local mới.

Manifest xuất khác file Windows chỉ ở CRLF/LF: byte file trong ZIP khớp chính xác bản LF đã commit và hash được báo; JSON và mọi event giống nhau. Không sửa target hoặc chọn lại mẫu.

### Kết quả event khớp support

Đơn vị % đúng trên mẫu supported đã định trước; quality nhận gold root. Joint là **đúng kết hợp conditional**, không phải accuracy chord tự sinh:

| Model | Corpus | Partition | Root | Quality dưới gold root | Joint conditional |
|---|---|---|---:|---:|---:|
| Strict | GuitarSet | Train | 55,30 | 63,64 | 37,88 |
| Strict | GuitarSet | Development | 42,42 | 53,03 | 28,03 |
| Backoff | GuitarSet | Train | 72,73 | 64,39 | 48,48 |
| Backoff | GuitarSet | Development | 63,64 | 56,06 | 37,12 |
| Strict | SWD | Train | 42,34 | 61,26 | 30,63 |
| Strict | SWD | Development | 27,93 | 43,24 | 11,71 |
| Backoff | SWD | Train | 46,85 | 62,16 | 31,53 |
| Backoff | SWD | Development | 29,73 | 43,24 | 12,61 |

Mỗi partition có 132 event GuitarSet / 111 SWD, khớp corpus/quality/root/đầu-sau. Với backoff, root train→development giảm 9,09 điểm GuitarSet / 17,12 SWD; quality giảm 8,33/18,92. CE development cũng xấu hơn: root 1,127→1,275 / 1,742→2,400; quality 1,125→1,277 / 1,212→1,789. Có cả train chưa học tốt và khoảng cách development; không chỉ là train rất tốt rồi overfit, cũng không chỉ EOS tự hồi quy.

Backoff tăng root GuitarSet so với strict 17,43 điểm train / 21,21 development. Quality tăng nhỏ hơn nhiều; quality development SWD giữ 43,24%. Như vậy lợi ích root/special-root không đồng nghĩa quality classifier đã tốt hơn đồng đều.

### Quality và giới hạn context

Macro quality backoff chỉ 46,67→38,59% GuitarSet và 38,50→26,62% SWD train→development, thấp hơn điểm gộp event. Macro chỉ cân đều bảy quality có mặt trong mẫu từng corpus; quality bị loại vẫn có support ledger. Mean root theo ô khớp cũng giảm: GuitarSet 72,73→63,64%, SWD 44,93→26,09%; hướng giảm không chỉ do kích thước ô khác nhau.

Một số quality hiếm đã yếu trên train: quality hdim7 GuitarSet đúng 1/10 train, 0/10 development; maj6 0/2 cả hai. SWD hdim7 0/7, min7 0/5 quality đúng ở cả hai partition; root dim7 0/6 cả hai. Mẫu nhỏ/tương quan này chưa chứng minh class không học được hoặc thiếu trong joint training. Major/minor tốt hơn; quality minor SWD giảm 80,65→48,39% với 31 event mỗi phía. Không che support bằng một macro.

Không có history tự sinh, first-event root backoff vẫn yếu: GuitarSet 50,00→38,89% (36 event mỗi bên), SWD 46,15→34,62% (26 mỗi bên). Điểm event sau được cung cấp nhãn trước đúng nên là conditional. Khớp root/quality/đầu-sau chưa khớp hết lịch sử/duration/acoustic context: độ dài prefix root trung bình train/dev 12,73/12,61 GuitarSet và 24,62/21,24 SWD. Strict-X history có thể ít quen thuộc với target native backoff; nhưng strict model cũng yếu trên chính train nên caveat đó không giải thích hết.

### Quyết định sau diagnostic đã định

Chưa có cơ sở sửa decoder đơn thuần hoặc thay architecture ngay. Giữ checkpoint strict/backoff và candidate penalty B17 làm tham chiếu. Bước tiếp nên **thiết kế một đối chứng fitting/optimization cụ thể có giới hạn**, giữ data/architecture, xét cả root/quality conditional train/held-out và recognition raw reference. Phải xem lại các control LR/ngân sách gấp đôi SWD từng thất bại trước khi chọn loss/schedule; phân tích này chưa chứng minh tăng LR/epoch hoặc thêm data sẽ hiệu quả. Cần control recipe gốc khởi tạo mới, đúng một can thiệp khai báo trước và budget/selection cố định. Metric raw reference giữ nguyên; loss khác objective không tự chọn được model thắng.

Lượt import review chưa triển khai train/notebook/loss/encoder/data/student mới. Diagnostic đã hoàn tất theo kế hoạch; không kéo dài vô hạn thay vì chọn can thiệp có giả thuyết kiểm được. Vẫn giữ uncertainty giữa fitting, representation và domain; đây là một seed, conditional và development đã dùng nhiều lần.

Chạy lại bằng `python tools/verify_component_probe.py` khi có ZIP kết quả B18/B16 gốc và manifest đã seal; giữ output cũ trước khi chạy lại, bật assertion.


Thiết kế tiếp nối (8/12): [audit coverage B13](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#audit-coverage-b13-và-thiết-kế-lượt-tiếp-theo--8122026) xác nhận E đã thấy mọi crop hợp lệ. Candidate tiếp theo là cặp CE chuẩn hóa từng source trên B16 backoff với budget cũ; không lặp admission Billboard hay tăng LR/epoch chung. Mới thiết kế, chưa triển khai train.

Cặp loss theo source đã [triển khai thành B19](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#b19-đã-triển-khai--8122026), có probe/manifest B18 cố định sau train mới. B18 đã hoàn tất; dùng notebook mới cho thí nghiệm mới. Chưa có kết quả GPU B19.

[Kết quả B19 tiếp nối đã kiểm chứng](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#kết-quả-gpu-b19-đã-kiểm-chứng--8122026): chuẩn hóa loss giúp root/quality train/development GuitarSet nhưng giảm SWD, cùng hướng với recognition raw-reference. Joint screen trượt; giữ pooled tokens làm reference chung. Không tự mở thêm seed/budget hay kết luận architecture.
