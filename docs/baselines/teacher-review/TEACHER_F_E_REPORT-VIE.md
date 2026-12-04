# Báo cáo teacher F/E cho buổi thuyết trình với giảng viên

Protocol ngày 4/12/2026; **kết quả teacher cuối đã kiểm chứng ngày 5/12/2026**. [Bản tiếng Anh](TEACHER_F_E_REPORT.md). [Đối chiếu bài báo và khả năng so sánh](LITERATURE_COMPARISON.md).

Chốt architecture, thuật toán, dữ liệu, định nghĩa metric và kết quả của phiên bản teacher để thuyết trình. **Đối chứng E cuối đã hoàn tất: CE và Tetrads chọn cùng checkpoint tại update 1.800, không tăng điểm.** Phần teacher của bản báo cáo này đã được chốt; sau buổi báo cáo mới bắt đầu student supervision, KD hoặc selective supervision. Chốt phiên bản nghiên cứu không có nghĩa teacher đã tối ưu hoặc đủ tin cậy để sinh nhãn chord hiếm.

## 1. Câu hỏi nghiên cứu và architecture

Model nhận diện theo frame và model sinh event có bổ sung thông tin về thành phần hợp âm cho nhau không, đặc biệt khi thay đổi miền âm thanh? Đây là cơ sở nghiên cứu cho bước supervision về sau, chưa phải kết quả student.

| Nội dung | Teacher F | Teacher E |
|---|---|---|
| Architecture | BTC: Bi-Directional Transformer | TE-DS: Transformer encoder–decoder, biểu diễn SPLIT |
| Đơn vị dự đoán | Chord hoàn chỉnh tại mỗi frame | Chuỗi event autoregressive: Time, Root, Quality |
| Cấu hình | 8 khối hai chiều, 4 attention heads mỗi nhánh, hidden 128; có khối convolution positionwise | Encoder 4 lớp + decoder 4 lớp, 8 heads, embedding 512, feed-forward 1.024 |
| Đầu ra | 170 lớp: 12 roots × 14 qualities, X và N | 289 token: 257 Time, 13 Root, 16 Quality, SOS/EOS/PAD |
| Loss | Cross entropy theo frame, bỏ qua target unknown/OOV | Cross entropy theo token với lịch sử nhãn đúng; học X/EOS, bỏ PAD |
| Metric nhận diện chính | Tetrads theo thời lượng | Cùng metric, chấm timeline sinh tự do |

Hai model tái sử dụng implementation tác giả đã ghim phiên bản, train từ trọng số khởi tạo mới. Không phải TCN bốn đầu ra ở P1/P2; chưa áp dụng encoder pretraining của pTE-DS. Gate/Root/Triad/Extension trong phân tích agreement được tách từ chord đã dự đoán, không phải bốn head song song của hai baseline hiện tại. [Nguồn architecture và cấu hình](TEACHER_F_E_REPORT.md#1-research-question-and-decision)

## 2. Dataset và cách chia

| Corpus | Dữ liệu dùng | Train | Validation | Giới hạn |
|---|---|---|---|---|
| GuitarSet | Audio microphone và performed chord annotation | Player 00–03: 240 recordings | Player 05: 60 recordings | Chia theo người chơi; không chứng minh tổng quát sang repertoire mới |
| SWD v2.1 | Audio giọng hát/piano và nhãn chord extended | 19 tác phẩm / 38 recordings | 5 tác phẩm / 10 recordings | Hai bản diễn cùng tác phẩm ở cùng partition; mới chạy fold 0 |

GuitarSet gốc có 360 excerpts; manifest loại hai bản theo errata. Player 04 còn 58 bản được dành riêng trong manifest, chưa báo điểm Stage B. Performed annotation được xây dựng với thông tin nốt và lead sheet; không nên mô tả là nhãn manual độc lập hoàn toàn.

SWD có audio đi kèm của hai bản diễn cho mỗi tác phẩm trong 24 tác phẩm. Dùng cột extended, chuẩn hóa ký hiệu theo audit, giữ các nốt thêm/bớt trong reference gốc. Khoảng thiếu annotation là X, không tự đổi thành N. Kiểm tra SHA của WAV không thấy bản trùng hệt giữa hai corpus, nhưng chưa loại trừ tương đồng âm nhạc gần đúng.

Billboard và JAAH là các thí nghiệm chroma trước đây; không được đưa Chordino 12/24 chiều vào thay cho CQT của hai baseline này. Không mở thêm corpus trong lượt đối chứng cuối. [Manifest và admission](TEACHER_F_E_REPORT.md#2-dataset-contract)

## 3. Tiền xử lý, nhãn và inference

```text
F: audio → log-CQT toàn bản → BTC → chord/frame → timeline đầy đủ
E: audio → crop 25,6 s → native log-CQT → encoder–decoder
         → [Time, Root, Quality] ... EOS → ghép timeline đầy đủ
```

F dùng sample rate 22.050 Hz, hop 2.048, CQT 144 bins/24 bins mỗi octave, bắt đầu C1; cửa sổ 108 frames. Trong B2, fit một mean/std vô hướng từ train của các nguồn được phép, dùng nguyên giá trị đó khi inference. Dự đoán bằng frame argmax, chưa thêm HMM/CRF.

E dùng 44.100 Hz, hop 4.410, native log-CQT 257 × 144 cho crop 25,6 s; pad audio cuối crop nhưng giữ thời lượng thật khi tạo target và decode. Không scalar normalization hoặc encoder pretraining. Onset target làm tròn theo lưới 0,1 s; không sửa nhãn nếu onset bị đụng nhau hoặc ra ngoài crop.

Vocabulary gồm 14 qualities: maj, min, dim, aug, sus2, sus4, maj6, min6, 7, min7, maj7, minmaj7, hdim7, dim7. Chưa dự đoán Bass riêng. Mapper chỉ nhận các pitch-set tương đương chính xác; chord ngoài vocabulary giữ OOV. E chuyển complete-OOV thành X, nên mất cả Root dù raw annotation có thể còn Root hợp lệ. X và N có quality token riêng nhưng dùng chung special Root.

| Crop E | GuitarSet | SWD |
|---|---:|---:|
| Audio train / target train mã hóa được | 400 / 394 | 274 / 259 |
| Audio validation / target dùng tính CE | 100 / 100 | 66 / 64 |

Inference E chỉ nhận audio và SOS, không nhận gold boundaries hoặc token nhãn trước. Strict greedy mask giữ đúng ngữ pháp và thứ tự thời gian. EOS kết thúc chuỗi, chord cuối được giữ tới hết thời lượng thật; ghép các crop và gộp nhãn kề nhau giống nhau. Vẫn chấm đủ 100/66 crop audio, bao gồm hai crop SWD không mã hóa được target. CE có gold history và oracle-boundary accuracy chỉ là chẩn đoán riêng.

## 4. Thuật toán train và các đối chứng

Điều kiện chính để trình bày là B2 đã thực thi, không trộn với quy tắc early stopping của B1.

| Tham số B2 | F | E |
|---|---|---|
| Seed / khởi tạo | 20261119, trọng số mới | Cùng seed, trọng số mới |
| Optimizer / LR đầu | Adam / 1e-4 | Adam / 1e-5 |
| Betas / eps / weight decay | (0,9; 0,98) / 1e-9 / 0 | Giống F |
| Global batch / microbatch | 16 / 16 | 32 / 4 |
| Ngân sách B | 2.000 updates | 1.800 updates |
| LR | Giữ LR đầu đến B/2, giảm còn nửa đến 3B/4, sau đó còn 1/4 | Cùng quy tắc theo update |
| Theo dõi | Mỗi 100 updates, cả hai validation | Giống F |
| Chọn checkpoint đã chạy | Mean Tetrads hai corpus cao nhất, giữ mốc sớm nhất nếu bằng | Mean token CE hai corpus thấp nhất, giữ mốc sớm nhất nếu bằng |
| Dừng | Chạy đủ B hoặc 2B, không early stopping | Giống F |

Mỗi family có bốn nhánh: GuitarSet-only, SWD-only, mixture 50/50 theo số ví dụ ở B, và mixture ở 2B. Lấy mẫu uniform có hoàn lại trong từng nguồn; batch trộn có số ví dụ mỗi nguồn bằng nhau. E tính loss theo tổng token không PAD nên SWD vẫn chiếm 66,80% đơn vị supervision ở mixture-B. B2 không pitch augmentation hoặc cân bằng chord hiếm.

F/E khác front end, capacity, loss và ngân sách; đây là so sánh hai hệ thống, chưa phải thí nghiệm chỉ thay architecture. B1 dùng epoch/patience và tiêu chí theo corpus riêng, cần đặt ở bảng khác. [Protocol B2](../B2_MIXTURE_INSTRUCTION.md)

## 5. Metric được chốt để báo cáo

Recognition dùng mir_eval 0.8.2 trên timeline đầy đủ. Mỗi criterion tính **tổng số giây đúng đủ điều kiện / tổng số giây reference đủ điều kiện**. Không phải trung bình không trọng số giữa bài hoặc phần trăm event đúng.

| Metric | Ý nghĩa / vai trò |
|---|---|
| Tetrads | Metric chính: Root và full quality pitch-set trong một octave, không yêu cầu Bass |
| Root | Root đúng; metric phụ |
| MajMin | Đúng trong phạm vi reference major/minor/N mà metric chấp nhận |
| Triads | Root và nội dung triad tới quãng năm biến đổi đúng |
| Overseg / Underseg | Timeline có chia vụn hoặc bỏ sót thay đổi hay không; score cao hơn là tốt hơn |
| Token CE | Học token kế tiếp khi đã biết gold history; tiêu chí chọn E đã chạy, không phải accuracy nhận diện |
| Recall theo quality | Thời lượng đúng của từng quality; xem cả support của chord phổ biến/phức tạp/hiếm |
| Precision–coverage theo component | Độ đúng và lượng supervision được chấp nhận; chưa phải kết quả student |

Luôn báo từng corpus. Mean đều hai corpus khác với gộp thời lượng. Giữ mẫu số eligible/excluded của từng metric: reference X/gap bị loại, predicted X vẫn sai nếu reference đủ điều kiện. OOV của project không đồng nghĩa mọi metric mir_eval đều bỏ qua. Mask component B3 bảo thủ hơn nên không đồng nhất với Tetrads raw reference.

B3 định nghĩa rare theo từng corpus: quality có thời lượng train dương dưới 1% thời lượng chord được hỗ trợ; zero-support tách riêng. Không dùng nhầm rare macro event recall của Billboard. Validation hiện không có N reference nên không thể kết luận khả năng phát hiện silence. Confidence calibration và cách căn phân phối component F/E chưa chốt.

## 6. Kết quả đã kiểm chứng

Bảng chính: **Tetrads validation (%) tại checkpoint đã chọn của B2, một seed 20261119**.

| Nhánh train | F: GuitarSet | F: SWD | E: GuitarSet | E: SWD |
|---|---:|---:|---:|---:|
| GuitarSet-only, B | 22,20 | 22,28 | 10,23 | 9,98 |
| SWD-only, B | 18,66 | 48,60 | 2,76 | 17,25 |
| Mixture, B | 23,44 | 48,57 | 8,33 | 16,46 |
| Mixture, 2B | 24,50 | 48,71 | 12,13 | 16,39 |

So với control native tương ứng ở B, F thay đổi +1,24/-0,04 điểm trên GuitarSet/SWD; E là -1,90/-0,80. 2B tăng cả compute và số ví dụ tiếp xúc, không chỉ tăng đa dạng dữ liệu. F chưa tái lập chính xác quỹ đạo B trong lượt 2B. Phải giữ cả kết quả terminal và các giới hạn trong [báo cáo B2](../B2_MIXTURE_INSTRUCTION.md#verified-gpu-results).

Mốc B1 riêng: GuitarSet F 24,08%, E budget-300 23,04%; SWD F 47,32%, E 19,51%. Không thay các điểm này vào bảng đối chứng B2 vì ngân sách và selection khác. Cặp B3 cố định vẫn là mixture-B F/E cùng chọn update 1.800, không phải khẳng định cặp tốt nhất.

Ba phát hiện đáng trình bày:

1. GuitarSet Triad-type agreement tăng coverage từ 12,65% lên 21,82%, precision giảm từ 97,06% xuống 93,32% khi chuyển từ whole-chord sang component agreement.
2. Extension được chấp nhận là `none` ở 100% thời lượng GuitarSet và 98,50% SWD; rare complete-chord correct acceptance bằng 0. Chưa chứng minh supervision chord hiếm đáng tin.
3. E mixture-B sinh một đoạn X duy nhất ở 72/100 crop GuitarSet, trong khi target chỉ có mười crop toàn X. 49/70 crop có chord đầu hợp lệ đi sai vào nhánh X ngay Root đầu tiên; với gold history, EOS sớm vẫn xảy ra ở 60,36%/46,27% vị trí cần onset tiếp trên GuitarSet/SWD.

## 7. So sánh bài báo, thí nghiệm cuối và bố cục thuyết trình

[Bảng đối chiếu nguồn gốc](LITERATURE_COMPARISON.md) đặt điểm công bố cạnh protocol tương ứng, gồm bài event/BTC, nghiên cứu GuitarSet và nghiên cứu SWD. Điểm công bố có những mức cao hơn kết quả hiện tại; không che khoảng cách này. Tuy nhiên, phải giải thích khác corpus, label reduction, số người train, folds, augmentation/pretraining và metric; chưa đủ cơ sở kết luận architecture của ta hơn hoặc kém bao nhiêu điểm trong cùng điều kiện. So sánh trực tiếp hiện tại là các đối chứng nội bộ trên cùng dữ liệu, không phải tuyên bố vượt SOTA.

[Kết quả b10 đã kiểm chứng](../TE_DS_SELECTION_INSTRUCTION.md#verified-gpu-result--5-december-2026): một quỹ đạo E 1.800 updates, lưu best-CE và best-free-running-Tetrads trên cùng 18 mốc. Không đổi model/loss/data/decoder/LR, không train lại F.

| Endpoint E | Update | GuitarSet Tetrads | SWD Tetrads | Mean đều hai corpus |
|---|---:|---:|---:|---:|
| Chọn bằng CE | 1.800 | 8,33% | 16,46% | 12,39% |
| Chọn bằng Tetrads | 1.800 | 8,33% | 16,46% | 12,39% |
| Cuối ngân sách | 1.800 | 8,33% | 16,46% | 12,39% |

Ba endpoint có trọng số giống hệt nhau; chênh lệch bằng **0,00 điểm** trên cả hai corpus. Toàn bộ trạng thái/loss/CE/sampling/exposure tại các mốc khớp lượt B2 trước, và cả 75 file output selected khớp từng byte. Vì vậy các kết luận X, Root đầu, EOS và agreement cũ vẫn áp dụng. Trong cùng lượt này, SWD riêng đạt đỉnh 18,34% ở update 1.100, nhưng mean chung thấp hơn; không đổi sang chọn riêng checkpoint cho từng corpus sau khi xem kết quả.

Thời gian full train ghi nhận 16,07 phút, gồm validation/endpoints; 18 lượt quan sát recognition mất tổng 3,65 phút. Peak allocated CUDA memory 639,65 MiB. Không có forced stop ở endpoint full, nhưng vẫn chỉ có 151/408 đoạn dự đoán trên GuitarSet/SWD, so với 736/812 reference. Đây là kết quả không cải thiện có giá trị: đổi selection theo protocol đã định chưa sửa được các điểm yếu của E trong ngân sách này. Không tăng cap, đổi LR hay mở thêm lượt teacher trước buổi báo cáo. Candidate tối đa hóa development metric nên dù tăng cũng chưa phải test gain độc lập.

Gợi ý bảy slide:

1. Động cơ và câu hỏi frame/event complementarity.
2. Literature và sơ đồ architecture F/E, phần reuse và adaptation.
3. Dataset, partition, ánh xạ nhãn và coverage.
4. Loss, train, selection và inference.
5. Metric và bảng đối chứng cùng protocol.
6. Agreement, chẩn đoán E, đối chứng E cuối và các kết quả âm.
7. Đối chiếu bài báo, giới hạn và kế hoạch student sau buổi báo cáo.

Thông điệp phù hợp: đã xây dựng và kiểm chứng hai hướng model từ literature, thiết lập dữ liệu/metric và đối chứng, đo được một số tradeoff, đồng thời xác định các điểm yếu của E. Chưa chứng minh teacher đạt điểm công bố, reliable rare supervision hoặc student gain. Mục tiêu đồ án là triển khai và nghiên cứu ý tưởng có đối chứng, không mặc định phải vượt mọi hệ thống công bố.

[Kiểm chứng setup b10](../../../reports/baselines/ted-selection/setup-verification.json): 159 tests qua, đã chạy CPU smoke với topology đầy đủ. [Audit ZIP GPU trả về](../../../reports/baselines/ted-selection/result-verification.json) kiểm tra bốn stage, sáu checkpoint, 73 file source, 18 mốc full và chấm lại toàn bộ 1.564 LAB. Giữ kết quả âm và các giới hạn literature trong báo cáo hoàn chỉnh; student supervision bắt đầu sau buổi thuyết trình.

Phần ý tưởng tương lai được ghi riêng trong [bản thảo student supervision/KD](../../student/STUDENT_SUPERVISION_DRAFT-VIE.md). Đây là đề xuất để thảo luận với thầy, chưa triển khai và không mở lại các lượt teacher đã hoàn tất.
