# Bản thảo student supervision và knowledge distillation

Bản thảo ngày **5/12/2026**, cập nhật **9/12/2026**. [English](STUDENT_SUPERVISION_DRAFT.md). Các lựa chọn lịch sử bên dưới đã thu hẹp thành [pilot S1 ordinary hard transfer](S1_INSTRUCTION-VIE.md) có implementation. Output S1 Kaggle full đã audit; execution hoàn tất nhưng FE trượt screen cải thiện đã khóa. Soft KL và selective KD vẫn là giả thuyết tương lai, không phải kết quả đã chạy.

**Trạng thái hiện tại — 9/12/2026:** screen teacher B20/B21 giữ đóng. Phân tích selector E đã xong: mean useful-supervision gain **+0,488 điểm**, interval mô tả95% **[+0,276;+0,710]**, chưa đạt gate thực dụng+1 điểm. E có tín hiệu dương nhỏ có điều kiện; chưa phải selective policy qua gate hay lợi ích student đã đo. Giữ frozen B13 F BTC / E TE-DS; đóng góp chính vẫn là student học cả hai kèm annotation thật. Không mở lại tối ưu teacher như điều kiện bắt buộc.

## Screen S1 đã hoàn tất — 09/12/2026

[Kết quả S1](S1_INSTRUCTION-VIE.md) đã audit theo raw reference: Billboard Tetrads human/F/E/FE **46,606/46,752/46,343/46,567%**. Cả bốn chạy đủ 2.000 updates, chọn đúng mốc cuối. FE−human/F/E là −0,0386/−0,1848/+0,2244 điểm, không đạt screen +1 điểm trước mỗi control. [Receipt](../../reports/student/s1-hard-transfer/result-verification.json): kiểm chứng 48 bộ endpoint/corpus, 1.488 lượt bản thu, 645 record target train full và bốn selected weights; 56 test liên quan qua. Chưa replay numerical GPU forward/optimizer hay review khác họ model. Initialization dựng CPU bằng torch 2.15 khác Kaggle 2.11; kiểm tra common initialization theo log và exact selected weights là các bằng chứng riêng.

Đóng recipe S1 y hệt, không tự mở thêm seed/loss/budget/data. Kết quả âm một seed với hard Root/Triad chưa bác bỏ toàn bộ hai-teacher KD. Đề xuất kế tiếp: so supervision E13/E21 không train, F giữ nguyên; sau review mới khóa protocol student đối chứng riêng. [Control và stopping đề xuất chi tiết](S1_INSTRUCTION-VIE.md) giữ nguyên screen cũ đã trượt. Chưa implementation notebook/config student mới; các lựa chọn trong draft lịch sử bên dưới không phải lệnh execution hiện tại.

## Qualification selector đã hoàn tất — 9/12/2026

[Review nghiên cứu](../baselines/teacher-review/RESEARCH_DIRECTION_REVIEW-VIE.md) đã khóa đối chứng agreement Root/Triad với31 null mask khớp recording, component, chord F đầy đủ và thời lượng operational. Đã phân tích110 đại diện Billboard, kiểm tra identity nguồn, tái tạo tally cohort cũ và7.260 mask lưu. ΔU Root/Triad **+0,581/+0,394 điểm**, chênh precision **+1,297/+0,497 điểm**. Chỉ trượt gate mean gain; supported non-major gần0, chưa có rare supervision gain. [Protocol/kết quả](E_SELECTOR_QUALIFICATION-VIE.md), [summary](../../reports/student/e-selector-qualification/summary.json), [verification](../../reports/student/e-selector-qualification/verification.json). Đây là hard component selection, không phải soft KD/correction riêng E/tiết kiệm annotation. Hard-label export hiện tại không cung cấp phân bố soft F/E tương đương.

## 1. Ý tưởng chính

Xây dựng một student nhận diện theo frame, gọn hơn teacher F, có thể chạy độc lập khi triển khai. Trước hết kiểm tra soft KD từ F; sau đó kiểm tra liệu E có giúp chọn những phần supervision đáng dùng từ F hay không, kể cả khi hai teacher không đồng ý về toàn hợp âm.

Các câu hỏi selective lịch sử bên dưới tiếp tục hoãn; câu hỏi chính hiện tại là transfer hai teacher thông thường có hơn cùng student với từng teacher riêng hay không:

1. Student học nhãn thật + soft KD từ F có tốt hơn cùng student chỉ học nhãn thật không?
2. Đồng thuận từng thành phần có giúp hơn F-only và đồng thuận toàn chord không, khi giữ nguyên architecture, dạng loss và ngân sách train?

Trong chính sách agreement, giá trị thành phần được chấp nhận luôn giống F. **E đóng vai trò chọn/lọc target của F**, chưa sửa các trường hợp E đúng nhưng F sai. Hướng ưu tiên teacher mạnh hơn khi bất đồng vẫn để riêng; chưa thêm routing hoặc trọng số theo độ tin cậy.

## 2. Cơ sở từ các thí nghiệm teacher

Giữ cặp [mixture-B F/E đã cố định](../../configs/baselines/component-agreement.json), không tìm cặp khác để có agreement đẹp hơn. b10 chọn bằng Tetrads cũng trả về đúng trạng thái E cũ.

- F đạt Tetrads GuitarSet/SWD 23,44%/48,57%; E đạt 8,33%/16,46%. Không thể mặc định E mạnh hơn F.
- GuitarSet Triad-type agreement tăng coverage 12,65%→21,82%, nhưng precision giảm 97,06%→93,32%.
- E dự đoán X trên 76,70% audio GuitarSet; agreement Extension gần như chỉ là `none`; rare complete-chord correct acceptance bằng 0.
- Các con số trên là phân tích validation đã dùng nhiều lần. Không lấy prediction validation làm nhãn train cho student. Sau này phải tạo prediction mới **chỉ trên phần train**.

Đây là cơ sở đặt giả thuyết, chưa phải bằng chứng selective supervision sẽ thành công. [Báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md), [kết quả agreement](../baselines/B3_COMPONENT_AGREEMENT.md).

## 3. Student architecture được đề xuất

Ứng viên đầu tiên là **BTC thu nhỏ**, tái sử dụng implementation và adapter hiện có: bốn khối bidirectional, hidden/key/value/feed-forward width 64, bốn attention heads mỗi nhánh, input CQT 144 bins/cửa sổ 108 frames. Giữ đầu ra phẳng 170 lớp giống vocabulary của F, gồm X và N. Đây chưa phải cấu hình đã tạo, profile hoặc train.

Mọi nhánh dùng cùng student, cùng khởi tạo mới. Không cho một nhánh khởi tạo từ teacher trong khi nhánh khác random. Pilot dùng front end và normalizer train-only đã cố định của F; so sánh supervision không đồng thời đổi đặc trưng.

Từ phân phối chord của student, cộng xác suất các lớp có cùng Root/Triad/Extension để tạo xác suất thành phần. Cách này cho phép học nhãn từng phần mà vẫn dùng chung một output và các tổ hợp chord hợp lệ; không cần đổi số head/capacity giữa các nhánh. Loss này là adaptation dự kiến, chưa có sẵn như một pipeline student hoàn chỉnh.

Phải đo số tham số trainable/active, latency, memory và throughput. Ít layer hơn chưa tự chứng minh triển khai nhanh hơn. BTC hai chiều theo cửa sổ là lựa chọn cho pilot offline; chưa đáp ứng hay chứng minh yêu cầu streaming thời gian thực. Không mở rộng Bass/9th/11th/13th trong pilot này.

## 4. Hai loại thí nghiệm dữ liệu cần phân biệt

| Hướng | Teacher đã được xem nhãn nào? | Student học gì? | Kết luận hợp lệ |
|---|---|---|---|
| A: pilot distillation/compression | Teacher hiện tại đã học các nhãn train được phép | Cùng các bản train, học nhãn thật và objective teacher bổ sung | Kiểm tra transfer, regularization và tradeoff model nhỏ |
| B: label-budget/SSL về sau | Chỉ học tập labeled L đã chia trước | Nhãn thật trên L, teacher supervision trên U riêng trong parent train | Kiểm tra lợi ích audio chưa gán nhãn ở cùng ngân sách annotation |

Đề xuất bắt đầu **A**, dùng GuitarSet + SWD và giữ parent partition hiện tại. Đây là một bài toán distillation hợp lệ, nhưng không chứng minh giảm nhu cầu annotation.

Với B, không được chỉ che nhãn khỏi student rồi dùng lại teacher đã học những nhãn đó. Phải chia L/U trước khi train teacher, kiểm tra cả quyền truy cập nhãn của pretraining/calibration. Hai bản diễn một tác phẩm SWD ở cùng phía; cặp GuitarSet comp/solo và các bản augmentation của cùng recording cũng không tách. Không chuyển validation/test sang transfer set. Các thống kê rarity phải tuân theo phần nhãn được phép truy cập, không âm thầm dùng truth đã giấu của U.

Validation hiện đã được dùng nhiều lần. Thêm seed hoặc đổi tên giai đoạn không tạo ra test độc lập mới. Muốn kết luận generalization rộng hơn cần protocol đánh giá độc lập về sau.

## 5. Căn thời gian và acceptance mask

F xuất logits theo frame; E sinh event tự do từ audio/SOS, không dùng gold boundary hay gold token history. Dùng hợp các **biên dự đoán** để tính agreement, rồi căn target/mask lên lưới frame của student theo quy tắc thời gian, crop seam và padding cố định. Nếu thời lượng frame không đều, dùng trọng số thời lượng nhất quán.

Phải chuyển qua ký hiệu chord/vocabulary chung; không coi BTC IDs, project IDs và TE-DS token IDs là cùng số. X là unknown/abstention, không phải N. Không chấp nhận X/X như agreement. N không có Root/Triad/Extension. Không dùng ground truth để điền phần bị từ chối hoặc để quyết định mask teacher.

**Pilot hard agreement đầu tiên chỉ truyền Root và Triad.** Extension/Gate giữ ở phần diagnostic vì Extension đang thiên mạnh về `none` và thiếu N reference để xác minh gate. Tất cả nhánh hard supervision dùng cùng hai thành phần. Thêm Extension/Gate sau này là ablation riêng.

Cache teacher cần có checkpoint/config hash, recording ID, timestamp, target, mask và coverage theo corpus/component. Annotation có thể dùng để chấm diagnostic, nhưng không được trở thành điều kiện oracle chọn đúng teacher.

## 6. Hai dạng objective

### Soft KD từ F

Sau khi kiểm tra thứ tự 170 class giống nhau:

`L_soft = T² × mean KL(softmax(z_F/T) || softmax(z_S/T))`

`L = L_human + lambda_soft × L_soft`

Human CE là cùng loss nhãn thật ở mọi nhánh, bỏ padding và complete target unknown/OOV theo contract hiện tại. KD dùng các frame transfer không padding, không chỉ giữ những frame teacher đúng theo ground truth. Giữ toàn bộ phân phối, không tự bỏ X rồi chuẩn hóa lại. F không có target X dương trong recipe cũ nên xác suất X không phải confidence đã calibration. T và lambda sẽ được chốt riêng, không bắt đầu bằng sweep lớn. [Cơ sở soft-target KD](https://arxiv.org/html/1503.02531v1).

### Hard supervision từng thành phần

Nếu component k được chấp nhận với giá trị v:

`P_S(k=v) = tổng p_S(chord) của các chord có component_k=v`

`ell(i,k) = -log P_S(k=v)`

Giữ probability mass của N/X trong full softmax, không điều kiện hóa nó ra ngoài mẫu số. Đề xuất auxiliary loss:

`L_hard = tổng_i dt_i × [tổng_k mask(i,k) × ell(i,k) / 2] / tổng_i dt_i`

`L = L_human + lambda_hard × L_hard`

Mẫu số tính trên toàn bộ thời lượng transfer hợp lệ, kể cả vị trí bị từ chối có đóng góp 0. Nếu mỗi nhánh chỉ chia cho số nhãn được chọn, nhánh coverage thấp sẽ tự được tăng cường độ supervision. Giữ cùng lambda và quy tắc mẫu số giữa các nhánh hard; báo cả lượng gradient/supervision hiệu dụng.

Ví dụ F đoán C:maj, E đoán C:min: nhận Root C, bỏ Triad. Không tự tạo full chord C:maj hoặc C:min. Extension none chưa được truyền trong pilot. Human CE, nếu có nhãn hợp lệ, vẫn là term riêng không đổi.

Chưa làm soft KD trực tiếp từ E: xác suất token phụ thuộc lịch sử/time/root không phải phân phối chord trên frame tương đương F. Không cộng/trung bình logits khác loại hoặc coi tích xác suất các token đã chọn là confidence chung. [Sequence-level KD](https://aclanthology.org/D16-1139/) là tài liệu liên quan để nghiên cứu sau; pilot hiện dùng hard event prediction của E làm điều kiện chọn target. Không tuyên bố tái lập FixMatch hoặc tự đặt threshold 0,9.

## 7. Các đối chứng và thứ tự triển khai sau buổi báo cáo

| Nhánh | Supervision | Mục đích |
|---|---|---|
| S0 | Human CE | Baseline cùng student |
| K_F | Human CE + F soft KD | Kiểm tra KD thông thường |
| H_F | Human CE + Root/Triad hard target hợp lệ của F | Baseline cùng dạng hard loss |
| H_W | Human CE + Root/Triad của F khi cả chord F/E đồng ý | Whole-chord agreement |
| H_C | Human CE + từng Root/Triad khi thành phần đó đồng ý | Component agreement |

Bắt đầu S0/K_F, một seed, để kiểm tra pipeline và đo transfer. Kết quả âm vẫn cần giữ và phân tích; nó không tự bác bỏ mọi selective policy. Sau review mới chạy H_F/H_W/H_C. S0 chỉ tái sử dụng nếu source/config/data/seed identity vẫn khớp.

So sánh chính của selective policy là H_C với H_W và H_F, không chỉ H_C với K_F: khác hard/soft target hoặc objective có thể gây confound. H_C nhận nhiều partial target hơn H_W; nếu có lợi ích, chưa biết do lượng supervision, chất lượng hay phân bố. Nếu tín hiệu tốt, thêm một F-only mask có coverage tương đương, lấy mẫu theo nguồn/component bằng thông tin teacher, trước khi kết luận chất lượng selection là nguyên nhân.

Giữ cùng architecture, khởi tạo, optimizer, source draws, update budget, nhãn thật, augmentation, padding/alignment và mốc selection giữa các nhánh so sánh. Đề xuất chọn student bằng mean Tetrads đều hai corpus, strict-best và giữ mốc sớm nhất khi bằng. Batch, số updates, T/lambda và seed phải được chốt sau profile/setup; hiện chưa phải setting chạy được.

Một seed chỉ là screening. Nếu có tín hiệu đáng theo, lặp ba paired seeds cho so sánh đã chọn, giữ mọi outcome và tradeoff corpus. Seed không tạo thêm bài hát độc lập; teacher uncertainty là vấn đề khác.

## 8. Metric, kiểm tra và điểm dừng

Metric chính: Tetrads raw-reference theo từng corpus và mean đều hai nguồn. Báo thêm Root/MajMin/Triads, eligible/excluded duration, recall/support từng quality và rare/unseen theo định nghĩa train-only đã chốt. Rare complete-event recall cần quy tắc gán event riêng trước khi chạy; không dùng nhầm số Billboard cũ hoặc nhầm oracle aggregation với nhận diện timeline.

Theo dõi coverage/precision/số giây đúng và default labels của supervision theo nguồn/component, đồng thời đo parameter count, latency, throughput và peak memory. Precision mask trên train không chứng minh reliability trên dữ liệu mới. Chi phí sinh target của hai teacher là chi phí offline vẫn phải báo.

Trước GPU cần kiểm tra class ordering, marginalization, X/N/padding, mask rỗng, alignment, khởi tạo/draws giống nhau, mask không dùng truth và không có validation trong transfer. Track B còn cần chứng minh teacher chưa thấy nhãn U.

Dừng sau các đối chứng đã định. Không tự tăng cap, thêm data, đổi teacher hoặc chọn seed thuận lợi để có gain. Nếu chỉ giúp chord phổ biến thì kết luận đúng phạm vi đó; rare benefit và annotation saving vẫn chưa được chứng minh. Student nhẹ hơn nhưng giảm accuracy là một tradeoff compression, chưa phải accuracy gain.

## 9. Những việc chưa chốt

Đề xuất hiện tại: compact BTC, Track A trước, F soft KD trước, rồi hard Root/Triad agreement. Sau buổi báo cáo mới chốt khả năng chạy/cost, batch/update budget, T/lambda, schema cache/kiểm tra alignment và evaluation độc lập. Label-budget SSL và train lại teacher thuộc lượt nghiên cứu khác. Bản thảo này chỉ ghi ý tưởng để trao đổi với thầy, chưa triển khai các bước đó.

## Tham khảo DeChord và structured recognition — 8/12/2026

[Review DeChord](../baselines/teacher-review/DECHORD_REVIEW-VIE.md) phân biệt ensemble/HMM năm model pretrained với student dự kiến học từ F/E và annotation thật. Bảy yếu tố Root/Triad/Bass/7/9/11/13 (Root+Triad gộp trong mạng tham khảo) là prior work, không phải đóng góp mới của bản thảo. Teacher hiện tại không cung cấp target Bass/9/11/13; thành phần thiếu phải mask, không bịa là vắng mặt. Notes/bass parse cho UI và confidence null không phải soft distribution. Review này chưa triển khai/cho chạy student vocabulary lớn hay teacher thứ ba.

Bản thảo vẫn giữ thiết kế pilot CQT lịch sử. Mục tiêu đã làm rõ là bài hát đa nhạc cụ; candidate chroma/Billboard hiện tại không thừa hưởng bảo đảm confidence/coverage B3 cũ. Protocol student thực thi sau này cần chốt lại teacher/input/label, control supervised-only/ordinary KD, alignment thời gian và data role. CE annotation khác auxiliary teacher loss; không chạy draft cũ như protocol full-song hiện tại.


## Lộ trình chốt teacher chroma và thí nghiệm KD

Đề xuất trao đổi ngày 8/12/2026, chưa phải protocol thực thi đã khóa. Ưu tiên đóng góp chính của người dùng: supervision từ hai teacher; không mở tìm kiếm architecture vô hạn. Pilot CQT phía trên được giữ làm lịch sử, chưa phải recipe miền bài hát hiện tại đã chọn.

**Representation:** giữ hướng audio → NNLS24 cả bài (bass + treble) → F/E → student để tận dụng Billboard chỉ có feature. Harmony Transformer cung cấp cơ sở cho chroma, nhưng task chord audio của bài gốc chỉ có 26 output (24 major/minor, others, N), chưa chứng minh task 14 quality hoặc TE-DS free-running của mình. [HT §§4.1.1 và 4.2.1](https://archives.ismir.net/ismir2019/paper/000030.pdf). Trước run mới phải khóa extractor/bin order/tuning/rollon/scaling, time origin, context crop và masks; giữ rõ khác biệt recipe B13/B16–19 lịch sử. Chroma là lựa chọn thực dụng, chưa chứng minh hơn CQT. BTC pretrained CQT là đối chứng tùy chọn trên audio đã admit, không thuộc contract chính.

| Data | Vai trò đề xuất | Giới hạn |
|---|---|---|
| Billboard NNLS24 + nhãn chi tiết | Nguồn pop-song chính hiện chạy được cho teacher/KD development | Vai trò 367/110 cũ đã được xem nhiều lần, không phải untouched test; chưa admit raw audio |
| GuitarSet / SWD | Tận dụng audio/nhãn hiện có để kiểm extraction và transfer | Miền phụ, không chọn model ứng dụng chỉ theo điểm các bộ này |
| Audio bài hát đa nhạc cụ mới + nhãn matching | Pilot nhỏ kiểm alignment/extraction, sau đó có tập ứng dụng riêng được giữ lại | Kiểm version/recording, alignment và overlap; pilot nhỏ chưa là benchmark rộng |
| Chroma Beatles / USPOP vừa tìm | Audit khả năng tải/schema trước, chưa thêm train | Theo beat, khác NNLS24; nhãn Beatles rút về 25 category; chưa biết overlap USPOP có chord labels |
| AAM mix audio + chord labels | Đối chứng nguồn synthetic/pretraining cho cả F/E ở lượt sau, nếu cần | Chưa kiểm mapping quality/transfer; không thay test bài hát thật |

AAM là nguồn có audio khả thi để xem xét, chưa thay data thật: [release v1.1.0](https://zenodo.org/records/5794629), [nghiên cứu ACR synthetic năm 2025](https://arxiv.org/html/2508.05878v1). Chưa tải/admit tại đây. Không thêm AAM cùng lúc với loss/model/decoder mới trong một thí nghiệm.

**Việc đầu tiên: audit B13 Billboard với weights đã đóng băng.** Dùng prediction control/+Billboard và checkpoint identity hiện có. Đo Tetrads timeline đầy đủ, support/precision/recall từng quality, N/X, timing và duration F-only/E-only/both/neither đúng của các component thực sự hỗ trợ. Ground truth dùng chấm kết quả, không cấp boundary/prefix hay acceptance policy lúc triển khai. Diagnostic oracle chỉ là upper bound. Muốn confidence mềm phải có frozen replay riêng vì export thiếu toàn bộ logits F; không bịa probability từ label. Boundary Billboard có phần được provider nội suy, nên giới hạn phát biểu precision thời gian rất nhỏ.

**Giới hạn công phát triển teacher.** Tạm đóng băng F để xem E. Không bắt E có accuracy tổng cao hơn F, nhưng cần chứng minh bổ sung đúng/timing có ích và precision/coverage để có cơ sở supervise. Nếu audit tìm được vấn đề cụ thể có thể sửa, chỉ đề xuất tối đa một can thiệp E có control/cost cố định, xác nhận khi có kết quả hứa hẹn trước khi chọn cặp. Chốt threshold/selection/budget trên development trước run. Nếu thất bại giữ kết quả âm và dừng mở rộng; không chọn E yếu chỉ vì thiết kế cần hai teacher. Train-fit/gold-prefix tốt chưa đủ đạt gate.

**Sau đó khóa thí nghiệm student.** Giữ cùng student nhỏ, input/vocabulary, labeled examples, seed khởi tạo, optimizer/update budget và định nghĩa loss cho: (1) CE annotation, (2) CE + F, (3) CE + E, (4) CE + F/E thông thường, (5) CE + F/E có chọn lọc. Giữa ordinary và selective giữ nguyên loại target/loss, chỉ đổi selection; báo cáo lượng target được nhận và normalization. Phân biệt logits mềm với pseudo-label cứng. Target E lấy từ free-running prediction, có alignment thời gian, không từ gold prefix. Component thiếu phải mask. Chỉ tạo teacher targets cho recording train của student; calibration/selection tách final evaluation. Repeat ghép seed (ba seed cho so sánh hứa hẹn) kiểm khả năng lặp lại, không tự tạo dữ liệu đánh giá độc lập.

Train teacher không được dùng nhãn final test để chọn; vẫn kiểm recording/edition và overlap composition. Evaluation gồm Tetrads/Root/MajMin/Triads, timing, quality, N/X và size/latency student. Đóng góp chính là chênh lệch student so với supervised-only, F-only và ordinary F/E, không chỉ accuracy teacher, oracle union hay trừ điểm HT paper. Trước hết làm supervised KD trên bài có nhãn; thêm unlabeled/SSL là câu hỏi sau. Billboard feature-based vẫn kiểm được giả thuyết KD; cần audio bài mới để xác nhận trọn đường extraction/player triển khai.

Lượt này chỉ cập nhật đề xuất. Chưa tải corpus, tạo notebook train, thay teacher, chọn threshold hay triển khai student.


## Kết quả audit B13 — 8/12/2026

[Audit Billboard đã hoàn tất](../baselines/BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#audit-reliability-teacher-b13--hoàn-tất-8122026) cho cơ sở pilot filter Root/Triad tạm thời, chưa chốt teacher cuối. +Billboard component agreement P/C: Root 75,04/43,53%, Triad 84,90/75,76%, complete 61,67/41,42%; rare complete accepted đúng 0. Extension nhận 99,9878% none, chưa hơn comparator always-none trên cùng subset. Boundary F1 E ±0,2 giây 4,66%, F 43,60%. Không mặc định E cung cấp boundary tốt hơn hoặc nhãn rare/extension đáng tin. Duration chỉ E đúng là oracle diagnostic, không phải acceptance policy.

B20 đã hoàn tất và trượt [screen đã khóa](../baselines/E_ENCODER_WARMUP-VIE.md#kết-quả-gpu-đã-kiểm-chứng--09122026). Quay về khóa protocol student supervised train-only với đủ năm control phía trên và cùng loại target/loss. Giữ cặp F/E frozen làm reference; lượt audit không thay bằng B20, chạy thêm seed warmup, tạo target hay train student. E vẫn tạm thời; control E-only và F-only phải kiểm tra đóng góp thực tế. Comparator lọc theo confidence F cần thiết kế frozen-logit/calibration trước khi nói agreement tốt hơn. Báo lượng target nhận, mask N/X/OOV, lỗi common/rare và giới hạn development đã tiếp xúc. Annotation là supervised target; teacher bất đồng không được ghi đè nhãn thật đã biết. Can thiệp teacher sau này phải có control riêng.
