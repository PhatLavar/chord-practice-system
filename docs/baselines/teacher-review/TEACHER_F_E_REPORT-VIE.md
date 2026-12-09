# Báo cáo teacher F/E cho buổi thuyết trình với giảng viên

## Quyết định hiện tại cho phân tích hợp âm cả bài hát — 8/12/2026

**Mục tiêu người dùng đã xác nhận:** nhận một bài hát có nhiều nhạc cụ, phân tích thành chuỗi hợp âm có mốc thời gian để người chơi đánh theo bài hát. Đây là nhận diện hòa âm của bản mix, không chỉ nhận diện tiếng guitar đơn. Vì vậy không chọn model ứng dụng chỉ bằng điểm GuitarSet. Phần này thay cho mô tả trạng thái/bước tiếp theo của snapshot 4–5/12 bên dưới; không xóa thí nghiệm cũ hay đổi tiêu chí thành công của chúng.

[Bản tiếng Anh](TEACHER_F_E_REPORT.md) · [Bảng bằng chứng và định danh checkpoint](../../../reports/baselines/teacher-review/current-teacher-evidence.json) · [Research log](../BASELINE_RESEARCH_LOG.md)

### Đối chiếu quyền tiếp cận data trong paper — 8/12/2026

[Audit corpus BTC/TE-DS](PAPER_DATA_ACCESS_REVIEW-VIE.md) phân biệt data paper với annotation công khai: BTC dùng Isophonics/Robbie Williams/USPOP2002, không dùng Billboard; TE-DS nói dùng lại bộ 471 bài ấy. Audio nghiên cứu có riêng. Pretrained F CQT cần audio hoặc CQT tương thích, chưa thay trực tiếp đối chứng Billboard/chroma chỉ có feature. Chưa train hay thay teacher.

### Thử nghiệm E có giới hạn theo yêu cầu mới — B20, 8/12/2026

Trước implementation student, chạy [B20 warmup encoder](../E_ENCODER_WARMUP-VIE.md): hai điều kiện E mới trên NNLS24 B13 Billboard/GuitarSet/SWD giữ nguyên, prefix 400 updates CE chuỗi so với CE frame chỉ encoder, rồi cùng 1.800 updates chuỗi với Adam mới. Khớp crop/update không có nghĩa bằng token/FLOPs/thời gian. Cả hai chọn theo Billboard dev CE, khác B13 cũ. Objective frame tham khảo code công khai, khác MSE similarity của bài báo. Giữ F cố định; chưa có kết quả GPU đầy đủ. Cần Billboard Tetrads tăng ≥1 điểm, G/S không giảm >1 điểm và Billboard boundary F1 ±0,2 giây không giảm. Trượt thì dừng nhánh này và quay về student; đạt cần xác nhận seed khớp nhau và đánh giá lại F/E. Phần này thay bước student-ngay phía dưới, không đổi kết quả lịch sử.

### Kết quả B20 đã nhận — 9/12/2026

[Kết quả B20 kiểm chứng độc lập](../E_ENCODER_WARMUP-VIE.md#kết-quả-gpu-đã-kiểm-chứng--09122026) **trượt** screen ban đầu. Sequence/frame-prefix mới có selected Tetrads: Billboard 23,98/25,11%, GuitarSet 9,18/8,10%, SWD 24,79/26,12%; Billboard boundary F1 ±0,2 giây 8,00/4,41%. Cả hai chọn cap giai đoạn chung ở update 1.800. Gain Billboard +1,13 điểm đi cùng GuitarSet −1,08 và boundary-F1 −3,59 điểm. Major recall tăng, minor/dominant-7 giảm, min7/maj7 vẫn 0. Timeline dựng từ token, metric, weight selected và luồng crop audit khớp; đây là thí nghiệm âm, không phải lỗi runtime. Dừng nhánh warmup, không mở seed, nâng B20 thành teacher chính hay cộng gain khác recipe. Giữ cặp B13 F/E làm reference tạm thời; tiếp theo là protocol năm control student. Đoạn thiết kế phía trên là lịch sử; trạng thái chờ GPU đã được thay bằng kết quả này.

### Review hướng nghiên cứu — 9/12/2026

[Review bằng chứng và các hướng](RESEARCH_DIRECTION_REVIEW-VIE.md) thu hẹp “chốt architecture” thành chọn họ reference, chưa phải chốt teacher cuối đủ chuẩn. Ưu tiên qualification E frozen không train, so selector thật với F-only null khớp duration/phân bố chord F để tách thông tin thời điểm khỏi target mass/majority. Đạt mới có pilot student tối thiểu có điều kiện. E′ boundary-aware tham khảo Harmony Transformer là lựa chọn study riêng nếu đổi ưu tiên sang E độc lập mạnh hơn; chưa chọn architecture/train E mới. B20 vẫn trượt/đóng, cặp frozen giữ nguyên, semantic MSA tách riêng. Các thí nghiệm mới được thiết kế, chưa có kết quả.

### Kết quả architecture B21 đã kiểm chứng — đóng, không promote

[B21](../E_SEGMENTAL-VIE.md) theo lựa chọn hai paper đã chạy đủ ba control cùng encoder, mỗi nhánh1.800 updates. Billboard selected Tetrads frame-flat/span-flat/span-factor **50,50/48,25/44,96%**, boundary F1 cuối **32,62/39,67/38,58%**. Pooling tăng timing7,04 điểm nhưng giảm recognition2,26 điểm và SWD5,06 điểm; factorization làm recognition giảm thêm. Hai candidate trượt screen đã khóa. Span-flat oracle Billboard56,25% dùng cuts đặc quyền, không phải accuracy triển khai. Head boundary thô giảm F1 khi pooling, dù timing chord cuối tăng. [Audit](../../../reports/baselines/e-segmental/result-verification.json) xác nhận manifest, draws/state linkage và tính lại timeline; không replay forward số học độc lập. Đóng B21, không promote/mở rộng seed. Cặp B13 vẫn là reference tạm thời; A frame-flat là control hữu ích, chưa phải event teacher qualified. Phép kiểm tra selector E frozen sau đó đã implementation và kiểm chứng; xem kết quả hoàn tất bên dưới. Không mở notebook hay train student trong lần review này.

### Kiểm tra E-selector đã hoàn tất — 09/12/2026

[Qualification E frozen](../../student/E_SELECTOR_QUALIFICATION-VIE.md) trực tiếp thử cơ chế chọn supervision hai teacher, không train baseline. Useful-mass gain Root/Triad so với31 null khớp recording/chord F đầy đủ/duration là **+0,581/+0,394 điểm**, mean **+0,488**, interval group-bootstrap mô tả95% **[+0,276;+0,710]**. Chỉ trượt gate mean gain≥+1 điểm gốc. Đây là tín hiệu dương nhỏ dưới cost gate, không phải E không có thông tin hay student đã cải thiện. Non-major mean gain gần0, chưa có rare-supervision gain. [Verification](../../../reports/student/e-selector-qualification/verification.json):110 recordings,7.260 mask,264 row sweep interval độc lập,10 test đáp án biết trước;90,23 giây CPU, không inference/update/train student. Hoãn selective FE, giữ reference teacher frozen. Đóng góp chính người dùng là student+annotation thật+hai teacher khác hướng; đề xuất tiếp là protocol pilot ordinary human/F/E/F+E riêng, không mở thêm chiến dịch tối ưu teacher. Không gọi hard transfer thành soft KD.

### Mục tiêu ứng dụng và ưu tiên đánh giá

Luồng mong muốn là **audio bài hát nhiều nhạc cụ → tên hợp âm và thời điểm giữ/chuyển → hướng dẫn người chơi đánh theo**. Model phải suy ra thay đổi từ audio, không có boundary hoặc chord trước đó do ground truth cung cấp. Baseline bidirectional/crop-context hiện tại chưa chứng minh độ trễ cho nhận diện live/causal. Chưa có bằng chứng ứng dụng full-song đã đủ chất lượng hay hướng dẫn chord hiếm đáng tin cậy.

**Miền chính** là bài hát phối nhiều nhạc cụ. Billboard là proxy development pop-song gần mục tiêu nhất trong nguồn đã admit, nhưng hiện chỉ có chroma/annotation chính thức, chưa có raw audio được admit. Điểm hiện có chứng minh recognition trên feature cung cấp sẵn, chưa xác nhận trọn đường trích feature/căn thời gian của bài hát mới. Billboard cũng chỉ đại diện một phần miền bài hát, không phải mọi thể loại. GuitarSet là miền phụ guitar acoustic; SWD là miền voice/piano và chuyển giao theo composition. Giữ ba bảng điểm riêng. Không dùng riêng điểm GuitarSet tốt hơn, điểm SWD cao hay mean G/S để gọi là chất lượng tổng thể của ứng dụng.

Giữ **Tetrads theo duration trên raw reference** làm metric recognition nghiên cứu chính. Root/MajMin/Triads và support/precision/recall từng quality cho biết chord đơn giản/phức tạp tốt tới đâu, không thay Tetrads sau khi xem kết quả. Với đánh theo bài hát, giữ over/undersegmentation và precision/recall boundary nội bộ khớp một-một trong ±0,1/0,2/0,5 giây đã khai báo. Không phải mọi checkpoint mới đều đã có các điểm tolerance đó. X/đoạn thiếu nhãn khác N/không có chord; không tự điền chord khi thiếu coverage. Bass/inversion/voicing và các extension cao chưa có đầu dự đoán riêng.

B19 vẫn **trượt** tiêu chí cũ: mean G/S tăng 0,72 điểm và SWD giảm. Làm rõ mục tiêu sản phẩm để định hướng việc sau, không đổi một screen đã thất bại thành thành công. Không chọn lại checkpoint/threshold theo Billboard hồi tố.

### Architecture, thuật toán và frontend

| Contract | Họ teacher F | Họ teacher E |
|---|---|---|
| Architecture | BTC bidirectional Transformer theo source tác giả; 8 block, width 128, config 4 attention head | TE-DS; 4 encoder + 4 causal decoder layer, 8 head, width 512, inner width 1.024 |
| Input chroma hiện có | NNLS24 toàn recording: 12 bass + 12 treble; lấy thưa native grid theo timing F | B13: NNLS24 toàn recording lấy theo grid crop E. B16–B19: NNLS24 trích từ crop waveform gốc 25,6 giây |
| Output | 170 class score/frame: 12 root × 14 quality, N và X | 289 token: 257 time, 13 root (N/X chung special root), 16 quality, SOS/EOS/PAD |
| Train | Frame CE, bỏ OOV khỏi loss; Adam LR đầu 1e-4; full 2.000 update, batch/microbatch 16/16 | Teacher-forced token CE không PAD, giữ X/EOS; Adam LR đầu 1e-5; 1.800 update, 32/4 |
| Chọn checkpoint | Earliest strict maximum mean G/S development Tetrads | Earliest strict minimum mean G/S ordinary development token CE |
| Inference gốc | Argmax từng frame rồi dựng timeline | Sinh greedy time/Root/Quality với grammar tới EOS, dựng timeline không có gold boundary |

Các điều kiện chroma này là **24 chiều, không phải CQT 144 bin**. Rollon, context audio, normalization, timing và label policy vẫn phân biệt từng thí nghiệm; cùng chiều input không phải cùng frontend. Scalar F B13 fit trên train G/S và dùng chung hai nhánh; E không có scalar đó. Source quota, LR milestones, mask và cap update là một phần của từng hệ thống. Không quy toàn bộ chênh lệch F/E cho architecture. Hai baseline hiện tại không có bốn head Gate/Root/Triad/Extension; các thành phần đó được suy từ chord dự đoán khi phân tích. TCN bốn head P1/P2 và oracle-event classifier là lịch sử, không phải cặp BTC/TE-DS hiện tại. Chưa triển khai encoder pretraining pTE-DS hay architecture mới.

Nguồn/config: [BTC provenance](../../../src/acr/vendor/btc/UPSTREAM.md), [E provenance](../../../reports/baselines/ted-source.json), [config B13](../../../configs/baselines/billboard-mixture.json), [config B19](../../../configs/baselines/e-source-loss.json). JSON bằng chứng lưu state hash và member checkpoint chính xác, không âm thầm đổi tên một folder thành “best teacher”.

### Dataset và giới hạn phải đi cùng điểm số

| Corpus | Train / development đã admit | Vai trò và giới hạn |
|---|---|---|
| GuitarSet | Player 00–03: 240 recording / player 05: 60 | Excerpt guitar; miền phụ hữu ích, không bao phủ bài hát đa nhạc cụ. Role Stage B hiện tại không chứng minh evaluation nguyên vẹn sau lịch sử sử dụng. |
| SWD | 19 composition, 38 recording / 5 composition, 10 recording | Voice/piano, hai performance cùng composition ở cùng role. Development fold 0, không phải five-fold benchmark. |
| Billboard | 367 train / 110 development representative | Nhãn pop-song + chroma bass/treble có sẵn, B13 admit đủ 477 representative. Chưa có raw audio/đường CQT raw-audio khớp cho nghiên cứu này. Chưa chứng nhận hoàn toàn acoustic/work dedup xuyên corpus khi thiếu audio đó. |

B13 train G/S quota 50/50 hoặc G/S/Billboard 25/25/50; toàn pool hợp lệ có thể được lấy mẫu có hoàn lại trong ngân sách update cố định. **Không phải giữ lại 25%/25%/50% dataset.** Việc thêm Billboard phân bổ lại mức tiếp xúc nguồn cũ, chưa cô lập tác dụng thêm data khi giữ nguyên tiếp xúc nguồn cũ. E B13 đã xem mọi crop hợp lệ; F xem 86,93% window Billboard. B16/B19 dùng common train crop 392/260 và CE-development 98/64; recognition vẫn đủ 100/66 crop audio. Crop, window F và recording là các đơn vị khác nhau.

Strict target giữ exact pitch set; backoff E giữ nhãn đã hỗ trợ trước, chỉ rút về base quality phù hợp cho strict-X. Raw reference chi tiết không đổi. Không so B13 strict/whole-record với B19 backoff/crop-first như thể chỉ architecture đổi. JAAH thuộc nghiên cứu feature trước; SECD/isolated-guitar vẫn là kế hoạch auxiliary F. Clip một chord không thay được đánh giá full-song có boundary và accompaniment.

### Bằng chứng chính gần miền bài hát: đối chứng B13

Selected Tetrads theo duration (%), seed 20261119, **cùng contract B13**:

| Họ model / train | Billboard development | GuitarSet development | SWD development |
|---|---:|---:|---:|
| F, control G/S | 42,34 | 25,42 | 53,96 |
| F, +Billboard | 49,80 | 24,96 | 49,16 |
| E, control G/S | 17,94 | 9,58 | 18,98 |
| E, +Billboard | 25,13 | 7,01 | 26,07 |

Thêm Billboard tăng **+7,46 điểm F / +7,19 E trên Billboard** trong recipe cố định này, kèm giảm ở một số miền khác. Đây là bằng chứng liên quan trực tiếp tới mục tiêu đã làm rõ, không chứng minh thêm dataset bất kỳ sẽ tốt. **B13 không chọn checkpoint bằng Billboard development**: vẫn giữ rule chọn G/S của F/E. Điểm Billboard đã được xem, không phải untouched test. Giữ cả hai nhánh làm phép so sánh miền bài hát; cặp +Billboard là candidate gần ứng dụng, chưa phải teacher cuối đủ chuẩn.

E B13 vẫn yếu hơn F rõ rệt ở phép so sánh hệ thống này. E yếu hơn vẫn có thể sửa đúng một số thành phần, nhưng cần đo các trường hợp chỉ E đúng và precision/coverage ngay trên output Billboard của cặp này. Accuracy tổng quan cao/thấp không đủ chứng minh hay bác bỏ complementarity. Không chuyển kết quả agreement/calibration CQT B3 cũ sang cặp này.

### Bằng chứng chẩn đoán E: giữ riêng với bảng miền bài hát

| Điều kiện | Tetrads GuitarSet | Tetrads SWD | Ý nghĩa |
|---|---:|---:|---|
| B19 backoff pooled-token | 15,95% | 18,24% | Reference chẩn đoán G/S; state selected trùng B16 backoff |
| B19 source-normalized loss | 18,77% | 16,85% | Joint screen trượt; candidate riêng GuitarSet, không phải mặc định ứng dụng |
| B17 strict, EOS alpha 0,5 | 12,26% | 21,07% | Candidate decoder frozen, không có weights mới |
| B17 backoff, EOS alpha 1 | 17,33% | 18,98% | Candidate decoder frozen, mean G/S cao nhất trong grid giới hạn đó; đã tune trên development |

Đây không phải bốn nhánh cùng một architecture ablation. Không cộng gain loss B19 với gain decoder B17 hoặc giả định áp dụng được cho B13/Billboard; chưa chạy các tổ hợp đó. Giữ greedy control gốc và kết quả âm.

Những kết luận có bằng chứng cụ thể:

- **Frontend:** repeat B11/B12 cho F lợi ích chroma trên cả G/S ở ba seed; E tăng nhỏ/không nhất quán từng corpus. Recipe/context/rollon khác, không phải kết quả Billboard hay chứng minh chroma tương đương CQT mọi trường hợp.
- **Target:** B15/B16 backoff giảm nhiều strict-X GuitarSet nhưng đánh đổi SWD. B16/B19 tái lập cùng một state; notebook lặp lại không phải seed độc lập.
- **Decoder:** B17 giảm một phần early EOS và lấy lại boundary, nhưng correct stopping/overseg/root/quality vẫn yếu. EOS góp phần, không phải nguyên nhân duy nhất hay bug architecture đã chứng minh.
- **Fitting:** B18 cho thấy root/quality yếu cả khi cấp prefix đúng, đồng thời có development gap. B19 giúp train/development GuitarSet nhưng hại SWD; chuẩn hóa source chưa chữa chung được E.
- **Coverage:** E đã xem hết pool hợp lệ. Gộp epoch đổi cả trọng số nguồn và thứ tự/lặp mẫu; “dùng 100% data” chưa chứng minh chữa được E.
- **Reliability còn mở:** chord hiếm, N/silence và calibration chưa được xác lập. Development G/S hiện không có duration reference N, nên không thể dùng nó để chứng nhận nhận diện im lặng.

Nguồn: [B12 repeat](../FRONTEND_REPEAT_INSTRUCTION.md#imported-gpu-result--7-december-2026), [audit B13](../BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b13-gpu-result--7-december-2026), [B16](../E_TARGET_POLICY_PLAN-VIE.md), [B17](../E_EOS_REVIEW-VIE.md), [lỗi/boundary còn lại](../B17_ERROR_ANALYSIS-VIE.md), [B18](../E_COMPONENT_PROBE_PLAN-VIE.md), [B19](../BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#kết-quả-gpu-b19-đã-kiểm-chứng--8122026). Các đối chứng LR cao, budget dài, augmentation và checkpoint selection vẫn giữ trong report riêng; không rút thành “chưa từng augmentation” hay “thêm epoch sẽ sửa được”.

### Những gì đã chốt và còn mở

**Chốt cho báo cáo hiện tại:** BTC và TE-DS là hai họ đã triển khai; bằng chứng gần miền bài hát hiện tại là B13 chroma; giữ nguyên mọi control/kết quả. GuitarSet là miền phụ cho mục tiêu cả bài hát. B19 vẫn trượt screen cũ. Chưa tuyên bố teacher đủ chuẩn, E pretrained, vượt paper, pipeline pseudo-label calibrated hay student/KD tốt hơn. Không tráo checkpoint giữa bảng để tạo một cặp thắng.

**Chưa chốt:** inference/fusion cuối cùng, corpus weight train cuối, acceptance threshold, tiêu chí teacher trên audio mixed-song mới thực sự chưa dùng, và student policy. Pool hiện tại đã xem nhiều lần. Seed mới/đổi tên stage/xoay fold không tạo evaluation chưa từng tiếp xúc. Cần admit tập audio/annotation full-song mới trước khi tuyên bố end-to-end generalization bài hát mới; lượt này không nói đã lấy được một dataset ngoài cụ thể.

### Audit reliability Billboard đã hoàn tất — 8/12/2026

[Audit B13 chi tiết](../BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#audit-reliability-teacher-b13--hoàn-tất-8122026) và [kiểm chứng độc lập](../../../reports/baselines/billboard-mixture/teacher-audit/verification.json) dùng đủ 110 representative development cho hai cặp đã chọn. Tái lập điểm recognition raw reference của cả bốn model; 840 dòng precision/coverage, 210 complementarity, 45.114 interval từ prediction, match boundary độc lập và 15 kiểm tra liên quan pass. Chưa train weights hay student mới.

+B có Root/Triad component agreement precision 75,04/84,90%, coverage 43,53/75,76%; whole agreement Triad 85,93%/42,68%. Duration chỉ E đúng Root/Triad là 3,83/4,82% eligibility, chỉ xác định được bằng ground truth. Complete agreement precision chỉ 61,67%; rare complete accepted đúng 0. Extension nhận 99,9878% none và chưa hơn comparator luôn-none trên cùng subset. Boundary F1 E ±0,2 giây chỉ 4,66%, F 43,60%; điểm oversegmentation cao của E che việc bỏ nhiều chuyển chord. E không phát N. Chỉ có cơ sở nghiên cứu filter Root/Triad tạm thời, chưa chốt teacher, nhãn rare hay lợi ích timing.

**Việc cụ thể tiếp theo:** khóa protocol pilot student supervised train-only (CE, F, E, ordinary F/E, selective F/E) và control target alignment/loss trước implementation. Chưa suy threshold confidence; comparator frozen-logit/calibration là việc riêng. Giữ F cố định, E là ứng viên filter chưa qualified; không tự retrain E/thêm dataset/triển khai hard pseudo-label này. Vẫn cần evaluation bài hát độc lập và audio matching.

### Cách trình bày với giảng viên

1. Mở bằng sản phẩm: bài hát nhiều nhạc cụ và timeline chord để đánh theo.
2. Nêu giả thuyết frame/event và interface BTC/TE-DS thật; phân biệt conditional probe với inference chỉ audio.
3. Trình bày contract dataset/input, Billboard feature-only và giới hạn held-out data.
4. Đưa đối chứng B13 gần miền bài hát trước; giữ bảng G/S/chẩn đoán E riêng.
5. Trình bày bài học có control: frontend, target, stopping, loss; kèm screen trượt và chord hiếm còn yếu.
6. Nêu khoảng trống: E đáng tin cậy và complementarity calibrated trên audio bài hát chưa được chứng minh.
7. Trình bày audit reliability Billboard đã hoàn tất; tách protocol student đề xuất khỏi kết quả đã chạy.

Có thể kết luận: “Đã triển khai và audit hệ thống frame/event dựa tài liệu, đo tác động khác nhau theo domain của data/recipe, và khoanh vùng điểm yếu E. Mục tiêu là accompaniment theo cả bài hát; kết quả pop-song dựa feature hiện có dẫn tới nghiên cứu reliability tập trung, còn teacher end-to-end đủ chuẩn và student gain vẫn cần bằng chứng.”

[Đối chiếu literature](LITERATURE_COMPARISON.md) giữ setting công bố và khác biệt protocol. Điểm paper và development project phải ở hai panel riêng; cùng tên model/metric chưa đủ để tuyên bố hơn paper.

## Tham khảo sản phẩm/model liên quan — 8/12/2026

[Review DeChord tiếng Việt](DECHORD_REVIEW-VIE.md) và [bản tiếng Anh](DECHORD_REVIEW.md) truy adapter về lv-chordia pretrained (ensemble CNN/BiLSTM + HMM) và biểu diễn gốc. Có ích cho UX luyện theo bài hát và phương án Root/Triad/Bass/7/9/11/13 dự trù, chưa chứng minh KD F/E/student hay lý do tự thay teacher. Không triển khai UI/train mới. Audit reliability Billboard B13 đã hoàn tất ở phần trạng thái hiện tại phía trên.

---

## Snapshot thuyết trình lịch sử — 4–5/12/2026

Giữ nguyên báo cáo gốc bên dưới để truy xuất. Các từ CQT/hiện tại/cuối/bước tiếp theo ở đó áp dụng cho snapshot cũ, không thay quyết định miền bài hát đã cập nhật ở trên.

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


## Implementation giai đoạn student S1 — 09/12/2026

Dừng tối ưu teacher theo yêu cầu. [S1](../../student/S1_INSTRUCTION-VIE.md) triển khai human / human+F / human+E / human+F+E trên cùng student BTC401.578 parameters, hard component targets mới train-only và B13 F/E frozen.17 test mới/49 test liên quan cùng target/profile/train CPU smoke thật đều qua. Data/source exposure và init student khớp; lượng auxiliary label thực tế không được giả định khớp. Chưa có soft KL, selective gate qua hay kết quả chất lượng student. [Notebook](../../../notebooks/student/s01_hard_transfer.ipynb), [proof setup](../../../reports/student/s1-hard-transfer/setup-verification.json); target full Kaggle và8000updates student còn chờ. Giai đoạn này tập trung student học cả teacher và annotation, không gắn nhãn teacher đã tối ưu mới.

### Kết quả student S1 — kiểm chứng 09/12/2026

[Kết quả S1 đầy đủ](../../student/S1_INSTRUCTION-VIE.md), [audit artifact/raw reference](../../../reports/student/s1-hard-transfer/result-verification.json). Bốn student nhỏ chạy đủ 2.000 updates/arm. Billboard Tetrads human/F/E/FE46,606/46,752/46,343/46,567%; FE không đạt screen +1 điểm trước mỗi control. Không tự mở seed y hệt hay promote teacher. Đây là hard Root/Triad từ B13, chưa phải toàn bộ KD. Initialization theo log khớp giữa arm, nhưng dựng lại CPU torch2.15 khác Kaggle2.11; chưa replay GPU/optimizer numerical hoặc review khác họ model. Đề xuất tiếp là so supervision E B13 và B21 B không train, F giữ nguyên; không đổi kết luận screen B21/S1 đã âm. Chưa mở notebook student hay lượt train mới. Trạng thái: [AI handoff](../../../AI_HANDOFF.md).
