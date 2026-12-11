# Xem lại hướng ACR/MSA: E cần đóng góp điều gì?

**Thảo luận mới nhất — 09/12/2026:** S1 đã audit và trượt screen cải thiện. Phần đánh giá sau S1 đề xuất xem E có biên ưu tiên chỉ khi train; chưa chốt protocol hoặc cho phép mở lượt train. Các bước tiếp theo lịch sử bên dưới được cập nhật trong [AI handoff](../../../AI_HANDOFF.md).

## Material Passport

- Ngày: 09/12/2026. Phạm vi: đọc bằng chứng, đề xuất/phản biện hướng nghiên cứu và thiết kế thí nghiệm code.
- Skill áp dụng: `brainstorming-research-ideas`, `creative-thinking-for-research` trong AI Research Skills; `academic-research-suite`, workflow/template experiment-agent plan. Dùng failure analysis, tách thành phần, kiểm tra độ đơn giản và đối chứng có điều kiện dừng.
- Review: **ANALYZED** trên bằng chứng hiện có và nguồn chính. Study selector frozen đã **IMPLEMENT / CHẠY / KIỂM CHỨNG**; pilot student S1 thường đã **IMPLEMENT / SMOKE LOCAL KIỂM CHỨNG**, chờ CUDA full; alternative architecture B21 thực hiện sau đó đã có kết quả âm được kiểm chứng, ghi bên dưới. Đây là review trong cùng agent, không phải đánh giá độc lập bởi model khác hay chứng nhận ARA.
- [English](RESEARCH_DIRECTION_REVIEW.md), [báo cáo teacher](TEACHER_F_E_REPORT-VIE.md), [student draft](../../student/STUDENT_SUPERVISION_DRAFT-VIE.md), [audit B20](../../../reports/baselines/e-encoder-warmup/result-verification.json).

## Khuyến nghị chính

**Giữ B20/B21 đóng và chuyển trọng tâm sang transfer cho student.** Qualification E frozen đã xong: tín hiệu useful mass+0,488 điểm chưa đạt cost gate+1 điểm gốc. Không chạy selective pilot có điều kiện như thể đã qua. Theo đóng góp người dùng làm rõ, đề xuất pilot student thông thường human/F/E/F+E riêng; một selector trượt không bác bỏ mọi KD hai teacher. Không bắt buộc mở thêm chiến dịch tối ưu teacher trước.

Cần thu hẹp câu “đã chốt hai architecture”: BTC và TE-DS/SPLIT là **hai họ kiến trúc reference đã chọn**; chưa phải hai checkpoint teacher cuối cùng đều đạt chuẩn. E vẫn tạm thời. Đóng băng architecture để kiểm soát thí nghiệm khác với chứng minh model đủ tốt cho sản phẩm.

Câu hỏi nghiên cứu: E đang bỏ nhiều chuyển chord và yếu với quality phức tạp, nhưng agreement từng component có thể tăng precision nhãn F được giữ lại. Liệu E chọn đúng thời điểm có ích hơn việc chỉ bỏ bớt nhãn/ưu tiên lớp phổ biến, và lợi ích đó có chuyển sang cùng một student không?

## Bằng chứng và giới hạn suy luận

| Bằng chứng | Kết luận có cơ sở | Chưa được kết luận |
|---|---|---|
| [B13 audit](../BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) | +Billboard F/E Tetrads khoảng 49,80/25,13%; boundary F1 ±0,2s 43,60/4,66%. Timing E hiện yếu. | Mọi event model đều kém; F đã đạt chất lượng sản phẩm. |
| Component agreement B13 | Root precision F-only→agreement 71,51→75,04%, coverage 97,59→43,53%; Triad 80,41→84,90%, coverage 98,28→75,76%. | Precision tăng chứng minh thông tin riêng của E hoặc student tăng điểm. Chưa tách class mix, lượng target và đoạn dễ. |
| Default/complementarity B13 | Extension nhận 99,9878% none; rare complete đúng 0. E-only đúng Root/Triad chiếm 3,83/4,82% cần ground truth để nhận ra. | Precision Extension chứng minh chord phức tạp; agreement khai thác được các sửa sai E-only khi hai teacher bất đồng. |
| [B18](../E_COMPONENT_PROBE_PLAN-VIE.md) | Root/Quality có vấn đề cả train và dev khi prefix đúng, kèm generalization gap trên mẫu G/S đã ghép support. | Chỉ EOS làm E yếu; quality khi được cấp root thật là accuracy inference; probe G/S trực tiếp chẩn đoán Billboard. |
| [B17](../E_EOS_REVIEW-VIE.md) | Phạt EOS có đánh đổi giữa dừng sớm, dừng đúng và segmentation. | Chỉnh decoder thêm chắc chắn giải quyết chord hiếm. |
| B19 | Source-mean loss giúp G nhưng hại S; screen cũ trượt. | Cân bằng nguồn đủ để chữa E. |
| [B20](../E_ENCODER_WARMUP-VIE.md) | Tetrads ứng viên−đối chứng: B +1,128; G −1,079; S +1,329 điểm. Boundary F1 B −3,588 điểm. Screen trượt. | Mọi pretraining đều không hiệu quả; đã thử MSE của paper; thất bại ở budget cố định chứng minh đã hội tụ. |

Precision/coverage của audit có denominator khác nhau vì eligibility và N/known absence; không nhân hai phần trăm như cùng một population. Các dev set đã được xem nhiều lần. Chưa đo generalization trên bài hát độc lập, lợi ích student hay tiết kiệm annotation.

B20 khớp crop/update, không khớp decoder exposure/FLOPs: đối chứng học decoder thêm 400 prefix updates, ứng viên thì không. Đây là so sánh chiến lược trong budget cố định, **không tách riêng quan hệ nhân quả của chất lượng encoder**. Cả hai chọn cap cuối không cho phép tự tăng cap sau khi trượt.

Repo hiện cung cấp thí nghiệm ACR; chưa tìm thấy implementation train/evaluate semantic MSA trong `src`. File hướng dẫn nghiên cứu `.GUILDLINES/ARCHITECTURE_SUGGESTION.md` đề xuất ACR/MSA độc lập rồi ghép timestamp; đó chưa phải benchmark MSA đã chạy. Chord change, beat và ranh giới verse/chorus khác nhau. Không đưa MSA vào làm lời giải chưa kiểm chứng cho E trong lượt này.

## Đối chiếu paper và đóng góp có thể bảo vệ

[Paper event §§2.3/3.1](https://arxiv.org/html/2604.24386v1) dùng CQT và similarity-MSE pretraining với data/evaluation/training khác. Frame CE B20 không phải phương pháp ấy; không dùng điểm paper để xếp hạng trực tiếp hệ thống hiện tại. [Source đã pin](https://github.com/KimLeekyung/ACR_seq2seq/tree/96f5d8c15eacff7da7f24eff61252393f205e5d6).

[Paper ACR pseudo-label/KD §3.2.4](https://arxiv.org/html/2602.19778v1) đã nghiên cứu confidence-selective KD từ pretrained BTC. Vì vậy “ACR + teacher + selective KD” nói chung chưa đủ mới. Đóng góp khả dĩ ở đây là kiểm chứng **component selection giữa frame/event teachers có alignment dự đoán**, so với F-only, confidence và đối chứng cùng lượng/phân bố target. Hiện đó vẫn là giả thuyết.

[Harmony Transformer §§3.3–3.4/4.1](https://archives.ismir.net/ismir2019/paper/000030.pdf) điều kiện hóa recognition bằng chord change dự đoán và regionalized embeddings, có setting audio NNLS-chroma và [code](https://github.com/Tsung-Ping/Harmony-Transformer). Output đơn giản hơn nên head 170 ký hiệu cần adaptation được kiểm chứng. Đây là cơ sở cho phương án khác, chưa phải thay E đã biết hiệu quả.

Hai architecture khác nhau không chứng minh error độc lập: cùng corpus và harmonic priors vẫn gây lỗi tương quan. F có xác suất 170 lớp theo frame; E có xác suất 289 tokens điều kiện theo history, không trộn logits trực tiếp hoặc dùng lại threshold0,9 chưa calibration. Thử nghiệm hard component bên dưới tránh claim hai loại soft probability tương đương. Hướng đóng góp mới là ứng viên nghiên cứu, chưa được chứng nhận novelty bằng tìm kiếm toàn diện.

## Các hướng đáng cân nhắc và phản biện

| Hướng | Điểm hợp lý | Phản biện / quyết định |
|---|---|---|
| Thêm epoch/LR/seed TE-DS | Cả hai B20 chọn cap. | Các budget/LR trước có kết quả trái chiều/âm; chưa có cơ chế phân biệt rõ. Không mở lại B20 để tìm cấu hình thắng. |
| CQT native + MSE đúng paper | Gần paper hơn, chưa bị B20 bác bỏ. | Thiếu Billboard audio; làm riêng G/S đổi miền mục tiêu, representation và recipe. Tốn kém, hoãn. |
| Crop ngắn/beam/timing constraints | Có thể giảm lỗi history/stopping. | Root/Quality đã yếu với history đúng; context ngắn có thể hại hòa âm. Cần control riêng, chưa ưu tiên. |
| E′ boundary-aware/segment pooling tham khảo HT | Tránh cùng lúc sinh time và chord token; NNLS24 dùng được ba corpus. | Thêm boundary model, pooling và head 170 lớp là nhiều thay đổi. Đây là lựa chọn kiến trúc hợp lý nhất **nếu sau này ưu tiên teacher E độc lập mạnh hơn**, không phải sửa nhanh đã biết hiệu quả. Không lấy boundary F rồi gọi E độc lập. |
| Thêm corpus/synthetic/embedding | Có thể đa dạng hòa âm/timbre. | Rủi ro domain/alignment/nhãn; không cô lập lỗi hiện tại. Hoãn tới khi chỉ ra support thiếu cụ thể. |
| E frozen làm selector | Sát đóng góp hai-teacher, dùng output đã có. | Có thể chỉ chọn lớp phổ biến/đoạn dễ. **Ưu tiên kiểm tra với F-only matched null.** |
| Train KD đầy đủ ngay | Đo mục tiêu cuối cùng. | Khác soft/hard loss và lượng target gây nhiễu kết luận về E. Đi qua gate tối thiểu bên dưới. |
| MSA hỗ trợ E | Section context có ý nghĩa âm nhạc. | Chưa có nhánh semantic đủ chuẩn; section không phải chord boundary. Tách riêng. |

Không giữ E bằng mọi giá chỉ để đủ câu chuyện hai teacher. Cũng không bỏ E chỉ vì accuracy tổng thấp hơn: selector cần thông tin phân biệt hữu ích, không cần thắng mọi metric.

## Thí nghiệm A tối thiểu: E chọn thời điểm có ích không?

**Loại:** phân tích frozen outputs, 0 optimizer updates, không cần corpus/notebook/GPU mới. **H1:** agreement E thật giữ được nhiều supervision component đúng hơn một bộ chọn F-only có cùng thời lượng nhận và cùng phân bố component F dự đoán.

**Đầu vào:** hai ZIP B13 gốc, cặp +Billboard frozen, [split](../../../splits/billboard-v1.csv) và [contract audit](../../../configs/baselines/billboard-teacher-audit.json). Primary descriptive screen trên 110 đại diện Billboard dev hiện có. G/S chỉ là transfer diagnostics phụ nếu có output frozen tương đương. Không thay bằng B20, không chọn lại checkpoint.

**Mask thật `M_E`:** component agreement Root/Triad đang có, chỉ từ prediction timeline. Auxiliary label luôn từ F. Reference chỉ chấm kết quả, không tạo mask; X abstain, N không có Root/Triad target, giữ gap/seam.

**Null bắt buộc:** tạo 31 mask F-only xác định trước. Trong từng recording × component × ký hiệu chord đầy đủ F dự đoán, nhận **đúng cùng tổng thời lượng operational** với `M_E`. Cách này cũng giữ marginal component và tránh class mix theo quality F làm nhiễu. Chia block một giây giao với khoảng F có nhãn xác định, xáo thứ tự bằng seed rồi chọn tới quota; chỉ cắt/weight block cuối để khớp duration. Không dùng truth/correctness/reference quality/eligibility để chọn hay khớp. Giữ được class mix, bias majority và lượng target, nhưng bỏ thông tin thời điểm từ E. Seed 20261119…20261149 là lần lấy mask, không phải training seeds độc lập. Control này mượn quota tổng của E để làm ablation, không phải bộ lọc triển khai hoàn toàn không cần E hay bằng chứng tiết kiệm compute.

Giữ F không lọc và các comparator hằng major/none hiện có làm tham chiếu. Chưa cần thêm time-shuffled E trong phép thử nhỏ nhất. Muốn nói hơn confidence filtering thì phải có comparator ấy; export hiện thiếu full F logits, không bịa confidence từ argmax.

**Primary:** mỗi component tính `U = giây target được nhận đúng / toàn bộ giây reference component hợp lệ`. Lấy U của E thật trừ mean 31 null, rồi mean ngang Root/Triad. Denominator cố định đo lượng supervision có ích. Báo riêng precision (tính cả false positive trên N thật), coverage hợp lệ, tổng duration nhận, unknown/unscorable và support quality/non-major. Khớp operational duration không đồng nghĩa khớp duration chấm được.

**Phân tích:** bootstrap ghép cặp theo work group của đại diện Billboard, 1.000 lần, seed 20261209. Giữ Root/Triad cùng group; mỗi recording dùng mean numerator của null. Mỗi bootstrap draw tính lại tỷ số tổng correct duration / tổng eligible duration; không average precision theo bài hoặc coi frame là replicate. Khoảng bootstrap là độ bất định mô tả trên data/teacher đã tiếp xúc, không phải significance của test độc lập. Không coi frame, component hay 31 mask là bài hát độc lập. Báo mean và độ dao động giữa null; không chọn mask có kết quả đẹp.

**Gate chi phí đề xuất, khóa trước khi tính các null mới:** mean ΔU ≥1 điểm phần trăm, cận dưới khoảng bootstrap mô tả 95% >0, không component nào ΔU <−0,5 điểm; precision mỗi component không thấp hơn matched-null mean quá 1 điểm. Vẫn báo non-major bất kể kết quả. Nếu chỉ giúp common chords thì không claim rare. Đây là rule quyết định có đáng dùng compute student, không đổi screen B20 hay chứng nhận teacher cuối cùng.

**Dừng:** trượt → không phân bổ selective pilot có điều kiện theo gate thực dụng; hiệu ứng dương dưới ngưỡng không đồng nghĩa không có thông tin. Đạt → chạy B. Kết quả đã xong bên dưới và câu hỏi ordinary KD rộng hơn của người dùng tách khỏi admission rule này. Thiếu support quan sát được là chưa kết luận, không biến thành bằng chứng dương; giữ counts rồi dừng. Kết quả âm không bác bỏ mọi cách dùng E có thể tồn tại.

**Setup/output:** tái dùng Python/NumPy/mir_eval và helper interval/label. Thiết kế đã chọn được triển khai thành `python tools/qualify_e_selector.py`. Bảng đã kiểm chứng ở `reports/student/e-selector-qualification/`, mask chỉ để đánh giá dev ở ignored `runs/e-selector-qualification/`. [Protocol/kết quả thực thi](../../student/E_SELECTOR_QUALIFICATION-VIE.md). Log từng recording, cap phân tích 30 phút, giữ lỗi và xem nguyên nhân; không tự retry hoặc mở sweep. Trước full pass phải kiểm tra quota, mask không phụ thuộc GT, N/X/padding, deterministic draw và tally biết đáp án.

## Thí nghiệm B có điều kiện: pilot student nhỏ nhất

Chỉ sau A đạt; **đề xuất, chưa implement/chạy**. Compact BTC frame student cùng nhau: NNLS24 thay CQT trong bản thảo lịch sử, 170 ký hiệu, bốn blocks/width64, bốn attention heads. Phải đo parameter count và kiểm tra shape/memory trước khi đóng config chạy được.

| Arm | Objective | Câu hỏi |
|---|---|---|
| S0 | Human CE | Baseline supervised nhỏ |
| S_F_all | Human CE + mọi target Root/Triad F xác định | Hard transfer không lọc có ích không? |
| S_F_match | Human CE + mask F-only khớp duration/value | Control lượng target, class mix và regularization |
| S_FE | Human CE + F target qua agreement E thật | Giá trị tăng thêm của selector E |

Chạy inference teacher mới **chỉ trên train**, weights B13 frozen; E tự sinh, không boundary/prefix gold. Không đưa prediction dev vừa audit vào train student. Match null riêng trên train bằng prediction và quota, dùng cố định mask seed20261119, không chọn mask theo kết quả. F/student giữ scalar train-only của F; E giữ raw NNLS/LayerNorm. Align native timeline về student grid bằng interval nửa kín; reference boundary không quyết định alignment/mask.

Setting nháp chung: seed20261119, mỗi arm 2.000 updates, global/microbatch16/16, window108 frames, crop draws G/S/B25/25/50. Khởi tạo student và luồng draw khớp. Adam LR1e-4, betas(0,9;0,98), eps1e-9, weight decay0; LR còn nửa sau1.000, một phần tư sau1.500; không augmentation/early stopping. Chọn best Billboard dev Tetrads sớm nhất khi bằng, đo mỗi100 updates; báo selected/terminal cả ba nguồn. Đây là lựa chọn pilot từ policy controller đã có, chưa tối ưu hyperparameters. Profile có thể từ chối cấu hình không khả thi trước full run, không đổi protocol sau khi xem kết quả.

Các arm hard-transfer cùng `L = L_human + 0.1 L_aux`. Xác suất component là tổng softmax chord của student; giữ N/X trong denominator đầy đủ. Average hai loss component có mask trên **toàn bộ transfer duration quan sát được**, không chỉ duration nhận. Human CE và mask nhãn thật giống nhau mọi arm; không lọc target teacher bằng GT correctness. S_F_match/S_FE khớp lượng/value; S_F_all chủ đích đo dùng mọi target. Target auxiliary bị từ chối cho contribution0, không tự thay bằng gold target.

Primary so S_FE với cả S_F_match và S_F_all, không chỉ S0. Screen gợi ý: Billboard Tetrads tăng ≥1 điểm so cả hai, không G/S giảm >1 điểm so một trong hai, Billboard boundary F1 ±0,2s không giảm. Nếu một seed dương, xác nhận hai seed ghép cặp bổ sung cho các control liên quan; giữ mọi kết quả. Âm thì dừng selector, không tune mask/lambda để cứu kết luận. Budget 8.000 student updates + profile độc lập và chi phí inference target teacher cần đo. Chưa hứa runtime; cap đề xuất hai GPU-giờ tạo target, 90 phút/arm, xem lại trước execution, log tiến độ và không tự retry.

Pilot này kiểm tra **E làm selector hard supervision**, chưa phải soft KD thông thường, E cung cấp nhãn tốt hơn hay trực tiếp truyền timing E. Trước claim KD hai-teacher rộng hơn phải thêm E-only và ordinary F/E cùng loại target/loss, whole-chord so component selection, F-confidence với budget logits/calibration đã nêu; F soft KD là objective riêng. Không so các loss khác nhau rồi gán toàn bộ gain cho selection.

## Phạm vi, MSA và điều kiện dừng

Annotation + teacher trên cùng train có nhãn kiểm tra regularization/compression, không tạo thêm recording độc lập đã được annotate hay chứng minh tiết kiệm nhãn. Nghiên cứu L/U sau này phải chia quyền truy cập nhãn trước khi train teacher. Chia lại dev đã xem hoặc thêm seed không tạo test mới. Vẫn cần audio/nhãn bài hát phối nhiều nhạc cụ độc lập để xác nhận trọn audio → extraction → chord/player.

MSA tiếp tục là nhánh inference/baseline độc lập, có metric functional labels và section boundary riêng, sau đó ghép timestamp theo audio gốc. Chord boundary tốt hơn không đồng nghĩa nhận diện verse/chorus tốt hơn. Chưa chọn joint ACR/MSA training hay đổi MSA architecture trong review này.

Việc được ưu tiên là **thiết kế/qualification A**, không phải thêm notebook train TE-DS. B20 giữ trạng thái đã đóng. A trượt thì ưu tiên bằng chứng supervised/F-only student; nếu đổi mục tiêu thành E độc lập mạnh hơn, E′ tham khảo HT phải có study riêng giữ nguồn/nhãn và control adaptation/architecture rõ ràng. Chưa có cơ sở gọi E hiện tại là “final” hoặc claim project hơn các hệ thống công bố.


## Ý tưởng E′ kết hợp hai paper — trao đổi ngày 9/12/2026

Người dùng đề xuất nghiên cứu architecture mới dựa trên Harmony Transformer và paper event-sequence. Đây là ứng viên có cơ sở, chưa phải model thay thế đã chọn, reproduction của hai paper hay chạy lại B20 đã thất bại. Cập nhật concept này chưa tạo code/config/notebook hoặc chạy thí nghiệm.

Kế thừa **boundary dự đoán và tổng hợp thông tin vùng** từ [HT](https://archives.ismir.net/ismir2019/paper/000030.pdf), **nhận dạng theo event và chia sẻ Root/Quality** từ [paper event](https://arxiv.org/html/2604.24386v1). Ứng viên không nhất thiết giữ decoder autoregressive Time/Root/Quality. Luồng có thể là NNLS24 → temporal encoder chung → boundary head → segment pooling → một dự đoán Root/Quality cho mỗi đoạn → chord events có thời gian. Boundary phải do E′ tự dự đoán, không lấy F hay ground truth. Đây là output theo segment; chỉ thêm pooling kiểu HT rồi xuất nhãn từng frame thì vẫn là segmentation-aware frame model.

Cách này bỏ kênh lỗi EOS/history của sequence decoder cũ, không tự giải quyết mọi lỗi recognition. B18 cảnh báo identity chord vẫn có thể yếu khi timing đúng. Bỏ sót boundary gộp nhiều chord thật vào một span; quá nhiều boundary làm vỡ hold. Cần chấm cả recognition, boundary, N/X và quality support, không chỉ độ mượt. Ban đầu giữ NNLS24 và 170 ký hiệu hợp lệ để dùng cả ba corpus đã admit. Head factorized phải giữ kết hợp Root/Quality hợp lệ, phân biệt N/X; không ghép tùy ý argmax của các component.

Ablation tối thiểu sau này: (A) cùng encoder, readout flat170 theo frame và auxiliary boundary loss; (B) giữ như vậy nhưng segment pooling + flat170; (C) segment pooling + Root/Quality factorized. Giữ nguồn/split, policy khởi tạo, cơ hội tuning, exposure budget và cách weight loss; không âm thầm đổi duration-weighted thành event-weighted giữa A/B/C. Nhờ vậy tách được tác dụng pooling và factorization. TE-DS cũ chỉ là context lịch sử; muốn claim hơn TE-DS công bằng phải có lượt TE-DS mới cùng điều kiện.

Gold spans được dùng supervise train và oracle diagnostic riêng, không dùng trong inference thực tế/target student. Train trên gold spans nhưng infer bằng predicted spans có exposure mismatch. Boundary hard-threshold/argmax không tự truyền gradient từ recognition về boundary head: phải thiết kế contract train hai giai đoạn hoặc approximation differentiable có cơ sở trước implementation. Có hai loss chưa đồng nghĩa đã joint end-to-end đúng.

Bằng chứng operational là Tetrads với boundary tự dự đoán và boundary P/R/F1. Điểm oracle-boundary chỉ chẩn đoán: oracle cũng yếu thì chỉ cải thiện segmentation là chưa đủ; oracle mạnh nhưng predicted yếu thì localization/error propagation là nút thắt đáng kiểm tra tiếp. Chưa có claim E tốt hơn, chord hiếm, novelty hay KD benefit trước đối chứng. Proposal selector rẻ trước đó vẫn có thể chọn; nhánh architecture mới là cách phân bổ công sức khác, không tự mở cả hai study đồng thời.


## Kết quả B21 theo lựa chọn người dùng

Alternative architecture phía trên đã implementation và [kiểm chứng](../E_SEGMENTAL-VIE.md). Billboard Tetrads frame-flat/span-flat/span-factor50,50/48,25/44,96%; boundary F1 cuối32,62/39,67/38,58%. Pooling giúp timing cuối nhưng giảm recognition/SWD; factorization không có lợi ích qua admission. Hai candidate trượt screen gốc. Oracle span-flat Billboard56,25% chỉ ra ảnh hưởng privileged-span mismatch, không phải teacher triển khai. F1 head boundary giảm dù output chord mượt hơn. Đóng B21, không tự sweep threshold/loss/seed/data hay promote. Adaptation này không bác bỏ hai paper hoặc mọi event architecture. Phép kiểm tra selector không train sau đó đã xong (kết quả dưới); gate áp dụng selective pilot, không phủ định mọi objective hai teacher thông thường. Cặp B13 tạm thời giữ nguyên; A vẫn là frame recognizer. Giữ cả ba kết quả, không xem A là bằng chứng đã có event teacher mới.


## Qualification E-selector hoàn tất và trọng tâm student — 09/12/2026

[Phân tích đã triển khai](../../student/E_SELECTOR_QUALIFICATION-VIE.md) dùng110 đại diện Billboard B13 gốc,31 null mask khớp chính xác duration/full chord F và1.000 paired work-group bootstrap draws. ΔU Root/Triad+0,581/+0,394 điểm; mean **+0,488**, interval mô tả95% **[+0,276;+0,710]**. Chỉ trượt gate mean gain≥1. Precision thật/null: Root75,04/73,74%, Triad84,90/84,40%. Đây là tín hiệu chọn supervision dương nhỏ có điều kiện trên dev đã xem, không phải E không có thông tin hay student/KD đã tốt lên. Supported non-major mean ΔU gần0, chưa có rare supervision gain.

10 test,7.260 mask lưu và tally ALL audit cũ đều xác nhận; sweep interval gốc độc lập khớp264 row trên bốn bản thu. [Summary](../../../reports/student/e-selector-qualification/summary.json), [verification](../../../reports/student/e-selector-qualification/verification.json).90,23 giây CPU, không inference/update teacher hay train student. Giữ kết quả trượt gate thực dụng; không tune đến khi qua hoặc chạy experiment B có điều kiện như kết quả dương.

Người dùng xác nhận đóng góp là hai teacher khác cách tiếp cận kèm annotation thật giám sát một student, không phải teacher standalone mạnh hơn. Vì vậy đề xuất protocol riêng **human-only / human+F / human+E / human+F+E** để thử ordinary transfer trực tiếp. Một cost gate selector không phủ định câu hỏi lớn này; lượt hiện tại cũng chưa đo nó. Giữ frozen F BTC/E TE-DS, B20/B21 đóng. Mọi arm có annotation CE, prediction teacher mới phải train-only. Hard-label transfer và soft KD có claim/export riêng; không average logits frame với token autoregressive không tương đương. Selective FE/matched-mask tiếp tục hoãn; command phân tích không ngầm mở sweep threshold/lambda hay training mới.


## Implementation student thông thường S1 — 09/12/2026

Người dùng đã cho làm [S1](../../student/S1_INSTRUCTION-VIE.md): bốn BTC student nhỏ khởi tạo mới, control human/F/E/FE luôn có annotation CE, ordinary hard Root/Triad transfer, G/S/B25/25/50 và B13 teacher frozen. Gate selector âm không đổi; không claim selective/confidence hay soft KL. Target train-only smoke thật và tám stage CPU đã hoàn tất;49 test liên quan qua. Preflight giữ9593 train windows (361 human-unknown-only) và3950 crop E inference trên645 recording train. Student401.578 parameters. [Notebook](../../../notebooks/student/s01_hard_transfer.ipynb), [receipt](../../../reports/student/s1-hard-transfer/setup-verification.json). CUDA full một seed2000updates/arm còn chờ; gain dương cần paired-seed/control realized target mass trước claim rộng hơn.

## Đánh giá thẳng sau S1 và các hướng rẽ — 09/12/2026

**Chỉ thảo luận.** Người dùng yêu cầu nhận định thật lòng, phản biện và hướng đáng nghiên cứu hơn. Dùng skill `brainstorming-research-ideas` (bắt đầu từ vấn đề, phân tích thất bại, kiểm tra tính đơn giản) và `creative-thinking-for-research` (đổi cách đặt vấn đề, đảo giả định, đổi mức frame/event). Chưa chọn protocol hay thêm adapter/notebook/data/lượt train. S1 vẫn là screen âm đã hoàn tất.

### Nhận định và phản biện

Đề tài còn khả thi ở quy mô đồ án chuyên ngành, nhưng chưa có bằng chứng hai teacher cải thiện student. [S1](../../student/S1_INSTRUCTION-VIE.md) cho Billboard Tetrads human/F/E/FE46,606/46,752/46,343/46,567%, không đạt gate. Student nhỏ và kết quả âm có đối chứng là bằng chứng nghiên cứu/engineering, không phải chứng minh hai teacher hữu ích.

Các phản biện chính: khác architecture chưa chắc khác lỗi một cách bổ sung; E yếu có thể truyền nhiễu; annotation đầy đủ đã có những hard component đang sao chép; S1 biến cả hai teacher thành Root/Triad cứng theo frame, chưa trực tiếp truyền cấu trúc event. Development đã xem nhiều lần nên không suy tổng quát hóa. Cả bốn chọn mốc cuối budget, chưa chứng minh hội tụ. FE còn giảm một nửa slot của F để thêm E, lượng auxiliary thực nhận khác nhau. Đó là lý do làm phép thử cơ chế có giới hạn, chưa phải căn cứ khẳng định soft KL, thêm data hay thêm epoch sẽ sửa được.

Cách dẫn dắt nghiên cứu cũng cần thay đổi: chúng ta đã dành nhiều công cho standalone teacher trước khi đo lợi ích student. Cặp B13 là mốc tái lập, chưa được chứng minh tối ưu. Nên kiểm tra đúng loại kiến thức muốn truyền và có control F-only đủ mạnh trước khi mở chiến dịch teacher tiếp.

Không mặc định E giỏi timing vì tên event-based. Boundary F1±0,2s của E B13 là4,66%, F43,60%; B21 B có final boundary F139,67% trong study khác. Đây chưa phải đối chứng riêng architecture, nhưng không chứng minh E là chuyên gia timing hơn F. Oracle-span Tetrads B21 B56,25 so với operational48,25% chỉ là chẩn đoán có thông tin ưu tiên, không phải score triển khai hay lời hứa student sẽ lấy lại được chênh lệch đó.

### Các phương án đã cân nhắc

| Phương án | Nhận định |
|---|---|
| Chạy thêm seed S1 y hệt | Không chọn sau screen âm; chưa có recipe thắng để xác nhận |
| Thêm corpus ngay | Hoãn; đổi miền/support nhưng chưa tách lỗi supervision |
| Tăng budget tất cả student | Có thể nghiên cứu optimization vì mốc cuối còn tăng; chưa chứng minh E sẽ giúp |
| Dùng B21 B làm E thông thường | Diagnostic checkpoint có sẵn nhỏ nhất; standalone tốt chưa đủ kết luận transfer |
| Ưu tiên cố định teacher theo Root/Triad | Ý tưởng cũ của người dùng; precision train có điều kiện chưa dùng làm trọng số deployment |
| Routing teacher theo từng mẫu đã calibration | Cần calibration và control mass/composition |
| F dạy chord, E dạy thời gian dự đoán | Chỉ đáng làm nếu E có thông tin timing bổ sung so với F |
| Truyền quan hệ/consistency theo thời gian | Phải so với quan hệ từ F và smoothness thông thường |
| E biết biên chuẩn chỉ trong train | Cách đổi vai trò đáng xem xét nhất trong setting đã có nhãn; mới đề xuất |
| Giảm lượng nhãn cho student | Không gọi giảm tổng chi phí annotation nếu teacher đã học toàn bộ nhãn đó |
| Soft KD toàn chord từ F | Comparator objective hữu ích; chưa chứng minh thêm E có lợi |
| Student supervised/F-only + ứng dụng và phân tích âm | Phương án dự phòng hợp lý nếu các thử nghiệm E có giới hạn tiếp tục âm |

### Hướng rẽ đề xuất: frame teacher và event teacher có thông tin ưu tiên trong train

Teacher chỉ dùng khi train student không nhất thiết phải tự làm trọn bài toán nhận chord ở inference. Với bài **thuộc train đã có nhãn**, có thể dùng biên chord chuẩn để event recognizer frozen gom feature theo vùng, rồi cung cấp phân phối chord mềm hoặc representation đã học. F dạy mức frame, E dạy mức region. Student lúc validation/test/inference chỉ nhận feature thông thường, không có biên hay nhãn. Đây là quay lại ý tưởng oracle-event P2 dưới vai trò training-only khác, không phải một primitive chưa từng thử hay score teacher tự hoạt động.

[Unifying distillation and privileged information](https://arxiv.org/abs/1511.03643) cung cấp nền tảng cho việc tận dụng thông tin chỉ có khi train. [Relational Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.pdf) gợi ý xem xét quan hệ giữa biểu diễn thay vì chỉ argmax từng mẫu. Hai bài này không chứng minh adaptation ACR cụ thể của ta là mới hay sẽ thành công.

Ưu tiên B21 B sẵn có để kiểm tra tính khả thi, chưa xây architecture khác. Giữ checkpoint selected đã khóa; không chọn lại bằng oracle validation. E phải tự dự đoán distribution/feature, không nhận sẵn chord identity làm output. Việc gộp region của student có thể chỉ dùng trong loss train, không bắt student có region khi inference.

**Phản biện mạnh nhất:** annotation đã có biên, gain có thể chỉ từ segment regularization/gold pooling chứ không từ E. Không trình bày biên chuẩn như kiến thức do E khám phá. Control khái niệm tối thiểu: human-only; human+F theo frame; cùng baseline đó+F theo region; cùng baseline đó+E theo region. Hai nhánh cuối dùng **cùng biên train, duration, loại target/output, hệ số và normalization**. Như vậy mới hỏi E có giúp hơn việc cho F cùng thông tin region không. Nếu có tín hiệu dương, direct gold-region CE/regularization là comparator bổ sung cần xét. Trước implementation phải chốt vocabulary/order/probability alignment và N/X; không coi logits frame BTC bằng logits token TE-DS.

Hướng này thu hẹp claim thành **supervised compression dùng thông tin ưu tiên chỉ trong train**. Không thể tự tạo pseudo-label E cho bài không nhãn nếu chưa có nguồn biên khác; không nhận claim tiết kiệm nhãn chỉ vì giảm nhãn student trong khi teacher đã thấy toàn bộ. Ứng dụng vẫn audio→chord vì triển khai mỗi student. Có thể giữ ba corpus/chroma hiện tại, chưa cần thêm audio Billboard.

### Prior art, novelty và điều kiện dừng

ACR pseudo-label/selective KD đã có ở [Phan và cộng sự](https://arxiv.org/html/2602.19778v1); pipeline nhiều audio không nhãn của họ khác pilot đầy đủ annotation của ta. Tra cứu cũng thấy [abstract IEEE về Heterogeneous Knowledge Distillation for Automatic Chord Recognition](https://ieeexplore.ieee.org/abstract/document/11682444), mô tả teacher CNN/BLSTM/Transformer. Đây mới là **đầu mối trùng lặp ở mức abstract**; chưa lấy toàn văn và chưa đối chiếu metadata độc lập trong lượt này. Generic nhiều teacher/trọng số cũng đã có prior art. Không tuyên bố novelty chỉ từ số teacher hoặc vì search hẹp chưa ra đúng tên phương án.

Khuyến nghị kế tiếp vẫn là **qualification nhỏ không train**, chưa tự mở architecture hoặc 8.000 updates mới. Kiểm tra E frozen có thêm thông tin region/component hữu ích so với F trên miền đã khớp không. Nếu chọn hướng privileged, cần khóa riêng controls trên và chấm student độc lập trên held-out Tetrads/timing trong budget cố định; gain oracle teacher khi train không phải endpoint. Có tín hiệu dương mới xác nhận seed cặp; nếu E không hơn control F-region/direct annotation liên quan thì không giữ E chỉ để bảo toàn câu chuyện hai teacher. Giữ các screen âm cũ và phương án supervised/F-only. Người dùng chưa chọn hướng rẽ này.


## Phản biện giả thuyết frame/event — 9 December 2026

Người dùng làm rõ cơ chế mong muốn: F cung cấp bằng chứng theo thời gian chi tiết; E tạo vùng hợp âm nhất quán; student học cả hai cùng annotation thật. Đây là **giả thuyết lỗi có thể bù nhau**, chưa phải hệ quả tất yếu của tên architecture. Phương án privileged-region ở phần trước vẫn là lựa chọn khác chưa được chọn. Lượt này chỉ phân tích và ghi docs, không đổi teacher, loss hay notebook.

### Những điểm có thể làm hỏng lập luận

- **Đầu ra theo frame không có nghĩa chỉ nhìn cục bộ.** BTC hiện tại có attention hai chiều trong108 frame. Đầu ra event cũng không bảo đảm đúng biên. Dự đoán một C:maj suốt chuỗi C:maj → G:maj → A:min rất ít phân mảnh nhưng bỏ cả hai lần đổi chord. Phải đo cả cắt thừa và gộp sai.
- [B13](../BILLBOARD_MIXTURE_INSTRUCTION.md) trên Billboard có boundary F1 ±0,2s F43,60/E4,66%; recall biên của E chỉ2,63%. Chưa có cơ sở gọi E hiện tại là chuyên gia timing. [B21](../E_SEGMENTAL.md) span-flat tăng timing so với frame-flat đối chứng39,67/32,62% nhưng giảm Tetrads48,25/50,50%. Đây là đánh đổi đã quan sát, chưa phải bù trừ thành công. So B13 với B21 chỉ là bối cảnh lịch sử vì điều kiện train khác nhau.
- **Lọc agreement khác với học sửa lỗi.** Nơi F sai/E đúng chính là nơi hai teacher bất đồng; mask chỉ giữ agreement loại luôn tín hiệu đó. Agreement có thể tăng precision nhãn, nhưng chưa chứng minh student học được phần E sửa cho F. Hai architecture khác nhau vẫn có thể sai cùng kiểu.
- **S1 chỉ thử một phần ý tưởng.** Nó truyền nhãn cứng Root/Triad lên lưới frame, chưa có mục tiêu riêng cho boundary, duration hoặc quan hệ trong vùng. Nhãn đó có thể truyền timing gián tiếp, nhưng không cô lập cơ chế truyền cấu trúc event. Kết quả âm ở budget cố định vẫn phải giữ. Việc checkpoint tốt nhất nằm cuối và còn tăng giới hạn kết luận hội tụ, không tự cho phép kéo dài run.
- Có thể gọi cách đó là **hard distillation / teacher-assisted supervision**. Soft KD cần phân phối; selective KD cần quy tắc chọn/trọng số rõ. S1 không phải soft KL distillation. Teacher và student dùng cùng tập có nhãn vẫn có thể giúp regularization/compression, nhưng chưa chứng minh thêm dữ liệu độc lập hoặc tiết kiệm annotation.

### Xét các nguyên nhân người dùng nêu

| Giả thuyết | Đánh giá dựa trên bằng chứng |
|---|---|
| Chroma làm mất thông tin quan trọng | Có thể đúng với một số phân biệt. Chroma gộp các cao độ cách nhau octave, không gộp mọi chord cùng root: C–E–G khác C–Eb–G. NNLS24 còn tách bass/treble nhưng mất chi tiết register/phổ. Hai teacher cùng đầu vào mất thông tin không thể tự tạo lại bằng chứng bị mất chỉ nhờ KD; ngữ cảnh vẫn có thể giúp giải mơ hồ. |
| Vì chroma nên E yếu | Chưa cô lập được. [Ba seed đối chứng frontend](../FRONTEND_REPEAT_INSTRUCTION.md): CQT→chroma F GuitarSet23,01→25,71%, SWD46,97→53,33%; E8,68→10,32% và16,14→17,14%. Chroma có ích trong recipe này, chưa chứng minh luôn hơn hoặc tương đương CQT. |
| Cần thử nhiều architecture hơn | Trước hết cần kiểm tra độ trung thành với cơ chế nguồn. TE-DS đã là encoder–decoder. B21 dùng encoder với pooling theo hard cuts; loss nhận diện không truyền gradient qua việc chọn cut. Đây là adaptation, không phải tái lập đầy đủ hai bài nguồn. LSTM/BiLSTM có thể là control nhưng chưa phải lời giải đã có bằng chứng. |
| Metric của ta quá khắt khe | [HT](https://archives.ismir.net/ismir2019/paper/000030.pdf) dùng26 lớp thiên major/minor nên không thể so headline với170-symbol Tetrads. [Bài event](https://arxiv.org/html/2604.24386v1) đã chấm Tetrads và năm fold. Không thể giải thích khoảng cách với bài đó chỉ bằng metric nghiêm hơn. Cần khớp mapping, N/X, thời gian chấm, nguồn và split; giữ Tetrads chính, bổ sung timing. |
| Chưa hề pitch augmentation | Không đúng cho toàn project; đúng với recipe S1 hiện tại. [Repeat CQT cũ](../../p2/guitarset/GUITARSET_TRANSPOSITION_REPEATS.md) cho E dùng biên thật+3,36 điểm, F−0,10; [B14](../E_AUGMENTATION_INSTRUCTION.md) trộn pitch/recrop cho kết quả không nhất quán. Chưa bảo đảm E tự dự đoán biên hiện tại sẽ cải thiện. Transpose đổi root, giữ quality, nên không tự cân bằng chord quality hiếm. |

Nếu thử transpose chroma sau này: xoay riêng từng block12 bass/treble và đổi root/bass của nhãn tương ứng, giữ N/X. Xoay cả vector24 sẽ trộn vai trò hai block. Xoay feature không bảo đảm giống pitch-shift waveform rồi chạy lại NNLS. MusicGen/waveform features cần audio đã thu nhận; chroma Billboard không khôi phục được audio đó.

[Bài2512.22621, §§5.3–5.7](https://arxiv.org/html/2512.22621v1) ghi nhận pitch có ích trong cấu hình của nó; generative features không giúp, beat-wise không tăng accuracy tổng thể. Điều kiện dùng transition thật là oracle. Các kỹ thuật này có bằng chứng khác nhau, không phải danh sách cải tiến chắc chắn đang thiếu. MusicGen đổi representation/pretraining; beat-wise thêm phụ thuộc vào nguồn timing, không đơn thuần là augmentation.

### CSV của Billboard và windows của Harmony Transformer

**Dữ liệu dạng số không cản trở tạo windows.** [Preprocessing chính tác giả](https://github.com/Tsung-Ping/Harmony-Transformer/blob/master/Preprocessing_Billboard.py) đọc `bothchroma.csv` bằng `np.genfromtxt`, tạo patch21×24 với hop5, trải thành504 giá trị và ghép100 patch token. [Mặc định model](https://github.com/Tsung-Ping/Harmony-Transformer/blob/master/Harmony_Transformer.py) khớp shape đó; tonal-centroid được chuẩn bị riêng. Heatmap chỉ là cách hiển thị số; MIDI piano roll là representation khác.

```text
Chroma số [T,24]
    → các patch chồng lấn [21,24]
    → token chroma [504]
    → chuỗi [100,504]
    → embedding của model
```

Project hiện chiếu từng frame24 chiều nên chưa có input contract y hệt patch trên. Khi tái lập phải khớp thứ tự kênh, timestamp, sampling, normalization, padding và nhãn. Code tác giả dùng straight-through gradient cho boundary nhị phân cùng slope annealing; hard cuts tách gradient của B21 không triển khai cơ chế đó. Tạo windows chỉ cần feature có sẵn, chưa cần audio Billboard.

### Câu hỏi kế tiếp có giới hạn

Chưa train mới: giữ F cố định, xét E13/E21-B **tự dự đoán biên** trên đúng development recordings khớp nhau. Đo complete-chord correctness gần biên thật và trong đoạn; boundary precision/recall, cắt thừa/gộp sai; thời lượng E đúng/F sai nơi F phân mảnh, và chiều ngược lại nơi E gộp mất thay đổi thật. Biên annotation chỉ chia nhóm để phân tích, không chọn target/mask hoặc trở thành biên dự đoán. Phân tầng theo corpus, quality, duration và coverage chung; accuracy toàn cục không phải oracle chọn teacher cho từng ví dụ.

Có bằng chứng E bổ sung timing hữu ích mới khóa một test student truyền đúng loại thông tin đó, có control F-only temporal/region và smoothing/annotation trực tiếp. Nhờ vậy phân biệt kiến thức riêng E với regularization thời gian thông thường. Nếu không có tín hiệu bổ sung, phải bỏ teacher/cơ chế hiện tại, thay vì cứu giả thuyết bằng cách đổi cùng lúc data, architecture và metric. Privileged-training là hướng riêng, không chứng minh pseudo-label trên bài không nhãn. Lượt này chưa tạo output qualification mới, loss KD hay thí nghiệm.

### Nguồn và giới hạn

Đã áp dụng `research-lit` cùng góc nhìn problem-first/failure-analysis của `brainstorming-research-ideas`. Đọc nội dung web nguồn gốc và author code; PDF local chỉ kiểm kê, chưa parse. [Receipt nguồn](../../../reports/baselines/teacher-review/hypothesis-literature-review.json) giữ cả bốn nguồn dự kiến. Helper kiểm tra thư mục trả **VERIFY_PENDING cả bốn** do API tạm lỗi; không nâng thành đã verify chỉ vì đọc trực tiếp được. Chưa có review độc lập từ model family khác hoặc tìm kiếm novelty toàn diện.

| Nguồn | Đã dùng trong lượt này | Trạng thái helper |
|---|---|---|
| HT ISMIR2019 + author code | Contract input/window và khác biệt adaptation | VERIFY_PENDING |
| Event paper2604.24386v1 | Contract encoder–decoder, evaluation, training | VERIFY_PENDING |
| Chord Recognition with Deep Learning2512.22621v1 | Kiểm tra kết quả augmentation/features/beats | VERIFY_PENDING |
| BTC1907.02698 | Abstract về context/attention và code local đã xem | VERIFY_PENDING |

## Kết quả Step 0: control F + HMM — 11/12/2026

[Control Step 0](../STEP0_F_HMM_CONTROL-VIE.md) đã khóa, không train, kiểm tra xem lợi thế segmentation của E có còn sau khi giải mã có cấu trúc trên F hay không. Trên Billboard dev, F + HMM calibrate trên train đạt Tetrads 50.14 (F argmax 49.80) và boundary F1 ±0.2 s 52.12, so với E13 4.66 và B21-B 39.67, và không E nào có lợi thế mạch lạc. Gate đã khóa cho kết quả **REFUTED cả hai**: bỏ vai trò biên/vùng của E trong review này; mọi vai trò của E chỉ có thể là identity, cần bằng chứng mới. Một seed trên dev đã lộ; chỉ là screen. Bước tiếp theo đề xuất (S2 pseudo-label trên bài không nhãn, dùng F + HMM làm bộ phân đoạn) đang chờ người dùng cho phép.
