# Teacher E: xem xét EOS/độ dài và thiết kế đối chứng decoding

[English](E_EOS_REVIEW.md) · [Bằng chứng B16](E_TARGET_POLICY_PLAN-VIE.md#kết-quả-b16-đầy-đủ-đã-kiểm-chứng--8122026)

Trạng thái 8/12/2026: sau phần nghiên cứu/thiết kế bên dưới là hướng dẫn B17 đã triển khai. Decoder mặc định giữ penalty zero; checkpoint và annotation lịch sử được bảo toàn.

## Phát hiện trong code

File tác giả khớp commit `96f5d8c15eacff7da7f24eff61252393f205e5d6` và [hash đã pin](../../reports/baselines/ted-source.json). [Decoder tác giả](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/model.py#L132) cho EOS ở time phase, sau quality và lúc đầu sau SOS; dùng greedy argmax và giới hạn token. Nó còn cho lặp time token trong giới hạn riêng. Chưa có minimum chord count, EOS penalty hoặc duration-coverage loss. [Paper](https://arxiv.org/html/2604.24386v1) mô tả sinh tự hồi quy, chọn xác suất cao nhất có mask, dừng EOS/giới hạn độ dài; chưa công bố recipe EOS penalty.

[Grammar project](../../src/acr/data/event_tokens.py) bắt đầu time zero, onset tăng nghiêm ngặt trong clip, đủ triple và ghép root/quality N/X. EOS chỉ hợp lệ sau một event hoàn chỉnh; [greedy decoder](../../src/acr/models/ted.py) có token cap. Đây là khác biệt với template công khai cần ghi rõ. Chưa có bằng chứng lỗi nhầm token EOS/PAD khiến model bị ép dừng sớm. Đọc code này chưa phải chứng minh hai decoder tương đương hoàn toàn.

`full_train/modules.py` của tác giả dùng CE token kế tiếp, bỏ PAD. [Loss project](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/training/ted.py) cũng dịch target một bước, CE toàn vocabulary, bỏ PAD=288 ở chế độ unknown-289 và chuẩn hóa tổng loss theo token không padding của global batch. SOS chỉ là context; mỗi crop hợp lệ có một target EOS. Grammar inference không phải stop/continue loss. CE trung bình mặc định của tác giả và accumulation project chưa chứng minh quỹ đạo optimization giống nhau. Hai nhánh B16 đều chọn update cuối 1.800; chưa biết tăng ngân sách có tổng quát hóa tốt hơn.

EOS kết thúc chuỗi ký hiệu: **chord cuối giữ tới cuối clip**. Chỉ một chord rồi EOS có thể hoàn toàn đúng. Onset cuối không cần gần 25,6 giây. Ép onset cuối sát hết clip, lấy số chord tối thiểu từ reference hoặc cấm EOS tới cuối clip có thể tạo chord change giả/lộ nhãn. Biết duration audio không đồng nghĩa biết còn chord tiếp theo.

## Giả thuyết theo mức bằng chứng

1. **Một stop token cạnh tranh với nhiều time token là cơ chế đáng kiểm tra.** Backoff chọn EOS sớm tại 190/502 vị trí GuitarSet, 326/750 SWD. Tổng probability time lớn hơn EOS tại 463/502 và 644/750 vị trí. Từ giao hai số đếm, ít nhất 151 vị trí GuitarSet và 220 SWD vừa có EOS top-1 vừa có tổng time mass lớn hơn EOS. EOS có thể lớn nhất từng token nhưng vẫn nhỏ hơn 0,5. Đây không phải confidence đã calibration; mass time có thể nằm ở onset sai.
2. **Giới hạn học/nhãn vẫn tồn tại.** Prefix chung cho thấy backoff nhận root/continuation tốt hơn nhưng Tetrads SWD vẫn giảm. Trì hoãn EOS không tự sửa được root/quality/time sai; prefix tự sinh cũng khác gold prefix.
3. **Ngân sách/loss độ dài có thể liên quan nhưng chưa tách được.** Cần control mới nếu đổi budget hoặc loss. Token cap hữu hạn không giải thích hết EOS sai khi prefix đúng và còn xa cap.

Nguồn tham khảo hỗ trợ giả thuyết, chưa chứng minh hiệu quả ACR:

- [Murray & Chiang, 2018, Correcting Length Bias in Neural Machine Translation](https://aclanthology.org/W18-6322/): nghiên cứu thiên lệch chuỗi ngắn và reward độ dài khi dịch; gợi ý đối chứng score, chưa cho sẵn beam/parameter hợp với ACR.
- [Newman và cộng sự, 2020, The EOS Decision and Length Extrapolation](https://arxiv.org/abs/2010.07174): nghiên cứu EOS/độ dài; chưa xác định length extrapolation là vấn đề của các clip hiện tại có duration quen thuộc.
- [Kulikov và cộng sự, 2022, Characterizing and addressing the issue of oversmoothing in neural autoregressive sequence modeling](https://aclanthology.org/2022.aacl-main.82/): nghiên cứu output quá ngắn có xác suất cao và regularizer train trong dịch máy. EOS-aware loss là hướng sau, chưa phải bản sửa ACR được kiểm chứng.

## Đối chứng tiếp theo đề xuất, chưa triển khai

Ưu tiên **screen EOS-logit trên checkpoint cố định** trước khi đổi loss/architecture. Giữ cả hai selected checkpoint B16, feature, vocabulary, grammar, token cap và raw-reference metric. Chỉ tại bước continuation hợp lệ, đổi score EOS thành `logit(EOS) - alpha`, giữ time logit; grid nhỏ định trước **alpha = 0, 0,5, 1,0**. Alpha zero là greedy control chính xác. Đây là sensitivity test project lấy cảm hứng từ nghiên cứu length bias, chưa phải tái lập phương pháp paper. Không chọn alpha riêng theo bài hoặc nhìn gold future event.

Đầu tiên alpha=0 phải replay được chuỗi đã lưu; nếu runtime số học khác phải giải thích trước. Sau đó báo đủ mọi alpha cho từng checkpoint/corpus: Root/MajMin/Triads/Tetrads theo raw reference, support/recall quality, số đoạn, over/undersegmentation, X, tỷ lệ chạm cap, thời gian/memory. Với strict prefix đúng, xét cả EOS sớm và EOS recall tại vị trí kết thúc thật. Giảm EOS sớm chưa đủ: có thể tăng bỏ lỡ kết thúc, onset sai hoặc fragmentation. Giữ cap và trường hợp chỉ còn EOS hợp lệ. Không chọn lại checkpoint; score điều chỉnh không phải probability đã calibration.

Đây là **inference**, không gradient training. Development đã dùng nhiều lần; phải lưu mọi setting đã screen. Alpha chọn từ đây chỉ là candidate cần xác nhận sau, chưa kết luận benchmark/test hoặc teacher chung. Không ưu tiên beam thô vì mở search có thể càng thiên chuỗi ngắn khi score chưa sửa. Chia toàn bộ logit cùng bước cho temperature dương không đổi thứ hạng greedy; length normalization toàn chuỗi cũng không tương đương chia cùng một hệ số cho các lựa chọn ở cùng prefix.

Nếu không có setting tăng raw-reference mà vẫn kiểm soát fragmentation/cap/regression corpus, giữ kết quả âm thay vì mở grid mãi. Khi đó mới thiết kế loss EOS-aware từ nguồn đã dẫn, kèm control loss gốc mới. Phần thiết kế chưa triển khai thí nghiệm loss đó; B17 bên dưới chỉ làm decoding cố định weights. Notebook Kaggle sau này phải phù hợp việc end session: restore selected weights ZIP đã xác minh rồi dựng/kiểm feature, hoặc ghi rõ có train mới; không giả định còn session cũ.

## B17 đã triển khai — 8/12/2026

Dùng [B17](../../notebooks/baselines/b17_frozen_eos_screen.ipynb) trong session Kaggle mới có Internet; nên bật GPU T4 cho inference. Thêm hai ZIP kết quả/checkpoint B16 gốc vào Kaggle Input dưới dạng **file ZIP còn nguyên tên và byte**. Notebook tìm đúng một bản mỗi file trong `/kaggle/input/`; thư mục đã giải nén không đủ vì kiểm hash archive gốc. Cần xử lý lỗi input trước screen. Không cần session cũ hoặc train mới.

B17 cài project/dependency, tải audio/source tác giả/tool NNLS pinned và dựng lại chỉ crop validation gốc (100 GuitarSet / 66 SWD). Extractor dùng chung còn tính rồi bỏ CQT; tốn thêm CPU prep nhưng không train. Kiểm duration/padding/context rollon và hash nguồn. Hai model nhận cùng array được dựng lại. Mỗi chuỗi control penalty zero phải khớp token và forced-stop flag B16 đã lưu. Nếu khác, ghi `control-replay-failure.json` rồi dừng; giữ output/log để xem xét, không bỏ gate. Runtime/resample có thể khác dù cùng audio archive, nên đây là kiểm tái lập thật sự, không phải hứa sẽ luôn khớp.

Sáu tổ hợp checkpoint/alpha xuất recognition/quality/segmentation theo raw reference, thời lượng X, số event/crop chạm cap và thời gian/memory inference. Probe cùng strict prefix xét 98/64 crop hợp lệ, đếm EOS sớm và EOS đúng tại terminal cho từng alpha. Score sau penalty không phải probability đã calibration. Lưu hash weights trước/sau và hash ZIP đầu vào; không optimizer hoặc chọn lại checkpoint.

Chỉ tải **một file** `b17-frozen-eos-screen.zip` vào local `runs/imports/`. ZIP gồm summary, timeline, metric từng bài/quality và manifest hash; không có weights mới vì model input cố định. Xuất mọi setting, không tự promote alpha tốt nhất. Giữ output dở/lỗi hoặc ZIP đã có, không ghi đè.

[Proof local](../../reports/baselines/e-augmentation/eos-screen-setup.json): 200 regression tests qua; ví dụ scripted kiểm control zero, đổi thứ hạng EOS có kiểm soát, geometry chỉ còn EOS, penalty không hợp lệ và token cap có sẵn. Bốn control mẫu model thật khớp chuỗi B16; smoke alpha 0,5/1 dùng cap tám token, chưa phải đánh giá accuracy đầy đủ. Static check notebook/CLI/docs qua. Tại lúc chuẩn bị còn chờ các bước full đó; kết quả B17 trả về đã được kiểm chứng bên dưới.


Khi upload Kaggle Dataset, dùng bản sao có thêm đuôi `.bin` (tên đầy đủ `.zip.bin`) để tránh tự giải nén. B17 nhận cả tên `.zip` và `.zip.bin`; hash nội dung vẫn phải khớp archive gốc. Chọn Dataset riêng tư, không phải Model.

## Kết quả B17 đã kiểm chứng — 8/12/2026

[Audit B17](../../reports/baselines/e-augmentation/b17-result.json) qua CRC/path, manifest/source/input hash, liên kết checkpoint, đủ 166 crop feature và **12 đầu ra recognition chấm lại độc lập**. Đủ **332 chuỗi alpha zero** (166 crop × hai model) khớp hoàn toàn token/forced-stop flag B16. Hash waveform dựng lại khớp toàn bộ crop gốc. Báo cáo xác nhận hai model giữ nguyên state. Lượt import review chưa forward model/replay số học toàn bộ logit local; đã kiểm mẫu số, giới hạn số đếm, số EOS control và tính đơn điệu theo penalty.

Tetrads raw reference (%), giữ đủ mọi setting:

| Checkpoint | Alpha | GuitarSet | SWD | Trung bình đều corpus |
|---|---:|---:|---:|---:|
| Strict | 0 | 11,860 | 19,198 | 15,529 |
| Strict | 0,5 | 12,263 | 21,075 | 16,669 |
| Strict | 1 | 12,526 | 20,565 | 16,546 |
| Backoff | 0 | 15,952 | 18,237 | 17,095 |
| Backoff | 0,5 | 16,143 | 19,114 | 17,629 |
| Backoff | 1 | 17,329 | 18,976 | 18,153 |

Mỗi penalty dương đều tăng Tetrads so với control zero của chính checkpoint trên cả hai corpus. Strict có mean cao hơn ở alpha 0,5; backoff alpha 1 cao nhất grid theo mean (+1,058 điểm so với backoff zero). Đây là candidate từ development screen, chưa là optimum được xác nhận độc lập, seed mới hoặc bằng chứng penalty càng lớn càng tốt. Strict alpha 0,5 cao nhất SWD; backoff alpha 1 cao nhất GuitarSet, chưa có setting tốt nhất mọi corpus.

### Đánh đổi dừng chuỗi và fragmentation

EOS sớm với strict prefix chung ở alpha 0/0,5/1: strict GuitarSet **231/190/147 trên 502**, SWD **339/315/277 trên 750**; backoff **190/160/131 trên 502** và **326/297/270 trên 750**. EOS đúng ở terminal thật cũng đổi: strict GuitarSet **92/87/87 trên 98**, SWD **60/57/53 trên 64**; backoff GuitarSet **91/91/86 trên 98**, SWD **60/57/50 trên 64**. Giảm dừng sớm đồng thời làm bỏ lỡ một số lần dừng đúng; không đánh giá chỉ một metric.

Với backoff, số event dự đoán trước merge tăng 489→515→549 GuitarSet, 528→567→598 SWD. Undersegmentation score tốt hơn nhưng oversegmentation score xấu hơn: alpha 1 có GuitarSet under 0,525→0,577 / over 0,868→0,853, SWD under 0,528→0,567 / over 0,820→0,798. Cả 12 điều kiện recognition đều **không có crop bị ép dừng do chạm cap**. Nhiều event hơn chưa chứng minh boundary đúng hơn; gold prefix chỉ dùng cho diagnostic conditional, không đưa vào inference tự sinh.

Backoff alpha 1 tăng recall major hoàn chỉnh GuitarSet 36,70→41,71% nhưng giảm minor 36,75→33,99%; dominant-7 giữ 3,84%. SWD dominant-7 tăng 10,16→11,68%. Min7/dim7/hdim7 có support vẫn chưa có thời lượng chord hoàn chỉnh đúng. Thời lượng X dự đoán GuitarSet còn tăng 149,36→171,71 giây dù Tetrads tốt hơn. Đây là phục hồi recognition một phần kèm đánh đổi quality/dừng chuỗi, chưa giải quyết chord hiếm hoặc calibration.

Quyết định: giữ greedy control cùng strict-alpha-0,5 và backoff-alpha-1 như các candidate development có ghi chép; chưa thay baseline lịch sử hoặc promote teacher cuối. Inference cố định cho thấy decoding góp phần vào điểm yếu, nhưng lỗi root/quality/time và mất EOS đúng giới hạn hiệu quả penalty. Không mở grid vô hạn. Hướng thiết kế tiếp nên tách các thành phần lỗi còn lại trước khi quyết định loss stopping-aware hay train model rộng hơn; lượt này chưa train mới/thêm data/student/notebook.

Chạy lại bằng `python tools/verify_eos_screen.py` khi có ZIP B17 và ZIP B16 gốc trong `runs/imports/`. Giữ audit hoàn tất trước khi chạy lại, không dùng Python `-O`.

Đã hoàn tất [phân tích root/quality/boundary từ output](B17_ERROR_ANALYSIS-VIE.md); còn yếu cả nhận dạng và định vị ngoài vấn đề EOS. Chưa train mới.
