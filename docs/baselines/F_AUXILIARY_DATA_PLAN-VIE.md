# Dự kiến bổ sung dữ liệu hợp âm cho teacher F

[English](F_AUXILIARY_DATA_PLAN.md)

**Trạng thái: chỉ ghi nhận ý tưởng; người dùng yêu cầu hoãn ngày 2026-12-06. Kết quả [notebook b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb) đã được kiểm chứng ngày 2026-12-07; xem cập nhật cuối tài liệu. Chưa triển khai admission, tải dataset, thêm code/config/notebook hoặc chạy train cho hướng này.** Ngày 2026-12-21 đã bổ sung khảo sát và chấm điểm nguồn dữ liệu (chỉ trong docs); xem [mục có ngày bên dưới](#khảo-sát-và-chấm-điểm-nguồn-dữ-liệu--21-december-2026). **Training: [F-AUX-v1](../teachers/F_AUX_V1-VIE.md) giai đoạn 1 đã chạy và đã kiểm chứng: cách trộn có hại (HARM), cách học đoạn ngắn trước đạt (PASS) nhưng mới là gợi ý; bước xác nhận [F-AUX-v2](../teachers/F_AUX_V2-VIE.md) đã chạy và đã kiểm chứng: không được xác nhận, kết luận SCHEDULE (25/12/2026). Thí nghiệm về độ dài train [F-LEN-v1](../teachers/F_LEN_V1-VIE.md) đã chạy và đã kiểm chứng: học lâu hơn có ích và vẫn còn tăng, cách train làm gốc là L8 (26/12/2026). Thí nghiệm tiếp theo [F-LEN-v2](../teachers/F_LEN_V2-VIE.md), so 16.000 lượt với 8.000 lượt, đã chạy và đã kiểm chứng: không đủ lợi, cách train làm gốc vẫn là L8 (27/12/2026). Thí nghiệm với AAM, [F-AAM-v1](../teachers/F_AAM_V1-VIE.md), đã chạy và đã kiểm chứng: không đủ lợi (28/12/2026). Thí nghiệm đó đã đóng, và L8 trên bài hát vẫn là cách train gốc. Cùng ngày, PhatLavar cho tìm tiếp dữ liệu train cho F: xem [khảo sát ngày 28/12/2026](#khảo-sát-dataset-mới--28-december-2026). Thí nghiệm train F với RWC-Pop, [F-RWC-v1](../teachers/F_RWC_V1-VIE.md), đã chạy và đã kiểm chứng: RWC có ích trên đúng 110 bài cũ, chỉ là ứng viên (29/12/2026). Hướng đi do PhatLavar chọn sau đó: chưa đưa RWC-Pop vào bộ train chính thức, trước hết tìm và kiểm tra thêm dataset mới ([29/12/2026](#hướng-đi-và-cập-nhật-khảo-sát--29-december-2026)). Thí nghiệm train chung, [F-MIX-v1](../teachers/F_MIX_V1-VIE.md), đã chạy và đã kiểm chứng: bộ train chính thức của F là bài hát + RWC-Pop, không nhận BPSD (30/12/2026).** **Trạng thái audit mới nhất: BPSD v3 được nhận (ADMIT) và JazzSAMBA chưa kết luận được, [AUX-AUDIT-v4, 29/12/2026](#audit-jazzsamba-và-bpsd-v3--29-december-2026-aux-audit-v4); RWC-Pop [AUX-AUDIT-v3, 28/12/2026](#audit-rwc-pop--28-december-2026-aux-audit-v3), được nhận (ADMIT), chỉ là ứng viên; SECD [AUX-AUDIT-v2.2, 24/12/2026](#audit-lại-secd-strict--24-december-2026-aux-audit-v22); isolated-guitar-chords [AUX-AUDIT-v2](#audit-secd-strict-và-isolated-guitar-chords--23-december-2026-aux-audit-v2); AAM và jazznet: [v1.2.1 và v1.2.2](#kết-quả-a8-và-đính-chính-aam--23-december-2026-aux-audit-v121).**

## Câu hỏi và đối chứng dự kiến

Sau khi xem [B4 so sánh CQT/chroma](FRONTEND_COMPARISON_INSTRUCTION-VIE.md), cân nhắc kiểm tra việc thêm audio có nhãn chord từ SECD và isolated-guitar-chords có giúp F tốt hơn baseline GuitarSet/SWD không. Trong một lượt đối chứng phải giữ cố định frontend, architecture và recipe training. Ý tưởng này dành cho F, chưa mở rộng E hoặc student.

| Nhánh dự kiến | Dữ liệu train | Mục đích |
|---|---|---|
| Baseline | GuitarSet + SWD | Chạy đối chứng mới dưới cùng recipe |
| +SECD | Baseline + SECD | Đo tác động riêng của dữ liệu tổ hợp nhạc cụ dây |
| +Isolated guitar | Baseline + isolated-guitar-chords | Đo tác động riêng của chord guitar đơn |
| +Cả hai | Baseline + cả hai nguồn | Đo tác động khi kết hợp |

Đây là đề xuất, chưa phải lịch chạy. Điểm lịch sử chỉ là tham khảo; cần baseline mới cùng điều kiện. Chọn feature và thêm dataset là hai câu hỏi riêng: không đổi đồng thời rồi quy toàn bộ chênh lệch cho thêm data.

## Nguồn dữ liệu và giới hạn của nhãn

- [SECD](https://huggingface.co/datasets/ageroul/SECD): clip khoảng hai giây ghép từ các nốt nhạc cụ dây đã thu âm, có root/quality/inversion. Đây không phải ensemble chơi trực tiếp hoặc chuỗi chuyển chord tự nhiên. Cần kiểm tra mapping vocabulary và phần âm thanh có nhãn phù hợp. Nếu chia tập đánh giá phụ, phải xét trùng source-note giữa các clip; pool `train` trên HF không tự động là protocol đánh giá hoàn chỉnh.
- [Isolated guitar](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords): nhãn chord theo clip; card mô tả một người chơi/một guitar và có silence đầu clip. Không thể gán chord đó cho mọi frame, kể cả silence, khoảng ngừng quạt hoặc đuôi âm. Nhãn `Noise` chưa thể tự động đổi thành `N` của project. Cần kiểm tra grouping bản thu/session và trùng lặp; nguồn này riêng lẻ không chứng minh khả năng tổng quát sang người chơi mới.
- F có thể hưởng lợi, nhưng phải chốt frame mask có cơ sở hoặc loss phụ theo clip. Việc thêm loss/masking cũng là một thay đổi thí nghiệm cần ghi nhận.
- Đánh giá chính vẫn trên cùng các bản thu GuitarSet/SWD, báo cáo riêng từng corpus. Điểm clip phụ không đủ để kết luận chất lượng timeline/segmentation. Hai nguồn chưa được audit để nhận vào project.

## Những quyết định còn để mở

Chờ kết quả b11 trước khi chọn frontend. Sau đó mới audit mẫu nhỏ, nguồn dữ liệu, ý nghĩa nhãn, coverage vocabulary, timing/silence và overlap. Chốt trước sampling, loss/mask, seed/initialization ghép cặp, normalization, số update, checkpoint selection và metric chính. Không để pool clip lớn lấn át bản thu thật ngầm định.

Phân biệt thay thế mẫu trong batch cố định với tăng số update để thêm data. Trường hợp sau tăng cả compute, cần đối chứng chạy thêm dữ liệu gốc trước khi quy lợi ích cho độ đa dạng. Đọc Root/MajMin/Triads/Tetrads riêng từng corpus, per-quality/support, X/N và thời gian chạy. Ưu tiên chất lượng nhận dạng tổng thể; điểm chord hiếm không che lấp suy giảm chung. Nếu triển vọng mới lặp seed ghép cặp trước khi chọn làm recipe chính.

## Việc hiện tại

**Đối chứng b11 đã được kiểm chứng; hướng thêm dữ liệu vẫn chờ quyết định tiếp theo.** Chưa có kết quả từ hai nguồn phụ hoặc tỷ lệ sampling/budget đã chốt. Báo cáo teacher đã đóng và protocol b11 được giữ nguyên trong lúc chờ.


## Cập nhật trạng thái — 7 December 2026

[Kết quả b11 đã được kiểm chứng](FRONTEND_COMPARISON_INSTRUCTION-VIE.md#kết-quả-gpu-đã-kiểm-chứng--7-december-2026): chroma cải thiện nhận dạng tổng thể ở screen mixture một seed, nhưng E/chord ít mẫu và segmentation vẫn còn hạn chế. Đã hoàn tất bước chờ kết quả trước đó. Thí nghiệm dữ liệu phụ **vẫn hoãn, chỉ có trong docs**; không tự động triển khai, nhận dataset hoặc chạy train. Cân nhắc xác nhận seed ghép cặp trước khi mở lại thiết kế thêm data.


## Khảo sát và chấm điểm nguồn dữ liệu — 21 December 2026

**Trạng thái: chỉ ghi nhận trong docs. Chưa nhận, chưa tải và chưa train với dataset nào; danh sách rút gọn đang chờ audit; đây không phải protocol đã khóa.** Ghi lại theo yêu cầu của PhatLavar. Phần student (S2b) nằm ngoài phạm vi; mục tiêu là mở rộng dữ liệu train cho F trước.

Bối cảnh: teacher F là BTC trên NNLS chroma, vocabulary N + 12 root × 14 quality (maj, min, dim, aug, sus2, sus4, maj6, min6, 7, min7, maj7, minmaj7, hdim7, dim7). Nguồn train hiện tại của F: GuitarSet, SWD, Billboard (chroma được cung cấp sẵn).

### Tiêu chí chấm điểm (PhatLavar đã duyệt)

Mỗi tiêu chí 0–2 điểm (tối đa 12):

1. Có audio sử dụng hợp pháp.
2. Licence cho phép dùng để train.
3. Loại nhãn (segment căn theo thời gian hay nhãn theo clip).
4. Độ phủ 14 quality của F.
5. Mức khớp domain với Billboard/GuitarSet/SWD.
6. Quy mô.

Loại bỏ ngay (hard veto): không có audio hợp pháp, hoặc licence cấm train.

Quy ước đánh dấu: "đã kiểm chứng" nghĩa là đã kiểm tra trên nguồn được nêu trong lúc khảo sát; "theo paper" / "theo metadata HF" nghĩa là chỉ lấy từ tài liệu đó; "CHƯA kiểm chứng" nghĩa là chưa kiểm tra.

### Danh sách rút gọn để audit

| Nguồn | Audio | Licence | Nhãn | Vocab | Domain | Quy mô | Tổng |
|---|---|---|---|---|---|---|---|
| [AAM](https://zenodo.org/records/5794629) | 2 | 2 | 2 | 0 | 1 | 2 | 9 |
| [jazznet](https://arxiv.org/pdf/2302.08632.pdf) | 2 | 1 | 1 | 2 | 1 | 2 | 9 |
| [Guitar-TECHS](https://arxiv.org/pdf/2501.03720) | 2 | 2 | 1 | 1 | 2 | 1 | 9 |
| [SECD](https://huggingface.co/datasets/ageroul/SECD) | 2 | 2 | 1 | 1 | 0 | 2 | 8 |
| [isolated-guitar-chords](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) | 2 | 2 | 1 | 1 | 2 | 0 | 8 |
| [CASD](https://research-portal.uu.nl/en/publications/chordify-annotator-subjectivity-dataset/) (chỉ để đánh giá) | 1 | 1 | 2 | 2 | 2 | 0 | 8 |

- **AAM** (Zenodo 5794629): CC BY 4.0 (đã kiểm chứng trên Zenodo). 3.000 track tổng hợp; nhãn căn khớp chính xác với audio. Chỉ có nhãn maj/min + N (theo [arXiv 2508.05878](https://arxiv.org/html/2508.05878v1)). Paper đó báo cáo AAM có ích khi trộn với một tập thật nhỏ nhưng chuyển giao kém khi dùng riêng (ví dụ BTC chỉ train trên AAM: Root 51.74 trên Winterreise so với 79.46 khi train trên Winterreise). Bản mix ~44 GB (3 × 14.7 GB); bản phát hành đầy đủ 209.6 GB.
- **jazznet** (arXiv 2302.08632): piano tổng hợp bằng TiMidity, 16 kHz. Phủ 12/14 quality (maj, min, aug, dim, sus2, sus4, 7, maj7, min7, hdim7 (min7b5), dim7, sixth); thiếu min6 và minmaj7. 146.880 progression ở tempo cố định (60 bpm, hai chord mỗi ô nhịp), nên suy ra được thời điểm từng chord. Số giờ trong paper mâu thuẫn nội bộ. Licence CHƯA kiểm chứng.
- **Guitar-TECHS** (arXiv 2501.03720): CC BY 4.0 theo paper (chưa kiểm tra trên trang dataset). Guitar điện, phòng tại nhà, 4 góc thu, 2 người chơi phần chord; ~2 giờ 40 phút dữ liệu chord (ba nốt 1:23:12, bốn nốt 1:16:48); 8 quality (maj, min, aug, dim, maj7, min7, 7, hdim7); 4 giây mỗi clip chord; có nốt MIDI theo từng dây. Đi lên theo chromatic, không phải progression tự nhiên.
- **SECD** (HF ageroul/SECD): cc-by-4.0 theo metadata HF. Chồng các nốt nhạc cụ dây; rủi ro dùng lại source-note giữa các split.
- **isolated-guitar-chords** (HF severyn-k): ~780 clip, một người chơi; silence đầu clip cần mask.
- **CASD**: chỉ để đánh giá, không dùng train. Bổ sung nhãn của 4 annotator cho 50 bài Billboard (dùng được với chroma hiện có). Phải kiểm tra các bài này thuộc split nào của billboard-v1 để tránh chạm vào test. Licence CHƯA kiểm chứng (trang nguồn trả về 403).

### Có điều kiện / để sau

- [POP909](https://arxiv.org/pdf/2008.07142)-CL render ra audio (~8): vocabulary phong phú, domain pop, nhưng bản thân pipeline render là một can thiệp; chưa kiểm tra licence. *(Cập nhật 30/12/2026: đã xem licence, và đứng đầu [khảo sát mới](#khảo-sát-tìm-maj7-dim-và-sus--30-december-2026).)*
- Slakh2100 (~6): chord suy ra từ MIDI, nhiễu; chưa kiểm tra licence.
- RWC-Pop: chỉ khi lab mua RWC. *(Cập nhật 28/12/2026: không cần mua nữa. Audio đã có trên Zenodo, licence CC BY-NC 4.0; xem [khảo sát mới](#khảo-sát-dataset-mới--28-december-2026).)*

### Bị loại

- Veto licence: [IDMT-SMT-Chords](https://www.idmt.fraunhofer.de/en/publications/datasets/chords.html) và [IDMT-SMT-Chord-Sequences](https://www.idmt.fraunhofer.de/en/publications/datasets/chord-sequences.html) (CC BY-NC-ND 4.0, "provided for evaluation purpose"; Chord-Sequences là tập đo độ tương đồng, không phải nhãn ACR).
- Không có audio hợp pháp: Isophonics, USPop2002, Robbie Williams, [JAAH](https://mtg.github.io/JAAH), Wagner Ring, BPS-FH; [Hooktheory/HLSD](https://arxiv.org/pdf/2212.01884) và [JSIR](https://arxiv.org/pdf/2610.15356) (chỉ có audio YouTube; mâu thuẫn với khuyến nghị CC BY/BY-SA/CC0 trong [S2b sketch](../student/S2B_SKETCH-VIE.md)); Filosax (truy cập hạn chế, backing track phải mua).
- Rủi ro rò rỉ: [guitar-chord-mix](https://huggingface.co/datasets/ryangowe/guitar-chord-mix) (một phần lấy từ GuitarSet, có thể chứa người chơi 04 đang được bảo vệ).
- Chỉ có dạng ký hiệu, không dùng train F: các partition ký hiệu của [ChoCo](https://github.com/smashub/choco), [Chordonomicon](https://huggingface.co/datasets/ailsntua/Chordonomicon) (có thể dùng sau làm prior chuyển trạng thái cho HMM), DadaGP, Rock Corpus.

### Vấn đề còn mở trước khi thiết kế training

1. Nhãn chỉ maj/min của AAM sẽ dạy F rằng không có hợp âm bảy khi dùng CE 170 lớp. Phương án: loss giới hạn ở root+triad, hoặc kiểm tra MIDI xem có hợp âm bảy bị gán nhãn maj không.
2. Các nguồn nhãn theo clip (jazznet, Guitar-TECHS, SECD, isolated-guitar-chords) cần chính sách mask silence/đuôi âm tắt dần, như kế hoạch này đã cảnh báo.
3. Cố định tỷ lệ sampling theo nguồn để pool tổng hợp lớn không lấn át dữ liệu thật.

### Bước tiếp theo

PhatLavar quyết định có audit danh sách rút gọn hay không (ưu tiên AAM, jazznet, Guitar-TECHS). Chưa cho phép nhận, tải hoặc train với dataset nào.

### Cập nhật audit — 22 December 2026

PhatLavar đã duyệt audit AAM, jazznet và Guitar-TECHS. Protocol đã khóa AUX-AUDIT-v1 (LOCKED by PhatLavar ngày 21/12/2026) đã được triển khai và chạy các bước A0–A6: [AUX_AUDIT_V1-VIE.md](AUX_AUDIT_V1-VIE.md) ([English](AUX_AUDIT_V1.md)). Trạng thái: implemented, locally checked; A7/A8 đang chờ; chưa có gì được result-verifier kiểm chứng. Trạng thái cơ học: AAM pass A0–A6 và kích hoạt mask loss chỉ root+triad (tỷ lệ hidden extension 19,1%), A7/A8 đang chờ; jazznet REJECT tại A5; Guitar-TECHS REJECT tại A4. Cập nhật licence: jazznet là `cc-by-4.0` trong record Zenodo API (7192653), nên dấu "Licence CHƯA kiểm chứng" trong khảo sát ở trên nay đã được giải quyết; Guitar-TECHS cũng là `cc-by-4.0` trong record Zenodo (14963133). Các mục khảo sát ở trên giữ nguyên như đã viết ngày 21/12. Chưa nhận dataset nào và chưa cho phép train.

### Sửa đổi audit — 22 December 2026 (AUX-AUDIT-v1.1)

PhatLavar đã khóa một sửa đổi post-hoc, AUX-AUDIT-v1.1 (LOCKED by PhatLavar ngày 22/12/2026, quyết định D1–D7), audit lại jazznet và Guitar-TECHS với luật nhãn và luật boundary mới, giữ nguyên ngưỡng v1: [AUX_AUDIT_V1_1-VIE.md](AUX_AUDIT_V1_1-VIE.md) ([English](AUX_AUDIT_V1_1.md)). Commit code `9ec2d58`, tag `exp/aux-audit-v1.1`. Trạng thái: implemented, locally checked; A7 chung (Kaggle CPU) và A8 chung (20 đoạn trích) đang chờ; chưa có gì được result-verifier kiểm chứng. Trạng thái cơ học: jazznet pass A0–A6 (A7/A8 đang chờ); Guitar-TECHS REJECT tại A5′ (403/456 = 88,4%, ngưỡng 90%); A5 tính lại của AAM giống hệt v1 và A7/A8 của AAM chờ lần chạy chung. Không gate nhưng được ghi lại cho bất kỳ protocol train nào sau này: 1.602 nhóm clip chord của jazznet giống từng byte nhưng mang nhãn khác nhau. Các REJECT v1 vẫn được ghi. Chưa nhận dataset nào và chưa cho phép train.

### Kết quả A7 — 22 December 2026 (AUX-AUDIT-v1.1)

Mục này cập nhật trạng thái A7 của hai mục trên. NNLS probe A7 chung đã trả về từ Kaggle và được result-verifier kiểm chứng: **PASS cho AAM (10/10) và cho jazznet (10/10)**, mọi chênh lệch số frame bằng 0 ([chi tiết và giới hạn](AUX_AUDIT_V1_1-VIE.md#8-kết-quả-a7-chung-22122026)). A8 đang chờ: 20 đoạn trích, chưa trả lời đoạn nào. Chưa nhận dataset nào và chưa cho phép train.

Ràng buộc cho protocol train sau này: A7 probe transform NNLS gốc (rollon 0), còn teacher F hiện tại được train trên cache rollon 1. Protocol phải cố định một công thức cho mọi nguồn; rollon 1 chưa được thử trên AAM hay jazznet.

### Kết quả A8 và đính chính AAM — 23 December 2026 (AUX-AUDIT-v1.2.1)

Mục này cập nhật trạng thái A8 của các mục trên. A8 nay là phép kiểm tra cao độ audio tự động thay cho nghe thử, và kết quả là **PASS cho AAM (94,88%) và cho jazznet (99,88%)**, đã được result-verifier kiểm tra ([kết quả và giới hạn](AUX_AUDIT_V1_2-VIE.md)).

- **jazznet:** ADMIT-WITH-MASK, ở mức ứng viên. Có hai mask: chỉ dùng nốt trong MIDI 21–116; và phần trước khi có tiếng hoặc nhỏ hơn −40 dB thành X. Khi chia dữ liệu phải gom theo hash của audio.
- **AAM:** ADMIT với đầy đủ nhãn maj/min, không mask, ở mức ứng viên. Lần chạy sửa lỗi `aux-audit-v1.2.2` cho độ khớp 81,60% và hidden extension 0,10%; result-verifier đã ra lại đúng kết quả.
- **Đính chính:** tỷ lệ hidden extension 19,1% và mask chỉ dùng root+triad ghi cho AAM ngày 22/12 có tính cả các bản trộn Demo mà luật đã khóa đáng lẽ phải bỏ. Khi bỏ chúng, result-verifier đo được 0,10%, độ khớp 81,60% thay vì 82,34%, và không có mask ([chi tiết](AUX_AUDIT_V1_2-VIE.md#4-aam-một-lỗi-ở-a4)).

Ở 18,40% thời gian có nhãn của AAM, các track đệm và bass không xác nhận nhãn. Có bỏ ra hoặc giảm trọng số phần đó hay không là lựa chọn còn mở cho protocol train.

Chưa cho phép train. Ghi chú cho protocol train sau này nằm ở [AUX_AUDIT_V1_2-VIE.md, mục 6](AUX_AUDIT_V1_2-VIE.md#6-ghi-chú-cho-protocol-train-sau-này-chưa-quyết-định-gì-chưa-train-gì).

## Hướng đi — 23 December 2026

PhatLavar xác nhận: teacher F giữ chroma NNLS24 và kiến trúc đã thống nhất. Việc cần làm bây giờ là có đủ dataset dễ tiếp cận. Student để sau.

## Khảo sát dataset mới — 23 December 2026

Do phiên chính khảo sát. **Chưa dataset nào dưới đây được audit hay được nhận.**

| Dataset | Trạng thái | Thông tin và lý do |
|---|---|---|
| [SECD](https://huggingface.co/datasets/ageroul/SECD), các phần strict | **Ứng viên audit tiếp theo** | 13.266 clip khoảng 2 giây; 8 loại hợp âm; có thời gian nghe được của từng nốt. Nhãn chỉ đúng khi mọi nốt còn vang |
| [isolated-guitar-chords](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) | **Ứng viên audit tiếp theo** | 774 clip maj/min và 6 clip tiếng ồn. Dataset `rodriler/...` là bản sao y hệt |
| IDMT-SMT-Chord-Sequences | Tạm giữ | Licence mâu thuẫn: Zenodo ghi CC BY 4.0; trang IDMT ghi CC BY-NC-ND, chỉ để đánh giá. Ngày 21/12 dataset này được xếp vào nhóm bị loại |
| Audio Piano Triads ([Zenodo 5217057](https://zenodo.org/records/5217057)) | Để sau | CC BY 4.0, 4,21 GB; trùng nội dung với jazznet |
| Lo-Fi Chords ([Zenodo 17819350](https://zenodo.org/records/17819350)) | Loại | File JSON không có nhãn hợp âm |
| Ukulele | Loại | Licence cấm dùng thương mại |
| Chords1217 | Loại | Licence cấm dùng thương mại, và phải xin quyền truy cập |

SECD strict, isolated-guitar-chords và file JSON của Lo-Fi đã được tải với sự đồng ý của PhatLavar: 789 file, 1.290.332.818 byte, mọi hash được công bố đều khớp. Receipt nằm ở `data/raw/aux/<tên>/download-receipt.json` (Git bỏ qua).

SECD strict và isolated-guitar-chords sau đó đã được audit; xem mục kế tiếp.

## Audit SECD strict và isolated-guitar-chords — 23 December 2026 (AUX-AUDIT-v2)

**Cập nhật ngày 24/12/2026:** audit đã xong và đã được result-verifier kiểm tra, gồm cả A7 trên Kaggle (10/10 clip cho mỗi dataset; [kết quả và giới hạn](AUX_AUDIT_V2-VIE.md)). Mục này cập nhật trạng thái của hai dataset trong bảng khảo sát ở trên. Cả hai chỉ dùng ở phía train, không bao giờ dùng để chấm điểm F.

- **isolated-guitar-chords: ADMIT-WITH-MASK**, chỉ là ứng viên. 735 clip, 1,030 giờ sau mọi mask. A4 không áp dụng.
- **SECD strict: CHƯA KẾT LUẬN ĐƯỢC ở v2**, vì control K4 không hợp lệ (174/200 = 87,0%, cần 90%). Đã được v2.2 thay thế, xem mục kế tiếp.

Bước tiếp theo nằm ở mục bên dưới.

## Audit lại SECD strict — 24 December 2026 (AUX-AUDIT-v2.2)

**SECD strict: ADMIT-WITH-MASK**, chỉ là ứng viên, chỉ ở phía train, đã được result-verifier kiểm tra ([kết quả và giới hạn](AUX_AUDIT_V2_2-VIE.md)). Với công cụ đo độ lệch dây mới và giới hạn 0,50 giây, P1 đạt 97,73% và K4 đạt 200/200. Giữ được 10.727 clip và 1,442 giờ, trong đó 0,335 giờ có cửa sổ NNLS nằm trọn trong khoảng có nhãn. Lần chạy này không phải phép thử "mù".

**Còn mở:** ít nhất 18 nốt gốc vang lệch 55–240 cent so với cao độ ghi trong tên, ở 510 clip được giữ (4,8%). Không gate nào bắt được điều này.

**Bước tiếp nối, AUX-AUDIT-v2.3: CHƯA KẾT LUẬN ĐƯỢC.** Luật dùng để tìm và bỏ các clip có nốt sai cao độ không qua được bước thử trên âm thanh nhân tạo (báo nhầm 1,15%, chỉ cho phép tối đa 0,5%). Audio SECD không được đo và không clip nào bị bỏ, nên các nốt này vẫn là lỗi nhãn đã biết, cần lưu ý nếu sau này train ([chi tiết](AUX_AUDIT_V2_2-VIE.md#7-bước-tiếp-nối-aux-audit-v23-chưa-kết-luận-được)).

**PhatLavar đã quyết định ngày 24/12/2026:** tạm gác SECD và bắt đầu làm protocol train cho F; xem mục kế tiếp.

## Protocol train F-AUX-v1 — 25 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng.** Giai đoạn 1 của [F-AUX-v1](../teachers/F_AUX_V1-VIE.md) train F với jazznet và isolated-guitar-chords. Protocol này thay các nhánh dự kiến ở đầu tài liệu. AAM chưa được tải; giai đoạn 2 cần duyệt riêng. Bộ guitar chỉ dùng cho nghiên cứu nội bộ, vì câu hỏi về quyền sử dụng chưa được trả lời.

**Kết quả (phần trăm thời gian đoán đúng trọn hợp âm trên Billboard dev, 3 seed):** C0 49,74, C1 50,24, M 49,37, P 51,40.

- **M (trộn clip vào lúc học bài hát, nhánh chính): HARM.** Khả năng nhận ra chỗ không có hợp âm giảm từ 52,58 xuống 27,73. Bỏ cách trộn này.
- **P (học clip trước, bài hát sau, nhánh phụ): PASS**, hơn C1 1,168 điểm, mức cần đạt là 1,0. Đây là gợi ý đáng thử tiếp, chưa phải ứng viên; P cũng được cập nhật nhiều hơn C1 500 lần.
- Teacher F + HMM hiện tại giữ nguyên. [Kết quả và giới hạn](../teachers/F_AUX_V1-VIE.md#10-kết-quả-25122026).

## Protocol xác nhận F-AUX-v2 — 25 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng.** [F-AUX-v2](../teachers/F_AUX_V2-VIE.md) so P với S (cùng lịch học nhưng thay đoạn ngắn bằng bài hát) và với C0, trên 6 seed mới. Dữ liệu bổ sung giữ nguyên; không mở dữ liệu đang giữ kín và không tải dataset mới. Việc tải AAM vẫn chưa được phép.

Nhãn "không có hợp âm" (N) trong dữ liệu train, đếm từ dữ liệu đã xử lý: 0,98 giờ trên 19,3 giờ của Billboard (5,1%, có ở cả 367 bài); GuitarSet, SWD, jazznet và guitar không có.

**Kết quả (phần trăm thời gian đoán đúng trọn hợp âm trên Billboard dev, 6 seed):** P 51,46, S 50,74, C0 49,74. **Kết luận: SCHEDULE.**

- P không được xác nhận: chỉ hơn S 0,721 điểm, trong khi cần 1,0. P không phải ứng viên; teacher F + HMM hiện tại giữ nguyên.
- Tên gọi SCHEDULE dựa vào việc S hơn C0 1,0011 điểm, chỉ vượt mức cần 0,0011. Nếu là NOT CONFIRMED thì F hiện tại cũng vẫn được giữ.
- [Kết quả và giới hạn](../teachers/F_AUX_V2-VIE.md#11-kết-quả-25122026).

## Độ dài train F-LEN-v1 — 26 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng.** [F-LEN-v1](../teachers/F_LEN_V1-VIE.md) train F trên các bài hát hiện có với 2.000, 4.000 và 8.000 lượt, trên 6 seed mới. Kết luận sẽ cho biết dùng cách train nào làm gốc khi thử AAM sau này, để không nhầm "chưa học đủ" thành "dữ liệu mới giúp ích". Thí nghiệm không dùng dữ liệu bổ sung và không mở dữ liệu đang giữ kín.

Muốn thử AAM vẫn cần một protocol riêng, và phải train lại nhánh đối chứng ở độ dài được chọn. Việc tải AAM vẫn chưa được phép.

**Kết quả (phần trăm thời gian đoán đúng trọn hợp âm trên Billboard dev, 6 seed):** C0 (2.000 lượt) 49,62, L4 (4.000 lượt) 51,87, L8 (8.000 lượt) 53,48. **Kết luận: LONGER HELPS, STILL IMPROVING (học lâu hơn có ích và vẫn còn tăng).**

- Cách train làm gốc khi thử dữ liệu mới sau này là **L8**, kèm ghi chú "chưa chứng minh được là đã học hết mức".
- F-AUX-v1 và F-AUX-v2 so sánh dựa trên cách train 2.000 lượt. Chưa có gì cho thấy kết quả của chúng cũng đúng với L8; kết luận của chúng vẫn giữ như đã ghi.
- Teacher F + HMM hiện tại không thay đổi. [Kết quả và giới hạn](../teachers/F_LEN_V1-VIE.md#12-kết-quả-26122026).

**Đã quyết định ngày 26/12/2026:** việc học quá 8.000 lượt là thí nghiệm F-LEN-v2 ở dưới.

## Độ dài train F-LEN-v2 — 26 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng ngày 27/12/2026.** [F-LEN-v2](../teachers/F_LEN_V2-VIE.md) so 16.000 lượt với 8.000 lượt trên các bài hát hiện có, với 6 seed mới. Thí nghiệm cũng ghi lại chỗ mà một luật dừng sớm sẽ dừng, nhưng không áp dụng luật đó. Thí nghiệm không dùng dữ liệu bổ sung và không mở dữ liệu đang giữ kín.

**Kết quả (phần trăm thời gian đoán đúng trọn hợp âm trên Billboard dev, 6 seed):** L8 (8.000 lượt) 53,84, L16 (16.000 lượt) 54,08. **Kết luận: NO USEFUL GAIN (không đủ lợi).**

- Cách train làm gốc khi thử dữ liệu mới vẫn là **L8**. Không được nói là F đã học hết mức.
- Ở checkpoint cuối, L16 hơn L8 trung bình 0,87 điểm, ở cả 6 seed. Đây chỉ là quan sát; luật đã khóa không cho dùng checkpoint cuối để cứu kết quả.
- Dừng sớm (chỉ để báo cáo): an toàn nhưng tiết kiệm ít; luật này chưa được phép dùng.
- Teacher F + HMM hiện tại không thay đổi. [Kết quả và giới hạn](../teachers/F_LEN_V2-VIE.md#14-kết-quả-27122026).

**Thứ tự công việc:**

1. F-LEN-v2: đã xong. Không thử 32.000 lượt trước AAM.
2. Protocol cho AAM, với 8.000 lượt và một nhánh đối chứng train lại: đã xong, là F-AAM-v1 ở dưới.

## Thí nghiệm train với AAM, F-AAM-v1 — 27 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng ngày 28/12/2026.** [F-AAM-v1](../teachers/F_AAM_V1-VIE.md) hỏi: thêm 4 đoạn AAM vào mỗi lượt học có giúp F hơn so với thêm 4 đoạn bài hát thật (C1), và hơn cách train gốc L8 (C0) không? Thí nghiệm dùng 6 seed mới. Đây là phần từng được dự kiến làm giai đoạn 2 của F-AUX-v1, nay có protocol riêng.

- **Trước khi train,** tám bước tự động đã kiểm tra cả 1.000 bài trên máy của PhatLavar, với luật dừng định sẵn. Cả 8 bước đều đạt: ở 95,16% trong 69.647 đoạn hợp âm, nhãn đúng khớp âm thanh nhất (cần 80%); không bài nào bị nghi sai; còn 34,14 giờ có nhãn trong 984 bài ([chi tiết](../teachers/F_AAM_V1-VIE.md#18-kết-quả)).
- **Muốn thành ứng viên,** AAM phải giúp hơn ít nhất 1,0 điểm trên Billboard dev so với cả C1 và C0, ở checkpoint cuối, và giữ được chín giới hạn an toàn.

**Kết quả (điểm đúng trọn hợp âm trên Billboard dev, 6 seed, checkpoint cuối):** C0 53,59; C1 53,79; A 53,93. **Kết luận: NO USEFUL GAIN (không đủ lợi).**

- A chỉ hơn C1 0,144 điểm và hơn C0 0,344 điểm, trong khi cần 1,0 ở cả hai.
- Khả năng nhận ra `min7` (hợp âm thứ có thêm nốt bảy) giảm 6,08 điểm ở cả 6 seed, trong khi chỉ được giảm 2,0. Khả năng nhận ra hợp âm thứ thường tăng 5,83 điểm. Điểm trên các đoạn 7/maj7/min7 vượt giới hạn 0,010 điểm. Kết luận không phụ thuộc vào các giới hạn này, và kết luận AAM HURTS (A kém C1 từ 1,0 điểm) không áp dụng.
- **Đã đóng (FAAM-D9):** thôi thử dữ liệu bổ sung cho F, và L8 trên bài hát vẫn là cách train gốc. Không thử tỷ lệ khác, không tải thêm ZIP, không thêm seed. *(Sau đó cùng ngày, PhatLavar cho tìm tiếp dữ liệu khác: [khảo sát](#khảo-sát-dataset-mới--28-december-2026).)*
- Đã có năm thí nghiệm trong loạt này dùng đúng 110 bài đó, nên kết quả không nói gì về bài hát mới.
- Teacher F + HMM hiện tại không thay đổi. [Kết quả và giới hạn](../teachers/F_AAM_V1-VIE.md#train-28122026-no-useful-gain).

**Bước tiếp theo:** [khảo sát dataset mới](#khảo-sát-dataset-mới--28-december-2026) ở dưới. Protocol chỉnh lại HMM cho L8 của F-LEN-v1 ([chi tiết](../teachers/F_AAM_V1-VIE.md#bước-tiếp-theo)) đã được đề nghị nhưng PhatLavar chưa chọn làm; việc này vẫn để mở và chưa được duyệt.

## Khảo sát dataset mới — 28 December 2026

**Ngày 28/12/2026, sau F-AAM-v1, PhatLavar cho tìm tiếp dữ liệu train cho F.** Quyết định này thay cho câu "thôi thử dữ liệu bổ sung cho F" ở phần việc tiếp theo. Kết luận và các luật của F-AAM-v1 không đổi. **RWC-Pop sau đó đã được audit và được nhận, chỉ là ứng viên ([AUX-AUDIT-v3](AUX_AUDIT_V3-VIE.md)). Các dataset khác dưới đây chưa được audit hay được nhận, và chưa được phép train gì.**

### Các quyết định (PhatLavar, 28/12/2026)

1. **Tìm tiếp dataset cho F.** Ưu tiên dataset có nhiều loại hợp âm khác nhau. Audio chỉ có một hợp âm mỗi đoạn cũng dùng được, và nên có audio. Thí nghiệm train mới nào cũng cần protocol riêng và cần được duyệt.
2. **Chấp nhận dữ liệu có licence cấm dùng thương mại (NonCommercial, viết tắt là NC)** cho nghiên cứu phi thương mại này. Theo [hướng dẫn thận trọng của Creative Commons](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/), model train bằng dữ liệu như vậy cũng phải giữ ở mục đích phi thương mại. Vì vậy, model nào đã học RWC thì phải ghi rõ và để riêng, không lẫn với F hiện tại. Đây không phải tư vấn pháp lý. Ukulele và Chords1217 từng bị loại vì NC thì vẫn bị loại; Chords1217 còn phải xin quyền truy cập.
3. **Đã duyệt tải RWC-Pop:** audio từ Zenodo (khoảng 4,1 GB) và nhãn từ GitHub.
4. **Protocol chỉnh lại HMM đã được đề nghị nhưng chưa được chọn làm.** Việc này vẫn để mở, chưa được duyệt, và không phải bước tiếp theo.

### Tải RWC-Pop

- **Nhãn: đã tải và mã kiểm tra khớp.** 206 file nhỏ, 794.136 byte, commit `0a1a6c31dbe73a7f5d44f7caef8cd0999402a4c2` của [rwc-annotations](https://github.com/rwc-music/rwc-annotations).
- **Audio:** [Zenodo 18656623](https://zenodo.org/records/18656623), `RWC-P.zip`, 4.071.840.278 byte, md5 `960a11a2d7fb603ad0dae8428f53d4f0`.
- **Trạng thái audio, bản cuối (28/12/2026): đã tải và đã kiểm tra.** Mã md5 khớp. Có 100 file WAV, 44,1 kHz, stereo, 16-bit, dài 6,727 giờ; file nào cũng đã kiểm tra lỗi (CRC).
- **MIDI (file ghi lại từng nốt của bài):** 102 file, 6.150.503 byte, cùng commit với nhãn. Được duyệt cùng protocol audit.
- **Tổng cộng:** 310 file, 4.078.785.359 byte, mọi mã được công bố đều khớp. Receipt tải về nằm ở `data/raw/aux/rwc-pop/download-receipt.json` (Git bỏ qua).

### Các ứng viên

Điểm chấm theo [sáu tiêu chí đã duyệt](#tiêu-chí-chấm-điểm-phatlavar-đã-duyệt), mỗi tiêu chí 0–2 điểm, theo thứ tự: audio, licence, loại nhãn, số loại hợp âm, độ giống với nhạc đang dùng, quy mô. Điểm chỉ dựa trên thông tin mô tả và file nhãn.

| Dataset | Điểm | Licence | Quy mô | Nhãn | Chưa kiểm tra, hoặc điểm yếu đã biết |
|---|---|---|---|---|---|
| **RWC-Pop** ([audio](https://zenodo.org/records/18656623), [nhãn](https://github.com/rwc-music/rwc-annotations), [bài báo](https://transactions.ismir.net/articles/10.5334/tismir.326)) | 2/1/2/2/2/1 = **10** | CC BY-NC 4.0 | 100 bài pop, 6,78 giờ có nhãn | giờ bắt đầu, giờ kết thúc và hợp âm; do Cho và Bello ghi, chuyển định dạng tháng 4/2026 | giờ của nhãn có khớp với bản audio năm 2026 không; *sau đó đã kiểm tra, trong [AUX-AUDIT-v3](AUX_AUDIT_V3-VIE.md)* |
| **BPSD v3** ([dữ liệu](https://zenodo.org/records/25488518), [bài báo](https://transactions.ismir.net/articles/10.5334/tismir.196)) | 2/2/2/1/1/1 = **9**, tạm tính | CC BY 3.0 | 32 chương nhạc của Beethoven × 4 bản thu đã hết bản quyền: 128 file WAV, 1,99 GB khi nén, khoảng 14,6 giờ (cộng từ bảng trong bài báo) | file hợp âm viết theo ký hiệu Harte, lấy từ bộ BPS-FH | chưa đếm được tỷ lệ từng loại hợp âm (Zenodo không phản hồi kịp); chỉ có 32 tác phẩm khác nhau |
| **JazzSAMBA** ([dữ liệu](https://zenodo.org/records/24626406), [bài báo](https://arxiv.org/html/2609.34931)) | 2/1/1/2/1/1 = **8** | CC BY-NC-SA 4.0 | 76 bài jazz quen thuộc; bản phối ưu tiên dài 8,1 giờ, 2,57 GB | lấy từ bản nhạc viết sẵn rồi căn theo thời gian, nên người chơi có thể đánh khác nhãn | 50 bài thu không đồng thời chưa được đếm; vài bài có thể cũng có trong Billboard |

### Các loại hợp âm trong RWC-Pop

"Hợp âm có nốt bảy" là hợp âm ba nốt được thêm một nốt thứ tư. Ở đây có ba loại: `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy).

| Loại | Phần thời gian có nhãn |
|---|---|
| Hợp âm trưởng `maj` | 44,3% |
| Hợp âm thứ `min` | 14,4% |
| Ba loại có nốt bảy | **29,7%** (`min7` 14,3%; `maj7` 8,2%; `7` 7,2%) |
| Hợp âm có ghi chú thêm hoặc bớt nốt | 2,9% |
| Không có hợp âm, N | 2,5% |
| Các loại hiếm | `maj6` 2,3%; `sus4` 1,4%; `dim` 0,8%; `sus2` 0,6%; `aug` 0,4%; `hdim7` 0,4%; `min6` 0,3%; `dim7` 0,1%; `minmaj7` 0,0% |

So với các bài Billboard mà F đang học:

| Nguồn | `7` | `min7` | `maj7` |
|---|---|---|---|
| RWC-Pop, 6,78 giờ | 0,49 giờ | 0,97 giờ | 0,56 giờ |
| Billboard, 367 bài train, 22,0 giờ | 2,59 giờ (11,7%) | 1,96 giờ (8,9%) | 0,88 giờ (4,0%) |

**Cách đếm:** các hợp âm nhiều nốt hơn nữa (9, 11, 13) được tính chung vào loại có nốt bảy tương ứng. Dòng Billboard còn tính cả hợp âm có ghi chú thêm hoặc bớt nốt vào loại gốc của nó, và 22,0 giờ này gồm cả 2,7 giờ hợp âm mà F không có lớp để học. Khi train, F bỏ nhãn của các hợp âm 9, 11, 13 này. Nếu chỉ đếm đúng các lớp của F thì `7`, `min7` và `maj7` có 0,47; 0,93 và 0,50 giờ trong RWC-Pop, còn trong Billboard là 2,12; 1,70 và 0,68 giờ ([receipt của Billboard](../../reports/p0/qualities.csv), [receipt của RWC-Pop](../../reports/aux-audit-v3/a-labels.json)).

**JazzSAMBA,** chỉ đếm trên 26 bài thu đồng thời (2,53 giờ): `7` 33,0%; `min7` 25,2%; `maj7` 17,0%; hợp âm trưởng thường 10,9%; hợp âm thứ thường 7,7%; `hdim7` 2,4%; `dim7` 1,3%. Ba loại có nốt bảy chiếm 75,3%.

### Để sau hoặc ít giá trị

| Dataset | Thông tin |
|---|---|
| MAPS | piano, khoảng 31 GB, CC BY-NC-SA 2.0 FR, phải điền đơn; không ghi rõ có loại hợp âm nào |
| Multi-Keyboard 36-Class Piano Chord ([Zenodo 21077144](https://zenodo.org/records/21077144)) | CC BY 4.0; chỉ có `maj`, `min`, `dim` trong một quãng tám |
| OGCP pilot (`Zaosusu/ogcp-pilot`) | 660 đoạn guitar, 14 loại hợp âm, CC BY 4.0 |
| RWC Instruments ([Zenodo 17170844](https://zenodo.org/records/17170844)) | chỉ có nốt đơn, CC BY-NC 4.0 |
| IdolSongsJp | 15 bài, cấm dùng thương mại; chưa tìm được cách truy cập |

### Không dùng được

| Dataset | Lý do |
|---|---|
| IDMT-SMT-Chords | trang của dataset ghi chỉ dùng để đánh giá; CC BY-NC-ND 4.0 |
| osu2017 | 142 bài, chỉ có nhãn; audio nằm trên các trang sao chép game của bên thứ ba |
| `SebastianBodza/decider-audio-pop909` | chỉ có phần test; licence ghi "other" |
| `Leon299/chords1217`, `GVDVET/Chords`, `Leon299/chords_dataset` | không có trang mô tả, không có licence |
| `Leon299/muse-cn-chord`, `ohollo/lmd_chords`, `PsiPi/captioned-ChordStream` | không có audio |
| `ffatty/5000-chords` | trống |

Trong các dataset một hợp âm mỗi đoạn trên Hugging Face, chưa thấy bộ nào tốt hơn jazznet, bộ đã thử trong F-AUX-v1 và v2.

### Giới hạn của lần khảo sát

- Chỉ tìm trên Zenodo, GitHub, Hugging Face và web, nên có thể còn sót.
- Một lần tìm bị GitHub chặn vì quá giới hạn, và không mở được bài báo DAFx 2026.
- NNLS24 phải tính từ audio. Đặc trưng chroma 12 cột không đổi sang NNLS24 được, còn CQT thì nhiều nhất cũng chỉ ra kết quả gần đúng.

### Bước tiếp theo

Audit RWC-Pop đã xong; xem mục kế tiếp.

## Audit RWC-Pop — 28 December 2026 (AUX-AUDIT-v3)

**RWC-Pop được nhận (ADMIT), nhưng chỉ là ứng viên; result-verifier đã kiểm tra.** Protocol LOCKED by PhatLavar ngày 28/12/2026 ([luật, kết quả và giới hạn](AUX_AUDIT_V3-VIE.md)).

- **Giữ được:** 94 trên 100 bài, 6,103 giờ có nhãn, trong đó 1,780 giờ là hợp âm bốn nốt; không loại hợp âm nào bị che nhãn. Mức tối thiểu là 50 bài, 3,5 giờ và 0,9 giờ.
- **Thời gian:** 94 trên 99 bài khớp mà không cần dời nhãn. **Cao độ:** nhãn khớp âm thanh nhất ở 82,56% số đoạn (cần 80%).
- **Điểm yếu:** `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy) chỉ dựa vào file MIDI, vì công cụ đo âm thanh không qua được bài thử có sẵn đáp án ở hai loại này.
- **Khi train:** bỏ sáu bài, bài P096 đáng ngờ, và ở những chỗ nhãn chỉ ghi hợp âm thứ thường, MIDI cho thấy nốt bảy vẫn vang ở 33% thời gian ([protocol train cần biết gì](AUX_AUDIT_V3-VIE.md#6-protocol-train-sau-này-cần-biết-gì)).
- **Licence CC BY-NC 4.0 (cấm dùng thương mại):** mọi model học từ bộ này, và mọi student học từ model đó, đều phải ghi rõ là phi thương mại.
- **CHƯA kiểm chứng:** bộ này có giúp F hay không, và nhãn với MIDI có được làm độc lập với nhau không.

**Bước tiếp theo khi đó (nay đã làm):** soạn protocol train F với RWC-Pop; xem mục kế tiếp.

## Train F với RWC-Pop — 28 December 2026 (F-RWC-v1)

**Đã chạy trên Kaggle và đã kiểm chứng ngày 29/12/2026: RWC HELPS (RWC có ích), chỉ là ứng viên.** [F-RWC-v1](../teachers/F_RWC_V1-VIE.md) hỏi: thêm 4 đoạn RWC-Pop vào mỗi lượt học có giúp F nhận ra hợp âm bốn nốt tốt hơn so với học lại 4 đoạn bài hát cũ (C1), và hơn cách train gốc L8 (C0) không? Thí nghiệm dùng 6 seed mới.

- **Chuẩn bị dữ liệu:** đạt cả 7 phép kiểm tra; 93 bài, 2.297 đoạn, 6,027 giờ có nhãn.
- **Muốn đạt,** nhánh học RWC phải đúng hợp âm bốn nốt nhiều hơn cả hai nhánh kia ít nhất 2,0 điểm, khi các nhánh nói "bốn nốt" nhiều bằng nhau. Điểm chung không được giảm và phải giữ được mười giới hạn.
- **Kết quả:** hơn C1 4,31 điểm (khoảng tin cậy theo bài [1,75; 7,17]) và hơn C0 4,83 điểm. Điểm chung tăng 1,90 và 1,80, và cả mười giới hạn đều đạt.
- **Phần tăng chủ yếu ở `min7`** (hợp âm thứ có thêm nốt bảy). `7` gần như không đổi so với C1 (+0,69), còn `maj7` có quá ít dữ liệu.
- **Giới hạn:** đây là thí nghiệm thứ sáu trên đúng 110 bài đó, nên chỉ có nghĩa là có triển vọng trên các bài này. F mới chỉ là ứng viên; F + HMM hiện tại không thay đổi.
- **Licence:** mọi model học từ RWC, và mọi student của nó, đều là phi thương mại.

[Kết quả và giới hạn](../teachers/F_RWC_V1-VIE.md#train-29122026-rwc-helps-chỉ-là-ứng-viên). Việc tiếp theo nằm ở mục kế tiếp.

## Hướng đi và cập nhật khảo sát — 29 December 2026

**PhatLavar quyết định ngày 29/12/2026: RWC-Pop đã đủ điều kiện, nhưng chưa đưa vào bộ dữ liệu train chính thức của F.** Trước hết tìm và kiểm tra thêm các dataset mới. Khi có đủ dataset đạt yêu cầu thì gộp lại và train chung một lần. Trong lúc đó, L8 trên bài hát vẫn là cách train gốc, và F + HMM hiện tại không thay đổi.

**Cập nhật khảo sát,** do phiên chính làm, chỉ dựa trên thông tin công bố và file nhãn. Chưa mở audio nào và chưa nhận dataset nào.

| Dataset | Có gì mới | Trạng thái |
|---|---|---|
| **JazzSAMBA** ([Zenodo 24626406](https://zenodo.org/records/24626406), CC BY-NC-SA 4.0) | đã đếm đủ 76 bài: 8,03 giờ có nhãn trong các bản thu ưu tiên | sẽ audit tiếp theo |
| **BPSD v3** ([Zenodo 25488518](https://zenodo.org/records/25488518), CC BY 3.0) | đã đếm một trong bốn bản thu đã hết bản quyền: 32 chương nhạc, 3,65 giờ | sẽ audit tiếp theo |
| FaiSonic MMD ([GitHub](https://github.com/Kreuzter0421/FaiSonic-MMD), arXiv 2611.13503) | mới tìm thấy: 500 bài pop (250 tiếng Trung, 250 tiếng Anh), hợp âm do nhạc sĩ chuyên nghiệp ghi | hiện chưa dùng được: không có audio, chỉ có phổ mel (một dạng ảnh của âm thanh), không ghi licence |
| JAAH | xem lại: chroma (bảng độ mạnh của từng nốt) được công bố chỉ có 12 cột, F cần 24; đã thử ở P2 | không dùng được cho F |
| JSIR | 267 bản thu jazz, 25,6 giờ; audio chỉ là mã video YouTube | không dùng được |
| Jazz Trio Database | audio bị hạn chế truy cập; các nguồn đã xem chỉ nói về nhịp, không nói về nhãn hợp âm | hiện chưa dùng được |

**JazzSAMBA, số giờ của từng loại hợp âm:**

| Nhóm bài | Tổng số giờ | `7` | `min7` | `maj7` | `hdim7` | `dim7` | Ba loại `7`, `min7`, `maj7` | Thời gian có nốt thêm hoặc nốt biến đổi |
|---|---|---|---|---|---|---|---|---|
| 26 bài thu đồng thời | 2,53 | 0,84 | 0,64 | 0,43 | chưa có số | chưa có số | 75,3% | 10,5% |
| 50 bài thu không đồng thời | 5,50 | 1,98 | 1,57 | 0,77 | 0,17 | 0,12 | 78,5% | 14,7% |

- F bỏ qua các hợp âm có nốt thêm hoặc nốt biến đổi, nên số giờ dùng được sẽ thấp hơn.
- Có một bài trùng tên với một trong 883 tên bài của Billboard: "Almost Like Being in Love", nằm trong phần test đang giữ kín. Mới chỉ biết là trùng tên. Bài này sẽ bị bỏ ra.

**BPSD v3, một bản thu:** `maj` 42,9%; `7` 27,6% (1,01 giờ); `min` 16,9%; `dim7` 6,7%; `dim` 2,3%; `min7` 1,5%; `hdim7` 1,0%; `maj7` 0,2%. Cả bốn bản thu có khoảng 14,6 giờ, nhưng chỉ gồm 32 tác phẩm khác nhau.

**Bước tiếp theo khi đó (nay đã làm):** audit JazzSAMBA và BPSD v3; xem mục kế tiếp.

## Audit JazzSAMBA và BPSD v3 — 29 December 2026 (AUX-AUDIT-v4)

**BPSD v3 được nhận (ADMIT); JazzSAMBA chưa kết luận được (INCONCLUSIVE). Result-verifier đã kiểm tra cả hai bằng code riêng.** Protocol LOCKED by PhatLavar ngày 29/12/2026 ([luật, kết quả và giới hạn](AUX_AUDIT_V4-VIE.md)).

- **BPSD v3: vào danh sách chờ train chung.** Giữ 124 trên 127 bản thu, đủ 32 tác phẩm: 3,550 giờ khi mỗi tác phẩm tính một lần, trong đó hợp âm `7` có 0,987 giờ. Nhãn khớp với nốt ở 88,2% số đoạn (cần 80%). `maj7` bị bỏ qua vì quá ít tác phẩm có loại này.
- **JazzSAMBA: chưa vào danh sách, nhưng không bị loại.** Các nốt người chơi piano đã bấm chỉ xác nhận 60,6% số nhãn (70% là đạt, 50% là không đạt). Còn 45 bài và 2,056 giờ, trong khi cần 3,0 giờ. File ghi nốt piano của cả 25 bài thu đồng thời bị sai đồng hồ ([chi tiết](AUX_AUDIT_V4-VIE.md#3-cần-biết-gì-về-jazzsamba)).
- **Được nhận không có nghĩa là BPSD sẽ giúp F.** AAM cũng từng được nhận mà không giúp được.
- **Khi train chung:** chọn BPSD theo tác phẩm, và phải ghi công (CC BY 3.0) ([danh sách](AUX_AUDIT_V4-VIE.md#4-khi-train-chung-cần-biết-gì-về-bpsd)).

**Phép so sánh làm sau audit, không phải kết luận mới:** với các hợp âm jazz được chọn nốt bằng tay (Chord-Jazzification), cùng luật này cho 86,9%. Theo cách đọc đã chốt từ trước, con số đó không cho biết mức 70% có công bằng với nhạc jazz chơi thật hay không. JazzSAMBA vẫn chưa kết luận được ([chi tiết](AUX_AUDIT_V4-VIE.md#phép-so-sánh-làm-sau-audit-29122026)).

**Các dataset cho F khi đó** (hiện nay: xem [mục kế tiếp](#train-chung-f-mix-v1--29-december-2026))**:** RWC-Pop đạt yêu cầu và đã giúp F trong F-RWC-v1, việc đưa vào bộ train được để sau; BPSD v3 đạt yêu cầu, chưa từng train; JazzSAMBA chưa kết luận được. `maj7` vẫn là loại F thiếu nhất.

**Bước tiếp theo khi đó (nay đã quyết định):** train chung; xem mục kế tiếp.

## Train chung F-MIX-v1 — 29 December 2026

**Đã chạy trên Kaggle và đã kiểm chứng ngày 30/12/2026: bài hát + RWC; không nhận BPSD.** [F-MIX-v1](../teachers/F_MIX_V1-VIE.md), LOCKED by PhatLavar ngày 29/12/2026, hỏi: bộ train chính thức của F nên là chỉ bài hát (C0), bài hát + RWC-Pop (R), hay bài hát + RWC-Pop + BPSD v3 (RB)? Thí nghiệm dùng 6 seed mới.

- **Bước 1:** R phải đúng hợp âm bốn nốt nhiều hơn C0 ít nhất 2,0 điểm, khi hai nhánh nói "bốn nốt" nhiều bằng nhau. Nếu không đạt thì bộ train vẫn chỉ có bài hát.
- **Bước 2:** chỉ thêm BPSD nếu RB hơn R ít nhất 1,0 điểm.
- **Kết luận nào cũng không dẫn đến một lần train khác.** F + HMM hiện tại không thay đổi.
- **BPSD được chọn theo tác phẩm và độ dài,** bỏ qua `maj7`, và phải ghi công. R, RB và student của chúng là phi thương mại vì có RWC.

**Kết quả:**

- **Bước 1 đạt:** R hơn C0 5,89 điểm (khoảng tin cậy theo bài [3,21; 8,79]) và giữ được cả mười giới hạn.
- **Bước 2 không đạt:** RB chỉ hơn R 0,88 điểm, khoảng tin cậy theo bài [−1,44; 3,26] có chứa số 0, và khả năng nhận ra `min7` giảm 2,84 điểm (giới hạn là 2,0).
- Với BPSD, điều này nghĩa là "chưa cho thấy có lợi", không phải "BPSD vô ích": khoảng tin cậy rộng hơn dự tính. Quyết định vẫn giữ nguyên.
- Đây vẫn là 110 bài cũ, được dùng lần thứ bảy.

| Dataset cho F | Tình trạng ngày 30/12/2026 |
|---|---|
| Bài hát + RWC-Pop | **bộ train chính thức của F**, như nhánh R; model và student đều là phi thương mại |
| BPSD v3 | đã qua kiểm tra; không được nhận, thôi dùng cho F |
| JazzSAMBA | chưa kết luận được; chưa vào danh sách |
| AAM | đã qua kiểm tra; không đủ lợi, đã đóng |

`maj7` vẫn là loại F thiếu nhất. [Kết quả và giới hạn](../teachers/F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd).

**Bước tiếp theo: còn mở, PhatLavar quyết định.** Chưa có việc train nào được duyệt. Khảo sát mới nằm ở mục kế tiếp.

## Khảo sát tìm maj7, dim và sus — 30 December 2026

**Chỉ là khảo sát, theo yêu cầu của PhatLavar: chưa nhận và chưa tải dataset nào, chưa duyệt protocol hay việc train nào.** Có hai câu hỏi: bộ nào có nhiều hợp âm `maj7`, `dim` và `sus`, và các bộ hay dùng trong những bài báo về nhận dạng hợp âm thì sao? Phiên chính làm khảo sát này, dựa trên file nhãn, thông tin công bố và trang web. Các số đếm và tỷ lệ không có receipt.

- **`maj7`:** hợp âm trưởng có thêm nốt bảy.
- **`sus2`, `sus4`:** hợp âm "treo", nốt thứ ba được thay bằng nốt thứ hai hoặc nốt thứ tư.
- **`dim`:** hợp âm giảm, hai nốt trên gần nốt gốc hơn so với hợp âm trưởng.

**Kết luận: chưa tìm thấy bộ có sẵn nào vừa có audio hợp pháp, vừa là bài hát thật, vừa có nhiều `maj7`, `dim` hoặc `sus`.** Trong ba loại, `dim` là yếu nhất: chưa thấy nguồn bài hát thật nào dùng được. Bộ nên kiểm tra trước là POP909-CL, nhưng bộ này không có audio, phải tự tạo âm thanh từ file nốt nhạc.

### Nhãn hiện có đang chứa bao nhiêu

Đơn vị là giờ, trong ngoặc là số bài. Billboard ở đây chỉ gồm 367 bài dùng để train; không đọc các phần đang giữ kín. GuitarSet và SWD không tính trong bảng này. RWC-Pop tính đủ 100 bài; F chỉ học từ 93 bài trong số đó (6,027 giờ).

| Nguồn | `maj7` | `sus4` | `sus2` | `dim` | `aug` | `dim7` | `hdim7` | F không có loại này |
|---|---|---|---|---|---|---|---|---|
| Billboard, 22,01 giờ | 0,68 (87) | 0,15 (54) | 0,05 (18) | 0,04 (30) | 0,01 (10) | 0,01 (3) | 0,04 (19) | 2,66 giờ |
| RWC-Pop, 6,78 giờ | 0,50 (74) | 0,10 (48) | 0,04 (15) | 0,05 (37) | 0,03 (16) | 0,01 (6) | 0,03 (14) | 0,31 giờ |

Những hợp âm F không có loại tương ứng thì hiện bị bỏ qua. Một số gần giống `sus4` hoặc `maj7`:

- **Billboard:** `sus4(b7,9)` 0,171 giờ, `sus4(b7)` 0,139 giờ, `sus4(b7,9,13)` 0,015 giờ, `maj9` 0,156 giờ, `maj13` 0,034 giờ.
- **RWC-Pop:** `sus4(b7)` 0,079 giờ (hai cách viết), `maj9` 0,062 giờ, `maj7(9)` 0,002 giờ.

Nếu rút gọn chúng về `sus4` và `maj7` thì `sus4` tăng từ khoảng 0,25 lên 0,65 giờ, `maj7` từ khoảng 1,18 lên 1,43 giờ. `dim` không được thêm gì. Cách này không cần dữ liệu mới, nhưng làm thay đổi nhãn dùng để train, và `sus4(b7)` sẽ mất nốt bảy. Muốn làm thì cần một protocol riêng được khóa. **Ở đây chỉ ghi lại, chưa quyết định.**

### Bộ nên kiểm tra trước: POP909-CL

[Kho dữ liệu](https://github.com/AndyWeasley2004/POP909-CL-Dataset), commit `0e06063995ef237585c2ad48336cfae1b960beae`, licence MIT; [arXiv 2510.06528](https://arxiv.org/abs/2510.06528).

- **Nội dung:** 906 bài pop tiếng Trung, ở dạng MIDI (file ghi nốt nhạc, không phải âm thanh) của bản chuyển soạn cho piano. Nhạc sĩ chuyên nghiệp đã sửa hợp âm; sau đó tên hợp âm được suy ra tự động từ các nốt họ ghi.
- **Dung lượng:** `POP909_processed.zip`, 4.814.351 byte. **Không có audio; phải tự tạo âm thanh từ MIDI.**

Tỷ lệ thời gian trong một mẫu, cứ 8 bài đọc file nhãn của 1 bài (114 bài), đọc trực tuyến:

| `maj` | `min` | `min7` | `sus2` | `sus4` | `maj7` | `7` | N | `dim` | `aug` | `hdim7` | `dim7`, `minmaj7` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 51,3% | 33,5% | 4,6% | 2,4% | 2,3% | 2,1% | 1,6% | 1,4% | 0,6% | 0,1% | 0,1% | 0,0% |

Số bài trong mẫu có loại đó: `sus4` 72, `maj7` 70, `sus2` 66, `dim` 26.

**Ước tính cho cả 906 bài, không phải số đếm,** với nhịp cố định 0,6 giây mỗi phách như trong file: khoảng 49 giờ, trong đó `sus2` 1,2 giờ, `sus4` 1,1 giờ, `maj7` 1,0 giờ, `dim` 0,3 giờ và `aug` 0,05 giờ.

**Đính chính ngày 30/12/2026:** chương trình đặt nhãn của bộ này bỏ qua nốt thấp nhất, nên việc tách `sus2` và `sus4` không đáng tin. Đếm lại đúng 114 file đó theo luật nốt thấp nhất của [F-POP-v1](../teachers/F_POP_V1-VIE.md) thì ước tính cả bộ có khoảng 1,6 giờ `sus2` và 0,7 giờ `sus4`, thay vì 1,2 và 1,1. Khoảng 0,1 giờ `min7` có thể là `maj6`. Đây cũng chỉ là ước tính, và bảng ở trên vẫn giữ tên gốc của bộ dữ liệu. **Số đo thật, có sau đó trong cùng ngày,** ở bước [chuẩn bị dữ liệu](../teachers/F_POP_V1-VIE.md#chuẩn-bị-dữ-liệu-30122026-đạt-cả-13-phép-kiểm-tra) của F-POP-v1, sau khi áp dụng mọi luật: `sus2` 1,27 giờ, `sus4` 0,68 giờ, `maj7` 0,96 giờ, `dim` 0,24 giờ; `aug` quá ít nên bị bỏ qua.

**Rủi ro:**

- **Âm thanh do máy tạo.** AAM cũng là âm thanh do máy tạo và [không giúp F đủ nhiều](../teachers/F_AAM_V1-VIE.md#train-28122026-no-useful-gain). Một luận văn ([arXiv 2512.22621](https://arxiv.org/abs/2512.22621)) cũng không thấy lợi đáng kể trên nhạc pop thật khi train thêm bằng âm thanh do máy tạo.
- `sus2` và `sus4` có thể gồm đúng những nốt giống nhau; khi đó chỉ nốt bass (nốt thấp nhất) mới phân biệt được.
- Chưa kiểm tra nhãn có khớp với nốt hay không. `dim7` và `aug` vẫn gần như không có.
- Licence MIT chỉ áp dụng cho kho dữ liệu. Các bài hát thuộc về người khác, nên âm thanh tạo ra phải giữ riêng tư.

**Tham khảo về cách tạo âm thanh:** [decider-audio-pop909](https://huggingface.co/datasets/SebastianBodza/decider-audio-pop909): 23 nhóm nhạc cụ, 4 bộ tiếng nhạc cụ, công cụ tinysoundfont, 2.000 đoạn, 4,48 giờ, chỉ có phần test. Licence của bộ này ghi là "other"; không dùng để train F.

### Các bộ hay gặp trong bài báo về nhận dạng hợp âm

| Bộ | Tình trạng |
|---|---|
| Billboard, RWC-Pop | F đã học |
| Isophonics (Beatles, Queen, Carole King, Zweieck), Robbie Williams, USPOP2002 | nhãn công khai nhưng không kèm audio, và PhatLavar không có audio. USPOP, 195 file nhãn, 14,0 giờ: `maj7` 2,5%, `sus4` 1,3%, `sus2` 0,7%, tức không nhiều `sus` hơn POP909-CL; tỷ lệ `dim` chưa được báo cáo |
| [JSIR](https://github.com/MALerLab/JSIR), 267 bản thu jazz | có tỷ lệ `maj7` cao nhất, **nhưng không dùng được:** audio chỉ là mã YouTube và MusicBrainz. Khoảng 22,1 giờ, tỷ lệ ở bên dưới |
| JAAH | chỉ có nhãn và chroma 12 cột; không đổi được sang dạng 24 cột mà F cần |
| [m-a-p/Chords1217](https://huggingface.co/datasets/m-a-p/Chords1217), CC BY-NC 4.0 | vẫn bị loại. Phải xin quyền truy cập, mới chỉ thấy tên thư mục. Bộ 1.217 bài mang tên này [có chứa Billboard](teacher-review/PAPER_DATA_ACCESS_REVIEW-VIE.md), nên có thể trùng với các bài đang giữ kín. Cũng chưa rõ người đăng có quyền chia sẻ audio hay không |
| `Leon299/chords1217` | file ZIP 5,27 GB, không có trang mô tả, không có licence; không dùng |

**Tỷ lệ trong JSIR:** `7` 32,1%; `min7` 26,6%; `maj7` 16,8% (203 bản thu); `hdim7` 4,1%; `sus4(b7)` 1,8% (11 bản thu); `dim7` 0,5%; `dim` 0,3%; `sus4` 0,1%. Mỗi đoạn chỉ tính tối đa 30 giây và chưa bỏ những phần mà bộ này đánh dấu là không hợp lệ, nên số giờ khác con số 25,6 giờ ghi ngày 29/12.

### Các bộ khác, không dùng

| Bộ | Lý do |
|---|---|
| `audio-tau/pop909-with-songs` | phải xin quyền truy cập; không rõ quyền đối với các bài hát |
| PIANO-AUG ([Zenodo 6327395](https://zenodo.org/records/6327395), CC BY 4.0) | quá nhỏ: 29 phút, một tiếng piano do máy tạo, nốt gốc luôn ở dưới cùng |
| Simple Chords ([Zenodo 7030288](https://zenodo.org/records/7030288)) | chỉ có bảng nốt, không có audio |
| `mrBird006/piano-chord-decting-dataset` | 12.261 nốt và hợp âm rời do máy tạo, tên hợp âm do máy đoán; cùng kiểu với jazznet |
| osu2017 (`instr3/osu-dataset`) | 142 bài; audio chỉ có trên các trang sao chép của game |
| MulTTiPop | chỉ để đánh giá, audio là link YouTube |
| GOAT (guitar) | phải hỏi xin; không có tên hợp âm |
| UMA-Piano | không tìm thấy trang tải hay licence |

### Giới hạn của khảo sát

- Tỷ lệ của POP909-CL tính từ một mẫu.
- Chưa mở các bộ phải xin quyền truy cập.
- Lượt tìm đầu trên GitHub bị giới hạn một phần. Các lượt tìm về dataset, guitar và jazz sau đó đã được làm lại và không thấy gì mới.

### Bước tiếp theo

PhatLavar đã chọn POP909-CL làm lần thử dữ liệu cuối cùng cho F, xem bên dưới. **Protocol của lần thử này, [F-POP-v1](../teachers/F_POP_V1-VIE.md), đã LOCKED by PhatLavar (30/12/2026). Phần chuẩn bị dữ liệu đạt cả 13 phép kiểm tra; phần train đang chờ PhatLavar chạy trên Kaggle, chưa có kết quả train.** Bản khóa cho phép tải bốn file.

### Luật dừng cho dữ liệu của F (PhatLavar, 30/12/2026)

1. **POP909-CL là lần thử dữ liệu cuối cùng cho F.** Nếu có ích thì thêm vào bộ train. Nếu không thì bộ train vẫn là bài hát + RWC-Pop ([F-MIX-v1](../teachers/F_MIX_V1-VIE.md)). Sau đó không tìm thêm dataset và không thử thêm dữ liệu nào cho F.
2. **Các loại hợp âm thường gặp** (trưởng, thứ và `7`) phải giữ được mức hiện nay.
3. **Sau đó mới đến ba [điều kiện đã có](../teachers/F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại) để thay teacher:** kiểm tra trên các bài chưa từng dùng, hoặc PhatLavar chọn bỏ qua; chỉnh lại HMM (bước làm mượt chuỗi hợp âm) rồi so với F + HMM; PhatLavar quyết định. Bước HMM từng được gác lại ngày 28/12, nay trở lại kế hoạch, sau lần thử POP909-CL. Chưa lên lịch. **Cập nhật ngày 31/12/2026:** các điều kiện này nay có protocol là [T10](../teachers/T10_TEACHER_REPLACEMENT-VIE.md), LOCKED by PhatLavar. T10 chạy sau khi kết quả của F-POP-v1 được kiểm chứng, với ứng viên do kết quả đó chỉ định. PhatLavar không bỏ qua bước kiểm tra trên bài giữ kín: cho mở 111 bài Billboard test thêm một lần.
4. **F không cần nhận ra được `dim` hay `sus` trước.** Đề xuất cho student sau này, chưa phải thiết lập đã khóa: ở giai đoạn 2, các loại này học từ nhãn do người ghi, không học từ F ([ý tưởng](../student/S2B_SKETCH-VIE.md#14-ý-tưởng-thêm-sau-giai-đoạn-1-không-dùng-nhãn-người-30122026)).

**Lý do:** RWC-Pop có ích. AAM, BPSD và việc train lâu gấp đôi đều không cho đủ lợi.

**Quyết định này chưa cho phép:** tải dữ liệu, train, dùng dữ liệu đang giữ kín hay thay teacher. Sau đó trong cùng ngày, bản khóa riêng của F-POP-v1 đã cho phép tải bốn file và train theo protocol đó.

**Các mục còn lại:** không mở lại JazzSAMBA và các bộ đang tạm dừng. Ý tưởng rút gọn `sus4(b7)` hoặc `maj9` về các loại F có vẫn chỉ được ghi lại; PhatLavar chưa quyết định.

**Ghi thêm một ý tưởng, 01/01/2027:** [dạy F theo ba pha](../teachers/F_THREE_PHASE_IDEA-VIE.md) của PhatLavar (hợp âm đơn, nhạc do máy chơi, bài hát thật). Đây mới chỉ là ý tưởng. Luật dừng ở trên vẫn có hiệu lực; chỉ PhatLavar mới mở lại được.
