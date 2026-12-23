# AUX-AUDIT-v1.2, v1.2.1 và v1.2.2: máy tự kiểm tra cao độ audio, và sửa A4 của AAM (`aux-audit-v1.2.1`, `aux-audit-v1.2.2`)

[English](AUX_AUDIT_V1_2.md)

**Trạng thái (23/12/2026): A8 PASS cho AAM và cho jazznet, đã được result-verifier kiểm tra.** Cả hai mới chỉ là ứng viên: chưa train gì, và tài liệu này không cho phép train.

- **AAM** là **ADMIT**: được nhận làm ứng viên với đầy đủ nhãn maj/min, không mask. Lần chạy `aux-audit-v1.2.2` đã sửa A4, và result-verifier đã ra lại đúng kết quả ([mục 4](#4-aam-một-lỗi-ở-a4)).
- **jazznet** là **ADMIT-WITH-MASK**, tức là được nhận làm ứng viên nhưng phải bỏ qua một số phần. Có hai mask ([mục 5](#5-jazznet-hai-mask-và-một-luật-chia-nhóm)).
- **Guitar-TECHS** vẫn REJECT ([v1.1](AUX_AUDIT_V1_1-VIE.md)) và không chạy ở đây.

| Dataset | A0 | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | Quyết định |
|---|---|---|---|---|---|---|---|---|---|---|
| AAM | pass | pass | pass | pass | pass (v1.2.2; receipt v1 ghi MASK) | pass | pass | pass | **pass** | ADMIT, đủ nhãn maj/min (ứng viên) |
| jazznet | pass | pass | pass | pass | pass | pass | pass | pass | **pass** | ADMIT-WITH-MASK (ứng viên) |

| Mục | Đường dẫn |
|---|---|
| Config | [aux-audit-v1.2.1.json](../../configs/auxaudit/aux-audit-v1.2.1.json) (bản đã chạy), [aux-audit-v1.2.json](../../configs/auxaudit/aux-audit-v1.2.json) (dừng trước gate) |
| Code | [pitch.py](../../src/acr/data/auxaudit/pitch.py), [pitch_check.py](../../src/acr/experiments/auxaudit/pitch_check.py), [note_range.py](../../src/acr/experiments/auxaudit/note_range.py) |
| Test | [test_aux_audit_v12.py](../../tests/test_aux_audit_v12.py), [test_aux_audit_v121.py](../../tests/test_aux_audit_v121.py) |
| Receipt cài đặt | [v1.2.1](../../reports/aux-audit-v1.2.1/setup-verification.json), [v1.2](../../reports/aux-audit-v1.2/setup-verification.json) |
| Receipt kết quả | [AAM](../../reports/aux-audit-v1.2.1/aam), [jazznet](../../reports/aux-audit-v1.2.1/jazznet), [controls.json](../../reports/aux-audit-v1.2.1/controls.json) |
| Audit trước | [AUX-AUDIT-v1](AUX_AUDIT_V1-VIE.md), [AUX-AUDIT-v1.1](AUX_AUDIT_V1_1-VIE.md) |

## Vài từ cần biết

| Từ | Nghĩa |
|---|---|
| Số MIDI | Số thứ tự của nốt nhạc; số càng lớn, nốt càng cao. Phím cao nhất của đàn piano là 108 |
| Segment | Một đoạn audio mang một nhãn hợp âm |
| X | Phần bị bỏ qua: không dùng để train, không chấm điểm |
| Mask | Luật ghi rõ phần nào phải bỏ qua, hoặc phần nào của nhãn không được dùng |
| Gate | Ngưỡng phải đạt, chốt trước khi thấy kết quả |

## 1. Vì sao đổi A8

Ở v1 và v1.1, A8 cần PhatLavar nghe các đoạn trích rồi đánh dấu nhãn đúng hay sai. PhatLavar không phân biệt được hợp âm bằng tai, và chưa có câu trả lời nào được điền. v1.2 thay việc nghe bằng một phép kiểm tra tự động. Máy đo xem audio có chứa các nốt mà nhãn nêu tên hay không, và nhãn đó có khớp hơn chính nó khi bị dịch lên hoặc xuống hay không.

**Quy tắc chung (PhatLavar, 23/12/2026): không bước nào được cần PhatLavar nghe hoặc kiểm tra bằng tay.** Việc gì máy không tự kết luận được thì ghi là "inconclusive" (chưa kết luận được).

**v1.2 dừng trước gate.** Protocol giả định (W2) rằng nốt của jazznet nằm trong khoảng MIDI 21–116. Implementer phát hiện có nốt lên tới 133 nên dừng lại. Lúc đó chưa tính control hay điểm nào. v1.2 được giữ nguyên trong hồ sơ ở trạng thái này.

**v1.2.1 bỏ các segment jazznet mà phép kiểm tra không đo được.** Một segment bị bỏ nếu có nốt trên MIDI 116 vang lên trong đó (R1). Cả clip bị bỏ nếu file MIDI có số lớn hơn 127 (R2).

| Segment có nhãn của jazznet | Số segment | Số giờ |
|---|---|---|
| Ban đầu | 18.571 | 11,31 |
| Bỏ theo R1 | 1.730 | 1,02 |
| Bỏ thêm theo R2 | 36 | 0,02 |
| Bỏ thêm theo R3 (bản sao giống từng byte) | 0 | 0 |
| **Tổng số bị bỏ** | **1.766** | **1,04** |
| Còn lại | 16.805 | 10,27 |
| Được chấm, sau khi audio giống hệt chỉ tính một lần | 15.872 | – |

Phần bị bỏ là bỏ vĩnh viễn, kể cả với danh sách train sau này ([range_excluded.csv](../../reports/aux-audit-v1.2.1/jazznet/range_excluded.csv)).

## 2. Triển khai và lần chạy

Cả hai protocol đều LOCKED by PhatLavar ngày 23/12/2026. Bản đầy đủ, chép nguyên văn, nằm trong tài liệu tiếng Anh: [phụ lục A](AUX_AUDIT_V1_2.md#appendix-a-locked-protocol-v12) và [phụ lục B](AUX_AUDIT_V1_2.md#appendix-b-locked-protocol-v121). Tóm tắt tiếng Việt ở [mục 8](#8-tóm-tắt-hai-protocol-đã-khóa).

| Bước | Ghi nhận |
|---|---|
| Triển khai | Commit `768080e`, tag `exp/aux-audit-v1.2.1` |
| Test | 99 pass (v1.2: 28; v1.2.1: 16; v1.1: 20; v1 và cài đặt notebook: 35); `tools/verify_structure.py` pass |
| Lần chạy | Bắt đầu 15:29:50 (+07), sau commit config lúc 15:29:40; 809,9 giây trên CPU máy cá nhân, 6 tiến trình (giới hạn 60 phút) |
| Kết quả | Commit `32e12a4`. Tiêu đề commit ghi "unverified" vì verifier chạy sau đó |

Lệnh: `.venv/Scripts/python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.2.1.json --stage pitch`

## 3. Kết quả A8

Một segment "thắng" khi nhãn của nó có điểm cao hơn hẳn mọi bản dịch có bộ nốt khác.

| Gate | Yêu cầu | AAM | jazznet |
|---|---|---|---|
| P1, tỷ lệ segment thắng | ≥ 80% | 1.298/1.368 = **94,88%** | 15.853/15.872 = **99,88%** |
| P2, tỷ lệ file bị nghi sai | ≤ 2% | 0/20 | 0/4.797 |
| P3, số nhóm clip một hợp âm bị nghi sai | 0 | không áp dụng | 0/54 |
| **A8** | | **PASS** | **PASS** |

**Ảnh hưởng của phần bị bỏ (chỉ báo cáo, không phải gate).** Nếu coi mọi segment jazznet bị bỏ đều thua, P1 là 15.853/17.603 = **90,06%** ([pitch_check.json](../../reports/aux-audit-v1.2.1/jazznet/pitch_check.json)).

Các control dùng để thử chính phép kiểm tra:

| Control | Hợp lệ khi | AAM | jazznet |
|---|---|---|---|
| K1, dịch cao độ audio một khoảng biết trước | ≥ 90% file cho thấy đúng khoảng dịch | 20/20 | 200/200 |
| K2, tráo nhãn sai | P1 phải trượt | thắng 4,3%, trượt đúng như yêu cầu | thắng 6,3%, trượt đúng như yêu cầu |
| K3, bản thu GuitarSet train được coi là audio tốt (dùng chung) | đạt P1 và P2 | 918/947 = 96,94%; 0/112 file bị nghi sai | cùng control |

Có thêm 200 clip một hợp âm của jazznet được dịch cao độ, chỉ để báo cáo; 99% cho thấy đúng khoảng dịch. K1 của jazznet chỉ dùng file có nốt trong MIDI 26–110, nên chỉ chứng minh phép kiểm tra nhạy trong khoảng đó (luật R5).

Không file nào bị nghi sai. Các segment thua được liệt kê theo dataset: 70 của [AAM](../../reports/aux-audit-v1.2.1/aam/disagreements.csv), 19 của [jazznet](../../reports/aux-audit-v1.2.1/jazznet/disagreements.csv).

### Kiểm chứng

Result-verifier dùng script riêng, chỉ import `acr.vocabulary` để đọc nhãn cho K3. Bốn bản protocol, các config gốc, receipt và hash của code đều khớp giá trị đã pin; commit của lần chạy trùng với tag. Verifier cũng xem lại A0–A6:

| Bước | AAM | jazznet |
|---|---|---|
| A0–A3 | pass (125,55 giờ) | pass (11,31 giờ) |
| A4 | đạt ngưỡng; **không ra lại được mask** (mục 4) | pass (3.570/3.570 khớp hoàn toàn) |
| A5 | pass (MIDI 99,98%, audio 92,06%) | pass (30/30; trên 300 clip verifier tự chọn: 859/860) |
| A6 | pass, 0 trùng | pass, 0 trùng |

A7 đã được kiểm chứng ngày 22/12 ([v1.1, mục 8](AUX_AUDIT_V1_1-VIE.md#8-kết-quả-a7-chung-22122026)) và không chạy lại.

### Giới hạn của bằng chứng

- Audio của AAM chỉ có 20 trong 3.000 bài. 2.980 bản mix còn lại chưa được kiểm tra.
- Với jazznet, verifier chấm lại audio của 519 trong 8.824 file, không phải tất cả.
- Nhãn được lấy từ chính file MIDI đã tạo ra audio. Pass nghĩa là audio và nhãn đi đúng cặp; nó không kiểm tra khả năng gán nhãn của con người.
- Một số hợp âm có cùng bộ nốt (ví dụ maj6 và min7). Với chúng, thắng chỉ xác nhận bộ nốt, không xác nhận nốt gốc (root).
- Phép kiểm tra không xác nhận được nốt thấp nhất (bass) hay thể đảo. Lỗi lẻ tẻ ở từng clip, dưới mức cho phép 20%, chỉ được liệt kê chứ không làm trượt.

**Những chỗ bằng chứng yếu nhất**, theo báo cáo của result-verifier ngày 23/12/2026:

AAM

- A4 chỉ vượt ngưỡng 80% có 1,6 điểm phần trăm (81,60% khi bỏ Demo).
- Ở khoảng 36% số bài, chưa tới 80% thời gian có nhãn khớp với MIDI.
- Phần kiểm tra audio của A5 chỉ đạt khi gộp các bài lại (603/655 = 92,06%). Riêng các bài 0080, 0192 và 2828 chỉ đạt 78%, 63% và 59%. Tính chung cả 20 bài thì được 95,1%.
- 58 trong 70 segment thua đến từ ba bài: 2990 (26), 2720 (16) và 2828 (16). Khoảng dịch thắng nhiều nhất là +5 (35 trong 70), và 27 trong 70 segment có nốt của nhãn không xuất hiện trong MIDI.

jazznet

- Cả 19 segment thua đều là hợp âm bấm ở vùng cao (nốt thấp nhất MIDI 91–94, nốt cao nhất 100–104): 16 maj7, 2 sus4 và 1 sus2. Mức thua tối đa là 0,016.
- Càng lên cao, khoảng cách thắng càng nhỏ: trung vị khoảng 0,18–0,28 ở dưới MIDI 84, và khoảng 0,08–0,10 ở trên mức đó.
- Toàn bộ là một tiếng piano tổng hợp, với nhiều bản tạo ra bị lặp lại.

### CHƯA kiểm chứng

- Chạy lại A7.
- Chấm lại toàn bộ audio của jazznet.
- Việc không có lần chạy nào trước đó mà không được ghi lại.
- Các trang Zenodo, ngoài file JSON từ API đã lưu.
- 2.980 bản mix của AAM.
- Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo. Kết quả của verifier được chép vào đây từ handoff.

## 4. AAM: một lỗi ở A4

Result-verifier tìm ra lỗi này, và phiên chính đã xác nhận trong code.

A4 so nhãn với các nốt trong MIDI của bài. Luật đã khóa yêu cầu bỏ trống và giai điệu (melody). Nhưng 2.003 trong 3.000 bài có thêm file `<id>_Demo.mid`, là bản trộn chung có cả trống lẫn giai điệu. `instruments.txt` không liệt kê file Demo, nên [aam.py](../../src/acr/experiments/auxaudit/aam.py) gán vai trò "unknown" (không rõ) và vẫn giữ chúng lại.

| A4 của AAM | Yêu cầu | Receipt (giữ Demo) | Verifier (bỏ Demo) |
|---|---|---|---|
| Nhãn khớp với MIDI | ≥ 80% | 82,34% | 81,60% |
| Nốt thêm bị giấu (nhãn ghi hợp âm ba nốt maj/min nhưng có nốt thứ tư: 6, b7 hoặc 7, ngân dài) | mask nếu ≥ 5% | 19,15% | 0,10% |
| Kết quả | | pass, kèm mask chỉ dùng root+triad | pass, không mask |

Khi giữ file Demo, verifier ra đúng y số trong receipt.

**Phiên chính tự kiểm tra thêm.** Trong cả 3.000 bài, "Demo" là tên track duy nhất không có trong `instruments.txt`. Trong mẫu 60 bài có Demo, chọn ngẫu nhiên với seed cố định, cả 60 track trống và cả 111 track giai điệu đều có ít nhất 90% thời điểm bắt đầu nốt xuất hiện trong file Demo.

- **Quyết định: ADMIT** với đầy đủ nhãn maj/min, ở mức ứng viên, sau lần chạy sửa lỗi bên dưới.
- Các receipt cũ không đổi, gồm [content.json](../../reports/aux-audit/aam/content.json) và [checks.json](../../reports/aux-audit-v1.2.1/aam/checks.json) của v1.2.1 (chép lại mask của A4).
- Protocol v1.2 đã khóa có nhắc 82,3% khi giải thích ngưỡng 80% của P1. Bản khóa được giữ nguyên.
- Cũng trong `content.json`, tỷ lệ nốt bị giấu 0,0 ở mục `diagnostic_any_overlap_not_gating` là số ghi cứng trong code, không phải số đo. Receipt v1.2.2 ghi null, "not measured" (không đo).

### Lần chạy sửa lỗi: `aux-audit-v1.2.2`

LOCKED by PhatLavar ngày 23/12/2026 ([phụ lục C, tiếng Anh](AUX_AUDIT_V1_2.md#appendix-c-locked-note-v122)). Lần chạy này cho code làm đúng luật v1 đã khóa bằng cách bỏ qua file Demo. Không đổi luật hay ngưỡng nào. Đây là sửa lỗi, không phải phép thử "mù": số của verifier đã được biết trước khi chạy, và bản khóa có ghi rõ điều đó.

| Mục | Ghi nhận |
|---|---|
| Code | Commit `3194040` = tag `exp/aux-audit-v1.2.2`; [aam_content.py](../../src/acr/experiments/auxaudit/aam_content.py), [config](../../configs/auxaudit/aux-audit-v1.2.2.json), [test](../../tests/test_aux_audit_v122.py) |
| Kết quả | Commit `494e6a7`; [content.json](../../reports/aux-audit-v1.2.2/aam/content.json), [checks.json](../../reports/aux-audit-v1.2.2/aam/checks.json) |
| Test | Toàn bộ 334 test OK (phiên chính) |
| File Demo bị bỏ qua | 2.003 file, ở 2.003 bài; không có tên track nào khác nằm ngoài danh sách |
| Nhãn khớp với MIDI (≥ 80%) | **81,60%**, pass |
| Nốt thêm bị giấu (mask nếu ≥ 5%) | **0,10%**, không mask |
| Khi tính cả giai điệu (chỉ báo cáo) | khớp 82,02%, nốt bị giấu 3,86% |

Result-verifier tính lại A4 trên cả 3.000 bài bằng code riêng. Số giây của mọi nhóm khớp receipt đến 0,001 giây. A0–A3 và A5–A8 được lấy từ receipt cũ.

### Phần thời gian có nhãn không khớp (chỉ báo cáo)

18,40% thời gian có nhãn của AAM không khớp với các track đệm hợp âm và bass. "Vang" ở đây nghĩa là vang ít nhất một nửa segment. Theo result-verifier:

- **Thiếu nốt bậc 3 ở 17,32% thời gian có nhãn.** Đây là nốt phân biệt maj với min. Ở 8,67% thời gian, nốt này không hề vang; ở 8,65%, nó có vang nhưng chưa tới một nửa segment.
- **Không segment nào (0) có nốt bậc 3 ngược lại, tức là trái với nhãn.**
- **maj và min như nhau:** 18,49% và 18,29% không khớp.
- **Phần không khớp dồn vào một số bài:** 403 bài có ít nhất 50% thời gian không khớp. Chúng chiếm 49% phần không khớp và 13% tổng thời gian có nhãn.

Ở những chỗ này, nhãn không được các track đệm và bass xác nhận; điều đó không có nghĩa là nhãn sai.

### CHƯA kiểm chứng ở v1.2.2

- Ảnh hưởng đến việc train.
- Audio của 2.980 bài không tải bản mix (chỉ có MIDI).
- A0–A3 và A6–A8 chỉ được đọc từ receipt, không chạy lại.
- Bộ đọc MIDI chưa được đối chiếu với thư viện bên ngoài.
- Việc không có lần chạy nào trước đó mà không được ghi lại.
- Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo.

## 5. jazznet: hai mask và một luật chia nhóm

`checks.json` chỉ ghi mask thứ nhất. Cả hai đều áp dụng:

1. **Khoảng nốt.** Chỉ dùng segment có mọi nốt trong MIDI 21–116; mọi mục trong `range_excluded.csv` thành X.
2. **Khoảng lặng, theo luật A5 của v1.** Phần trước khi tiếng đàn bắt đầu và phần nhỏ hơn −40 dB thành X. Phần này khoảng 3,15 giờ trong 11,31 giờ, đo trước khi bỏ theo khoảng nốt ([timing.json](../../reports/aux-audit-v1.1/jazznet/timing.json)). Chưa tính số giờ còn lại sau cả hai mask.

**Khi chia train/dev phải gom nhóm theo hash của audio.** Cả 1.602 nhóm clip giống từng byte đều trải trên nhiều hơn một khóa nhóm, nên khóa của A6 (loại, mode, thể đảo) không giữ được các audio giống nhau ở cùng một phía.

## 6. Ghi chú cho protocol train sau này (chưa quyết định gì, chưa train gì)

- **Nốt cao.** NNLS chỉ thấy khoảng MIDI 21–104, nên nốt trên khoảng 104 không cho teacher F tín hiệu nào. Giới hạn khi train nên khoảng 104 hoặc thấp hơn, tức là thấp hơn mức 116 của phép kiểm tra này. Khoảng của NNLS do phiên chính cung cấp, chưa được đối chiếu với receipt nào.
- **Một công thức NNLS cho mọi nguồn.** F hiện tại dùng rollon 1; A7 dùng rollon 0.
- **Clip chỉ có một hợp âm** có thể khiến F học rằng hợp âm không bao giờ đổi. Có hai hướng ứng viên, mỗi hướng so với một F đối chứng trên cùng bộ dev thật:
  - (a) trộn clip vào batch bài hát với tỷ lệ nhỏ, cố định, chỉ tính loss ở phần có tiếng;
  - (b) train trước trên clip, rồi train tiếp (fine-tune) trên bài hát.
- **Phần nhãn AAM không được xác nhận (lựa chọn còn mở, chưa quyết định):** có nên bỏ ra, hoặc giảm trọng số, những đoạn đó hay 403 bài nêu ở [mục 4](#phần-thời-gian-có-nhãn-không-khớp-chỉ-báo-cáo).

**Hướng đi PhatLavar xác nhận ngày 23/12/2026:** teacher F giữ chroma NNLS24 và kiến trúc đã thống nhất. Việc cần làm bây giờ là có đủ dataset dễ tiếp cận. Student để sau.

Các dataset ứng viên mới nằm trong [kế hoạch dữ liệu phụ cho F](F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-dataset-mới--23-december-2026).

## 7. Hành động tiếp theo

PhatLavar xem bản nháp protocol audit cho SECD strict và isolated-guitar-chords (đang được viết).

Chưa cho phép train.

## 8. Tóm tắt hai protocol đã khóa

Đây là bản tóm tắt. Nếu có chỗ khác nhau, bản nguyên văn trong [tài liệu tiếng Anh](AUX_AUDIT_V1_2.md#appendix-a-locked-protocol-v12) là bản đúng.

**v1.2** (sha256 `b2ce59ee…92df`)

- **Câu hỏi:** audio của AAM (tinyAAM) và jazznet có chứa các nốt mà nhãn nêu tên, rõ hơn khi nhãn bị dịch đi hay không?
- **Điều phải loại trừ:** phép kiểm tra pass chỉ vì nó không thể trượt. Vì vậy K1 và K2 phải bắt được lỗi cố ý đưa vào.
- **Cách đo:** cắt đúng đoạn có nhãn, bỏ 50 ms ở mỗi đầu và bỏ phần dưới −40 dB; đo độ mạnh của 12 nốt; so nhãn với các bản dịch của nó. Không chỉnh tham số nào theo dữ liệu.
- **Gate và control:** P1–P3 và K1–K3 như trong bảng ở mục 3.
- **Kết quả có thể có:** pass; fail (REJECT); hoặc inconclusive (không nhận, cũng không loại).
- **Quyết định:** PhatLavar chấp nhận D1–D8 như đề xuất, thêm điều kiện không phải nghe hay kiểm tra bằng tay. Phép kiểm tra này là A8 mặc định cho các dataset sau, nhưng mỗi dataset vẫn cần khóa riêng.

**v1.2.1** (sha256 `5b495405…9601`)

- **R1:** segment có nốt trên MIDI 116 thành X.
- **R2:** file MIDI có số trên 127 thì cả clip thành X.
- **R3:** một bản sao giống từng byte bị bỏ thì mọi bản sao đều bị bỏ.
- **R4:** phần bị bỏ là vĩnh viễn, kể cả khi train sau này.
- **R5:** K1 chỉ lấy file có nốt trong MIDI 26–110.
- **R6:** file bị nghi sai thì bản sao của nó cũng phải được liệt kê.
- **Kết quả:** nếu jazznet pass thì là ADMIT-WITH-MASK, và phải báo cáo tỷ lệ khi coi mọi phần bị bỏ đều thua.
- **Quyết định:** PhatLavar chấp nhận E1–E6 như đề xuất. Mọi ngưỡng của v1.2 giữ nguyên.
