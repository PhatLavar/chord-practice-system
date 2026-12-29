# AUX-AUDIT-v3: kiểm tra RWC-Pop (`aux-audit-v3`)

[English](AUX_AUDIT_V3.md)

**Trạng thái (28/12/2026): đã chạy và đã được result-verifier kiểm tra. RWC-Pop được nhận (ADMIT), nhưng chỉ là ứng viên.** Chưa train gì, và tài liệu này không cho phép train.

## Tóm tắt

RWC-Pop là bộ 100 bài pop đầy đủ, có ghi sẵn hợp âm. F hay ghi thiếu hợp âm bốn nốt: nó chỉ ghi ba nốt đầu và bỏ nốt thứ tư. Bộ này có nhiều hợp âm bốn nốt, gồm ba loại:

- `7`: hợp âm bảy;
- `min7`: hợp âm thứ có thêm nốt bảy;
- `maj7`: hợp âm trưởng có thêm nốt bảy.

Máy tự kiểm tra ba câu hỏi, không ai phải nghe:

- **Nhãn có khớp giờ với nhạc không?** Có, ở 94 trên 99 bài đo được.
- **Nhãn có đúng với nốt đang vang không?** Có: ở 82,56% số đoạn, hợp âm ghi trong nhãn khớp âm thanh nhất (cần 80%).
- **Nốt thứ tư có thật không?** Có, theo các mức đã chốt từ trước. Riêng `min7` và `maj7` chỉ có một nguồn chứng minh, là file MIDI, tức file ghi lại từng nốt của bài.

**Còn lại 94 bài, 6,103 giờ có nhãn, trong đó 1,780 giờ là hợp âm bốn nốt.** Chưa biết các bài này có giúp F tốt hơn không. Muốn biết thì phải có một thí nghiệm train riêng.

| Mục | Đường dẫn |
|---|---|
| Config | [aux-audit-v3.json](../../configs/auxaudit/aux-audit-v3.json) |
| Code | [v3_meters.py](../../src/acr/experiments/auxaudit/v3_meters.py), [v3_audit.py](../../src/acr/experiments/auxaudit/v3_audit.py), [v3_decide.py](../../src/acr/experiments/auxaudit/v3_decide.py); [meters.py](../../src/acr/data/auxaudit/meters.py), [rwc.py](../../src/acr/data/auxaudit/rwc.py) |
| Test | [test_aux_audit_v3.py](../../tests/test_aux_audit_v3.py), [test_aux_audit_v3_run.py](../../tests/test_aux_audit_v3_run.py); toàn bộ test tại `614f5a3`: 50 file, 665 test, 0 lỗi |
| Receipt | [reports/aux-audit-v3/](../../reports/aux-audit-v3), quyết định nằm trong [g-decision.json](../../reports/aux-audit-v3/g-decision.json) |
| Commit | `614f5a3` (code, phần A và B, tag `exp/aux-audit-v3`), `4cb28b6` (phần C đến G và quyết định) |

## 1. Câu hỏi

Nhãn hợp âm của RWC-Pop có khớp với bản audio năm 2026 về thời gian và cao độ không? Nốt thứ tư có nghe được trong dữ liệu mà F nhận vào không? Nếu có thì mới đưa bộ này vào một protocol train sau này.

## 2. Luật

LOCKED by PhatLavar ngày 28/12/2026, cả bảy quyết định đều theo đề xuất ([nguyên văn, tiếng Anh](AUX_AUDIT_V3.md#appendix-a-locked-protocol-v3)). Nói ngắn gọn:

- **Nhãn:** giữ 14 loại hợp âm của F và N (không có hợp âm), bỏ ghi chú về nốt trầm. Nhãn khác thì thành X, tức bỏ qua, giống cách làm với Billboard.
- **Thử công cụ đo trước.** Mỗi công cụ phải đo đúng trên các bài dự án đã tin dùng, và phải bắt được lỗi do ta cố tình tạo ra, rồi mới được đo RWC.
- **Thời gian:** một bài được giữ nếu nhãn lệch không quá 0,10 giây so với độ lệch chung của cả bộ, và đầu bài với cuối bài lệch nhau không quá 0,15 giây. Bài nào lệch đều một khoảng thì được dời nhãn, nếu sau đó cả hai công cụ đều thấy khớp.
- **Cao độ:** dùng nguyên luật của [v1.2.1](AUX_AUDIT_V1_2-VIE.md).
- **Nốt thứ tư:** mỗi loại hợp âm bốn nốt chỉ được giữ khi ít nhất một trong hai công cụ cho đạt và không công cụ nào cho trượt. Một công cụ đo âm thanh, công cụ kia đọc file MIDI.
- **Mức tối thiểu:** 50 bài, 3,5 giờ có nhãn, 0,9 giờ hợp âm bốn nốt.

**Những gì đã biết từ trước.** Trước khi khóa, hai công cụ đo âm thanh đã được thử trên 122 bài Billboard dùng để train. Lần thử đó làm thay đổi vài giới hạn, kể cả mức tối thiểu; mục 10 của bản khóa ghi rõ. Khi đặt các giới hạn, chưa ai biết gì về âm thanh của RWC.

## 3. Kết quả

### File và nhãn (phần A và C)

- **Tải về:** 310 file, 4.078.785.359 byte, mọi mã kiểm tra đều khớp. Audio gồm 100 file WAV, 44,1 kHz, stereo, 16-bit, dài 6,727 giờ. MIDI gồm 102 file, 6.150.503 byte.
- **Nhãn:** 13.467 đoạn; 6,413 giờ có nhãn nằm trong audio, trong đó 1,891 giờ là hợp âm bốn nốt. Có 0,314 giờ mang nhãn mà F không có lớp để học, nên bị bỏ qua.
- **Trùng bài:** không bài nào trùng tên với 883 tên bài của Billboard.
- **Audio:** 99 bài đạt. P061 chưa kết luận được: 2,81% số thời điểm có hợp âm của bài này không có dữ liệu âm thanh cho F (cho phép 2%).

### Công cụ đo có dùng được không? (phần B, trên 245 bài Billboard chưa dùng khi thử)

| Công cụ | Kết quả | Cần | Dùng được? |
|---|---|---|---|
| Đo giờ, lệch không quá 0,10 giây | 82,9% số bài | 80% | có |
| Đo giờ, cả hai điều kiện | 75,5% | 70% | có |
| Đo giờ, bắt lỗi cố tình tạo ra | bắt được 96,7%; 98,0%; 100% và 100% | 90% mỗi loại | có |
| Đo theo phách, nhãn đúng và nhãn bị dời | 90,4% và 90,4% | 90% mỗi loại | có |
| Nghe nốt thứ tư của `7` | nhạc pop 0,786; bài có sẵn đáp án 0,918 | 0,60; 0,90 | có |
| Nghe nốt thứ tư của `min7` | nhạc pop 0,650; bài có sẵn đáp án **0,817** | 0,60; 0,90 | **không** |
| Nghe nốt thứ tư của `maj7` | nhạc pop 0,792; bài có sẵn đáp án **0,822** | 0,60; 0,90 | **không** |

"Bài có sẵn đáp án" là các hợp âm piano của jazznet, nơi ta biết chắc từng nốt. Mức 0,50 là đoán mò, 1,00 là luôn đúng. Công cụ nào không dùng được thì kết quả của nó không được tính, dù tốt hay xấu.

### Thời gian (phần D)

Độ lệch chung của RWC là −0,063 giây, nằm trong khoảng cho phép. Trong 99 bài, 94 bài khớp sẵn, một bài được dời nhãn và bốn bài chưa kết luận được. P033 và P036 đạt khi đo bằng âm thanh nhưng lệch phách; công cụ đo phách không có quyền quyết định.

### Cao độ (phần E, 95 bài)

| Phép kiểm tra | Kết quả | Yêu cầu |
|---|---|---|
| P1, số đoạn mà nhãn khớp nhất | 9.958 trên 12.061 = **82,56%** | ít nhất 80% |
| P2, số bài khớp hơn khi dời nhãn sang cao độ khác | 1 (P031, bị loại) | nhiều nhất 5 |
| K1, cố tình đổi cao độ của bài | 20 trên 20 bài được phát hiện | ít nhất 18 |
| K2, cố tình dùng nhãn sai | 7,5%, trượt P1 đúng như mong đợi | phải trượt |
| K3, các bài train của GuitarSet | 96,9%, không bài nào bị nghi sai | phải đạt |

Khi đo trên đúng loại dữ liệu F nhận vào, nhãn RWC khớp nhất ở 91,2% số đoạn. Với các bài Billboard mà F đang học, con số này là 85,0%.

### Nốt thứ tư (phần F)

| Loại | Trong MIDI, nốt thứ tư có vang | Cần | Công cụ đo âm thanh | Giữ? |
|---|---|---|---|---|
| `min7` | 82,7% thời gian | 70% | 0,875, không được tính | có |
| `7` | 79,0% | 70% | 0,846, đạt | có |
| `maj7` | 78,5% | 70% | 0,880, không được tính | có |

### Các bài bị bỏ hoặc được dời nhãn

| Bài | Kết quả | Lý do |
|---|---|---|
| P031 | bị loại | nhãn khớp hơn khi dời sang cao độ khác |
| P030 | chưa kết luận được | lệch −0,309 giây; đầu và cuối bài lệch nhau 0,202 giây |
| P093 | chưa kết luận được | lệch 0,125 giây so với độ lệch chung; dời thử thì hợp âm lại cách phách 0,141 giây |
| P041, P062 | chưa kết luận được | quá ít lần đổi hợp âm để đo |
| P061 | chưa kết luận được | thiếu dữ liệu âm thanh, như trên |
| P096 | **giữ, dời nhãn** +0,117 giây | đúng luật, nhưng đáng ngờ ([mục 5](#5-kết-quả-chắc-đến-đâu)) |

### Số giờ được giữ

| Loại | Giờ |
|---|---|
| Hợp âm trưởng `maj` | 2,848 |
| Hợp âm thứ `min` | 0,938 |
| Hợp âm bốn nốt | `min7` 0,863; `7` 0,462; `maj7` 0,454 |
| Không có hợp âm, N | 0,116 |
| Các loại hiếm | `maj6` 0,158; `sus4` 0,094; `dim` 0,055; `sus2` 0,036; `aug` 0,028; `hdim7` 0,026; `min6` 0,020; `dim7` 0,005; `minmaj7` 0 |

## 4. Quyết định

**ADMIT, chỉ là ứng viên.** Còn 94 bài, 6,103 giờ có nhãn và 1,780 giờ hợp âm bốn nốt, trong khi mức tối thiểu là 50 bài, 3,5 giờ và 0,9 giờ. Không loại hợp âm nào bị che nhãn. Result-verifier tự tính bằng code riêng và ra cùng kết luận, trước khi mở receipt.

## 5. Kết quả chắc đến đâu

- **`min7` và `maj7` chỉ dựa vào MIDI.** Nếu bỏ hai loại này thì chỉ còn 0,462 giờ hợp âm bốn nốt, dưới mức 0,9 giờ, và kết luận sẽ không phải là ADMIT.
- **Phần cao độ chỉ đạt sát mức.** Khi chọn lại ngẫu nhiên các bài nhiều lần, P1 thường nằm trong khoảng 79,8 đến 85,1%, và 3,6% số lần rơi xuống dưới 80%.
- **Con số MIDI của `maj7` cũng chưa chắc.** Khoảng của nó là 69,1 đến 86,3%, tức có thể xuống ngay dưới mức 70%.
- **Công cụ đo phách đạt vừa đủ,** 94 trên 104 bản thu. Mười bản còn lại không có lần đổi hợp âm nào để đo.
- **Việc dời nhãn P096 đáng ngờ.** MIDI khớp hơn với nhãn chưa dời. Khoảng cách tới phách cũng tăng từ 0,046 lên 0,084 giây, dù vẫn trong giới hạn. Nếu bỏ bài này thì còn 93 bài và 6,027 giờ, kết luận không đổi.

Hai khoảng ở trên và con số 3,6% không có trong receipt nào.

## 6. Protocol train sau này cần biết gì

- **Chỉ dùng 94 bài.** P030, P031, P041, P061, P062 và P093 bị bỏ.
- **Phải chốt trước cách xử lý P096:** dời nhãn, để nguyên hay bỏ bài.
- **Có chỗ nhãn chỉ ghi hợp âm ba nốt nhưng nốt bảy vẫn vang.** Khi nhãn chỉ ghi hợp âm thứ `min`, MIDI cho thấy nốt bảy vẫn vang ở 33% thời gian. Với hợp âm trưởng `maj`, mỗi loại nốt bảy vang khoảng 8% thời gian.
- **Hợp âm `maj6`:** trong MIDI, nốt thứ tư của nó chỉ vang ở 56,3% thời gian (chỉ báo cáo, không có giới hạn).
- **Số lượng:** 1,780 giờ hợp âm bốn nốt, so với khoảng 4,5 giờ trong các bài Billboard mà F đang học.
- **Licence CC BY-NC 4.0 (cấm dùng thương mại):** mọi model học từ RWC-Pop, và mọi student học từ model đó, đều phải ghi rõ là phi thương mại. Đây là luật của dự án, không phải tư vấn pháp lý. Audio và đặc trưng tính từ audio được giữ riêng, không đưa lên Git.

## 7. Giới hạn

- Chỉ có 100 bài từ cùng một nơi sản xuất, trong đó 80 bài tiếng Nhật.
- Cách kiểm tra này không phân biệt được hợp âm trưởng với hợp âm thứ trên cùng nốt gốc, không kiểm tra nốt trầm, và không tìm ra từng nhãn sai lẻ tẻ trong bài.
- Khi hai hợp âm có cùng các nốt, như `min7` và `maj6`, máy không biết nốt nào là nốt gốc.
- Bài bị bỏ vì thời gian chưa chắc đã sai. Dự kiến khoảng một trong năm bài tốt sẽ bị bỏ nhầm.

### CHƯA kiểm chứng

- Việc train với bộ này có giúp F hay không.
- Nhãn hợp âm và MIDI có được làm độc lập với nhau không. Nếu không, bằng chứng từ MIDI một phần chỉ là tự xác nhận chính nó.
- Số đo cao độ ngoài 5 file đã đo lại, đặc trưng NNLS24 ngoài 4 bài, và audio của phép thử K3.
- Việc phần B chỉ chạy đúng một lần trên 245 bài.
- Không có `result-verification.json`; ghi chép của verifier nằm trong handoff.

## 8. Ghi lại cho đầy đủ

- **Bước kiểm tra code đã chạy hai lần.** Lần đầu lệch với lần thử ở bốn con số. Có ba nguyên nhân: chia bài làm ba phần theo đồng hồ, một bài không có hợp âm dùng được, và dùng chung một dãy số ngẫu nhiên. Sau khi sửa `v3_meters.py`, lần hai khớp hết. Việc này xảy ra trước khi mở 245 bài. [Receipt](../../reports/aux-audit-v3/b-code-check.json) đã bị ghi đè nên không cho thấy lần đầu.
- Những chỗ bản khóa còn để ngỏ, và cách hiểu khi viết code, nằm trong config. Verifier thấy không cách hiểu nào làm đổi kết luận.
- [Receipt cài đặt](../../reports/aux-audit-v3/setup-verification.json) ghi là chưa chạy toàn bộ test. Toàn bộ test được chạy sau đó, tại `614f5a3`; lần chạy đó không có receipt.

## 9. Bước tiếp theo

**Cập nhật ngày 29/12/2026:** thí nghiệm train F với RWC-Pop, [F-RWC-v1](../teachers/F_RWC_V1-VIE.md), đã chạy và đã kiểm chứng: [RWC có ích](../teachers/F_RWC_V1-VIE.md#train-29122026-rwc-helps-chỉ-là-ứng-viên) trên đúng 110 bài cũ, chỉ là ứng viên. F + HMM hiện tại vẫn là teacher của dự án.
