# AUX-AUDIT-v2.2: audit lại SECD strict (`aux-audit-v2.2`)

[English](AUX_AUDIT_V2_2.md)

**Trạng thái (24/12/2026): SECD strict là ADMIT-WITH-MASK, đã được result-verifier kiểm tra.** Đây chỉ là ứng viên, chỉ dùng ở phía train, không bao giờ dùng để chấm điểm F. Chưa train gì, và tài liệu này không cho phép train.

> **Phát hiện mà không gate nào bắt được: một số nốt gốc vang sai cao độ.** Ít nhất 18 nốt đã thu vang lệch 55–240 cent so với cao độ ghi trong tên (100 cent bằng khoảng cách giữa hai nốt liền nhau trên đàn piano). Chúng có mặt trong 510 trên 10.727 clip được giữ (4,8%).
>
> | P1, nhãn thắng mọi bản dịch | Clip có nốt như vậy | Mọi clip còn lại |
> |---|---|---|
> | Clip phần chọn (development) | 52,13% | 96,39% |
> | Clip phần xác nhận (confirmation) | 66,67% | 98,54% |
>
> Result-verifier tìm ra điều này bằng một phép thử tự đặt thêm, chọn sau khi đã thấy các clip thua. Có hai nốt nằm ở mức ranh giới, và chưa rõ nguyên nhân. Quyết định đã khóa không đổi. **Các clip này vẫn còn trong danh sách:** PhatLavar đã đồng ý loại chúng bằng một luật đo, nhưng luật đó không qua được bước thử, nên chưa bỏ clip nào ([mục 7](#7-bước-tiếp-nối-aux-audit-v23-chưa-kết-luận-được)).

[AUX-AUDIT-v2](AUX_AUDIT_V2-VIE.md) vẫn được giữ trong hồ sơ, với kết quả CHƯA KẾT LUẬN ĐƯỢC cho SECD. v2.2 thay thế nó làm trạng thái hiện tại của SECD. isolated-guitar-chords không bị ảnh hưởng.

| Mục | Đường dẫn |
|---|---|
| Config | [aux-audit-v2.2.json](../../configs/auxaudit/aux-audit-v2.2.json) |
| Code | [note_tuning.py](../../src/acr/data/auxaudit/note_tuning.py), [string_mix.py](../../src/acr/data/auxaudit/string_mix.py), [v22_validation.py](../../src/acr/experiments/auxaudit/v22_validation.py), [v22_secd.py](../../src/acr/experiments/auxaudit/v22_secd.py), [v22_decide.py](../../src/acr/experiments/auxaudit/v22_decide.py) |
| Test | [test_aux_audit_v22.py](../../tests/test_aux_audit_v22.py): 28 pass; toàn bộ 400 test, 0 lỗi |
| Receipt | [reports/aux-audit-v2.2/](../../reports/aux-audit-v2.2) |
| Commit | `709b975` (code, tag `exp/aux-audit-v2.2`), `4427855` (kiểm tra công cụ đo và chọn giới hạn thời gian), `8521fd7` (xác nhận và quyết định) |

## 1. Vì sao chạy lại

Ở v2, SECD đạt mọi gate, nhưng control K4 trượt: công cụ đo độ lệch dây chỉ đo đúng 174 trên 200 clip thử (87,0%, cần 90%). Vì vậy kết quả là CHƯA KẾT LUẬN ĐƯỢC.

**v2.2 không phải phép thử "mù".** Mọi điểm số v2 của SECD đã được biết, và cả hai thay đổi bên dưới được thiết kế vì các điểm số đó. Protocol LOCKED by PhatLavar ngày 24/12/2026 (nguyên văn ở [phụ lục A, tiếng Anh](AUX_AUDIT_V2_2.md#appendix-a-locked-protocol-v22)). Luật, gate và ngưỡng nào protocol không nhắc tới thì giữ như v2.

## 2. Những gì thay đổi

**Công cụ đo độ lệch dây.** Công cụ mới dùng danh sách nốt có sẵn của từng clip. Nó tìm các âm phụ (họa âm) của những nốt đó, bỏ âm phụ mà hai nốt cùng có, rồi lấy giá trị giữa (trung vị) của các nốt. Clip nào không đo được thì bị bỏ và còn bị tính là thua.

Công cụ được thử trước khi chạy SECD (cần ít nhất 95% số clip sai không quá 10 cent):

| Phép thử | Kết quả | Không đo được (≤ 2%) |
|---|---|---|
| V1, 200 clip piano của jazznet, làm lệch một khoảng biết trước | 200/200 | 0 |
| V2, 200 bản trộn đàn dây nhân tạo có độ lệch biết trước | 199/200 | 0 |

**Giới hạn thời gian.** Chỉ một số giây đầu, tính từ lúc máy phát hiện tiếng đàn, được giữ nhãn; phần còn lại là X (bỏ qua). Luật này giống nhau cho mọi clip và không hề nhìn vào nhãn.

Cách khác là chỉ giữ những lúc mọi nốt trong danh sách đều vang to. Cách này bị loại vì nó dùng nhãn để chọn đoạn, rồi phép kiểm tra lại chấm các đoạn đó bằng chính nhãn ấy.

**Phần chọn và phần xác nhận.** Giới hạn được chọn trên các clip chơi hơi nhẹ (mezzo-piano) với cách kéo vĩ thường, rồi thử trên mọi nhóm còn lại. Hai phần không dùng chung nốt gốc nào.

| Giới hạn, trên phần chọn | Nửa yếu hơn của P4 |
|---|---|
| Không giới hạn | 77,61% |
| 1,00 giây | 79,22% |
| 0,75 giây | 83,10% |
| **0,50 giây (được dùng)** | 85,63% |

Luật là lấy giới hạn dài nhất có nửa yếu hơn đạt 90%. Không mức nào đạt, nên dùng mức dự phòng đã chốt từ trước là 0,50 giây.

## 3. Kết quả

Gate được quyết định trên phần xác nhận. Phần chọn chỉ được nhận cùng vì nó cũng đạt 80%.

| Bước | Yêu cầu | Phần xác nhận | Phần chọn |
|---|---|---|---|
| P1, nhãn thắng mọi bản dịch | ≥ 80% | 8.856/9.062 = **97,73%** | 1.481/1.677 = 88,31% |
| P4, nửa đầu | ≥ 80% | 8.709 = 96,10% | 1.458 = 86,94% |
| P4, nửa sau | ≥ 80% | 8.521 = 94,03% | 1.436 = 85,63% |
| P3, số nhóm bị nghi sai | 0 | 0/36 | – |

A5: còn 10.727 clip và 1,442 giờ sau mọi mask (cần ít nhất 0,5 giờ). A0–A4, A6 và A7 lấy lại từ v2, sau khi tính lại hash của audio.

| Control, trên phần xác nhận | Hợp lệ khi | Kết quả |
|---|---|---|
| K1, dịch cao độ audio một khoảng biết trước | ≥ 90% cho thấy đúng khoảng dịch | 200/200 |
| K2, tráo nhãn sai | P1 và cả hai nửa của P4 phải trượt | thắng 7,90%, 7,56%, 7,95%; hợp lệ |
| K3, GuitarSet train | lấy lại từ v2 | hợp lệ |
| K4, làm lệch dây một khoảng biết trước (clip mới) | ≥ 90% đo đúng | **200/200, hợp lệ** |

Công cụ mới bỏ 25 clip: 13 vì lệch dây và 12 vì không đo được. Trong 224 clip mà v2 bỏ vì lệch dây, nay có 221 clip được giữ lại.

## 4. Quyết định

**SECD strict: ADMIT-WITH-MASK**, chỉ là ứng viên, chỉ ở phía train, gồm cả phần chọn. Mask là các luật của v2 cộng giới hạn 0,50 giây và công cụ đo mới: chỉ dùng clip có cột rule trống trong [clips.csv](../../reports/aux-audit-v2.2/clips.csv), và chỉ những phần được giữ của chúng. Result-verifier đã ra lại đúng các receipt và không tìm thấy lỗi code.

## 5. Ghi chú cho việc train sau này

- Giữ được 1,442 giờ, nhưng chỉ 0,335 giờ có cửa sổ NNLS nằm trọn trong khoảng có nhãn.
- Ở khoảng 37% clip phần xác nhận, có ít nhất một nốt đã nhỏ đi hơn 20 dB ở cuối phần được giữ.
- S5 lấy giá trị giữa của các nốt, nên che mất trường hợp chỉ một nốt bị sai. A4 chỉ so tên nốt.

## 6. Giới hạn

- Phần xác nhận không phải bằng chứng hoàn toàn mới: điểm v2 của nó đã được biết.
- Hai phần vẫn có chung người chơi, nhạc cụ và cách tạo clip.
- V1 chỉ là một tiếng piano tổng hợp, còn V2 dùng đàn dây lý tưởng hóa.
- Các gate không nói gì về phần bị cắt bỏ của mỗi clip.

### CHƯA kiểm chứng

- Nốt gốc (root) của các hợp âm có cùng bộ nốt.
- Cao độ của các nốt đã thu xuất hiện trong ít hơn 3 clip.
- Việc không có lần chạy nào không được ghi lại. Thứ tự thử công cụ trước rồi mới chọn giới hạn chỉ dựa vào giờ ghi trong receipt, vì cả hai nằm trong cùng một commit.
- Verifier chấm lại 1.098 clip phần xác nhận, không phải tất cả. Phần chọn được chấm lại toàn bộ.
- Các [giới hạn về A7 của v2](AUX_AUDIT_V2-VIE.md#chưa-kiểm-chứng) cũng áp dụng ở đây.
- Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo.

## 7. Bước tiếp nối: AUX-AUDIT-v2.3 (CHƯA KẾT LUẬN ĐƯỢC)

**Đã kiểm chứng ngày 24/12/2026. Bước thử trên âm thanh nhân tạo không đạt, nên audio SECD không được đo và không clip nào bị bỏ.**

**Mục đích.** Đo cả 1.119 nốt gốc bằng một luật chốt từ trước, rồi bỏ các clip có nốt sai rõ ràng. PhatLavar đồng ý ngày 24/12/2026 và bản protocol đã LOCKED (nguyên văn ở [phụ lục B, tiếng Anh](AUX_AUDIT_V2_2.md#appendix-b-locked-protocol-v23)); PhatLavar chưa xem lại từng con số trong đó.

**Luật, nói ngắn gọn.** So độ lớn của mỗi nốt ở đúng cao độ ghi trong tên với độ lớn ở các cao độ khác, trên nhiều clip. Một nốt bị coi là sai nếu cao độ mạnh nhất lệch từ 70 cent trở lên và to hơn ít nhất 3 dB. Các clip có nốt đó bị bỏ; clip của nốt có ít hơn 5 clip dùng được cũng bị bỏ. Luật không hề nhìn vào kết quả P1. Trước hết, luật phải qua bước thử trên hai bản SECD nhân tạo, nơi đã biết sẵn đáp án:

| Giới hạn | Cho phép | Kết quả | |
|---|---|---|---|
| Bỏ sót nốt sai | tối đa 6 trên 120 | 2 | đạt |
| Báo nhầm nốt đúng thành sai | tối đa 0,5% (10 nốt) | 24 trên 2.094 = **1,15%** | **không đạt** |
| Clip bị mất chỉ vì các nốt đúng | tối đa 5% ở mỗi bản | 2,98% và 4,01% | đạt |

Theo luật đã khóa, chỉ cần một giới hạn không đạt thì không áp dụng gì, và không được chỉnh lại các con số.

**Lỗi code (result-verifier tìm ra).** Bản khóa yêu cầu chặn các cao độ cách họa âm của nốt khác trong vòng 90 cent, kể cả đúng 90. Trong hàm `open_offsets` ([source_pitch.py](../../src/acr/data/auxaudit/source_pitch.py)), sai số làm tròn khiến nhiều trường hợp đúng 90 cent không bị chặn. Nếu tính chính xác thì có 17 lần báo nhầm, 2 nốt bị bỏ sót, và mất 2,45% và 3,11% clip. 17 vẫn nhiều hơn mức 10 cho phép, nên quyết định không đổi. **Code chưa được sửa; phải sửa trước khi dùng lại.**

**Nguyên nhân báo nhầm (chỉ là chẩn đoán của verifier).** Nốt cần đo thì nhỏ, còn âm của các nốt khác tràn ra ngay ngoài vùng bị chặn. 19 trên 24 trường hợp nằm cách vùng bị chặn không quá 5 cent, và 19 trên 24 đến từ nốt có độ lớn trung bình dưới −20 dB. Khi cho nốt đó to lên, cả 24 trường hợp đều thành đúng. Ở khoảng một nửa số trường hợp, các nốt đi cùng vốn cũng bị dời cao độ góp thêm vào lỗi.

**Trạng thái.** SECD vẫn là ADMIT-WITH-MASK theo v2.2, ở mức ứng viên. Các nốt sai cao độ, trong ít nhất 510 trên 10.727 clip, vẫn còn trong danh sách. Đây là lỗi nhãn đã biết, cần lưu ý nếu sau này train.

**CHƯA kiểm chứng:** luật này hoạt động ra sao trên audio SECD thật (không được phép đo sau khi bước thử không đạt); các bản nhân tạo ngẫu nhiên khác; việc không có lần chạy nào không được ghi lại. Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo.

Commit: `e0a0750` (code, tag `exp/aux-audit-v2.3`), `9ef65e1` (receipt của bước thử), `1346d92` (quyết định). [Config](../../configs/auxaudit/aux-audit-v2.3.json), [receipt](../../reports/aux-audit-v2.3), [test](../../tests/test_aux_audit_v23.py) (37 pass; toàn bộ 437 test, 0 lỗi).

## 8. Bước tiếp theo

**Còn mở:** PhatLavar quyết định có tạm gác SECD và bắt đầu làm protocol train cho F với AAM, jazznet và isolated-guitar-chords hay không. Đây là đề xuất của phiên chính, chưa được duyệt.

Chưa cho phép train hay tải gì.

**Cập nhật 25/12/2026:** PhatLavar đã quyết định ngày 24/12/2026. SECD tạm gác, và giai đoạn 1 của [F-AUX-v1](../teachers/F_AUX_V1-VIE.md) đã khóa, chỉ dùng jazznet và isolated-guitar-chords.
