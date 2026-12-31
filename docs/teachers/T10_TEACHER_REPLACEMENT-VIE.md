# T10: F mới có được thay teacher F + HMM hiện tại không?

[English](T10_TEACHER_REPLACEMENT.md)

**Trạng thái (01/01/2027): LOCKED by PhatLavar ngày 31/12/2026, tên `t10-teacher-replacement-v1`, kèm sửa đổi 1 ngày 01/01/2027 (giới hạn của `maj` trở lại 3,0). Code đã có. Chưa chạy gì trên ứng viên và chưa có kết quả.** Thí nghiệm này chờ kết luận đã kiểm chứng của F-POP-v1. Nguyên văn protocol ở [phụ lục, tiếng Anh](T10_TEACHER_REPLACEMENT.md#appendix-a-locked-protocol).

**Teacher đang dùng chưa thay đổi.** Vẫn là F + HMM hiện tại.

| Mục | Tình trạng |
|---|---|
| Config | [t10-teacher-replacement-v1.json](../../configs/teachers/t10-teacher-replacement-v1.json) |
| Code | `src/acr/experiments/t10/` |
| Test | `tests/test_t10_rules.py`, `tests/test_t10_run.py` |
| Notebook | không có; chạy bằng CPU trên máy của PhatLavar |
| Commit | `32fba7b`. **Bản này vẫn ghi giới hạn 5,0 cho `maj`;** config và test đã sửa sẽ có ở commit sau |
| Receipt | [setup-verification.json](../../reports/teachers/t10-teacher-replacement-v1/setup-verification.json), chỉ nói về code |

## 1. Tóm tắt

- **Câu hỏi:** F mới, đi kèm HMM được chỉnh riêng cho nó, có ghi hợp âm tốt hơn teacher đang dùng không, trên những bài chưa từng dùng để chọn điều gì về F?
- **Chỉ một ứng viên.** Kết luận đã kiểm chứng của [F-POP-v1](F_POP_V1-VIE.md) chỉ định ứng viên đó. Không ai được chọn bản đẹp hơn trong hai bản.
- **Hai vòng thi.** Vòng đầu trên 110 bài Billboard quen thuộc. Chỉ khi đạt mới mở 111 bài Billboard test, đúng một lần.
- **Ba kết luận có thể có:** REPLACE (thay), KEEP (giữ) hoặc INVALID (không tính). Sau REPLACE, PhatLavar vẫn là người quyết định cuối cùng.
- **Teacher tốt hơn chưa chứng minh student tốt hơn.** Điều đó cần một thí nghiệm riêng.

**Các từ dùng trong trang này.**

- **Teacher:** model "thầy", dùng để tự ghi hợp âm cho nhiều bài hát. **Student:** model nhỏ học theo teacher. **T** là teacher đang dùng.
- **HMM:** bước làm mượt. F đoán nhiều lần mỗi giây nên hay đổi hợp âm lung tung; HMM bỏ bớt những lần đổi đó. **λ** là "núm vặn" của HMM: càng lớn thì hợp âm đổi càng ít.
- **Dev:** 110 bài Billboard đã dùng nhiều lần để so các bản F.
- **Mất rõ ràng:** mức giảm trung bình vượt giới hạn, và cả khoảng tin cậy 95% đều nằm ở phía xấu.
- `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy) là **hợp âm bốn nốt**. N là "không có hợp âm".

Số có dấu * là ước tính, phép tính hoặc phỏng đoán làm trước khi khóa, **không có receipt**.

## 2. Hai hệ thống được so

| | T, đang dùng | Ứng viên |
|---|---|---|
| Model | F của B13 +Billboard, seed 20261119 | do F-POP-v1 chỉ định, xem bảng dưới |
| HMM | λ 3,0344 | cùng code, λ riêng |

| Kết luận đã kiểm chứng của F-POP-v1 | Ứng viên |
|---|---|
| ADOPT (nhận POP909-CL) | nhánh P, seed 20330110, lượt 8.000 |
| NOT ADOPTED (không nhận) | nhánh R của F-MIX-v1, seed 20320110, lượt 8.000, mã `00b4da46efa8…` |
| INVALID (không tính) | chưa có; thí nghiệm này phải chờ |

Model đại diện trước đây, L8 của F-LEN-v1 với seed 20280110, **đã được thay** và không còn là ứng viên.

**Những số đã biết trước khi khóa.** Protocol được viết khi đã thấy các số này, nên trên 110 bài quen, điểm chung và điểm hợp âm bốn nốt gần như đã rõ. Chưa có số nào cho ứng viên có HMM, hay cho ứng viên trên 111 bài.

| | T, dev (đếm kiểu T1) | T, 111 bài test (đếm kiểu T1) | Nhánh R chưa có HMM, dev, trung bình 6 seed (đếm kiểu thí nghiệm F) | Nhánh R, seed 20320110, dev (đếm kiểu thí nghiệm F) |
|---|---|---|---|---|
| Điểm chung (Tetrads) | 50,14 | 47,73 | 55,66 | 55,41 |
| Đúng chỗ đổi hợp âm (0,2 giây) / độ khớp các đoạn (Seg) | 52,12 / 78,52 | 51,29 / 76,97 | chưa đo | chưa đo |
| Nhận ra `maj` / `min` | 79,4 / 51,7 | 75,9 / 54,9 | 76,7 / 54,3 | 76,3 / 54,1 |
| Nhận ra `7` / `min7` | 2,0 / 0 | 1,5 / 0 | 30,3 / 34,6 | 28,0 / 36,3 |
| Nhận ra N | 53,4 | 58,4 | 58,1 | 59,7 |

Nguồn: [T1](T1_FROZEN_TEACHER_BASELINE-VIE.md) và [kết luận của F-MIX-v1](../../reports/teachers/f-mix-v1/verdict.json).

### Hai cách đếm khác nhau

**Ở các dòng "nhận ra" trong bảng trên, không được so T với R.** Hai loại cột đếm khác nhau:

- **Kiểu T1** bỏ qua nốt thấp nhất: đáp án là `C:maj/2` (đô trưởng với nốt rê ở dưới cùng) mà model trả lời `C:maj` thì vẫn tính đúng.
- **Kiểu thí nghiệm F** tính câu trả lời đó là sai.

Nếu cùng đếm theo kiểu thí nghiệm F, trên 110 bài:

| | T | Nhánh R, seed 20320110, chưa có HMM | Chênh lệch |
|---|---|---|---|
| `maj` | 78,4 | 76,3 | −2,1 |
| `min` | 51,1 | 54,1 | +3,0 |
| `7` | 2,0 | 28,0 | +26,0 |

**Trong thí nghiệm này, cả hai hệ thống đều được đếm theo kiểu T1,** cho mọi loại hợp âm. Chưa biết điểm `maj` của nhánh R theo kiểu đó. Hai số 78,4 và 51,1 của T lấy từ bản khóa, không có receipt.

## 3. Dữ liệu giữ kín: PhatLavar đã cho phép điều gì

**PhatLavar đã nói rõ là cho mở 111 bài Billboard test thêm MỘT lần,** chỉ để so hai teacher, và chỉ sau khi ứng viên đạt vòng 110 bài.

| Dữ liệu | Tình trạng |
|---|---|
| 111 bài Billboard test | được chấm thêm một lần, chỉ cho hai teacher |
| Billboard `train_hidden`, 146 bài | vẫn giữ kín |
| GuitarSet người chơi 04 | vẫn giữ kín |

- **Đây sẽ là lần chấm thứ ba trên các bài này,** sau [T1](T1_FROZEN_TEACHER_BASELINE-VIE.md) và [S2a](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026). Báo cáo phải nêu tên cả hai. Cách nói đúng là "không dùng để chọn điều gì về F", không phải "chưa từng thấy".
- **Cái giá:** student học từ teacher mới sau này không được công bố kết quả trên các bài này, vì chúng đã góp phần chọn teacher.

## 4. Chỉnh HMM

**λ của ứng viên là mức nhỏ nhất làm nó đổi hợp âm trên 110 bài nhiều bằng T** (93,52 lần mỗi bài), lệch không quá 1%. Bước này không xem đáp án.

- **Vì sao không dùng cách cũ?** Cách cũ dựa vào các bài F đã học. Ứng viên học lâu gấp bốn lần, nên trên các bài đã học, λ có thể ra quá nhỏ.
- **Nếu chưa có HMM mà ứng viên đã đổi hợp âm ít hơn T,** λ bằng 0 và thí nghiệm vẫn tiếp tục. Lệch kiểu khác thì là INVALID.
- Cách cũ vẫn được tính, nhưng chỉ để báo cáo và chỉ trên 110 bài. T giữ nguyên λ của mình.

## 5. Thứ tự các bước

1. **Kiểm tra file và chạy lại.** Mã phải khớp. Trên 110 bài, T phải cho lại đúng điểm cũ: 49,80 khi không có HMM và 50,14 khi có, lệch không quá 0,05. Ứng viên cũng phải cho lại đúng điểm đã ghi.
2. **Chỉnh λ** như mục 4.
3. **HMM còn có ích cho ứng viên không?** HMM được giữ nếu trên 110 bài, điểm chung giảm không quá 0,5, độ khớp các đoạn giảm không quá 1,0, và điểm đúng chỗ đổi hợp âm không giảm. Nếu không, ứng viên được chấm khi không có HMM.
4. **Vòng 110 bài:** phải đạt R1 đến R4 ở dưới, và không mất rõ ràng quá 1,0 điểm trên GuitarSet hay SWD khi không có HMM. **Chỉ cần một điều không đạt là KEEP, và 111 bài vẫn đóng.**
5. **Chốt lại.** Ghi mã của λ và cả hai model, rồi ghi sổ trước khi đọc file giữ kín đầu tiên.
6. **Chấm một lần trên 111 bài.** T phải cho lại 47,30 và 47,73, lệch không quá 0,05; nếu không thì là INVALID.
7. **Kiểm chứng độc lập,** rồi PhatLavar quyết định.

## 6. Luật quyết định

Lấy điểm của ứng viên trừ điểm của T. 110 bài dùng để qua vòng, 111 bài dùng để quyết định. Phải đạt cả bốn:

| Điều kiện | Yêu cầu |
|---|---|
| **R1, chính** | điểm chung hơn ít nhất **1,0**, khoảng tin cậy nằm hẳn trên 0 |
| **R2** | đúng hoàn toàn `7`, `min7`, `maj7`: hơn ít nhất **2,0**, khoảng tin cậy nằm hẳn trên 0. Điều này dễ, vì T gần như không nhận ra loại nào |
| **R3** | không mất rõ ràng quá 1,0 ở điểm đúng chỗ đổi hợp âm hoặc độ khớp các đoạn |
| **R4** | không mất rõ ràng quá các giới hạn dưới đây |

| Mục | Được giảm nhiều nhất |
|---|---|
| Nhận ra `maj` | **3,0** (sửa đổi 1; lúc khóa là 5,0) |
| Đúng hợp âm trưởng, tính cả `7` và `maj7` đúng nốt gốc | 3,0, giới hạn mới |
| Nhận ra `min` | 5,0 |
| Đúng hợp âm thứ | 3,0 |
| Nhận ra `7` | 0; trước là 5,0, mức không bao giờ bị vượt vì T chỉ đạt 1,5 đến 2,0% |
| Nhận ra N | 3,0 |
| Nói nhầm "không có hợp âm" | được **tăng** nhiều nhất 1,0 |

Nếu mức trung bình vượt giới hạn nhưng khoảng tin cậy vẫn chạm 0 thì đó là **cảnh báo**. PhatLavar sẽ thấy cảnh báo trước khi quyết định.

### Giới hạn của `maj` đã thay đổi thế nào

1. **Lúc khóa (31/12/2026): nới từ 3,0 lên 5,0** (T10-D5). PhatLavar được hỏi rõ đây là một lần nới luật, đề xuất khi đã biết điểm trên 110 bài, và đã duyệt. Lý do chính: nhánh R có vẻ thấp hơn T 3,1 điểm.
2. **Mức chênh đó sai,** vì nó trộn [hai cách đếm](#hai-cách-đếm-khác-nhau). Tính theo cùng một cách, ở seed của ứng viên nhánh R thấp hơn T 2,1 điểm (76,3 so với 78,4), còn trung bình sáu seed thì thấp hơn 1,7. Như vậy vẫn nằm trong mức 3,0.
3. **Sửa đổi 1 (01/01/2027): trở lại 3,0.** PhatLavar đổi mức này trước khi có bất kỳ điểm nào của ứng viên trong thí nghiệm này. Luật mới chặt hơn. Mọi thứ khác giữ nguyên, kể cả mức 3,0 cho "đúng hợp âm trưởng".

Ở đây, câu "hợp âm trưởng, thứ và `7` phải giữ được mức hiện nay" được kiểm tra so với T. F-POP-v1 kiểm tra câu đó so với nhánh R, và ở đó giới hạn của `maj` cũng là 3,0. Đó là một luật riêng.

## 7. Các kết luận có thể có

| Kết luận | Khi nào | Sau đó |
|---|---|---|
| **REPLACE** (thay) | đạt vòng 110 bài, đạt R1 đến R4 trên 111 bài, đã kiểm chứng, và PhatLavar đồng ý | xuất và ghim teacher mới |
| **KEEP** (giữ) | có điều kiện không đạt, hoặc PhatLavar từ chối | T vẫn là teacher |
| **INVALID** (không tính) | mã, điểm chạy lại, λ hoặc giới hạn thời gian không đạt | T vẫn là teacher; báo nguyên nhân. Lỗi kỹ thuật thì sửa rồi chạy lại theo đúng luật cũ |

- **PhatLavar có thể đổi REPLACE thành KEEP. Không ai được đổi KEEP thành REPLACE.**
- **Kết luận nào cũng không dẫn đến** việc dạy lại F, thêm dữ liệu, hay đổi seed, cách chỉnh HMM, giới hạn hoặc ứng viên.
- **Nếu phát hiện lỗi sau khi đã ghi sổ,** phải dùng tên thí nghiệm mới và cần PhatLavar đồng ý. Cả hai kết quả đều được giữ.
- Dù kết quả nào, thí nghiệm về student vẫn cần protocol riêng.

### Nếu kết luận là REPLACE

- **Mọi student của teacher mới đều là phi thương mại,** vì F mới có học RWC-Pop. Đây là quy định của dự án, không phải tư vấn pháp lý.
- **T được lưu nguyên vẹn** và vẫn dùng được.
- **S1 và S2a vẫn gắn với T.** Không được so student của teacher mới với điểm của hai thí nghiệm đó như thể chỉ có teacher thay đổi.
- Teacher mới được xuất thành một gói riêng tư, không đưa vào Git. Chạy lại từ gói đó phải ra đúng điểm trên 110 bài.

## 8. Khả năng thành công, nói thẳng

| Mức lợi thật ở điểm chung | 0 | +1 | +2 | +3 |
|---|---|---|---|---|
| Đạt R1* | 2,5% | 26% | 74% | 97% |

- Người thiết kế đoán khả năng REPLACE khoảng 8 trên 10*. Đây là phỏng đoán, không phải số đo.
- Nếu thật ra không có gì thay đổi, vẫn có tối đa khoảng 23%* khả năng ít nhất một trong chín số đo của R3 và R4 cho thấy mất điểm chỉ do may rủi. Chưa biết con số chính xác.

## 9. Chi phí và thời gian chờ

| Mục | Giá trị |
|---|---|
| Thời gian tính | khoảng 45 đến 90 phút bằng CPU*, tối đa 4 giờ |
| Kaggle, tải dữ liệu, kiểm tra bằng tay | không cần |
| Phải chờ | kết quả của F-POP-v1 **và** bước kiểm chứng kết quả đó |

**F-POP-v1 chưa bắt đầu chạy trên Kaggle.** Ngày 31/12/2026, PhatLavar còn hơn 4 giờ GPU cho tuần này, trong khi cần khoảng 8,6 giờ*. Lần chạy đó chờ hạn mức của tuần mới, dự kiến khoảng ngày 02/01/2027.

### Tình trạng code

- **Test trước khi commit:** 43 test mới đều đạt, và cả 11 lỗi cố ý đưa vào đều bị phát hiện ([receipt](../../reports/teachers/t10-teacher-replacement-v1/setup-verification.json)). Các test này chạy khi giới hạn còn là 5,0.
- **T đã được chạy lại trên 110 bài** và cho đúng các số của T1. Nhánh R chỉ được mở ra để kiểm tra mã, chưa trả lời bài nào và chưa có điểm.
- **Một sơ suất:** một test có sẵn đã tính mã của 114 file trong thư mục Billboard test đang giữ kín. Nội dung các file đó không được đọc hiểu hay chấm điểm.
- Cách hiểu những chỗ bản khóa còn để ngỏ nằm ở `implementer_readings` trong [config](../../configs/teachers/t10-teacher-replacement-v1.json).

### Các bước chạy

PhatLavar không phải chạy gì. Các lệnh nằm ở [bản tiếng Anh](T10_TEACHER_REPLACEMENT.md#run-steps).

1. F-POP-v1 được chấm và kiểm chứng. Verifier ghi **file kiểm chứng 1:** `reports/teachers/f-pop-v1/result-verification.json`.
2. Chương trình đọc file đó để ghi tên ứng viên vào config, rồi commit.
3. Chạy thử với 3 bài trong 110 bài quen, dùng thay cho bài giữ kín.
4. Chạy thật, đúng một lần.
5. Kiểm chứng độc lập. Verifier ghi **file kiểm chứng 2:** `reports/teachers/t10-teacher-replacement-v1/result-verification.json`.
6. Chỉ khi kết luận là REPLACE và PhatLavar đồng ý lần cuối: xuất teacher mới.

**Thiếu một trong hai file kiểm chứng thì chương trình không chạy tiếp.**

## 10. Các quyết định đã khóa

PhatLavar đã duyệt cả bảy quyết định theo đề xuất.

| Mã | Quyết định |
|---|---|
| **T10-D1** | So đúng một ứng viên, do F-POP-v1 chỉ định, với T |
| **T10-D2** | Mở 111 bài Billboard test thêm một lần, chỉ để so hai teacher |
| **T10-D3** | Chỉnh HMM để ứng viên đổi hợp âm nhiều bằng T, không xem đáp án |
| **T10-D4** | Chỉ thay nếu hơn ít nhất 1 điểm, rõ hơn may rủi, và không mất rõ ràng ở phần khác |
| **T10-D5** | `maj` được giảm tối đa 5 điểm (trước là 3), nếu "đúng hợp âm trưởng" không giảm quá 3. **Đã đổi bởi sửa đổi 1: `maj` được giảm tối đa 3** |
| **T10-D6** | Mọi student của teacher mới đều là phi thương mại |
| **T10-D7** | Sau REPLACE, PhatLavar xác nhận thêm một lần |

**Bản khóa cho phép** viết code, test, chạy bằng CPU và, sau REPLACE cùng lời đồng ý cuối của PhatLavar, xuất teacher mới.

**Chưa cho phép:** mở `train_hidden` hay GuitarSet người chơi 04, tải thêm gì, train F hoặc train student.

## 11. Kết quả sẽ không cho biết

- **Student có tốt hơn không.** Trong S2a, student học nhãn đã làm mượt không hơn student học nhãn chưa làm mượt.
- **Cách train này có luôn cho teacher tốt hơn không.** Ở đây chỉ xét đúng một file model.
- Kết quả trên loại nhạc khác hay với đặc trưng âm thanh khác.
- 111 bài này không còn hoàn toàn mới: quyết định giữ HMM của T1 đã dựa trên chúng.

## 12. CHƯA kiểm chứng

- Độ rộng khoảng tin cậy, các khả năng, thời gian chạy và con số "8 trên 10".
- Ứng viên có thuộc lòng các bài đã học không, và λ của nó sẽ là bao nhiêu.
- Dữ liệu trên máy này có cho lại đúng điểm của model train trên Kaggle, lệch không quá 0,05, hay không.
- 111 bài có trùng bài hát lại hay nghệ sĩ nào với RWC-Pop hoặc POP909-CL không. [Phép so tên với POP909-CL](F_POP_V1-VIE.md#đính-chính-bộ-tải-về-có-tên-bài) khá yếu.
- Cách hiểu licence.
- Lần chạy thật, lần chạy thử trên 110 bài, và file model của nhánh P.
- Điểm `maj`, `min` và `7` của nhánh R khi đếm theo kiểu T1.

## 13. Kết quả

**Đang chờ. Ứng viên chưa được chạy hay chấm, và chưa bài giữ kín nào được đọc hay chấm.**
