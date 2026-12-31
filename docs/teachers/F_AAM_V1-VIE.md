# F-AAM-v1: các bài nhạc nhân tạo của AAM có giúp teacher F trên bài hát thật không?

[English](F_AAM_V1.md)

**Trạng thái (28/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: NO USEFUL GAIN, tức AAM không giúp đủ nhiều. Thôi thử dữ liệu bổ sung cho F, và L8 trên bài hát vẫn là cách train gốc.** Xem [kết quả](#train-28122026-no-useful-gain). Protocol LOCKED by PhatLavar ngày 27/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_AAM_V1.md#appendix-a-locked-protocol-v1).

**Việc tiếp theo, chưa được duyệt:** một protocol ngắn để chỉnh lại HMM cho F mới, rồi so với F + HMM hiện tại ([chi tiết](#bước-tiếp-theo)). **Cập nhật 28/12/2026:** PhatLavar chưa chọn làm bước này nên nó vẫn để mở và chưa được duyệt; thay vào đó, PhatLavar cho tìm tiếp dữ liệu train cho F ([khảo sát](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-dataset-mới--28-december-2026)).

**Những gì giữ nguyên:** teacher (model "thầy" của dự án) đang dùng vẫn là F + HMM hiện tại. HMM là bước làm mượt, giúp chuỗi hợp âm bớt nhảy lung tung. Cách train làm gốc vẫn là L8 (8.000 lượt trên bài hát). GuitarSet người chơi 04, Billboard test và Billboard `train_hidden` vẫn được giữ kín. **Cập nhật ngày 30/12/2026:** bộ train chính thức của F nay là bài hát + RWC-Pop, theo [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd); độ dài 8.000 lượt vẫn giữ.

| Mục | Đường dẫn |
|---|---|
| Config | [f-aam-v1.json](../../configs/teachers/f-aam-v1.json) |
| Notebook | [t06_f_aam.ipynb](../../notebooks/teachers/t06_f_aam.ipynb), ghim ở tag `exp/f-aam-v1` (`582acfc`) |
| Tag (tên ghim một phiên bản code) | `exp/f-aam-v1-data` (`2b6d11f`) cho bước chuẩn bị dữ liệu; `exp/f-aam-v1` (`582acfc`), đã ghi đủ bảy mã kiểm tra, để train |
| Receipt | [setup-verification.json](../../reports/teachers/f-aam-v1/setup-verification.json); bước chuẩn bị dữ liệu: [data-stage.json](../../reports/teachers/f-aam-v1/data-stage.json) và bảng từng bài [data-songs.csv](../../reports/teachers/f-aam-v1/data-songs.csv); kết quả train: [verdict.json](../../reports/teachers/f-aam-v1/verdict.json), [parity.json](../../reports/teachers/f-aam-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-aam-v1/returned/input-check.json) |

## 1. Câu hỏi

F là model nghe nhạc rồi đoán hợp âm (nhóm nốt vang lên cùng lúc). AAM là một bộ bài nhạc do máy tính tạo ra, có sẵn nhãn hợp âm và file MIDI (bản ghi máy tính chơi nốt nào, lúc nào).

Mỗi lượt học, F xem một số đoạn nhạc ngắn. Câu hỏi: nếu thêm 4 đoạn AAM vào mỗi lượt, thay vì thêm 4 đoạn lấy từ bài hát thật, thì F có đúng hơn ít nhất 1 điểm trên bài hát thật không? "Bài hát thật" ở đây là 110 bài Billboard dev, nhóm bài dùng để so sánh các model. Và F có giữ được các khả năng khác không: nhận ra hợp âm 7, nhận ra chỗ không có hợp âm, và điểm trên GuitarSet và SWD (hai bộ nhạc khác cũng dùng để kiểm tra)?

**Ba điều phải loại trừ:**

- "Cứ học thêm là hơn, không phải nhờ AAM." Nhánh C1 trả lời điều này.
- "F hơn điểm vì đoán mọi thứ thành hợp âm đơn giản." AAM chỉ có hợp âm trưởng và thứ, hai loại cơ bản nhất, nên F có thể quên hợp âm 7 (trưởng hoặc thứ có thêm một nốt). Các giới hạn về hợp âm 7 trả lời điều này.
- "Checkpoint (bản lưu của model) được chọn sao cho có lợi cho AAM." Checkpoint dùng để kết luận đã được định trước cho mọi nhánh.

## 2. Đã biết những gì

| Điều đã biết | Giá trị |
|---|---|
| Cách train làm gốc | L8, 8.000 lượt. Học gấp đôi không đủ lợi ([F-LEN-v2](F_LEN_V2-VIE.md#14-kết-quả-27122026)). Không được nói F đã học hết mức |
| Trộn các đoạn chỉ có một hợp âm vào bài hát | có hại: kém C1 0,86 điểm, khả năng nhận ra chỗ không có hợp âm giảm từ 52,6 xuống 27,7 ([F-AUX-v1](F_AUX_V1-VIE.md)) |
| Nhãn của AAM | đã được nhận vào; bước kiểm tra cao độ đạt 94,88%, nhưng mới thử trên 20 trong 3.000 bài ([AUX-AUDIT-v1.2](../baselines/AUX_AUDIT_V1_2-VIE.md)) |
| Bài 0001–1000 | 42,63 giờ: trưởng 22,74, thứ 19,00, không có hợp âm 0,885. **Không có hợp âm 7** |
| Phần nhãn mà MIDI xác nhận được | 33,90 trên 41,74 giờ; 18,8% không xác nhận được |
| Còn lại để train sau khi bỏ các chỗ không chắc | khoảng 34,1 giờ |
| Train F bằng AAM | trước thí nghiệm này, dự án chưa từng làm |

Một bài báo (arXiv 2508.05878) đã train một model khác với 192 bài AAM, chỉ xét hợp âm trưởng và thứ. Điểm trên Billboard tăng từ 77,55 lên 80,23, nhưng điểm trên một bộ nhạc khác (Winterreise) giảm từ 74,31 xuống 72,69. Bài báo không nói gì về hợp âm 7. Vì vậy, hơn 1 điểm là có thể xảy ra, không phải điều chắc sẽ có.

## 3. Giai đoạn 1: chuẩn bị dữ liệu, tám bước tự động

Mọi bước chạy trên máy của PhatLavar, trước khi train. Không ai phải nghe gì cả.

**File đã tải** (FAAM-D2, được duyệt ngày 27/12/2026): `0001-1000-audio-mixes.zip`, Zenodo 5794629, 14.710.551.938 byte, giấy phép CC BY 4.0. Chương trình đọc từng bài trong ZIP, không chạy bất cứ thứ gì trong đó và không tải thêm file nào.

| Bước | Kiểm tra gì | Bài không đạt | Dừng thí nghiệm khi |
|---|---|---|---|
| 1. File | đúng dung lượng và mã md5 | – | vẫn sai sau khi tải lại một lần |
| 2. Đủ bài | mỗi bài trong 1.000 bài có đúng một file nhạc | – | thiếu, thừa hoặc trùng bài |
| 3. Đúng bài đã kiểm tra trước đây | 6 bài đã biết phải có cùng độ dài và gần như cùng âm thanh | – | một trong 6 bài không đạt |
| 4. File hỏng | mở được, đủ dài, không quá nhỏ, không bị vỡ tiếng nhiều, gần như không có chỗ trống dưới nhãn hợp âm | bị loại | hơn 20 bài hỏng |
| 5. Kiểm tra cao độ | với mỗi hợp âm, nhãn đúng phải khớp âm thanh hơn các nhãn bị dịch đi | bài bị nghi sai thì loại | dưới 80% khớp, hoặc hơn 2% số bài bị nghi sai |
| 6. Thử chính phép kiểm tra | cố ý dịch cao độ 100 bài và cố ý gắn nhãn sai: phép kiểm tra phải phát hiện được; nhạc thật của GuitarSet phải đạt | – | một phép thử không cho kết quả như mong đợi |
| 7. Còn đủ nhiều | số giờ có nhãn sau khi bỏ các chỗ không chắc | – | còn dưới 30 giờ |
| 8. Độ lớn | độ lớn của đặc trưng âm thanh nằm trong khoảng thường gặp ở bài hát thật | – | nằm ngoài khoảng đó |

Nếu phải dừng thì kết luận là "AAM không dùng được theo cách đã thử". Không nới giới hạn và không tải ZIP thứ hai.

**Những gì được đưa lên Kaggle:** một file ZIP **PRIVATE** gồm đặc trưng âm thanh, nhãn, phần ghi nguồn và mười đoạn AAM dài 20 giây. Mười đoạn này để Kaggle kiểm tra rằng nó tính ra đúng đặc trưng như trên máy.

**Ghi nguồn:** "AAM: Artificial Audio Multitracks Dataset v1.1.0, Fabian Ostermann and Igor Vatolkin, doi 10.5281/zenodo.5794629, CC BY 4.0. Changes: chroma extracted, labels partly masked, short excerpts cut."

## 4. Nhãn nào được dùng

| Thời điểm trong bài AAM | F học gì |
|---|---|
| MIDI xác nhận được hợp âm | hợp âm trưởng hoặc thứ đó |
| MIDI không xác nhận được (18,8% thời gian) | bỏ qua, phần còn lại của bài vẫn dùng |
| Nhãn "không có hợp âm" (N), và không nhạc cụ nào chơi nốt (khoảng 0,23 giờ) | N |
| Nhãn N nhưng vẫn có bè trầm (bass) hoặc giai điệu (khoảng 0,66 giờ) | bỏ qua |
| Có nhãn hợp âm nhưng âm thanh trống | bỏ qua |
| Sau nhãn cuối cùng của bài | bỏ qua |

- **"Không xác nhận được" không có nghĩa là "sai".** Phần lớn là do thiếu nốt giúp phân biệt trưởng và thứ. Bỏ qua là cách an toàn.
- **AAM không giúp F học N.** Chỉ khoảng 0,7% thời gian có nhãn là N, trong khi ở các bài Billboard dùng để train là khoảng 5%.
- Đoạn nào không còn nhãn nào thì bị bỏ. Còn lại 13.542 trong 16.057 đoạn. Lần đếm trước khi tải ra tổng 15.809 đoạn, vì khi đó mỗi bài chỉ được tính đến nhãn cuối. File nhạc thật dài thêm khoảng 2,7 giây sau nhãn cuối, nên có 248 bài dư ra một đoạn, và các đoạn dư này đều không có nhãn. 16 bài không còn nhãn nào.

## 5. Giai đoạn 2: ba nhánh

| Nhánh | Thêm gì mỗi lượt | Vai trò | Thời gian mỗi lần chạy (ước tính) |
|---|---|---|---|
| **C0** | không thêm | cách train gốc L8, train lại; A phải hơn nhánh này mới đáng dùng | 1.050 giây |
| **C1** | 4 đoạn lấy lại từ bài hát thật | học thêm bằng đúng chừng đó, nhưng không có dữ liệu mới | 1.550 giây |
| **A** | 4 đoạn AAM | nhánh cần thử | 1.550 giây |

- Ở C1 và A, bài hát chiếm 80% trọng số khi học, các đoạn thêm chiếm 20%.
- Mọi nhánh học cùng các bài hát theo cùng thứ tự, bắt đầu giống nhau, mỗi lần 8.000 lượt.
- **6 seed mới** (số khởi tạo ngẫu nhiên): 20300110, 20300120, 20300130, 20300140, 20300150, 20300160, tổng cộng 18 lần chạy.
- **Không bỏ được nhánh nào.** Thiếu C1 thì không biết phần hơn là nhờ AAM hay nhờ học thêm. Thiếu C0 thì A có thể hơn một C1 vốn đã kém cách train gốc.

## 6. Checkpoint nào dùng để kết luận

**Checkpoint cuối cùng (lượt 8.000), cho cả ba nhánh.**

- Điều này được quyết định **sau khi đã thấy kết quả F-LEN-v2**. Nó áp dụng như nhau cho mọi nhánh, và mọi seed đều mới.
- Lý do: điểm dùng để chọn checkpoint chỉ dựa trên GuitarSet và SWD, không thấy Billboard. Trong 12 lần chạy L8 đã có, checkpoint cuối hơn trung bình 0,16 điểm trên Billboard.
- Checkpoint được chọn vẫn được lưu và báo cáo, và không được cho kết quả trái ngược (điều kiện E4).

## 7. Cách ra kết luận

Thước đo chính là phần trăm thời gian F đoán đúng trọn hợp âm trên 110 bài Billboard dev, ở checkpoint cuối, trung bình 6 seed. Các mức dưới đây tính bằng điểm phần trăm. Đúng bằng mức yêu cầu thì tính là đạt.

| Kiểm tra | Điều kiện | Để làm gì |
|---|---|---|
| **E1, chính** | A hơn C1 ít nhất 1,0 | chính dữ liệu AAM có ích |
| E2 | khoảng tin cậy 95% của A trừ C1 nằm hẳn trên 0 | kết quả không chỉ nhờ vài bài |
| E3 | A hơn C0 ít nhất 1,0 | đáng dùng thay cách train gốc |
| E4 | ở checkpoint được chọn, A không kém C1 | hai checkpoint không trái ngược nhau |

Khả năng đạt cả E1 và E3, chưa tính các giới hạn ở mục 8. "Dao động" là mức chênh lệch thay đổi giữa các seed; ở các thí nghiệm trước là từ 0,18 đến 0,64:

| A thật sự hơn | Dao động 0,30 | Dao động 0,50 | Dao động 0,64 |
|---|---|---|---|
| 1,5 điểm | khoảng 100% | 99% | 95% |
| 1,2 điểm | 91% | 74% | 66% |
| 1,0 điểm | 33% | 33% | 33% |
| 0,8 điểm | 1% | 6% | 10% |

Kể cả khi AAM thật sự giúp hơn đúng 1,0 điểm thì cũng chỉ đạt một trong ba lần. Bản khóa chấp nhận điều này: lợi ít như vậy thì không đáng thêm một nguồn dữ liệu mới.

## 8. Các giới hạn an toàn và khả năng báo động nhầm

So A với C0 ở checkpoint cuối. "Báo động nhầm" là khả năng không đạt chỉ vì dao động ngẫu nhiên, dù AAM thật ra không làm thay đổi gì. Các số này ước tính từ hai thí nghiệm về độ dài.

| Mục | Không được giảm quá | Mức của L8 | Báo động nhầm |
|---|---|---|---|
| điểm trên GuitarSet | 1,0 | 26,6 | 0,1% |
| điểm trên SWD | 1,0 | 57,1 | 2,2% |
| nhận ra hợp âm trưởng `maj` | 3,0 | 76,9 | khoảng 0% |
| nhận ra hợp âm thứ `min` | 3,0 | 55,7 | 1,4% |
| nhận ra chỗ không có hợp âm, N | 3,0 | 57,7 | 3,7% |
| có hợp âm mà F nói "không có" (không được **tăng** quá) | 1,0 | 1,3 | khoảng 0% |
| điểm trên các đoạn 7/maj7/min7 | 2,5 | 19,3 | 5,0% |
| nhận ra hợp âm 7 | 5,0 | 27,7 | 4,5% |
| nhận ra `min7` (mục mới) | 2,0 | 13,8 | 4,9% |

- **Khả năng có ít nhất một mục báo động nhầm** là 6% đến 12% theo hai thí nghiệm về độ dài. Trường hợp xấu nhất là 26%.
- Giới hạn cho hợp âm 7 rộng hơn trước. Nếu giữ mức cũ là 1,0 thì chỉ riêng may rủi đã loại oan AAM trong 32% đến 39% trường hợp.
- **Điều phiên chính thấy khi thử phần mềm chấm điểm** ([mục 12](#12-đã-kiểm-tra-những-gì)): khi lấy L16 đóng vai A, khả năng nhận ra `min` giảm 4,06 điểm, vượt giới hạn 3,0. Như vậy chỉ thay đổi lượng học cũng có thể làm vượt giới hạn này. Luật đã khóa vẫn giữ nguyên. Báo cáo chỉ in sẵn mức chênh C1 so với C0 cho thước đo chính. Số của các mục khác được lưu theo từng nhánh và từng seed trong `verdict_numbers`, nên có thể tính mức chênh từ báo cáo.

## 9. Các kết luận có thể có, xét theo thứ tự

| Kết luận | Khi nào | Làm gì |
|---|---|---|
| INVALID (không hợp lệ) | mã kiểm tra lệch, các lần chạy không ghép cặp được, có số bị lỗi, hoặc thiếu lần chạy | chưa có kết luận; sửa nguyên nhân, giữ nguyên protocol |
| AAM HURTS (AAM có hại) | A kém C1 từ 1,0 điểm | đóng lại |
| **AAM HELPS (AAM có ích)** | E1–E4 và mọi giới hạn đều đạt | A chỉ mới là **ứng viên** |
| NOT ADOPTED: LIMIT (không dùng, vì một giới hạn) | E1–E4 đạt nhưng một giới hạn không đạt | đóng lại; nêu rõ giới hạn nào và khả năng báo động nhầm. Không nói "có hại" nếu chỉ các mục hợp âm 7 không đạt |
| NOT ADOPTED: CHECKS DISAGREE (không dùng, vì các kiểm tra không thống nhất) | E1 đạt nhưng E2, E3 hoặc E4 không đạt | đóng lại; nêu rõ kiểm tra nào |
| NO USEFUL GAIN (không đủ lợi) | mọi trường hợp còn lại | đóng lại; ghi rõ nếu khoảng tin cậy vẫn chạm 1,0 |

Báo cáo có thể kèm hai ghi chú, không làm đổi kết luận:

- "Nhờ học thêm, không phải nhờ AAM": khi C1 hơn C0 ít nhất 1,0 điểm.
- "Nghiêng về hợp âm đơn giản": khi A đoán ít hợp âm 7 hơn C0 ở cả 6 seed.

**"Đóng lại" nghĩa là** thôi thử dữ liệu bổ sung cho F, và L8 trên bài hát vẫn là cách train gốc. Không thử tỷ lệ khác, không tải thêm ZIP, không thêm seed, không dùng checkpoint được chọn để cứu kết quả.

## 10. Sau khi có kết luận, đã định trước

- **Nếu AAM có ích:** ứng viên là A với seed 20300110 ở lượt 8.000. Teacher F + HMM hiện tại vẫn được giữ cho đến khi đủ ba việc: kiểm tra trên các bài chưa từng dùng hoặc PhatLavar quyết định rõ là bỏ qua; chỉnh lại HMM rồi so với F + HMM; và PhatLavar quyết định.
- **Nếu không:** dữ liệu train của F giữ như hiện nay.
- **Cả hai trường hợp đều có chung bước tiếp theo:** một protocol ngắn để chỉnh lại HMM cho F mới và so với F + HMM hiện tại. Bước này cần được duyệt riêng.

**Thực tế (28/12/2026):** AAM không đạt, nên dữ liệu train của F giữ như hiện nay, và L8 của F-LEN-v1 là F mới trong bước so sánh HMM.

**Kết quả sẽ không cho biết:** F có tốt hơn trên bài hát mới không, vì đây là thí nghiệm thứ năm dùng lại đúng 110 bài đó; tỷ lệ khác, nhiều AAM hơn hay nhiều bài thật hơn có tốt hơn không; AAM ảnh hưởng thế nào đến hợp âm 7 ngoài các giới hạn trên; hay bất cứ điều gì về HMM và student.

## 11. Chi phí

| Mục | Chi phí (ước tính, trừ khi ghi khác) |
|---|---|
| Tải file | 14,71 GB, một lần; **đã xong** ngày 28/12/2026 |
| Chuẩn bị dữ liệu trên máy | **đã xong**: 3.982 giây, tức 1,1 giờ tính toán (đo thật). Dự đoán trước đó là 1,3 đến 1,6 giờ, chưa kể việc kiểm tra mã và đóng gói. Giới hạn cứng 5 giờ |
| GPU trên Kaggle | **đã xong**: 18 lần chạy, 24.646 giây, tức 6,8 giờ (đo thật). Ước tính trước đó là 6,9 giờ, cộng khoảng 1 giờ chuẩn bị |
| Giới hạn GPU (cố định) | 45 phút mỗi lần chạy, tổng 9 giờ, tính cả các lần chạy bị dừng |

Một phiên Kaggle là đủ: khoảng 7,2 giờ, tính cả phần chuẩn bị. Sau 9,5 giờ thì notebook không bắt đầu seed mới.

## 12. Đã kiểm tra những gì

**Người viết code** ([receipt](../../reports/teachers/f-aam-v1/setup-verification.json)):

- Toàn bộ 613 test, 0 lỗi, 2 bỏ qua vì lúc đó chưa có tag `exp/f-aam-v1`; kiểm tra cấu trúc repo đạt.
- **Chạy thử bước chuẩn bị dữ liệu** trên 20 bài AAM đã có sẵn trong máy: cả 8 bước đạt, mất 382 giây. Đây chưa phải là chạy trên file thật.
- Dừng giữa chừng rồi chạy tiếp vẫn cho ra đúng file như khi chạy một mạch.
- **Chạy thử notebook** trên dữ liệu giả, bằng CPU, đủ 18 lần chạy và bước chấm điểm. Khi chưa có mã kiểm tra dữ liệu thì notebook từ chối chạy.
- Chấm lại bốn thí nghiệm trước bằng code mới thì ra đúng y hệt kết quả cũ.

**Phiên chính kiểm tra lại** (theo báo cáo của phiên chính, không có receipt):

- Toàn bộ 613 test trên code cuối cùng: 0 lỗi, 2 bỏ qua cùng lý do. Trên bản clone sạch của `2b6d11f`, ba file test của F-AAM: 52 test, 0 lỗi, 1 bỏ qua.
- **Nhãn:** dựng lại nhãn của lần chạy thử bằng một đoạn code khác, từ nhãn gốc và MIDI: 19 bài, 32.543 thời điểm, không lệch chỗ nào. Một phần code đọc file vẫn dùng chung, nên đây chưa phải là kiểm tra hoàn toàn độc lập.
- **Luật cho N:** kiểm tra từng nốt trên cả 66 bài có nhãn N. Trong 34.325 thời điểm có nhãn N, code giữ 9.088 (0,234 giờ), phép kiểm tra giữ 9.079; lệch 57 thời điểm, khoảng 5 giây. Dữ liệu của lần chạy thử không có N nên lần đó chưa thử đến luật này.
- **Phần mềm chấm điểm:** thử trên kết quả thật của F-LEN-v2, cho L8 đóng vai C0 và C1, L16 đóng vai A. Nó ra lại đúng các mức chênh lệch đã ghi (0,868 ở checkpoint cuối, 0,239 ở checkpoint được chọn) và kết luận NO USEFUL GAIN. **Đây chỉ là thử phần mềm, không phải kết quả về AAM.**

**Sau bước chuẩn bị dữ liệu** (`582acfc`): hai test được sửa để không còn dựa vào việc các mã kiểm tra trong config đang trống, vì nay các mã đã được ghi. Chỉ sửa test; code trong `src/` giống hệt bản `2b6d11f`.

## 13. Các bước chạy

| Bước | Ai làm | Việc | Trạng thái |
|---|---|---|---|
| a | PhatLavar | quyết định có cho tải AAM không (FAAM-D2) | xong: đã duyệt ngày 27/12/2026 |
| b | phiên chính | tải file ZIP và chạy bước chuẩn bị dữ liệu | xong ngày 28/12/2026: cả 8 bước đạt ([mục 18](#18-kết-quả)) |
| c | phiên chính | ghi các mã kiểm tra, commit, tạo tag `exp/f-aam-v1` | xong: `582acfc` |
| d | PhatLavar | chạy t06 trên Kaggle | xong ngày 28/12/2026; không chạy lại |
| e | PhatLavar | gửi lại file kết quả | xong; đã chấm và kiểm chứng ngày 28/12/2026 ([kết quả](#train-28122026-no-useful-gain)) |

PhatLavar không phải nghe hay kiểm tra bằng tay ở bước nào.

**Lệnh của bước b và c** (phiên chính đã chạy xong, giữ lại để tra cứu):

```powershell
.venv/Scripts/python.exe -I -m acr.experiments.f_aam.run --archive data/raw/aux/aam/archives/0001-1000-audio-mixes.zip
.venv/Scripts/python.exe -I -m acr.experiments.f_aam.inputs pin
```

**Bước d, trên Kaggle (đã xong, giữ lại để tra cứu).** Mất khoảng 8 giờ: khoảng 1 giờ chuẩn bị và 7 giờ train. Notebook lấy code từ GitHub ở tag `exp/f-aam-v1`.

1. Tải `runs/exports/f-aam-v1-inputs.zip` (117.047.808 byte) lên thành một Dataset mới, để chế độ **PRIVATE**.
2. Import [t06_f_aam.ipynb](../../notebooks/teachers/t06_f_aam.ipynb) thành một notebook private. Bật Internet, chọn một GPU T4 và gắn Dataset vừa tạo.
3. Chạy mọi cell từ trên xuống, một mạch. Notebook chỉ in tiến độ, không in điểm.

**Bước e (đã xong, giữ lại để tra cứu):** tải `f-aam-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy bị dừng, hoặc đã quá 9,5 giờ nên không bắt đầu seed mới:**

1. Chạy cell xuất kết quả. Cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi. Tải file ZIP chưa đủ về.
2. Ở phiên thứ hai, gắn cả file ZIP đó và Dataset đầu vào, và chọn đúng loại GPU cũ.
3. Nếu có seed đang dở thì ghi nguyên nhân vào `RESTART_CAUSE`, ví dụ `{20300120: "Kaggle session ended"}`.
4. Chạy lại mọi cell. Seed nào đã xong cả ba lần chạy thì được giữ lại; seed đang dở chạy lại từ đầu.

Khi đủ 18 lần chạy, kết quả được chấm một lần trên máy bằng lệnh dưới đây, rồi một verifier độc lập chấm lại:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aam.score --root <returned>/full --output reports/teachers/f-aam-v1/verdict.json
```

## 14. Các quyết định

| Mã | Quyết định | Trạng thái |
|---|---|---|
| **FAAM-D1** | Khóa thiết kế này | đã khóa |
| **FAAM-D2** | Tải `0001-1000-audio-mixes.zip`, 14,71 GB | **PhatLavar đã duyệt ngày 27/12/2026** ("Đồng ý, tải đi"): tải đúng file này và chạy bước chuẩn bị dữ liệu |
| **FAAM-D3** | Kiểm tra cả 1.000 bài trước, trên máy, với luật dừng định sẵn | đã khóa |
| **FAAM-D4** | Ba nhánh, 6 seed mới | đã khóa |
| **FAAM-D5** | Kết luận theo checkpoint cuối, cho mọi nhánh | đã khóa |
| **FAAM-D6** | Phải hơn ít nhất 1,0 điểm so với **cả** C1 và C0 | đã khóa |
| **FAAM-D7** | Giới hạn cho hợp âm 7: 2,5 / 5,0 / 2,0 | đã khóa |
| **FAAM-D8** | Bỏ qua hợp âm mà MIDI không xác nhận được, và N khi vẫn có bè trầm hoặc giai điệu | đã khóa |
| **FAAM-D9** | Nếu AAM không đạt thì thôi thử dữ liệu bổ sung cho F, chuyển sang so sánh HMM | đã khóa |

## 15. Những chỗ được hiểu cụ thể hơn khi viết code

Người viết code báo là không làm khác bản khóa. Config ghi 19 điểm làm rõ. Các điểm chính:

- Chương trình không tự tải gì. File sai lần đầu thì yêu cầu tải lại một lần; sai lần hai mới dừng thí nghiệm.
- Tên file nhạc phải là số bài gồm bốn chữ số. Nếu tên khác hẳn thì chương trình dừng để hỏi, không kết luận gì về AAM.
- 12 bài đầu được dùng để ước tính tổng thời gian. Nếu quá chậm thì dừng và báo lại, không phải là kết luận.
- Mọi con số để kết luận lấy từ checkpoint cuối. Checkpoint được chọn chỉ dùng cho E4 và báo cáo.
- A kém C1 đúng 1,0 điểm là AAM HURTS.

## 16. Nguồn tham khảo

Phiên chính tìm trên GitHub và đọc bài báo sau khi đã khóa. Bản khóa không thay đổi gì, và không chép code nào.

| Nguồn | Giấy phép | Nội dung |
|---|---|---|
| [ArtificialSongGenerator](https://github.com/fabianostermann/ArtificialSongGenerator), chương trình đã tạo ra AAM | MIT | chỉ dùng hợp âm trưởng và thứ; một số bè đệm được bật hay tắt ngẫu nhiên |
| Bài báo về AAM, EURASIP 2023, [doi 10.1186/s13636-023-00278-7](https://doi.org/10.1186/s13636-023-00278-7) | CC BY 4.0 | file nhạc là FLAC 44,1 kHz (nén không mất chất lượng). Tác giả nêu các hạn chế: nhịp đều, ít nhạc cụ, không có giọng hát |
| [ChordMini](https://github.com/ptnghia-j/ChordMini), arXiv 2602.19778 | MIT | một hướng có thể xem xét sau này; chưa có kế hoạch và chưa được duyệt |

- Vì bè đệm bật tắt ngẫu nhiên, có những chỗ ghi nhãn hợp âm mà không có nhạc cụ nào chơi hợp âm. Đây có lẽ là lý do của phần lớn nhãn không xác nhận được, nhưng chưa được chứng minh.
- Bản khóa ghi là chưa đọc bài báo về AAM và chưa biết định dạng file. Hai điểm này nay đã rõ; bản khóa vẫn giữ nguyên văn.
- Không tìm thấy chương trình công khai có sẵn nào để đọc nhãn hợp âm của AAM.

## 17. CHƯA kiểm chứng

- Phần phiên chính đếm lại và nguyên nhân lần chạy đầu bị chậm: không có receipt ([mục 18](#18-kết-quả)).
- Chưa có verifier độc lập nào chạy lại bước chuẩn bị dữ liệu.
- 1.986 trong 3.000 bài AAM chưa từng được mở trong dự án này. Các bài đó đều nằm ngoài file ZIP này.
- Mọi khả năng báo động nhầm và khả năng đạt đều tính từ các thí nghiệm không có AAM.

Sau khi chạy:

- Chưa chạy lại phần train trên GPU.
- Trọng số lúc bắt đầu: ba nhánh của mỗi seed ghi cùng một mã, nhưng khi dựng lại từ seed trên máy này thì ra mã khác. Các lần chạy của F-LEN-v1 và F-LEN-v2 đã thử cũng vậy.
- Dữ liệu bài hát được xử lý trên Kaggle: trùng mã với F-LEN-v2, nhưng verifier không tự dựng lại.
- Nhật ký của phiên Kaggle.
- Bảng đếm `min7`, số 1,005 và tỷ lệ 55 trên 55 ở [mục 18](#18-kết-quả): không có receipt.

## 18. Kết quả

### Chuẩn bị dữ liệu (28/12/2026): đạt cả 8 bước

Receipt: [data-stage.json](../../reports/teachers/f-aam-v1/data-stage.json) và [data-songs.csv](../../reports/teachers/f-aam-v1/data-songs.csv), commit `582acfc`. Đây chỉ là kiểm tra dữ liệu, không phải kết quả về teacher F.

| Bước | Tìm thấy gì | Mức yêu cầu |
|---|---|---|
| 1. File | đúng dung lượng và mã md5 | phải khớp hoàn toàn |
| 2. Đủ bài | đủ 1.000 bài, không thiếu, không thừa, không trùng | đúng 1.000 bài |
| 3. Đúng bài đã kiểm tra trước đây | 6 trên 6 bài đạt: cùng độ dài, độ giống nhau của âm thanh ít nhất 0,9998 (1 là giống hệt) | lệch không quá 0,1 giây; độ giống ít nhất 0,90 |
| 4. File hỏng | không bài nào bị loại; không bài nào có hơn 0,1% âm thanh chạm mức to nhất | loại không quá 20 bài |
| 5. Kiểm tra cao độ | nhãn khớp âm thanh nhất ở 66.274 trên 69.647 đoạn hợp âm, tức 95,16%; không bài nào bị nghi sai | ít nhất 80%; không quá 2% số bài bị nghi sai |
| 6. Thử chính phép kiểm tra | dịch cao độ 100 bài thì phát hiện đúng cả 100; nhãn cố ý gắn sai chỉ khớp 4,4% nên bị đánh trượt, đúng như mong đợi; nhạc thật của GuitarSet đạt 96,9% | cả ba phép thử phải cho kết quả như mong đợi |
| 7. Còn đủ nhiều | 34,14 giờ: trưởng 18,38, thứ 15,53, không có hợp âm 0,23; 984 bài còn nhãn, 16 bài không còn | ít nhất 30 giờ |
| 8. Độ lớn | 3,72 ở chỗ có hợp âm, 3,70 tính cả bài | từ −0,53 đến 4,96 |

- **Bước 5:** bản khóa từng dự đoán 98,2% khi chỉ dựa vào MIDI.
- **Bước 7:** 13.542 trong 16.057 đoạn có nhãn; [mục 4](#4-nhãn-nào-được-dùng) giải thích vì sao tổng số lớn hơn lần đếm trước. Có 8 thời điểm mang nhãn hợp âm bị bỏ qua vì âm thanh ở đó trống.

**Việc tải** xong lúc 01:10 ngày 28/12/2026. Đây là một lần tải, bị ngắt năm lần rồi tải tiếp. Nó không phải là "tải lại một lần" nói ở bước 1.

**Lần chạy đầu, 01:11: phải dừng vì dự đoán quá lâu.** Bước 1 và 2 đạt. Sau khi chạy thử 12 bài, chương trình dự đoán cần 6,0 giờ, vượt giới hạn 5 giờ đã khóa. Theo luật, trường hợp này là dừng và báo lại, không phải kết luận gì về AAM.

- **Nguyên nhân, theo phiên chính:** máy đang bận. Một trò chơi chiếm khoảng 3 nhân CPU, nên bài 0001 mất 49 giây, trong khi lần chạy thử trước đó chỉ mất 10,7 giây. Cách dự đoán còn tính cả thời gian khởi động vào thời gian xử lý bài.
- **Đã xử lý thế nào:** PhatLavar đồng ý cho xóa kết quả tạm của 12 bài đó. Sau khi tắt trò chơi, phiên chính chạy lại đúng lệnh cũ. Code, giới hạn và luật không đổi.
- **Thời gian đã dùng** vẫn được cộng vào: 947 giây. Receipt của lần đầu ghi 964,5 giây, vì đồng hồ chỉ được lưu sau mỗi bài xong và khoảng 17 giây cuối nằm sau lần lưu đó.

**Lần chạy thứ hai, 01:47 đến 02:38: xong.** Dự đoán là 1,1 giờ. Tổng thời gian tính toán là 3.982 giây, gồm cả 947 giây của lần đầu.

**Phiên chính đếm lại** (không có receipt):

- **Bước 5**, tính lại từ bảng đã lưu: 66.272 đoạn khớp, không bài nào bị nghi sai. Thiếu 2 đoạn là vì số trong bảng đã làm tròn, nên hai đoạn đó thành hòa.
- **Nhãn:** 1.323.321 trong 1.323.344 thời điểm có nhãn trùng với nhãn theo từng phách của chính AAM. 23 thời điểm còn lại (khoảng 2 giây) nằm ở chỗ AAM ghi chồng hai hợp âm lên nhau khi chuyển đoạn.
- **Thời gian:** đặc trưng âm thanh đã lưu khớp với nhãn nhất khi không dịch thời gian.

**File để train:** `runs/exports/f-aam-v1-inputs.zip`, 117.047.808 byte, sha256 `9731d53045f67d044451215029e93049850a958fc90bfe046ffc31e230c7286c`, phải để **PRIVATE**. Trong đó có 984 bài, 13.542 đoạn và 1.323.344 thời điểm có nhãn. Bảy mã kiểm tra của file đã được ghi vào config.

### Train (28/12/2026): NO USEFUL GAIN

**Kết luận: NO USEFUL GAIN (không đủ lợi). Hướng này đóng lại: thôi thử dữ liệu bổ sung cho F, và L8 trên bài hát vẫn là cách train gốc. Teacher F + HMM hiện tại không thay đổi.** Result-verifier đã xác nhận kết luận này.

Cả 18 lần chạy đều xong trên Kaggle trong một phiên, không lần nào phải chạy lại: tổng 24.646 giây, tức 6,8 giờ GPU, trong khi ước tính là 6,9 và giới hạn là 9. Theo giờ ghi trong file ZIP, cả phiên mất khoảng 7,2 giờ. Mỗi lần chạy C0 mất 990 đến 1.059 giây, C1 mất 1.520 đến 1.568 giây, A mất 1.516 đến 1.589 giây. Kaggle tính ra đúng đặc trưng của mười đoạn AAM như trên máy (chênh lệch lớn nhất là 0), và bước kiểm tra dữ liệu đầu vào đạt ([kết quả kiểm tra](../../reports/teachers/f-aam-v1/returned/)). File kết quả: `runs/imports/f-aam-v1-results.zip`, 598.299.832 byte, sha256 `49c5b4137e0f613e7620a3ff3fceebac5492411160c3794a3d7765fbbf43e7da`. Receipt: [verdict.json](../../reports/teachers/f-aam-v1/verdict.json), commit `7d242b3`.

#### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint cuối (trừ khi ghi khác). `min7` là hợp âm thứ có thêm nốt bảy.

| Thước đo | C0 (chỉ bài hát) | C1 (thêm bài hát) | A (thêm AAM) |
|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev** | 53,59 | 53,79 | 53,93 |
| Đúng trọn hợp âm, Billboard dev, checkpoint được chọn | 53,70 | 53,59 | 53,91 |
| Đúng trọn hợp âm, GuitarSet | 26,55 | 26,73 | 26,56 |
| Đúng trọn hợp âm, SWD | 57,81 | 57,61 | 58,71 |
| Nhận ra hợp âm trưởng `maj` | 76,45 | 76,35 | 76,46 |
| Nhận ra hợp âm thứ `min` | 56,00 | 54,38 | 61,83 |
| Nhận ra hợp âm 7 | 29,15 | 29,66 | 29,25 |
| Nhận ra `min7` | 11,57 | 16,41 | 5,49 |
| Đúng trên các đoạn 7/maj7/min7 | 19,17 | 21,43 | 16,66 |
| Nhận ra chỗ không có hợp âm, N | 57,16 | 58,11 | 56,95 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 1,32 | 1,43 | 1,32 |
| Phần thời gian F đoán là 7/maj7/min7 | 11,28 | 11,97 | 9,05 |

#### Chênh lệch ở từng seed

Điểm đúng trọn hợp âm trên Billboard dev, ở checkpoint cuối; cột cuối cùng tính ở checkpoint được chọn:

| Seed | C0 | C1 | A | A hơn C1 | A hơn C0 | C1 hơn C0 | A hơn C1, được chọn |
|---|---|---|---|---|---|---|---|
| 20300110 | 53,04 | 52,68 | 53,36 | +0,676 | +0,323 | −0,353 | +0,099 |
| 20300120 | 54,26 | 54,49 | 54,88 | +0,392 | +0,629 | +0,237 | +0,415 |
| 20300130 | 54,08 | 54,48 | 53,87 | −0,610 | −0,211 | +0,399 | +0,087 |
| 20300140 | 53,69 | 53,89 | 54,37 | +0,481 | +0,678 | +0,197 | +0,481 |
| 20300150 | 53,01 | 53,21 | 53,16 | −0,049 | +0,156 | +0,205 | +0,104 |
| 20300160 | 53,46 | 53,97 | 53,95 | −0,025 | +0,489 | +0,513 | +0,734 |
| **Trung bình** | **53,59** | **53,79** | **53,93** | **+0,144** | **+0,344** | **+0,200** | **+0,320** |
| Khoảng tin cậy 95% theo bài | | | | [−0,489; 0,828] | [−0,199; 0,923] | [−0,132; 0,498] | [−0,339; 1,034] |

Số âm nghĩa là kém hơn.

#### Từng điều kiện

| Điều kiện | Kết quả | |
|---|---|---|
| E1, A hơn C1 ít nhất 1,0 | +0,144 | **không đạt** |
| E2, khoảng tin cậy 95% của A trừ C1 nằm hẳn trên 0 | [−0,489; 0,828] | **không đạt** |
| E3, A hơn C0 ít nhất 1,0 | +0,344 | **không đạt** |
| E4, ở checkpoint được chọn, A không kém C1 | +0,320 | đạt |

Khoảng tin cậy không chạm mức 1,0.

#### Các giới hạn an toàn: hai trong chín mục không đạt

So A với C0 ở checkpoint cuối, tính bằng điểm phần trăm:

| Mục | Giới hạn | Trung bình | Seed tệ nhất | Báo động nhầm | |
|---|---|---|---|---|---|
| điểm trên GuitarSet | −1,0 | +0,01 | −0,51 | 0,1% | đạt |
| điểm trên SWD | −1,0 | +0,91 | −0,62 | 2,2% | đạt |
| nhận ra hợp âm trưởng `maj` | −3,0 | +0,02 | −1,00 | khoảng 0% | đạt |
| nhận ra hợp âm thứ `min` | −3,0 | +5,83 | +4,40 | 1,4% | đạt |
| nhận ra chỗ không có hợp âm, N | −3,0 | −0,21 | −2,37 | 3,7% | đạt |
| nói nhầm là không có hợp âm (giới hạn trên) | +1,0 | 0,00 | +0,10 | khoảng 0% | đạt |
| điểm trên các đoạn 7/maj7/min7 | −2,5 | −2,510 | −4,72 | 5,0% | **không đạt** |
| nhận ra hợp âm 7 | −5,0 | +0,09 | −4,37 | 4,5% | đạt |
| nhận ra `min7` | −2,0 | −6,08 | −7,21 | 4,9% | **không đạt** |

- **Khả năng nhận ra `min7` không đạt một cách rõ ràng:** giảm ở cả 6 seed, từ 5,0 đến 7,2 điểm.
- **Điểm trên các đoạn 7/maj7/min7 chỉ vượt giới hạn 0,010 điểm.** Mức này giống như tung đồng xu: bỏ seed 20300110 hoặc bỏ seed 20300160 thì lại đạt.
- **Kết luận không phụ thuộc vào hai mục này.** Kết luận đến từ E1: A chỉ hơn C1 0,144 điểm, trong khi cần 1,0.
- **Kết luận AAM HURTS không áp dụng ở đây.** Muốn vậy thì A phải kém C1 từ 1,0 điểm.

**Hai ghi chú ở [mục 9](#9-các-kết-luận-có-thể-có-xét-theo-thứ-tự):** "Nghiêng về hợp âm đơn giản" có xảy ra: ở cả 6 seed, A đoán ít hợp âm 7 hơn C0 (−3,65; −2,58; −1,37; −2,00; −1,02; −2,80 điểm). "Nhờ học thêm, không phải nhờ AAM" thì không: C1 chỉ hơn C0 0,200 điểm, chưa tới 1,0.

#### Kết luận chắc đến đâu

- Bỏ bất kỳ seed nào thì kết luận vẫn vậy. Không seed nào có A hơn C1 tới 1,0 điểm; cao nhất là 0,676.
- Nếu bỏ seed 20300130 thì đầu trên của khoảng tin cậy là 1,005, tức vừa chạm mức 1,0. Kết luận vẫn là NO USEFUL GAIN.
- Phần hơn nhỏ của A so với C1 đến từ đúng một bài, 0629. Bỏ bài này thì mức chênh trung bình là −0,012.
- So với C1, A tốt hơn ở 55 bài và kém hơn ở 55 bài.

Số 1,005 và tỷ lệ 55 trên 55 không có trong receipt nào. Hai số này được tính lại từ các lần chạy đã gửi về, bằng chính các hàm của phần mềm chấm điểm.

#### Hợp âm thứ và `min7` được F ghi thành gì (chỉ để mô tả)

Đếm từ các dự đoán đã lưu ở checkpoint cuối, gộp cả 6 seed, chỉ tính những thời điểm có nhãn đúng để so. Phần này không có receipt. Cách đếm theo thời điểm nên số hơi khác bảng điểm ở trên.

| Hợp âm thật | F ghi là (cùng nốt gốc) | C0 | C1 | A |
|---|---|---|---|---|
| `min7`, tức hợp âm thứ có thêm nốt bảy (8,1% thời gian) | hợp âm thứ thường | 57,9% | 53,5% | 66,9% |
| `min7` | `min7`, tức ghi đúng | 11,8% | 16,7% | 5,6% |
| hợp âm thứ thường (15,1% thời gian) | hợp âm thứ thường, tức ghi đúng | 56,8% | 55,2% | 62,3% |

Như vậy, khi học thêm AAM, F hay bỏ mất nốt bảy và ghi thành hợp âm thứ thường nhiều hơn. Các nhãn dùng được của AAM chỉ có hợp âm trưởng, hợp âm thứ và một ít N ([mục 4](#4-nhãn-nào-được-dùng)). Điều đó phù hợp với sự thay đổi này, nhưng thí nghiệm không kiểm tra nguyên nhân.

#### Giới hạn của kết quả

- Đã có năm thí nghiệm trong loạt này dùng đúng 110 bài Billboard dev: F-AUX-v1, F-AUX-v2, F-LEN-v1, F-LEN-v2 và lần này. Vì vậy sự may mắn với riêng các bài này có thể lặp lại. Kết quả không nói gì về bài hát mới.
- Kết quả cũng không cho biết tỷ lệ khác, nhiều AAM hơn hay nhiều bài thật hơn có tốt hơn không.

#### Verifier đã kiểm tra gì

Không có file `result-verification.json`; ghi chép của verifier nằm trong handoff.

- File ZIP, các mã kiểm tra, dữ liệu AAM, việc ghép cặp, thứ tự và số lượng đoạn đã học, tốc độ học và cách chọn checkpoint. Trong ZIP không có dữ liệu đang giữ kín.
- Chấm lại từ nhãn gốc thì ra cùng kết luận. Chỉ điểm về nốt gốc (Root) trên Billboard lệch tối đa 0,058, và không luật nào dùng điểm này.
- Chạy lại 18 checkpoint cuối và 18 checkpoint được chọn trên CPU: lệch 5 trong 10.589.328 thời điểm.

Những gì verifier không kiểm tra được thì xem ở [mục 17](#17-chưa-kiểm-chứng).

#### Bước tiếp theo

Theo luật đã khóa ([mục 9](#9-các-kết-luận-có-thể-có-xét-theo-thứ-tự) và FAAM-D9), không thử tỷ lệ khác, không tải thêm ZIP, không thêm seed và không dùng checkpoint được chọn để cứu kết quả. Không chạy lại t06.

**Việc tiếp theo đã được định sẵn trong mục 6 của bản khóa: một protocol ngắn để chỉnh lại HMM cho F mới, rồi so với F + HMM hiện tại.** F mới là L8 của F-LEN-v1, seed 20280110, mã trạng thái `fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094`. **Việc này chưa được duyệt; cần PhatLavar duyệt riêng.** Cho đến lúc đó, F + HMM hiện tại vẫn là teacher của dự án, và [các điều kiện để thay teacher](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại) vẫn còn nguyên. **Cập nhật ngày 31/12/2026:** protocol đó nay đã có và đã LOCKED by PhatLavar, với ứng viên mới hơn: [T10](T10_TEACHER_REPLACEMENT-VIE.md).
