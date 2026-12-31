# F-LEN-v2: teacher F học 16.000 lượt có hơn 8.000 lượt không?

[English](F_LEN_V2.md)

**Trạng thái (27/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: NO USEFUL GAIN, tức học 16.000 lượt không đủ lợi so với 8.000 lượt. Cách train làm gốc vẫn là L8 (8.000 lượt), và không được nói là F đã học hết mức.** Xem [kết quả](#14-kết-quả-27122026). Protocol LOCKED by PhatLavar ngày 26/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_LEN_V2.md#appendix-a-locked-protocol-v2). Thí nghiệm được thiết kế sau khi đã biết toàn bộ [kết quả F-LEN-v1](F_LEN_V1-VIE.md#12-kết-quả-26122026), trên cùng 110 bài hát.

**Những gì giữ nguyên:** teacher đang dùng vẫn là F + HMM hiện tại. Cách train làm gốc khi thử dữ liệu mới vẫn là L8 (8.000 lượt) của F-LEN-v1. **Cập nhật ngày 30/12/2026:** bộ train chính thức của F nay là bài hát + RWC-Pop, theo [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd); độ dài 8.000 lượt vẫn giữ.

| Mục | Đường dẫn |
|---|---|
| Config | [f-len-v2.json](../../configs/teachers/f-len-v2.json) |
| Notebook | [t05_f_len_16k.ipynb](../../notebooks/teachers/t05_f_len_16k.ipynb), ghim ở tag `exp/f-len-v2` (`94ce7f7`) |
| Kết luận | [verdict.json](../../reports/teachers/f-len-v2/verdict.json); từ Kaggle: [song-check.json](../../reports/teachers/f-len-v2/returned/song-check.json) |
| Receipt | [setup-verification.json](../../reports/teachers/f-len-v2/setup-verification.json) |

## 1. Câu hỏi

F là model nghe nhạc rồi đoán hợp âm. Có hai câu hỏi:

1. **Độ dài. Câu này quyết định cách train làm gốc.** Cho F học 16.000 lượt thì có hơn 8.000 lượt một mức đáng kể không?
2. **Dừng sớm (early stopping). Chỉ để báo cáo.** Nếu dừng train theo một luật định sẵn thì mất bao nhiêu điểm và tiết kiệm được bao nhiêu lượt?

Bài hát, dạng đầu vào, kiến trúc và bộ hợp âm không đổi. Không dùng đoạn ngắn, không dùng AAM.

## 2. Vì sao làm lúc này

- Ở F-LEN-v1, mỗi lần tăng gấp đôi số lượt đều có ích nhưng mức lợi nhỏ dần: từ 2.000 lên 4.000 lượt được thêm 2,26 điểm, từ 4.000 lên 8.000 được thêm 1,61. Nếu cứ nhỏ dần như vậy thì lần gấp đôi tiếp theo được khoảng 1,1 điểm (ước tính).
- Điểm dùng để chọn checkpoint (bản lưu của model) của L8 đứng yên sau lượt 4.800. Tuy vậy, trên Billboard dev, checkpoint cuối lại hơn checkpoint được chọn trung bình 0,35 điểm. Có thể điểm dùng để chọn đã bỏ sót phần tiến bộ về cuối. Cách chọn checkpoint vẫn giữ nguyên, vì đổi lúc này tức là chỉnh luật theo kết quả đã thấy.
- Hiện nay F đã làm một nửa của việc dừng sớm: luôn giữ checkpoint tốt nhất, nhưng không bao giờ ngừng train giữa chừng.

## 3. Hai độ dài

Mỗi nhánh là một lần học liền mạch, không khởi động lại. Tốc độ học là mức F thay đổi sau mỗi lượt, và được giảm dần về cuối. Khi học dài hơn thì các mốc giảm tốc độ học cũng giãn ra theo.

| Nhánh | Số lượt | Tốc độ 1e-4 | Tốc độ 5e-5 | Tốc độ 2,5e-5 | Số lần kiểm tra | Số vòng học qua dữ liệu: GuitarSet / SWD / Billboard |
|---|---|---|---|---|---|---|
| **L8** (cách làm gốc hiện nay, train lại để so sánh) | 8.000 | 1–4.000 | 4.001–6.000 | 6.001–8.000 | 20, mỗi 400 lượt | 43 / 49 / 8 |
| **L16** | 16.000 | 1–8.000 | 8.001–12.000 | 12.001–16.000 | 20, mỗi 800 lượt | 86 / 98 / 16 |

- Cả hai nhánh đều có đúng 20 lần kiểm tra để chọn checkpoint.
- Với cùng một seed (số khởi tạo ngẫu nhiên), hai nhánh bắt đầu giống nhau, và 8.000 lượt đầu của L16 học đúng các bài của L8 theo cùng thứ tự.
- "Học lâu hơn" ở đây gồm cả số lượt lẫn các mốc tốc độ được giãn ra. Thí nghiệm không tách được hai điều này.

**6 seed mới:** 20290110, 20290120, 20290130, 20290140, 20290150, 20290160, tổng cộng 12 lần chạy. Không gộp với seed của F-LEN-v1.

## 4. Dữ liệu dùng và dữ liệu giữ kín

Giống F-LEN-v1. Kết luận dựa trên 110 bài Billboard dev. Checkpoint được chọn bằng GuitarSet người chơi 05 và SWD dev.

**Đây là thêm một lần nữa dùng lại đúng 110 bài đó**, sau F-AUX-v1, F-AUX-v2 và F-LEN-v1. Vì vậy sự may mắn với riêng các bài này có thể lặp lại.

**Không mở dữ liệu nào đang giữ kín:** Billboard `train_hidden`, Billboard test và GuitarSet người chơi 04. Việc tải AAM chưa được phép.

## 5. Cách ra kết luận về độ dài

Thước đo chính là phần trăm thời gian F đoán đúng trọn hợp âm trên Billboard dev, lấy trung bình 6 seed. Các mức dưới đây tính bằng điểm phần trăm. Phép so sánh chính duy nhất là **L16 so với L8**.

| Kiểm tra | Điều kiện |
|---|---|
| E1 | ở checkpoint được chọn, L16 hơn L8 ít nhất 0,5 |
| E2 | khoảng tin cậy 95% của L16 trừ L8 nằm hẳn trên 0 |
| E3 | ở checkpoint **cuối cùng**, L16 hơn L8 ít nhất 0,25 |
| Điều kiện an toàn | bảng ngay dưới, so L16 với L8 |

Lần này bỏ điều kiện "hơn ở cả 6 seed" của F-LEN-v1. Lý do: kể cả khi L16 thật sự hơn 1,0 điểm, điều kiện đó cũng chỉ đạt khoảng 67% số lần, vì mỗi seed dao động khá nhiều.

| Điều kiện an toàn, so với L8 | Giới hạn | Khả năng báo động nhầm |
|---|---|---|
| điểm trên GuitarSet, điểm trên SWD | mỗi bộ không kém quá 1,0 | khoảng 0% |
| khả năng nhận ra `maj`, `min` | mỗi loại không kém quá 3,0 | khoảng 0% |
| khả năng nhận ra hợp âm 7 | không kém quá 1,0 | 31% |
| điểm trên các đoạn 7/maj7/min7 | không kém quá 1,0 | 15% |
| khả năng nhận ra chỗ không có hợp âm (N), ở checkpoint được chọn | không kém quá 3,0 | 18% |
| khả năng nhận ra N, ở checkpoint cuối | không kém quá 3,0 | 4% |
| thời gian có hợp âm mà F lại nói "không có" | không nhiều hơn quá 1,0 | khoảng 0% |

"Báo động nhầm" là trường hợp điều kiện không đạt chỉ vì dao động ngẫu nhiên, dù L16 và L8 thật ra ngang nhau. Gộp lại thì khoảng 45%. Điều này ít đáng ngại hơn vẻ ngoài: khi hai nhánh ngang nhau thì đằng nào L8 cũng được giữ. Nếu L16 thật sự tốt hơn thì khả năng nhận ra hợp âm 7 có lẽ cũng tăng, nên chủ yếu chỉ còn rủi ro ở phần N, khoảng 20%.

| Kết luận, xét theo thứ tự | Khi nào | Cách train làm gốc |
|---|---|---|
| INVALID (không hợp lệ) | mã kiểm tra lệch, các lần chạy không ghép cặp được, có số bị lỗi, hoặc thiếu lần chạy | chưa có kết luận; vẫn giữ L8 của F-LEN-v1 |
| LONGER IS WORSE (học lâu hơn lại kém đi) | L16 kém L8 từ 0,5 điểm | L8 |
| **LONGER HELPS (học lâu hơn có ích)** | E1, E2, E3 và mọi điều kiện an toàn đều đạt | **L16**, vẫn kèm ghi chú "chưa chứng minh được là đã học hết mức" |
| NOT ADOPTED: GUARD (không dùng, vì một điều kiện an toàn) | E1–E3 đạt nhưng một điều kiện an toàn không đạt | L8. Phải nêu rõ điều kiện nào và khả năng báo động nhầm của nó. Không được gọi L16 là có hại nếu chỉ các mục hợp âm 7, đoạn 7/maj7/min7 hoặc nhận ra N không đạt |
| NO USEFUL GAIN (không đủ lợi) | mọi trường hợp còn lại | L8. Không nói F đã học hết mức nếu khoảng tin cậy vẫn chạm 0,5 |

**Những gì phép thử này có thể bỏ sót.** Trên thực tế E2 khó đạt hơn E1: L16 cần hơn khoảng 0,65 điểm trong kết quả đo được. Khả năng đạt, chưa tính các điều kiện an toàn:

| L16 thật sự hơn | Đạt E1 | Đạt cả E1 và E2 |
|---|---|---|
| 0 điểm | 3% | 1% |
| 0,5 điểm | 50% | 29% |
| 0,8 điểm | 87% | 71% |
| 1,0 điểm | 97% | 90% |

**Nếu L16 thật sự chỉ hơn khoảng 0,5 đến 0,7 điểm thì nhiều khả năng thí nghiệm sẽ bỏ sót.** Khi đó L8 vẫn được giữ làm gốc dù F có thể còn học chưa đủ một chút. Bản khóa coi đây là rủi ro lớn nhất.

Sau khi thấy kết quả thì không thêm seed, không thêm độ dài, không đổi tốc độ học, mức điểm hay luật dừng sớm, và không dùng checkpoint cuối hay checkpoint dừng sớm để cứu kết quả.

## 6. Dừng sớm: chỉ ghi lại, không áp dụng

Mọi lần chạy đều train hết số lượt. Chương trình chỉ ghi lại chỗ luật dừng sớm sẽ dừng và giữ checkpoint mà luật đó sẽ trả về. **Phần này không thể thay đổi kết luận về độ dài.** Nếu lúc chấm điểm không dựng lại được đúng chỗ dừng thì chỉ riêng phần này bị bỏ.

**Luật:** sau lần giảm tốc độ học đầu tiên, nếu 4 lần kiểm tra liên tiếp không có điểm cao mới thì dừng, và trả về checkpoint tốt nhất từ đầu đến lúc đó. Các lần kiểm tra trước khi giảm tốc độ không được tính. Lý do: ở F-LEN-v1, điểm gần như chững lại trước lần giảm tốc độ (39,9 rồi 40,2) nhưng lại tăng sau đó (42,1), nên một luật đơn giản có thể dừng quá sớm. Sớm nhất là dừng ở lần kiểm tra 14 trên 20, tức tiết kiệm nhiều nhất 30%.

Thử luật này trên 18 lần chạy của F-LEN-v1 (điểm mất tính theo điểm dùng để chọn checkpoint):

| Nhánh của F-LEN-v1 | Trung bình dừng ở | Mất trung bình | Seed mất nhiều nhất |
|---|---|---|---|
| C0 | 92% số lượt | 0,32 | 1,09 |
| L4 | 99% số lượt | 0,00 | 0,00 |
| L8 | 88% số lượt | 0,03 | 0,17 |

**Dừng sớm không tự tìm ra độ dài đúng.** Các mốc giảm tốc độ học giãn ra theo số lượt tối đa, nên chỗ dừng cũng dời theo. Luật này chỉ cắt bớt đoạn cuối.

Những gì được đo ở từng nhánh và từng seed:

- **Số lượt đã dùng** cho đến khi dừng, tức phần tiết kiệm được.
- **Điểm mất đi** trên Billboard dev so với checkpoint được chọn khi train hết. Nếu hai bên trả về cùng một checkpoint thì mất đúng 0.
- **Phần mất ngầm:** checkpoint cuối hơn checkpoint dừng sớm bao nhiêu. Số này chỉ để báo cáo, không dùng để quyết định.
- **Các mục trong điều kiện an toàn,** để xem có loại hợp âm nào kém đi không.

| Kết luận về dừng sớm, xét theo thứ tự | Khi nào |
|---|---|
| COSTS POINTS (làm mất điểm) | ở một trong hai nhánh: mất trung bình quá 0,25, hoặc một seed mất quá 1,0, hoặc một mục an toàn vượt giới hạn ở mục 5 |
| SAFE, SAVES LITTLE (an toàn nhưng tiết kiệm ít) | ở một trong hai nhánh: trung bình tiết kiệm chưa tới 10% số lượt |
| **USABLE (dùng được)** | các trường hợp còn lại |

Nếu là USABLE thì luật này cũng chỉ được dùng cho một lần train dài **riêng lẻ**, ví dụ khi train teacher cuối cùng, với số lượt tối đa bằng độ dài làm gốc. Không bao giờ dùng khi so sánh dữ liệu, vì khi đó các nhánh phải học số lượt bằng nhau. Lợi ích thực tế nhỏ: nhiều nhất khoảng 8 phút trong một lần chạy L16 dài 26 phút (ước tính). Và dù cả 6 seed đều không mất điểm, vẫn có thể có tới khoảng 4 trên 10 lần chạy bị mất điểm.

## 7. Kết quả nói được gì

- **LONGER HELPS sẽ cho biết:** học 16.000 lượt, với các mốc tốc độ giãn ra, giúp F tốt hơn đáng kể trên 110 bài này.
- **Kết luận nào cũng không cho biết:** F có tốt hơn trên bài hát mới hay không; phần hơn là nhờ số lượt hay nhờ các mốc tốc độ học; F đã học hết mức ở 16.000 lượt chưa; độ dài nào tốt nhất ở khoảng giữa; giảm tốc độ học dựa theo lúc điểm chững lại có tốt hơn không; hay bất cứ điều gì về AAM, HMM và student.

## 8. Sau khi có kết luận

**Dù kết luận thế nào cũng không thử 32.000 lượt trước AAM.** Bước tiếp theo là soạn protocol cho AAM với độ dài làm gốc ở trên. Protocol đó nay đã được khóa, là [F-AAM-v1](F_AAM_V1-VIE.md) (27/12/2026); thí nghiệm đó đã chạy và đã kiểm chứng: [không đủ lợi](F_AAM_V1-VIE.md#train-28122026-no-useful-gain) (28/12/2026). Nếu chọn L16 thì mỗi lần chạy với AAM sẽ lâu hơn khoảng 1,6 lần.

**Teacher F + HMM hiện tại không thay đổi.** Muốn thay thì vẫn cần đủ [ba điều kiện của F-LEN-v1](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại). Model đại diện được định trước từ bây giờ để sau này không ai chọn bản may mắn nhất: L16 với seed 20290110 nếu L16 được chọn, nếu không thì vẫn là L8 của F-LEN-v1 với seed 20280110.

## 9. Chi phí và khi nào phải dừng

- **Chi phí (ước tính):** một phiên GPU, khoảng 4,2 giờ GPU cho 12 lần chạy và khoảng 1 giờ để chuẩn bị và xuất kết quả. Ở F-LEN-v1, mỗi lần chạy L8 mất trung bình 958 giây; L16 có lẽ mất khoảng 1.570 giây.
- **Giới hạn cứng:** 45 phút mỗi lần chạy, tổng 6 giờ GPU, tính cả các lần chạy bị dừng. Mức này đủ để làm lại hai seed.
- **Phải dừng** khi mã kiểm tra không khớp, bước kiểm tra dữ liệu bài hát không đạt, train sinh ra số lỗi, các lần chạy không ghép cặp được, hoặc chạm giới hạn thời gian.
- Các lần chạy đi theo từng seed (L8 rồi L16). Nếu một lần chạy bị dừng thì **cả seed đang dở phải làm lại từ đầu**. Thiếu lần chạy thì không có kết luận.

## 10. Việc PhatLavar cần làm

**Đã làm xong ngày 27/12/2026; không chạy lại t05.** Phần dưới giữ lại để tra cứu.

1. Tạo một notebook Kaggle mới ở chế độ **private** bằng cách import [t05_f_len_16k.ipynb](../../notebooks/teachers/t05_f_len_16k.ipynb).
2. Bật Internet và chọn một GPU T4. **Không gắn gì** và không tải lên gì. Nếu có gắn kết quả của thí nghiệm cũ thì notebook sẽ bỏ qua.
3. Chạy mọi cell từ trên xuống. Notebook chỉ in tiến độ và thời gian còn lại, không in điểm.
4. Tải `f-len-v2-results.zip` về và đặt vào `runs/imports/`.

Không cần nghe hay kiểm tra bằng tay bước nào.

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy hoặc phiên Kaggle bị dừng:**

1. Chạy cell xuất kết quả. Cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi. Tải file ZIP chưa đủ về và gửi thông báo lỗi.
2. Ở phiên sau, gắn file ZIP đó và chọn đúng loại GPU cũ.
3. Ghi nguyên nhân cho seed đang dở vào `RESTART_CAUSE`, ví dụ `{20290120: "Kaggle session ended"}`.
4. Chạy lại mọi cell. Seed nào đã xong cả hai lần chạy thì được giữ lại. Seed đang dở chạy lại từ L8, và thời gian đã dùng vẫn tính vào giới hạn 6 giờ GPU.

Khi đủ 12 lần chạy, kết quả được chấm một lần trên máy bằng lệnh dưới đây, rồi một verifier độc lập chấm lại trước khi diễn giải:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.length_v2 --root <returned>/full --output reports/teachers/f-len-v2/verdict.json
```

## 11. Các quyết định đã khóa

Cả mười quyết định đều được khóa đúng như đề xuất.

| Mã | Quyết định |
|---|---|
| **FLEN2-D1** | Hai nhánh L8 và L16, mỗi nhánh 20 lần kiểm tra |
| **FLEN2-D2** | 6 seed mới |
| **FLEN2-D3** | Điều kiện đạt: hơn trung bình 0,5, khoảng tin cậy trên 0, checkpoint cuối hơn 0,25; bỏ điều kiện "cả 6 seed" |
| **FLEN2-D4** | Giữ nguyên các giới hạn an toàn; nếu chỉ mục hay dao động không đạt thì nói "không dùng", không nói "có hại" |
| **FLEN2-D5** | Không thử 32.000 lượt trước AAM, dù kết quả thế nào |
| **FLEN2-D6** | Luật dừng sớm: 4 lần kiểm tra không có điểm cao mới, tính từ sau lần giảm tốc độ học đầu tiên |
| **FLEN2-D7** | "Dùng được" nghĩa là mất trung bình không quá 0,25, không seed nào mất quá 1,0, và tiết kiệm ít nhất 10%; chỉ cho các lần train dài riêng lẻ |
| **FLEN2-D8** | Tổng giới hạn 6 giờ GPU |
| **FLEN2-D9** | Không mở bài hát nào đang giữ kín |
| **FLEN2-D10** | Model đại diện: L16 với seed 20290110 nếu được chọn, nếu không thì L8 của F-LEN-v1 với seed 20280110 |

## 12. Những chỗ được hiểu cụ thể hơn khi viết code

Người viết code báo là không làm khác bản khóa. Những chỗ bản khóa chưa nói hết đã được ghi rõ trong config trước khi có kết quả. Các điểm chính:

- Giá trị đúng bằng 0,5, 0,25 hoặc đúng bằng một giới hạn an toàn thì tính là đạt. L16 kém L8 đúng 0,5 điểm là LONGER IS WORSE.
- Ở kết luận NO USEFUL GAIN, các điều kiện an toàn không đạt vẫn được liệt kê nhưng không làm đổi kết luận.
- Ở phần dừng sớm, đúng bằng 0,25, 1,0 hay 10% thì chưa bị tính là vi phạm.
- Luật dừng sớm bắt đầu đếm sau lượt 4.000 (L8) hoặc 8.000 (L16). Nếu không dừng, hoặc dừng đúng ở lần kiểm tra cuối, thì tiết kiệm 0%.
- Việc hai nhánh học cùng bài hát trong 8.000 lượt đầu được kiểm tra bằng mã, trước khi train và một lần nữa khi chấm điểm.
- Ở lượt 800 và 4.000, hai nhánh có cách train giống hệt nhau nên phải gần bằng điểm. Tại đó chỉ có điểm GuitarSet và SWD được lưu, không có điểm Billboard.

## 13. Đã kiểm tra những gì trước khi chạy

- **Người viết code, trước khi commit** ([receipt](../../reports/teachers/f-len-v2/setup-verification.json)):
  - Toàn bộ 561 test, 0 lỗi, 2 bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
  - Luật dừng sớm cho đúng 18 chỗ dừng ghi trong bản khóa. Trên CPU, bật hay tắt việc ghi lại dừng sớm thì model học ra giống hệt nhau.
  - Với seed 20280110, code mới chọn đúng các bài mà L8 của F-LEN-v1 đã học. Chấm lại 18 lần chạy của F-LEN-v1 thì ra đúng y hệt `verdict.json` cũ; sau đó phiên chính cũng đã chấm lại và ra kết quả y hệt (không có receipt).
  - Chạy thử: các cell nhận đầu vào, chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 12 lần chạy và bước chấm điểm. Cell chạy chính được thử với một chương trình đóng thế cho việc train.
  - Kiểm tra dữ liệu bài hát trên máy: đạt. Dữ liệu đã xử lý trên máy Windows không trùng mã với bản trên Kaggle của F-LEN-v1; đây chỉ là thông tin báo cáo.
- **Phiên chính, trên commit `94ce7f7`** (theo báo cáo của phiên chính, không có receipt):
  - Toàn bộ 45 file test: 561 test, 0 lỗi, 0 bỏ qua, 529 giây với 5 tiến trình song song.
  - Trên bản clone sạch ở đúng tag, `test_f_len*.py`: 52 test, 0 lỗi.
  - Luật dừng sớm cho kết quả giống một bản khác được viết riêng, trên 18 lần chạy của F-LEN-v1 và 20.000 đường điểm ngẫu nhiên.
  - Kiểm tra cấu trúc repo đạt; mọi mã trong receipt đều khớp.

### CHƯA kiểm chứng

Danh sách này có từ trước khi chạy. Danh sách hiện tại nằm ở [mục 14](#chưa-kiểm-chứng-sau-khi-chạy).

- Các lần chạy GPU, thời gian và bộ nhớ; thời gian chạy và điểm của L16.
- Trên GPU, bật hay tắt việc ghi lại dừng sớm có cho model giống nhau không.
- Kaggle có dựng lại đúng dữ liệu bài hát như trước không.
- Bước chấm điểm trên các lần chạy thật của thí nghiệm này, gồm cả các checkpoint dừng sớm thật.
- Dung lượng file kết quả khi có thêm các checkpoint dừng sớm.
- Giới hạn mỗi phiên Kaggle và số giờ GPU còn lại.

## 14. Kết quả (27/12/2026)

**Kết luận: NO USEFUL GAIN (không đủ lợi). Cách train làm gốc vẫn là L8 (8.000 lượt). Không được nói là F đã học hết mức, vì khoảng tin cậy vẫn chạm mức 0,5 điểm. Teacher F + HMM hiện tại không thay đổi.** Result-verifier đã xác nhận kết luận này.

Cả 12 lần chạy đều xong trên Kaggle, không lần nào bị dừng: tổng 16.149 giây, khoảng 4,5 giờ GPU, trong khi ước tính là 4,2. Mỗi lần chạy L8 mất 991 đến 1.102 giây, L16 mất 1.649 đến 1.721 giây. Bước kiểm tra dữ liệu bài hát đạt, và dữ liệu đã xử lý trùng mã với lần F-LEN-v1 ở cả ba bộ bài hát. File kết quả: `runs/imports/f-len-v2-results.zip`, 510.133.288 byte, sha256 `c19094dc8dfcbf9a7b1beefa26da3d1a1b01c57363b1eae7140df92ed2871808`. Commit chứa kết luận: `928cf7e`.

### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint được chọn (trừ khi ghi khác):

| Thước đo | L8 (8.000 lượt) | L16 (16.000 lượt) |
|---|---|---|
| **Đúng trọn hợp âm, Billboard dev** | 53,84 | 54,08 |
| Đúng trọn hợp âm, Billboard dev, checkpoint cuối | 53,81 | 54,67 |
| Đúng trọn hợp âm, GuitarSet | 26,63 | 27,79 |
| Đúng trọn hợp âm, SWD | 58,06 | 58,86 |
| Nhận ra `maj` (Billboard) | 77,25 | 75,94 |
| Nhận ra `min` (Billboard) | 58,02 | 55,11 |
| Nhận ra hợp âm 7 (Billboard) | 26,03 | 32,10 |
| Đúng trên các đoạn 7/maj7/min7 | 17,51 | 23,97 |
| Nhận ra chỗ không có hợp âm, N | 55,48 | 57,56 |
| Nhận ra N, checkpoint cuối | 57,71 | 60,61 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 0,99 | 1,22 |

### Chênh lệch ở từng seed

Điểm đúng trọn hợp âm trên Billboard dev:

| Seed | L8, được chọn | L16, được chọn | L16 hơn L8, được chọn | L16 hơn L8, cuối | L16 được chọn ở lượt |
|---|---|---|---|---|---|
| 20290110 | 53,65 | 54,94 | +1,295 | +0,770 | 14.400 |
| 20290120 | 54,27 | 54,49 | +0,217 | +1,165 | 7.200 |
| 20290130 | 54,60 | 54,25 | −0,344 | +0,780 | 12.800 |
| 20290140 | 52,40 | 52,31 | −0,088 | +1,306 | 5.600 |
| 20290150 | 54,22 | 54,57 | +0,347 | +0,603 | 10.400 |
| 20290160 | 53,90 | 53,90 | +0,008 | +0,585 | 8.000 |
| **Trung bình** | **53,84** | **54,08** | **+0,239** | **+0,868** | |

### Từng điều kiện

| Điều kiện | Kết quả | |
|---|---|---|
| E1, L16 hơn L8 ít nhất 0,5 | +0,239 | **không đạt** |
| E2, khoảng tin cậy 95% nằm hẳn trên 0 | [−0,335; 0,859] | **không đạt** |
| E3, ở checkpoint cuối, L16 hơn L8 ít nhất 0,25 | +0,868 | đạt |

Cả chín điều kiện an toàn đều đạt, nhưng riêng khả năng nhận ra `min` chỉ còn cách giới hạn 0,09 điểm:

| Điều kiện an toàn, L16 so với L8 | Giới hạn | Trung bình | Còn cách giới hạn | Seed tệ nhất | |
|---|---|---|---|---|---|
| điểm trên GuitarSet | −1,0 | +1,16 | 2,16 | +0,17 | đạt |
| điểm trên SWD | −1,0 | +0,80 | 1,80 | −0,24 | đạt |
| nhận ra `maj` | −3,0 | −1,31 | 1,69 | −2,37 | đạt |
| nhận ra `min` | −3,0 | −2,91 | **0,09** | −10,49 | đạt |
| nhận ra hợp âm 7 | −1,0 | +6,07 | 7,07 | −2,86 | đạt |
| điểm trên các đoạn 7/maj7/min7 | −1,0 | +6,46 | 7,46 | −0,66 | đạt |
| nhận ra N, checkpoint được chọn | −3,0 | +2,08 | 5,08 | −4,00 | đạt |
| nhận ra N, checkpoint cuối | −3,0 | +2,89 | 5,89 | −2,69 | đạt |
| nói "không có hợp âm" nhầm (giới hạn trên) | +1,0 | +0,23 | 0,77 | +0,68 | đạt |

Mức tệ nhất của `min`, −10,49, là ở seed 20290130.

### Kết luận chắc đến đâu

- Bỏ đi bất kỳ một seed nào thì kết luận vẫn giữ nguyên. Bỏ seed 20290110 thì L16 chỉ còn hơn 0,03 điểm.
- Bỏ đi bất kỳ một bài nào thì E2 vẫn không đạt. Bỏ bài ảnh hưởng nhiều nhất (1168) thì L16 chỉ còn hơn 0,07 điểm.
- Không nhánh nào bị cảnh báo học vẹt, tức thuộc lòng bài đã học thay vì giỏi lên.
- Hai nhánh cùng seed chỉ lệch nhau nhiều nhất 0,02 điểm ở lượt 800 và 0,09 điểm ở lượt 4.000 (điểm trên GuitarSet và SWD), dù trọng số không giống hệt nhau.

### Tiến bộ về cuối: chỉ là quan sát

- Ở checkpoint cuối, L16 hơn L8 ở cả 6 seed, trung bình 0,87 điểm (khoảng tính theo seed là 0,55 đến 1,18). Luật đã khóa không cho dùng checkpoint cuối để cứu kết quả, nên kết luận không đổi.
- Điểm dùng để chọn checkpoint (trên GuitarSet và SWD) đã chọn bản của L16 từ khá sớm: có seed ở lượt 5.600, 7.200 và 8.000. Trên Billboard dev, checkpoint cuối của L16 hơn checkpoint được chọn 0,60 điểm.
- Với L8 thì khoảng cách này không ổn định: lần này gần như bằng 0 (checkpoint được chọn hơn checkpoint cuối 0,03 điểm), còn ở F-LEN-v1 thì checkpoint cuối hơn 0,35 điểm.
- Ở checkpoint cuối, L16 cũng nhận ra `min` kém hơn L8: 51,60 so với 55,66. Luật đã khóa chỉ xét `min` ở checkpoint được chọn.

Thí nghiệm này không cho biết vì sao có khoảng cách đó.

### F nhận ra từng loại hợp âm đến đâu

Billboard dev, phần trăm, trung bình 6 seed. Cột "Số giây" là tổng thời gian loại hợp âm đó thật sự xuất hiện trong 110 bài:

| Loại hợp âm | Số giây | L8, được chọn | L16, được chọn | L8, cuối | L16, cuối |
|---|---|---|---|---|---|
| `maj` | 11.929,9 | 77,25 | 75,94 | 76,92 | 75,79 |
| `min` | 3.191,2 | 58,02 | 55,11 | 55,66 | 51,60 |
| `7` | 2.084,6 | 26,03 | 32,10 | 27,75 | 34,23 |
| `min7` | 1.724,1 | 11,45 | 19,53 | 13,75 | 29,26 |
| `maj7` | 425,2 | 0,29 | 2,10 | 0,36 | 4,57 |
| `hdim7` | 13,5 | 7,05 | 8,98 | 8,07 | 8,85 |

- Tám loại còn lại (dim, aug, sus2, sus4, maj6, min6, minmaj7, dim7) bằng 0 ở checkpoint được chọn trong mọi lần chạy.
- `hdim7` chỉ xuất hiện 13,5 giây trong toàn bộ 110 bài, nên không rút ra được điều gì.

### L16 học lên như thế nào

Điểm trung bình trên GuitarSet và SWD dev, 6 seed. Loss là mức sai khi học, càng thấp càng tốt:

| Lượt | 4.000 | 5.600 | 7.200 | 8.000 | 8.800 | 9.600 | 11.200 | 12.800 | 14.400 | 16.000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Tốc độ học | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 5e-5 | 5e-5 | 5e-5 | 2,5e-5 | 2,5e-5 | 2,5e-5 |
| Điểm | 40,8 | 41,5 | 42,0 | 42,1 | 42,0 | 42,4 | 42,3 | 42,2 | 42,2 | 42,2 |
| Loss | 1,61 | 1,46 | 1,34 | 1,30 | 1,20 | 1,17 | 1,11 | 1,05 | 1,01 | 0,98 |

Từ lượt 8.000 trở đi, điểm chỉ nằm trong khoảng 42,0 đến 42,4, trong khi loss vẫn giảm. Trong lúc train, notebook không chấm điểm trên Billboard dev.

### Dừng sớm (chỉ để báo cáo)

**Kết quả: SAFE, SAVES LITTLE (an toàn nhưng tiết kiệm ít). Luật dừng sớm chưa được phép dùng.** Phần này không ảnh hưởng đến kết luận về độ dài.

| Mục, trung bình 6 seed | L8 | L16 | Giới hạn |
|---|---|---|---|
| Số lượt tiết kiệm được | **7,5%** | 21,7% | ít nhất 10% |
| Điểm mất đi khi dừng sớm | +0,09 | −0,12 | nhiều nhất 0,25 |
| Điểm mất đi ở seed tệ nhất | +0,54 | 0,00 | nhiều nhất 1,0 |
| Phần mất ngầm: checkpoint cuối hơn checkpoint dừng sớm | +0,06 | +0,48 | chỉ báo cáo |

- Số âm nghĩa là dừng sớm lại được điểm cao hơn.
- Trong 10 trên 12 lần chạy, dừng sớm trả về đúng checkpoint mà train hết cũng chọn. Hai lần khác là L8 với seed 20290110 và L16 với seed 20290130.
- **Kết quả này dễ đổi.** Ở L8, khả năng nhận ra hợp âm 7 giảm trung bình 0,88 điểm, sát giới hạn 1,0, và toàn bộ mức giảm đến từ một seed (20290110). Bỏ bất kỳ seed nào trong năm seed còn lại thì kết quả thành COSTS POINTS (làm mất điểm). Không trường hợp nào ra USABLE (dùng được).

### Giới hạn

- 110 bài này đã được dùng nhiều lần, và lần này lại dùng thêm một lần nữa. Kết quả không nói gì về bài hát mới.
- Không tách được phần do số lượt và phần do các mốc tốc độ học giãn ra.
- Không chứng minh F đã học hết mức ở 8.000 hay 16.000 lượt, và không cho biết độ dài nào tốt nhất ở khoảng giữa.
- Nếu L16 thật sự chỉ hơn khoảng 0,5 đến 0,7 điểm thì nhiều khả năng thí nghiệm này đã bỏ sót ([mục 5](#5-cách-ra-kết-luận-về-độ-dài)).

### CHƯA kiểm chứng sau khi chạy

- Train lại trên GPU để xem có ra cùng kết quả không.
- Trọng số khởi đầu.
- Dữ liệu bài hát được dựng trên Kaggle: mã trùng với lần F-LEN-v1, nhưng verifier không tự dựng lại.
- Nhật ký của phiên Kaggle.
- Trên GPU, bật hay tắt việc ghi lại dừng sớm có cho model giống nhau không; việc này mới kiểm tra trên CPU.
- Không có `result-verification.json`; kết quả kiểm tra nằm trong ghi chú bàn giao của verifier. Verifier đã làm những việc sau:
  - Kiểm tra file ZIP, việc ghép cặp, thứ tự bài hát, 20 lần kiểm tra, tốc độ học và việc chọn checkpoint.
  - Chấm lại từ nhãn gốc. Chỉ điểm nhận ra nốt gốc (Root) trên Billboard lệch so với `verdict.json`, nhiều nhất 0,058, và điểm này không nằm trong điều kiện nào.
  - Kiểm tra các chỗ dừng sớm, rồi chạy lại 12 checkpoint được chọn và 2 checkpoint dừng sớm trên CPU: không lệch thời điểm nào trong 4.118.072.

### Bước tiếp theo

Theo điều đã khóa (FLEN2-D5), không thử 32.000 lượt trước AAM. Thí nghiệm này cũng không được thêm seed, thêm độ dài, đổi tốc độ học, mức điểm hay luật dừng sớm.

**Đã làm tiếp ngày 27/12/2026:** protocol cho AAM, với 8.000 lượt và một nhánh đối chứng train lại, là [F-AAM-v1](F_AAM_V1-VIE.md), LOCKED by PhatLavar và đã viết code. Protocol này định trước là kết luận theo checkpoint cuối, cho mọi nhánh. PhatLavar đã duyệt việc tải AAM (`0001-1000-audio-mixes.zip`, Zenodo 5794629, 14.710.551.938 byte) cho thí nghiệm đó ngày 27/12/2026. Thí nghiệm đã chạy và đã kiểm chứng ngày 28/12/2026: [không đủ lợi](F_AAM_V1-VIE.md#train-28122026-no-useful-gain), nên L8 trên bài hát vẫn là cách train gốc và thôi thử dữ liệu bổ sung cho F. **Cập nhật 28/12/2026:** cùng ngày, PhatLavar cho tìm tiếp dữ liệu train khác cho F ([khảo sát](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-dataset-mới--28-december-2026)).

Model đại diện vẫn là L8 của F-LEN-v1 với seed 20280110, mã sha256 của trọng số `fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094`. [Các điều kiện để thay teacher hiện tại](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại) đều chưa làm. Không mở dữ liệu nào đang giữ kín. **Cập nhật ngày 31/12/2026:** ứng viên này đã được thay, xem [T10](T10_TEACHER_REPLACEMENT-VIE.md).
