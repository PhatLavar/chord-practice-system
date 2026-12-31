# F-LEN-v1: teacher F cần học bao lâu trên các bài hát hiện có?

[English](F_LEN_V1.md)

**Trạng thái (26/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: LONGER HELPS, STILL IMPROVING, tức học lâu hơn có ích và vẫn còn tăng. Cách train làm gốc khi thử dữ liệu mới sau này là L8 (8.000 lượt), kèm ghi chú "chưa chứng minh được là đã học hết mức". Teacher F + HMM hiện tại không thay đổi.** Xem [kết quả](#12-kết-quả-26122026). Protocol LOCKED by PhatLavar ngày 26/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_LEN_V1.md#appendix-a-locked-protocol-v1). Thí nghiệm được thiết kế sau khi đã biết kết quả F-AUX. **Cập nhật ngày 30/12/2026:** bộ train chính thức của F nay là bài hát + RWC-Pop, theo [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd); độ dài 8.000 lượt vẫn giữ.

| Mục | Đường dẫn |
|---|---|
| Config | [f-len-v1.json](../../configs/teachers/f-len-v1.json) |
| Notebook | [t04_f_len.ipynb](../../notebooks/teachers/t04_f_len.ipynb), ghim ở tag `exp/f-len-v1` (`ce12cf3`) |
| Kết luận | [verdict.json](../../reports/teachers/f-len-v1/verdict.json); từ Kaggle: [song-check.json](../../reports/teachers/f-len-v1/returned/song-check.json) |
| Receipt | [setup-verification.json](../../reports/teachers/f-len-v1/setup-verification.json) |

## 1. Câu hỏi

F là model nghe nhạc rồi đoán hợp âm. Vẫn với các bài hát đang có, nếu cho F học lâu hơn thì F có giỏi lên đáng kể không, và đến mức nào thì học thêm gần như không còn ích gì?

Cần biết điều này trước khi thử dữ liệu mới như AAM. Nếu F hiện tại chưa học đủ, một lần thử sau có thể khiến ta tưởng dữ liệu mới giúp ích, trong khi thật ra chỉ là nhờ học nhiều hơn. Thí nghiệm này không đổi bài hát, dạng đầu vào, kiến trúc hay bộ hợp âm, và không dùng đoạn ngắn nào.

## 2. Vì sao làm lúc này

[F-AUX-v2](F_AUX_V2-VIE.md#11-kết-quả-25122026) có kết luận SCHEDULE, và bước sau của kết luận đó là thử train lâu hơn bằng bài hát. Bảng dưới là quá trình học ở lần đó, trung bình 6 seed. C0 là cách train hiện tại; S là nhánh được học thêm 500 lượt và có một lần khởi động lại.

- **Điểm** là phần trăm thời gian đoán đúng trọn hợp âm trên GuitarSet và SWD dev, càng cao càng tốt.
- **Loss** là mức sai khi học, càng thấp càng tốt.
- **Tốc độ học** là mức F thay đổi sau mỗi lượt. Tốc độ này được giảm dần về cuối.

| Lượt học | Tốc độ học | Điểm C0 | Loss C0 | Điểm S | Loss S |
|---|---|---|---|---|---|
| 1.000 | đủ | 34,8 | 2,130 | 36,7 | 1,951 |
| 1.500 | một nửa | 36,4 | 1,991 | 37,9 | 1,849 |
| 1.700 | một phần tư | 37,2 | 1,943 | 38,7 | 1,805 |
| 1.900 | một phần tư | 37,3 | 1,927 | 38,4 | 1,792 |
| 2.000 | một phần tư | 36,7 | 1,949 | 38,0 | 1,817 |

- Từ khoảng lượt 1.700 điểm gần như đứng yên, nhưng lúc đó tốc độ học đã giảm còn một phần tư. Vì vậy chưa thể nói F đã học hết mức.
- S hơn C0 trên Billboard dev, cả ở checkpoint được chọn (+1,00) lẫn checkpoint cuối (+1,08). Bản khóa nhận định rằng C0 có lẽ chưa học đủ.

## 3. Ba độ dài

Mỗi nhánh là một lần học liền mạch, không khởi động lại. Khi học dài hơn thì các mốc giảm tốc độ học cũng giãn ra theo.

| Nhánh | Số lượt | Tốc độ 1e-4 | Tốc độ 5e-5 | Tốc độ 2,5e-5 | Số lần kiểm tra |
|---|---|---|---|---|---|
| **C0** (cách hiện tại) | 2.000 | 1–1.000 | 1.001–1.500 | 1.501–2.000 | 20, mỗi 100 lượt |
| **L4** | 4.000 | 1–2.000 | 2.001–3.000 | 3.001–4.000 | 20, mỗi 200 lượt |
| **L8** | 8.000 | 1–4.000 | 4.001–6.000 | 6.001–8.000 | 20, mỗi 400 lượt |

- Nhánh nào cũng có đúng 20 lần kiểm tra để chọn checkpoint (bản lưu của model). Học lâu hơn không có nghĩa là được chọn nhiều lần hơn.
- Với cùng một seed (số khởi tạo ngẫu nhiên), ba nhánh bắt đầu giống nhau và nhận cùng các bài theo cùng thứ tự, cho đến khi nhánh ngắn hơn dừng.
- "Học lâu hơn" ở đây gồm cả số lượt lẫn các mốc tốc độ được giãn ra. Thí nghiệm không tách được hai điều này.
- **FLEN-D2:** không dùng nhánh S. Ở S, việc khởi động lại và việc học thêm lượt không được tách riêng, và thí nghiệm này không trả lời câu hỏi đó.

**6 seed mới:** 20280110, 20280120, 20280130, 20280140, 20280150, 20280160, tổng cộng 18 lần chạy. C0 cũng được train lại với các seed này; không gộp seed của những lần trước.

## 4. Dữ liệu dùng và dữ liệu giữ kín

Giống [F-AUX-v2](F_AUX_V2-VIE.md#3-dữ-liệu-và-nhãn-không-có-hợp-âm) nhưng không có các đoạn ngắn. Kết luận dựa trên 110 bài Billboard dev. Checkpoint được chọn bằng GuitarSet người chơi 05 và SWD dev.

**FLEN-D7: không mở dữ liệu nào đang giữ kín.** Billboard `train_hidden`, Billboard test và GuitarSet người chơi 04 vẫn được giữ kín.

## 5. Cách ra kết luận

Thước đo chính là phần trăm thời gian F đoán đúng trọn hợp âm trên Billboard dev, lấy trung bình 6 seed. Các mức dưới đây tính bằng điểm phần trăm. Thứ tự xét đã được định trước; không được cứ thấy nhánh nào điểm cao nhất thì chọn.

**Bước 1: so L4 với C0.** Phải đạt tất cả:

| Kiểm tra | Điều kiện |
|---|---|
| E1 | L4 hơn C0 ít nhất 1,0, và hơn ở cả 6 seed |
| E2 | khoảng tin cậy 95% của L4 trừ C0 nằm hẳn trên 0 |
| E3 | ở checkpoint **cuối cùng**, L4 hơn C0 ít nhất 0,5 |
| Điều kiện an toàn | bảng ngay dưới, so L4 với C0 |

**Bước 2, chỉ khi bước 1 đạt: so L8 với L4.** L8 chỉ được chọn thay L4 nếu hơn ít nhất 0,5 điểm và cũng đạt các điều kiện an toàn so với C0.

| Điều kiện an toàn, so với C0 | Giới hạn |
|---|---|
| điểm trên GuitarSet, điểm trên SWD | mỗi bộ không kém quá 1,0 |
| khả năng nhận ra `maj`, `min` | mỗi loại không kém quá 3,0 |
| khả năng nhận ra hợp âm 7, điểm trên các đoạn 7/maj7/min7 | mỗi mục không kém quá 1,0 |
| khả năng nhận ra chỗ không có hợp âm (N), ở checkpoint được chọn và checkpoint cuối | mỗi mục không kém quá 3,0 |
| thời gian có hợp âm mà F lại nói "không có" | không nhiều hơn quá 1,0 |

| Kết luận, xét theo thứ tự | Khi nào | Cách train làm gốc khi thử AAM |
|---|---|---|
| INVALID (không hợp lệ) | mã kiểm tra lệch, các lần chạy không ghép cặp được, có số bị lỗi, hoặc thiếu lần chạy | chưa có kết luận |
| HARM (có hại) | L4 kém C0 từ 1,0 điểm, hoặc L4 không đạt một điều kiện an toàn | C0 |
| **LONGER HELPS, FLAT (học lâu hơn có ích, rồi chững lại)** | bước 1 đạt, L8 hơn L4 chưa tới 0,5 | **L4** |
| **LONGER HELPS, STILL IMPROVING (có ích và vẫn còn tăng)** | bước 1 đạt, L8 hơn L4 ít nhất 0,5, L8 an toàn | **L8**, kèm ghi chú "chưa chứng minh được là đã học hết mức" |
| LONGER HELPS, L8 UNSAFE (có ích, nhưng L8 không an toàn) | bước 1 đạt, L8 hơn L4 ít nhất 0,5, nhưng L8 không đạt một điều kiện an toàn | L4 |
| LATE GAIN (chỉ có ích khi rất dài) | bước 1 không đạt, nhưng L8 so với C0 đạt E1–E3 và mọi điều kiện an toàn | C0; đây chỉ là gợi ý, để PhatLavar quyết định |
| NO USEFUL GAIN (không đủ lợi) | mọi trường hợp còn lại | C0; ghi lại khoảng tin cậy, và không nói F đã học hết mức nếu khoảng đó vẫn chạm 1,0 |

"Chững lại" chỉ có nghĩa là tăng gấp đôi từ 4.000 lượt thêm chưa tới 0,5 điểm trên các bài này.

**Cảnh báo học vẹt (chỉ để báo cáo):** được nêu ra khi checkpoint cuối kém checkpoint được chọn từ 1,0 điểm trên Billboard dev, trong khi loss vẫn giảm. Khi đó F có thể đang thuộc lòng bài đã học thay vì giỏi lên.

Sau khi thấy kết quả thì không thêm seed, không thêm độ dài, không đổi tốc độ học hay mức điểm. Muốn học quá 8.000 lượt thì cần protocol mới.

## 6. Nếu đạt thì nói được gì

- **Nói được:** học lâu hơn, với các mốc tốc độ giãn ra, giúp F tốt hơn đáng kể trên 110 bài này.
- **Không nói được:** F có tốt hơn trên bài hát mới hay không. 110 bài này đã được dùng nhiều lần, và đã ba lần gợi ra hướng thử tiếp, kể cả lần này.
- **Cũng không cho biết:** phần hơn là nhờ số lượt hay nhờ các mốc tốc độ học, vì sao S lần trước tốt hơn, độ dài nào tốt nhất ở khoảng giữa các mức đã thử, hay bất cứ điều gì về AAM, HMM và student.

Bản khóa nêu rõ rủi ro lớn nhất: nếu mức hơn thật sự chỉ quanh 1,0 điểm thì đạt hay không gần như tung đồng xu. Khi đó C0 vẫn được giữ làm gốc dù F có thể còn học chưa đủ một chút.

## 7. Sau khi có kết luận: AAM và teacher hiện tại

**AAM.** Bảng ở mục 5 cho biết dùng cách train nào làm gốc. Muốn thử AAM vẫn cần một protocol riêng, và phải train lại nhánh đối chứng ở độ dài đó. Việc tải AAM chưa được phép.

**Teacher F + HMM hiện tại không thay đổi dù kết quả đạt.** Muốn thay thì cần đủ các việc sau:

1. Kiểm tra trên các bài chưa từng dùng, hoặc PhatLavar quyết định rõ là bỏ qua bước này.
2. Chỉnh lại HMM cho model mới rồi so với F + HMM. (HMM là bước làm mượt, giúp chuỗi hợp âm bớt nhảy lung tung.)
3. PhatLavar quyết định.

Model được dùng sẽ là seed 20280110 của độ dài được chọn. Điều này định trước từ bây giờ để sau này không ai chọn bản may mắn nhất.

## 8. Chi phí và khi nào phải dừng

- **Chi phí:** một phiên GPU, khoảng 3,4 giờ GPU cho 18 lần chạy và khoảng 1 giờ chuẩn bị (ước tính). Mỗi lần chạy: C0 khoảng 500 giây, L4 khoảng 640 giây, L8 khoảng 920 giây; hai số sau là ước tính.
- **Giới hạn cứng:** 45 phút mỗi lần chạy, tổng 5 giờ GPU, tính cả các lần chạy bị dừng.
- **Phải dừng** khi mã kiểm tra không khớp, bước kiểm tra dữ liệu bài hát không đạt, train sinh ra số lỗi, các lần chạy không ghép cặp được, hoặc chạm giới hạn thời gian.
- Các lần chạy đi theo từng seed (C0, L4, L8). Nếu một lần chạy bị dừng thì **cả seed đang dở phải làm lại từ đầu**, để ba nhánh của nó chạy trên cùng một GPU. Thiếu lần chạy thì không có kết luận.

## 9. Việc PhatLavar cần làm

**Đã làm xong ngày 26/12/2026; không chạy lại t04.** Phần dưới giữ lại để tra cứu.

1. Import [t04_f_len.ipynb](../../notebooks/teachers/t04_f_len.ipynb) vào Kaggle.
2. Bật Internet và chọn một GPU T4. **Không gắn gì** và không tải lên gì. Nếu có gắn Dataset hay kết quả F-AUX cũ thì notebook sẽ bỏ qua.
3. Chạy mọi cell từ trên xuống. Notebook chỉ in tiến độ, không in điểm.
4. Tải `f-len-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy bị dừng:**

1. Chạy cell xuất kết quả. Cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi. Tải file ZIP chưa đủ về và gửi thông báo lỗi.
2. Muốn chạy tiếp ở phiên mới thì gắn file ZIP đó và chọn đúng loại GPU cũ; loại khác sẽ bị từ chối.
3. Ghi nguyên nhân cho cả seed vào `RESTART_CAUSE`, ví dụ `{20280120: "Kaggle session ended"}`.
4. Chạy lại mọi cell. Seed nào đã xong cả ba lần chạy thì được giữ lại. Seed đang dở chạy lại từ C0, và thời gian đã dùng vẫn tính vào giới hạn 5 giờ GPU.

Khi đủ 18 lần chạy, kết quả được chấm một lần trên máy bằng lệnh dưới đây, rồi một verifier độc lập chấm lại trước khi diễn giải:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.length --root <returned>/full --output reports/teachers/f-len-v1/verdict.json
```

## 10. Những chỗ được hiểu cụ thể hơn khi viết code

Người viết code báo là không làm khác bản khóa. Những chỗ bản khóa chưa nói hết đã được ghi rõ trong config trước khi có kết quả:

- Việc ba nhánh nhận cùng bài hát được kiểm tra bằng mã ở lượt 2.000 (cả ba nhánh) và lượt 4.000 (L4 và L8), trước khi train và một lần nữa khi chấm điểm.
- Cả 18 lần chạy phải dùng cùng config, code, phiên bản thư viện, dữ liệu bài hát đã xử lý và loại GPU, kể cả khi chia ra nhiều phiên.
- Giá trị đúng bằng giới hạn an toàn thì tính là đạt. L4 kém C0 đúng 1,0 điểm là HARM. L8 hơn L4 đúng 0,5 điểm được tính là vẫn còn tăng.
- HARM được xét trước tiên: nếu L4 có hại thì dừng ở đó, dù L8 có vẻ tốt.
- LATE GAIN dùng cùng các mức như bước 1, nhưng so L8 với C0.
- **Điểm ở lượt 800:** bản khóa muốn xem điểm của ba nhánh ở lượt này, lúc chúng còn gần như giống nhau. Tại đó chỉ có điểm GuitarSet và SWD được lưu, không có điểm Billboard.
- Lần này không có đoạn ngắn, nên bước so khớp 20 đoạn được thay bằng việc tính lại mức chuẩn hóa của F trên các bài train và so với số đã lưu. Dữ liệu bài hát có giống hệt lần F-AUX-v2 không thì chỉ báo cáo, không dùng để chặn.

## 11. Đã kiểm tra những gì trước khi chạy

- **Người viết code, trước khi commit:** toàn bộ 527 test, 0 lỗi, 2 bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
- **So với lần trước:** với seed 20270110, C0 trong code mới chọn đúng các bài mà F-AUX-v2 đã ghi lại; L4 và L8 cũng trùng đến lượt 2.000.
- **Chạy thử:** các cell nhận đầu vào, chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 18 lần chạy và bước chấm điểm. Cell chạy chính được thử với một chương trình đóng thế cho việc train, gồm cả tình huống làm lại nguyên một seed.
- **Kiểm tra dữ liệu bài hát trên máy:** đạt. Dữ liệu đã xử lý trên máy Windows không trùng mã với bản trên Kaggle của F-AUX-v2; đây chỉ là thông tin báo cáo.
- **Phiên chính, trên commit `ce12cf3`** (theo báo cáo của phiên chính, không có receipt):
  - Trên bản clone sạch ở đúng tag: `test_f_len` 26 test.
  - Trên thư mục làm việc chính: `test_f_len` 26, `test_matrix_f_len` 5, `test_notebook_setup` 7, `test_f_aux_v2` 18 test.
  - Tất cả đều không lỗi, không bỏ qua; kiểm tra cấu trúc repo đạt.
  - File `confirm.py` đã được sắp xếp lại để dùng chung, nên bước chấm điểm của nó được chạy lại trên 18 lần chạy F-AUX-v2 đã trả về. Kết quả trùng với [verdict.json của F-AUX-v2](../../reports/teachers/f-aux-v2/verdict.json) đã commit ở mọi mục.

### CHƯA kiểm chứng

Danh sách này có từ trước khi chạy. Danh sách hiện tại nằm ở [mục 12](#chưa-kiểm-chứng-sau-khi-chạy).

- Các lần chạy GPU, thời gian và bộ nhớ; thời gian chạy, độ dao động và điểm của L4 và L8.
- Kaggle có dựng lại đúng dữ liệu bài hát như trước không.
- Trên GPU, các nhánh cùng seed có còn gần giống nhau trong phần học chung không.
- Bước chấm điểm trên các lần chạy thật của thí nghiệm này.
- Giới hạn mỗi phiên Kaggle, số giờ GPU còn lại, và kết quả dở dang có còn giữ được khi phiên bị dừng không.
- Việc tìm các lần train dài trước đây có đủ không: một số dòng dài trong `BASELINE_AND_CORPUS_PLAN.md` bị cắt khi tìm.

## 12. Kết quả (26/12/2026)

**Kết luận: LONGER HELPS, STILL IMPROVING (học lâu hơn có ích và vẫn còn tăng). Cách train làm gốc khi thử dữ liệu mới sau này là L8 (8.000 lượt), kèm ghi chú "chưa chứng minh được là đã học hết mức". Teacher F + HMM hiện tại không thay đổi.** Result-verifier đã xác nhận kết luận này.

Cả 18 lần chạy đều xong trên Kaggle, không lần nào bị dừng: lần lâu nhất 965 giây, tổng 12.642 giây. Bước kiểm tra dữ liệu bài hát đạt, và dữ liệu đã xử lý trùng mã với lần F-AUX-v2 ở cả ba bộ bài hát. File kết quả: `runs/imports/f-len-v1-results.zip`, 597.951.949 byte, sha256 `fbe1b25649fcc84d6e7a4b593cb5481880f43ff1f34b7ffdd0d80cf842818c3b`. Commit chứa kết luận: `d4a6882`.

### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint được chọn (trừ khi ghi khác):

| Thước đo | C0 (2.000 lượt) | L4 (4.000 lượt) | L8 (8.000 lượt) |
|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev** | 49,62 | 51,87 | 53,48 |
| Đúng trọn hợp âm, Billboard dev, checkpoint cuối | 49,85 | 52,04 | 53,83 |
| Đúng trọn hợp âm, GuitarSet | 24,96 | 25,79 | 26,52 |
| Đúng trọn hợp âm, SWD | 49,95 | 54,80 | 58,41 |
| Nhận ra `maj` (Billboard) | 77,30 | 77,67 | 77,05 |
| Nhận ra `min` (Billboard) | 50,62 | 55,92 | 57,56 |
| Nhận ra hợp âm 7 (Billboard) | 4,78 | 15,26 | 26,75 |
| Đúng trên các đoạn 7/maj7/min7 | 2,42 | 8,58 | 17,01 |
| Nhận ra chỗ không có hợp âm, N | 50,08 | 52,66 | 53,59 |
| Nhận ra N, checkpoint cuối | 50,72 | 55,24 | 57,94 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 0,83 | 0,83 | 0,93 |

### Chênh lệch ở từng seed

Điểm đúng trọn hợp âm trên Billboard dev:

| Seed | L4 hơn C0 | L8 hơn L4 | L8 hơn C0 |
|---|---|---|---|
| 20280110 | +2,148 | +2,668 | +4,815 |
| 20280120 | +1,661 | +1,189 | +2,850 |
| 20280130 | +2,022 | +1,663 | +3,685 |
| 20280140 | +2,920 | +0,732 | +3,652 |
| 20280150 | +2,203 | +1,469 | +3,672 |
| 20280160 | +2,591 | +1,945 | +4,535 |
| **Trung bình** | **+2,257** | **+1,611** | **+3,868** |

### Từng điều kiện

| Điều kiện | Kết quả | |
|---|---|---|
| E1, L4 hơn C0 ít nhất 1,0, cả 6 seed đều hơn | +2,257, cả 6 seed đều hơn | đạt |
| E2, khoảng 95% của L4 trừ C0 nằm trên 0 | [1,660; 2,908] | đạt |
| E3, ở checkpoint cuối, L4 hơn C0 ít nhất 0,5 | +2,187 | đạt |
| **Bước 1** | mọi kiểm tra và mọi điều kiện an toàn của L4 | **đạt** |
| **Bước 2**, L8 hơn L4 ít nhất 0,5 | +1,611 | **đạt mức**, mọi điều kiện an toàn của L8 đều đạt |

| Điều kiện an toàn, so với C0 | Giới hạn | L4 | L8 | |
|---|---|---|---|---|
| điểm trên GuitarSet | −1,0 | +0,83 | +1,56 | đạt |
| điểm trên SWD | −1,0 | +4,85 | +8,46 | đạt |
| nhận ra `maj` | −3,0 | +0,37 | −0,25 | đạt |
| nhận ra `min` | −3,0 | +5,30 | +6,93 | đạt |
| nhận ra hợp âm 7 | −1,0 | +10,48 | +21,98 | đạt |
| điểm trên các đoạn 7/maj7/min7 | −1,0 | +6,16 | +14,59 | đạt |
| nhận ra N, checkpoint được chọn | −3,0 | +2,58 | +3,51 | đạt |
| nhận ra N, checkpoint cuối | −3,0 | +4,52 | +7,23 | đạt |
| nói "không có hợp âm" nhầm (giới hạn trên) | +1,0 | +0,003 | +0,098 | đạt |

### Kết luận chắc đến đâu

- Bỏ đi bất kỳ một seed nào thì kết luận vẫn giữ nguyên.
- Theo số đếm của verifier, phải bỏ 23 bài có lợi nhất thì mức L4 hơn C0 mới xuống dưới 1,0, và 15 bài thì mức L8 hơn L4 mới xuống dưới 0,5. Bỏ riêng bài ảnh hưởng nhiều nhất (0533) thì hai mức này vẫn là +2,125 và +1,450.
- Không nhánh nào bị cảnh báo học vẹt.
- Ở lượt 800, ba nhánh cùng seed chỉ lệch nhau nhiều nhất 0,04 điểm trên GuitarSet và SWD, dù trọng số không giống hệt nhau.

### F nhận ra từng loại hợp âm đến đâu

Billboard dev, phần trăm, trung bình 6 seed. Cột "Số giây" là tổng thời gian loại hợp âm đó thật sự xuất hiện trong 110 bài:

| Loại hợp âm | Số giây | C0 | L4 | L8 |
|---|---|---|---|---|
| `maj` | 11.929,9 | 77,30 | 77,67 | 77,05 |
| `min` | 3.191,2 | 50,62 | 55,92 | 57,56 |
| `7` | 2.084,6 | 4,78 | 15,26 | 26,75 |
| `min7` | 1.724,1 | 0,17 | 2,62 | 9,34 |
| `maj7` | 425,2 | 0,00 | 0,04 | 0,38 |
| `hdim7` | 13,5 | 0,23 | 1,37 | 8,43 |

- `min7` tăng lên 9,34. `maj7` vẫn chỉ 0,38. Tám loại còn lại (dim, aug, sus2, sus4, maj6, min6, minmaj7, dim7) bằng 0 ở mọi lần chạy.
- `hdim7` đạt 8,43%, nhưng loại này chỉ xuất hiện 13,5 giây trong toàn bộ 110 bài, nên không rút ra được điều gì.

### Điểm yếu: khả năng nhận ra N dao động giữa các seed

Chênh lệch so với C0, tính bằng điểm:

| Seed | L4, được chọn | L4, cuối | L8, được chọn | L8, cuối |
|---|---|---|---|---|
| 20280110 | −5,74 | −0,34 | +6,38 | +3,69 |
| 20280120 | +2,70 | +6,32 | +7,75 | +10,95 |
| 20280130 | +2,89 | +7,69 | +0,40 | +4,45 |
| 20280140 | +7,12 | +5,98 | +2,07 | +4,97 |
| 20280150 | +5,42 | +0,38 | −4,39 | +8,61 |
| 20280160 | +3,11 | +7,09 | +8,83 | +10,68 |
| **Trung bình** | **+2,58** | **+4,52** | **+3,51** | **+7,23** |

Có hai seed kém C0 quá 3 điểm ở checkpoint được chọn: L4 với seed 20280110 và L8 với seed 20280150. Ở checkpoint cuối thì cả hai đều không kém quá mức đó. Điều kiện an toàn tính theo trung bình nên vẫn đạt.

### L8 học lên như thế nào

Điểm trung bình trên GuitarSet và SWD dev, 6 seed:

| Lượt | 2.000 | 3.200 | 4.000 | 4.400 | 4.800 | 5.200 | 6.000 | 6.800 | 7.600 | 8.000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Tốc độ học | 1e-4 | 1e-4 | 1e-4 | 5e-5 | 5e-5 | 5e-5 | 5e-5 | 2,5e-5 | 2,5e-5 | 2,5e-5 |
| Điểm | 38,0 | 39,9 | 40,2 | 41,2 | **42,1** | 41,6 | 41,6 | 41,8 | 42,0 | 41,8 |

Điểm tăng đến lượt 4.800, tức không lâu sau lần giảm tốc độ học đầu tiên, rồi gần như đứng yên trong phần còn lại, khi tốc độ học đã giảm. Điều này không chứng minh F đã học hết mức, cũng không chứng minh học thêm sẽ có ích.

### Giới hạn

- 110 bài này đã được dùng nhiều lần. Kết quả không nói gì về bài hát mới.
- Không tách được phần nhờ số lượt và phần nhờ các mốc tốc độ học giãn ra.
- Không nói gì về độ dài trên 8.000 lượt hay ở khoảng giữa các mức đã thử.
- **Các thí nghiệm trước:** [F-AUX-v1](F_AUX_V1-VIE.md) và [F-AUX-v2](F_AUX_V2-VIE.md) so sánh dựa trên cách train 2.000 lượt (P và S có thêm 500 lượt học trước). Chưa có gì cho thấy kết quả của chúng cũng đúng với cách train L8. Kết luận của hai thí nghiệm đó vẫn giữ như đã ghi.

### Còn cần gì trước khi một F mới thay teacher hiện tại

Theo mục 6 của bản khóa, tất cả đều chưa làm. **Cập nhật ngày 30/12/2026:** PhatLavar đưa các điều kiện này, kể cả bước HMM, trở lại kế hoạch, [sau lần thử POP909-CL](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026); chưa lên lịch.

1. Kiểm tra trên các bài chưa từng dùng, hoặc PhatLavar quyết định rõ là bỏ qua bước này.
2. Chỉnh lại HMM cho model mới rồi so với F + HMM.
3. PhatLavar quyết định.

Model đại diện là L8 với seed 20280110, checkpoint được chọn ở lượt cuối (8.000), mã sha256 của trọng số `fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094`.

**Cập nhật ngày 31/12/2026: ứng viên này đã được thay.** [T10](T10_TEACHER_REPLACEMENT-VIE.md), LOCKED by PhatLavar, nay quy định cách kiểm tra ba điều kiện trên. Ứng viên là model do kết luận đã kiểm chứng của [F-POP-v1](F_POP_V1-VIE.md) chỉ định: nhánh P của thí nghiệm đó, hoặc nhánh R của F-MIX-v1 với seed 20320110. T10 chưa chạy, nên các điều kiện vẫn chưa đạt.

### CHƯA kiểm chứng sau khi chạy

- Train lại trên GPU để xem có ra cùng kết quả không.
- Trọng số khởi đầu.
- Dữ liệu bài hát được dựng trên Kaggle: mã trùng với lần F-AUX-v2, nhưng verifier không tự dựng lại.
- Không có `result-verification.json`; kết quả kiểm tra nằm trong ghi chú bàn giao của verifier. Verifier đã kiểm tra file ZIP, việc ghép cặp, thứ tự bài hát, 20 lần kiểm tra, tốc độ học và việc chọn checkpoint; chấm lại từ nhãn gốc và ra đúng số trong `verdict.json`; chạy lại 18 checkpoint đã chọn trên CPU (lệch 3 trên 5.294.664 thời điểm).

### Bước tiếp theo

**Đã quyết định ngày 26/12/2026:** việc học quá 8.000 lượt có protocol riêng là [F-LEN-v2](F_LEN_V2-VIE.md), LOCKED by PhatLavar, đã chạy và đã kiểm chứng ngày 27/12/2026. Thí nghiệm đó so 16.000 lượt với 8.000 lượt trên 6 seed mới: [NO USEFUL GAIN (không đủ lợi)](F_LEN_V2-VIE.md#14-kết-quả-27122026), nên L8 vẫn là cách train làm gốc. Kết luận của thí nghiệm này không bị xét lại.

Theo luật đã khóa, thí nghiệm này không được thêm seed, thêm độ dài, đổi tốc độ học hay đổi mức điểm. Chưa cho phép train hay tải gì, kể cả AAM, và không mở dữ liệu đang giữ kín.
