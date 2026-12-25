# F-AUX-v2: cho teacher F học đoạn ngắn trước có thật sự giúp ích không?

[English](F_AUX_V2.md)

**Trạng thái (25/12/2026): đã khóa, đã viết code, đã kiểm tra trên máy, chờ chạy Kaggle. Chưa train gì và chưa có kết quả.** Protocol LOCKED by PhatLavar ngày 25/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_AUX_V2.md#appendix-a-locked-protocol-v2). Đây là bước kiểm tra lại nhánh P của [F-AUX-v1](F_AUX_V1-VIE.md#10-kết-quả-25122026), được thiết kế sau khi đã biết kết quả lần trước.

| Mục | Đường dẫn |
|---|---|
| Config | [f-aux-v2.json](../../configs/teachers/f-aux-v2.json) |
| Notebook | [t03_f_aux_confirm.ipynb](../../notebooks/teachers/t03_f_aux_confirm.ipynb), ghim ở tag `exp/f-aux-v2` (`5202669`) |
| Receipt | [setup-verification.json](../../reports/teachers/f-aux-v2/setup-verification.json) |

## 1. Câu hỏi

F là model nghe nhạc rồi đoán hợp âm. Lần trước, nhánh P cho F học các đoạn ngắn (jazznet và guitar) trước, rồi mới học bài hát. P hơn nhánh đối chứng 1,168 điểm. Nhưng P cũng được học thêm 500 lượt và được khởi động lại giữa chừng, nên chưa biết phần hơn đó đến từ đâu.

Câu hỏi lần này: nếu cho một nhánh khác học đúng số lượt như P, chỉ thay các đoạn ngắn bằng bài hát, thì P có còn hơn không? Nếu còn, phần hơn đến từ chính các đoạn ngắn.

## 2. Ba nhánh và sáu seed

| Nhánh | 500 lượt đầu (mỗi lượt 16 đoạn) | Sau đó | Vai trò |
|---|---|---|---|
| **P** | 12 đoạn jazznet + 4 đoạn guitar | học bài hát như C0 | cách cần kiểm tra, giống hệt lần trước |
| **S** | 16 đoạn bài hát | học bài hát như C0 | đối chứng: cùng lịch học, không có đoạn ngắn |
| **C0** | không có | 2.000 lượt học bài hát | cách train F hiện tại |

Vẫn cần C0, vì P có thể hơn S mà không hơn F hiện tại.

Seed là số khởi tạo ngẫu nhiên; chạy nhiều seed để biết kết quả có phải do may mắn không. Lần này dùng **6 seed mới**: 20270110, 20270120, 20270130, 20270140, 20270150, 20270160, tổng cộng 18 lần chạy. Không gộp với seed của lần trước.

## 3. Dữ liệu và nhãn "không có hợp âm"

Dữ liệu giống [F-AUX-v1](F_AUX_V1-VIE.md#3-dữ-liệu). Kết luận dựa trên 110 bài Billboard dev. Bộ guitar vẫn chỉ dùng cho nghiên cứu nội bộ, vì câu hỏi về quyền sử dụng chưa được trả lời.

**Không mở:** Billboard test, Billboard `train_hidden` và GuitarSet người chơi 04. Theo quyết định F-AUX2-D5, không mở dữ liệu nào đang được giữ kín. **PhatLavar chưa đồng ý dùng các bài `train_hidden`, kể cả về nguyên tắc; việc này sẽ được hỏi riêng nếu kết quả đạt.** Phần nói về bước kiểm tra đó trong bản khóa chỉ là đề xuất.

N là nhãn cho những lúc không có hợp âm nào, ví dụ đoạn chỉ có trống. Số nhãn N trong dữ liệu train, đếm từ dữ liệu đã xử lý:

| Nguồn | Nhãn N |
|---|---|
| Billboard train | 0,98 giờ trên 19,3 giờ có nhãn (5,1%), có ở cả 367 bài |
| GuitarSet, SWD, jazznet, guitar | không có |

Checkpoint (bản lưu của model) được chọn bằng GuitarSet và SWD dev, hai bộ này cũng không có N. Vì vậy bước chọn không thấy được nếu F quên N. Các điều kiện G5 bên dưới lo phần này.

## 4. Cách ra kết luận

Thước đo chính là phần trăm thời gian F đoán đúng trọn hợp âm trên Billboard dev, lấy trung bình 6 seed. Các mức dưới đây tính bằng điểm phần trăm:

| Kiểm tra | Điều kiện |
|---|---|
| E1 | P hơn S ít nhất 1,0, và hơn ở cả 6 seed |
| E2 | P hơn C0 ít nhất 1,0 |
| E3 | khoảng tin cậy 95% của P trừ S nằm hẳn trên 0 |
| G1, G2 | điểm trên GuitarSet và trên SWD không kém C0 quá 1,0 |
| G3 | khả năng nhận ra `maj` và `min` không kém C0 quá 3,0 mỗi loại |
| G4 | khả năng nhận ra hợp âm 7, và điểm trên các đoạn 7/maj7/min7, không kém C0 quá 1,0 |
| **G5a** | khả năng nhận ra N ở checkpoint được chọn: không kém **cả S lẫn C0** quá 3,0 |
| **G5b** | như trên, ở checkpoint cuối cùng |
| **G5c** | thời gian có hợp âm mà F lại nói "không có": không nhiều hơn S hay C0 quá 1,0 |

G5c để F không thể đạt bằng cách chỗ nào cũng nói "không có hợp âm". Các điều kiện này chỉ ngăn F kém đi; thí nghiệm không nhằm giúp F nhận ra N tốt hơn.

| Kết luận, xét theo thứ tự | Khi nào | Bước sau |
|---|---|---|
| INVALID (không hợp lệ) | mã kiểm tra lệch, các lần chạy không ghép cặp được, có số bị lỗi, hoặc thiếu lần chạy | chưa có kết luận |
| HARM (có hại) | P kém S từ 1,0 điểm, hoặc một mục G không đạt | dừng cách học đoạn ngắn trước ở mức này; giữ F hiện tại |
| **CONFIRMED ON DEV (xác nhận trên bộ dev)** | E1, E2, E3 và mọi mục G đều đạt | P thành ứng viên cho F |
| SCHEDULE (nhờ lịch học) | E1 hoặc E3 không đạt, nhưng cả P và S đều hơn C0 ít nhất 1,0 | chưa chứng minh được là nhờ đoạn ngắn; đề xuất train lâu hơn bằng bài hát |
| NOT CONFIRMED (chưa xác nhận) | mọi trường hợp còn lại, kể cả khi chỉ hơn từ 0 đến 1,0 | giữ F hiện tại; không chạy lại với nhiều seed hơn |

Sau khi thấy kết quả thì không thêm seed, không đổi số lượt hay tỷ lệ, không đổi mức điểm.

## 5. Nếu đạt thì nói được gì

- **Nói được:** phần hơn đến từ các đoạn ngắn chứ không phải lịch học, và lặp lại với các seed mới, trên 110 bài này.
- **Không nói được:** F có tốt hơn trên bài hát mới hay không. 110 bài này đã được dùng nhiều lần, và gợi ý về P cũng từ chính chúng mà ra.
- **Cũng không cho biết:** jazznet hay guitar có tác dụng, 500 lượt có phải là tốt nhất không, hay bất cứ điều gì về AAM, SECD, HMM và student.

Bản khóa nêu rõ rủi ro lớn nhất: nếu mức hơn thật sự chỉ quanh 1,0 điểm thì đạt hay không gần như tung đồng xu, và 6 seed không thay đổi được điều đó.

## 6. Còn cần gì trước khi thay teacher hiện tại

Nếu đạt, P mới chỉ là ứng viên. Teacher F + HMM hiện tại giữ nguyên cho đến khi xong tất cả các việc sau:

1. Kiểm tra một lần trên các bài chưa từng dùng, hoặc PhatLavar quyết định rõ là bỏ qua bước này. Hiện chưa được đồng ý; xem mục 3.
2. Chỉnh lại HMM cho P bằng Billboard train, rồi so P + HMM với F + HMM, kể cả thời điểm chuyển hợp âm. Việc này cần một protocol ngắn riêng, không cần train. (HMM là bước làm mượt, giúp chuỗi hợp âm bớt nhảy lung tung.)
3. Dùng đúng một bản đã định trước: P với seed 20270110, để sau này không ai chọn bản may mắn nhất.
4. Kiểm tra lại quyền sử dụng bộ guitar trước khi công bố bất kỳ model nào.
5. PhatLavar quyết định.

## 7. Chi phí và khi nào phải dừng

- **Chi phí:** một phiên GPU, khoảng 2,8 giờ GPU cho 18 lần chạy và khoảng 1 giờ chuẩn bị (ước tính).
- **Giới hạn cứng:** 45 phút mỗi lần chạy, tổng 5 giờ GPU, tính cả các lần chạy bị dừng.
- **Phải dừng** khi mã kiểm tra không khớp, đầu vào tính trên Kaggle lệch so với trên máy, train sinh ra số lỗi, các lần chạy không ghép cặp được, hoặc chạm giới hạn thời gian.
- Thiếu lần chạy thì không có kết luận. Có thể chạy bù phần thiếu; lần chạy bị dừng phải làm lại từ đầu, sau khi đã ghi nguyên nhân.

## 8. Việc PhatLavar cần làm

1. Import [t03_f_aux_confirm.ipynb](../../notebooks/teachers/t03_f_aux_confirm.ipynb) vào Kaggle và để notebook ở chế độ riêng tư.
2. Gắn Dataset **PRIVATE** đã có từ lần trước, chứa `f-aux-v1-inputs.zip`. File không đổi nên không phải tải lên gì mới. Không cần file kết quả cũ.
3. Bật Internet và chọn một GPU T4.
4. Chạy mọi cell từ trên xuống. Notebook chỉ in tiến độ, không in điểm.
5. Tải `f-aux-v2-results.zip` về và đặt vào `runs/imports/`.

**Nếu Dataset cũ không còn trong tài khoản:** tải lại đúng file `runs/exports/f-aux-v1-inputs.zip` trên máy lên thành Dataset PRIVATE (sha256 `d11e923831a521170503411d81d7f3d331877642d69157b797b7023ba31a7d11`).

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy bị dừng:** chạy cell xuất kết quả (cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi), tải file ZIP chưa đủ về và gửi thông báo lỗi. Muốn chạy tiếp thì gắn file ZIP đó cùng Dataset đầu vào, dùng đúng loại GPU cũ, ghi nguyên nhân vào `RESTART_CAUSE` (ví dụ `{"20270110/S": "Kaggle session ended"}`) rồi chạy lại mọi cell. Các lần chạy đã xong được giữ lại.

Khi đủ 18 lần chạy, kết quả được chấm một lần trên máy bằng lệnh dưới đây, rồi một verifier độc lập chấm lại trước khi diễn giải:

```powershell
.venv/Scripts/python.exe -m acr.experiments.f_aux.confirm --root <returned>/full --output reports/teachers/f-aux-v2/verdict.json
```

## 9. Những chỗ được hiểu cụ thể hơn khi viết code

Người viết code báo là không làm khác bản khóa. Những chỗ bản khóa chưa nói hết đã được ghi rõ trong config trước khi có kết quả:

- S học lại đúng các đoạn bài hát mà nhánh C1 của lần trước dùng với cùng seed; P học đúng các đoạn ngắn theo cách của lần trước. S không dùng bài nào ngoài tập train.
- G5c chỉ tính trên thời gian mà nhãn đúng là một trong 14 loại hợp âm F biết.
- Giá trị đúng bằng giới hạn thì tính là đạt, trừ trường hợp P kém S đúng 1,0 điểm: đó là HARM.
- SCHEDULE áp dụng khi E1 hoặc E3 không đạt vì bất kỳ lý do gì, kể cả chỉ một seed không hơn.
- Kết quả đạt sẽ bị ghi là "mỏng" nếu bỏ đi bài ảnh hưởng nhiều nhất thì P không còn hơn S 1,0 điểm. Điều này chỉ để báo cáo, không đổi kết luận.
- Cả 18 lần chạy phải dùng cùng config, code, phiên bản thư viện và loại GPU.

## 10. Đã kiểm tra những gì

- **Người viết code, trước khi commit:** toàn bộ 496 test, 0 lỗi, 2 bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
- **So với lần trước:** code mới chọn đúng các đoạn cũ cho C0 và P (thử với seed 20261119), và chấm lại lần trước ra đúng kết luận cũ ở mọi mục. Khi đưa cho S các đoạn của P, kết quả giống hệt P (CPU, dữ liệu giả).
- **Chạy thử:** các cell nhận đầu vào, chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 18 lần chạy và bước chấm điểm.
- **Phiên chính, trên commit `5202669`** (theo báo cáo của phiên chính, không có receipt):
  - Trên bản clone sạch ở đúng tag: `test_f_aux` 32 test, 1 bỏ qua (cần file ZIP đầu vào trên máy); `test_f_aux_v2` 18 test; không có lỗi.
  - Trên thư mục làm việc chính: `test_f_aux_v2` 18 test, `test_notebook_setup` 7 test, không lỗi, không bỏ qua; kiểm tra cấu trúc repo đạt.
  - Bộ test chạy đủ 18 lần giả (5 test) vượt giới hạn 580 giây khi chạy nguyên bộ cùng lúc với các test khác. Sau đó 18 lần chạy giả được tạo bằng 3 tiến trình song song, rồi chạy 5 test đó, không sửa gì. Bốn test đạt ngay. Test thứ năm lúc đầu lỗi vì đoạn code tạm dùng để chạy thiếu dòng bảo vệ `__main__`, không phải lỗi của dự án, và đạt sau khi sửa đoạn code tạm.

### CHƯA kiểm chứng

- Các lần chạy GPU, thời gian và bộ nhớ; thời gian chạy và điểm của S.
- Đầu vào tính trên Kaggle và việc dựng lại dữ liệu bài hát trong phiên này.
- Dataset cũ còn trong tài khoản Kaggle không, giới hạn mỗi phiên và số giờ GPU còn lại.
- Riêng việc khởi động lại giữa chừng có lợi hay có hại.
- Vì sao nhánh M lần trước kém đi ở việc nhận ra N.
- Các mục còn mở của lần trước: train lại trên GPU, trọng số khởi đầu trên CPU, dữ liệu bài hát dựng trên Kaggle.
- Nghệ sĩ có bị trùng giữa `train_hidden` và các bài train không, và dữ liệu của `train_hidden` trên máy còn nguyên không.
