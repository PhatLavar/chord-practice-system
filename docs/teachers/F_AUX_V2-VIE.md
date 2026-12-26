# F-AUX-v2: cho teacher F học đoạn ngắn trước có thật sự giúp ích không?

[English](F_AUX_V2.md)

**Trạng thái (25/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: SCHEDULE. Cách học đoạn ngắn trước (P) không được xác nhận và không phải ứng viên; teacher F + HMM hiện tại giữ nguyên.** Xem [kết quả](#11-kết-quả-25122026). Protocol LOCKED by PhatLavar ngày 25/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_AUX_V2.md#appendix-a-locked-protocol-v2). Đây là bước kiểm tra lại nhánh P của [F-AUX-v1](F_AUX_V1-VIE.md#10-kết-quả-25122026), được thiết kế sau khi đã biết kết quả lần trước.

| Mục | Đường dẫn |
|---|---|
| Config | [f-aux-v2.json](../../configs/teachers/f-aux-v2.json) |
| Notebook | [t03_f_aux_confirm.ipynb](../../notebooks/teachers/t03_f_aux_confirm.ipynb), ghim ở tag `exp/f-aux-v2` (`5202669`) |
| Kết luận | [verdict.json](../../reports/teachers/f-aux-v2/verdict.json); từ Kaggle: [parity.json](../../reports/teachers/f-aux-v2/returned/parity.json), [input-check.json](../../reports/teachers/f-aux-v2/returned/input-check.json) |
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

**Đã làm xong ngày 25/12/2026; không chạy lại t03.** Phần dưới giữ lại để tra cứu.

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

## 10. Đã kiểm tra những gì trước khi chạy

- **Người viết code, trước khi commit:** toàn bộ 496 test, 0 lỗi, 2 bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
- **So với lần trước:** code mới chọn đúng các đoạn cũ cho C0 và P (thử với seed 20261119), và chấm lại lần trước ra đúng kết luận cũ ở mọi mục. Khi đưa cho S các đoạn của P, kết quả giống hệt P (CPU, dữ liệu giả).
- **Chạy thử:** các cell nhận đầu vào, chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 18 lần chạy và bước chấm điểm.
- **Phiên chính, trên commit `5202669`** (theo báo cáo của phiên chính, không có receipt):
  - Trên bản clone sạch ở đúng tag: `test_f_aux` 32 test, 1 bỏ qua (cần file ZIP đầu vào trên máy); `test_f_aux_v2` 18 test; không có lỗi.
  - Trên thư mục làm việc chính: `test_f_aux_v2` 18 test, `test_notebook_setup` 7 test, không lỗi, không bỏ qua; kiểm tra cấu trúc repo đạt.
  - Bộ test chạy đủ 18 lần giả (5 test) vượt giới hạn 580 giây khi chạy nguyên bộ cùng lúc với các test khác. Sau đó 18 lần chạy giả được tạo bằng 3 tiến trình song song, rồi chạy 5 test đó, không sửa gì. Bốn test đạt ngay. Test thứ năm lúc đầu lỗi vì đoạn code tạm dùng để chạy thiếu dòng bảo vệ `__main__`, không phải lỗi của dự án, và đạt sau khi sửa đoạn code tạm.

### CHƯA kiểm chứng

Danh sách này có từ trước khi chạy. Danh sách hiện tại nằm ở [mục 11](#chưa-kiểm-chứng-sau-khi-chạy).

- Các lần chạy GPU, thời gian và bộ nhớ; thời gian chạy và điểm của S.
- Đầu vào tính trên Kaggle và việc dựng lại dữ liệu bài hát trong phiên này.
- Dataset cũ còn trong tài khoản Kaggle không, giới hạn mỗi phiên và số giờ GPU còn lại.
- Riêng việc khởi động lại giữa chừng có lợi hay có hại.
- Vì sao nhánh M lần trước kém đi ở việc nhận ra N.
- Các mục còn mở của lần trước: train lại trên GPU, trọng số khởi đầu trên CPU, dữ liệu bài hát dựng trên Kaggle.
- Nghệ sĩ có bị trùng giữa `train_hidden` và các bài train không, và dữ liệu của `train_hidden` trên máy còn nguyên không.

## 11. Kết quả (25/12/2026)

**Kết luận: SCHEDULE. P không được xác nhận và không phải ứng viên. Teacher F + HMM hiện tại giữ nguyên.** Result-verifier đã xác nhận kết luận này.

Cả 18 lần chạy đều xong trên Kaggle, không lần nào bị dừng: lần lâu nhất 547 giây, tổng 9.421 giây. Đầu vào tính trên Kaggle khớp với trên máy (lệch nhiều nhất 1,0e-5, cho phép 1e-4), và bước kiểm tra đầu vào cũng đạt. File kết quả: `runs/imports/f-aux-v2-results.zip`, 597.798.620 byte, sha256 `708b3b40dedb92a89c084ab8040d9369418eba38fb68064f148bfa29051f0329`. Commit chứa kết luận: `f4999ed`.

### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint được chọn (trừ khi ghi khác):

| Thước đo | P | S | C0 |
|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev** | **51,46** | 50,74 | 49,74 |
| Đúng trọn hợp âm, GuitarSet | 25,76 | 25,26 | 24,51 |
| Đúng trọn hợp âm, SWD | 56,27 | 52,57 | 50,61 |
| Nhận ra `maj` (Billboard) | 77,30 | 77,61 | 77,35 |
| Nhận ra `min` (Billboard) | 53,57 | 53,95 | 50,79 |
| Nhận ra hợp âm 7 (Billboard) | **19,68** | 8,81 | 5,23 |
| Đúng trên các đoạn 7/maj7/min7 | 9,94 | 4,66 | 2,66 |
| Nhận ra chỗ không có hợp âm, N | 50,73 | 52,41 | 50,72 |
| Nhận ra N, ở checkpoint cuối cùng | 50,70 | 52,74 | 50,65 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 0,72 | 0,89 | 0,78 |

### Chênh lệch ở từng seed

Điểm đúng trọn hợp âm trên Billboard dev:

| Seed | P hơn S | P hơn C0 | S hơn C0 |
|---|---|---|---|
| 20270110 | +0,669 | +1,452 | +0,783 |
| 20270120 | +0,715 | +1,886 | +1,171 |
| 20270130 | +0,982 | +1,980 | +0,997 |
| 20270140 | +1,052 | +1,469 | +0,417 |
| 20270150 | +0,342 | +1,986 | +1,644 |
| 20270160 | +0,564 | +1,558 | +0,994 |
| **Trung bình** | **+0,721** | **+1,722** | **+1,0011** |

### Từng điều kiện

| Điều kiện | Kết quả | |
|---|---|---|
| E1, P hơn S ít nhất 1,0, cả 6 seed đều hơn | +0,721, cả 6 seed đều hơn | **không đạt** |
| E2, P hơn C0 ít nhất 1,0 | +1,722 | đạt |
| E3, khoảng 95% của P trừ S nằm trên 0 | [0,131; 1,400] | đạt |
| Điều kiện của SCHEDULE: S hơn C0 ít nhất 1,0 | +1,0011 | đúng |
| G1 GuitarSet / G2 SWD, so với C0 (không kém quá 1,0) | +1,25 / +5,66 | đạt |
| G3 `maj` / `min`, so với C0 (không kém quá 3,0) | −0,05 / +2,78 | đạt |
| G4 hợp âm 7 / các đoạn 7, maj7, min7, so với C0 (không kém quá 1,0) | +14,44 / +7,28 | đạt |
| G5a nhận ra N, so với S / C0 (không kém quá 3,0) | −1,69 / +0,01 | đạt |
| G5b như trên, ở checkpoint cuối, so với S / C0 | −2,04 / +0,05 | đạt |
| G5c nói "không có hợp âm" nhầm, so với S / C0 (không nhiều hơn quá 1,0) | −0,17 / −0,06 | đạt |

### Phần nào chắc, phần nào không

- **"Không được xác nhận" là chắc.** P chỉ hơn S 0,721 điểm, trong khi cần 1,0. Bỏ đi bất kỳ một seed hay một bài hát nào thì E1 vẫn không đạt.
- **Tên gọi SCHEDULE thì không chắc.** S hơn C0 chỉ vượt mức cần 0,0011 điểm. Nếu bỏ seed 20270120, hoặc bỏ seed 20270150, hoặc bỏ một bài bất kỳ trong số 40 bài, kết luận sẽ thành NOT CONFIRMED.

| Kết luận | Bước sau theo bảng đã khóa | Teacher |
|---|---|---|
| SCHEDULE (kết luận tính theo luật) | chưa chứng minh được là nhờ đoạn ngắn; đề xuất train lâu hơn bằng bài hát | giữ F hiện tại |
| NOT CONFIRMED | ghi lại mức hơn; không chạy lại với nhiều seed hơn | giữ F hiện tại |

### Quan sát được gì

- P hơn S ở cả 6 seed.
- Phần hơn của P chủ yếu nằm ở hợp âm 7: nhận ra 19,68, so với 8,81 của S và 5,23 của C0.
- min7, maj7 và các loại hiếm khác vẫn gần 0 ở mọi nhánh: cao nhất trong mọi lần chạy là 1,41 với min7, 0,39 với maj7 và 1,37 với hdim7; các loại còn lại bằng 0.

### Giới hạn

- 110 bài này đã được dùng nhiều lần. Kết quả không nói gì về bài hát mới.
- S khác C0 ở hai điểm cùng lúc: học thêm 500 lượt, và được khởi động lại giữa chừng. Không nhánh nào tách riêng hai điểm này.
- Kết quả không cho biết nên train bao lâu là tốt nhất, hay bộ đoạn ngắn nào có tác dụng.

### Dữ liệu đang giữ kín

- **F-AUX2-D5:** điều kiện để hỏi là kết quả phải đạt, và lần này không đạt. Các bài `train_hidden` vẫn được giữ kín, hiện không có gì cần hỏi PhatLavar về chúng.
- **Thông tin cần nêu rõ (theo báo cáo của phiên chính):** script của verifier có đọc toàn bộ bảng chia dữ liệu, gồm cả cột tên nghệ sĩ của mọi phần. Script không đọc nhãn hay dữ liệu âm thanh của các bài đang giữ kín.

### CHƯA kiểm chứng sau khi chạy

- Train lại trên GPU để xem có ra cùng kết quả không.
- Trọng số khởi đầu.
- Dữ liệu bài hát được dựng trên Kaggle.
- Không có `result-verification.json`; kết quả kiểm tra nằm trong ghi chú bàn giao của verifier. Verifier đã kiểm tra file ZIP, việc ghép cặp và chọn checkpoint; chấm lại từ nhãn gốc và ra đúng số trong `verdict.json`; chạy lại 18 checkpoint đã chọn trên CPU (không lệch chỗ nào).

### Bước tiếp theo

**Đã làm tiếp ngày 26/12/2026:** việc train lâu hơn chỉ bằng bài hát, đúng bước mà bảng đã khóa nêu cho kết luận SCHEDULE, được làm trong [F-LEN-v1](F_LEN_V1-VIE.md#12-kết-quả-26122026), LOCKED by PhatLavar, đã chạy và đã kiểm chứng. Cách train làm gốc từ đó là L8 (8.000 lượt). Chưa có gì cho thấy kết quả F-AUX-v2 cũng đúng với cách train này; kết luận của F-AUX-v2 vẫn giữ như đã ghi.

Theo luật đã khóa, thí nghiệm F-AUX-v2 không được thêm seed, đổi số lượt học đoạn ngắn, đổi tỷ lệ hay đổi mức điểm. Việc tải AAM vẫn chưa được phép.
