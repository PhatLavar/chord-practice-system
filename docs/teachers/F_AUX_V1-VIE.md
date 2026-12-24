# F-AUX-v1: train teacher F với dữ liệu bổ sung (giai đoạn 1)

[English](F_AUX_V1.md)

**Trạng thái (25/12/2026): đã viết code, đã kiểm tra trên máy, chờ chạy Kaggle. Chưa train gì và chưa có kết quả.** Protocol LOCKED by PhatLavar ngày 24/12/2026 (v1, chỉ giai đoạn 1) và 25/12/2026 (bản sửa v1.0.1). Nguyên văn hai bản khóa nằm ở [phụ lục, tiếng Anh](F_AUX_V1.md#appendix-a-locked-protocol-v1).

| Mục | Đường dẫn |
|---|---|
| Config | [f-aux-v1.json](../../configs/teachers/f-aux-v1.json) |
| Notebook | [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), ghim ở tag `exp/f-aux-v1` (`c1bc9d6`) |
| Receipt | [setup-verification.json](../../reports/teachers/f-aux-v1/setup-verification.json), [input-check.json](../../reports/teachers/f-aux-v1/input-check.json) |

## 1. Câu hỏi và phạm vi

F là model nghe nhạc rồi đoán hợp âm. Hiện F chỉ học từ bài hát. Câu hỏi: nếu cho F học thêm các đoạn ngắn đã được audit, F có đoán hợp âm trong bài hát thật tốt hơn không? Nên trộn các đoạn đó vào lúc học bài hát, hay cho học chúng trước? Dạng đầu vào, kiến trúc và bộ hợp âm của F giữ nguyên.

**Chỉ làm giai đoạn 1**, với jazznet và isolated-guitar-chords. AAM chưa được tải; giai đoạn 2 (AAM) cần PhatLavar duyệt riêng, kể cả việc tải. SECD đang tạm gác theo quyết định của PhatLavar ngày 24/12/2026.

## 2. Bốn nhánh so sánh

Với cùng một seed (số khởi tạo ngẫu nhiên), mọi nhánh học cùng các đoạn bài hát, theo cùng thứ tự: 2.000 lần cập nhật, mỗi lần 16 đoạn. Dữ liệu bổ sung được cộng thêm, không thay chỗ bài hát. Có 3 seed, tổng cộng 12 lần chạy.

| Nhánh | Phần thêm vào | Vai trò |
|---|---|---|
| **C0** | không có | mốc so sánh: cách train F hiện tại |
| **C1** | mỗi lần thêm 4 đoạn bài hát cũ | học nhiều hơn nhưng không có dữ liệu mới |
| **M** | mỗi lần thêm 3 đoạn jazznet và 1 đoạn guitar | trộn; **nhánh chính cần kiểm tra** |
| **P** | 500 lần cập nhật trên đúng 8.000 đoạn bổ sung của M, rồi train như C0 | học đoạn ngắn trước, bài hát sau; nhánh phụ |

C1 cần có để không nhầm "học nhiều hơn" thành "dữ liệu tốt hơn". Ở C1 và M, bài hát chiếm 80% ảnh hưởng lên việc học, phần thêm vào chiếm 20%.

## 3. Dữ liệu

| Bộ | Dùng để |
|---|---|
| GuitarSet người chơi 00–03 (240), SWD fold 0 train (38), Billboard `train_labeled` (367) | train bằng bài hát |
| jazznet, isolated-guitar-chords | chỉ để train, không bao giờ chấm điểm |
| GuitarSet người chơi 05 (60), SWD dev (10) | chọn checkpoint và canh xem F có kém đi không |
| **Billboard dev (110 bài)** | rút ra kết luận; không dùng để chọn checkpoint |
| GuitarSet người chơi 04, Billboard test và `train_hidden` | không mở |

Các clip jazznet có âm thanh giống hệt nhau nhưng nhãn khác nhau đều bị bỏ. Khoảng lặng không được tính khi học, và không bị coi là "không có hợp âm" (N).

**isolated-guitar-chords: chỉ dùng cho nghiên cứu nội bộ.** Câu hỏi về quyền sử dụng chưa được trả lời. Không phát tán lại bộ này, và phải kiểm tra lại trước khi công bố bất kỳ model nào.

## 4. Bản sửa v1.0.1: chỗ đầu vào trống thì không gắn nhãn

F không nghe trực tiếp âm thanh mà đọc một bảng số cho biết ở mỗi thời điểm nốt nào vang mạnh. Lần dựng dữ liệu đầu tiên cho thấy 17.889 trên 254.438 thời điểm có nhãn của jazznet (7,03%) và 2 trên 40.028 của guitar có bảng số hoàn toàn bằng 0. Nếu giữ nguyên, F sẽ bị dạy gọi tên hợp âm khi không có gì để nghe. Những thời điểm này nay không có nhãn, nên không được tính khi học. Âm thanh, thứ tự clip và cách chia đoạn không đổi. Luật được viết sau khi xem số liệu đầu vào, nhưng trước khi train hay chấm điểm.

**Kiểm tra đầu vào sau khi sửa: đạt** (chỉ xem dữ liệu train, không chấm điểm):

| | jazznet | guitar |
|---|---|---|
| Số clip dùng | 6.163 | 735 |
| Số đoạn để học | 5.183 | 734 |
| Số giờ có nhãn | 6,10 | 1,03 |
| Phần có nhãn trong mỗi đoạn | 42,3% | 50,5% |
| Mức mạnh thường gặp (cho phép −0,53 đến 4,96) | 2,74 | 3,64 |

Số giây có nhãn theo loại hợp âm:

| Nguồn | Số giây |
|---|---|
| jazznet | 7: 11.145,9; maj7: 5.980,3; min7: 2.742,1; hdim7: 1.003,7; dim7: 312,6; min: 247,5; dim: 247,0; maj: 245,1; **sus2: 16,1; maj6: 13,4; sus4: 10,7; aug: 6,3** |
| guitar | min: 1.866,9; maj: 1.850,7 |

Bốn loại hiếm chỉ còn vài giây đến vài chục giây dữ liệu. min6 và minmaj7 không có giây nào.

Bước kiểm tra này có hai giới hạn. Mức thấp nhất cho phép chính là mức của đầu vào trống, nên không phát hiện được nguồn quá nhỏ tiếng. Ngoài ra, 733 trên 734 đoạn guitar chỉ chứa một clip, nên khoảng nửa đoạn không có nhãn.

## 5. Cách ra kết luận

Thước đo chính là Tetrads trên Billboard dev: phần trăm thời gian F đoán đúng trọn hợp âm. Các mức dưới đây tính bằng điểm phần trăm, trung bình trên 3 seed:

| Kiểm tra | Điều kiện |
|---|---|
| E1 | M hơn C1 ít nhất 1,0 điểm, và hơn ở cả 3 seed |
| E2 | M hơn C0 ít nhất 1,0 điểm |
| E3 | khoảng tin cậy 95% của M trừ C1 nằm hẳn trên 0 (lấy mẫu lại 110 bài 10.000 lần) |
| G1, G2 | điểm trên GuitarSet và trên SWD không kém C0 quá 1,0 |
| G3 | khả năng nhận ra hợp âm `maj` và `min` không kém C0 quá 3,0 mỗi loại |
| G4 | khả năng nhận ra hợp âm 7, và điểm trên các đoạn 7/maj7/min7, không kém C0 quá 1,0 |
| G5 | khả năng nhận ra chỗ không có hợp âm (N) không kém C0 quá 3,0 |

| Kết luận, xét theo thứ tự | Khi nào | Bước sau |
|---|---|---|
| INVALID (không hợp lệ) | lệch mã kiểm tra, các lần chạy không ghép cặp được, có số bị lỗi, hoặc thiếu lần chạy | chưa nói được gì về dữ liệu |
| HARM (có hại) | M kém C1 từ 1,0 điểm, hoặc một mục G không đạt | bỏ các clip; giai đoạn 2 chỉ dùng AAM |
| PASS (đạt) | E1–E3 và mọi mục G đều đạt | M là ứng viên cho F |
| COMPUTE-ONLY (chỉ nhờ học nhiều hơn) | E2 đạt, M hơn C1 chưa tới 1,0, còn C1 hơn C0 ít nhất 1,0 | đề xuất protocol train lâu hơn |
| NO USEFUL GAIN (không đủ lợi) | mọi trường hợp còn lại | dừng hướng "clip một hợp âm ở mức 20%", không dò thêm |

P được chấm theo cùng bảng nhưng chỉ là kết quả phụ, không cứu được M nếu M không đạt. Nếu cả hai đạt thì giữ M, trừ khi P hơn M ít nhất 1,0 điểm. Sau khi thấy kết quả thì không thêm seed, không đổi tỷ lệ, không train lâu hơn. Không kết quả nào tự động thay teacher F + HMM hiện tại.

## 6. Chi phí và khi nào phải dừng

- **Chi phí:** một phiên GPU, khoảng 2,1 giờ GPU cho 12 lần chạy (ước tính) và khoảng 1 giờ chuẩn bị (ước tính). Giới hạn cứng: 45 phút mỗi lần chạy, tổng 5 giờ GPU, tính cả các lần chạy bị dừng.
- **Phải dừng** khi mã kiểm tra không khớp, đầu vào tính trên Kaggle lệch quá 1e-4 so với trên máy (thử 20 clip), quá trình train sinh ra số lỗi, các nhánh cùng seed khởi đầu khác nhau hoặc nhận bài hát khác nhau, hoặc chạm giới hạn thời gian.
- Các lần chạy đã xong được giữ lại. Lần chạy bị dừng phải làm lại từ đầu, sau khi đã ghi nguyên nhân. Thiếu lần chạy thì không có kết luận.

## 7. Kết quả sẽ không cho biết

- F làm tốt đến đâu trên bài hát chưa từng thấy: các bộ dev đều đã được xem ở thí nghiệm trước, nên đây chỉ là kết luận ở mức phát triển.
- Tác dụng đến từ jazznet hay từ guitar.
- Tỷ lệ trộn khác có thất bại hay không.
- Bất cứ điều gì về AAM, SECD hay student.

## 8. Việc PhatLavar cần làm

1. Tải `runs/exports/f-aux-v1-inputs.zip` lên Kaggle thành một Dataset mới và để **PRIVATE**, vì trong đó có audio guitar. File nặng 29.443.742 byte, sha256 `d11e923831a521170503411d81d7f3d331877642d69157b797b7023ba31a7d11`.
2. Import [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), để notebook ở chế độ riêng tư, gắn Dataset vừa tạo, bật Internet và chọn GPU T4.
3. Chạy mọi cell từ trên xuống. Notebook chỉ in tiến độ, không in điểm.
4. Tải `f-aux-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy bị dừng:** chạy cell xuất kết quả (cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi), tải file ZIP chưa đủ về và gửi thông báo lỗi. Muốn chạy tiếp thì gắn file ZIP đó cùng Dataset đầu vào, dùng đúng loại GPU cũ, ghi nguyên nhân vào `RESTART_CAUSE` (ví dụ `{"20261119/M": "Kaggle session ended"}`) rồi chạy lại mọi cell. Các lần chạy đã xong được giữ lại.

Sau khi có file ZIP, kết quả được chấm một lần trên máy, rồi một verifier độc lập chấm lại trước khi diễn giải.

## 9. Đã kiểm tra những gì

- **Trước khi gắn tag:** 473 test, 0 lỗi, 2 test bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
- **Sau khi gắn tag:** phiên chính chạy các test của F-AUX và test cài đặt notebook trên một bản clone sạch: 43 test, 0 lỗi, 1 bỏ qua (theo báo cáo của phiên chính, không có receipt).
- **Chạy thử:** các cell chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 12 lần chạy và bước chấm điểm.
- **So khớp đầu vào trên máy:** lệch 0,0, nhưng mới so trên cùng một máy.

### CHƯA kiểm chứng

- Đầu vào tính trên Kaggle có khớp không, việc dựng lại dữ liệu bài hát ở đó, thời gian và bộ nhớ GPU, và mọi lần chạy thật.
- Vì sao trọng số khởi đầu trên máy khác với B13 trên Kaggle. Thứ tự bài hát thì giống nhau.
- Các thời điểm trống có thật sự làm F kém đi ở việc nhận ra N hay không, và v1.0.1 có làm đổi kết quả không. Những chỗ rất nhỏ tiếng nhưng khác 0 vẫn có nhãn.
- Điểm của F dao động bao nhiêu giữa các seed khi train trên ba bộ bài hát: mới có một seed.
- Độ lệch cao độ chung ước lượng từ clip 3 giây có ổn định như từ cả bài hát không.
- Giấy phép và quyền sử dụng bộ guitar.
- Các mục còn lại ở [mục 14 của bản khóa](F_AUX_V1.md#14-not-verified).
