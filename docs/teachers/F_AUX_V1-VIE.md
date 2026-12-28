# F-AUX-v1: train teacher F với dữ liệu bổ sung (giai đoạn 1)

[English](F_AUX_V1.md)

**Trạng thái (25/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. M (trộn, nhánh chính): HARM, tức có hại. P (học đoạn ngắn trước, nhánh phụ): PASS, nhưng mới chỉ là một gợi ý đáng thử tiếp. Chưa có ứng viên thay F; teacher F + HMM hiện tại giữ nguyên.** Xem [kết quả](#10-kết-quả-25122026). Protocol LOCKED by PhatLavar ngày 24/12/2026 (v1, chỉ giai đoạn 1) và 25/12/2026 (bản sửa v1.0.1). Nguyên văn hai bản khóa nằm ở [phụ lục, tiếng Anh](F_AUX_V1.md#appendix-a-locked-protocol-v1).

| Mục | Đường dẫn |
|---|---|
| Config | [f-aux-v1.json](../../configs/teachers/f-aux-v1.json) |
| Notebook | [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), ghim ở tag `exp/f-aux-v1` (`c1bc9d6`) |
| Kết luận | [verdict.json](../../reports/teachers/f-aux-v1/verdict.json); từ Kaggle: [parity.json](../../reports/teachers/f-aux-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-aux-v1/returned/input-check.json) |
| Receipt | [setup-verification.json](../../reports/teachers/f-aux-v1/setup-verification.json), [input-check.json](../../reports/teachers/f-aux-v1/input-check.json) |

## 1. Câu hỏi và phạm vi

F là model nghe nhạc rồi đoán hợp âm. Hiện F chỉ học từ bài hát. Câu hỏi: nếu cho F học thêm các đoạn ngắn đã được audit, F có đoán hợp âm trong bài hát thật tốt hơn không? Nên trộn các đoạn đó vào lúc học bài hát, hay cho học chúng trước? Dạng đầu vào, kiến trúc và bộ hợp âm của F giữ nguyên.

**Chỉ làm giai đoạn 1**, với jazznet và isolated-guitar-chords. AAM chưa được tải; giai đoạn 2 (AAM) cần PhatLavar duyệt riêng, kể cả việc tải. SECD đang tạm gác theo quyết định của PhatLavar ngày 24/12/2026.

**Cập nhật ngày 27/12/2026:** giai đoạn 2 (train với AAM) chưa từng được duyệt theo protocol này và nay được thay bằng [F-AAM-v1](F_AAM_V1-VIE.md). PhatLavar đã duyệt việc tải AAM cho F-AAM-v1 trong cùng ngày. Thí nghiệm đó đã chạy và đã kiểm chứng ngày 28/12/2026: [không đủ lợi](F_AAM_V1-VIE.md#train-28122026-no-useful-gain); thôi thử dữ liệu bổ sung cho F. **Cập nhật 28/12/2026:** cùng ngày, PhatLavar cho tìm tiếp dữ liệu train khác cho F ([khảo sát](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-dataset-mới--28-december-2026)).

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

**Đã làm xong ngày 25/12/2026; không chạy lại t02.** Phần dưới giữ lại để tra cứu.

1. Tải `runs/exports/f-aux-v1-inputs.zip` lên Kaggle thành một Dataset mới và để **PRIVATE**, vì trong đó có audio guitar. File nặng 29.443.742 byte, sha256 `d11e923831a521170503411d81d7f3d331877642d69157b797b7023ba31a7d11`.
2. Import [t02_f_aux.ipynb](../../notebooks/teachers/t02_f_aux.ipynb), để notebook ở chế độ riêng tư, gắn Dataset vừa tạo, bật Internet và chọn GPU T4.
3. Chạy mọi cell từ trên xuống. Notebook chỉ in tiến độ, không in điểm.
4. Tải `f-aux-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một bước kiểm tra trước khi train báo lỗi:** dừng lại và gửi thông báo lỗi.

**Nếu một lần chạy bị dừng:** chạy cell xuất kết quả (cell này liệt kê các lần chạy còn thiếu rồi cố ý báo lỗi), tải file ZIP chưa đủ về và gửi thông báo lỗi. Muốn chạy tiếp thì gắn file ZIP đó cùng Dataset đầu vào, dùng đúng loại GPU cũ, ghi nguyên nhân vào `RESTART_CAUSE` (ví dụ `{"20261119/M": "Kaggle session ended"}`) rồi chạy lại mọi cell. Các lần chạy đã xong được giữ lại.

Sau khi có file ZIP, kết quả được chấm một lần trên máy, rồi một verifier độc lập chấm lại trước khi diễn giải.

## 9. Đã kiểm tra những gì trước khi chạy

- **Trước khi gắn tag:** 473 test, 0 lỗi, 2 test bỏ qua vì lúc đó chưa có tag; kiểm tra cấu trúc repo đạt.
- **Sau khi gắn tag:** phiên chính chạy các test của F-AUX và test cài đặt notebook trên một bản clone sạch: 43 test, 0 lỗi, 1 bỏ qua (theo báo cáo của phiên chính, không có receipt).
- **Chạy thử:** các cell chạy thử và xuất kết quả của notebook đã chạy trên dữ liệu giả, bằng CPU, đủ 12 lần chạy và bước chấm điểm.
- **So khớp đầu vào trên máy:** lệch 0,0, nhưng mới so trên cùng một máy.

### CHƯA kiểm chứng

Danh sách này có từ trước khi chạy. Danh sách hiện tại nằm ở [mục 10](#chưa-kiểm-chứng-sau-khi-chạy).

- Đầu vào tính trên Kaggle có khớp không, việc dựng lại dữ liệu bài hát ở đó, thời gian và bộ nhớ GPU, và mọi lần chạy thật.
- Vì sao trọng số khởi đầu trên máy khác với B13 trên Kaggle. Thứ tự bài hát thì giống nhau.
- Các thời điểm trống có thật sự làm F kém đi ở việc nhận ra N hay không, và v1.0.1 có làm đổi kết quả không. Những chỗ rất nhỏ tiếng nhưng khác 0 vẫn có nhãn.
- Điểm của F dao động bao nhiêu giữa các seed khi train trên ba bộ bài hát: mới có một seed.
- Độ lệch cao độ chung ước lượng từ clip 3 giây có ổn định như từ cả bài hát không.
- Giấy phép và quyền sử dụng bộ guitar.
- Các mục còn lại ở [mục 14 của bản khóa](F_AUX_V1.md#14-not-verified).

## 10. Kết quả (25/12/2026)

**Nhánh chính M (trộn): HARM, có hại. Nhánh phụ P (học đoạn ngắn trước, bài hát sau): PASS, đạt. Chưa có ứng viên thay F; P chỉ là một gợi ý đáng thử tiếp.** Result-verifier đã xác nhận cả hai kết luận.

Cả 12 lần chạy đều xong trên Kaggle, không lần nào bị dừng: lần lâu nhất 654 giây, tổng 7.169 giây. Đầu vào tính trên Kaggle khớp với trên máy (lệch nhiều nhất 1,0e-5, cho phép 1e-4), và bước kiểm tra đầu vào cũng đạt. File kết quả: `runs/imports/f-aux-v1-results.zip`, 398.587.622 byte, sha256 `c743d62ece977660ed3e912ed934ed24486c192542b98fa5b4f868fdbb205199`. Commit chứa kết luận: `af2c6be`.

### Điểm số

Tính bằng phần trăm, trung bình 3 seed. "Nhận ra" nghĩa là trong tổng thời gian có loại hợp âm đó, F đoán đúng bao nhiêu phần:

| Thước đo | C0 | C1 | M | P |
|---|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev** | 49,74 | 50,24 | 49,37 | **51,40** |
| từng seed (20261119 / 20 / 21) | 49,81 / 49,48 / 49,93 | 50,12 / 50,25 / 50,34 | 48,84 / 49,71 / 49,57 | 51,40 / 51,48 / 51,33 |
| Đúng trọn hợp âm, GuitarSet | 24,75 | 24,95 | 25,17 | 26,24 |
| Đúng trọn hợp âm, SWD | 49,40 | 50,93 | 53,13 | 55,19 |
| Nhận ra `maj` (Billboard) | 77,72 | 77,96 | 77,31 | 77,27 |
| Nhận ra `min` (Billboard) | 49,73 | 51,73 | 52,94 | 54,47 |
| Nhận ra hợp âm 7 (Billboard) | 3,90 | 5,84 | 11,73 | 17,21 |
| Đúng trên các đoạn 7/maj7/min7 | 1,97 | 2,94 | 5,79 | 8,65 |
| **Nhận ra chỗ không có hợp âm, N (Billboard)** | 52,58 | 50,81 | **27,73** | 51,79 |

**Mốc so sánh lặp lại được:** C0 với seed 20261119 đạt 49,812, còn lần train F trước đây đạt 49,801.

### Từng điều kiện

| Điều kiện | M | P |
|---|---|---|
| E1, so với C1 (hơn ít nhất 1,0, cả 3 seed đều hơn) | −0,863 **không đạt** | +1,168 đạt |
| E2, so với C0 (hơn ít nhất 1,0) | −0,369 **không đạt** | +1,663 đạt |
| E3, khoảng 95% nằm trên 0 | [−1,459; −0,230] **không đạt** | [0,585; 1,792] đạt |
| G1 GuitarSet / G2 SWD (không kém quá 1,0) | +0,42 / +3,73 đạt | +1,49 / +5,79 đạt |
| G3 `maj` / `min` (không kém quá 3,0) | −0,41 / +3,21 đạt | −0,45 / +4,74 đạt |
| G4 hợp âm 7 / các đoạn 7, maj7, min7 (không kém quá 1,0) | +7,83 / +3,82 đạt | +13,31 / +6,69 đạt |
| G5 nhận ra N (không kém quá 3,0) | **−24,84 không đạt** | −0,79 đạt |
| **Kết luận** | **HARM** | **PASS** (nhánh phụ) |

### Vì sao M không đạt

M bị xếp vào HARM chỉ vì G5: khả năng nhận ra chỗ không có hợp âm giảm từ 52,58 xuống 27,73. Cả 3 seed đều bị, và 106 trên 110 bài kém đi ở phần này. Nếu không có G5 thì kết luận là NO USEFUL GAIN (không đủ lợi), vì E1, E2 và E3 cũng không đạt.

**Một cách giải thích có thể đúng, chưa được chứng minh:** các bộ bổ sung không hề có nhãn "không có hợp âm". Ở M, lần cập nhật nào F cũng học kèm các clip luôn có hợp âm. Còn P kết thúc bằng 2.000 lần cập nhật chỉ với bài hát, trong đó có nhãn N. Chưa có thử nghiệm nào kiểm tra điều này.

### P đạt nhưng rất sát

- E1 chỉ vượt mức 1,0 thêm 0,168 điểm. Từng seed: +1,288, +1,228 và +0,989.
- Bỏ riêng bài 0533 thì trung bình còn 0,9997, tức ngay dưới mức cần đạt.
- So với C1, có 71 bài tăng, 37 bài giảm và 2 bài bằng nhau.

### Giới hạn

- P là nhánh phụ, nên kết quả đạt chỉ là gợi ý, chưa phải ứng viên cho F.
- Các bộ dev đều đã được xem ở thí nghiệm trước. Đây không phải điểm trên bài hát chưa từng thấy.
- P có 2.500 lần cập nhật, C1 chỉ có 2.000. Vì vậy chưa thể nói phần tăng là nhờ riêng dữ liệu.
- Chưa tách được tác dụng của jazznet và của guitar, và chưa thử tỷ lệ khác.
- Hợp âm min7 và maj7 gần như vẫn không nhận ra được ở mọi nhánh: cao nhất trong mọi lần chạy là 0,69 và 0,06.

### CHƯA kiểm chứng sau khi chạy

- Train lại trên GPU để xem có ra cùng kết quả không.
- Trọng số khởi đầu: đã thử tạo lại trên CPU nhưng không khớp.
- Dữ liệu bài hát được dựng trên Kaggle.
- Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo. Verifier đã kiểm tra file ZIP, việc ghép cặp và chọn checkpoint; chấm lại từ nhãn gốc và ra đúng số trong `verdict.json`; chạy lại 12 checkpoint đã chọn trên CPU (lệch 2 trên 3.529.776 thời điểm).

### Bảng đã khóa quy định bước sau thế nào

- **M là HARM:** bỏ cách trộn clip. Giai đoạn 2 chỉ được chạy nhánh A (AAM), và chỉ khi PhatLavar đồng ý và duyệt việc tải.
- **P đạt còn M không đạt:** P là gợi ý đáng thử tiếp, cần một protocol xác nhận riêng.

**Đã làm tiếp ngày 25/12/2026:** protocol xác nhận cho P là [F-AUX-v2](F_AUX_V2-VIE.md#11-kết-quả-25122026), LOCKED by PhatLavar, đã chạy và đã kiểm chứng. P không được xác nhận (kết luận SCHEDULE) và không phải ứng viên. Việc tải AAM vẫn chưa được phép.
