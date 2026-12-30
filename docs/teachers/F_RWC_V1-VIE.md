# F-RWC-v1: RWC-Pop có giúp teacher F nghe ra hợp âm bốn nốt không?

[English](F_RWC_V1.md)

**Trạng thái (29/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: RWC HELPS (RWC có ích), nhưng chỉ trên 110 bài cũ. Nhánh R là ứng viên, phi thương mại, và chưa thay teacher.** Xem [kết quả](#train-29122026-rwc-helps-chỉ-là-ứng-viên). Protocol LOCKED by PhatLavar ngày 28/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_RWC_V1.md#appendix-a-locked-protocol-v1).

**PhatLavar quyết định ngày 29/12/2026:** RWC-Pop đã đủ điều kiện nhưng chưa đưa vào bộ dữ liệu train chính thức của F. Trước hết tìm và kiểm tra thêm dataset mới, sau đó gộp các bộ đạt yêu cầu để train chung. L8 trên bài hát vẫn là cách train gốc ([hướng đi và bước tiếp theo](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#hướng-đi-và-cập-nhật-khảo-sát--29-december-2026)). **Cập nhật ngày 30/12/2026:** bộ train chính thức của F nay là bài hát + RWC-Pop, theo [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd); độ dài 8.000 lượt vẫn giữ. Ứng viên trong trang này được giữ để lưu; nhánh R của F-MIX-v1 nối tiếp nó.

**Những gì giữ nguyên:** teacher (model "thầy" của dự án) đang dùng vẫn là F + HMM hiện tại. Cách train làm gốc vẫn là L8 (8.000 lượt trên bài hát). GuitarSet người chơi 04, Billboard test và Billboard `train_hidden` vẫn được giữ kín. *(Trước F-MIX-v1; xem cập nhật ở trên.)*

| Mục | Đường dẫn |
|---|---|
| Config | [f-rwc-v1.json](../../configs/teachers/f-rwc-v1.json) |
| Notebook | [t07_f_rwc.ipynb](../../notebooks/teachers/t07_f_rwc.ipynb), ghim ở tag `exp/f-rwc-v1` (tag là tên ghim một phiên bản code) |
| Commit | `e7bdae6` (code, test, notebook), `ccb89e0` (chuẩn bị dữ liệu và ghim mã). Tag `exp/f-rwc-v1` trỏ vào `ccb89e0`. Kết luận: `94a7fa6` |
| Receipt | chuẩn bị dữ liệu: [data-stage.json](../../reports/teachers/f-rwc-v1/data-stage.json); train: [verdict.json](../../reports/teachers/f-rwc-v1/verdict.json), [parity.json](../../reports/teachers/f-rwc-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-rwc-v1/returned/input-check.json) |

**Các từ dùng trong trang này.**

- **Hợp âm bốn nốt:** gồm `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy).
- **Hợp âm ba nốt:** `maj` (trưởng) và `min` (thứ). N là "không có hợp âm".
- **Điểm hợp âm bốn nốt:** trong những lúc bài hát thật sự có hợp âm bốn nốt, F ghi đúng hoàn toàn được bao nhiêu phần trăm.
- **So ở cùng số lượng:** trước khi so điểm, ta chỉnh cho hai nhánh nói "hợp âm bốn nốt" nhiều bằng nhau.

Số có dấu * do coordinator (phiên chính) đo hoặc mô phỏng trước khi khóa và không có receipt.

## 1. Câu hỏi

F hay ghi thiếu nốt thứ tư: gặp `min7` nó chỉ ghi `min`. RWC-Pop là bộ 100 bài pop có nhiều hợp âm bốn nốt. Thí nghiệm hỏi: thêm 4 đoạn RWC-Pop vào mỗi lượt học có giúp F nhận ra hợp âm bốn nốt tốt hơn ít nhất 2 điểm, khi so ở cùng số lượng không? Và F có bị kém đi ở những mặt khác không?

**Những cách giải thích khác phải loại trừ:**

- "F chỉ nói 'hợp âm bốn nốt' nhiều hơn thôi." Vì vậy mới phải so ở cùng số lượng.
- "Học thêm bất cứ thứ gì cũng giúp như vậy." Nhánh C1 trả lời câu này. Chỉ học lại bài hát cũ đã cho +1,29*.
- "Loại này tăng nhưng loại kia giảm." Các giới hạn cho `7` và `min7` trả lời câu này.
- "Thước đo được chọn để có lợi cho RWC." [Mục 7](#luật-này-ra-đời-thế-nào) kể lại cách chọn. Lúc đó chưa có model nào học RWC.

## 2. Những gì đã biết

| Điều đã biết | Giá trị |
|---|---|
| Cách train gốc | L8, 8.000 lượt học ([F-LEN-v2](F_LEN_V2-VIE.md#14-kết-quả-27122026)) |
| Cùng cách thử, với AAM | không đủ lợi: A chỉ hơn C1 0,144 điểm; khả năng nhận ra `min7` giảm 6,08 điểm so với C0 ([F-AAM-v1](F_AAM_V1-VIE.md#train-28122026-no-useful-gain)) |
| RWC-Pop | đã qua kiểm tra, là ứng viên: 94 bài, 6,103 giờ ([AUX-AUDIT-v3](../baselines/AUX_AUDIT_V3-VIE.md)) |
| Số bài dùng ở đây | 93 bài; bỏ P096 vì việc dời nhãn của bài này đáng ngờ |
| Hợp âm bốn nốt trong 93 bài | 1,764 giờ, tức 29,3%: `7` 0,462; `min7` 0,860; `maj7` 0,443 giờ |
| Hợp âm bốn nốt trong các bài Billboard để train | 4,50 trên 19,3 giờ, tức 23% ([receipt](../../reports/p0/qualities.csv)) |
| F hiện nay (nhánh C0 của F-AAM-v1) | điểm hợp âm bốn nốt là 19,17. F nói "bốn nốt" ở 11,3% thời gian, còn nhãn đúng là khoảng 20%* |
| Train F bằng RWC | trước thí nghiệm này, dự án chưa từng làm |

### Các công trình liên quan

Coordinator đã xem các nguồn này, trừ hai dòng cuối do protocol-designer tìm thấy. Không chép code của ai.

| Nguồn | Nội dung | Hạn chế |
|---|---|---|
| [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) | gộp RWC với các bộ khác, đổi giọng bài hát, tăng trọng số cho hợp âm hiếm | không thấy so sánh có và không có RWC |
| [rwc-chord-recognition](https://github.com/SoshanW/rwc-chord-recognition) | chỉ dùng RWC-Pop, 25 loại nhãn, đúng 70,7% số thời điểm | không có hợp âm bốn nốt |
| curriculum-learning-acr (RLuke22) | chưa công bố code | không dùng được gì |
| arXiv 2508.05878 | thêm AAM giúp một model khoảng 1 điểm, model kia thì không | không dùng RWC |
| arXiv 2502.11840 (ChordFormer) | tăng trọng số giúp hợp âm hiếm, nhưng mất một ít điểm chung | cách làm khác |
| [Bài báo SBCM 2025](https://sol.sbc.org.br/index.php/sbcm/article/download/43948/43711/) | thử một model trên Billboard, RWC-Pop và JAAH: tốt với hợp âm ba nốt, yếu hơn với hợp âm nhiều nốt | chỉ đọc phần tóm tắt |
| arXiv 1808.05335 | train trên một tập gộp có RWC-Pop | chỉ thấy trong kết quả tìm kiếm |

Không nguồn nào đo xem thêm RWC-Pop thì hợp âm bốn nốt tốt lên bao nhiêu. Có thể có lợi, nhưng không chắc.

## 3. Giai đoạn 1: bảy phép kiểm tra dữ liệu tự động

Phần kiểm tra khó đã làm xong ở lần audit. Giai đoạn này chỉ đóng gói lại, ngay trên máy của PhatLavar. **Audio của RWC không được mở lại và không rời khỏi máy.** Không ai phải nghe gì.

| Phép kiểm tra | Luật |
|---|---|
| 1. Mã kiểm tra | receipt của audit, file nhãn và 93 file đặc trưng đều đúng mã |
| 2. Bài hát | đúng 93 bài; không có P030, P031, P041, P061, P062, P093, P096 |
| 3. Số lượng | 2.297 đoạn, 233.605 thời điểm có nhãn; số giờ mỗi loại hợp âm khớp bảng của audit |
| 4. Nhãn | một chương trình thứ hai đọc lại từ file gốc, không thời điểm nào được khác |
| 5. Độ lớn | mức giữa nằm trong khoảng −0,53 đến 4,96, tức khoảng của các bài F đang học |
| 6. Trùng bài | không trùng tên với 883 tên bài của Billboard |
| 7. File ZIP | audio duy nhất bên trong là mười đoạn AAM |

RWC-Pop đã được nhận từ trước, nên nếu dừng ở đây thì là lỗi code, không phải kết luận về RWC. Kết quả ở [mục 18](#18-kết-quả).

**Vì sao cần mười đoạn AAM?** Kaggle phải tính lại đặc trưng của các bài hát, nên trước hết phải chứng minh công cụ ở đó cho ra cùng con số với máy này. Muốn vậy phải có một ít audio, mà audio của RWC thì không được gửi đi.

## 4. Nhãn nào được dùng

**Giữ mọi nhãn của RWC,** đổi sang các loại của F giống như với Billboard. Loại nào F không có thì bỏ qua.

Lần audit cho thấy ở 33% thời gian mang nhãn `min` thường, trong MIDI (file ghi lại từng nốt) vẫn có nốt bảy vang lên. Có hai cách bỏ bớt các nhãn đáng ngờ này, nhưng cả hai không được chọn (FRWC-D2):

- Theo công cụ đo âm thanh của audit, nhãn RWC phân biệt hợp âm bốn nốt với ba nốt rõ hơn nhãn Billboard. Tuy vậy, công cụ này không đủ tin cậy cho `min7` và `maj7`, nên đây chỉ là bằng chứng phụ.
- F được chấm bằng nhãn do người ghi, cùng kiểu với RWC, và các nhãn đó cũng không bị bỏ bớt.
- MIDI mới được kiểm tra cho cả loại hợp âm, chưa kiểm tra cho từng đoạn.

Chỉ thử một cách này.

## 5. Giai đoạn 2: ba nhánh

| Nhánh | Học thêm gì ở mỗi lượt | Vai trò | Thời gian mỗi lần chạy |
|---|---|---|---|
| **C0** | không thêm gì | cách train gốc L8, train lại từ đầu | 990–1.059 giây ở F-AAM-v1 |
| **C1** | 4 đoạn bài hát cũ học lại (1 GuitarSet, 1 SWD, 2 Billboard) | học thêm nhiều bằng R, nhưng không có dữ liệu mới | 1.520–1.568 giây ở F-AAM-v1 |
| **R** | 4 đoạn RWC-Pop | nhánh cần thử | khoảng 1.550 giây (ước tính) |

- **Cách tính lỗi ở C1 và R:** bài hát chiếm 0,8, phần học thêm chiếm 0,2. C0 chỉ có bài hát.
- **Giống nhau ở mọi nhánh:** 128.000 đoạn bài hát theo cùng thứ tự, cùng trọng số lúc đầu, cùng tốc độ học; không HMM, không dừng sớm.
- **Sáu seed mới** (seed là số khởi tạo ngẫu nhiên): 20310110, 20310120, 20310130, 20310140, 20310150, 20310160. Tổng cộng 18 lần chạy.
- **R học khoảng 14 vòng qua các đoạn RWC.** Trong cùng lần chạy, F học GuitarSet khoảng 43 vòng và SWD khoảng 49 vòng. F vẫn có thể học thuộc 93 bài này, nên mức lỗi của nó trên RWC sẽ được báo cáo.
- Không dùng lại C0 và C1 của F-AAM-v1, vì luật mới được viết sau khi đã xem chính các lần chạy đó.

## 6. Checkpoint nào quyết định

**Checkpoint cuối (lượt 8.000), cho cả ba nhánh,** như ở F-AAM-v1. Checkpoint là bản model được lưu giữa chừng. Checkpoint "được chọn" vẫn được báo cáo và không được mâu thuẫn (điều kiện E5).

## 7. Luật quyết định

Đo trên 110 bài Billboard dev, ở checkpoint cuối, lấy trung bình 6 seed, tính bằng điểm phần trăm. Đúng bằng mức yêu cầu là đạt.

| Điều kiện | Luật | Vì sao |
|---|---|---|
| **E1, chính** | điểm hợp âm bốn nốt, so ở cùng số lượng: R hơn C1 ít nhất **2,0** | chính RWC giúp F |
| E2 | khoảng tin cậy 95% của mức chênh đó nằm hẳn trên 0 | không chỉ nhờ vài bài |
| E3 | cũng thước đo đó: R hơn C0 ít nhất 2,0 | đáng để thay cách train gốc |
| E4 | điểm chung của mọi hợp âm, giữ nguyên câu trả lời của F: R không kém C1 **và** không kém C0 | không đổi lợi ở đây lấy hại ở chỗ khác |
| E5 | như E1 nhưng ở checkpoint được chọn: R không kém C1 | hai checkpoint không mâu thuẫn |

### "So ở cùng số lượng" là làm gì?

Hãy hình dung hai người cùng thi nhận ra hợp âm bốn nốt. Người nói "bốn nốt" liên tục sẽ trúng nhiều hơn, dù tai không tốt hơn. Muốn so công bằng thì phải bắt hai người nói "bốn nốt" nhiều như nhau, rồi mới đếm ai trúng nhiều hơn.

1. Với mỗi seed, cộng một con số cố định vào mức tin của nhánh kia cho mọi hợp âm bốn nốt, trước khi nó chọn câu trả lời.
2. Chỉnh con số đó cho đến khi nhánh kia nói "bốn nốt" nhiều bằng R (lệch không quá 0,01 điểm). **Lúc chỉnh chỉ nhìn vào dự đoán, không nhìn đáp án.**
3. So điểm của hai bên.

R luôn được giữ nguyên. Đây chỉ là cách chấm, chạy trên máy của PhatLavar, không thay đổi F.

### Luật này ra đời thế nào

- F-AAM-v1 dùng điểm chung của mọi hợp âm. Hợp âm bốn nốt chỉ chiếm khoảng một phần năm thời gian, nên có tiến bộ ở đó thì điểm chung cũng khó thấy.
- **Đề xuất đầu tiên:** điểm hợp âm bốn nốt, chưa chỉnh gì, phải tăng 3,0 mà điểm chung không giảm.
- **Một phép thử trên các lần chạy cũ, trước khi khóa, cho thấy đề xuất đó không ổn.** Chỉ cần cộng một con số cố định vào C0, không train gì thêm, đã được*:

| F nói "bốn nốt" nhiều hơn | Điểm hợp âm bốn nốt | Điểm chung | Nhận ra `min` | Nhận ra `maj` |
|---|---|---|---|---|
| +1 điểm | +1,42 | +0,01 | −0,81 | −0,29 |
| +2 | +2,85 | 0,00 | −1,64 | −0,59 |
| **+3** | **+4,20** | **−0,02** | −2,45 | −0,90 |
| +4 | +5,55 | −0,05 | −3,26 | −1,23 |

- Nghĩa là F có thể tăng điểm chỉ bằng cách nói "bốn nốt" nhiều hơn. Điều đó không tốn gì và không nói lên gì về RWC. **Vì vậy phải so ở cùng số lượng.**
- **Khi viết luật đã biết gì:** kết quả của các thí nghiệm trước trên cùng 110 bài. Chưa biết kết quả nào của model học RWC.

### Vì sao cần 2,0 điểm

- Chỉ học lại bài hát cũ đã cho +1,29* so với C0. Dữ liệu mới phải hơn hẳn mức đó.
- Ở F-AAM-v1, khoảng tin cậy của thước đo này rộng khoảng 1,8* về mỗi phía. Mức chênh nhỏ hơn thì E2 cũng khó đạt.
- Dùng RWC thì model phải ghi là phi thương mại. Lợi quá nhỏ thì không đáng.
- Để dễ hình dung: train lâu gấp đôi (L16 so với L8) cho +4,29* theo thước đo này.

## 8. Mười giới hạn an toàn

So R với C0 ở checkpoint cuối, giữ nguyên câu trả lời của F. "Báo động nhầm" là khả năng vượt giới hạn chỉ do may rủi, dù RWC không làm thay đổi gì.

| Mục | Được giảm nhiều nhất | Mức của C0 (F-AAM-v1) | Báo động nhầm |
|---|---|---|---|
| điểm trên GuitarSet | 1,0 | 26,6 | 0,1% |
| điểm trên SWD | 1,0 | 57,8 | 2,2% |
| nhận ra hợp âm trưởng `maj` | 3,0 | 76,5 | khoảng 0% |
| nhận ra chỗ không có hợp âm, N | 3,0 | 57,2 | 3,7% |
| nói nhầm là không có hợp âm (được **tăng** nhiều nhất) | 1,0 | 1,3 | khoảng 0% |
| nhận ra hợp âm `7` | 5,0 | 29,2 | 4,5% |
| nhận ra `min7` | 2,0 | 11,6 | 4,9% |
| điểm hợp âm bốn nốt, chưa chỉnh số lượng | 2,5 | 19,2 | 5,0% |
| nhận ra hợp âm thứ `min` (trước đây là 3,0) | 5,0 | 56,0 | khoảng 0%* |
| đúng hợp âm thứ (mục mới) | 3,0 | 64,7* | khoảng 0%* |

- **"Đúng hợp âm thứ" nghĩa là:** nhãn đúng là `min` hoặc `min7`, và F ghi một trong hai loại đó với đúng nốt gốc. Khi F nói "bốn nốt" nhiều hơn, một số `min` sẽ thành `min7`: ba nốt chính vẫn đúng, đó là lỗi nhỏ. Mất hẳn hợp âm thứ mới là lỗi lớn. Vì vậy mục này giữ chặt, còn `min` thường được nới ra.
- **`maj7` chỉ báo cáo,** vì trong 110 bài chỉ có 0,12 giờ.
- **Khả năng có ít nhất một giới hạn bị vượt do may rủi** là 0,7 đến 2,4%* theo mức dao động của F-AAM-v1, và nhiều nhất khoảng 17% theo các thí nghiệm dao động mạnh hơn.
- Nếu R nói "bốn nốt" ít hơn C0 thì có thể vượt giới hạn dù tai không kém đi. Khi đó báo cáo phải ghi là "nói ít hơn", không ghi là "có hại".

## 9. Các kết luận có thể có, xét theo thứ tự

| Kết luận | Khi nào | Làm gì |
|---|---|---|
| INVALID (không hợp lệ) | một phép kiểm tra kỹ thuật không đạt, hoặc thiếu lần chạy | không kết luận; sửa nguyên nhân, giữ nguyên protocol |
| RWC HURTS (RWC có hại) | R kém C1 từ 1,0 điểm chung, hoặc từ 2,0 điểm hợp âm bốn nốt ở cùng số lượng | đóng lại |
| **RWC HELPS** (RWC có ích) | E1–E5 và mọi giới hạn đều đạt | R chỉ là **ứng viên** |
| NOT ADOPTED: LIMIT (không dùng, vì một giới hạn) | E1–E5 đạt nhưng một giới hạn không đạt | đóng lại; nêu rõ giới hạn nào và khả năng báo động nhầm |
| NOT ADOPTED: CHECKS DISAGREE (không dùng, vì các kiểm tra không thống nhất) | E1 đạt nhưng E2, E3, E4 hoặc E5 không đạt | đóng lại; nêu rõ kiểm tra nào |
| NO USEFUL GAIN (không đủ lợi) | mọi trường hợp còn lại | đóng lại; ghi rõ nếu khoảng tin cậy vẫn chạm 2,0 |

Có bốn ghi chú được in ra khi đúng, và không bao giờ làm đổi kết luận:

- "Nói nhiều hơn chứ không đúng hơn": điểm chưa chỉnh số lượng tăng từ 3,0 nhưng E1 không đạt.
- "Nhờ học thêm, không phải nhờ RWC": C1 hơn C0 từ 2,0 điểm ở cùng số lượng.
- "Điểm chung cũng tăng": R hơn cả C1 và C0 từ 1,0 điểm chung.
- "Chỉ nhờ vài bài": bỏ năm bài có nhiều hợp âm bốn nốt nhất thì E1 xuống dưới 2,0.

## 10. Khả năng đạt

**Khả năng đạt cả E1 và E3*.** "Dao động" là mức chênh giữa các seed; ở F-AAM-v1 là 0,86 đến 0,97.

| Mức lợi thật, ở cùng số lượng | Dao động 0,9 | Dao động 1,3 |
|---|---|---|
| +1,0 | 0% | 1% |
| +2,0 | 33% | 33% |
| +2,5 | 85% | 73% |
| +3,0 | 99% | 95% |

- Các điều kiện còn lại và các giới hạn làm khả năng này thấp hơn. Nếu lợi thật là 3 điểm, bản khóa ước tính khoảng 8 trên 10 lần sẽ kết luận RWC HELPS.
- Nếu RWC không có ích gì thì gần như không thể đạt nhờ may mắn.
- **Mức yêu cầu này khá cao.** Nếu C1 lại hơn C0 khoảng 1,3 điểm thì R phải hơn C0 khoảng 3,3 điểm.

## 11. Sau đó làm gì, chốt từ bây giờ

- **Nếu RWC có ích:** ứng viên là bản R ở lượt 8.000, seed 20310110, ghi rõ là phi thương mại và để riêng với F hiện tại. F + HMM hiện tại vẫn được dùng cho đến khi đủ [các điều kiện đã định](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại).
- **Nếu không:** thôi dùng RWC cho F (FRWC-D6). Không thử tỷ lệ khác, cách bỏ nhãn khác, danh sách bài khác, không thêm seed và không dùng checkpoint được chọn để cứu kết quả. L8 trên bài hát vẫn là cách train gốc.
- **Khi đó, ứng viên tiếp theo** của coordinator là JazzSAMBA. Việc tải và việc audit đều phải được duyệt riêng.

**Kết quả (29/12/2026):** RWC có ích, nên áp dụng dòng đầu tiên: R ở seed 20310110 là ứng viên, và F + HMM hiện tại vẫn được dùng ([kết quả](#train-29122026-rwc-helps-chỉ-là-ứng-viên)).

## 12. Chi phí

| Mục | Chi phí |
|---|---|
| Tải dữ liệu | không có |
| Chuẩn bị dữ liệu | **đã xong**: 16 giây |
| GPU trên Kaggle | **đã xong**: 18 lần chạy, 23.566 giây, tức 6,5 giờ. Cùng cách làm này ở F-AAM-v1 mất 24.646 giây, tức 6,8 giờ |
| Giới hạn GPU (cố định) | 45 phút mỗi lần chạy, tổng 9 giờ, tính cả lần chạy bị dừng |
| Một phiên Kaggle | khoảng 7 đến 8 giờ, tính cả phần chuẩn bị. Sau 9,5 giờ thì không bắt đầu seed mới |

## 13. Các bước chạy

| Bước | Ai làm | Việc | Trạng thái |
|---|---|---|---|
| a | coordinator (phiên chính) | chuẩn bị dữ liệu | xong ngày 28/12/2026, đạt 7 trên 7 |
| b | coordinator | ghim mã, commit, đặt tag `exp/f-rwc-v1`, đưa lên GitHub | xong ngày 28/12/2026: `ccb89e0`, tag đã có trên GitHub |
| c | PhatLavar | chạy t07 trên Kaggle | đã xong; không chạy lại |
| d | PhatLavar | gửi lại file kết quả | đã xong; đã chấm và kiểm chứng ngày 29/12/2026 ([kết quả](#train-29122026-rwc-helps-chỉ-là-ứng-viên)) |

PhatLavar không phải nghe hay kiểm tra gì bằng tay.

**Bước c, trên Kaggle (đã xong; giữ lại để tra cứu).** Mất khoảng 7 đến 8 giờ. Notebook tự lấy code từ GitHub ở tag `exp/f-rwc-v1`; nếu chưa có tag này, nó dừng ngay ở ô đầu tiên.

1. Tải `runs/exports/f-rwc-v1-inputs.zip` (34.300.950 byte) lên Kaggle thành một dataset mới, để chế độ **PRIVATE**.
2. Nhập [t07_f_rwc.ipynb](../../notebooks/teachers/t07_f_rwc.ipynb) thành notebook **PRIVATE**. Bật Internet, chọn một GPU T4 và gắn dataset vừa tạo.
3. Chạy hết các ô từ trên xuống dưới, một lượt. Notebook chỉ in tiến độ, không in điểm.

**Bước d (đã xong; giữ lại để tra cứu):** tải `f-rwc-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một phép kiểm tra trước khi train không đạt:** dừng lại và gửi thông báo lỗi. Một nguyên nhân đã biết là Kaggle đổi phiên bản phần mềm: dữ liệu bài hát phải trùng mã với F-AAM-v1, mà mã đó tính cả phiên bản thư viện.

**Nếu bị dừng giữa chừng, hoặc quá 9,5 giờ:**

1. Chạy ô xuất kết quả. Ô này liệt kê các lần chạy còn thiếu và cố ý báo lỗi ở cuối. Tải file ZIP chưa đủ đó về.
2. Mở phiên thứ hai, gắn cả file ZIP đó và dataset đầu vào.
3. Nếu có seed đang chạy dở, ghi lý do vào `RESTART_CAUSE`, ví dụ `{20310120: "Kaggle session ended"}`.
4. Chạy lại tất cả các ô. Seed nào đã đủ ba lần chạy thì được giữ; seed dở dang chạy lại từ đầu.

Kết quả được chấm bằng CPU trên máy của PhatLavar. Lệnh chấm nằm ở [bản tiếng Anh](F_RWC_V1.md#13-run-steps).

## 14. Các quyết định đã khóa

PhatLavar đã duyệt cả bảy quyết định theo đề xuất.

| Mã | Quyết định |
|---|---|
| **FRWC-D1** | Ba nhánh, 6 seed mới, 93 bài, 4 đoạn RWC mỗi lượt; checkpoint cuối quyết định |
| **FRWC-D2** | Giữ mọi nhãn RWC |
| **FRWC-D3** | Thành công nghĩa là: ở cùng số lượng, R đúng nhiều hơn cả hai nhánh kia ít nhất 2 điểm |
| **FRWC-D4** | Điểm chung không giảm, và giữ được mười giới hạn ở [mục 8](#8-mười-giới-hạn-an-toàn) |
| **FRWC-D5** | Kiểm tra Kaggle bằng mười đoạn AAM, để không phải gửi audio của RWC đi |
| **FRWC-D6** | Nếu không đạt thì thôi dùng RWC cho F |
| **FRWC-D7** | Model nào học RWC, và student của nó, đều là phi thương mại và để riêng |

## 15. Cách hiểu những chỗ bản khóa còn để ngỏ

Config ghi 21 mục `implementer_readings`. Các mục chính:

- **Chạy lại checkpoint:** khi chưa cộng con số nào, kết quả phải trùng với dự đoán đã lưu. Mỗi checkpoint chỉ được lệch nhiều nhất 0,01% số thời điểm (khoảng 25 trên 257.382); hơn thế là INVALID. Bản khóa chỉ ghi "một vài".
- **Dữ liệu bài hát:** bản dựng lại trên Kaggle phải trùng ba mã của F-AAM-v1. Nếu không, notebook dừng trước khi train.
- **Cùng số lượng:** nếu còn lệch quá 0,01 điểm thì cả thí nghiệm là INVALID.
- **Đúng bằng mức yêu cầu** thì đạt. Riêng E2, đầu dưới phải lớn hơn 0. Kém đúng 1,0 hoặc 2,0 điểm thì là RWC HURTS.
- **Giới hạn bị vượt** luôn được báo cáo, nhưng chỉ làm đổi tên kết luận khi E1 đến E5 đều đạt.

## 16. Licence

**Mọi model học từ RWC, và mọi student học từ model đó, đều là phi thương mại.** Đây là luật của dự án, không phải tư vấn pháp lý. Ghi chú này nằm trong mọi thư mục kết quả của nhánh R và trong file ZIP kết quả.

Phần ghi công của RWC-Pop (CC BY-NC 4.0) và AAM (CC BY 4.0) nằm ở [bản tiếng Anh](F_RWC_V1.md#16-licence). Audio của RWC không được gửi đi. File ZIP đầu vào, dataset và notebook trên Kaggle đều để riêng tư.

## 17. Kết quả sẽ không cho biết

- **F nghe bài mới tốt đến đâu.** Đây là thí nghiệm thứ sáu trong loạt này dùng đúng 110 bài đó. RWC được chọn vì F hay thiếu hợp âm bốn nốt ở chính các bài này, và thước đo cũng được chọn sau khi đã xem chúng. Nếu đạt thì chỉ có nghĩa là "có triển vọng trên các bài này".
- Bất cứ điều gì về nhạc jazz, student hay HMM.
- Tỷ lệ khác, bỏ bớt nhãn hay thêm bài thì có tốt hơn không.
- `maj7` có tốt lên không: 110 bài này có quá ít.
- Phần nào của RWC giúp F: hợp âm bốn nốt, phong cách thu âm, hay chỉ vì có thêm bài khác nhau.

### CHƯA kiểm chứng

- RWC có giúp F trên những bài ngoài 110 bài này hay không.
- Các số có dấu *. Phần mềm chấm điểm đã ra lại đúng các mức chênh và mức dao động ở cùng số lượng trên các lần chạy của F-AAM-v1 ([mục 18](#kiểm-tra-code)); các số khác chưa được tính lại.
- Mọi khả năng báo động nhầm và khả năng đạt đều tính từ các thí nghiệm không có RWC.
- Nhãn và MIDI của RWC có được làm độc lập với nhau không.

Những điểm verifier còn để ngỏ sau khi chạy:

- Chưa train lại trên GPU để so.
- Trọng số lúc bắt đầu: mã kiểm tra tính trên máy của PhatLavar khác với mã trên Kaggle, giống như ở F-AAM-v1. Chưa chứng minh được nguyên nhân.
- File `NON-COMMERCIAL.txt` ở thư mục ngoài cùng của ZIP kết quả không nằm trong danh sách file đã ghi mã. Nội dung của nó khớp với config.
- Chưa kiểm tra dataset và notebook trên Kaggle có thật sự để riêng tư hay không.
- Đặc trưng của RWC mới được tính lại từ audio cho 4 bài, ở AUX-AUDIT-v3.

## 18. Kết quả

### Chuẩn bị dữ liệu (28/12/2026): đạt cả 7 phép kiểm tra

Receipt: [data-stage.json](../../reports/teachers/f-rwc-v1/data-stage.json), chạy ở `e7bdae6`, commit trong `ccb89e0`. Đây là kiểm tra dữ liệu, không phải kết quả về teacher F.

| Phép kiểm tra | Kết quả |
|---|---|
| 1. Mã kiểm tra | 8 receipt của audit, 5 mã của nhãn và 93 file đặc trưng đều khớp |
| 2. Bài hát | 93 bài; bảy bài bị loại đều không có mặt |
| 3. Số lượng | 2.297 đoạn, 233.605 thời điểm có nhãn, 6,027 giờ |
| 4. Nhãn | hai chương trình đọc 243.384 thời điểm, không chỗ nào khác nhau |
| 5. Độ lớn | mức giữa là 3,016 trên mọi thời điểm và 3,039 ở chỗ có hợp âm; cho phép −0,53 đến 4,96 |
| 6. Trùng bài | không trùng tên nào với 883 tên bài Billboard |
| 7. File ZIP | mười đoạn AAM, không có audio của RWC |

**Dữ liệu để train:** `runs/exports/f-rwc-v1-inputs.zip`, 34.300.950 byte, sha256 `d553b06d655c61c6c94d1a5a24287373246bbdeceb7a7f81ef9f0c10a07a80fa`, để **PRIVATE**. Các mã kiểm tra nằm trong config.

### Kiểm tra code

- **Test:** phiên chính chạy trên nội dung của `e7bdae6`: 53 file test, tất cả đều đạt. Lần chạy này không có receipt.
- **F-AAM-v1 không bị ảnh hưởng:** thứ tự các đoạn học của nó không đổi.
- **Chấm thử trên các lần chạy cũ của F-AAM-v1, ở cùng số lượng:** C1 hơn C0 1,29; A kém C1 0,25; A hơn C0 0,80, đúng như mục 11 của bản khóa. **Đây là kiểm tra phần mềm, không phải kết quả về RWC.**

### Train (29/12/2026): RWC HELPS, chỉ là ứng viên

**Kết luận: RWC HELPS (RWC có ích). E1 đến E5 và cả mười giới hạn đều đạt. Nhánh R chỉ là ứng viên: F + HMM hiện tại vẫn là teacher của dự án.** Result-verifier dùng phần mềm chấm điểm riêng, không mở `verdict.json`, và ra cùng kết luận.

**Đây vẫn là 110 bài cũ, được dùng lần thứ sáu trong loạt thí nghiệm này. Kết quả chỉ có nghĩa là có triển vọng trên các bài này, không nói gì về bài mới.**

Cả 18 lần chạy đều xong trên Kaggle: tổng 23.566 giây, tức 6,5 giờ GPU theo bản ghi của các lần chạy, giới hạn là 9 giờ. Giờ ghi trong file ZIP trải dài khoảng 6,9 giờ. Mỗi lần chạy C0 mất 953 đến 999 giây, C1 mất 1.456 đến 1.516 giây, R mất 1.450 đến 1.499 giây. Kaggle tính ra đúng đặc trưng của mười đoạn AAM như trên máy (chênh lệch lớn nhất là 0). Bước kiểm tra dữ liệu đầu vào đạt, và dữ liệu bài hát trùng mã với F-AAM-v1 ([kết quả kiểm tra](../../reports/teachers/f-rwc-v1/returned/)). File kết quả: `runs/imports/f-rwc-v1-results.zip`, 598.450.688 byte, sha256 `bb12a41816d67cd8707e777d07a4ee651f630856a79e1305f482a751c8cb3514`. Receipt: [verdict.json](../../reports/teachers/f-rwc-v1/verdict.json), commit `94a7fa6`.

#### Từng điều kiện

Trung bình 6 seed, tính bằng điểm phần trăm:

| Điều kiện | Kết quả | |
|---|---|---|
| **E1**, điểm hợp âm bốn nốt ở cùng số lượng, R hơn C1 ít nhất 2,0 | **+4,31** | đạt, ở cả 6 seed |
| E2, khoảng tin cậy 95% của E1 nằm hẳn trên 0 | [1,75; 7,17] | đạt |
| E3, cũng thước đo đó, R hơn C0 ít nhất 2,0 | +4,83 | đạt |
| E4, điểm chung, R không kém C1 và không kém C0 | +1,90 và +1,80 | đạt |
| E5, như E1 ở checkpoint được chọn, R không kém C1 | +3,38 | đạt |

**Bốn ghi chú ở [mục 9](#9-các-kết-luận-có-thể-có-xét-theo-thứ-tự):**

- "Điểm chung cũng tăng": có. R hơn cả hai nhánh kia ít nhất 1,0 điểm chung.
- "Nhờ học thêm, không phải nhờ RWC": không. Ở cùng số lượng, C1 chỉ hơn C0 0,62 điểm, nên riêng việc học lại bài cũ không giải thích được mức tăng này.
- "Chỉ nhờ vài bài": không. Bỏ năm bài có nhiều hợp âm bốn nốt nhất thì E1 là +5,57.
- "Nói nhiều hơn chứ không đúng hơn": không, vì E1 đạt.

#### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint cuối (trừ khi ghi khác), giữ nguyên câu trả lời của F. Đo trên Billboard dev, trừ hai dòng cuối:

| Thước đo | C0 (chỉ bài hát) | C1 (thêm bài hát) | R (thêm RWC-Pop) |
|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev (điểm chung)** | 53,42 | 53,32 | 55,22 |
| Điểm chung, checkpoint được chọn | 53,72 | 53,56 | 55,07 |
| **Điểm hợp âm bốn nốt, chưa chỉnh số lượng** | 16,72 | 19,35 | 26,33 |
| Phần thời gian F nói "bốn nốt" | 9,92 | 11,35 | 13,39 |
| Nhận ra `min7` | 11,00 | 15,29 | 30,02 |
| Nhận ra `7` | 24,68 | 26,30 | 26,99 |
| Nhận ra `maj7` (chỉ báo cáo: 0,12 giờ trong 27 bài) | 0,85 | 1,70 | 8,19 |
| Nhận ra `maj` | 77,02 | 76,17 | 77,06 |
| Nhận ra `min` | 55,76 | 54,92 | 54,89 |
| Đúng hợp âm thứ | 63,26 | 64,71 | 67,72 |
| Nhận ra chỗ không có hợp âm, N | 57,59 | 57,12 | 57,90 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 1,17 | 1,27 | 1,16 |
| Điểm trên GuitarSet | 26,76 | 26,79 | 27,47 |
| Điểm trên SWD | 56,40 | 56,24 | 57,07 |

#### Chênh lệch ở từng seed

Bốn cột đầu là điểm hợp âm bốn nốt ở cùng số lượng, hai cột cuối là điểm chung. Số âm nghĩa là kém hơn:

| Seed | R hơn C1 (E1) | R hơn C0 (E3) | C1 hơn C0 | R hơn C1, được chọn (E5) | Điểm chung, R hơn C1 | Điểm chung, R hơn C0 |
|---|---|---|---|---|---|---|
| 20310110 | +4,14 | +5,93 | +1,89 | +3,45 | +2,01 | +2,18 |
| 20310120 | +5,22 | +5,06 | −0,05 | +3,42 | +2,52 | +1,79 |
| 20310130 | +3,96 | +4,64 | +0,78 | +3,76 | +1,96 | +1,97 |
| 20310140 | +4,45 | +3,55 | −0,24 | +3,84 | +1,38 | +1,33 |
| 20310150 | +4,52 | +4,81 | +0,03 | +3,83 | +1,98 | +1,60 |
| 20310160 | +3,57 | +4,98 | +1,32 | +1,97 | +1,54 | +1,97 |
| **Trung bình** | **+4,31** | **+4,83** | **+0,62** | **+3,38** | **+1,90** | **+1,80** |
| Khoảng tin cậy 95% theo bài | [1,75; 7,17] | [2,16; 7,74] | [−0,19; 1,43] | [0,74; 6,17] | [1,24; 2,60] | [1,09; 2,56] |

Khi cho mọi nhánh nói "bốn nốt" ở 10, 12, 15 và 20% thời gian, R hơn C1 lần lượt 3,08; 3,76; 4,81 và 5,78 điểm. Phần này chỉ để báo cáo.

#### Các giới hạn an toàn: cả mười mục đều đạt

So R với C0 ở checkpoint cuối, tính bằng điểm phần trăm:

| Mục | Giới hạn | Trung bình | Seed tệ nhất | |
|---|---|---|---|---|
| điểm trên GuitarSet | −1,0 | +0,72 | +0,18 | đạt |
| điểm trên SWD | −1,0 | +0,67 | −0,35 | đạt |
| nhận ra `maj` | −3,0 | +0,04 | −0,69 | đạt |
| nhận ra chỗ không có hợp âm, N | −3,0 | +0,32 | −3,31 | đạt |
| nói nhầm là không có hợp âm (giới hạn trên) | +1,0 | −0,01 | +0,27 | đạt |
| nhận ra `7` | −5,0 | +2,30 | −0,86 | đạt |
| nhận ra `min7` | −2,0 | +19,02 | +17,55 | đạt |
| điểm hợp âm bốn nốt, chưa chỉnh số lượng | −2,5 | +9,62 | +7,45 | đạt |
| nhận ra `min` | −5,0 | −0,87 | −2,58 | đạt |
| đúng hợp âm thứ | −3,0 | +4,46 | +3,60 | đạt |

#### Phần tăng nằm ở đâu

- **Chủ yếu ở `min7`** (hợp âm thứ có thêm nốt bảy). Khả năng nhận ra loại này là 11,00 ở C0, 15,29 ở C1 và 30,02 ở R. So với C0, seed nào cũng tăng, từ 17,6 đến 20,5 điểm.
- **`7` gần như không đổi:** R chỉ hơn C1 0,69 điểm, tùy seed từ −0,25 đến +1,64. So với C0 thì R hơn 2,30, nhưng phần lớn mức đó C1 cũng đã có.
- **`maj7` có quá ít dữ liệu** để kết luận (0,12 giờ trong 27 bài).
- **Khả năng nhận ra chỗ không có hợp âm (N) dao động mạnh theo seed:** từ −3,31 đến +4,03 so với C0. Giới hạn tính trên mức trung bình, là +0,32.
- Khi bài hát có `min7`, F ghi thành `min` thường ở 54,9% thời gian (C0), 52,8% (C1) và 43,0% (R). Ngược lại, `min` bị ghi thành `min7` ở 4,9%, 6,8% và 8,6%. Đây là trung bình 6 seed của các số trong receipt.

Thí nghiệm không kiểm tra phần nào của RWC đã giúp F ([mục 17](#17-kết-quả-sẽ-không-cho-biết)).

#### Ứng viên

| Mục | Giá trị |
|---|---|
| Model | nhánh R, seed 20310110, lượt 8.000 (`last.pt`), đã chọn từ trước khi chạy |
| Mã trạng thái | `e6b822aa08aaa738379e63b3368f4d931108930a2d04c0ca13ebddecdf6ccf32` |
| Nằm ở đâu | trong file ZIP kết quả, `full/20310110/R/` |
| Quyền sử dụng | **PHI THƯƠNG MẠI**, mọi student của nó cũng vậy. Để riêng với F hiện tại |

**Ứng viên này chưa thay teacher.** Các điều kiện để thay là các điều kiện ở mục 6 của bản khóa ([mục 11](#11-sau-đó-làm-gì-chốt-từ-bây-giờ)), và chưa được lên lịch.

#### Verifier đã kiểm tra gì

Không có file `result-verification.json`; ghi chép của verifier nằm trong handoff.

- Tính nguyên vẹn của file, việc ghép cặp, thứ tự các đoạn đã học và đặc trưng trên Kaggle: đạt ở cả 18 lần chạy.
- **Làm lại bước chuẩn bị dữ liệu:** 93 bài, 2.297 đoạn, 233.605 thời điểm có nhãn, không nhãn nào khác, không có audio của RWC.
- Chạy lại 18 checkpoint cuối và 18 checkpoint được chọn: không thời điểm nào khác.
- E1 đến E5, các giới hạn và các ghi chú, bằng phần mềm chấm điểm riêng.

Những gì verifier không kiểm tra được thì xem ở [mục 17](#chưa-kiểm-chứng).

#### Bước tiếp theo

**PhatLavar quyết định ngày 29/12/2026:** RWC-Pop đã đủ điều kiện nhưng chưa đưa vào bộ dữ liệu train chính thức của F. Trước hết tìm và kiểm tra thêm dataset mới, sau đó gộp các bộ đạt yêu cầu để train chung. L8 trên bài hát vẫn là cách train gốc ([hướng đi và bước tiếp theo](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#hướng-đi-và-cập-nhật-khảo-sát--29-december-2026)). Không chạy lại t07. **Nay đã quyết định:** [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd) đưa RWC-Pop vào bộ train chính thức.
