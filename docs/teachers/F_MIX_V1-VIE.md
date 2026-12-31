# F-MIX-v1: bộ dữ liệu train chính thức của teacher F sẽ gồm những gì?

[English](F_MIX_V1.md)

**Trạng thái (30/12/2026): đã chạy trên Kaggle và đã được kiểm chứng độc lập. Kết luận: SONGS + RWC. Bộ train chính thức của F là bài hát + RWC-Pop, như nhánh R; BPSD v3 không được nhận. Đây là công thức dữ liệu, không phải việc thay teacher.** Xem [kết quả](#train-30122026-bài-hát--rwc-không-nhận-bpsd). Protocol LOCKED by PhatLavar ngày 29/12/2026; nguyên văn ở [phụ lục, tiếng Anh](F_MIX_V1.md#appendix-a-locked-protocol).

**Bước tiếp theo (cập nhật 30/12/2026):** [F-POP-v1](F_POP_V1-VIE.md), lần thử dữ liệu cuối cùng cho F, đã được khóa. Không chạy lại t08.

**Những gì giữ nguyên:** teacher (model "thầy" của dự án) đang dùng vẫn là F + HMM hiện tại. Độ dài train vẫn là 8.000 lượt như L8. GuitarSet người chơi 04, Billboard test và Billboard `train_hidden` vẫn được giữ kín.

| Mục | Đường dẫn |
|---|---|
| Config | [f-mix-v1.json](../../configs/teachers/f-mix-v1.json) |
| Notebook | [t08_f_mix.ipynb](../../notebooks/teachers/t08_f_mix.ipynb), ghim ở tag `exp/f-mix-v1` (tag là tên ghim một phiên bản code) |
| Commit | `045d3b4` (code, test, notebook), `21090b4` (chuẩn bị dữ liệu và ghim mã). Tag `exp/f-mix-v1` trỏ vào `21090b4`. Kết luận: `50d6aa9` |
| Receipt | dữ liệu và code: [data-stage.json](../../reports/teachers/f-mix-v1/data-stage.json), [setup-verification.json](../../reports/teachers/f-mix-v1/setup-verification.json); train: [verdict.json](../../reports/teachers/f-mix-v1/verdict.json), [parity.json](../../reports/teachers/f-mix-v1/returned/parity.json), [input-check.json](../../reports/teachers/f-mix-v1/returned/input-check.json) |

**Các từ dùng trong trang này.**

- **Hợp âm bốn nốt:** gồm `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy). N là "không có hợp âm".
- **Điểm hợp âm bốn nốt:** trong những lúc bài hát thật sự có hợp âm bốn nốt, F ghi đúng hoàn toàn được bao nhiêu phần trăm.
- **So ở cùng số lượng:** trước khi so điểm, ta chỉnh cho hai nhánh nói "hợp âm bốn nốt" nhiều bằng nhau ([cách làm](F_RWC_V1-VIE.md#so-ở-cùng-số-lượng-là-làm-gì)).
- **Tác phẩm:** một chương nhạc của Beethoven. BPSD có 3 hoặc 4 bản thu cho mỗi tác phẩm.

Số có dấu * được đo, mô phỏng hoặc tính trước khi khóa và **không có receipt**. Chỗ nào ghi "đoán" là dự báo.

## 1. Câu hỏi

Bộ dữ liệu train chính thức của F nên là **bài hát + RWC-Pop + BPSD v3**, **bài hát + RWC-Pop**, hay **chỉ bài hát**? "Chính thức" ở đây là công thức dữ liệu, không phải việc thay teacher đang dùng.

**Những cách giải thích khác phải loại trừ:**

- "BPSD có ích, nhưng thêm bốn đoạn bài hát cũng được như vậy." Vì thế nhánh R có thêm bốn đoạn bài hát ở đúng chỗ đó.
- "BPSD trông tốt chỉ vì RWC tốt." Vì thế BPSD được so với R, không so với C0.
- "F chỉ nói 'hợp âm bốn nốt' nhiều hơn thôi." Vì thế phải so ở cùng số lượng.

## 2. Những gì đã biết

| Dữ liệu | Tình trạng |
|---|---|
| RWC-Pop | đã giúp F trong [F-RWC-v1](F_RWC_V1-VIE.md#train-29122026-rwc-helps-chỉ-là-ứng-viên): hơn C1 4,31 điểm và hơn C0 4,83 điểm ở cùng số lượng, trên đúng 110 bài này |
| BPSD v3 | đã qua kiểm tra ([AUX-AUDIT-v4](../baselines/AUX_AUDIT_V4-VIE.md)), và trước thí nghiệm này chưa từng train. Qua kiểm tra không có nghĩa là sẽ giúp F |
| AAM | cũng từng qua kiểm tra mà không giúp được ([F-AAM-v1](F_AAM_V1-VIE.md#train-28122026-no-useful-gain)) |

Coordinator (phiên chính) đã xem hai dự án liên quan trên GitHub, không chép code. Cả hai đều gộp nhiều bộ dữ liệu để train, nhưng không so sánh có và không có từng bộ ([chi tiết, tiếng Anh](F_MIX_V1.md#2-what-is-known)).

## 3. Ba nhánh

| Nhánh | Mỗi lượt học gồm | Công thức |
|---|---|---|
| **C0** | 16 đoạn bài hát | chỉ bài hát, tức cách train gốc L8, train lại từ đầu |
| **R** | 16 đoạn bài hát + 4 đoạn RWC + **4 đoạn bài hát học lại** | bài hát + RWC |
| **RB** | 16 đoạn bài hát + 4 đoạn RWC + **4 đoạn BPSD** | bài hát + RWC + BPSD |

- **R và RB chỉ khác nhau ở bốn đoạn in đậm.** Với cùng một seed (số khởi tạo ngẫu nhiên), 16 đoạn bài hát, 4 đoạn RWC và trọng số lúc đầu đều giống nhau.
- **Bốn đoạn học lại trong R** gồm 1 GuitarSet, 1 SWD và 2 Billboard, như nhánh C1 của F-RWC-v1.
- **Cách tính lỗi:** 16 đoạn bài hát chiếm 16/24, tám đoạn thêm chiếm 8/24. Riêng RWC chiếm 16,7%; ở F-RWC-v1 là 20%.
- **Sáu seed mới:** 20320110, 20320120, 20320130, 20320140, 20320150, 20320160. Tổng cộng 18 lần chạy.
- **Giữ nguyên:** 8.000 lượt, tốc độ học của L8, cấu trúc model, dữ liệu đầu vào; không HMM, không dừng sớm.
- **Không có nhánh C1.** Vì vậy ở đây, chỉ so R với C0 thì không biết phần lợi đến từ RWC hay từ việc học thêm tám đoạn bất kỳ. Câu đó dựa vào F-RWC-v1: chỉ học lại bài cũ thì hơn C0 0,62 điểm.

## 4. Chọn đoạn BPSD như thế nào

| Điểm cần chốt | Cách làm |
|---|---|
| Bản thu | 124 bản đã được nhận, đủ 32 tác phẩm |
| Cách chọn | chọn tác phẩm trước, bài dài thì dễ được chọn hơn; sau đó chọn một đoạn, từ bản thu nào cũng được |
| Độ dài | số đoạn trung bình của các bản thu, nên tác phẩm có 3 bản cũng được tính như có 4 |
| `maj7` | bỏ qua, vì quá ít tác phẩm có |
| Đoạn chép lại (4,3% thời gian) | giữ |
| Chỗ nghỉ mà vẫn ghi hợp âm | giữ; BPSD không có nhãn N. Chỗ hoàn toàn im lặng thì bỏ qua |

**Vì sao chọn theo tác phẩm?** Bốn bản thu của một bài không thể tính là bốn bài. **Vì sao theo độ dài?** Như vậy mỗi đoạn nhạc được nghe 23 đến 26 lần* trong một lần chạy. Nếu chọn đều các tác phẩm thì sẽ lệch, từ 16 đến 45 lần*.

**So với R, nhánh RB được nghe nhiều hơn và ít hơn những gì***:

| `7` | `min7` | `maj7` | N | Tất cả nhãn |
|---|---|---|---|---|
| **+27,1%** | −9,2% | −13,1% | −17,3% | +2,7% |

Ở F-RWC-v1, nhánh R nghe ít hợp âm `7` hơn C1 6,5%*. Vì vậy chưa thí nghiệm nào thử cho F nghe nhiều `7` hơn; lần này BPSD làm việc đó. Tuy nhiên RWC là nhạc pop, giống 110 bài dùng để đo, còn BPSD là piano cổ điển.

## 5. Bảy phép kiểm tra dữ liệu tự động

Đã làm trên máy của PhatLavar, trước khi train. Nếu dừng ở đây thì là lỗi code hoặc lỗi file, không phải kết luận về dữ liệu. **Audio của RWC và BPSD không được mở và không được gửi đi.**

| Phép kiểm tra | Luật |
|---|---|
| 1. Mã kiểm tra | dữ liệu RWC lấy từ ZIP của F-RWC-v1, receipt của audit, ZIP của BPSD và 124 file đặc trưng đều đúng mã |
| 2. Bản thu | đúng 124 bản đã được nhận; bốn bản bị loại không có mặt |
| 3. Số lượng | RWC 2.297 đoạn và 233.605 thời điểm; BPSD 5.096 đoạn và 535.007 thời điểm, số giờ khớp với audit |
| 4. Nhãn | một chương trình thứ hai đọc lại nhãn BPSD, không thời điểm nào được khác |
| 5. Độ lớn | mức giữa nằm trong khoảng −0,53 đến 4,96, cho cả bộ và cho từng nhóm bản thu |
| 6. Trùng bài | không tác phẩm nào trùng tên với 883 tên bài Billboard |
| 7. File ZIP | audio duy nhất bên trong là mười đoạn AAM |

Kết quả ở [mục 18](#18-kết-quả).

## 6. Checkpoint nào quyết định

**Checkpoint cuối (lượt 8.000), cho mọi nhánh.** Checkpoint là bản model được lưu giữa chừng. Checkpoint "được chọn" chỉ dùng trong điều kiện P4.

## 7. Luật quyết định

Đo trên 110 bài Billboard dev, lấy trung bình 6 seed, tính bằng điểm phần trăm. Đúng bằng mức yêu cầu là đạt. **Xét RWC trước; BPSD chỉ được xét nếu RWC đạt.**

**Bước 1: công thức mới có hơn cách train gốc không?** So R với C0, và riêng RB với C0:

| Điều kiện | Luật |
|---|---|
| B1 | điểm hợp âm bốn nốt ở cùng số lượng: hơn ít nhất **2,0** |
| B2 | khoảng tin cậy 95% của mức chênh đó nằm hẳn trên 0 |
| B3 | điểm chung của mọi hợp âm không kém |
| B4 | giữ được mười giới hạn bên dưới |

**Bước 2: BPSD có thêm được gì không?** So RB với R, sau khi chỉnh R nói "bốn nốt" nhiều bằng RB:

| Điều kiện | Luật |
|---|---|
| **P1, chính** | điểm hợp âm bốn nốt ở cùng số lượng: hơn ít nhất **1,0** |
| P2 | khoảng tin cậy 95% của mức chênh đó nằm hẳn trên 0 |
| P3 | điểm chung không kém |
| P4 | như P1 nhưng ở checkpoint được chọn: không kém |
| P5 | giữ được mười giới hạn, so với R |
| P6 | RB đạt B1 đến B4 |

**Mười giới hạn an toàn,** tính trên câu trả lời của F, chưa chỉnh gì. Mỗi mục được giảm nhiều nhất:

| Mục | Mức |
|---|---|
| điểm trên GuitarSet; điểm trên SWD | 1,0 mỗi mục |
| nhận ra hợp âm trưởng `maj`; chỗ không có hợp âm N; đúng hợp âm thứ | 3,0 mỗi mục |
| nhận ra hợp âm thứ `min`; nhận ra `7` | 5,0 mỗi mục |
| nhận ra `min7` | 2,0 |
| điểm hợp âm bốn nốt, chưa chỉnh số lượng | 2,5 |
| nói nhầm là không có hợp âm (được **tăng** nhiều nhất) | 1,0 |

- **Vì sao so cả với R?** RWC đã giúp F nhận ra `min7` nhiều hơn C0 19 điểm. BPSD có thể làm mất gần hết phần đó mà vẫn đạt khi so với C0.
- **Do may rủi,** có ít nhất một giới hạn bị vượt trong 4,0%* trường hợp khi so với R, và 0,4%* khi so với C0.
- **Vì sao không chỉ xét riêng `7`?** Như vậy sẽ bỏ sót lỗi dễ gặp nhất: F đổi `min7` thành `7`. Điểm riêng của `7` vẫn được báo cáo, nhưng không phải một cách khác để đạt.

### Vì sao BPSD chỉ cần 1,0 điểm, không phải 2,0

- Mức 2,0 trước đây có ba lý do. Hai lý do không còn: R đã có phần học lại bài cũ, và BPSD chỉ đòi ghi công, không thêm hạn chế nào.
- Lý do thứ ba là các bài hát dao động. P2 lo phần này: mức lợi quá nhỏ so với dao động thì vẫn không đạt.
- **Đây là mức lợi nhỏ:** chỉ khoảng 0,2 điểm chung*. Nếu chỉ riêng `7` tốt lên thì tương đương khoảng 2 điểm* cho `7`.

## 8. Các kết luận có thể có, xét theo thứ tự

| Kết luận | Khi nào | Bộ train chính thức của F |
|---|---|---|
| INVALID (không hợp lệ) | một phép kiểm tra kỹ thuật không đạt, hoặc thiếu lần chạy | chưa quyết định; sửa nguyên nhân, giữ nguyên protocol |
| **NOTHING ADOPTED** (không nhận gì) | R không đạt một trong B1 đến B4 | **chỉ bài hát** (L8). RB dù điểm tốt cũng không cứu được |
| **SONGS + RWC + BPSD** | R đạt, và P1 đến P6 đều đạt | **bài hát + RWC + BPSD**, như nhánh RB |
| **SONGS + RWC** | R đạt, nhưng một trong P1 đến P6 không đạt | **bài hát + RWC**, như nhánh R |

- **Kết luận SONGS + RWC phải nêu lý do:** BPSD có hại (RB kém R từ 1,0 điểm), không đủ lợi (P1 không đạt), các kiểm tra không thống nhất, hoặc vượt giới hạn.
- **Nếu một giới hạn bị vượt vì nhánh đó nói "bốn nốt" ít hơn,** báo cáo ghi là "nói ít hơn", không ghi là "có hại".
- **"Chỉ nhờ vài bài"** được ghi chú nếu bỏ năm bài có nhiều hợp âm bốn nốt nhất thì P1 xuống dưới 1,0.

## 9. Dự báo: chỉ là đoán, không phải kết quả

**Đoán trước khi chạy.** Người soạn protocol đoán: khoảng 8 trên 10 trường hợp sẽ ra bài hát + RWC; khoảng 1 trên 7 trường hợp BPSD được thêm vào; khoảng 1 trên 20 trường hợp không nhận gì.

**Khả năng đạt cả P1, P3 và P4*,** tùy mức lợi thật của BPSD:

| Mức lợi thật | Dao động như F-RWC-v1 | Dao động lớn gấp 1,7 lần |
|---|---|---|
| 0 | 0% | 0% |
| +1,0 | 49% | 46% |
| +1,5 | 96% | 81% |
| +2,0 | 99% | 92% |

P2 không nằm trong bảng và có thể còn khó đạt hơn. Điều có lợi cho BPSD: thêm khoảng một phần tư hợp âm `7`. Điều bất lợi: nhạc khác xa pop, `min7` và N được nghe ít hơn, và AAM đã không giúp được.

## 10. Ba nhánh này ra đời thế nào

1. Bản nháp đầu dùng 2 + 2: R thêm hai đoạn bài hát, RB thêm hai đoạn BPSD. Khi đó ước tính RB nghe nhiều `7` hơn 34%.
2. Chạy thử cách chọn đoạn thì chỉ được +14,9%*. Bản nháp đã chốt từ trước: dưới 20% là phép thử quá yếu.
3. Vì vậy cả hai được nâng lên 4 đoạn, cho +27,1%*.

**Việc này làm trước khi khóa và chỉ dựa trên số lượng nhãn, không dựa trên kết quả của model nào.** Lúc đó chưa train model nào.

## 11. Sau đó làm gì, chốt từ bây giờ

- **Kết luận nào cũng không dẫn đến một lần train khác.** Không thử tỷ lệ khác, giới hạn khác, seed khác hay số đoạn khác, và không dùng checkpoint được chọn để cứu kết quả.
- **Nếu BPSD không được nhận:** thôi dùng BPSD cho F.
- **Nếu không nhận gì:** cả RWC và BPSD đều không vào bộ train chính thức. Kết luận của F-RWC-v1 vẫn được giữ, và báo cáo phải ghi rõ là hai thí nghiệm không khớp nhau.
- **Ứng viên:** nhánh được nhận, seed 20320110, lượt 8.000. Nó thay cho ứng viên của F-RWC-v1; bản cũ được giữ để lưu.
- **F + HMM hiện tại vẫn được dùng** cho đến khi đủ [các điều kiện đã định](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại). Các điều kiện đó chưa được lên lịch.

## 12. Chi phí

| Mục | Chi phí |
|---|---|
| Tải dữ liệu | không có |
| Chuẩn bị dữ liệu | **đã xong**: 21,5 giây |
| GPU trên Kaggle | 18 lần chạy: **đã dùng 6,76 giờ**. Ước tính trước khi chạy: khoảng 7 giờ, tệ nhất là 8,3 giờ* |
| Giới hạn GPU (cố định) | 45 phút mỗi lần chạy, tổng 9 giờ |
| Một phiên Kaggle | khoảng 7,6 giờ, tính cả phần chuẩn bị (ước tính). Sau 9,5 giờ thì không bắt đầu seed mới |

## 13. Các bước chạy

| Bước | Ai làm | Việc | Trạng thái |
|---|---|---|---|
| a | coordinator (phiên chính) | chuẩn bị dữ liệu | xong ngày 29/12/2026, đạt 7 trên 7 |
| b | coordinator | ghim mã, commit, đặt tag `exp/f-mix-v1`, đưa lên GitHub | xong: `21090b4`, tag đã có trên GitHub |
| c | PhatLavar | chạy t08 trên Kaggle | xong cả 18 lần chạy; không chạy lại |
| d | PhatLavar | gửi lại file kết quả | xong; đã kiểm chứng ngày 30/12/2026, `50d6aa9` |

PhatLavar không phải nghe hay kiểm tra gì bằng tay. Các bước dưới đây được giữ để lưu.

**Bước c, trên Kaggle.** Notebook tự lấy code từ GitHub ở tag `exp/f-mix-v1`.

1. Tải `runs/exports/f-mix-v1-inputs.zip` (65.032.683 byte) lên Kaggle thành một dataset mới, để chế độ **PRIVATE**.
2. Nhập [t08_f_mix.ipynb](../../notebooks/teachers/t08_f_mix.ipynb) thành notebook **PRIVATE**. Bật Internet, chọn một GPU T4 và gắn dataset vừa tạo.
3. Chạy hết các ô từ trên xuống dưới, một lượt. Notebook chỉ in tiến độ, không in điểm.

**Bước d:** tải `f-mix-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một phép kiểm tra trước khi train không đạt:** dừng lại và gửi thông báo lỗi. Một nguyên nhân đã biết là Kaggle đổi phiên bản phần mềm, làm mã của dữ liệu bài hát thay đổi. Khi đó notebook dừng trước khi train.

**Nếu bị dừng giữa chừng, hoặc quá 9,5 giờ:**

1. Chạy ô xuất kết quả. Ô này liệt kê các lần chạy còn thiếu và cố ý báo lỗi ở cuối. Tải file ZIP chưa đủ đó về.
2. Mở phiên thứ hai, gắn cả file ZIP đó và dataset đầu vào.
3. Nếu có seed đang chạy dở, ghi lý do vào `RESTART_CAUSE`, ví dụ `{20320120: "Kaggle session ended"}`.
4. Chạy lại tất cả các ô. Seed nào đã đủ ba lần chạy thì được giữ; seed dở dang chạy lại từ đầu.

Sau đó máy của PhatLavar chấm điểm bằng CPU. Lệnh chấm nằm ở [bản tiếng Anh](F_MIX_V1.md#13-run-steps).

## 14. Các quyết định đã khóa

PhatLavar đã duyệt cả sáu quyết định theo đề xuất.

| Mã | Quyết định |
|---|---|
| **FMIX-D1** | Train một lần với ba công thức, mỗi công thức 6 seed mới |
| **FMIX-D2** | Chọn BPSD theo tác phẩm và độ dài, giữ các đoạn chép lại, bỏ qua `maj7` |
| **FMIX-D3** | Nhận BPSD nếu nó cho hơn ít nhất 1 điểm hợp âm bốn nốt so với chỉ thêm bài hát |
| **FMIX-D4** | BPSD cũng không được làm mất phần RWC đã đem lại: cùng mười giới hạn, so với cả hai nhánh |
| **FMIX-D5** | Bảng kết luận là cuối cùng, không chạy thêm |
| **FMIX-D6** | Hai model mới là phi thương mại, và phải ghi công BPSD |

Bản khóa không cho phép tải thêm dữ liệu, mở dữ liệu đang giữ kín, gửi audio của RWC hay BPSD đi, thay teacher, hay train thêm.

## 15. Cách hiểu những chỗ bản khóa còn để ngỏ

Config ghi 24 mục `implementer_readings`. Các mục chính:

- **Đúng bằng mức yêu cầu thì đạt.** Riêng B2 và P2, đầu dưới phải lớn hơn 0. RB kém đúng 1,0 điểm là "BPSD có hại".
- **Tám đoạn thêm được tính chung một lượt,** nên bộ nào có nhiều chỗ có nhãn hơn thì nặng hơn một chút.
- **Khả năng báo động nhầm khi so RB với C0 chưa được đo;** tạm dùng số của R so với C0.
- **Phép so tên bài khá yếu với BPSD,** vì tên file chỉ có "Beethoven" và số tác phẩm. Vì vậy code còn dừng nếu có tên bài Billboard nào nhắc đến Beethoven hay sonata. Không có bài nào như vậy.

## 16. Licence và ghi công

- **RWC-Pop, CC BY-NC 4.0:** nhánh R, nhánh RB và mọi student của chúng đều là **phi thương mại**. Ghi chú này nằm trong mọi thư mục kết quả của hai nhánh. Đây là luật của dự án, không phải tư vấn pháp lý.
- **BPSD v3, CC BY 3.0:** phải ghi công cùng với mọi model của nhánh RB. Tác giả: Johannes Zeitler, Christof Weiß, Vlora Arifi-Müller, Meinard Müller. Câu ghi công đầy đủ của cả hai bộ nằm ở [bản tiếng Anh](F_MIX_V1.md#16-licences-and-credit).
- C0 không cần cả hai điều trên.

## 17. Kết quả sẽ không cho biết

- **F nghe bài mới tốt đến đâu.** Đây là thí nghiệm thứ **bảy** trên đúng 110 bài đó. Dùng seed mới chỉ tránh được may rủi khi train.
- **Điều gì về nhạc cổ điển hay piano nói chung:** chỉ có một nhà soạn nhạc, một nhạc cụ, 32 bài. 124 bản thu không phải là 124 bài.
- BPSD có ích hay không nếu không có RWC, nếu dùng nhiều hay ít hơn, hoặc nếu chọn đoạn theo cách khác.
- Vì sao BPSD có ích hay không: nhờ hợp âm `7`, tiếng piano, bản thu cũ, hay chỉ vì có ít đoạn pop hơn.
- Điều gì về `maj7`: BPSD không đem lại, và 110 bài này có quá ít.

### CHƯA kiểm chứng

- Các số có dấu *: không có receipt. Khả năng đạt và khả năng báo động nhầm đều tính từ các lần chạy không có BPSD.
- Bộ train này có ích trên bài hát nằm ngoài 110 bài đó hay không.

Sau khi chạy, verifier còn để ngỏ:

- Chưa train lại trên GPU để đối chiếu.
- Chưa biết kết quả khi dùng cùng HMM.
- Chưa tính lại đặc trưng từ audio.

Đã được kiểm tra trong [lần chạy và bước kiểm chứng](#train-30122026-bài-hát--rwc-không-nhận-bpsd): việc chạy trên GPU và Kaggle, t08 từ đầu đến cuối, thời gian và bộ nhớ khi có thêm tám đoạn, phần mềm chấm điểm trên các lần chạy thật, và việc dựng lại độc lập dữ liệu đầu vào của BPSD.

## 18. Kết quả

### Chuẩn bị dữ liệu (29/12/2026): đạt cả 7 phép kiểm tra

Receipt: [data-stage.json](../../reports/teachers/f-mix-v1/data-stage.json), chạy ở `045d3b4`, commit trong `21090b4`. Đây là kiểm tra dữ liệu, không phải kết quả về teacher F.

| Phép kiểm tra | Kết quả |
|---|---|
| 1. Mã kiểm tra | 8 receipt của audit, 16 file RWC và 124 file đặc trưng đều khớp |
| 2. Bản thu | 124 bản, đủ 32 tác phẩm; bốn bản bị loại không có mặt |
| 3. Số lượng | BPSD có 5.096 đoạn, 535.007 thời điểm có nhãn; bỏ qua 1.313 thời điểm `maj7`. Mỗi tác phẩm tính một lần: 3,550 giờ, trong đó `7` có 0,987 giờ |
| 4. Nhãn | đọc 549.448 thời điểm hai lần, không chỗ nào khác nhau |
| 5. Độ lớn | mức giữa là 3,257 trên mọi thời điểm và 3,272 ở chỗ có hợp âm |
| 6. Trùng bài | không trùng tên nào với 883 tên bài Billboard |
| 7. File ZIP | mười đoạn AAM là audio duy nhất |

**Dữ liệu để train:** `runs/exports/f-mix-v1-inputs.zip`, 65.032.683 byte, sha256 `9f175e50c8d667cbf4cfe7ba68b402b174531388463ffb2613fcec7a7127bc70`, để **PRIVATE**, không nằm trong Git. Coordinator đã mở riêng file này để kiểm tra: bốn file RWC giống hệt của F-RWC-v1.

### Kiểm tra code

- **Toàn bộ test trước khi commit,** do phiên chính chạy: 58 file, 830 test, bỏ qua 4, không lỗi. Sáu file liên quan được chạy lại sau khi ghim mã, cũng không lỗi. Trong một bản sao sạch, không có dữ liệu trên máy, các test mà notebook gọi đều đạt (46 test, bỏ qua 16). Các lần chạy này không có receipt.
- **Các thí nghiệm cũ không bị ảnh hưởng:** phần mềm chấm điểm của F-RWC-v1 vẫn cho đúng kết luận đã lưu ([receipt](../../reports/teachers/f-mix-v1/setup-verification.json)).

### Train (30/12/2026): bài hát + RWC; không nhận BPSD

**Kết luận: SONGS + RWC. Bộ dữ liệu train chính thức của F từ nay là bài hát + RWC-Pop, như nhánh R. BPSD không được nhận, và thôi dùng BPSD cho F. Lý do ghi trong receipt: không đủ lợi, chỉ hơn 0,88 điểm; khoảng tin cậy vẫn chạm mức 1.** F + HMM hiện tại vẫn là teacher của dự án. Result-verifier dùng code riêng và đã ghi lại cùng kết luận này trước khi có file kết quả chính thức.

**Đây vẫn là 110 bài cũ, được dùng lần thứ bảy trong loạt thí nghiệm này. Kết quả không nói gì về bài mới.**

**Lần chạy.** Cả 18 lần chạy đều xong trên Kaggle (một GPU Tesla T4), ở phiên bản code `21090b4`, không phải chạy lại lần nào.

| Mục | Giá trị |
|---|---|
| Thời gian GPU | 24.321 giây, tức 6,76 giờ; giới hạn là 9 giờ |
| Mỗi lần chạy | C0 989 đến 1.007 giây, R 1.498 đến 1.561 giây, RB 1.496 đến 1.555 giây; giới hạn 2.700 giây |
| Bộ nhớ GPU dùng nhiều nhất, theo bản ghi của các lần chạy | C0 447.879.680 byte, R và RB 426.949.120 byte |
| Tính lại đặc trưng của mười đoạn AAM | đạt, chênh lệch lớn nhất là 0 |
| Kiểm tra dữ liệu đầu vào | đạt ([kết quả kiểm tra](../../reports/teachers/f-mix-v1/returned/)) |
| File kết quả | `runs/imports/f-mix-v1-results.zip`, 598.617.259 byte, sha256 `46550ccdd91736790cbe3798937a3f79ee9a6bb436575e4fffdc9beb75e0cd6b` |
| Receipt | [verdict.json](../../reports/teachers/f-mix-v1/verdict.json), commit `50d6aa9` |

#### Bước 1: có hơn chỉ dùng bài hát không? Cả hai đều hơn

Trung bình 6 seed, tính bằng điểm phần trăm:

| Điều kiện | R so với C0 | RB so với C0 | |
|---|---|---|---|
| B1, điểm hợp âm bốn nốt ở cùng số lượng, hơn ít nhất 2,0 | **+5,89** | **+7,03** | cả hai đạt, ở cả 6 seed |
| B2, khoảng tin cậy 95% nằm hẳn trên 0 | [3,21; 8,79] | [4,46; 9,87] | cả hai đạt |
| B3, điểm chung không kém | +1,84 | +2,23 | cả hai đạt |
| B4, mười giới hạn | giữ được hết | giữ được hết | cả hai đạt |

#### Bước 2: BPSD có thêm được gì không? Chưa cho thấy đủ

| Điều kiện | RB so với R | |
|---|---|---|
| **P1**, điểm hợp âm bốn nốt ở cùng số lượng, hơn ít nhất 1,0 | **+0,88** | **không đạt**, thiếu 0,12 |
| P2, khoảng tin cậy 95% nằm hẳn trên 0 | [−1,44; 3,26] | **không đạt** |
| P3, điểm chung không kém | +0,40 | đạt |
| P4, như P1 ở checkpoint được chọn, không kém | +1,27 | đạt |
| P5, mười giới hạn so với R | nhận ra `min7`: −2,84; giới hạn −2,0 | **không đạt**; khả năng do may rủi 0,0%* |
| P6, RB đạt B1 đến B4 | có | đạt |

- **0,88 là không đạt theo luật đã chốt từ trước, dù khá sát.** Quyết định không chỉ dựa vào P1: P2 và P5 cũng không đạt.
- Ghi chú "chỉ nhờ vài bài" chỉ dùng khi P1 đạt. Nếu bỏ năm bài có nhiều hợp âm bốn nốt nhất thì RB hơn R 1,11 điểm.
- Ghi chú "nói ít hơn" không áp dụng: RB nói "bốn nốt" nhiều hơn R.

#### Chênh lệch ở từng seed

Bốn cột đầu là điểm hợp âm bốn nốt ở cùng số lượng, ba cột cuối là điểm chung. Số âm nghĩa là kém hơn:

| Seed | R hơn C0 (B1) | RB hơn C0 (B1) | RB hơn R (P1) | RB hơn R, được chọn (P4) | Điểm chung, R hơn C0 | Điểm chung, RB hơn C0 | Điểm chung, RB hơn R |
|---|---|---|---|---|---|---|---|
| 20320110 | +5,70 | +6,55 | +0,67 | +0,46 | +1,63 | +2,30 | +0,68 |
| 20320120 | +4,26 | +5,32 | +0,76 | +2,29 | +1,23 | +1,54 | +0,32 |
| 20320130 | +5,31 | +7,53 | +2,04 | +0,58 | +1,79 | +2,17 | +0,38 |
| 20320140 | +7,13 | +6,56 | −0,89 | +0,43 | +2,35 | +2,35 | +0,00 |
| 20320150 | +7,70 | +9,37 | +1,30 | +2,44 | +2,28 | +2,73 | +0,45 |
| 20320160 | +5,26 | +6,87 | +1,43 | +1,43 | +1,75 | +2,31 | +0,56 |
| **Trung bình** | **+5,89** | **+7,03** | **+0,88** | **+1,27** | **+1,84** | **+2,23** | **+0,40** |
| Khoảng tin cậy 95% theo bài | [3,21; 8,79] | [4,46; 9,87] | [−1,44; 3,26] | [−1,22; 3,76] | [1,04; 2,67] | [1,38; 3,15] | [−0,08; 0,91] |

#### Mười giới hạn, trong cả ba phép so sánh

Ở checkpoint cuối, tính bằng điểm phần trăm: mức trung bình, trong ngoặc là seed tệ nhất. Giới hạn tính trên mức trung bình. Mục không đạt được in đậm:

| Mục | Giới hạn | R so với C0 | RB so với C0 | RB so với R |
|---|---|---|---|---|
| điểm trên GuitarSet | −1,0 | +0,85 (+0,25) | +0,57 (+0,34) | −0,28 (−0,88) |
| điểm trên SWD | −1,0 | +1,15 (−0,19) | +4,52 (+2,34) | +3,37 (+2,53) |
| nhận ra `maj` | −3,0 | −0,45 (−1,30) | −0,79 (−1,19) | −0,34 (−1,13) |
| nhận ra `min` | −5,0 | −2,84 (−6,16) | −1,28 (−4,18) | +1,56 (−0,22) |
| đúng hợp âm thứ | −3,0 | +2,64 (−0,04) | +2,58 (−1,29) | −0,05 (−1,25) |
| nhận ra chỗ không có hợp âm, N | −3,0 | +1,03 (−1,10) | −0,05 (−3,63) | −1,08 (−5,08) |
| nhận ra `7` | −5,0 | +4,94 (+1,73) | +12,12 (+9,57) | +7,17 (+5,31) |
| nhận ra `min7` | −2,0 | +22,10 (+17,84) | +19,26 (+17,14) | **−2,84 (−5,40)** |
| điểm hợp âm bốn nốt, chưa chỉnh số lượng | −2,5 | +12,18 (+9,74) | +14,43 (+12,03) | +2,25 (+1,16) |
| nói nhầm là không có hợp âm (giới hạn trên) | +1,0 | +0,09 (+0,46) | −0,09 (+0,49) | −0,19 (+0,30) |

#### Điểm số

Tính bằng phần trăm, trung bình 6 seed, ở checkpoint cuối (trừ khi ghi khác), giữ nguyên câu trả lời của F. Đo trên Billboard dev, trừ hai dòng cuối:

| Thước đo | C0 (bài hát) | R (bài hát + RWC) | RB (bài hát + RWC + BPSD) |
|---|---|---|---|
| **Đúng trọn hợp âm, Billboard dev (điểm chung)** | 53,82 | 55,66 | 56,06 |
| Điểm chung, checkpoint được chọn | 53,72 | 55,63 | 56,05 |
| **Điểm hợp âm bốn nốt, chưa chỉnh số lượng** | 17,61 | 29,79 | 32,04 |
| Phần thời gian F nói "bốn nốt" | 9,88 | 14,34 | 15,19 |
| Nhận ra `min7` | 12,48 | 34,57 | 31,73 |
| Nhận ra `7` | 25,34 | 30,28 | 37,46 |
| Nhận ra `maj7` (quá ít dữ liệu để kết luận) | 0,53 | 7,99 | 6,72 |
| Nhận ra `maj` | 77,20 | 76,74 | 76,41 |
| Nhận ra `min` | 57,09 | 54,25 | 55,81 |
| Đúng hợp âm thứ | 65,43 | 68,07 | 68,02 |
| Nhận ra chỗ không có hợp âm, N | 57,04 | 58,07 | 57,00 |
| Có hợp âm mà F nói "không có" (càng thấp càng tốt) | 1,17 | 1,27 | 1,08 |
| Điểm trên GuitarSet | 26,47 | 27,32 | 27,04 |
| Điểm trên SWD | 57,30 | 58,45 | 61,82 |

#### Riêng `7`, và khi nói "bốn nốt" nhiều hay ít: chỉ báo cáo, không quyết định gì

Riêng hợp âm `7`, tính bằng điểm phần trăm:

| So sánh | Chưa chỉnh số lượng | Ở cùng số lượng `7` | Khoảng tin cậy 95% theo bài | Seed thấp nhất … cao nhất |
|---|---|---|---|---|
| R − C0 | +4,94 | +3,67 | [0,81; 6,16] | +1,89 … +5,39 |
| RB − C0 | +12,12 | +6,28 | [1,86; 10,93] | +3,73 … +10,18 |
| RB − R | +7,17 | +1,76 | [−1,01; 4,86] | +0,28 … +3,52 |

Điểm hợp âm bốn nốt khi cho mọi nhánh nói "bốn nốt" ở cùng một phần thời gian:

| So sánh | 10% | 12% | 15% | 20% |
|---|---|---|---|---|
| R − C0 | +4,46 | +5,16 | +6,11 | +7,05 |
| RB − C0 | +5,56 | +6,13 | +7,01 | +7,84 |
| RB − R | +1,10 | +0,97 | +0,91 | +0,79 |

Nhầm giữa các hợp âm cùng nốt gốc, theo thứ tự C0 / R / RB, trung bình 6 seed của các số trong receipt:

- Bài có `min7` mà F ghi `min`: 57,12 / 39,96 / 41,72%. Bài có `min` mà F ghi `min7`: 4,96 / 9,22 / 7,95%.
- Bài có `7` mà F ghi `maj`: 58,66 / 54,14 / 47,88%. Bài có `maj` mà F ghi `7`: 2,46 / 2,44 / 3,13%.

Ở mọi nhánh, F nói `dim`, `dim7` hoặc `hdim7` nhiều nhất khoảng 0,1% thời gian cho mỗi loại.

#### Kết quả này nghĩa là gì

- **Phần lợi của RWC lặp lại trên sáu seed mới,** vẫn trên 110 bài cũ: ở đây R hơn C0 5,89 điểm, ở F-RWC-v1 là 4,83. Hai công thức không giống hệt nhau: ở đây R còn có 4 đoạn bài hát học lại.
- **Chỉ so R với C0 thì không biết phần lợi đến từ RWC hay từ tám đoạn thêm bất kỳ.** Câu đó dựa vào F-RWC-v1, nơi RWC hơn việc chỉ học lại bài cũ 4,31 điểm.
- **Với BPSD, kết quả là "chưa cho thấy có lợi", không phải "BPSD vô ích".** Khoảng tin cậy trải khoảng 2,35 điểm về mỗi phía, trong khi protocol dự tính 0,8 đến 1,3. Vì vậy phép thử yếu hơn dự tính: dù BPSD thật sự hơn 1,0 điểm thì cũng khó đạt P2.
- **Có vài số tăng khi thêm BPSD:** nhận ra `7` tăng 7,17, điểm SWD tăng 3,37, điểm chung tăng 0,40 (khoảng tin cậy theo bài [−0,08; 0,91]). Ngược lại, nhận ra `min7` giảm ở cả 6 seed. **Điều này không mở lại quyết định.**
- **So với dự báo:** bài hát + RWC đúng là trường hợp được đoán nhiều nhất, khoảng 8 trên 10. Trường hợp thêm BPSD được đoán khoảng 1 trên 7.

#### Những gì đã chốt

- **Bộ train chính thức của F: bài hát + RWC-Pop, như nhánh R.** Mỗi lượt gồm 16 đoạn bài hát, 4 đoạn RWC và 4 đoạn bài hát học lại; tổng cộng 8.000 lượt. Đây là công thức dữ liệu, không phải việc thay teacher.
- **Thôi dùng BPSD cho F.** Không thử tỷ lệ khác, cách bỏ nhãn khác, seed khác hay lần train nào khác.
- **Mọi F học từ bộ này, và mọi student của nó, đều là phi thương mại** ([licence](#16-licence-và-ghi-công)).

| Ứng viên | Giá trị |
|---|---|
| Model | nhánh R, seed 20320110, lượt 8.000 (`last.pt`), đã chọn từ trước khi chạy |
| Mã trạng thái | `00b4da46efa88797a2a43e96a5ce6ac91d7d321dfa7962c03621408072777094` |
| Nằm ở đâu | trong file ZIP kết quả, `full/20320110/R/` |
| Quyền sử dụng | **PHI THƯƠNG MẠI** |

Ứng viên này nối tiếp ứng viên của F-RWC-v1; bản cũ được giữ để lưu. **Nó chưa thay teacher.** [Các điều kiện đã định](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại) vẫn giữ nguyên và chưa được lên lịch. **Cập nhật ngày 31/12/2026:** nay chúng được kiểm tra trong [T10](T10_TEACHER_REPLACEMENT-VIE.md); T10 chỉ dùng model này nếu F-POP-v1 không được nhận.

#### Verifier đã kiểm tra gì

Không có file `result-verification.json`; ghi chép của verifier nằm trong handoff.

- Tính nguyên vẹn của file, việc ghép cặp, thứ tự các đoạn đã học, đặc trưng trên Kaggle và giới hạn thời gian: đạt ở cả 18 lần chạy.
- **Dựng lại dữ liệu đầu vào của BPSD bằng chương trình đọc riêng:** 5.096 đoạn, không nhãn nào khác.
- Chạy lại 18 checkpoint cuối và 18 checkpoint được chọn: chỉ 2 thời điểm khác.
- Cả hai bước, mọi giới hạn và các ghi chú, bằng phần mềm chấm điểm riêng: không khác `verdict.json`.

Những gì verifier không kiểm tra được thì xem ở [mục 17](#chưa-kiểm-chứng).

#### Bước tiếp theo

**Còn mở, PhatLavar quyết định.** Không chạy lại t08. **Cập nhật ngày 30/12/2026:** sau đó PhatLavar đã khóa [F-POP-v1](F_POP_V1-VIE.md), lần thử dữ liệu cuối cùng cho F.
