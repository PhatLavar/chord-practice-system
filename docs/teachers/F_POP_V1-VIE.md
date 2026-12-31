# F-POP-v1: POP909-CL, do ta tự tạo âm thanh, có giúp teacher F không?

[English](F_POP_V1.md)

**Trạng thái (30/12/2026): LOCKED by PhatLavar ngày 30/12/2026. Đã chuẩn bị xong dữ liệu, đạt cả 13 phép kiểm tra, và bước 2 đã sẵn sàng để chạy trên Kaggle. Đang chờ PhatLavar chạy; chưa có kết quả train nào.** Nguyên văn protocol ở [phụ lục, tiếng Anh](F_POP_V1.md#appendix-a-locked-protocol).

**Đây là lần thử dữ liệu cuối cùng cho F** ([luật dừng của PhatLavar](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026)). Kết quả thế nào thì công thức dữ liệu của F cũng chốt luôn.

**Ghi thêm ngày 01/01/2027:** ý tưởng [dạy F theo ba pha](F_THREE_PHASE_IDEA-VIE.md) của PhatLavar chờ kết quả của thí nghiệm này. Ý tưởng đó không thay đổi gì ở đây.

**Những gì giữ nguyên:** teacher (model "thầy" của dự án) đang dùng vẫn là F + HMM hiện tại. Bộ train chính thức của F là bài hát + RWC-Pop. GuitarSet người chơi 04, Billboard test và Billboard `train_hidden` vẫn được giữ kín.

| Mục | Tình trạng |
|---|---|
| Config | [f-pop-v1.json](../../configs/teachers/f-pop-v1.json) |
| Code | `src/acr/experiments/f_pop/`; phần train dùng `f_aux/run.py` |
| Notebook | [t09_f_pop.ipynb](../../notebooks/teachers/t09_f_pop.ipynb), chờ PhatLavar chạy trên Kaggle |
| Chuẩn bị dữ liệu | xong, ở tag `exp/f-pop-v1-data` (`88972f9`), [kết quả](#chuẩn-bị-dữ-liệu-30122026-đạt-cả-13-phép-kiểm-tra) |
| Bước 2 | code ở `f7587cc`; notebook dùng tag `exp/f-pop-v1` |
| Receipt | [reports/teachers/f-pop-v1](../../reports/teachers/f-pop-v1) |

**Các từ dùng trong trang này.**

- **Hợp âm bốn nốt:** gồm `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy). N là "không có hợp âm". X là "bỏ qua khi train".
- **`sus2`, `sus4`:** hợp âm "treo", nốt thứ ba được thay bằng nốt thứ hai hoặc thứ tư. **`dim`:** hợp âm giảm.
- **So ở cùng số lượng:** trước khi so điểm, ta chỉnh cho hai nhánh nói "hợp âm bốn nốt" nhiều bằng nhau ([cách làm](F_RWC_V1-VIE.md#so-ở-cùng-số-lượng-là-làm-gì)).
- **MIDI:** file chỉ ghi nốt nhạc, không có âm thanh. **Tạo âm thanh (render):** cho máy "chơi" các nốt đó. **SoundFont:** bộ tiếng nhạc cụ mà máy dùng để chơi.

Số có dấu * là ước tính, số đếm hoặc phép tính làm trước khi khóa, **không có receipt**. Số đo thật nằm ở [mục 18](#18-kết-quả).

## 1. Câu hỏi

Cho F học POP909-CL trước, rồi mới học nhạc thật, có tốt hơn là dùng đúng khoảng thời gian đó để học dữ liệu F đã có không? Và có tốt hơn công thức hiện nay mà không làm hỏng mặt nào không?

**Những cách giải thích khác phải loại trừ:**

- "P tốt hơn vì học lâu hơn." Vì thế nhánh S học lâu đúng bằng P.
- "P tốt hơn vì nói 'bốn nốt' nhiều hơn." Vì thế phải so ở cùng số lượng.
- "Nhãn có vẻ đúng vì lấy từ chính các nốt được chơi." Vì thế phần hợp âm mẫu không bao giờ được chơi, và nhãn được kiểm tra bằng các phần nhạc khác.

## 2. Những gì đã biết

| Điều đã biết | Nguồn |
|---|---|
| Bài hát + RWC-Pop hơn chỉ bài hát 5,89 điểm ở cùng số lượng | [F-MIX-v1](F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd) |
| Thêm BPSD chỉ hơn 0,88 điểm nên không được nhận; khoảng tin cậy trải khoảng 2,35 điểm về mỗi phía | cùng nguồn |
| AAM, cũng do máy tạo âm thanh, trộn vào mọi lượt học: không đủ lợi, hai trong chín giới hạn bị vượt | [F-AAM-v1](F_AAM_V1-VIE.md#train-28122026-no-useful-gain) |
| Học các đoạn piano trước rồi mới học bài hát: hơn nhánh đối chứng 0,721 điểm, trong khi cần 1,0 | [F-AUX-v2](F_AUX_V2-VIE.md) |
| Từ trước đến nay F chưa lần nào nhận ra `dim`, `sus2` hay `sus4` | bản khóa |
| POP909-CL: 906 bài pop Trung Quốc dạng MIDI, khoảng 49 giờ*; không có audio | [khảo sát](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-tìm-maj7-dim-và-sus--30-december-2026) |

**Tên `sus2` và `sus4` trong bộ này không đáng tin.** Hai loại này có thể dùng chung ba nốt, chỉ nốt thấp nhất mới phân biệt được, mà chương trình đặt nhãn của họ lại bỏ qua nốt thấp nhất. Áp dụng luật của ta cho đúng 114 file mẫu thì ước tính cả bộ có khoảng 1,6 giờ* `sus2` và 0,7 giờ* `sus4`, thay vì 1,2 và 1,1. Khoảng 0,1 giờ* `min7` của họ có thể là `maj6`. Vì vậy ta tự đọc các nốt hợp âm, không dùng tên của họ. (Số đo thật sau khi áp dụng mọi luật của ta: `sus2` 1,27 giờ, `sus4` 0,68 giờ.)

## 3. Tải dữ liệu

Bốn file đã được duyệt, tổng 170.159.110 byte, cùng các file licence:

| File | Byte | Để làm gì |
|---|---|---|
| `POP909_processed.zip` ([POP909-CL](https://github.com/AndyWeasley2004/POP909-CL-Dataset)) | 4.814.351 | nốt nhạc và hợp âm |
| `fluidsynth-v2.6.4-win10-x64-cpp11.zip` ([FluidSynth](https://github.com/FluidSynth/fluidsynth)) | 2.731.260 | chương trình tạo âm thanh |
| `fluid-soundfont.tar.gz` (FluidR3) | 130.294.103 | tiếng nhạc cụ |
| `GeneralUser-GS.sf2` v2.0.3 | 32.319.396 | tiếng nhạc cụ |

Mỗi file nằm trong một thư mục riêng và được coi là chưa đáng tin; chỉ chạy đúng một chương trình là `fluidsynth.exe`. Mã kiểm tra nằm trong [phụ lục](F_POP_V1.md#4-downloads-fpop-d2). Cả bốn file tải về đều đúng kích thước và đúng mã; riêng FluidR3 không có mã công bố sẵn nên mã của nó được ghi vào [receipt](../../reports/teachers/f-pop-v1/data-stage.json).

## 4. Đặt nhãn

Nhãn được làm từ các nốt trong phần hợp âm của file:

- **`maj`, `min`, `dim`, `7`, `maj7`, `minmaj7`:** giữ đúng loại đó, nốt thấp nhất là nốt nào cũng được.
- **`sus2` hay `sus4`:** nốt thấp nhất quyết định. Phần piano cũng phải khớp; nếu không thì đoạn đó là X.
- **`min7` hay `maj6`, `hdim7` hay `min6`:** các cặp này dùng chung nốt. Nếu nốt thấp nhất cho thấy đó là hợp âm sáu thì đoạn đó là X.
- **`aug`, `dim7`:** nốt thấp nhất là nốt gốc.
- **Mọi trường hợp khác** là X.
- **N** chỉ dùng khi cả phần hợp âm, piano và phần nối đều im lặng.

## 5. Tạo âm thanh

| Mục | Luật |
|---|---|
| Phần được chơi | giai điệu, phần nối và piano. **Không bao giờ chơi phần hợp âm mẫu,** vì như thế là cho F xem đáp án |
| Giai điệu | do tiếng giống giọng người hoặc nhạc cụ chính chơi. Không có giọng hát thật |
| Trống | có trong 75% số bài nhịp 4/4 và 3/4 |
| Bass | ở một nửa số bài, tiếng bass chơi kèm các nốt piano thấp |
| Nhạc cụ và SoundFont | chọn ngẫu nhiên cho từng bài từ danh sách cố định; mỗi SoundFont dùng cho một nửa số bài |
| Tốc độ | 80, 90, 100, 110 hoặc 125 phách mỗi phút; nhãn được dời theo |
| Không bao giờ | đổi tông, kéo cao độ, sửa nốt |

Mỗi bài tạo âm thanh một lần. Âm thanh được đổi thành đặc trưng cho F, ghi mã rồi xóa. **Âm thanh và đặc trưng tạo ra được giữ riêng tư, không đưa vào Git.**

## 6. Bước 1: các phép kiểm tra tự động

Có mười ba phép kiểm tra, làm theo thứ tự ([bảng đầy đủ, tiếng Anh](F_POP_V1.md#53-automatic-checks-in-order)). Những phép dễ ảnh hưởng nhất:

| Phép kiểm tra | Mức đạt |
|---|---|
| Nhãn so với các nốt được chơi | với mỗi loại hợp âm, nhãn phải đúng trong ít nhất 70% thời gian được xét. `maj` hoặc `min` không đạt thì dừng. Loại khác không đạt thì thành X |
| Lỗi cố ý đưa vào | sai nốt gốc, đổi loại, dời nhãn: đều phải bị phát hiện |
| Giờ và cao độ trong âm thanh | ít nhất 80% số bài lệch không quá 0,10 giây so với mức giữa; nhãn phải khớp nhất ở ít nhất 80% số đoạn |
| Bài hỏng | loại nhiều nhất 20 bài |
| Còn đủ dữ liệu | ít nhất 30 giờ có nhãn, `maj7` ít nhất 0,5 giờ, `sus2` và `sus4` cộng lại ít nhất 1,0 giờ |

**"Dừng" nghĩa là:** không dùng POP909-CL, không làm bước 2, và công thức vẫn là bài hát + RWC-Pop. PhatLavar không phải nghe hay kiểm tra gì bằng tay. **Cả mười ba phép đều đạt,** xem [mục 18](#chuẩn-bị-dữ-liệu-30122026-đạt-cả-13-phép-kiểm-tra).

## 7. Bước 2: ba nhánh

| Nhánh | Học trước, 1.500 lượt, mỗi lượt 24 đoạn | Học chính, 8.000 lượt |
|---|---|---|
| **R** | không có | công thức hiện nay: 16 đoạn bài hát, 4 đoạn RWC, 4 đoạn bài hát học lại |
| **S** | đúng công thức của R | như R |
| **P** | chỉ POP909-CL | như R |

- **S cho biết P tốt hơn là nhờ POP909-CL,** hay chỉ vì được học lâu hơn.
- **Nhạc thật luôn được học sau cùng.** Cách trộn âm thanh do máy tạo vào suốt quá trình đã thử với AAM và không có lợi.
- **Sáu seed mới** (số khởi tạo ngẫu nhiên): 20330110, 20330120, 20330130, 20330140, 20330150, 20330160. Tổng cộng 18 lần chạy. Với cùng một seed, cả ba nhánh có trọng số ban đầu và các đoạn học chính giống nhau.
- **Giữ nguyên:** các mức tốc độ học, dữ liệu đầu vào, cấu trúc model; không HMM, không đổi tông, không dừng sớm.

## 8. Luật quyết định

Đo trên 110 bài Billboard dev, ở checkpoint cuối (bản model lưu sau lượt cuối), trung bình 6 seed, tính bằng điểm phần trăm. Phải đạt cả sáu:

| Điều kiện | Yêu cầu |
|---|---|
| **Q1, chính** | điểm hợp âm bốn nốt ở cùng số lượng: P hơn S ít nhất **1,0** |
| Q2 | khoảng tin cậy 95% của mức P hơn S nằm hẳn trên 0 |
| Q3 | cũng điểm đó: P hơn R ít nhất **1,0** |
| Q4 | điểm chung của mọi hợp âm: P không kém S và không kém R |
| Q5 | ở checkpoint được chọn, P không kém S |
| Q6 | P giữ được cả mười giới hạn so với R |

**Mười giới hạn lấy nguyên từ F-MIX-v1.** So với R, P được giảm nhiều nhất: GuitarSet 1,0; SWD 1,0; `maj` 3,0; `min` 5,0; đúng hợp âm thứ 3,0; N 3,0; `7` 5,0; `min7` 2,0; điểm bốn nốt chưa chỉnh 2,5. Lỗi nói nhầm "không có hợp âm" được tăng nhiều nhất 1,0. Đúng bằng giới hạn là đạt; riêng Q2 phải lớn hơn 0.

Các giới hạn này cho biết câu "các hợp âm thường gặp phải giữ được mức hiện nay" nghĩa là gì trong lần thử này: `maj`, `min` và `7` được so với R.

## 9. Các loại hiếm: chỉ báo cáo

110 bài dùng để chấm có quá ít các loại này nên không chứng minh được gì:

| Loại | Thời gian | Số bài | Được phép nói gì |
|---|---|---|---|
| `maj7` | 425 giây | 27 | "tốt hơn" chỉ khi khoảng tin cậy của mức P hơn R nằm trên 0 và ít nhất 10 bài tốt lên |
| `sus4` | 340 giây | 21 | nhiều nhất là "có dấu hiệu, chưa phải bằng chứng", kèm ba điều kiện |
| `sus2` | 64 giây | 5 | chỉ ghi số |
| `dim` | 31 giây | 8 | chỉ ghi số |

**Phần này không làm thay đổi kết luận.**

## 10. Khả năng thành công, nói thẳng

Vì điểm dao động nhiều giữa các bài, muốn đạt cả Q1 và Q2 thì mức đo được phải khoảng 2,4 điểm*. Khả năng đạt cả hai*:

| Mức lợi thật | 0 | +0,7 | +1 | +2 | +3 |
|---|---|---|---|---|---|
| Đạt Q1 và Q2 | 2,5% | 9% | 13% | 38% | 71% |

Q3 đến Q6 còn làm con số này thấp hơn. **Nếu lợi ích chỉ cỡ những lần thử trước thì khả năng thành công dưới 1 trên 10*.** Vì vậy "không nhận" sẽ có nghĩa là "chưa thấy lợi rõ ràng", không phải "đã chứng minh là vô ích".

## 11. Kết luận và việc làm sau đó

| Kết luận | Khi nào | Công thức của F | Sau đó |
|---|---|---|---|
| NOT ADMITTED (dữ liệu không đạt) | dừng ở bước 1 | bài hát + RWC-Pop | các bước về teacher, với R |
| **ADOPT POP909-CL** (nhận) | đạt cả Q1 đến Q6 | bài hát + RWC-Pop, học POP909-CL trước | các bước về teacher, với P, seed 20330110, lượt 8.000 |
| **NOT ADOPTED** (không nhận) | một trong Q1 đến Q6 không đạt | bài hát + RWC-Pop | các bước về teacher, với R |

- **R ở đây là** nhánh R của F-MIX-v1, seed 20320110, lượt 8.000.
- **Các bước về teacher** là [ba điều kiện đã có](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại). Chúng cần được duyệt riêng. **Cập nhật ngày 31/12/2026:** PhatLavar đã khóa các bước này thành [T10](T10_TEACHER_REPLACEMENT-VIE.md). T10 chỉ bắt đầu sau khi kết quả của thí nghiệm này được kiểm chứng.
- **Kết luận nào cũng không dẫn đến một lần thử dữ liệu khác.** Không thử tỷ lệ khác hay seed khác. Nếu S hơn R thì chỉ ghi lại.
- **Máy bị dừng giữa chừng không phải là kết quả:** seed đó chạy lại từ đầu. Nếu hết giờ mà chưa đủ sáu seed thì kết luận là NOT ADOPTED, lý do "chưa xong".

## 12. Chi phí

| Mục | Ước tính |
|---|---|
| Bước 1, trên máy của PhatLavar | khoảng 2 giờ*, tối đa 5 giờ. **Đo được: 2,42 giờ** |
| Ổ đĩa | nhiều nhất khoảng 1,5 GB* |
| File ZIP riêng tư cho Kaggle | khoảng 150 đến 200 MB*. **Đo được: 141.491.173 byte** |
| Bước 2 | 18 lần chạy, khoảng 8,6 giờ GPU* |
| Giới hạn | 3.000 giây mỗi lần chạy, tổng 10 giờ; quá 10 giờ thì không bắt đầu seed mới |

## 13. Các bước chạy

| Bước | Ai làm | Việc | Trạng thái |
|---|---|---|---|
| a | phiên chính | viết code và test | xong: `88972f9`, `f7587cc` |
| b | phiên chính | bước 1: tải file, đặt nhãn, tạo âm thanh, kiểm tra | xong ngày 30/12/2026, đạt 13 trên 13 |
| c | PhatLavar | tải một file ZIP **PRIVATE** lên Kaggle và chạy t09 | **việc tiếp theo** |
| d | PhatLavar | gửi lại một file ZIP | chờ bước c |

**Đang chờ giờ GPU (31/12/2026):** chưa bắt đầu chạy. PhatLavar còn hơn 4 giờ GPU cho tuần này và chờ hạn mức của tuần mới, dự kiến khoảng ngày 02/01/2027.

**Bước c, trên Kaggle.** Notebook tự lấy code từ GitHub ở tag `exp/f-pop-v1`.

1. Tải `runs/exports/f-pop-v1-inputs.zip` (141.491.173 byte) lên Kaggle thành một dataset mới, để chế độ **PRIVATE**.
2. Nhập [t09_f_pop.ipynb](../../notebooks/teachers/t09_f_pop.ipynb) thành notebook **PRIVATE**. Bật Internet, chọn một GPU T4 và gắn dataset vừa tạo.
3. Chạy hết các ô từ trên xuống dưới, một lượt. Dự kiến khoảng nửa giờ chuẩn bị và 8,6 giờ train*. Notebook chỉ in tiến độ, không in điểm.

**Bước d:** tải `f-pop-v1-results.zip` về và đặt vào `runs/imports/`.

**Nếu một phép kiểm tra trước khi train không đạt:** dừng lại và gửi thông báo lỗi.

**Nếu bị dừng giữa chừng, hoặc quá 10 giờ:**

1. Chạy ô xuất kết quả. Ô này liệt kê các lần chạy còn thiếu và cố ý báo lỗi ở cuối. Tải file ZIP chưa đủ đó về.
2. Mở phiên thứ hai, gắn cả file ZIP đó và dataset đầu vào.
3. Nếu có seed đang chạy dở, ghi lý do vào `RESTART_CAUSE`, ví dụ `{20330120: "Kaggle session ended"}`.
4. Chạy lại tất cả các ô. Seed nào đã đủ ba lần chạy thì được giữ; seed dở dang chạy lại từ đầu.

Sau đó kết quả được chấm điểm một lần bằng CPU. Lệnh chấm nằm ở [bản tiếng Anh](F_POP_V1.md#13-run-steps).

## 14. Các quyết định đã khóa

PhatLavar đã duyệt cả sáu quyết định theo đề xuất.

| Mã | Quyết định |
|---|---|
| **FPOP-D1** | Chạy lần thử cuối này |
| **FPOP-D2** | Tải bốn file |
| **FPOP-D3** | Học POP909-CL trước, nhạc thật sau, với ba nhánh R, S, P |
| **FPOP-D4** | Tạo âm thanh có giai điệu, phần lớn có trống, nhiều nhạc cụ và nhiều tốc độ; không chơi phần hợp âm mẫu |
| **FPOP-D5** | Dùng luật đặt tên của ta, bỏ qua đoạn không rõ, và dừng nếu còn quá ít `maj7` và `sus` |
| **FPOP-D6** | Chỉ nhận nếu đạt mọi điều kiện, không thử thêm lần nào nữa. `sus`, `maj7`, `dim` chỉ được báo cáo |

**Bản khóa cũng cho phép** chạy `fluidsynth.exe` trên máy của PhatLavar, và làm bước 2 mà không cần duyệt lại, nhưng chỉ khi bước 1 đạt mọi điều kiện.

**Chưa cho phép:** tải thêm gì khác, gửi audio của RWC hay âm thanh do ta tạo đi, dùng dữ liệu đang giữ kín, thay teacher, hay thử thêm dữ liệu cho F.

### Cách hiểu những chỗ bản khóa còn để ngỏ, cho bước 2

Đây là cách hiểu của người viết code, không thuộc nguyên văn bản khóa. Cả 27 điểm, trong đó 21 điểm về phần dữ liệu, nằm ở `implementer_readings` trong [config](../../configs/teachers/f-pop-v1.json).

1. **Phần học trước của P:** 24 đoạn của mỗi lượt lấy từ cùng một nguồn. 16 đoạn đầu chiếm 16/24 của mức lỗi dùng để chỉnh model, 8 đoạn còn lại chiếm 8/24.
2. **Đếm số bài cho loại hiếm:** "đúng ở ít nhất 5 bài" (`sus4`) là trung bình qua sáu seed của số bài có ít nhất một chỗ đúng. "Ít nhất 10 bài tốt lên" (`maj7`) so số giây đúng của từng bài, lấy trung bình qua sáu seed.
3. **Loại hiếm** được xét trên câu trả lời gốc của checkpoint cuối, không chỉnh về cùng số lượng.
4. **"Chưa xong"** chỉ được dùng khi còn thiếu lần chạy và tổng thời gian GPU đã ghi, kể cả các lần bị dừng, chạm giới hạn. Thiếu lần chạy vì lý do khác thì là INVALID (không có kết luận).
5. **Khả năng vượt giới hạn do may rủi** lấy từ F-MIX-v1, chưa đo cho P.
6. **"S hơn R rõ ràng"** nghĩa là S hơn R ít nhất 1,0 điểm và khoảng tin cậy nằm trên 0. Điều này chỉ thêm một ghi chú.

## 15. Nguồn và licence

- **POP909-CL:** kho dữ liệu dùng licence MIT; các bài hát thuộc về người khác. Ta đọc code đặt nhãn của họ nhưng không dùng. Bài báo: [arXiv 2510.06528](https://arxiv.org/abs/2510.06528).
- **FluidSynth:** LGPL, chạy như một chương trình riêng. **FluidR3:** MIT. **GeneralUser GS:** được dùng tự do; tác giả không bảo đảm được nguồn gốc của mọi mẫu âm thanh.
- **Nhánh R, S, P và mọi student của chúng đều là phi thương mại,** vì cả ba đều học RWC-Pop.

Danh sách đầy đủ nằm trong [phụ lục, tiếng Anh](F_POP_V1.md#3-sources-searched-rules-25-26).

## 16. Kết quả sẽ không cho biết

- **F nghe bài mới tốt đến đâu.** Vẫn dùng lại đúng 110 bài cũ.
- **F đã học được `sus`, `dim` hay `maj7` hay chưa.** Các bài dùng để chấm có quá ít loại này.
- **POP909-CL có vô ích không,** nếu nó không được nhận. Phép thử này khó phát hiện mức lợi nhỏ.
- Kết quả sẽ ra sao nếu có giọng hát thật hay bản phối thật thay cho âm thanh do máy tạo.

**Điểm yếu đã biết:** lần thử giống nhất, AAM, đã không giúp được. POP909-CL có ít hợp âm bốn nốt (khoảng 8,3% thời gian*), trong khi kết luận lại dựa vào loại này. Và 8.000 lượt học sau có thể làm F quên phần học trước.

## 17. CHƯA kiểm chứng

- Lần chạy trên Kaggle, thời gian mỗi lượt của phần học trước, và khả năng P vượt giới hạn chỉ do may rủi.
- **Có bài nào trùng với Billboard, GuitarSet hay SWD không.** Mới chỉ so tên với Billboard, và phép so đó yếu ([đính chính](#đính-chính-bộ-tải-về-có-tên-bài)).
- Mức 70% có hợp với `sus` và `dim` không.
- F nghe âm thanh do máy tạo có giống như nghe bản thu thật không. Các phép kiểm tra chỉ xét nhãn, giờ, cao độ và độ lớn, không xét độ giống thật.
- Các số có dấu *.

## 18. Kết quả

**Chưa có kết quả train.** Chưa train và chưa chấm điểm gì cho thí nghiệm này.

### Chuẩn bị dữ liệu (30/12/2026): đạt cả 13 phép kiểm tra

Receipt: [data-stage.json](../../reports/teachers/f-pop-v1/data-stage.json), [timing.json](../../reports/teachers/f-pop-v1/timing.json), [data-songs.csv](../../reports/teachers/f-pop-v1/data-songs.csv), [renders.csv](../../reports/teachers/f-pop-v1/renders.csv), [presets.csv](../../reports/teachers/f-pop-v1/presets.csv). Chạy ở tag `exp/f-pop-v1-data` (`88972f9`), máy tính mất 2,42 giờ. Đây là kiểm tra dữ liệu, không phải kết quả về teacher F.

| Phép kiểm tra | Kết quả |
|---|---|
| 1. File tải về | cả bốn đều đúng |
| 2. Kiểm kê | 906 file MIDI |
| 3. Code đặt nhãn | 492 trường hợp thử, 0 sai; đọc 1.957.767 thời điểm hai lần, không chỗ nào khác nhau |
| 4. Nhãn so với các nốt được chơi | xem bảng dưới; mọi lỗi cố ý đưa vào đều bị phát hiện, kể cả 20 trên 20 bài bị dời tông |
| 5. Tiếng nhạc cụ | giữ được cả 39 tiếng |
| 6. Chạy thử 12 bài | đạt; dự đoán mất 2,22 giờ |
| 7. Bài hỏng | loại 1 bài: 173, có 2,1% thời điểm có nhãn mà đặc trưng trống (giới hạn 2%) |
| 8. Giờ | 91,2% số bài nằm gần mức giữa (cần 80%); hai loại lỗi cố ý bị phát hiện ở 90,9% và 99,9% số bài (cần 90%) |
| 9. Cao độ trong âm thanh | nhãn khớp nhất ở 93,1% số đoạn (cần 80%); 1 trong 905 bài hợp với tông khác hơn: bài 063, bị loại |
| 10. Phép thử đối chứng | dời tông 100 bài thì cả 100 đều được nhận ra; nhãn sai chỉ khớp 5,4% số đoạn; GuitarSet đạt 96,9% |
| 11. Độ lớn | mức giữa là 3,69 trên mọi thời điểm và 3,72 ở chỗ có hợp âm (cho phép −0,53 đến 4,96) |
| 12. Còn đủ dữ liệu | 904 bài, 49,32 giờ có nhãn (cần 30); `maj7` 0,96 giờ (cần 0,5); `sus2` cộng `sus4` 1,94 giờ (cần 1,0) |
| 13. File ZIP | đạt; audio duy nhất là mười đoạn AAM của F-MIX-v1, không có âm thanh do ta tạo |

**Số của phép 8 nằm ở receipt thứ hai.** Do một lỗi nhỏ trong code, `data-stage.json` chỉ ghi "đạt" mà mất các con số. Chúng được tính lại từ đúng các bài đó, với đúng các giới hạn đó, và ghi vào `timing.json`. `data-stage.json` không bị sửa. Mức 90,9%, ứng với nhãn bị dời 0,2 giây, chỉ hơn mức cần 90% một chút.

**Từng loại hợp âm.** Cột "đúng" cho biết nhãn khớp với các nốt được chơi trong bao nhiêu phần thời gian được xét; cần 70%. Cột này đo trên cả 906 bài, còn số giờ là của 904 bài được giữ.

| Loại | Đúng | Số giờ giữ lại |
|---|---|---|
| `maj` | 96,0% | 25,56 |
| `min` | 98,6% | 17,43 |
| `min7` | 77,6% | 2,22 |
| `sus2` | **71,1%** | 1,27 |
| `maj7` | 73,7% | 0,96 |
| `sus4` | 84,9% | 0,68 |
| `7` | 75,0% | 0,67 |
| N | không xét | 0,30 |
| `dim` | 94,2% | 0,24 |
| `aug`, `dim7`, `hdim7`, `minmaj7` | chưa đến 0,1 giờ để xét | 0, thành X |

**`sus2` chỉ vừa đủ đạt:** 71,1% so với mức 70%.

**Tốc độ.** Có 14 file dùng phách không phải nốt đen (ba file nhịp 6/8, mười một file nhịp 3/8), nên phải tính tốc độ theo cách khác. Việc này được phát hiện khi xem lại code và đã xử lý trước khi tạo âm thanh cho bài nào.

**Dữ liệu để train:** `runs/exports/f-pop-v1-inputs.zip`, 141.491.173 byte, 18.511 đoạn, sha256 `9d04e47863f648cef559af3d27a7875344283fbefc0738c96c90f00676b584fe`, để **PRIVATE**, không nằm trong Git.

### Mỗi nhánh sẽ nghe những gì: chọn thử các đoạn

Ở đây mới chỉ chọn thử các đoạn nhạc: chưa có model, chưa train, chưa có điểm. Bảng ghi số giờ có nhãn trong cả lần chạy, trung bình sáu seed; đoạn nào được chọn nhiều lần thì tính nhiều lần. [Receipt](../../reports/teachers/f-pop-v1/draws.json).

| Loại | R | S | P |
|---|---|---|---|
| `7` | 53,9 | 63,9 | 55,2 |
| `min7` | 34,5 | 40,9 | 38,8 |
| `maj7` | 17,5 | 20,8 | 19,4 |
| `sus2` | 2,2 | 2,7 | 4,7 |
| `sus4` | 3,5 | 4,1 | 4,8 |
| `dim` | 1,5 | 1,7 | 1,9 |
| `maj` | 225,8 | 268,3 | 275,5 |
| `min` | 89,5 | 106,3 | 123,4 |
| N | 11,7 | 13,8 | 12,2 |
| tổng giờ có nhãn | 455,6 | 541,0 | 551,5 |

- **P nghe ít giờ `7`, `min7` và `maj7` hơn S,** nhưng nghe nhiều `sus2`, `sus4` và `dim` hơn.
- P nghe nhiều hơn R ở mọi loại trong bảng, vì R không có phần học trước.
- **Đây là đặc điểm của cách chọn đoạn, không phải kết quả.** Tuy vậy, kết luận lại dựa vào hợp âm bốn nốt và vào mức P hơn S.

### Đính chính: bộ tải về có tên bài

Mục 7 của bản khóa viết rằng bộ tải về không có tên bài. **Điều đó sai:** file `metadata.csv` trong ZIP có tên bài và tên nghệ sĩ. Bản khóa được giữ nguyên, phần này là đính chính.

Sau đó các tên bài được so với mọi tên bài Billboard, bỏ qua chữ hoa, dấu cách và dấu câu: **không trùng bài nào**. Phép so này yếu, vì chỉ có 4 tên viết bằng chữ Latin. Không loại trừ được bài hát lại dưới tên khác. Không điều kiện nào phụ thuộc vào việc này, và phép so không có receipt.

### Kiểm tra code

[Receipt](../../reports/teachers/f-pop-v1/setup-verification.json) ghi các test đã chạy trước khi commit, trên dữ liệu giả: không lỗi, gồm cả 18 lần chạy thử bằng đúng chương trình train và chấm điểm. Ở seed 20320110, nhánh R chọn đúng các đoạn như lần chạy F-MIX-v1 đã trả về. Receipt này không gồm việc chạy toàn bộ test.
