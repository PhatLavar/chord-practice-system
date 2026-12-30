# F-POP-v1: POP909-CL, do ta tự tạo âm thanh, có giúp teacher F không?

[English](F_POP_V1.md)

**Trạng thái (30/12/2026): LOCKED by PhatLavar ngày 30/12/2026; đang viết code; chưa có kết quả nào.** Nguyên văn protocol ở [phụ lục, tiếng Anh](F_POP_V1.md#appendix-a-locked-protocol).

**Đây là lần thử dữ liệu cuối cùng cho F** ([luật dừng của PhatLavar](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026)). Kết quả thế nào thì công thức dữ liệu của F cũng chốt luôn.

**Những gì giữ nguyên:** teacher (model "thầy" của dự án) đang dùng vẫn là F + HMM hiện tại. Bộ train chính thức của F là bài hát + RWC-Pop. GuitarSet người chơi 04, Billboard test và Billboard `train_hidden` vẫn được giữ kín.

| Mục | Tình trạng |
|---|---|
| Config, code, test, notebook | đang làm |
| Commit, tag, receipt | đang làm |

**Các từ dùng trong trang này.**

- **Hợp âm bốn nốt:** gồm `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy). N là "không có hợp âm". X là "bỏ qua khi train".
- **`sus2`, `sus4`:** hợp âm "treo", nốt thứ ba được thay bằng nốt thứ hai hoặc thứ tư. **`dim`:** hợp âm giảm.
- **So ở cùng số lượng:** trước khi so điểm, ta chỉnh cho hai nhánh nói "hợp âm bốn nốt" nhiều bằng nhau ([cách làm](F_RWC_V1-VIE.md#so-ở-cùng-số-lượng-là-làm-gì)).
- **MIDI:** file chỉ ghi nốt nhạc, không có âm thanh. **Tạo âm thanh (render):** cho máy "chơi" các nốt đó. **SoundFont:** bộ tiếng nhạc cụ mà máy dùng để chơi.

Số có dấu * là ước tính, số đếm hoặc phép tính làm trước khi khóa, **không có receipt**.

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

**Tên `sus2` và `sus4` trong bộ này không đáng tin.** Hai loại này có thể dùng chung ba nốt, chỉ nốt thấp nhất mới phân biệt được, mà chương trình đặt nhãn của họ lại bỏ qua nốt thấp nhất. Áp dụng luật của ta cho đúng 114 file mẫu thì ước tính cả bộ có khoảng 1,6 giờ* `sus2` và 0,7 giờ* `sus4`, thay vì 1,2 và 1,1. Khoảng 0,1 giờ* `min7` của họ có thể là `maj6`. Vì vậy ta tự đọc các nốt hợp âm, không dùng tên của họ.

## 3. Tải dữ liệu

Bốn file đã được duyệt, tổng 170.159.110 byte, cùng các file licence:

| File | Byte | Để làm gì |
|---|---|---|
| `POP909_processed.zip` ([POP909-CL](https://github.com/AndyWeasley2004/POP909-CL-Dataset)) | 4.814.351 | nốt nhạc và hợp âm |
| `fluidsynth-v2.6.4-win10-x64-cpp11.zip` ([FluidSynth](https://github.com/FluidSynth/fluidsynth)) | 2.731.260 | chương trình tạo âm thanh |
| `fluid-soundfont.tar.gz` (FluidR3) | 130.294.103 | tiếng nhạc cụ |
| `GeneralUser-GS.sf2` v2.0.3 | 32.319.396 | tiếng nhạc cụ |

Mỗi file nằm trong một thư mục riêng và được coi là chưa đáng tin; chỉ chạy đúng một chương trình là `fluidsynth.exe`. Mã kiểm tra nằm trong [phụ lục](F_POP_V1.md#4-downloads-fpop-d2).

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

**"Dừng" nghĩa là:** không dùng POP909-CL, không làm bước 2, và công thức vẫn là bài hát + RWC-Pop. PhatLavar không phải nghe hay kiểm tra gì bằng tay.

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
- **Các bước về teacher** là [ba điều kiện đã có](F_LEN_V1-VIE.md#còn-cần-gì-trước-khi-một-f-mới-thay-teacher-hiện-tại). Chúng cần được duyệt riêng.
- **Kết luận nào cũng không dẫn đến một lần thử dữ liệu khác.** Không thử tỷ lệ khác hay seed khác. Nếu S hơn R thì chỉ ghi lại.
- **Máy bị dừng giữa chừng không phải là kết quả:** seed đó chạy lại từ đầu. Nếu hết giờ mà chưa đủ sáu seed thì kết luận là NOT ADOPTED, lý do "chưa xong".

## 12. Chi phí

| Mục | Ước tính |
|---|---|
| Bước 1, trên máy của PhatLavar | khoảng 2 giờ*, tối đa 5 giờ |
| Ổ đĩa | nhiều nhất khoảng 1,5 GB* |
| File ZIP riêng tư cho Kaggle | khoảng 150 đến 200 MB* |
| Bước 2 | 18 lần chạy, khoảng 8,6 giờ GPU* |
| Giới hạn | 3.000 giây mỗi lần chạy, tổng 10 giờ; quá 10 giờ thì không bắt đầu seed mới |

## 13. Các bước chạy

| Bước | Ai làm | Việc | Trạng thái |
|---|---|---|---|
| a | phiên chính | viết code và test | đang làm |
| b | phiên chính | bước 1: tải file, đặt nhãn, tạo âm thanh, kiểm tra | đã bắt đầu tải; phần còn lại chờ bước a |
| c | PhatLavar | tải một file ZIP **PRIVATE** lên Kaggle và chạy một notebook | chỉ khi bước 1 đạt |
| d | PhatLavar | gửi lại một file ZIP | chờ bước c |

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

- Còn bao nhiêu giờ `sus2`, `sus4`, `min7` và `hdim7` sau khi áp dụng luật của ta.
- FluidSynth có chạy được trên máy này không, nhanh chậm ra sao, và hai lần tạo có cho ra file giống hệt nhau không.
- Bên trong các file sẽ tải có gì.
- Thời gian mỗi lượt của phần học trước, và khả năng P vượt giới hạn chỉ do may rủi.
- Có bài nào trùng với các bài dùng để chấm không: bộ tải về không có tên bài.
- Mức 70% có hợp với `sus`, `dim` và `aug` không.
- Các số có dấu *.

## 18. Kết quả

**Đang chờ. Chưa train và chưa chấm điểm gì; bước 1 cũng chưa có kết quả.**
