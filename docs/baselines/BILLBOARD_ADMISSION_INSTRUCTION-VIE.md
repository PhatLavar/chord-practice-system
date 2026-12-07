# B5: audit Billboard và thống nhất NNLS cho F/E

Cập nhật: [setup b13 chroma chung](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) đã triển khai và kiểm tra local. Số crop admission bên dưới giữ làm snapshot lịch sử; geometry tương đối ổn định sửa lỗi eligibility do số thực trong runtime mới. Xem hướng dẫn mới để biết số hiện tại, cache và trạng thái GPU còn chờ.

[English](BILLBOARD_ADMISSION_INSTRUCTION.md) · [Config audit](../../configs/baselines/billboard-admission.json)

## Trạng thái — 7/12/2026

Đã hoàn tất audit nguồn/target và sáu lượt probe feature bằng audio thật. Billboard là **ứng viên để thử multicorpus với feature tương thích cho cả F và E**; chưa chứng minh cùng binary extractor lịch sử, khớp waveform hay cải thiện model. **Bước này chưa tạo full cache mới, trainer ba corpus, notebook train Kaggle hoặc chạy train model.** Đó là phần triển khai kế tiếp sau các kết luận dưới đây.

Giữ [nguồn và split P0 đã kiểm chứng](../p0/P0_INSTRUCTION.md). Không dùng lại cache P1 để ghép: cache đó đã chuẩn hóa riêng mỗi block 12 chiều và dùng đường mapping nhãn cũ. Hướng mới dùng chroma raw chính thức và mapper exact-pitch-set của các baseline audio.

## Nguồn và split

[Nguồn chính thức](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/) cung cấp annotation/feature, không kèm audio gốc. P0 có 890 slot ghép được nhãn/feature, 883 slot đạt điều kiện và 734 nhóm đại diện. Audit mới giữ nguyên các nhóm, không chia lại hay lấy thêm nhãn hidden.

| Role cũ | Số đại diện | Cách dùng |
|---|---:|---|
| train_labeled | 367 | Audit; ứng viên train bổ sung sau này |
| validation | 110 | Audit; chấm development phụ sau này |
| train_hidden | 146 | Không đọc nội dung annotation, không chuyển thành supervised |
| test | 111 | Không đọc nội dung annotation hoặc chấm điểm |

Hash index, LAB và Chordino khớp P0; hash manifest được pin có chuẩn hóa LF. Artist/title khớp index. Không thấy credit sau chuẩn hóa vượt qua partition hay feature trùng về giá trị trong 477 đại diện đã chọn. Không gọi đây là kiểm tra lại mọi bản thu không có/không được chọn.

**Giới hạn trùng giữa corpus:** GuitarSet là các màn trình diễn ngẫu hứng, không có catalog ID bài thương mại tương ứng; SWD hiện là Schubert D911. Catalog/provenance đang có chưa xác định được một bản Billboard trùng. Tuy nhiên, thiếu audio Billboard nên không thể dùng waveform hash/audio fingerprint để chứng nhận không trùng bất kỳ bản thu, bản phối hay tác phẩm nào. Báo cáo ghi rõ phần này chưa xác minh, không khẳng định chắc chắn không trùng.

## Dữ liệu phù hợp với interface hiện tại

| Chỉ số | Train có nhãn | Validation |
|---|---:|---:|
| Thời lượng annotation | 22,0117 giờ | 6,6442 giờ |
| Frame feature native 24D | 1.705.222 | 514.764 |
| Frame F sau khi giữ đúng hop | 852.611 | 257.382 |
| Frame F có nhãn complete/N được chấm | 748.250 | 228.016 |
| Crop E ứng viên 25,6 giây | 3.276 | 985 |
| Crop E đạt cả token và feature | **2.389** | **753** |
| Crop E thiếu độ phủ feature | 277 | 80 |
| Crop E không đạt lưới/endpoint | 616 | 157 |
| Thời lượng gốc giữ trong crop E hợp lệ | **16,6847 giờ (75,80%)** | **5,2442 giờ (78,93%)** |

Hai lý do loại có giao nhau: sáu crop train và năm crop validation không đạt cả hai. Không cộng hai số như các nhóm rời nhau. Cả 477 bản đều parse được; không loại nguyên bản vì nhãn/feature sai định dạng. Raw reference giữ nguyên. Không đạt grid nghĩa là onset trùng hoặc bị làm tròn ra ngoài clip ở lưới 0,1 giây; không đồng nghĩa annotation nguồn sai.

F lấy mỗi hai frame NNLS một frame, giữ hop 2048/22050 giây và độ dài context 108 frame như baseline. Nếu dùng thẳng mọi frame native thì context thời gian sẽ bị giảm một nửa. N vẫn là N, OOV/gap bị bỏ qua khi supervise complete chord, không đổi thành N. Số frame được chấm có gồm N, chưa phải accuracy.

E giữ unknown-289, 14 quality, Root chung cho N/X và quality N/X riêng. Không thêm head Bass/extension mới. Input 257×24 ở lưới 0,1 giây; endpoint crop đầy đủ có thể được lấy khi có quan sát; phần sau duration thật được zero-pad. Feature thiếu **bên trong** khoảng annotation không được coi là padding/im lặng. Crop đó bị loại khỏi train/CE; không dịch onset, xóa chord khác nhau hay bịa feature để qua điều kiện.

Làm tròn grid tạo bất đồng nhãn theo thời lượng khoảng 631,04 giây / 1,0506% trên train giữ lại và 202,76 giây / 1,0740% trên validation giữ lại. Đây chỉ là chênh lệch với nhãn được cung cấp, không phải sai số so với boundary audio thật. Nguồn chính thức giải thích chỉ chord đầu mỗi phrase được căn thủ công; các mốc tiếp theo được nội suy. Cần giữ giới hạn này khi đánh giá boundary của E.

[Summary](../../reports/baselines/billboard-admission/admission.json) có số giây từng quality trước/sau lọc E. Billboard bổ sung ví dụ major/minor/seventh và N, chưa chứng minh giải quyết chord hiếm. Lọc crop làm thay đổi hỗ trợ lớp; riêng N train giảm từ 3.587,67 xuống 2.080,67 giây giữ lại.

## Recipe chung và probe thực tế

Billboard ghi NNLS mặc định với **rolloff 1%**. [Source NNLS đã pin](https://github.com/c4dm/nnls-chroma/tree/4c5f214a75cb354f8d8c933e161377c5b4d83713) gọi tham số này là `rollon`, mặc định 0; b11/b12 trước dùng 0. Cùng 24 chiều chưa đủ tương thích.

Tạo transform riêng: rollon 1, NNLS bật, global tuning, whitening 1, shape 0,7, normalization none, bass rồi treble theo thứ tự A-first. Hướng mới trích xuất ở 44.100 Hz, block 16.384, hop 2.048, thêm một block phân tích bên phải rồi bỏ output vượt duration. Release không công bố đầy đủ version host/plugin và block/sample-rate lịch sử; khớp tham số được mô tả và tỷ lệ timestamp chưa chứng minh khớp binary/số học tuyệt đối.

**Tính NNLS một lần trên cả bản GuitarSet/SWD, rồi lấy lưới của từng teacher.** E cũ tính riêng trên crop đã pad, nên context tuning/phân tích khác. Không lấy điểm b12 làm control trực tiếp cho lượt thêm dataset với recipe mới.

[Probe thật](../../reports/baselines/billboard-admission/recipe-probes.json) dùng hai bản train định trước `00_BN1-129-Eb_comp` và `Schubert_D911-01_HU33`, không đọc player 04 bảo vệ. Hash audio khớp admission. Sáu lần chạy so sánh full-record rollon 0/1 và crop-first rollon 1:

- Thay rollon: mean absolute difference feature 0,02980 GuitarSet / 0,12394 SWD; max 1,9290 / 2,4009. Đây là đơn vị feature, không phải điểm accuracy.
- Full-record so với crop-first ở cửa sổ E đầu: mean 0,0000001204 GuitarSet / 0,013335 SWD. Bản GuitarSet chỉ dài 22,324 giây nên khác biệt chủ yếu là padding cuối; không suy rộng mức nhỏ đó cho mọi bản guitar dài hơn.
- Feature finite/nonnegative, đúng timing F và dựng được input E 257×24 thật. GuitarSet có 224 frame quan sát/33 frame zero-pad; SWD đủ 257 frame quan sát. Lệch nearest-grid tối đa 23,175 ms.

Code/transform NNLS và cache b11/b12 cũ giữ nguyên. File probe nằm trong `runs/billboard-recipe-probes/` được ignore; kết quả máy đọc trong `reports/`, docs chỉ chứa Markdown.

## Screen đề xuất — chưa triển khai/chạy

Sau khi tạo và kiểm tra full cache/adapter chung, chạy bốn lượt mới: mỗi F/E có control GuitarSet+SWD và nhánh +Billboard. Giữ architecture, loss, seed, chiều đầu vào, budget và cách chọn checkpoint. Cả hai nhánh phải dùng full-record rollon 1; lấy control rollon 0 cũ sẽ trộn thay đổi data với thay đổi frontend.

Đề xuất screen đầu seed 20261119, F 2.000 / E 1.800 updates. Control lấy mẫu 50/50 GuitarSet/SWD; nhánh mới 25/25/50 GuitarSet/SWD/Billboard, tương ứng batch F 4/4/8 và E 8/8/16. Đây là tái phân bổ budget cố định, giảm một nửa exposure các nguồn cũ; không gọi là chỉ thêm data mà giữ nguyên exposure cũ. Báo examples, scored frames và supervised tokens từng corpus; cùng số examples không có nghĩa cùng số tokens.

Fit scalar F chỉ trên train GuitarSet/SWD của control rồi dùng chung hai nhánh, không lấy thống kê Billboard/validation để đổi scale. E giữ raw chroma và LayerNorm đầu vào. Chọn checkpoint theo hai development pool GuitarSet/SWD như cũ; Billboard validation chỉ là kết quả phụ, không thêm vào tiêu chí chọn. Chỉ train các đại diện Billboard train_labeled.

Trước train phải triển khai đánh giá đủ thời gian: target invalid-grid có thể không dùng cho CE nhưng vẫn phải free-run khi có feature. Đuôi thiếu quan sát cần mask X rõ ràng; không bỏ raw reference của phần đó hoặc kéo dài chord qua vùng không có feature. Không báo recognition chỉ trên 753 crop validation dễ/đủ điều kiện hơn.

Pilot chưa thay thế đối chứng train từng corpus, five-fold hay benchmark khớp bài báo. Chỉ lặp seed sau khi screen có tín hiệu đáng xác nhận. Dataset clip dự trù, thay architecture/loss E, chốt teacher và student/KD vẫn là các hướng riêng.

## Tái lập và kiểm tra

Các lệnh audit/probe và điều kiện Linux/Ubuntu WSL có ở cuối bản tiếng Anh. Dùng folder output mới; probe cần archives/cache audio đã admit và host/plugin đã pin từ b11. Không cài/tải thêm gì hay chạy optimizer model. Bộ regression **175 tests qua**, gồm năm test mới cho thiếu đuôi feature, hop F/geometry E, N/OOV/gap, grid strict, chống rò nhóm trùng và transform riêng. Kiểm tra setup/import notebook cũ vẫn nằm trong bộ test.

[Bản kiểm chứng](../../reports/baselines/billboard-admission/verification.json) lưu hash source/config/report, kiểm tra phép tổng, thời lượng giữ lại, điều kiện crop và geometry input. [Ledger bản thu](../../reports/baselines/billboard-admission/recordings.json) và [ledger crop](../../reports/baselines/billboard-admission/crops.json) giữ từng quyết định. Các kiểm tra này chưa đồng nghĩa full cache/trainer sẵn sàng. Nearest-grid chỉ cho phép độ lệch tối đa một hop NNLS native, không kéo dài tùy ý qua phần đuôi thiếu feature.
