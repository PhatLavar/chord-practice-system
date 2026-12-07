# B5: đối chứng chroma chung và thêm Billboard cho F/E

[English](BILLBOARD_MIXTURE_INSTRUCTION.md) · [Notebook Kaggle b13](../../notebooks/baselines/b13_billboard_chroma_fe.ipynb) · [Config](../../configs/baselines/billboard-mixture.json)

## Mục tiêu và trạng thái

Kiểm tra thêm Billboard có giúp BTC/F và TE-DS/E với phân bổ compute cố định không, sau [bước audit](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md). **Chưa có kết quả train GPU đầy đủ.** Cache, test và CPU smoke chỉ kiểm chứng đường chạy, không chứng minh accuracy.

Cả bốn điều kiện khởi tạo mới bằng seed **20261119**. Không lấy điểm b12 rollon 0 hay checkpoint cũ làm control. Hai nhánh mới cùng đổi sang một recipe frontend; khác biệt giữa chúng là cách phân bổ dữ liệu.

| Teacher | Control | Nhánh thêm data | Updates | Global / microbatch |
|---|---|---|---:|---:|
| BTC/F, input 24D, output 170 | GuitarSet/SWD 50/50 | GuitarSet/SWD/Billboard 25/25/50 | 2.000 mỗi nhánh | 16 / 16 |
| TE-DS/E, input 24D, decoder unknown-289 | GuitarSet/SWD 50/50 | GuitarSet/SWD/Billboard 25/25/50 | 1.800 mỗi nhánh | 32 / 4 |

Có **bốn lượt train đầy đủ và bốn GPU profile riêng**, thêm bốn CPU smoke hai update và bốn CPU profile. Không early stopping; tổng 7.600 optimizer updates đầy đủ. Validation mỗi 100 updates, giữ lịch LR theo update. F chọn Tetrads trung bình đều GuitarSet/SWD cao nhất; E chọn token CE trung bình đều hai nguồn thấp nhất, lấy lần đạt tốt nhất đầu tiên. Billboard validation chỉ chấm phụ, không chọn checkpoint. Xuất cả selected/terminal cho ba corpus.

Nhánh mới giảm một nửa exposure các nguồn cũ trong cùng global batch/budget. Đây là đối chứng một recipe phân bổ thực tế, không phải thêm data nhưng giữ nguyên exposure cũ, cùng số token hay cùng wall time. Log lưu examples, frame/token có supervise và số example khác nhau theo nguồn. Hai family vẫn khác context/capacity; chưa phải ablation riêng architecture F so với E.

## Dữ liệu và chuẩn đầu vào

- GuitarSet: player 00–03 train, 05 development, bảo vệ player 04. SWD: fold composition 0, 38 train/10 validation. Billboard: 367 đại diện train_labeled và 110 development theo nhóm trùng cũ. Không dùng nhãn hidden/test.
- Kiểm tra hash archive và hash split có chuẩn hóa LF để không nhầm CRLF/LF thành thay đổi partition. Từ chối WAV trùng giữa GuitarSet/SWD và chuỗi feature trùng nguyên bản qua corpus/partition. Thiếu audio Billboard nên chưa chứng nhận hoàn toàn không trùng về âm thanh/tác phẩm.
- Dùng binary NNLS đã pin và **transform rollon 1 riêng**. Tính trên cả bản GuitarSet/SWD, đọc chroma Billboard chính thức như được phát hành. Giữ normalization none, A-first bass/treble, global tuning, whitening 1, shape 0,7. Không khẳng định tái lập tuyệt đối binary/extractor Billboard lịch sử.
- Một cache raw dùng chung F/E. F lấy mỗi hai frame native một frame, giữ hop 2048/22050 giây/context 108 frame. E lấy input 257×24 theo lưới 0,1 giây. N giữ nguyên; OOV/gap là ignore của F hoặc X của E, không đơn giản hóa chord lạ thành chord có trong vocabulary.
- Scalar F chỉ fit trên **train GuitarSet/SWD**, dùng chung hai nhánh và áp dụng cả ba corpus. Billboard/validation không tham gia fit. E giữ chroma raw và LayerNorm gốc.

Cache mới ở `data/processed/whole-record-nnls1/{smoke,full}/{guitarset,swd,billboard}/`. Mỗi NPZ có times native, chroma raw và project labels; references, index crop và hash audio nằm ở các JSON đã kiểm tra. B13 không cần tạo cache CQT native. Giữ nguyên cache/NNLS b11/b12 cũ.

## Sửa geometry số học và cập nhật số crop

Audit ban đầu lấy `end - start` tuyệt đối; một số crop đầy đủ thành 25,60000000000002 giây nên bị codec strict loại nhầm. Runtime mới dùng khoảng tương đối với duration crop đầy đủ **25,6 giây chính xác**, khớp cách căn theo sample native. Không đổi chord symbol hay onset annotation. Có regression test bản dài để ngăn lặp lại.

Index Billboard vẫn có **3.276 crop train / 985 validation**. Sau sửa geometry, **2.870 train / 877 validation** đạt token và feature, giữ **20,1051 / 6,1260 giờ**. Số này thay thế mức 2.389/753 thận trọng của audit đầu: thêm 481/124 crop, không mất crop nào đã nhận; mọi token sequence được nhận trước đó vẫn cùng hash. Những target thật sự không đạt grid/endpoint vẫn bị loại: 135 train/33 validation; thiếu feature 277/80, các lý do có giao nhau.

Đây không phải sửa annotation hay accuracy tăng. Báo cáo admission cũ được giữ làm snapshot lịch sử; cache/index mới và setup verification mô tả protocol đang chạy.

## Chấm đủ reference, kể cả vùng thiếu quan sát

Giữ toàn bộ thời lượng raw reference validation. Crop target E không hợp lệ bị loại khỏi CE/train nhưng vẫn decode từ SOS nếu có feature. Crop cuối có quan sát một phần chỉ decode đến duration quan sát, sau đó thêm đoạn X. Crop hoàn toàn không có quan sát là X toàn bộ, không giả model đã decode token.

Billboard có **98 crop validation bị thiếu một phần/toàn bộ quan sát**, trong đó **hai crop mất quan sát toàn bộ**; train tương ứng 330 và một. Đây là đếm theo duration liên tục, khác 80/277 crop không đủ các điểm lưới input yêu cầu. Index lưu riêng cả hai. Domain E quan sát kết thúc ở frame native cuối + một hop native, giới hạn trong extent annotation. Ô frame F cuối được giới hạn ở timestamp F cuối + hop F; raw reference còn lại là X. Không bỏ phần đuôi khỏi mẫu số recognition hay đổi thành N.

Quy tắc giữ lưới thời gian riêng của từng family, không chứng nhận duration/căn waveform của Billboard feature-only. Duration cung cấp domain tham chiếu, không cung cấp lịch sử chord hay boundary để decode. Nearest-grid lệch tối đa một hop native. Feature whole-recording là offline, chưa chứng minh streaming/causal.

## Cách chạy b13 trên Kaggle

1. Import b13 mới nhất, bật Internet và GPU, chạy lần lượt. Setup pull source, cài và kích hoạt `acr` trong kernel đang chạy rồi chạy regression. Session mới có thể skip test E trước khi clone source pin; CPU smoke model thật sẽ kiểm tra source sau đó.
2. Tạo/dùng lại NNLS pin và transform rollon 1 riêng. Tải GuitarSet/SWD audio và archive Billboard có kiểm tra hash. Không yêu cầu/tải audio Billboard.
3. Chuẩn bị smoke cache với hai train/hai development mỗi corpus. Vẫn trích xuất cả bản để giữ context; chỉ rút ngắn phần validation chấm smoke. Chạy bốn CPU profile và bốn smoke hai update; cap E tám token chỉ kiểm tra pipeline.
4. Tạo full cache **300 GuitarSet + 48 SWD + 477 Billboard**, rồi bốn GPU profile/train riêng. Preprocessing có thể tiếp tục các bản đã seal nếu source/recipe không đổi; phần chưa seal phải tính lại. File lạ, hash sai, đổi recipe/split làm dừng reuse. Không đổi code/dependency giữa session.
5. Train model **không resume optimizer**. Giữ stage hỏng/dở và đổi `RUN_TAG` mới; stage hoàn tất chỉ reuse khi identity/artifact/profile-link khớp. Khôi phục cache preprocessing không phải resume train.
6. Export và tải cả hai:
   - `b5-billboard-fe-seed20261119-results.zip`
   - `b5-billboard-fe-seed20261119-results-checkpoints.zip`

Thêm cả hai vào `runs/imports/`, giữ Kaggle version/output đến khi review. ZIP checkpoint có bốn weights selected đầy đủ. ZIP results có timeline selected/terminal đủ duration, quyết định frame gọn, event CSV/quality, reference, snapshot code/config, history/exposure. **Không lưu logits 170 chiều** trong protocol mới để giảm tải xuống; muốn xác nhận lại số probability của event cần replay checkpoint selected. Không xuất audio, feature cache, binary plugin hoặc weights terminal/smoke. Argmax vẫn đủ để chấm lại recognition toàn timeline.

Xem Root/MajMin/Triads/Tetrads từng corpus, support từng lớp/N, segmentation và vùng X bên cạnh tiêu chí chọn trên hai corpus cũ. Một seed trên development đã dùng nhiều lần chỉ là screen, chưa chứng minh chord hiếm, benchmark single-corpus/five-fold, lợi ích multicorpus phổ quát hay KD/student.

## Kiểm tra local

Test mới kiểm tra sampler cũ và tỷ lệ mới, loại Billboard/validation khỏi scalar, target/feature mask, crop mất quan sát toàn bộ, output gọn, khôi phục cache từng bản, hash hỏng và duration bản dài. Vẫn kiểm tra contract runner/evaluator/notebook cũ. [Setup verification](../../reports/baselines/billboard-mixture/setup-verification.json) ghi **184 tests qua**, đủ sáu cache smoke/full thật và tám stage CPU profile/train riêng. Full cache có 300 GuitarSet, 48 SWD, 477 Billboard. Đã kiểm tra đủ 4.675 feature view E train/validation finite, shape 257×24. Control F có 740 window GuitarSet/655 SWD; Billboard thêm 7.837. Scalar full dùng chung là mean 0,4142470885/std 0,7744170709 từ 278 bản control-train. Bốn CPU run hai update qua kiểm tra khởi tạo, normalization, exposure, reload selected và timeline đầy đủ. Test routing notebook/đóng hai ZIP dùng fixture; chưa có VRAM GPU, đường train đầy đủ hoặc kết luận accuracy trước kết quả Kaggle.

GuitarSet giữ 394 crop E train/100 validation encode được như native. SWD có 260 train/64 validation, so với 259/64 của cache native cũ: thêm một crop nhờ geometry tương đối ổn định, không mất hoặc đổi token ở các crop đã nhận trước. Vẫn chấm recognition đủ 66 crop SWD validation. Thay đổi được ghi rõ cùng sửa duration Billboard; không viết lại artifact admission/cache lịch sử.

## Sửa lỗi setup Kaggle — 7/12/2026

Bản clone Kaggle mới dừng ở test setup, trước khi trích xuất feature hoặc train. Fixture đóng ZIP dùng `TemporaryDirectory(dir=runs)`, nhưng Git bỏ qua `runs/` nên clone mới chưa có thư mục này. Cache local có sẵn đã che mất sự phụ thuộc đó. Test nay tạo workspace tạm trong project root có sẵn và tự dọn file của chính nó. Không đổi model, cell notebook, budget hoặc cache identity. Bằng chứng tái hiện và kiểm tra trên checkout sạch nằm trong [báo cáo sửa setup](../../reports/baselines/billboard-mixture/kaggle-setup-fix.json).

Với đúng lỗi setup này, chạy lại **cell code đầu tiên** của notebook. Lệnh `git pull --ff-only origin main` có sẵn sẽ tải bản sửa test rồi chạy lại kiểm tra. Không cần import lại notebook hoặc khởi động lại train GPU vì lần lỗi này chưa bắt đầu train. Khi setup qua, tiếp tục các cell còn lại.
