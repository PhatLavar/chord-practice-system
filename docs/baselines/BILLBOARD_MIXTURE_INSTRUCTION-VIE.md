# B5: đối chứng chroma chung và thêm Billboard cho F/E

[English](BILLBOARD_MIXTURE_INSTRUCTION.md) · [Notebook Kaggle b13](../../notebooks/baselines/b13_billboard_chroma_fe.ipynb) · [Config](../../configs/baselines/billboard-mixture.json)

## Mục tiêu và trạng thái

Kiểm tra thêm Billboard có giúp BTC/F và TE-DS/E với phân bổ compute cố định không, sau [bước audit](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md). **Screen GPU một seed đã hoàn tất và kiểm chứng; xem kết quả bên dưới.** Cache, test và CPU smoke trước đó chỉ kiểm chứng đường chạy, không chứng minh accuracy.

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

## Kiểm tra local trước lượt GPU

Test mới kiểm tra sampler cũ và tỷ lệ mới, loại Billboard/validation khỏi scalar, target/feature mask, crop mất quan sát toàn bộ, output gọn, khôi phục cache từng bản, hash hỏng và duration bản dài. Vẫn kiểm tra contract runner/evaluator/notebook cũ. [Setup verification](../../reports/baselines/billboard-mixture/setup-verification.json) ghi **184 tests qua**, đủ sáu cache smoke/full thật và tám stage CPU profile/train riêng. Full cache có 300 GuitarSet, 48 SWD, 477 Billboard. Đã kiểm tra đủ 4.675 feature view E train/validation finite, shape 257×24. Control F có 740 window GuitarSet/655 SWD; Billboard thêm 7.837. Scalar full dùng chung là mean 0,4142470885/std 0,7744170709 từ 278 bản control-train. Bốn CPU run hai update qua kiểm tra khởi tạo, normalization, exposure, reload selected và timeline đầy đủ. Test routing notebook/đóng hai ZIP dùng fixture; ở mốc chuẩn bị đó chưa có VRAM GPU hoặc kết quả train đầy đủ. Các số GPU/recognition hiện được ghi ở phần import đã kiểm chứng bên dưới.

GuitarSet giữ 394 crop E train/100 validation encode được như native. SWD có 260 train/64 validation, so với 259/64 của cache native cũ: thêm một crop nhờ geometry tương đối ổn định, không mất hoặc đổi token ở các crop đã nhận trước. Vẫn chấm recognition đủ 66 crop SWD validation. Thay đổi được ghi rõ cùng sửa duration Billboard; không viết lại artifact admission/cache lịch sử.

## Sửa lỗi setup Kaggle — 7/12/2026

Bản clone Kaggle mới dừng ở test setup, trước khi trích xuất feature hoặc train. Fixture đóng ZIP dùng `TemporaryDirectory(dir=runs)`, nhưng Git bỏ qua `runs/` nên clone mới chưa có thư mục này. Cache local có sẵn đã che mất sự phụ thuộc đó. Test nay tạo workspace tạm trong project root có sẵn và tự dọn file của chính nó. Không đổi model, cell notebook, budget hoặc cache identity. Bằng chứng tái hiện và kiểm tra trên checkout sạch nằm trong [báo cáo sửa setup](../../reports/baselines/billboard-mixture/kaggle-setup-fix.json).

Với đúng lỗi setup này, chạy lại **cell code đầu tiên** của notebook. Lệnh `git pull --ff-only origin main` có sẵn sẽ tải bản sửa test rồi chạy lại kiểm tra. Không cần import lại notebook hoặc khởi động lại train GPU vì lần lỗi này chưa bắt đầu train. Khi setup qua, tiếp tục các cell còn lại.

## Kết quả GPU b13 đã kiểm chứng — 7/12/2026

Cả hai ZIP qua CRC, manifest export/stage đầy đủ, snapshot source/config và hash state-dict của bốn checkpoint selected. Các run dùng commit `d46707d`, seed 20261119, đúng budget. [Audit và chấm độc lập](../../reports/baselines/billboard-mixture/result-verification.json) kiểm tra 16 stage profile/train và **48 bộ kết quả**: smoke/full × control/candidate × F/E × selected/terminal × ba corpus. Quyết định BTC dựng lại timeline frame; token E dựng lại timeline theo observed duration và X tail. Root/MajMin/Triads/Tetrads từng corpus/bản thu, quality và segmentation E đều khớp. Không bỏ vùng thiếu feature khỏi thời lượng chấm.

Tetrads của selected full run, tính theo thời lượng (%); delta là điểm phần trăm. Đây là development đã dùng nhiều lần, chưa phải benchmark bài báo.

| Teacher | Corpus | Control G/S | +Billboard | Delta |
|---|---|---:|---:|---:|
| F / BTC | GuitarSet | 25.42 | 24.96 | -0.46 |
| F / BTC | SWD | 53.96 | 49.16 | -4.80 |
| F / BTC | Billboard | 42.34 | 49.80 | +7.46 |
| E / TE-DS | GuitarSet | 9.58 | 7.01 | -2.56 |
| E / TE-DS | SWD | 18.98 | 26.07 | +7.10 |
| E / TE-DS | Billboard | 17.94 | 25.13 | +7.19 |

F chọn update 1.600/2.000 tương ứng control/candidate; E chọn 1.800 ở cả hai. Mean Tetrads G/S chia đều corpus của F giảm **39,69% → 37,06%**. E tăng **14,28% → 16,54%**, nhưng đây chỉ là diagnostic recognition: E chọn checkpoint bằng **token CE**, và CE xấu đi **2,3693 → 2,4642**. Không gọi E là checkpoint được chọn theo Tetrads. Terminal F vẫn cùng chiều (-0,15/-3,79/+8,74 điểm trên G/S/B); selected và terminal E giống nhau. Tổng bốn stage train khoảng 49,1 phút GPU, chưa tính setup/feature; peak allocation F khoảng 0,42 GiB, E 0,62–0,63 GiB, không phải toàn bộ bộ nhớ GPU/process.

Đánh đổi compute phải được giữ rõ: F control nhận 16.000 G + 16.000 S example; candidate nhận 8.000 G + 8.000 S + 16.000 B. E tương ứng 28.800 + 28.800 so với 14.400 + 14.400 + 28.800. Window F và crop E là đơn vị khác nhau. Chưa tách được tác động lệch miền dữ liệu khỏi tác động giảm một nửa số mẫu corpus cũ, và chưa biết kết quả nếu thêm data nhưng giữ nguyên lượng G/S. Không so trực tiếp với b12 rollon 0 lịch sử.

### Lỗi dự đoán và chất lượng hợp âm

[Diagnostic đủ thời lượng](../../reports/baselines/billboard-mixture/result-analysis.json) cho thấy E dự đoán X trên **58,59% → 80,05%** thời lượng GuitarSet. Trong 100 crop validation, **43 → 79** crop phát đúng một event X. Không có crop GuitarSet mất quan sát toàn bộ: các event X đó là hành vi model, không phải giải thích bằng thiếu feature. Số segment E đã gộp giảm 264 → 86 so với 736 segment reference ở GuitarSet; SWD 383 → 114 so với 812; Billboard 3.888 → 1.560 so với 11.232. Undersegmentation score xấu đi trên cả ba. Oversegmentation score cao riêng lẻ không chứng minh segmentation tốt. Forced-stop bằng 0 chỉ cho thấy decoder kết thúc được, không cho thấy đoán đúng.

F tăng Billboard một phần nhờ recall theo thời lượng của N **0 → 53,57%**, maj **69,05% → 77,74%**, min **42,61% → 50,43%**. Nhưng recall exact dominant-7 giảm **12,73% → 2,84%** ở Billboard và **21,16% → 7,05%** ở SWD. Min7/maj7 vẫn bằng 0. E tăng maj Billboard 30,80% → 45,30%, nhưng dominant-7 giảm 5,52% → 0,70%. Đây là thống kê duration trên timeline đầy đủ theo eligibility từng metric; khác event recall dùng gold boundary hoặc precision/coverage trước đây. Chưa giải quyết được chord hiếm/non-triad.

### Replay mẫu từ checkpoint selected

[Replay CPU](../../reports/baselines/billboard-mixture/selected-sample-replay.json) chọn trước bản validation đứng đầu theo thứ tự tên của mỗi corpus: `05_BN1-129-Eb_comp`, `Schubert_D911-08_HU33`, `0022`. Load strict cả hai arm/F/E, giữ normalization F đã export, không optimizer hoặc gold decoder prefix. **8.262 quyết định frame F, 32 chuỗi token crop E và winner của 392 event F khớp**, max sai lệch probability 5,96e-7; weights không đổi. Đây là ba bản mỗi model, chưa replay toàn corpus hoặc mọi probability.

Hash container feature local khác Kaggle; nguồn raw/producer/split khớp và dự đoán mẫu khớp, nhưng chưa chứng nhận array feature giống từng byte. Transform local khác raw hash do CRLF/LF: SHA sau chuẩn hóa LF khớp chính xác transform export. Kiểm tra này không sửa cache hoặc bỏ qua thay đổi tool tùy ý. Audit toàn bộ chấm lại từ quyết định đã lưu; do bỏ logits frame, riêng ZIP results không đủ xác nhận lại mọi probability event.

Chấm lại artifact bằng `python tools/verify_billboard_mixture.py --output runs/b5-recheck.json`. Replay mẫu dùng `python tools/replay_billboard_samples.py --output runs/b5-sample-recheck.json`, cần cache whole-record NNLS-1 local đã kiểm chứng và source TE-DS pinned. Hai lệnh dừng nếu output đã có để giữ bằng chứng cũ.

### Quyết định sau screen

Giữ F control hai corpus mới làm mốc cho GuitarSet/SWD. Lưu candidate +Billboard như kết quả theo corpus có bằng chứng, chưa thay thế đồng loạt. E cần diagnostic có giới hạn về phân bố target/X trên train, loss và free-running trước khi mở rộng corpus/seed hoặc chốt teacher. Đây là giả thuyết cần kiểm tra, chưa kết luận bug implementation. Nếu sau này giữ nguyên lượng mẫu corpus cũ khi thêm Billboard, cần thêm đối chứng cùng compute tăng thêm. Lượt review này chưa bắt đầu run mới, architecture mới, đơn giản hóa label, promote teacher, student hoặc KD.

## Chẩn đoán E cố định và đối chiếu paper — 7/12/2026

Nguồn đúng là [Kim và Park, arXiv:2604.24386v1](https://arxiv.org/html/2604.24386v1). Table 2 ghi Tetrads **TE-DS 72,0%**, bản pretrain encoder pTE-DS **73,2%**, trung bình five-fold trên 471 bài pop. TE-DS không pretrain vốn đã tốt; không thể dùng riêng việc thiếu pretraining để giải thích khoảng cách lớn của project. E vẫn là Transformer encoder–decoder/SPLIT từ code tác giả. Vocabulary 289 có N/X đúng mô tả paper; template public pinned chỉ có 288 token nên cần binding X đã ghi rõ.

[Template tác giả](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/hparams.yaml) và [loader label](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py) là cơ sở implementation, chưa chứng minh công bố đủ mọi setting benchmark. B13 khác ở CQT 144 bin thành NNLS 24D, bỏ pitch/random-crop augmentation, dùng fixed updates/mốc LR thay epoch/plateau, và giữ pitch-set nghiêm ngặt thay rút gọn base quality. Grammar project cũng nghiêm hơn về time đầu, time tăng và cặp N/X. Paper với template public không khớp mọi trường, ví dụ cờ log-scaling. Load đúng class model chưa đồng nghĩa tái lập đầy đủ paper.

### Đã chạy gì, không train thêm

[Báo cáo diagnostic](../../reports/baselines/billboard-mixture/e-diagnostic/diagnosis.json), [plan mẫu cố định](../../reports/baselines/billboard-mixture/e-diagnostic/plan.json), [phân tích target policy](../../reports/baselines/billboard-mixture/e-diagnostic/target-policy.json) và [verification](../../reports/baselines/billboard-mixture/e-diagnostic/verification.json) lưu bằng chứng. [Lệnh diagnostic](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/diagnose_billboard_ted.py) dùng lại helper `ted_unknown` đã có test. Đủ 825 cache native và **5.101** feature view crop raw qua hash archive, identity reference/index, 24D finite/không âm, hop, frame-label lookup, dựng lại crop và miền zero-padding. Số này gồm cả train crop target-invalid, khác 4.675 view train-eligible/all-validation ở setup. Đây là contract check, chưa chứng nhận acoustic alignment thật của Billboard chỉ có feature.

Trước inference, lấy hai recording/crop ID đầu mỗi nhóm: target đầu X/N/chord × một/nhiều event × full/tail, riêng từng corpus/partition. Có **79 crop mỗi checkpoint, 158 lượt decode**: G train/validation 14/12, S 11/8, B 18/16. Mẫu chủ động phủ các nhóm lỗi, không phải ước lượng population theo tỷ trọng thật. Hai checkpoint giữ nguyên hash/state; không optimizer, train, fit normalization hoặc chọn lại checkpoint. Mọi chuỗi validation được chọn đều khớp output GPU đã lưu. Sáu test diagnostic có sẵn và ba focused check về chọn mẫu/lỗi X/tail đều qua. Probe causal-prefix/PAD đuôi qua: max sai lệch prefix 5,72e-6; PAD đuôi 2,86e-6, ngưỡng 1e-4. Các probe chưa thấy lộ token tương lai hoặc PAD đuôi làm đổi prediction trước đó.

### Target policy góp phần nhưng chưa giải thích hết

Trong target quantized encode được cho CE, thời lượng X là G **32,05% train / 36,18% validation**, S 9,89/8,56%, B 12,54/11,64%. Denominator này loại target-invalid nên không thay thế số raw duration toàn bộ. Trên toàn annotated duration GuitarSet validation, target unknown nghiêm ngặt chiếm **36,24%**; **91,77% của phần unknown đó** có base quality nằm trong 14 lớp nếu bỏ additions/omissions. Ví dụ `D:maj6(2,*5)/1`, `C:7(*5)/1`. Loader tác giả lấy base quality bằng `split(..., reduce_extended_chords=True)`; mapper project giữ thêm/bớt nốt nên có thể gán X và root đặc biệt dù root raw vẫn biết. Đây là khác task đã khai báo, chưa phải parser bug. Thống kê base-quality này chưa mô phỏng đầy đủ loader tác giả.

Một phép dựng lại không model: phát mapped label trên đúng interval gốc, chưa quantization. Tetrads reconstruction đạt G **63,76%**, S 91,50%, B 86,18%. Nó chỉ minh họa lệch mục tiêu train/evaluation, **không phải giới hạn lý thuyết architecture**, điểm tái lập paper hoặc recognition đã học. E thật còn thấp hơn nhiều; không thể giải thích hết bằng label nghiêm ngặt. Đổi mapper phải thành điều kiện thí nghiệm mới công khai, không phải âm thầm sửa nhãn.

### Lỗi có trước feedback tự hồi quy và vẫn còn với gold history

Đủ 100 crop GuitarSet validation encode được. Trong 70 crop target đầu là chord có root biết rõ, E control chọn root đặc biệt/X ngay đầu ở **42**, candidate ở **55**. Prefix lúc đó chỉ `[SOS, time=0]`; chưa có chord dự đoán trước để gây feedback lỗi. Mẫu validation cố định có 5/6 trường hợp known-first bị candidate chọn special root; teacher forcing và free-running khớp first-root. Đây là lỗi phân loại input/root ban đầu đã được định vị, chưa xác định nguyên nhân học cuối cùng.

Ngay khi cung cấp prefix đúng, các vị trí gold cần tiếp tục vẫn bị chọn EOS như sau. Gold-prefix là diagnostic, không phải inference thực tế hoặc confidence đã calibrate.

| Corpus / partition | Crop mẫu | EOS sớm control | EOS sớm candidate | Accuracy exact next-time candidate |
|---|---:|---:|---:|---:|
| GuitarSet train | 14 | 23/42 | 38/42 | 0,00% |
| GuitarSet validation | 12 | 16/28 | 21/28 | 3,57% |
| SWD train | 11 | 48/114 | 82/114 | 3,51% |
| SWD validation | 8 | 77/115 | 91/115 | 0,87% |
| Billboard train | 18 | 18/56 | 35/56 | 0,00% |
| Billboard validation | 16 | 23/51 | 35/51 | 1,96% |

Candidate GuitarSet train chọn EOS top-1 ở 38/42 vị trí cần tiếp tục, nhưng tổng probability của các time tiếp theo vẫn lớn hơn EOS ở 37/42; mean probability EOS sau mask chỉ 0,223. Xác suất rải trên nhiều time bin có thể làm một token EOS thắng argmax dù tổng stop mass chưa lớn. Đây là cơ chế lỗi của phân bố time/EOS đã học kết hợp greedy, chưa chứng minh greedy trong paper vốn sai. Time CE mẫu cao: 4,876 train/4,981 validation; token time=0 đầu vốn dễ. Accuracy quality nhận **gold root**, không thể xem là accuracy quality/chord khi tự sinh. Lỗi có cả trên train/gold history, nên riêng exposure bias hoặc domain shift validation chưa đủ giải thích.

Lỗi population còn xuất hiện ở input full: candidate phát một X event trên 27/42 crop GuitarSet full và 52/58 tail, so với control 6/42 và 37/58. Architecture tác giả không nhận source-padding attention mask; tail có thể là một yếu tố, nhưng lỗi full crop bác bỏ giải thích chỉ do tail. PAD decoder xử lý đúng không chứng minh audio padding vô hại với quá trình học.

### Quyết định và câu hỏi nguyên nhân còn lại

Các cơ chế này phù hợp [diagnostic E ở B3 trước đây](TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md), nay lặp lại sau đổi frontend và thêm Billboard; không phải bug implementation mới được tìm ra. Test/micro-fit qua chỉ chứng minh chạy được, chưa chứng minh học đủ full source. Chưa có bằng chứng thêm data, đổi tiêu chí chọn validation hoặc tăng LR chung sẽ sửa được; giữ các đối chứng âm trước đó.

Giữ nguyên weights/kết quả B13. Thiết kế tiếp theo nên là **đối chứng recipe E gần nguồn gốc hơn**, dựa preprocessing/augmentation tác giả, khai báo riêng điều kiện label policy nếu thử rút gọn. Trước tiên định nghĩa task đang tái lập, giữ raw-reference evaluation cũ bên cạnh diagnostic target-view mới. Tách thay đổi target, augmentation và budget để không gom thành một cải thiện architecture giả. Chưa xác nhận được biện pháp chữa hiệu quả; lượt này không chạy architecture mới/student hoặc benchmark paper. Muốn so trực tiếp cần tương thích audio, nhãn, split, train/inference, không chỉ tên model.


## Audit coverage B13 và thiết kế lượt tiếp theo — 8/12/2026

Tại mốc thiết kế, bước này **chỉ phân tích**; phần triển khai và hướng dẫn B19 được ghi bên dưới. Đính chính đề xuất vừa rồi: [B13 đã train cả GuitarSet + SWD + Billboard](BILLBOARD_MIXTURE_INSTRUCTION.md#verified-b13-gpu-result--7-december-2026), không cần làm lại admission như một hướng mới. B16–B18 quay về hai corpus để chẩn đoán target/decoder/thành phần; checkpoint B18 không phải model ba corpus.

### Dataset đầy đủ khác với số mẫu thực sự được xem

B13 đưa toàn bộ window/crop train hợp lệ vào nguồn lấy mẫu. 25/25/50 là tỉ lệ **lượt lấy mẫu**, không phải chỉ giữ 25%/25%/50% dataset. Trong mỗi corpus, sampler lấy đồng đều có hoàn lại. Split, vùng feature quan sát được và khả năng mã hóa target vẫn quyết định mẫu hợp lệ; coverage 100% pool không có nghĩa mọi audio/chord chi tiết đều được dùng.

[Report](../../reports/baselines/billboard-mixture/exposure-analysis.json) và [lệnh phân tích](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/analyze_billboard_exposure.py) kiểm hash ZIP với audit cũ, replay mọi lượt lấy source/index và đối chiếu toàn bộ hash/counter đã log. Tổng token E được tính lại từ target index trong ZIP. Kích thước pool F lấy từ setup đã audit; tổng frame supervision F là số log, chưa tái dựng nhãn train gốc. NPZ cache local khác hash bản GPU; không thay thế chúng như feature byte-identical. Không forward hoặc cập nhật model.

Số cuối lượt; trung bình là draws/pool, không đảm bảo từng mẫu được xem bằng nhau:

| Nhánh / teacher | Corpus | Pool hợp lệ | Mẫu khác nhau đã xem | Coverage | Lượt lấy mẫu | Trung bình/mẫu |
|---|---|---:|---:|---:|---:|---:|
| Hai corpus F | GuitarSet | 740 | 740 | 100% | 16.000 | 21,62 |
| Hai corpus F | SWD | 655 | 655 | 100% | 16.000 | 24,43 |
| Ba corpus F | GuitarSet | 740 | 740 | 100% | 8.000 | 10,81 |
| Ba corpus F | SWD | 655 | 655 | 100% | 8.000 | 12,21 |
| Ba corpus F | Billboard | 7.837 | 6.813 | 86,93% | 16.000 | 2,04 |
| Hai corpus E | GuitarSet | 394 | 394 | 100% | 28.800 | 73,10 |
| Hai corpus E | SWD | 260 | 260 | 100% | 28.800 | 110,77 |
| Ba corpus E | GuitarSet | 394 | 394 | 100% | 14.400 | 36,55 |
| Ba corpus E | SWD | 260 | 260 | 100% | 14.400 | 55,38 |
| Ba corpus E | Billboard | 2.870 | 2.870 | 100% | 28.800 | 10,03 |

Pool F là window 108 frame, pool E là crop event mã hóa được; không dùng chung mẫu số. E ba corpus có số lần xem tối thiểu G/S/B là 21/34/1, tối đa 55/81/23. Billboard đạt đủ coverage tại check 1.800; G/S tại check 400/200. E đối chứng đạt đủ G/S tại check 200/100. Đây là check đầu tiên ghi nhận đủ, không phải update chính xác vừa chạm đủ. F còn 1.024 window Billboard chưa thấy; chưa biết chúng có chứa các chord quyết định hay không.

Gộp pool rồi shuffle duyệt hết mỗi epoch là cách hợp lệ. Nhưng Billboard khi đó chiếm khoảng 84,89% mẫu F hoặc 81,44% mẫu E, thay vì 50%; ta thay đổi cả trọng số nguồn và thứ tự/lặp mẫu. Có thể cô lập việc tránh lặp bằng queue shuffle từng source với quota/budget cũ. Tuy nhiên E đã thấy đủ dữ liệu, nên đây chưa phải ưu tiên chữa E. Đã xem đủ không đồng nghĩa học đủ, dữ liệu đa dạng đủ hoặc nhận tốt từng chord.

### Learning curve nói gì?

Tại update 1.600/1.700/1.800, CE validation E hai corpus giảm 2,38527 → 2,37689 → 2,36931; E ba corpus giảm 2,47608 → 2,47275 → 2,46424. Cả hai chọn update cuối. Đây là dấu hiệu còn cải thiện theo CE, chưa chứng minh train lâu hơn sẽ tăng recognition. Loss train là trung bình các batch ngẫu nhiên trong 100 update trước đó, không phải đánh giá trên tập train cố định. Loss E ba corpus ở ba check là 2,4527 → 2,4356 → 2,4372, không giảm đơn điệu.

F hai corpus chọn update 1.600 với mean G/S Tetrads 39,69%, kết thúc 39,03%. F ba corpus chọn 2.000 nhưng 1.900 → 2.000 chỉ tăng 37,057% → 37,059%. Không nên tăng ngân sách chung cho hai teacher chỉ vì một curve còn giảm. CE khác recognition/boundary.

Giữ bằng chứng âm cũ: [SWD CQT LR 3e-5](TE_DS_SWD_FULL_LR.md#verified-full-corpus-result) làm Tetrads 19,51% → 17,20% dù CE giảm nhẹ. [B2 E budget gấp đôi](B2_MIXTURE_INSTRUCTION.md#verified-gpu-results) tăng GuitarSet 8,33% → 12,13% nhưng SWD 16,46% → 16,39%. Khác frontend/target/context nên không bác bỏ mọi thí nghiệm chroma sau này; nhưng không thể trình bày tăng LR/epoch như cách đã được chứng minh hiệu quả.

### Thiết kế ưu tiên: đối chứng cách tổng hợp loss theo corpus cho E

Dùng [recipe backoff B16](E_TARGET_POLICY_PLAN-VIE.md) và [kết quả B18](E_COMPONENT_PROBE_PLAN-VIE.md). Chỉ thử **một thay đổi: chuẩn hóa loss riêng từng source**, dựa implementation CE hiện có trong `src/acr/training/ted.py`; không phải architecture mới hay phương pháp đã được chứng minh chữa lỗi.

50/50 crop không tạo 50/50 token: E đối chứng B13 có 33,10% token G / 66,90% S; nhánh ba corpus là 15,22/30,57/54,21%. B16 backoff cũng có 649.722/1.168.644 token G/S, khoảng 35,73/64,27%, dù mỗi source đều 28.800 lượt crop. Với mean CE gộp, tỉ trọng token mỗi global batch ảnh hưởng trọng số nguồn; tỉ lệ tích lũy này không phải trọng số gradient chính xác toàn lượt. Đây là cơ chế đo được, chưa phải nguyên nhân đã chứng minh; giảm trọng số SWD có thể làm SWD tệ hơn.

| Điều kiện | Loss của một global batch |
|---|---|
| Đối chứng mới, recipe cũ | Tổng CE token hai source / tổng token không PAD |
| Candidate | 0,5 × mean CE token G + 0,5 × mean CE token S |

Cố định hai lượt: seed 20261119, toàn bộ khởi tạo giống nhau, cùng 392/260 crop train và 98/64 crop CE-development, recognition vẫn đủ 100/66 crop audio. Giữ NNLS24 crop-first original waveform B16, exact-first/backoff targets, TE-DS unknown289, Adam/LR milestones. Mỗi lượt 1.800 update, global/microbatch 32/4, sampler source 50/50 với cùng draws, monitor mỗi 100 update, không early stopping/resume. LR đầu 1e-5, giảm còn nửa ở B/2 và một phần tư ở 3B/4. Tổng ngân sách đề xuất là hai lượt 1.800 update, không mở rộng tự động. Không thêm corpus/augmentation/tokenizer/class balancing/decoder/EOS penalty/student. B16 cũ là mốc truy xuất, không thay lượt đối chứng mới.

Mẫu số từng source phải tính trên **toàn global batch**, dùng cố định khi cộng gradient qua microbatch và chỉ optimizer step một lần. PAD loại khỏi loss; N/X, time/root/quality và EOS giữ quy tắc cũ; SOS chỉ là input. Log ordinary token CE riêng, tránh coi loss mới thấp hơn là thắng do đổi thang đo. Test bắt buộc trước triển khai: gradient microbatch tương đương whole-batch, có sequence dài ngắn khác nhau và PAD.

Chọn checkpoint vẫn là earliest strict minimum **mean G/S ordinary validation token CE**, giống nhau hai nhánh; không chọn lại theo Tetrads/loss mới sau khi thấy kết quả. Báo selected/terminal Root/MajMin/Triads/Tetrads riêng từng corpus theo raw reference cũ, segmentation, X, EOS và quality precision/coverage/support. Chạy probe conditional B18 cố định sau train, giữ cảnh báo quality nhận gold root và shared strict prefix; probe không chọn checkpoint. Thêm CE native-policy trên tập train/validation cố định từng source để phân biệt fitting thật với loss batch ngẫu nhiên.

Tiêu chí screening tạm chốt trước triển khai: mean G/S Tetrads selected tăng ít nhất 1 điểm phần trăm và không corpus nào giảm (tolerance 1e-6 theo score). Giữ cả terminal và component tradeoff. Một seed/development tái dùng không chứng minh significance hay đủ chuẩn teacher. Nếu chỉ CE tăng, recognition một corpus giảm hoặc train conditional vẫn yếu, ghi rõ giới hạn; không tự tăng budget hay đổi sampler để cứu kết quả. Không tự mở seed sweep.

Giữ B13 làm mốc Billboard. Chỉ quay lại phép so sánh ba corpus khi đã xét cặp E này, với recipe/control mới được khai báo rõ. Coverage Billboard của F là câu hỏi sampler riêng, chưa ghép F vào thí nghiệm loss E. **Bước triển khai sau:** thêm tùy chọn loss cô lập + kiểm gradient, rồi notebook session mới cho hai lượt. Lượt review này chưa viết code train, notebook hay chạy model mới.


## B19 đã triển khai — 8/12/2026

Dùng [notebook B19](../../notebooks/baselines/b19_e_source_loss.ipynb) trong **session Kaggle Linux mới, bật Internet và GPU**. Không cần gắn ZIP B16 hay giữ session cũ. Import notebook mới; git pull không tự thay cell notebook cũ. [Config cố định](../../configs/baselines/e-source-loss.json) và [runner](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/experiments/baselines/source_loss.py) thực hiện đúng hai nhánh đã thiết kế ở trên.

Chạy lần lượt các cell. Notebook kích hoạt package cho kernel đang chạy, cài requirements audio/evaluation cũ, kiểm source tác giả đã pin, tải waveform GuitarSet/SWD và dựng NNLS tools. Dựng lại bank B16 theo cùng contract, gồm cả artifact CQT/augmented đi kèm bank lịch sử; **B19 chỉ train bằng chroma original**, không augmentation. Chuẩn bị feature có thể lâu nhưng chưa phải train. Có thể dùng lại phần chuẩn bị đã seal và khớp identity; source/runtime/cache đổi thì dừng, không tự ghi đè.

Có hai profile CPU và hai smoke hai-update riêng trước hai profile/lượt GPU đầy đủ. Full training gồm **một seed, 1.800 update/nhánh, tổng 3.600 update, không early stopping**. Profile/smoke là kiểm chạy, không phải kết quả accuracy. Hai model khởi tạo mới, global/microbatch 32/4, quota source 16/16. `training_loss` vẫn là ordinary pooled-token CE; candidate ghi thêm objective chuẩn hóa source trong `training_objective`. Hai nhánh chọn checkpoint theo cùng ordinary validation CE. Không resume optimizer; nếu train lỗi thì giữ output dang dở và dùng RUN_TAG mới. Stage hoàn tất chỉ dùng lại khi source/runtime/manifest/profile đều khớp.

Sau recognition selected/terminal, CPU tính CE trên train/validation cố định và diagnostic native gold-prefix root/quality/time/EOS, không chọn lại checkpoint. Tiếp đó [tool component B19](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/probe_source_loss.py) dùng lại nguyên `probe_event` B18 và manifest 486 event đã seal: tổng 972 lượt model–event, 316 crop feature cho hai model mới. Không chọn lại sample. Producer B18 cũ được giữ nguyên để audit lịch sử vẫn kiểm đúng hash source.

Timeline selected còn được tính precision/coverage theo duration từng quality. Precision là thời lượng đúng toàn chord theo Tetrads chia thời lượng prediction quality đó có thể chấm; dự đoán chord trên reference N vẫn tính sai. Coverage chia thời lượng chord đã phát và chấm được cho toàn reference duration đủ điều kiện Tetrads, **kể cả N**. Đây là coverage của hard label, không có ngưỡng confidence hay calibration. Báo riêng prediction trên reference không chấm được và thời lượng X/N. Metric raw-reference cũ vẫn giữ recognition/quality recall.

Tải đủ hai file trước khi end session:

- `b19-e-source-loss-seed20261119-results.zip`
- `b19-e-source-loss-seed20261119-results-checkpoints.zip`

Thêm cả hai vào `runs/imports/` để review. Results có history, hash draws/exposure, prediction selected/terminal, CE/conditional/precision cố định, `matched-components.json`, snapshot source/config/split/manifest chọn event/notebook và content-hash manifest. ZIP checkpoint chỉ giữ hai model full được chọn; bỏ weights smoke/terminal, raw audio và feature bank. Export từ chối thiếu probe, probe lệch checkpoint hoặc archive đã tồn tại. `screen_pass=False` là kết quả âm hợp lệ, không phải lỗi hay lý do tự tăng budget.

Tùy chọn loss nằm trong `acr.training.ted.token_loss`; mặc định đường gọi cũ vẫn pooled-token và giữ output cũ. Mỗi microbatch dùng mẫu số source đã tính cho **toàn global batch**, rồi cộng gradient. Adapter gắn source vào bản sao row, không sửa target cache. Dùng lại exporter target-policy với tên nhánh B19; mặc định strict/backoff cũ giữ nguyên. [Test](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tests/test_source_loss.py) kiểm gradient microbatch 1/2/3/4 so với whole-batch, gradient pooled cũ, sequence dài ngắn/PAD/N/X/EOS, source thiếu/weight sai, tagging, routing notebook, budget đổi, precision và manifest/tách weights của hai ZIP.

Tại mốc setup, kết quả GPU đầy đủ và toàn bộ 972 probe trên weights B19 mới còn đang chờ; kết quả đã nhận được audit bên dưới. Smoke local và fixture không chứng minh GPU Kaggle chạy y hệt, accuracy tốt hơn, tải output thành công hay đủ chuẩn teacher.


### Kiểm chứng B19 local

[Bằng chứng setup](../../reports/baselines/e-augmentation/source-loss-setup.json): 209 regression test qua; tám test source-loss cũng qua trong bản sao không có `runs/`, raw data hay cache. Hai profile CPU model thật và hai lượt hai-update qua kiểm khởi tạo/roster/draw/schedule khớp, đánh giá CE/precision/conditional cố định và tám probe component thật. Hash source hiện tại khớp các stage đó. Cache lịch sử lệch identity được giữ lại, smoke dùng bank riêng; lỗi kiểu interval trong precision được test mới bắt và sửa trước lần kiểm cuối. Hash LF producer B18 cũ không đổi. Chưa chạy cặp GPU đầy đủ, toàn bộ probe matched hoặc export/download Kaggle thật ở quy mô full.


## Kết quả GPU B19 đã kiểm chứng — 8/12/2026

Cả hai ZIP qua [audit B19](../../reports/baselines/e-augmentation/b19-result.json), dùng [verifier](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/verify_source_loss.py). Đã kiểm revision `a0d4101`, seed 20261119, snapshot source/config/notebook/test, inventory/CRC/hash export, tám stage smoke/full profile/train, raw-source/cache/reference, common eligibility backoff, quota/draw hash/token exposure, LR và chọn checkpoint theo ordinary CE. Hai checkpoint full khớp state đã ghi. **16 endpoint recognition** (smoke/full × hai nhánh × selected/terminal × hai corpus) được decode và tính lại độc lập từ token/LAB theo raw reference cũ, kể cả audio không đủ điều kiện CE. Không train/chọn lại weights trong lượt review.

Precision/coverage theo quality tính lại khớp. Đủ **972 lượt model–event**, **316 định danh feature crop**, mọi event khớp manifest/target hash/prefix/grammar, mọi bảng overall/strata/confusion/CE trung bình tính lại khớp. Có **124 quyết định first-root probe** nhất quán với prediction free-running đã lưu. Diagnostic native báo 98/64 kiểm first-root mỗi model, tổng 324, không mismatch; đây là kiểm đầy đủ do producer báo, không phải 324 forward local mới. 124 quyết định probe là tập con, không cộng thành bằng chứng độc lập.

[Replay CPU](../../reports/baselines/e-augmentation/b19-replay.json) tải hai checkpoint full và tái lập đúng bốn chuỗi GuitarSet (hai recording cố định/model), weights không đổi/không gradient. Hai crop SWD local có raw source/target/geometry khớp nhưng hash waveform sau preprocessing khác Kaggle, nên bị loại khỏi replay số học; nguyên nhân chi tiết của khác biệt chưa xác định ở lượt này. Điều đó không làm mất giá trị tính lại metric SWD từ prediction ZIP, nhưng không cho phép khẳng định input SWD local byte-identical hay đã replay toàn logits SWD. Hai địa chỉ feature GuitarSet replay không thuộc subset 316 crop matched, nên chưa có replay CE component local mới. Mẫu tương thích nhỏ này không phải đánh giá accuracy lại hay chứng minh toàn bộ forward giống nhau.

### Recognition và tiêu chí đã chốt

Điểm selected full (%), weighted theo duration trong từng corpus:

| Corpus | Điều kiện | Root | MajMin | Triads | Tetrads |
|---|---|---:|---:|---:|---:|
| GuitarSet | Pooled tokens | 29,84 | 34,27 | 21,98 | 15,95 |
| GuitarSet | Source mean | 31,79 | 37,43 | 24,01 | 18,77 |
| SWD | Pooled tokens | 32,21 | 25,40 | 22,81 | 18,24 |
| SWD | Source mean | 29,74 | 21,81 | 19,59 | 16,85 |

Tetrads **+2,82 điểm GuitarSet / −1,39 SWD**. Trung bình đều G/S **17,09% → 17,81% (+0,72 điểm)**; đây không phải gộp toàn duration hai corpus. Candidate trượt **cả hai** yêu cầu: mean chưa tăng đủ +1 điểm, và SWD giảm. `screen_pass=false` là kết quả âm đã audit, không phải lỗi notebook hay lý do tự train lâu hơn. Không đổi tiêu chí thành GuitarSet-only sau khi thấy kết quả để gọi B19 thành công.

Hai nhánh đều chọn update 1.800; state/score selected trùng terminal. Mean ordinary validation CE giảm 2,35144 → 2,24221, nhưng riêng GuitarSet 1,94838 → 1,68688 và SWD 2,75450 → 2,79754. Mean che mất SWD giảm; CE chung tốt hơn không chứng minh recognition chung tốt hơn. Curve CE còn giảm ở cap nhưng giữ ngân sách đã chốt và đối chứng LR/budget âm trước đây, không kéo dài lượt này.

Control pooled tái lập **đúng selected state B16 backoff** cùng điểm recognition. Đây là đối chứng mới cùng seed và một can thiệp objective, không phải seed độc lập xác nhận recipe cũ. Hai stage train full mất khoảng 26,13 phút tổng trên GPU Kaggle được báo, chưa gồm chuẩn bị feature/profile/diagnostic/export.

### Fitting và label conditional thay đổi thế nào?

Ordinary token CE trên tập native-policy cố định, train / development:

| Corpus | Pooled tokens | Source mean |
|---|---:|---:|
| GuitarSet | 1,57003 / 1,94838 | 1,27276 / 1,68688 |
| SWD | 2,14834 / 2,75450 | 2,29078 / 2,79754 |

Accuracy root và quality có gold root, cùng sample/prefix B18 (%):

| Corpus | Điều kiện | Root train / development | Quality train / development |
|---|---|---:|---:|
| GuitarSet | Pooled tokens | 72,73 / 63,64 | 64,39 / 56,06 |
| GuitarSet | Source mean | 81,06 / 71,97 | 67,42 / 59,85 |
| SWD | Pooled tokens | 46,85 / 29,73 | 62,16 / 43,24 |
| SWD | Source mean | 41,44 / 26,13 | 50,45 / 37,84 |

Hướng thay đổi xuất hiện trên cả train và development. Trong cặp một-seed được kiểm soát này, chuẩn hóa source giúp fitting/recognition GuitarSet nhưng đánh đổi fitting/recognition SWD. Chưa chứng minh đã sửa optimizer chung, đủ capacity, representation tốt hơn ở mọi domain, hay tìm ra nguyên nhân của mọi lỗi E. Hệ số source bằng nhau không đồng nghĩa norm gradient bằng nhau. Quality được cung cấp root đúng; joint conditional không phải accuracy chord hoàn chỉnh khi triển khai.

Premature EOS tại vị trí phải tiếp tục đổi **234/658 → 178/658** GuitarSet, **326/750 → 315/750** SWD. SWD có thể giảm nhẹ early EOS mà root/quality/recognition vẫn xấu hơn. Score undersegmentation hai corpus cải thiện, score oversegmentation giảm (score mir_eval cao hơn là tốt hơn). Giữ cả hai mặt, không xem ít dừng sớm là đủ.

### Precision, coverage và chord hiếm

Micro precision duration gộp correct/scored duration của các known-chord prediction; hard-label coverage chia scored known-chord duration cho toàn reference duration đủ điều kiện Tetrads, kể cả N. Không có ngưỡng confidence:

| Corpus | Điều kiện | Micro precision | Hard-label coverage |
|---|---|---:|---:|
| GuitarSet | Pooled tokens | 17,37% | 91,83% |
| GuitarSet | Source mean | 20,66% | 90,84% |
| SWD | Pooled tokens | 19,15% | 95,22% |
| SWD | Source mean | 17,46% | 96,54% |

SWD phát label nhiều hơn nhưng precision kém hơn. X GuitarSet tăng 149,36 → 167,44 giây; SWD giảm 79,33 → 58,63 giây. Cả hai không phát N trên các timeline validation này. Đây là thống kê hard label, chưa calibration hay tỉ lệ pseudo-label an toàn cho KD.

Recall Tetrads major/minor GuitarSet tăng 36,70→42,97% / 36,75→44,56%; dominant-7 vẫn 3,84%, precision dưới 1% cả hai. Min7/maj7/dim7 không được phát; hdim7 chỉ thêm 0,2 giây dự đoán sai. SWD dominant-7 recall giảm 10,16→8,87%; min7/hdim7/dim7 vẫn chưa nhận được. SWD maj7 không có reference duration đủ điều kiện ở split này, không báo thành recall 0. Cải thiện tổng thể GuitarSet chưa giải quyết chord hiếm.

### Quyết định và bước tiếp theo

Giữ **pooled_tokens làm reference chung hai corpus**. Giữ source_mean là **candidate riêng GuitarSet**, không tự thay E mọi corpus hoặc gọi là teacher đã đủ chuẩn. Không tự chạy seed repeat, tăng budget, sweep trọng số trung gian hay retrain F sau joint screen trượt. Billboard B13 vẫn là mốc multi-corpus đã chạy; B19 không thử mixture Billboard mới.

Bước tiếp theo nên tổng hợp bằng chứng teacher architecture/data/metric/đối chứng và khai báo corpus/điểm ứng dụng ưu tiên trước khi mở lượt train khác. Có thể xem hướng GuitarSet-specific cho ứng dụng luyện tập một cách công khai, nhưng đó là mục tiêu được xác lập mới, không phải đổi tiêu chí B19 hồi tố. Lượt import review không tạo notebook, train model, thêm data, đổi architecture/decoder hoặc student/KD. Tất cả vẫn là một seed trên development đã dùng nhiều lần, chưa significance hay vượt benchmark paper.

Audit lại bằng `python tools/verify_source_loss.py`; `--replay` cần bank smoke local đã seal và checkout tác giả đã pin. Hai lệnh từ chối output hoàn tất đã tồn tại. Giữ ZIP/checkpoint/report, không cần chạy B19 lại để lấy cùng kết quả.


## Audit reliability teacher B13 — hoàn tất 8/12/2026

Đã làm xong tác vụ chỉ đọc trong [report hiện tại](teacher-review/TEACHER_F_E_REPORT-VIE.md). [Protocol](../../configs/baselines/billboard-teacher-audit.json), [summary](../../reports/baselines/billboard-mixture/teacher-audit/summary.json), [kiểm chứng độc lập](../../reports/baselines/billboard-mixture/teacher-audit/verification.json). Không đổi weights/decoder/dataset/normalization/rule chọn checkpoint hay notebook train.

Giữ đúng hai cặp đã chọn: control F update 1.600 / E 1.800; +Billboard F 2.000 / E 1.800. Dùng toàn bộ 110 representative Billboard development, 23.919,27 giây. Hash hai ZIP, selected state, member export, cohort và reference khớp audit/evidence cũ. Đây là development đã được xem, không phải untouched evaluation.

### Cách chấm và kiểm chứng

Interval quyết định lấy union boundary prediction F/E; boundary thật chỉ chia duration lúc chấm, không chọn agreement. Tái sử dụng decomposition Gate/Root/Triad/Extension/complete và mask B3: X/X không nhận; N không có Root/Triad/Extension chord; OOV giữ Root/gate đã biết nhưng mask component không hỗ trợ. Precision tính dự đoán component chord trên N thật là lỗi. Coverage trên component hợp lệ khác coverage toàn audio; báo riêng duration không chấm được. Không suy confidence mềm từ hard label.

Bốn policy: F-only, E-only, agreement cả chord, agreement component. Hai policy agreement có complete acceptance giống nhau. Rare = quality có duration train Billboard dương và dưới 1% tổng supported-chord duration; support 0 là unseen. Đây là mô tả khác định nghĩa rare event P1 cũ. Quality thật chỉ dùng chia bảng báo cáo, không làm selector lúc inference.

15 kiểm tra liên quan pass. Bộ kiểm chứng tính giao từng reference interval độc lập tái lập **840 dòng metric, 210 dòng complementarity và 45.114 khoảng quyết định của 220 cặp arm/recording**. Cardinality boundary được chấm độc lập bằng `mir_eval.util.match_events`. Correct/eligible/excluded duration và Root/MajMin/Triads/Tetrads trên raw reference khớp cả bốn export gốc. Kiểm cả identity source/input/output và mask/boundary chỉ từ prediction. Chưa forward replay model hoặc calibrate probability.

### Recognition và timing

| Arm | Teacher | Raw Tetrads | Boundary P / R / F1 at ±0.2 s |
|---|---|---:|---:|
| control | F | 42.34% | 29.42% / 53.70% / 38.02% |
| control | E | 17.94% | 18.63% / 6.33% / 9.45% |
| billboard | F | 49.80% | 34.32% / 59.77% / 43.60% |
| billboard | E | 25.13% | 20.21% / 2.63% / 4.66% |

Boundary nội bộ không gồm hai đầu recording, gộp hold cùng label, gồm transition raw N/X/OOV, không xét identity chord. Match một-một tối đa số cặp trong tolerance; tổng sai lệch không phải nghiệm minimum-distance. Summary có đủ ±0,1/0,2/0,5 giây. Timestamp Billboard có phần nội suy nên đây là precision tương đối với reference, chưa xác nhận mọi acoustic boundary.

E +Billboard chỉ có **1.450** boundary prediction so với **11.122** reference. Điểm oversegmentation 94,67% cao đi cùng undersegmentation chỉ 24,52%: E bỏ qua nhiều chuyển chord. Recognition tăng không biến E thành timing teacher tốt. F có 19.370 boundary, vẫn phân mảnh quá nhiều.

### Tradeoff partial supervision của cặp +Billboard

P = precision trên thời gian được nhận và chấm được, kể lỗi trên N; C = coverage component hợp lệ. Triad là loại triad độc lập root, Extension là category; complete là mapping root/quality hỗ trợ, không xét bass. Không coi các giá trị này là raw Tetrads.

| Component | F-only P / C | Whole agreement P / C | Component agreement P / C |
|---|---:|---:|---:|
| root | 71.51% / 97.59% | 74.73% / 40.68% | 75.04% / 43.53% |
| triad | 80.41% / 98.28% | 85.93% / 42.68% | 84.90% / 75.76% |
| extension | 75.84% / 98.28% | 80.62% / 42.68% | 77.40% / 87.75% |
| complete | 55.37% / 99.93% | 61.67% / 41.42% | 61.67% / 41.42% |
Triad agreement component tăng **33,08 điểm coverage** so với agreement cả chord, mất **1,02 điểm precision**. So F-only, precision tăng 4,49 điểm nhưng bỏ khoảng một phần tư eligible duration. Root tăng 3,53 điểm precision so F-only, coverage giảm nhiều. Đây mới là ứng viên lọc supervision, chưa phải student tốt hơn hay target đã calibrate. Complete acceptance không tăng; precision 61,67% chưa thể gọi nhãn đúng đã kiểm chứng.

Policy component còn nhận 3,23 giây Root / 1.472,83 giây Triad / 1.901,38 giây Extension thiếu truth tương ứng; complete agreement nhận 703,84 giây không chấm được. Không suy precision đo được sang vùng ấy. [Bảng mọi policy/scope](../../reports/baselines/billboard-mixture/teacher-audit/metrics.csv).

### Complementarity, default và chord hiếm

Phần eligible duration chỉ E đúng/F sai: Root **3,83%**, Triad **4,82%**, Extension **1,15%**, complete hỗ trợ **2,79%** (complete gồm N). Control lần lượt 4,89/6,39/5,37/4,14%. Thêm Billboard tăng accuracy từng model nhưng giảm phần đúng riêng của E. Oracle dùng ground truth để tìm được các khoảng này; agreement không lấy được correction từ E khi hai bên bất đồng. Oracle union không triển khai được và không phải trần điểm student. [Bảng bốn trường hợp](../../reports/baselines/billboard-mixture/teacher-audit/complementarity.csv).

**93,05% giá trị Triad được nhận là major; 99,9878% Extension là none.** Trên đúng subset component agreement nhận, đoán hằng major-triad có precision 80,31% so actual 84,90%; đoán hằng none-extension 77,41% so actual 77,40%. Tính comparator bằng tổng `selected_eligible_seconds` ở quality có component bằng default đã cố định, chia ALL `scored_selected_seconds`; reference chỉ chấm comparator, không chọn label/mask. Triad có lợi thế nhỏ so default trong bảng mô tả; Extension chưa chứng minh hơn luôn đoán none. [Giá trị được nhận](../../reports/baselines/billboard-mixture/teacher-audit/agreement_values.csv).

Rare theo rule này: dim/aug/sus2/sus4/min6/minmaj7/hdim7/dim7. Complete agreement rare có **0 giây đúng**, dù coverage 38,94%. Triad agreement rare precision chỉ **0,0864%**, coverage 74,82%; Extension rare precision 92,64% chủ yếu là category none, không phải nhận đúng chord hiếm. Dominant-7 complete recall F/E +Billboard chỉ 2,84%/0,70%; cả hai min7/maj7 recall 0. N recall F 53,57%, E 0 (E không phát N). [Quality precision/recall](../../reports/baselines/billboard-mixture/teacher-audit/quality_metrics.csv), [support train/development](../../reports/baselines/billboard-mixture/teacher-audit/quality_support.csv), [từng recording](../../reports/baselines/billboard-mixture/teacher-audit/recordings.csv).

### Quyết định và tác vụ giới hạn kế tiếp

Giữ F frozen làm reference nghiên cứu, E là **ứng viên filter Root/Triad chưa đủ chuẩn**, chưa chốt teacher tổng quát/chord hiếm/timing. Tradeoff partial-label cho cơ sở thử student supervised nhỏ, chưa xác nhận hard label đủ tin cậy để mở rộng unlabeled lớn. Không quảng bá lợi ích Extension hoặc timing của cặp này. Không tự mở thêm architecture/data search E hay ghép variant EOS/loss khác recipe vào bảng.

Việc tiếp theo là khóa protocol pilot KD Root/Triad train-only: supervised-only, F-only, E-only, ordinary F/E và selective F/E với cùng student/data/update/định nghĩa loss. Nếu đối chiếu F-confidence, phải nêu frozen logits và budget calibration/selection riêng; audit này chưa cung cấp threshold confidence. Can thiệp teacher chỉ là tùy chọn nếu nhắm đúng cơ chế đã đo và có control giới hạn. Lượt này chưa sinh target student, train student hay notebook mới. Giữ rõ development đã tiếp xúc và nhu cầu audio mixed-song mới để xác nhận ứng dụng.

### Chạy lại

Từ root repo, dùng path mới để không ghi đè report:

```powershell
.venv/Scripts/python.exe tools/analyze_billboard_teachers.py --output runs/b13-teacher-audit/recheck --decisions runs/b13-teacher-audit/recheck-decisions.csv
.venv/Scripts/python.exe tools/verify_billboard_teachers.py --folder runs/b13-teacher-audit/recheck
```

Decision chi tiết trong ignored `runs/`; bảng/provenance trong `reports/`; tài liệu đọc trong `docs/`. Không cần session Kaggle.


## B20 kế tiếp — một can thiệp E có giới hạn, 8/12/2026

Theo yêu cầu mới, [B20](E_ENCODER_WARMUP-VIE.md) chạy trước student. Giữ data NNLS24 whole-record ba corpus B13, hai E mới: prefix 400 updates CE chuỗi so với CE frame chỉ encoder, rồi cùng 1.800 updates chuỗi. Cả hai chọn bằng Billboard dev CE; đối chứng chính là sequence-prefix mới, B13 cũ chỉ là tham khảo. Đây là warmup frame tham khảo code công khai, không tái lập MSE của paper. F cố định. Trượt screen recognition/transfer/boundary đã khóa thì dừng nhánh E và quay về student; đạt cần xác nhận seed. Chưa có kết quả GPU đầy đủ. Audit và kết quả âm trước đó giữ nguyên.


## B20 đã kiểm chứng hoàn tất — 9/12/2026

[B20 đã trả kết quả](E_ENCODER_WARMUP-VIE.md#kết-quả-gpu-đã-kiểm-chứng--09122026), trượt screen cũ: Billboard/SWD Tetrads +1,13/+1,33 điểm, GuitarSet −1,08; Billboard boundary F1 8,00% → 4,41%. Selected của hai bên trùng terminal ở update 1.800. Audit archive/weight/source/crop/selection và chấm lại độc lập token/timeline đều qua. Giữ kết quả âm và cặp B13 frozen; không nâng B20 thành teacher chính hay mở thêm seed warmup. Tiếp theo là protocol student với năm control supervised/F/E/ordinary-FE/selective-FE.
