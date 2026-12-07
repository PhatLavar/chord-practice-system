# B6: đối chứng waveform augmentation cho E

[English](E_AUGMENTATION_INSTRUCTION.md) · [Notebook b14](../../notebooks/baselines/b14_e_waveform_augmentation.ipynb) · [Plan](../../configs/baselines/ted-augmentation.json)

## Mục tiêu và phạm vi

Kiểm tra một gói pitch/random-crop augmentation có cải thiện TE-DS không, và lợi ích có giữ được khi đổi CQT sang chroma không. Đây là bước sau [diagnostic E ở B5](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#chẩn-đoán-e-cố-định-và-đối-chiếu-paper--7122026). Chưa có kết quả train GPU đầy đủ.

| Điều kiện | Input E | View train |
|---|---|---|
| `cqt_control` | 257 × 144 log-CQT | Crop gốc encode được |
| `cqt_augmented` | 257 × 144 log-CQT | Waveform augment cố định |
| `chroma_control` | 257 × 24 NNLS raw | Crop gốc encode được |
| `chroma_augmented` | 257 × 24 NNLS raw | Cùng waveform augment với CQT |

Chỉ dùng GuitarSet/SWD có audio: GuitarSet player 00–03 train, 05 development, không đọc player 04; SWD giữ 38 train/10 development theo composition. Không thêm Billboard, SECD, isolated guitar, nhãn hidden/test, seed mới, pretraining hoặc student. Giữ raw reference chi tiết, N/X riêng và mapper pitch-set nghiêm ngặt. Chưa gọi đây là tái lập đầy đủ paper/pTE-DS.

Bốn job khởi tạo mới, seed **20261119**, mỗi job **1.800 updates, global batch 32/microbatch 4**, Adam/mốc LR cũ, source example G/S 50/50, không early stopping. Tổng 7.200 update full, bốn GPU profile riêng; trước đó có bốn CPU profile và bốn smoke hai update. Cùng representation thì control/augmentation có toàn bộ weights ban đầu giống nhau; giữa hai representation giữ giống backbone/decoder cùng shape bằng initializer frontend đã có.

## Augmentation cụ thể

Theo hướng pitch/random-crop của [paper](https://arxiv.org/html/2604.24386v1), lượt này dùng librosa đã có thay backend SoX của tác giả; cùng ý tưởng chưa đồng nghĩa cùng transform recipe. Đây là phép screen giới hạn, tạo **một view augment cố định mỗi slot train**, không lấy augmentation mới ở từng epoch/update:

1. Tạo crop gốc không chồng lấp tối đa 25,6 giây và target unknown-289 theo luật cũ. Train slot gốc không encode được vẫn loại khỏi train; mọi validation crop vẫn được chấm recognition.
2. RNG riêng từ seed/corpus/recording/crop chọn pitch **−2, 0, +2 semitone**, chọn lại start trên lưới 0,1 giây trong cùng recording. Giữ duration gốc của slot; tail ngắn vẫn ngắn, không tăng số slot/source duration.
3. Dựng target theo vị trí crop mới, cùng mapper/grid. Thử tối đa 16 start nếu target không hợp lệ hoặc quá 512 token. Nếu hết lượt, fallback rõ ràng về start gốc với pitch đã chọn. Ghi attempts/fallback; không sửa time bị collapse, đơn giản hóa chord hoặc đổi X thành N.
4. Crop waveform mono thật, resample 44,1 kHz, pitch-shift waveform bằng librosa theo cách giữ thời gian; đổi root token modulo 12. Pitch riêng không đổi quality, N/X hoặc onset. Không dùng dịch bin CQT hoặc xoay vòng chroma thay waveform.
5. Pad cùng waveform đó đến 25,6 giây, trích CQT bằng code tác giả và NNLS bằng plugin rollon 1 đã kiểm chứng. Hai feature dùng chung waveform hash. Input E có 257 vị trí cách 0,1 giây; vị trí tại/sau duration gốc được gán zero ở cả hai representation.

Hai bank có cùng **slot logic** và stream lấy slot/source, chưa có cùng số token hoặc phân bố nhãn: random crop có thể đổi mật độ event/X. Export giữ shift, start, fallback, support target và lượng token thật. Pitch=0 là draw hợp lệ, crop vẫn có thể đổi. Một view cố định/range giới hạn chưa chứng minh hiệu quả augmentation online/range đầy đủ của paper, hoặc tác động riêng pitch so với crop.

Cả hai representation dùng **crop waveform trước rồi trích feature**, cùng chính sách endpoint/padding. Nó khác NNLS whole-record/global tuning ở B13 và xử lý tail CQT lịch sử; vì vậy chạy mới đủ bốn điều kiện, không thay bằng điểm/weights b11/b12/b13. Input layer khác số chiều/parameter, nên đây là so sánh frontend thực dụng, chưa phải ablation thuần về mất thông tin.

## Cache và chạy lại

Cache mới: `data/processed/e-augmentation/{smoke,full}/{guitarset,swd}/`. Mỗi recording có một NPZ gồm cả hai representation và metadata view/target/waveform hash. Index, reference gốc, audio hash và metadata ở JSON riêng. Kiểm tra raw archive hash, split/source hash chuẩn hóa LF, source E pinned, tool NNLS và version thư viện.

Mỗi recording hoàn tất được thay `.part` atomically và seal hash. Prep bị ngắt có thể dùng lại bản seal cùng identity; bản chưa seal phải trích lại. File lạ, recipe/runtime/source khác, hash hỏng hoặc geometry khác đều dừng. Đây chỉ là khôi phục preprocessing, không phải resume optimizer. Không đổi code/dependency giữa phiên.

Train không có optimizer resume: giữ stage dở/lỗi để xem xét rồi chọn `RUN_TAG` mới. Stage đã xong chỉ reuse nếu identity/artifact/profile khớp. Mỗi train mới phải có profile tương ứng và cùng khởi tạo.

## Chọn checkpoint và diagnostic

Mỗi 100 updates chọn lần đạt token CE validation trung bình đều hai corpus thấp nhất đầu tiên, chỉ trên target gốc encode được. Không dùng diagnostic hoặc recognition để chọn lại. Selected/terminal đều chấm raw-reference Root/MajMin/Triads/Tetrads trên đủ validation audio, reference quyết định eligibility.

Sau mỗi điều kiện, load selected weights trên CPU, chạy helper gold-prefix đã có trên validation target hợp lệ. Lưu CE/accuracy theo phase, first-root, EOS sớm và continuation probability cùng số crop phát một X event/thời lượng X trên toàn validation. Hash weights trước/sau phải không đổi. Gold-prefix không phải recognition tự sinh hoặc confidence đã calibrate. Crop target-invalid vẫn có trong recognition, chỉ không vào CE/probe.

Đánh giá augmentation trong từng representation và từng corpus. Tetrads tăng nhưng X/root/EOS/segmentation xấu đi chưa đủ promote E. Một seed trên development dùng nhiều lần chỉ là screen. Chỉ khi có tín hiệu phù hợp mới tính xác nhận seed; kết quả âm phải được giữ trước sweep tiếp. Không hứa augmentation sẽ chữa được E.

## Chạy b14 trên Kaggle

1. Import notebook mới, bật Internet + GPU, chạy đúng thứ tự. Cell đầu pull main, cài/activate `acr` trong kernel và chạy tests. Test cần source E ngoài có thể skip ở phiên mới; actual-model smoke sau đó dùng source pinned thật.
2. Cài compiler/SDK, bootstrap NNLS pinned, tạo transform rollon 1 riêng, clone/verify E và tải archive GuitarSet/SWD đúng hash. Chỉ cần audio của hai nguồn đã có.
3. Prep smoke từ crop đầu của hai bản train/hai validation mỗi corpus; chạy bốn profile/smoke CPU và diagnostic selected. Cap decode tám token chỉ kiểm tra pipeline.
4. Prep đủ 300 GuitarSet + 48 SWD, rồi bốn GPU profile/train riêng. Waveform/NNLS/CQT cần thêm CPU preprocessing; có progress mỗi recording và recovery bằng seal. Chưa hứa chính xác thời gian/VRAM trước kết quả GPU.
5. Tải **cả hai** `b6-e-augmentation-seed20261119-results.zip` và `b6-e-augmentation-seed20261119-results-checkpoints.zip` vào `runs/imports/`, giữ Kaggle output/version đến khi review.

ZIP results có timeline selected/terminal, history, diagnostic phase/EOS, exposure, reference gốc, transform/index và snapshot source/config. ZIP checkpoint có bốn selected weights full. Không xuất raw audio, feature arrays, source/binary ngoài hoặc terminal/smoke weights.

Bằng chứng local được tách khỏi GPU còn chờ. SECD/isolated guitar vẫn ở [kế hoạch F phụ trợ](F_AUXILIARY_DATA_PLAN-VIE.md).

## Kiểm chứng local trước lượt GPU

[Setup verification](../../reports/baselines/e-augmentation/setup-verification.json) ghi **194 regression tests qua**, gồm mười test mới về recipe/identity/miền smoke/cache/export. Snapshot chỉ có tracked files cộng patch, chưa có runs/raw/cache bị ignore, qua mười test recipe và ba test cấu trúc. Audio thật tạo hai smoke cache đầy đủ: tám recording, mười hai waveform view ghép cặp và 24 array CQT/NNLS finite. Bốn CPU profile/model hai update chạy đủ topology; khởi tạo/backbone ghép cặp, validation gốc, stream lấy slot, source exposure, reload selected và diagnostic phase cố định đều qua. Accuracy smoke không phải kết quả hiệu năng.

[Plan toàn nguồn/transform](../../reports/baselines/e-augmentation/full-source-plan.json) kiểm tra 300/48 recording, 394/260 slot train nhận được và 100/66 crop validation raw (100/64 có CE). Đủ 654 slot augment có geometry waveform/target hợp lệ; plan này không cần fallback. **Full feature cache ghép cặp sẽ trích trên Kaggle**, cùng full GPU train/export. Chưa có accuracy full local hoặc số đo VRAM GPU đầy đủ.
