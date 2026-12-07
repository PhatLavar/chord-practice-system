# B6: đối chứng waveform augmentation cho E

[English](E_AUGMENTATION_INSTRUCTION.md) · [Notebook b14](../../notebooks/baselines/b14_e_waveform_augmentation.ipynb) · [Plan](../../configs/baselines/ted-augmentation.json)

## Mục tiêu và phạm vi

Kiểm tra một gói pitch/random-crop augmentation có cải thiện TE-DS không, và lợi ích có giữ được khi đổi CQT sang chroma không. Đây là bước sau [diagnostic E ở B5](BILLBOARD_MIXTURE_INSTRUCTION-VIE.md#chẩn-đoán-e-cố-định-và-đối-chiếu-paper--7122026). Kết quả GPU đã được kiểm chứng bên dưới; chưa chọn gói augmentation này làm cải tiến chung cho E.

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

Bằng chứng local được tách khỏi kết quả GPU bên dưới. SECD/isolated guitar vẫn ở [kế hoạch F phụ trợ](F_AUXILIARY_DATA_PLAN-VIE.md).

## Kiểm chứng local trước lượt GPU

[Setup verification](../../reports/baselines/e-augmentation/setup-verification.json) ghi **194 regression tests qua**, gồm mười test mới về recipe/identity/miền smoke/cache/export. Snapshot chỉ có tracked files cộng patch, chưa có runs/raw/cache bị ignore, qua mười test recipe và ba test cấu trúc. Audio thật tạo hai smoke cache đầy đủ: tám recording, mười hai waveform view ghép cặp và 24 array CQT/NNLS finite. Bốn CPU profile/model hai update chạy đủ topology; khởi tạo/backbone ghép cặp, validation gốc, stream lấy slot, source exposure, reload selected và diagnostic phase cố định đều qua. Accuracy smoke không phải kết quả hiệu năng.

[Plan toàn nguồn/transform](../../reports/baselines/e-augmentation/full-source-plan.json) kiểm tra 300/48 recording, 394/260 slot train nhận được và 100/66 crop validation raw (100/64 có CE). Đủ 654 slot augment có geometry waveform/target hợp lệ; plan này không cần fallback. Sau bước chuẩn bị local, full feature cache và train GPU đã chạy trên Kaggle; proof local trước đó không xác nhận accuracy full hoặc VRAM GPU.

## Kết quả b14 đã kiểm chứng — 7/12/2026

Bước sau: đã hoàn tất [audit nhãn chỉ đọc và thiết kế đối chứng](E_TARGET_POLICY_PLAN-VIE.md). Target production giữ nguyên; thiết kế xét cả explicit degrees của SWD và crop mới lỗi geometry trước lượt GPU sau này.

Hai ZIP chạy revision `17605f0ba1b7c5e492f8f3bd6e42a26a37a4e1cf`. [Artifact audit](../../reports/baselines/e-augmentation/result-verification.json) qua kiểm tra path/CRC/manifest/source/config, dựng lại toàn bộ target control/augment và lịch lấy mẫu, xác nhận bốn selected checkpoint. Chấm lại độc lập đủ **32 đầu ra smoke/full × selected/terminal × corpus**, gồm đoạn X, mẫu số raw reference và segmentation. ZIP chủ động không chứa feature array nên hash metadata không chứng minh đã dựng lại số học mọi array.

Cả bốn lượt đủ 1.800 updates; token CE thấp nhất đầu tiên đều ở update 1.800, nên selected và terminal cùng state/kết quả. Đây là chạm ngân sách, không phải early stopping hoặc bằng chứng đã hội tụ. Mỗi lượt train mất 736,98–745,50 giây, tổng 49,37 phút; peak CUDA allocated memory 668.742.656–671.669.760 byte. Prep/profile/diagnostic cần thêm thời gian.

Tetrads theo thời lượng raw reference, đơn vị %; delta là augmented trừ control mới tương ứng, đơn vị điểm phần trăm:

| Input | Corpus | Control | Augmented | Delta |
|---|---|---:|---:|---:|
| CQT | GuitarSet | 8,629 | 8,094 | −0,535 |
| CQT | SWD | 16,925 | 16,942 | +0,016 |
| Chroma | GuitarSet | 11,826 | 8,338 | −3,488 |
| Chroma | SWD | 20,594 | 23,474 | +2,881 |

Delta trung bình đều hai corpus là −0,260 điểm với CQT và −0,304 với chroma; không gộp số giây hai corpus. Token CE trung bình đều nguồn xấu hơn: CQT 2,3963→2,5732; chroma 2,3749→2,5679. Trong seed này chroma cao hơn CQT ở cả hai corpus và cả hai bank, nhưng không thể thay đối chứng bằng lượt whole-record cũ hoặc kết luận chroma luôn tốt hơn.

### E vẫn còn vấn đề gì?

Target development encode được giữ nguyên ở cả bốn lượt. EOS sớm bên dưới được đo với **gold prefix**, trên cùng 502/750 vị trí GuitarSet/SWD mà target còn event tiếp theo. Nghĩa là model chọn kết thúc chuỗi dù theo reference cần tiếp tục; đây không phải số crop tự sinh bị lỗi.

| Điều kiện | EOS GuitarSet | EOS SWD | Thời lượng X GuitarSet | Thời lượng X SWD |
|---|---:|---:|---:|---:|
| CQT control | 292/502 | 332/750 | 72,52% | 2,84% |
| CQT augmented | 372/502 | 375/750 | 69,27% | 1,23% |
| Chroma control | 227/502 | 338/750 | 49,72% | 8,17% |
| Chroma augmented | 300/502 | 437/750 | 56,11% | 3,55% |

Augmentation tăng EOS sớm ở cả hai corpus và hai representation. Với chroma, crop GuitarSet chỉ sinh một X tăng 38/100→51/100; recall minor hoàn chỉnh giảm 26,37%→2,84%. SWD nhận major/minor tốt hơn nhưng recall dominant-7 giảm 10,55%→6,26%. Các quality phức tạp có support như min7/dim7/hdim7 vẫn chưa có thời lượng chord hoàn chỉnh đúng. SWD tăng Tetrads là lợi ích cục bộ có đánh đổi, chưa giải quyết continuation/chord hiếm. Weights diagnostic giữ nguyên; audit kiểm tra liên kết và số đếm, chưa replay số học toàn bộ probability gold-prefix.

### Exposure, replay và quyết định

Mỗi nguồn cung cấp đúng 28.800 example mỗi điều kiện, cùng lịch slot logic và khởi tạo ghép cặp. Recrop đổi số supervised token thực tế: GuitarSet 578.175→603.576, SWD 1.168.644→1.188.627. Có 654 slot augment, không fallback; 232/207 view GuitarSet/SWD có pitch khác zero. Đây là so sánh cả gói đã định, chưa tách pitch hoặc cân bằng token exposure.

[Replay CPU với selected checkpoint](../../reports/baselines/e-augmentation/selected-sample-replay.json) dựng lại recording validation đầu theo thứ tự ID mỗi corpus, cùng một waveform train pitch khác zero mỗi corpus. **24/24 chuỗi validation** (sáu crop mỗi checkpoint) khớp hoàn toàn token/stop flag xuất từ GPU. Hash waveform validation GuitarSet khớp; năm waveform SWD và hai waveform train pitch-shift có byte hash khác giữa runtime. Archive nguồn đúng hash, nhưng chưa xác nhận resample/pitch giống từng byte. Replay mẫu không thay cho forward toàn corpus hoặc kiểm chứng toàn bộ probability.

Giữ **chroma control mới** làm tham chiếu B6 của E, lưu đủ bốn điều kiện và lợi ích augmented riêng trên SWD. Chưa promote augmentation chung hoặc chạy tiếp seed/data sweep nguyên cấu hình. Một seed, development đã dùng nhiều lần, range pitch hẹp, backend librosa và một view cố định giới hạn kết luận: chưa bác bỏ augmentation online, toàn recipe tác giả hoặc pitch/crop riêng. Hướng đối chứng giới hạn tiếp theo nên khai báo rõ target/base-quality policy gần paper, vẫn chấm detailed raw reference. Đây mới là đề xuất, chưa sửa nhãn hoặc chạy mới. Data phụ trợ F và student/KD vẫn để sau.

Chạy lại audit và replay mẫu từ root, giữ ZIP gốc trong `runs/imports/`:

```console
python tools/verify_teacher_recipes.py
python tools/verify_teacher_recipes.py --phase replay
```

Replay cần source E/tool NNLS pinned và archive audio gốc. Trên Windows, WSL phải đọc được file audio tạm. Output/work replay đã hoàn tất được bảo vệ khỏi ghi đè; giữ lại trước lượt kiểm tra mới. Audit dùng assertion, không chạy Python với `-O`.
