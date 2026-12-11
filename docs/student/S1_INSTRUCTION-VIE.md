# S1 — Student học annotation thật, teacher F theo frame và E theo event

**Trạng thái 09/12/2026: đã audit output S1 full; execution hoàn tất, FE trượt screen cải thiện đã khóa. Xem mục kết quả trả về bên dưới; chưa mở lượt train mới.**

[English](S1_INSTRUCTION.md). Khóa plan trước code ngày09/12/2026; base commit `8c00725f4e713032ef07eb07f8442e9417672368`.

## Mục tiêu và giả định

Đóng góp chính: student nhỏ hơn học từ F BTC theo frame, E TE-DS theo event và **annotation thật**. Giữ teacher frozen, không nghiên cứu baseline mới. Selector trước trượt cost gate, nên lượt này là ordinary transfer, không agreement/confidence filtering.

Skill: `aris:experiment-plan` để khóa claim/đối chứng/điều kiện dừng, `lean-build` để reuse và giới hạn code. Plan/ledger/tracker song ngữ theo cấu trúc project, Git và run manifest giữ version. Code chạy được không phải bằng chứng phương pháp cải thiện; không claim review model độc lập hay novelty.

Các lựa chọn được khóa trước implementation (ledger A1–A12 ở bản Anh): cặp B13 +Billboard nguyên trạng; student BTC4blocks, width/key/value/filter64,4heads,24 đầu vào,108frames,170chords; bốn arm cùng annotation CE; auxiliary Root/Triad hard targets, hệ số0,1; dùng mọi window train từ feature, kể cả window annotation unknown; weights theo thời lượng thật, padding0. F/student giữ scalar G/S train của F frozen, E dùng NNLS raw/LayerNorm. Seed20261119,2000updates/arm, G/S/B25/25/50, không early stopping/augmentation. Target teacher được tạo mới **chỉ train**, E tự sinh từ SOS với cap512, không gold prefix/boundary/eligibility. Notebook nhận ZIP hoặc folder Kaggle tự giải nén nhưng phải khớp pin. Selection best Billboard Tetrads sớm nhất strict, mỗi100updates; không independent test.

Hệ số auxiliary tối đa khớp, nhưng lượng nhãn teacher thật sự có thể khác vì E abstain nhiều. Nếu có gain vẫn cần control coverage/trọng số trước khi quy mọi gain cho thông tin E. Không dùng annotation để sửa/chọn bỏ target teacher sai.

## Loss và đối chứng

| Arm | Loss | Mục đích |
|---|---|---|
| `human` | `L_human` | Student supervised giống hệt |
| `F` | `L_human + 0.1 L_F` | Transfer chỉ F |
| `E` | `L_human + 0.1 L_E` | Transfer chỉ E |
| `FE` | `L_human + 0.1 (L_F + L_E)/2` | Transfer thông thường cả hai |

`L_human`: CE full chord weighted theo thời lượng frame, chia tổng thời lượng human label hợp lệ; N là class thật, OOV/X ignore. Batch không có human label hợp lệ có loss human0 còn gradient hợp lệ, không đổi sample stream hay bù target.

Mỗi teacher cho Root/Triad từ chord **dự đoán**, N/X abstain. Gom probability full chord của student theo component bằng log-sum-exp ổn định; toàn bộ170class, cả N/X, vẫn nằm ở denominator softmax. Loss teacher trung bình hai component trên **mọi thời lượng quan sát**, không chia riêng lượng đã accept. Unknown đóng góp0. FE trung bình hai slot cố định, không renormalize theo teacher còn có nhãn. Global denominator giữ nguyên qua microbatch. Không thêm head, ưu tiên teacher theo quality, confidence hay GT-correctness filter. Đây là hard component transfer/distillation, chưa phải soft KL.

Cùng bank target dùng cho bốn arm, chỉ target đúng arm được đưa vào loss. Human targets/windows/draws/init/optimizer/budget đều khớp. Adam1e-4, betas(0,9;0,98), eps1e-9, decay0; LR nửa sau1000, một phần tư sau1500. Full batch/micro16/16. Smoke2updates,4/2 và topology thật; chỉ108frame native đầu của cohort smoke cũ, không suy performance từ smoke.

## Data và chống leakage

B13 NNLS24 whole-record rollon1/split giữ nguyên: GuitarSet240/60, SWD38/10, Billboard367/110 train/dev. Student dùng grid F khoảng0,09288s; E dùng0,1s và crop25,6s. Align **predicted intervals** của E về timestamp student nửa kín trái; giữ seams/tail unknown. E không nhận annotation event/token; không lọc crop inference theo encodability gold. Annotation là nguồn riêng cho human CE và chấm điểm.

Target/component availability đo trên grid student bằng sample đầu trái frame. Duration weights tính frame cuối/padding, không tích phân đổi nhãn bên trong một frame. Evaluation raw-reference liên tục tách khỏi phép rời rạc hóa khi train này.

Không đọc mask/prediction dev của selector để train. Target bank có roles/time/hash nguồn/checkpoint/code và từng record; chỉ resume partial bank đúng identity. Train student không resume optimizer dở; giữ stage lỗi, retry có chủ đích ở path mới. Completed stage chỉ reuse khi đúng identity/hash. Giữ checks split/feature/waveform overlap; chưa chứng nhận không có mọi work/audio overlap Billboard khi thiếu waveform.

## Metric và quyết định

Chính: duration-weighted raw-reference Tetrads Billboard. Báo Root/MajMin/Triads, eligible/correct seconds từng quality, precision/recall/F1 boundary chord nội bộ±0,2s, over/underseg weighted theo thời lượng, selected/terminal và riêng ba nguồn. Inference student độc lập teacher/annotation/boundary gold. Log human eligible duration, F/E component availability, draw hashes, source exposure, loss/update/selection, time/params/peak CUDA.

Screen một seed cho FE: Billboard Tetrads≥+1điểm so với **từng** human/F/E; không G/S nào giảm>1điểm với bất kỳ comparator; boundary F1 Billboard không giảm. Giữ tất cả contrast. Qua thì cần thêm hai paired seeds cho control liên quan; trượt giữ kết quả, không tự sweep teacher/lambda/data. Đây là gate thực dụng trên dev đã xem, không significance test độc lập hay chứng minh E-specific information ở cùng realized coverage. Selective FE vẫn hoãn theo gate trước.

## Thứ tự chạy và budget

1. Test đáp án biết trước: vocabulary/component marginalization, N/X/padding, duration denominator, microbatch gradients, alignment không đọc reference và xử lý Input.
2. Restore/check pin F/E trước khi chuẩn bị data tốn thời gian; tạo cache smoke hiện có.
3. Forward teacher thật trên train-only smoke; bốn profile một update riêng, bốn train smoke hai updates.
4. Kaggle chuẩn bị full caches, tạo target train-only một lần cho cả bốn arm, sau đó profile/train. Cap target2giờ GPU, train90phút/arm; giữ lỗi và kiểm tra, không tự tăng cap. Đo runtime, không hứa thời gian từ số updates.
5. Export results gọn và **bốn selected weights student** riêng; bỏ teacher weights gốc/audio/features. Audit kết quả trả về trước khi thêm seed.

Full8000updates student cộng4profile, một pass tạo target teacher. Không chạy full GPU local. Giảm output tải về bằng cách không gói feature bank/teacher checkpoint lặp. Hướng dẫn notebook và proof release local sẽ thêm sau implementation.

## Tracker append-only

| Bước | Trạng thái khi khóa plan | Bằng chứng |
|---|---|---|
| Protocol/giả định | Đã khóa | Bản này/config |
| Data/target/loss/controller | Chưa implementation | Chưa claim performance |
| Test và smoke thật | Chưa chạy | Bắt buộc trước release |
| Target full/train Kaggle | Chưa chạy | Người dùng chạy notebook phát hành |
| Paired seeds / soft KD / selective | Hoãn | Có điều kiện, protocol riêng |

## Notebook phát hành và proof setup local

Mở [s01_hard_transfer.ipynb đã cập nhật](../../notebooks/student/s01_hard_transfer.ipynb), bật Internet và một GPU. Upload **một file** `s1-frozen-fe-teachers-v1.zip` dưới dạng Dataset Input. Có thể giữ tên Dataset `chord-practice-system-frozen-fe-teachers-v1`; tên Dataset không ảnh hưởng việc tìm file.

ZIP results đầy đủ có tên file GuitarSet chứa `#` nên Kaggle từ chối giải nén. Giữ ZIP gốc để audit local, **không dùng nó làm bản upload khuyến nghị nữa**. Gói gọn chỉ sao chép chín file cần thiết: manifest gốc, `run.json`/`metrics.json`/`inputs.json` của BTC và TE-DS cùng hai selected `best.pt`. Không đổi record ID, annotation, trọng số hay byte member gốc; `#` bên trong nội dung JSON vẫn giữ. Bỏ các file evaluation `.lab`/`.npz` không cần cho restore.

Tạo gói từ root project (bản cho lượt này đã tạo tại ignored `runs/exports/`):

```bash
python -m acr.experiments.student --stage pack-inputs --output runs/exports/s1-frozen-fe-teachers-v1.zip
```

Notebook nhận ZIP gọn hoặc folder Kaggle tự giải nén, kiểm tra manifest gốc/metadata/byte selected weights chính xác. Hash ZIP gọn ghi riêng với hash hai archive gốc; folder giải nén không có archive hash. Restore hai archive gốc vẫn hỗ trợ cho tái lập local. Không cần session Kaggle trước hoặc feature bank cũ. Setup cài package và thêm `src` vào kernel đang chạy trước khi import.

Run các cell theo thứ tự: restore teacher frozen, chuẩn bị cache smoke cũ, tạo target train-only, profile/train bốn nhánh CPU smoke; sau đó full caches và CUDA pilot. Mỗi arm full chạy đủ2000updates dù best checkpoint ở mốc sớm hơn; **một seed training**, không early stopping. Bank target teacher tạo một lần dùng chung bốn arm. Dropout giữ như F pinned (đều0,2), student chỉ đổi năm field width/depth đã khai báo.

Xong thì tải `s1-hard-transfer-seed20261119-results.zip` và `s1-hard-transfer-seed20261119-results-checkpoints.zip`, thêm vào local `runs/imports/`. Results có target train-only gọn, quyết định selected/terminal student, log và snapshot source/config/data-metadata. Checkpoint ZIP riêng chỉ có bốn selected weights **student**; không lặp teacher weights gốc, audio, feature arrays hoặc terminal/smoke weights. Hash giữ linkage đã ghi. Cần kiểm chứng output trả về trước khi kết luận gain.

[Proof setup local](../../reports/student/s1-hard-transfer/setup-verification.json): **49 test liên quan qua, gồm17 test S1 mới**. Hàm orchestration notebook thật hoàn tất một pass target từ teacher frozen thật trên sáu recording train và tám stage CPU topology đầy đủ (bốn profile/bốn train hai updates). Hash F/E không đổi; init/draw/exposure/target availability student khớp bốn arm; selected states finite và load lại được. Arrays target CPU và hash selected/terminal lặp chính xác sau khi ghi rõ runtime/precision metadata. Không suy chất lượng từ điểm smoke.

Parameter active đo được: student **401.578**, F frozen **3.021.482**, E **21.315.409**; chưa phải benchmark tốc độ inference hay accuracy. Preflight cache full, không forward teacher/update optimizer, xác nhận G/S/B848/666/8079 windows và400/274/3276 crop E inference. Giữ toàn bộ361 window human unknown-only; không dùng gold-token eligibility để lọc inference teacher. Target full645 recordings, CUDA8000updates, GPU memory/runtime thật và lợi ích student còn **chờ Kaggle**.


## Sửa transport Input — 09/12/2026

Khuyến nghị upload ban đầu ở A11 được thay bằng gói gọn sau lỗi Kaggle cấm `#` đã quan sát. Data, weights, preprocessing, loss, sampling, selection và budget giữ nguyên. [Verification transport](../../reports/student/s1-hard-transfer/kaggle-input-verification.json) bổ sung receipt setup lịch sử, không đổi diễn giải score hay mở thí nghiệm train mới. Gói87,88MiB có chín member path ASCII an toàn. Upload server Kaggle thực tế vẫn do người dùng thực hiện; kiểm tra local xác nhận không còn tên gây lỗi và teacher/target gốc được giữ chính xác.

## Kết quả GPU S1 trả về — 09/12/2026

**Chạy hoàn tất; trượt screen cải thiện.** [Receipt audit](../../reports/student/s1-hard-transfer/result-verification.json), [verifier tái lập](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/verify_student.py). CRC hai ZIP, manifest đủ 4.607 member kết quả, byte/state của bốn selected weights student, snapshot revision `421d83d`, pin teacher và source/split/reference đều khớp. Kiểm tra sáu record target smoke và 645 train full; giải token E để tái lập căn chỉnh nhãn/component. Tái lập draws/frame exposure/eligible mass/LR và selection sớm nhất theo log; bốn arm có cùng identity initialization được ghi, windows và target availability. Chấm lại đủ 48 bộ endpoint/corpus (1.488 lượt bản thu) theo raw reference, gồm quality duration, segmentation và boundary matching. **56 test liên quan qua, gồm bốn kiểm tra known-answer mới cho auditor.** Không tuyên bố replay GPU forward hay optimizer; protocol S1 giữ nguyên.

| Supervision của student | Update được chọn | GuitarSet Tetrads (%) | SWD Tetrads (%) | Billboard Tetrads (%) | Billboard boundary F1 (%) |
|---|---:|---:|---:|---:|---:|
| Human | 2.000 | 23,178 | 43,409 | 46,606 | 39,246 |
| Human + F | 2.000 | 23,368 | 43,468 | 46,752 | 39,482 |
| Human + E | 2.000 | 23,239 | 43,445 | 46,343 | 39,019 |
| Human + F + E | 2.000 | 23,326 | 43,399 | 46,567 | 39,335 |

FE trừ human/F/E trên Billboard lần lượt **−0,0386 / −0,1848 / +0,2244 điểm phần trăm**. Cả ba đều không đạt mức tăng +1 điểm đã khóa; FE còn giảm timing so với F. Giữ `screen_pass=false`; không hạ tiêu chí để biến kết quả thành đạt. F-only chỉ tăng +0,1462 điểm so với human, E-only giảm −0,2630 điểm; một seed trên development đã dùng nhiều lần chưa chứng minh khác biệt có ý nghĩa hay E luôn gây hại.

Cả bốn chọn đúng update cuối ngân sách và năm mốc cuối vẫn tăng. Đây là chạm budget, chưa phải hội tụ, cũng chưa chứng minh train lâu hơn sẽ sửa được transfer. Baseline chỉ dùng nhãn thật đã học khá tốt; giảm số parameter không chứng minh KD tạo ra chất lượng đó. Recall hợp âm hoàn chỉnh trên Billboard vẫn chủ yếu ở major/minor, đa số extended/rare bằng 0. Bucket OOV được mir_eval chấm một phần không có nghĩa model học thêm lớp đầu ra mới.

Runtime local dựng lại initialization là torch 2.15.0+cpu, còn Kaggle ghi 2.11.0+cu130; hash khởi tạo khác. Giữ sai khác này như giới hạn replay, chưa quy chắc nguyên nhân duy nhất cho version. Kiểm tra các arm có cùng hash khởi tạo được ghi là việc riêng. Có thể kiểm chứng selected weights và chấm lại quyết định xuất ra mà không tuyên bố đã tái lập initialization hay toàn bộ GPU forward/optimizer.

### Hướng tiếp theo đề xuất — chỉ thiết kế, chưa implementation/chạy

Dùng `analyze-results` và `experiment-plan` để tách kết quả âm của recipe cụ thể khỏi ý tưởng nghiên cứu tổng quát. Backend reviewer khác họ model theo `experiment-audit`/`result-to-claim` không có trong phiên này; không tuyên bố có review độc lập khác model.

**Câu hỏi chính:** checkpoint B21 B span-flat sẵn có có cung cấp supervision event hữu ích bên cạnh F cho cùng student không? **Phản biện cần loại trừ:** gain đến từ đổi loss, thêm corpus, tăng student hay tăng budget. Điểm standalone của teacher không thay cho đối chứng student.

1. **Trước mắt, qualification không train bằng output sẵn có.** Giữ F B13; chỉ dùng output selected operational với biên tự dự đoán của B21 B, không dùng oracle hay chọn lại checkpoint. So E B13 với B21 B trên cùng 110 bản Billboard, 60 GuitarSet và 10 SWD development, căn prediction sang lưới student. Kiểm tra source/split/geometry/vocabulary; báo Root/Triad precision, coverage, lỗi trên N đã biết và thời lượng chỉ E đúng/chỉ F đúng. Tách miền cả hai cùng nhận target với toàn bộ miền đủ reference để tránh đánh đồng tăng coverage với tăng accuracy. Extension chỉ là diagnostic riêng, chưa thêm vào loss S1. Kết quả development này không tự promote teacher hay đổi screen B21 lịch sử.
2. **Sau khi review và khóa protocol S2 riêng:** chạy mới cùng student với human/F/E21/FE21 trên ba corpus giữ nguyên; cùng human CE, hard Root/Triad, coefficient, draws, chính sách initialization và 2.000 updates/arm. Một seed tương ứng 8.000 updates, không train lại teacher. Không âm thầm tái dùng control cũ khi run/runtime/target identity đã đổi. Khóa runtime trong ma trận mới; muốn quy chênh lệch E13–E21 giữa hai study cho riêng teacher còn phải khớp runtime/initialization/data/objective, không chỉ tên arm. Giữ safeguard S1: FE hơn mỗi control +1 điểm Billboard và không vi phạm transfer/timing. Nếu đạt mới xác nhận seed cặp; nếu trượt thì giữ kết quả âm và dừng recipe.
3. **Hoãn:** soft KD toàn chord, reliability weighting, thêm dataset, tăng budget và tối ưu architecture teacher. Không đổi các yếu tố này đồng thời với thay E.

Lượt review này chưa tạo notebook/config/model student mới. S1 chỉ kiểm tra hard Root/Triad từ một cặp teacher frozen trên bài có nhãn; chưa bác bỏ soft KD, Extension transfer hay toàn bộ event teacher.

### Chẩn đoán supervision, chi phí và quyết định

Diagnostic train-only dùng prediction trên lưới student và trọng số thời lượng. Coverage là thời lượng component được nhận chia thời gian feature quan sát; precision chỉ tính frame được nhận có nhãn chord thật hỗ trợ component đó. N/OOV không cung cấp human Root/Triad trong diagnostic này. F/E nhận các miền khác nhau: đây không phải precision đã khớp coverage hay confidence calibration, không dùng trực tiếp để đặt trọng số teacher khi triển khai.

| Corpus | F coverage (%) | E coverage (%) | F Root precision (%) | E Root precision (%) | F Triad precision (%) | E Triad precision (%) |
|---|---:|---:|---:|---:|---:|---:|
| GuitarSet train | 98,23 | 32,17 | 60,09 | 43,20 | 74,29 | 80,05 |
| SWD train | 96,48 | 86,17 | 76,01 | 48,55 | 79,72 | 68,17 |
| Billboard train | 94,65 | 84,88 | 74,43 | 42,23 | 82,41 | 76,18 |

Root target của E còn nhiễu ngay trên bài train. FE còn giảm một nửa hệ số của F để thêm E, và lượng target thực nhận khác nhau. Đây là cơ sở nghi ngờ supervision chưa đáng tin, chưa phải bằng chứng nhân quả tách riêng nếu thiếu đối chứng bổ sung. Cả 3.950 crop E full đều không chạm forced stop theo token budget; điều đó chưa loại trừ EOS tự nhiên quá sớm hay bỏ sót lần đổi chord. Đủ 645 recording train được nhận; draws đã ghé 848/848 window GuitarSet, 666/666 SWD và 6.933/8.079 Billboard. Không phải tùy ý bỏ một phần corpus.

Tạo teacher targets full mất 544,70 giây (~9,08 phút). Tổng bốn stage train student full 3.466,97 giây (~57,78 phút), có cả monitoring/evaluation; peak allocated CUDA mỗi arm 154,60 MiB trên Tesla T4 được ghi. Không gồm chuẩn bị/tải data/export và chưa ghi peak teacher-target. Đây là thời gian execution, không phải latency inference. Selected=terminal ở update 2.000 cho cả bốn arm full.

**Quyết định:** đóng recipe S1 như một screen âm trên một seed; không tự mở thêm seed y hệt, tăng budget, sweep threshold/lambda hay promote teacher. Giữ câu hỏi nghiên cứu hai teacher, nhưng không nhận claim cải thiện từ recipe hard Root/Triad cụ thể này. Qualification E21 đề xuất bên trên là hướng thiết kế riêng, chưa phải bản sửa đã chạy. Receipt setup/packaging cũ giữ nguyên làm bằng chứng lịch sử.
