# B21 — Teacher E′ boundary-aware theo segment

## Material Passport

- Ngày: 09/12/2026. Skill: `brainstorming-research-ideas` (failure analysis, simplicity, decomposition), ARS experiment-agent plan và `lean-build` cho scope implementation.
- Trạng thái: đã kiểm chứng kết quả GPU ngày09/12/2026; **trượt screen development đã khóa trước**. Đóng screen architecture B21, không promote checkpoint. Phép kiểm tra selector E frozen sau đó đã [hoàn tất](../student/E_SELECTOR_QUALIFICATION-VIE.md): tín hiệu dương nhỏ, chưa đạt cost gate thực dụng. Chưa implementation training student.
- [English](E_SEGMENTAL.md), [plan](../../configs/baselines/e-segmental.json), [notebook](../../notebooks/baselines/b21_e_segmental.ipynb).

## Câu hỏi và ba đối chứng

Boundary supervision + một dự đoán mỗi vùng có cải thiện recognition/timing trên ba corpus NNLS24 không? Root/Quality sharing có giúp thêm ngoài pooling không?

| Điều kiện | Train recognition | Inference chính |
|---|---|---|
| A `frame_flat` | CE170 từng frame quan sát được | Argmax frame; boundary head chỉ auxiliary |
| B `span_flat` | Pool embedding theo gold mapped-label spans, head flat170 | Pool theo boundary tự dự đoán, một chord/span |
| C `span_factor` | Cùng gold spans, scores Root/Quality trên170 ký hiệu hợp lệ | Cùng own-boundary pooling, head factorized |

Ba nhánh dùng **chỉ encoder** của source TE-DS đã pin: bốn lớp, width512, tám heads, inner1024, input LayerNorm gốc. Không giữ parameter decoder sequence không dùng. Encoder/boundary khởi tạo giống nhau; A/B còn có head flat khởi tạo giống nhau. Head C khác shape/parameter count và phải báo. Không pretrained weights, time tokens hay EOS. Giữ F nguyên trạng.

[HT §§3.3–3.4](https://archives.ismir.net/ismir2019/paper/000030.pdf) là cơ sở boundary/region aggregation; [event SPLIT §2.2](https://arxiv.org/html/2604.24386v1) là cơ sở Root/Quality sharing. Đây là adaptation, không giữ nguyên hai model, không thử MSE pretraining hay claim reproduction/novelty chỉ vì ghép hai ý tưởng. Encoder gọi động qua adapter source tác giả đã pin, không vendoring implementation.

C tính joint logits `root_score[root(c)] + quality_score[quality(c)]`, normalize trên170 ký hiệu project hợp lệ: N0,12×14 chord1…168,X169. Root có13 scores; Quality16 theo thứ tự14 quality project +N/X. Không phát tổ hợp component sai nghĩa. Đây là factorized readout, không phải chuỗi SPLIT autoregressive hay xác suất component độc lập đã calibration. Sau này có thể align theo cùng ký hiệu chord cho KD dễ hơn, nhưng integer order BTC/project vẫn cần mapping rõ; boundary uncertainty/calibration chưa được đo và export này chưa phải soft target student.

## Data và nhãn cố định

Dùng B13 NNLS24 whole-record rollon1, admission/raw/split cũ: GuitarSet240/60, SWD38/10, Billboard367/110 train/dev. Mọi nhánh dùng chung strict event-eligible, feature-covered train crop pools của B13 E. Lấy mẫu có hoàn lại trong nguồn, quota G/S/B25/25/50 theo crop; không bỏ từng đó phần trăm dataset. Không data mới, augmentation, backoff, scalar fitting hay student.

Input257×24 trên lưới0,1s. Chỉ supervise frame nằm hẳn trong phần quan sát được:256 frame cho crop25,6s; endpoint là context. Annotation raw tại grid time map supported/N về project ID; OOV/X/gap thành X169, khác padding không quan sát. Gold spans là các run của mapped labels. Thay đổi quá ngắn bị mất trên lưới hoặc giữa hai chord đều OOV không khôi phục được từ contract này; giữ raw reference khi chấm để không che mất lỗi.

Boundary target=1 khi mapped label đổi giữa hai frame quan sát liền nhau. Bỏ crop-start/padding, không coi là negative. Positive BCE weight bằng expected negative/positive frames dưới phân phối crop train25/25/50. Không dùng dev fit weight.

## Contract train và inference

`L = mean chord CE170 theo observed frames + weighted boundary BCE`, coefficient boundary1. Denominator toàn global batch giống nhau ba nhánh; logits pooled được lặp trên số frame của span để không tự đổi sang equal-event weighting. Frame cuối ngắn dùng cùng quy ước grid-unit giữa các nhánh; chấm bằng duration thật. Microbatch dùng denominator của toàn global batch.

Đây là multitask shared-encoder với **recognizer học gold spans**. Chord loss cập nhật encoder/readout; BCE cập nhật encoder/boundary head. Không có chord-loss gradient qua hard cuts. Không claim recognition-through-segmentation differentiable hoàn toàn hay tái lập binary-neuron optimization của HT. Gold→predicted-span mismatch được giữ rõ và đo bằng oracle diagnostic; lượt đầu không thêm scheduled mixing hay giai đoạn train khác.

Inference chính chỉ nhận feature/geometry. Boundary sigmoid threshold cố định `>0,5`, local peak radius1 frame, plateau lấy điểm đầu; không search threshold/min-duration. Output weighted-BCE không phải calibrated confidence. Luôn có edge đầu crop; internal cuts tạo pooled spans. Chord lặp trong span, stitch crop, merge nhãn giống nhau và điền X ở tail thiếu feature. A không dùng cuts cho recognition. Báo riêng boundary head P/R/F1 và final merged-chord P/R/F1; gate dùng loại sau. Boundary đầu crop không được học; seam artifacts vẫn nằm trong timeline chính.

Chỉ B/C có thêm **oracle spans theo mapped-reference-grid ở checkpoint selected**. Chỉ cung cấp cuts, không cung cấp chord label cho readout. Lưu riêng `oracle/`, không chọn checkpoint/gate, claim timing thực tế hay tạo nhãn student từ oracle. Đây là diagnostic, không đảm bảo upper bound số học. A không có oracle. Oracle recognition yếu thì chữa boundary riêng chưa đủ; oracle cao nhưng operational thấp gợi ý span mismatch/localization, chưa chứng minh đó là nguyên nhân duy nhất.

## Budget, selection và quyết định trước kết quả

Seed20261119, **1.800 updates/nhánh, tổng5.400**, cộng ba profile độc lập một update. Global/microbatch32/4. Adam mới LR1e-4, betas(0,9;0,98), eps1e-9, weight decay0; LR còn nửa sau900, một phần tư sau1.350. Dùng scale LR frame classification, khác sequence-E lịch sử1e-5. Khớp khởi đầu RNG train, draw và budget; không early stopping/sweep. Khớp crop/update không đồng nghĩa cùng FLOPs/thời gian. TE-DS cũ là context, không phải đối chứng architecture-only khớp điều kiện.

Chọn checkpoint bằng **Billboard dev Tetrads với boundary tự dự đoán**, best sớm nhất nếu bằng, mỗi100 updates: cùng18 cơ hội. Oracle không chọn. Báo selected/terminal Root/MajMin/Triads/Tetrads, duration quality hợp lệ/đúng, N/X trong timeline, over/undersegmentation, boundary P/R/F1 ±0,2s và tài nguyên trên cả ba nguồn.

Tính B−A(pooling), C−B(factorization), C−A(combined). Span condition chỉ thành candidate development so A khi Billboard Tetrads tăng≥1 điểm, G/S không giảm>1 điểm, Billboard final-boundary F1 không giảm. Ưu tiên B đơn giản hơn nếu qua; chỉ chọn C khi B không qua hoặc C còn qua cùng safeguards với gain≥1 điểm so B. Giữ mọi contrast, không giấu factorization trượt. Một seed dương cần xác nhận seed ghép cặp trước promotion. Cả B/C không qua thì giữ kết quả âm và dừng screen; không tự tăng budget, tune threshold/loss hay thêm corpus.

Đây là practical cost gate trên development đã tiếp xúc, không phải significance của test độc lập. Support rare nhỏ, khác parameter count, oracle mismatch và chưa có Billboard audio vẫn là giới hạn. E′ recognition tăng chưa chứng minh có ích cho KD.

## Chạy, output và theo dõi

Mở B21 trên Kaggle, bật Internet + một GPU. Setup session mới clone/pull repo, cài requirements, thêm `src` vào kernel đang chạy, kiểm tra source NNLS/tác giả đã pin, tải raw cũ. Không cần ZIP Input cũ hoặc giữ session trước. Chuẩn bị smoke cả ba corpus, chạy ba chuỗi CPU profile/train, rồi full cache và CUDA matrix. Smoke dùng topology encoder thật, hai updates/nhánh,batch4/micro2; không có ý nghĩa kết luận performance.

Ví dụ stage full từ root repo sau setup data:

```bash
python -m acr.experiments.baselines.segmental --condition span_flat --stage profile --device cuda --output runs/b21-example/profile
python -m acr.experiments.baselines.segmental --condition span_flat --stage train --device cuda --profile runs/b21-example/profile --output runs/b21-example/train
```

Notebook chạy đủ nhánh ở process riêng, có profile khớp. `history.json` log selection/exposure/loss mỗi100 updates; `run.json` lưu completion/error/time/memory và linkage nguồn/input/checkpoint. Trước log100 đầu có thể cần đợi; profile cung cấp thời gian đầu tiên, chưa hứa runtime. Nếu không tiến triển30 phút hoặc một arm quá hai GPU-giờ, giữ log/state và kiểm tra, không tự đổi budget/retry. Path lỗi/dở dang bị từ chối ghi đè; retry có chủ đích dùng run tag mới. Chỉ tái dùng stage hoàn tất khi identity/hash khớp.

Tải **hai ZIP** `b21-e-segmental-seed20261119-results.zip` và `b21-e-segmental-seed20261119-results-checkpoints.zip`, thêm vào local `runs/imports/`. Results gồm comparison smoke/full, timeline selected/terminal operational và oracle riêng, crop decisions/log/snapshot code/config/data-metadata. Checkpoint ZIP đúng ba full selected weights. Không xuất raw audio/features,last/smoke weights; stage hash giữ linkage đã ghi. Export chưa tự promote teacher.

## Sổ setup và kết quả

Test cần kiểm tra endpoint/coverage/X/N, balance chỉ train, factor scores hợp lệ, peak picking, pooling gradient, microbatch/global objective, inference không đọc gold, admission, routing notebook fresh-session và manifest/tách ZIP. Bằng chứng setup bên dưới là lịch sử; phần audit GPU sau đó giữ nguyên các rule đã khóa.


Bằng chứng release local: **44 test liên quan đều qua** (11 B21); hàm matrix notebook thật hoàn tất sáu stage smoke CPU encoder đầy đủ trên ba cache. Đã kiểm tra khớp khởi tạo encoder/boundary, head A/B, luồng crop/frame exposure, chọn operational sớm nhất, state selected finite không chứa decoder và oracle B/C tách riêng. Hai lần smoke tái lập selected/terminal state hash sau khi làm rõ metadata. Parameter active A/B **8.504.539**, C **8.432.206**, chưa phải claim latency GPU. `model_config` được ghi là cấu hình constructor upstream để trích/khởi tạo encoder tái lập, có cả field decoder/289 tokens không dùng; model giữ lại không có decoder, readout thực tế170 ký hiệu project.

Preflight full cache/targets cũng qua, không update model: eligible train crop G/S/B394/260/2870; giữ toàn bộ validation crop100/66/985; train-only boundary positive weight22,8811847423. [Receipt setup](../../reports/baselines/e-segmental/setup-verification.json) ghi provenance và phạm vi. Điểm smoke chỉ chứng minh execution; quyết định development dựa vào kết quả full bên dưới.

## Kết quả GPU đã kiểm chứng — 09/12/2026

Hai ZIP đều qua [audit](../../reports/baselines/e-segmental/result-verification.json) bằng [verify_segmental.py](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/verify_segmental.py). Revision train `ae0c8dbb591e932069913b13760a306362e499ff`, seed20261119. Ba nhánh đều hoàn tất1.800 updates, mỗi nhánh18 lần selection operational; không phải chạy dở hay early stopping.

**Tetrads theo thời lượng (%) tại checkpoint được chọn**, so với annotation gốc:

| Điều kiện | Update được chọn | GuitarSet | SWD | Billboard | Boundary F1 cuối Billboard ±0,2s |
|---|---:|---:|---:|---:|---:|
| A frame-flat | 1.200 | 23,70 | 58,88 | **50,50** | 32,62 |
| B span-flat | 700 | 23,75 | 53,81 | 48,25 | **39,67** |
| C span-factor | 700 | 23,70 | 46,88 | 44,96 | 38,58 |

| Đối chứng đã khóa | GuitarSet Δđiểm | SWD Δđiểm | Billboard Δđiểm | Boundary F1 Billboard Δđiểm | Screen |
|---|---:|---:|---:|---:|---|
| Pooling B−A | +0,05 | −5,06 | −2,26 | +7,04 | Trượt recognition và bảo vệ SWD |
| Factorization C−B | −0,05 | −6,94 | −3,28 | −1,08 | Trượt recognition, SWD và timing |
| Kết hợp C−A | +0,00 | −12,00 | −5,54 | +5,96 | Trượt recognition và SWD |

`candidate_for_confirmation = null`, `screen_pass = false`. Billboard Tetrads tại update cuối là49,83/48,00/44,15%; thứ tự recognition không đảo lại. Không đổi sang chọn terminal sau khi biết kết quả.

**Diagnostic cho biết gì?** Khi cấp mapped-reference-grid spans cho checkpoint B/C đã chọn, Tetrads GuitarSet là26,42/28,88%, SWD63,82/56,38%, Billboard56,25/53,21%. B có khoảng cách oracle−operational Billboard **8,01 điểm**, SWD **10,01 điểm**. Cấp ranh giới tham chiếu giúp recognizer đã train; boundary localization và lệch gold spans lúc train/predicted spans lúc inference có ảnh hưởng. Đây là đầu vào đặc quyền, không phải kết quả triển khai, upper bound bảo đảm hay bằng chứng sửa riêng boundary sẽ thu hồi toàn bộ khoảng cách. C vẫn kém B ở Billboard/SWD ngay cả khi cấp cuts này, nên không thể quy toàn bộ bất lợi factorization cho boundary.

Pooling cải thiện boundary F1 của timeline chord cuối, trong khi head boundary thô yếu hơn: precision/recall/F1 của B là18,51/67,90/29,09%, A26,11/65,29/37,31% trên Billboard. B dự đoán40.794 cuts nội bộ nhưng còn19.212 lần đổi chord sau merge nhãn giống nhau; reference có11.122 changes. Vì vậy timeline mượt hơn chưa có nghĩa detector boundary tốt hơn. Precision/recall của boundary cuối B31,31/54,09%, A21,75/65,20%: giảm đổi sai đồng thời bỏ lỡ thêm đổi thật. Weighted BCE tại threshold cố định chưa được hiệu chỉnh thành confidence đáng tin.

Recognition còn lệch theo quality. Recall Tetrads theo thời lượng Billboard cho major/minor/dominant7/min7/maj7: A70,97/51,65/37,44/21,98/6,27%; B69,98/49,89/31,62/18,35/1,17%; C65,91/44,87/33,37/10,23/2,19%. Nhiều quality hiếm vẫn recall complete Tetrads bằng0; một kết quả hdim7 riêng lẻ của B chưa chứng minh supervision hiếm đáng tin khi chưa kiểm tra precision/coverage. Không so trực tiếp các số theo thời lượng này với event accuracy hay rare-macro-event của giai đoạn trước.

**Chi phí và execution.** Thời gian train-stage A/B/C, gồm monitoring/evaluation cuối, là607,29/663,90/691,03 giây; peak allocated CUDA memory324,74/324,74/323,64MiB. Đây là số đo lượt này, không phải benchmark inference. Mỗi nhánh nhận14.400/14.400/28.800 examples G/S/B và2.652.704/3.420.896/7.263.644 frames có supervision; tất cả394/260/2870 crop eligible đều được lấy ít nhất một lần. Quota nguồn phân bổ exposure, không bỏ bớt phần trăm dữ liệu. Khởi tạo encoder/boundary giống nhau ba nhánh; toàn bộ initial state A/B khớp.

Audit kiểm tra CRC/toàn bộ manifest, snapshot source/config/split/cache, positive weight chỉ train, hash luồng draw/frame exposure, LR và selection strict tốt nhất sớm nhất, linkage profile, ba checkpoint selected finite không có decoder, cùng **48 bộ endpoint/corpus** smoke/full. Tái dựng timeline từ crop decisions, tính lại Root/MajMin/Triads/Tetrads, per-quality duration, segmentation và boundary head/final so với reference gốc. Selected/terminal operational và oracle B/C riêng đều khớp.14 test B21 liên quan qua, gồm ba test đáp án biết trước mới cho tái dựng audit, quyết định gate và replay draws/selection.

ZIP không xuất audio/features và trọng số terminal/smoke. Audit xác nhận quyết định đã xuất/provenance, **không replay phép forward số học độc lập**. Một seed, development đã dùng nhiều lần, selection theo Billboard, crop seams, grid0,1s và privileged training spans vẫn giới hạn suy luận. B13 F/E cũ dùng architecture/objective/selection khác; A50,50% chưa chứng minh riêng đổi architecture gây cải thiện hay hơn benchmark paper. A vẫn là recognizer theo frame, không tự trở thành event teacher mới qualified.

**Quyết định và bước tiếp.** Đóng screen B21 này theo rule; giữ cả ba kết quả, không tự mở thêm seed, threshold/loss/budget sweep. Cặp B13 vẫn là reference frozen tạm thời, không promote teacher B21. Bước được đề xuất tiếp là [kiểm tra E-selector không train](teacher-review/RESEARCH_DIRECTION_REVIEW-VIE.md): so agreement Root/Triad thật với các mask chỉ dùng F, khớp từng bản thu, chord F dự đoán và thời lượng chấp nhận. Nó kiểm tra đóng góp hai teacher trước khi tốn thêm lượt train teacher. [Phân tích selector sau đó](../student/E_SELECTOR_QUALIFICATION-VIE.md) đã implementation và kiểm chứng: mean ΔU+0,488 điểm, chưa đạt cost gate+1 điểm. Selective training tiếp tục hoãn; thí nghiệm student human/F/E/F+E thông thường theo đóng góp người dùng là câu hỏi tiếp riêng, không phải selective gate đã qua. Chưa tạo target train hay train student.
