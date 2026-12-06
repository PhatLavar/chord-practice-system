# B4: xác nhận CQT/chroma bằng các seed ghép cặp

[English](FRONTEND_REPEAT_INSTRUCTION.md) · [Notebook Kaggle b12](../../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb)

## Mục tiêu và trạng thái

Chuẩn bị ngày 7/12/2026 sau khi [kiểm chứng b11](FRONTEND_COMPARISON_INSTRUCTION-VIE.md). Cần xem cải thiện khi đổi CQT → NNLS-24 có lặp lại với khởi tạo và chuỗi lấy mẫu khác không. **Đã kiểm chứng artifact GPU và chấm lại độc lập ngày 7/12/2026; phần chạy lại checkpoint được ghi riêng bên dưới.** Các kiểm tra setup vẫn là bằng chứng lịch sử về đường chạy.

Giữ snapshot teacher phục vụ thuyết trình và seed **20261119** đã kiểm chứng. Lượt mới train từ đầu với **20261120 và 20261121**: **8 lần train đầy đủ**, kèm 8 GPU profile, 8 CPU profile và 8 CPU smoke hai update. Profile/smoke kiểm tra thực thi, không được tính thành seed đánh giá accuracy.

## Những gì giữ cố định

| Teacher | Hai điều kiện tại mỗi seed | Updates mỗi điều kiện | Global / microbatch | Chọn checkpoint |
|---|---|---:|---:|---|
| F: BTC | CQT 144D; NNLS-24 đã điều chỉnh đầu vào | 2.000 | 16 / 16 | Tetrads validation trung bình đều hai corpus cao nhất, lấy lần đạt đầu tiên |
| E: TE-DS | CQT 144D; NNLS-24 đã điều chỉnh đầu vào | 1.800 | 32 / 4 | Token CE validation trung bình đều hai corpus thấp nhất, lấy lần đạt đầu tiên |

Không early stopping; tổng cộng 15.200 optimizer updates đầy đủ. Validation mỗi 100 updates. Xuất cả selected và terminal để nhìn rõ trường hợp CE của E không đồng nhất với recognition.

[frontend-repeats.json](../../configs/baselines/frontend-repeats.json) kế thừa [config b11](../../configs/baselines/frontend-comparison.json). Chỉ thay seed khi train; giữ feature, chuẩn hóa, context, vocabulary, optimizer và lịch LR. Seed đi vào cả khởi tạo model lẫn sampler. Trong cùng seed, CQT/chroma dùng chung khởi tạo phần backbone/decoder tương thích, lượt lấy mẫu, LR và exposure; giữa hai seed thì khởi tạo và lượt lấy mẫu thay đổi. Dropout/CUDA không bắt buộc có quỹ đạo giống nhau giữa hai representation.

Vẫn train **mixture GuitarSet/SWD 50/50**, báo riêng từng corpus. GuitarSet: player 00–03 train, 05 validation phát triển, bảo vệ player 04. SWD: fold 0 chia theo composition, 38 bản train / 10 validation. Đây chưa phải thí nghiệm train riêng từng corpus hay five-fold. Không thêm augmentation, dataset, Billboard, dữ liệu chord clip hay student.

## Cách chạy trên Kaggle

1. Import **b12**, bật Internet và GPU, chạy lần lượt các cell. Dùng notebook mới nhất từ GitHub; giữ b11 làm entry point lịch sử của lượt một seed.
2. Setup pull code, cài dependency và kích hoạt `project/src` trong kernel đang chạy. NNLS host/plugin và source TE-DS vẫn được pin theo b11.
3. Tạo/kiểm tra cache CQT và NNLS một lần, dùng chung cho cả hai seed. Session mới cần tải audio và trích xuất lại cache; không cần upload feature cache.
4. Hoàn thành CPU smoke cho cả hai seed trước. Decode cap tám token là kiểm tra pipeline; không dùng accuracy của smoke để kết luận.
5. Cell GPU chạy bốn điều kiện cho mỗi seed bằng các subprocess riêng. Giữ output đến khi kiểm chứng xong. Chỉ tái sử dụng stage hoàn tất nếu identity và hash khớp. Stage bị ngắt được giữ lại và không resume optimizer: đổi `RUN_TAG` mới để chạy lại. Không pull code mới giữa lúc train.
6. Export và tải **cả hai** file:
   - `b4-cqt-chroma-fe-paired-seeds-results.zip`
   - `b4-cqt-chroma-fe-paired-seeds-results-checkpoints.zip`

Thêm cả hai vào `runs/imports/`. ZIP đầu chứa snapshot code/config, thông tin stage, prediction, diagnostics selected/terminal, so sánh từng seed, tổng hợp hai seed và báo cáo lịch sử. ZIP sau chứa **8 checkpoint selected đầy đủ**. Không xuất audio/feature, binary plugin, source E bên ngoài hay weights terminal/smoke. Nếu tải chậm, tải results trước rồi giữ checkpoint ZIP để kiểm chứng.

Không cần đính kèm ZIP b11 vào notebook Kaggle. Không đổi tên folder train b11 để làm kết quả mới: identity của seed/source khác sẽ bị từ chối.

## Đọc kết quả

`inputs/repeat-summary.json` chứa score CQT/chroma từng seed, mean, sample std, delta ghép cặp theo **điểm phần trăm** và số seed có delta dương, cho Root/MajMin/Triads/Tetrads. Có selected/terminal, từng corpus và trung bình đều hai corpus. Tổng hợp tự động chỉ gồm **hai seed mới**. Seed 20261119 được in và lưu riêng cùng hash ZIP đã audit; không chạy lại hay tự động cộng vào mean. Sau khi nhận ZIP mới, cần đối chiếu protocol rồi mới lập bảng ba seed có ghi rõ nguồn.

Xem cả từng quality/bản thu, segmentation, thời lượng dự đoán X, forced stops và runtime. Mean dương nhưng có seed/corpus giảm vẫn cần bàn luận. Std hai seed chỉ mô tả biến thiên, chưa chứng minh ý nghĩa thống kê, non-inferiority hay tổng quát hóa sang corpus mới. Validation đã được sử dụng nhiều lần nên kết luận vẫn giới hạn. Không tự động chốt frontend/teacher.

NNLS vẫn dùng roll-on 0; feature Billboard chính thức ghi 1% rolloff. Lượt này chưa giải quyết tương thích đó. SECD/isolated-guitar vẫn chỉ nằm trong [kế hoạch dự trù](F_AUXILIARY_DATA_PLAN-VIE.md); student supervision tiếp tục để sau.

## Bằng chứng kiểm tra local

[Báo cáo setup](../../reports/baselines/frontend-comparison/repeat-setup-verification.json) ghi nhận **170 unit/regression tests qua**, gồm backward/decode BTC/TE-DS với chroma, seed/sampler/khởi tạo, thống kê delta ghép cặp, từ chối identity sai, inventory/hash ZIP và kích hoạt package trong kernel đang chạy. Test routing thực thi hàm `run_matrix` của b12 với subprocess giả lập; test ZIP dùng weight fixture. Kiểm tra tĩnh gồm **29 notebook và 38 config**. Đây là gate setup trước lượt Kaggle nay đã được import. Local không train lại; phần dưới audit matrix đã chạy.

## Kết quả GPU đã kiểm chứng — 7/12/2026

Đủ hai ZIP b12: results 191.221.588 bytes, weights 365.984.797 bytes. ZIP results có 2.161 members (2.160 file trong manifest); ZIP checkpoint có đúng 8 weights selected đầy đủ. Revision chạy trên Kaggle: `3507e7d8d8c9d57986b8cdd80942c3a0850bfbf1`. Lượt review này không train, chọn lại checkpoint, thêm corpus hay làm student.

### Delta Tetrads selected theo seed

Đơn vị là **điểm phần trăm**, tính chroma trừ CQT. Seed 20261119 lấy từ b11 đã audit, không chạy lại.

| Teacher / corpus | 20261119 lịch sử | 20261120 mới | 20261121 mới | Mean ± sample std ba seed | Số seed tăng |
|---|---:|---:|---:|---:|---:|
| F / GuitarSet | +2,674 | +3,382 | +2,048 | +2,701 ± 0,668 | 3/3 |
| F / SWD | +4,482 | +7,987 | +6,623 | +6,364 ± 1,767 | 3/3 |
| E / GuitarSet | +2,590 | −0,097 | +2,429 | +1,641 ± 1,507 | 2/3 |
| E / SWD | +2,242 | +1,513 | −0,778 | +0,992 ± 1,576 | 2/3 |

Mean Tetrads selected ba seed: F/GuitarSet **23,01 → 25,71%**, F/SWD **46,97 → 53,33%**, E/GuitarSet **8,68 → 10,32%**, E/SWD **16,14 → 17,14%**. Nếu trung bình đều hai corpus tại mỗi seed, delta là **F +4,533 ± 1,067**, **E +1,317 ± 0,954** điểm. Trung bình hai corpus tăng ở cả ba seed, nhưng không đồng nghĩa từng corpus đều tăng ở từng seed.

Chỉ xét hai seed **mới**, F tăng trung bình +2,715/+7,305 điểm, E +1,166/+0,367 điểm trên GuitarSet/SWD. Vì vậy cần nhìn rõ lợi ích E ở lượt mới khá nhỏ; không để seed lịch sử có mức tăng lớn hơn che mất biến thiên. Đã tính lại summary hai seed từ các endpoint được chấm độc lập và khớp file xuất. [Bảng tổng hợp](../../reports/baselines/frontend-comparison/repeat-comparison.json) tách riêng new-only và combined, đồng thời lưu Root/MajMin/Triads.

F chọn update 1.800 cho cả CQT/chroma ở seed 20261120, update 2.000 ở seed 20261121. E chọn terminal 1.800 ở cả hai seed/điều kiện. Delta F terminal vẫn dương trên từng corpus/seed; mean ba seed +2,558 GuitarSet / +6,860 SWD điểm. E selected và terminal trùng nhau.

### Những hạn chế còn giữ lại

- **Lợi ích recognition của F lặp lại trên mixture/split hiện tại.** Segmentation vẫn có đánh đổi: GuitarSet tăng từ 1.589 lên 1.783 segment ở seed 20261120 và 1.687 lên 1.777 ở seed 20261121, so với 736 segment tham chiếu. Overseg score giảm, underseg score tăng. SWD có overseg thay đổi theo seed. Không kết luận segmentation tốt hơn trên mọi mặt.
- **Lợi ích theo từng corpus của E chưa nhất quán; điểm tuyệt đối còn thấp.** Trên GuitarSet, tỷ lệ thời lượng dự đoán X đổi 78,15 → 67,15% và 70,33 → 51,03%; SWD tăng 10,86 → 15,60% và 10,69 → 17,44%. E/chroma chỉ dự đoán 234/281 segment GuitarSet so với 736 tham chiếu; SWD 351/347 so với 812. Tất cả crop E selected đầy đủ mới đều kết thúc không forced stop; EOS tự nhiên không chứng minh boundary/chord đúng.
- Chưa giải quyết chord hiếm/non-triad. Ví dụ min7 duration-conditioned Tetrads của chroma vẫn bằng 0 ở các lượt F/E mới trên cả hai corpus. Không nhầm metric theo thời lượng này với event macro recall hay precision/coverage.
- Ba seed chỉ mô tả biến thiên trên development validation đã dùng nhiều lần. Các bản thu chung player/progression/composition nên win theo bản thu và std không phải bằng chứng thống kê độc lập, non-inferiority hay benchmark khớp bài báo. Train mixture rồi chấm riêng chưa thay thế đối chứng train từng corpus. Chưa giải quyết rolloff NNLS/Billboard.

**Kết luận:** có cơ sở mạnh hơn để ưu tiên chroma làm ứng viên frontend của F trong recipe hiện tại. Với E, chỉ có mean trung bình hai corpus dương nhẹ; chưa chốt ưu thế đồng đều theo corpus hay một event teacher đủ mạnh. Không tự động chốt cặp teacher, thêm auxiliary dataset hoặc bắt đầu KD. Nếu điều tra E tiếp, cần khoanh vùng recognition thấp/undersegmentation trong budget hiện tại; review này chưa xác định nguyên nhân do architecture hay optimizer.

### Bằng chứng và tái lập

[Audit seed 20261120](../../reports/baselines/frontend-comparison/repeat-seed20261120-verification.json) và [audit seed 20261121](../../reports/baselines/frontend-comparison/repeat-seed20261121-verification.json) qua CRC/manifest/weights, snapshot Git source/config, tổng **32 stage profile/train** và **64 endpoint chấm lại độc lập**. Đã kiểm tra chọn earliest-best, hash state và chiều đầu vào checkpoint, backbone khởi tạo ghép cặp, raw reference, LR, sampling hash và exposure. Có 24 weights terminal/smoke được chủ động không xuất; không thiếu weights selected. Không chấm player-04 bảo vệ.

Hai seed mới có cùng input/runtime, backbone khởi tạo khác nhau. Metadata sau parse, chuẩn hóa train, frame target, crop roster, raw reference và hash feature khớp seed lịch sử. Riêng file metadata native F/GuitarSet có byte serialization khác nên SHA và trường identity NNLS tương ứng khác; nội dung JSON sau parse và hash feature vẫn giống. Kiểm tra đối chiếu đúng digest riêng của từng archive, không bắt JSON có byte khác phải cùng SHA. Source production duy nhất thay đổi từ b11 là orchestration seed frontend; model, extractor và optimizer giữ nguyên.

Lệnh audit, tổng hợp và điều kiện forward replay được ghi ở cuối [bản tiếng Anh](FRONTEND_REPEAT_INSTRUCTION.md#imported-gpu-result--7-december-2026). Dùng lại feature validation đã tái tạo/kiểm chứng, có đối chiếu provenance; không fit lại normalization hay trích xuất lại dữ liệu train.

Đã hoàn tất forward replay cho [seed 20261120](../../reports/baselines/frontend-comparison/repeat-seed20261120-checkpoint-replay.json) và [seed 20261121](../../reports/baselines/frontend-comparison/repeat-seed20261121-checkpoint-replay.json): đủ **8 weights selected**, khớp **147.060 quyết định frame** và **664 chuỗi token crop E/cờ forced-stop**, **không có prediction thay đổi**. Metric F chấm lại không đổi, state model không đổi sau inference. Sai số logit F lớn nhất khoảng 0,000353 cho CQT và 0,00000954 cho chroma; không gọi đây là khớp bitwise mọi số/feature trên mọi runtime. Hai checkpoint CQT-E mới đều được decode thật, không dùng replay B2 lịch sử thay thế.

Lệnh tái lập và điều kiện cache validation/source E được ghi ở cuối bản tiếng Anh. Summarizer kiểm tra và liên kết hai replay report khi đã có đủ. Review này giữ nguyên code production, config và notebook; kết quả setup 170 tests vẫn áp dụng, không phát sinh lượt train/regression không liên quan.

Bước tiếp theo được đồng ý ngày 7/12/2026: [B5 audit Billboard](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md) kiểm tra interface cả hai teacher và thử riêng recipe rollon 1 trên cả bản thu. Giữ nguyên thí nghiệm lịch sử này, không dùng điểm b12 làm control trực tiếp cho lượt đổi recipe/thêm data, chưa train model mới.
