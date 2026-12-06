# B4: xác nhận CQT/chroma bằng các seed ghép cặp

[English](FRONTEND_REPEAT_INSTRUCTION.md) · [Notebook Kaggle b12](../../notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb)

## Mục tiêu và trạng thái

Chuẩn bị ngày 7/12/2026 sau khi [kiểm chứng b11](FRONTEND_COMPARISON_INSTRUCTION-VIE.md). Cần xem cải thiện khi đổi CQT → NNLS-24 có lặp lại với khởi tạo và chuỗi lấy mẫu khác không. **Chưa có kết quả GPU cho lượt mới.** Kiểm tra local chỉ xác nhận đường chạy, không phải accuracy.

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

[Báo cáo setup](../../reports/baselines/frontend-comparison/repeat-setup-verification.json) ghi nhận **170 unit/regression tests qua**, gồm backward/decode BTC/TE-DS với chroma, seed/sampler/khởi tạo, thống kê delta ghép cặp, từ chối identity sai, inventory/hash ZIP và kích hoạt package trong kernel đang chạy. Test routing thực thi hàm `run_matrix` của b12 với subprocess giả lập; test ZIP dùng weight fixture. Kiểm tra tĩnh gồm **29 notebook và 38 config**. Chưa chạy matrix b12 smoke/profile/export với toàn bộ corpus thật hay GPU repeats ở local; đó là bước tiếp theo trên Kaggle.
