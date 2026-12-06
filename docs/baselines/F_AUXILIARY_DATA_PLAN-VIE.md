# Dự kiến bổ sung dữ liệu hợp âm cho teacher F

[English](F_AUXILIARY_DATA_PLAN.md)

**Trạng thái: chỉ ghi nhận ý tưởng; người dùng yêu cầu hoãn ngày 2026-12-06. Kết quả [notebook b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb) đã được kiểm chứng ngày 2026-12-07; xem cập nhật cuối tài liệu. Chưa triển khai admission, tải dataset, thêm code/config/notebook hoặc chạy train cho hướng này.**

## Câu hỏi và đối chứng dự kiến

Sau khi xem [B4 so sánh CQT/chroma](FRONTEND_COMPARISON_INSTRUCTION-VIE.md), cân nhắc kiểm tra việc thêm audio có nhãn chord từ SECD và isolated-guitar-chords có giúp F tốt hơn baseline GuitarSet/SWD không. Trong một lượt đối chứng phải giữ cố định frontend, architecture và recipe training. Ý tưởng này dành cho F, chưa mở rộng E hoặc student.

| Nhánh dự kiến | Dữ liệu train | Mục đích |
|---|---|---|
| Baseline | GuitarSet + SWD | Chạy đối chứng mới dưới cùng recipe |
| +SECD | Baseline + SECD | Đo tác động riêng của dữ liệu tổ hợp nhạc cụ dây |
| +Isolated guitar | Baseline + isolated-guitar-chords | Đo tác động riêng của chord guitar đơn |
| +Cả hai | Baseline + cả hai nguồn | Đo tác động khi kết hợp |

Đây là đề xuất, chưa phải lịch chạy. Điểm lịch sử chỉ là tham khảo; cần baseline mới cùng điều kiện. Chọn feature và thêm dataset là hai câu hỏi riêng: không đổi đồng thời rồi quy toàn bộ chênh lệch cho thêm data.

## Nguồn dữ liệu và giới hạn của nhãn

- [SECD](https://huggingface.co/datasets/ageroul/SECD): clip khoảng hai giây ghép từ các nốt nhạc cụ dây đã thu âm, có root/quality/inversion. Đây không phải ensemble chơi trực tiếp hoặc chuỗi chuyển chord tự nhiên. Cần kiểm tra mapping vocabulary và phần âm thanh có nhãn phù hợp. Nếu chia tập đánh giá phụ, phải xét trùng source-note giữa các clip; pool `train` trên HF không tự động là protocol đánh giá hoàn chỉnh.
- [Isolated guitar](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords): nhãn chord theo clip; card mô tả một người chơi/một guitar và có silence đầu clip. Không thể gán chord đó cho mọi frame, kể cả silence, khoảng ngừng quạt hoặc đuôi âm. Nhãn `Noise` chưa thể tự động đổi thành `N` của project. Cần kiểm tra grouping bản thu/session và trùng lặp; nguồn này riêng lẻ không chứng minh khả năng tổng quát sang người chơi mới.
- F có thể hưởng lợi, nhưng phải chốt frame mask có cơ sở hoặc loss phụ theo clip. Việc thêm loss/masking cũng là một thay đổi thí nghiệm cần ghi nhận.
- Đánh giá chính vẫn trên cùng các bản thu GuitarSet/SWD, báo cáo riêng từng corpus. Điểm clip phụ không đủ để kết luận chất lượng timeline/segmentation. Hai nguồn chưa được audit để nhận vào project.

## Những quyết định còn để mở

Chờ kết quả b11 trước khi chọn frontend. Sau đó mới audit mẫu nhỏ, nguồn dữ liệu, ý nghĩa nhãn, coverage vocabulary, timing/silence và overlap. Chốt trước sampling, loss/mask, seed/initialization ghép cặp, normalization, số update, checkpoint selection và metric chính. Không để pool clip lớn lấn át bản thu thật ngầm định.

Phân biệt thay thế mẫu trong batch cố định với tăng số update để thêm data. Trường hợp sau tăng cả compute, cần đối chứng chạy thêm dữ liệu gốc trước khi quy lợi ích cho độ đa dạng. Đọc Root/MajMin/Triads/Tetrads riêng từng corpus, per-quality/support, X/N và thời gian chạy. Ưu tiên chất lượng nhận dạng tổng thể; điểm chord hiếm không che lấp suy giảm chung. Nếu triển vọng mới lặp seed ghép cặp trước khi chọn làm recipe chính.

## Việc hiện tại

**Đối chứng b11 đã được kiểm chứng; hướng thêm dữ liệu vẫn chờ quyết định tiếp theo.** Chưa có kết quả từ hai nguồn phụ hoặc tỷ lệ sampling/budget đã chốt. Báo cáo teacher đã đóng và protocol b11 được giữ nguyên trong lúc chờ.


## Cập nhật trạng thái — 7 December 2026

[Kết quả b11 đã được kiểm chứng](FRONTEND_COMPARISON_INSTRUCTION-VIE.md#kết-quả-gpu-đã-kiểm-chứng--7-december-2026): chroma cải thiện nhận dạng tổng thể ở screen mixture một seed, nhưng E/chord ít mẫu và segmentation vẫn còn hạn chế. Đã hoàn tất bước chờ kết quả trước đó. Thí nghiệm dữ liệu phụ **vẫn hoãn, chỉ có trong docs**; không tự động triển khai, nhận dataset hoặc chạy train. Cân nhắc xác nhận seed ghép cặp trước khi mở lại thiết kế thêm data.
