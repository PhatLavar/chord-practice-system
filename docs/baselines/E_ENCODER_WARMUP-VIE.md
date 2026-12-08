# B20 — Warmup encoder E với ba corpus

[English](E_ENCODER_WARMUP.md) · [Notebook](../../notebooks/baselines/b20_e_encoder_warmup.ipynb) · [Kế hoạch cố định](../../configs/baselines/e-encoder-warmup.json) · [Code](../../src/acr/experiments/baselines/encoder_warmup.py)

Trạng thái ngày 08/12/2026: đã chuẩn bị protocol và bộ chạy; chưa có kết quả GPU đầy đủ. Theo yêu cầu, đây là một thử nghiệm E có giới hạn trước khi chuyển sang student. Giữ nguyên F.

## Vì sao thử hướng này

B14–B19 chưa chứng minh được một cải thiện đồng thời giải quyết vấn đề của E. Gói augmentation cố định làm giảm kết quả G/S; backoff nhãn và chỉnh EOS có đánh đổi; B18 cho thấy Root/Quality còn yếu ngay trên train khi đã cho lịch sử đúng. B19 chuẩn hóa loss theo nguồn tăng GuitarSet nhưng giảm SWD và không qua screen. Đây là bằng chứng trên development, không phải kết luận event-based nói chung không tốt.

Phần lớn các can thiệp sau B13 chỉ dùng GuitarSet/SWD. B13 đã dùng Billboard, nhưng E vẫn nhận dạng và bao phủ boundary yếu. Vì vậy thử cách học encoder trên cả ba corpus là hợp lý. E hiện đã có LayerNorm trước phép chiếu đầu vào; thêm chuẩn hóa scalar không phải một lời giải đã có bằng chứng.

[Bài báo §2.3](https://arxiv.org/html/2604.24386v1#S2.SS3) mô tả encoder pretraining bằng MSE giữa độ tương đồng embedding và độ tương đồng hợp âm. Trong khi đó, [mã `pre_train/modules.py` công khai](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/pre_train/modules.py) dùng cross-entropy phân loại chord theo frame. **B20 tham khảo hướng frame-CE của code công khai, không tái lập pretraining MSE hay điểm số trong bài báo.** Dùng chính encoder bốn lớp của E hiện tại để tránh chuyển nhầm trọng số từ encoder độc lập có cấu hình khác.

## Hai điều kiện mới từ đầu

| Giai đoạn | Đối chứng `sequence_prefix` | Ứng viên `frame_prefix` |
|---|---|---|
| Khởi tạo | Toàn bộ E mới, seed 20261119 | Cùng trạng thái ban đầu |
| Prefix 400 updates | CE chuỗi event, học toàn bộ model | CE chord theo frame, chỉ học encoder và head tạm 170 lớp |
| Chuyển giai đoạn | Bỏ Adam state, giữ trọng số | Bỏ head tạm và Adam state; giữ encoder, decoder chưa đổi |
| Giai đoạn chung 1.800 updates | CE chuỗi event, toàn bộ model | Cùng objective và lịch LR |
| Chọn checkpoint | Billboard dev token CE nhỏ nhất, lấy mốc sớm nhất nếu bằng; đo mỗi 100 updates | Cùng 18 cơ hội chọn |

Mỗi điều kiện chạy **2.200 updates, lấy mẫu 70.400 crops**: GuitarSet 17.600, SWD 17.600, Billboard 35.200. Tổng hai lượt full là **4.400 updates**, cộng hai profile độc lập mỗi profile một update. Smoke CPU riêng: một prefix update + hai sequence updates cho mỗi điều kiện. Không early stopping, không tự mở thêm seed.

Chỉ khớp **số crop và số update**, không khớp số token/frame giám sát, FLOPs hay thời gian. Đối chứng có thêm 400 updates học decoder; ứng viên chưa học decoder trong prefix. Loss trên frame không so trực tiếp với loss trên token. Log lưu thời gian, đơn vị giám sát và exposure. Head tạm thêm tham số lúc warmup nhưng bị bỏ khi inference.

Prefix dùng LR 1e-5. Giai đoạn chung reset Adam ở cả hai, LR 1e-5, giảm còn một nửa sau update 900 và một phần tư sau 1.350; betas (0.9, 0.98), eps 1e-9, weight decay 0. Sampler khởi động lại với cùng seed khi chuyển giai đoạn ở cả hai bên, nên đoạn đầu luồng crop được lặp lại có chủ đích. Đây là so sánh chiến lược huấn luyện hai giai đoạn, không tách riêng ảnh hưởng encoder khi decoder có cùng exposure.

## Data và representation giữ cố định

Dùng nguồn, admission, split và NNLS24 whole-record của B13: bass12 + treble12, A-first, rollon 1%, giá trị raw cho E. GuitarSet/SWD có audio để trích xuất; Billboard dùng feature/annotation chính thức, không khôi phục audio. Giữ toàn bộ roster đã nhận: GuitarSet 240/60 train/dev, SWD 38/10, Billboard 367/110 đại diện. Tỷ lệ **25/25/50 là tỷ lệ crop được lấy vào batch**, không phải chỉ giữ từng đó phần trăm dataset. Lấy mẫu đều có hoàn lại trong mỗi nguồn.

Hai điều kiện dùng chung tập crop train có event target hợp lệ theo policy strict. Nhãn frame lấy từ annotation gốc mỗi 0,1 giây: N=0, 168 chord hỗ trợ=1…168, X=169 cho OOV/khoảng trống. Phần thiếu feature, endpoint crop và padding được bỏ qua (-100), không gán thành N. Chỉ annotation train được tạo prefix target. Không thêm augmentation, backoff, source-normalized loss, EOS penalty, corpus mới hay sửa decoder. E cuối vẫn dự đoán 289 SPLIT tokens và tự dự đoán boundary.

Chọn checkpoint bằng Billboard vì ứng dụng hướng tới bài hát hoàn chỉnh. Điều này khác B13 chọn theo G/S: **đối chứng chính là `sequence_prefix` mới**, không lấy checkpoint B13 cũ làm đối chứng tương đương. GuitarSet/SWD kiểm tra khả năng chuyển miền. Các dev set đã được xem nhiều lần, không phải test độc lập hay phép tái lập benchmark công bố.

## Tiêu chí quyết định trước kết quả GPU

Lấy checkpoint được chọn của ứng viên trừ đối chứng mới:

1. Billboard raw-reference Tetrads tính theo thời lượng tăng ít nhất **1 điểm phần trăm**.
2. GuitarSet và SWD không nguồn nào giảm quá **1 điểm** Tetrads.
3. Billboard boundary F1 ở ±0,2 giây không giảm.

Vẫn báo cáo Root/MajMin/Triads/Tetrads, thời lượng reference hợp lệ, recall theo quality, token CE, update được chọn, terminal metrics và số boundary. Ghép boundary một-một theo thời gian trên timeline đã merge, bỏ đầu/cuối bài, giữ chuyển đổi N/X. Oversegmentation score cao riêng lẻ chưa đủ chứng minh timing tốt.

Đây là **screen thực dụng trên development**, không phải kiểm định thống kê. Không đạt: giữ kết quả âm, dừng nhánh E và sang [đối chứng student](../student/STUDENT_SUPERVISION_DRAFT-VIE.md), E vẫn tạm thời. Đạt: chạy xác nhận bằng các seed khớp nhau trước khi nâng E thành teacher chính thức, rồi đánh giá lại reliability/complementarity với F cố định. Đạt screen chưa chứng minh KD có ích. `screen_pass` của smoke không có ý nghĩa kết luận khoa học.

## Chạy trên Kaggle

1. Mở notebook B20, bật Internet và GPU, chạy các cell theo thứ tự. Không cần ZIP cũ trong Input.
2. Setup clone/pull repo, cài editable package và thêm `src` vào kernel đang chạy; kiểm tra TE-DS/NNLS đã pin và tải các raw input cũ từ nguồn chính thức.
3. Chuẩn bị smoke cache cho cả ba nguồn rồi chạy hai chuỗi prefix → profile → train. Smoke dùng topology thật nhưng ngân sách nhỏ và giới hạn decode ngắn.
4. Chuẩn bị full cache, chạy hai chuỗi GPU. Mỗi stage ở process/folder riêng. Chỉ tái dùng stage hoàn tất khi identity/hash khớp. Stage lỗi/dở dang được giữ lại và từ chối ghi đè; sau khi sửa nguyên nhân hãy đổi run tag.
5. Tải **cả hai** file `b20-e-encoder-warmup-seed20261119-results.zip` và `b20-e-encoder-warmup-seed20261119-results-checkpoints.zip`, thêm vào `runs/imports/` ở máy. ZIP đầu chứa log, comparison, timeline, snapshot code/config/metadata và hash; ZIP sau chứa hai checkpoint full được chọn. Không xuất audio, feature arrays, head tạm hay prefix weights.

Notebook tự chuẩn bị đầu vào trong session mới sau khi đã end session cũ. Không hứa trước thời gian GPU; đọc thời gian thực từ profile và log. Smoke CPU không chứng minh hội tụ hay lợi ích cho student.

## Sổ kiểm chứng và kết quả

[Bằng chứng setup](../../reports/baselines/e-encoder-warmup/setup-verification.json) ghi các kiểm tra local: nhãn frame, gradient microbatch, non-encoder không đổi, chuyển prefix chính xác, quota/luồng crop, selection, routing notebook và smoke topology thật trên ba cache hiện có. Kết quả recognition GPU đầy đủ và quyết định screen vẫn đang chờ.

Khi nhập kết quả, cập nhật ở đây và bản tiếng Anh; giữ nguyên tiêu chí ban đầu, ghi cả điều kiện thất bại và regression từng corpus.

Đã hoàn tất setup local: **41 test liên quan đều qua**, gồm mười test B20; **37 notebook** compile được và **44 config** qua kiểm tra tham chiếu tĩnh. Hai chuỗi smoke CPU topology thật hoàn tất đủ sáu stage: khớp khởi tạo/luồng crop, non-encoder của ứng viên không đổi trong prefix, chuyển trọng số chính xác, selection giai đoạn chung chỉ dùng Billboard. Receipt lưu hash và phạm vi; chưa suy ra kết quả GPU đầy đủ.
