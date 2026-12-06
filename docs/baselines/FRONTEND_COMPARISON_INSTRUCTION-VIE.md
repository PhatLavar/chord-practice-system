# B4: đối chiếu CQT và NNLS chroma cho F/E

[English](FRONTEND_COMPARISON_INSTRUCTION.md) · [Notebook b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb)

## Mục đích và trạng thái

Thí nghiệm được thống nhất ngày **2026-12-06**: thử cả F và E với NNLS chroma 24 chiều trên đúng GuitarSet/SWD để có cơ sở đánh giá khả năng thêm Billboard sau này. Đây là nhánh mới sau [báo cáo teacher đã chốt](teacher-review/TEACHER_F_E_REPORT-VIE.md); chưa thay kết luận cũ, chưa triển khai student. **Chưa có kết quả train GPU hoặc chênh lệch accuracy.** Kiểm tra local là bằng chứng pipeline, không phải điểm benchmark.

Mục tiêu sản phẩm vẫn là **audio → chord**: audio được trích xuất thành chroma rồi đưa vào mạng. Không bắt buộc phải dùng CQT mới nhận được audio.

## Bốn lượt train mới

| Teacher | Đối chứng | Biến thể | Update mỗi lượt | Global / microbatch |
|---|---|---|---:|---:|
| F: BTC 8 lớp, hidden 128, 4 heads | CQT 144 chiều | NNLS chroma 24 chiều | 2.000 | 16 / 16 |
| E: TE-DS 4 encoder + 4 decoder, hidden 512, 8 heads | CQT 144 chiều | NNLS chroma 24 chiều | 1.800 | 32 / 4 |

- Một seed ghép cặp: **20261119**; khởi tạo mới hoàn toàn, không dùng checkpoint đã train.
- Giữ [protocol mixture B2](B2_MIXTURE_INSTRUCTION.md): mỗi batch lấy đúng 50% GuitarSet và 50% SWD; lấy mẫu tự nhiên có hoàn lại trong mỗi corpus. Chưa augmentation, Billboard, student hoặc lượt gấp đôi budget.
- GuitarSet: player 00–03 train, 05 validation; không đọc player 04 được giữ lại. SWD: fold 0 chia theo composition, 38 train / 10 validation recordings; hai performance cùng composition ở cùng partition.
- Giữ nguyên nhãn, timestamp của từng family, crop, vocabulary, X/N, optimizer, lịch LR và cách đánh giá. F/E vẫn có context thời gian khác nhau như baseline cũ; so từng family với chính nó.
- Chroma chỉ đổi chiều đầu vào: projection của BTC; LayerNorm/projection đầu vào TE-DS. Giữ 170 logits của F và decoder event 289 token của E. Đây là baseline được thích nghi, không phải model tác giả nguyên trạng.
- Sao chép các tensor backbone/decoder cùng shape từ khởi tạo CQT sang khởi tạo chroma. Các tensor phụ thuộc đầu vào khác nhau; cùng seed không bảo đảm dropout/CUDA có quỹ đạo giống hệt.
- F chọn checkpoint theo Tetrads validation trung bình đều hai corpus; E theo token CE trung bình đều hai corpus, giữ checkpoint đầu tiên khi hòa. Báo cáo cả selected và terminal. **Không early stopping**, không đổi selector sau khi xem điểm.

Chạy lại CQT dưới cùng phần mềm để có đối chứng trực tiếp; điểm B2 cũ chỉ là ngữ cảnh. Lượt đầu này dùng hỗn hợp hai corpus và báo cáo riêng từng corpus; chưa phải train riêng từng nguồn hoặc five-fold.

## Trích xuất chroma và giữ thời gian

Dùng [NNLS Chroma chính thức](https://github.com/c4dm/nnls-chroma) tại commit `4c5f214a75cb354f8d8c933e161377c5b4d83713` qua Sonic Annotator 1.7. Archive host được ghim SHA-256; giải nén AppImage để không cần FUSE trên Kaggle. Build plugin từ source đã ghim; source/binary nằm trong `runs/external/`, không được đóng gói lên repo hoặc ZIP kết quả.

Lấy output `bothchroma` theo đúng thứ tự 24 bins bass/treble của plugin, sample rate 44.100 Hz, block 16.384, hop 2.048. Giữ mặc định tác giả: NNLS bật, global tuning, whitening 1, spectral shape 0,7, roll-on 0, normalization none. **Không dùng hợp âm Chordino dự đoán làm nhãn**, không nhân đôi chroma 12D và không gọi chroma gộp từ CQT là cùng bộ trích xuất này.

F trích xuất cả bản thu, chọn frame NNLS gần nhất với từng timestamp của CQT cũ. Fit một mean/std vô hướng từ train của hai corpus, riêng cho mỗi representation; validation dùng lại thống kê đã fit. Padding bằng 0 sau chuẩn hóa.

E giữ crop audio 25,6 giây và right-padding như CQT, trích xuất NNLS riêng từng crop, đưa về 257 timestamp cách nhau 0,1 giây. Dùng giá trị NNLS thô trước LayerNorm có sẵn; không thêm scalar normalization. Token target và thời lượng thật giữ nguyên. Inference tự sinh ranh giới/hợp âm, không nhận gold prefix hoặc gold event boundaries; mọi validation audio được decode, kể cả crop không tính được token CE.

Probe audio thật ở local phát hiện host/plugin bỏ một số frame cuối nếu thiếu padding phân tích. Vì vậy thêm một block zero (16.384 samples) khi trích xuất NNLS, rồi bỏ frame ngoài thời lượng đầu vào ban đầu. Không kéo dài annotation, sửa audio nguồn hoặc gán phần đuôi thành N. Ghi độ lệch tối đa khi chọn frame gần nhất và dừng nếu thiếu coverage thời gian. NNLS dùng cửa sổ phân tích và global tuning, nên đây là xử lý offline. Khác biệt gồm cả extractor, tuning và normalization, **không chỉ là giảm 144 xuống 24 chiều hoặc mất octave**.

[Harmony Transformer 2019, §4.1.1](https://archives.ismir.net/ismir2019/paper/000030.pdf) cung cấp tiền lệ dùng NNLS 24D. Thí nghiệm này vẫn dùng BTC/TE-DS, không tái lập HT; bài HT còn có bài toán major/minor/others/N khác vocabulary hiện tại. Ghi nhận Mauch và Dixon (ISMIR 2010), Cannam và cộng sự (JNMR 2010) cùng tác giả/phần mềm liên quan.

## Cách chạy Kaggle

1. Import bản **b11 mới nhất**, bật Internet và GPU, chạy cell theo thứ tự. Setup kích hoạt `src` trong kernel để tránh lỗi `No module named acr`.
2. Cài compiler/Vamp SDK trong session Kaggle, kiểm tra checksum công cụ, tải audio/annotation GuitarSet/SWD bằng helper cũ.
3. Tạo bốn cache CQT trong `data/processed/frontend-comparison/native/`; không sửa cache lịch sử để lách provenance.
4. Trích xuất chroma cho smoke rồi chạy bốn profile và bốn lượt train CPU hai update. Model đầy đủ nhưng giới hạn decode E tám token: kiểm tra luồng chạy, không đánh giá accuracy.
5. Trích xuất chroma đầy đủ rồi chạy bốn cặp profile/train GPU. Số update cố định như bảng, không đếm bằng epoch. Kiểm tra thời gian/bộ nhớ profile và giữ nguyên failure. Chỉ tái sử dụng stage hoàn tất khớp identity; stage lỗi/dở không bị ghi đè. Chưa có resume optimizer: giữ kết quả dở và dùng RUN_TAG mới nếu phải chạy lại.
6. Xem điểm selected/terminal riêng trên GuitarSet và SWD. Delta là **chroma trừ CQT, đơn vị điểm phần trăm**; chưa kết luận hướng nào tốt trước khi có số liệu.
7. Tải `b4-cqt-chroma-fe-seed20261119-results.zip` nhỏ để xem nhanh, đồng thời giữ `...-results-checkpoints.zip` chứa bốn checkpoint selected cho replay. Giữ Saved Version trên Kaggle đến khi review xong. Không export audio, cache feature, binary plugin hoặc source TE-DS bên ngoài.

NNLS là bước CPU nên lần chuẩn bị đầu có thể lâu dù đã bật GPU. Cache hợp lệ được dùng lại để không phải trích xuất mỗi lượt train; chi phí thực tế cần đo trên Kaggle.

## Cách đọc và quyết định tiếp

Đọc Root, MajMin, Triads, Tetrads theo thời lượng riêng từng corpus; coverage supported/OOV và per-quality. Với E, xem thêm segmentation, số event, tỷ lệ X và forced stop. Giữ selected update, CE, điểm terminal, thời gian, bộ nhớ; đối chiếu hash sampling, exposure, LR, timestamp/target và reference. CE giảm không tự động đồng nghĩa nhận biết tốt hơn.

Đây là một seed trên validation đã dùng nhiều lần. Nếu triển vọng, xác nhận seed trước khi thêm Billboard. Nếu E giảm mạnh, kiểm tra lỗi boundary/quality thay vì kết luận event-based không dùng được chroma. Nếu cả hai giảm, giữ CQT và cân nhắc nhánh đầu vào riêng. Không tự động chọn teacher mới hoặc bắt đầu student.

Code và config được liên kết trong [bản tiếng Anh](FRONTEND_COMPARISON_INSTRUCTION.md#implementation). Cập nhật cả hai bản khi có kết quả, phân biệt đề xuất, kiểm tra đã chạy và accuracy đo được.


## Bằng chứng local — 2026-12-06

[Bản ghi máy](../../reports/baselines/frontend-comparison/setup-verification.json): 165 unit/regression tests qua, gồm sáu kiểm tra riêng cho frontend. Hai kiểm tra kích hoạt package trong kernel notebook qua; static check bao phủ 28 notebook và 37 config. Plugin tác giả và host đã giải nén chạy thật trên Ubuntu WSL, bootstrap chạy lại thành công. Prefix hai giây từ audio train GuitarSet/SWD tạo chroma 24D hữu hạn, không âm, phủ đủ lưới F. Probe hình dạng E padding prefix hai giây thành 25,6 giây tạo 257x24, lệch frame gần nhất tối đa 0,023175 giây. Kiểm tra backward/decode dùng đầy đủ model cũng qua. Đây là tương thích kỹ thuật, chưa phải accuracy. Còn phải chạy Kaggle để chuẩn bị toàn bộ cache, chạy trọn matrix smoke/profile/export, train GPU và replay checkpoint.
