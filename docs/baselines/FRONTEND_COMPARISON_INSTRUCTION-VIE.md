# B4: đối chiếu CQT và NNLS chroma cho F/E

[English](FRONTEND_COMPARISON_INSTRUCTION.md) · [Notebook b11](../../notebooks/baselines/b11_cqt_chroma_fe.ipynb)

## Mục đích và trạng thái

Thí nghiệm được thống nhất ngày **2026-12-06**: thử cả F và E với NNLS chroma 24 chiều trên đúng GuitarSet/SWD để có cơ sở đánh giá khả năng thêm Billboard sau này. Đây là nhánh mới sau [báo cáo teacher đã chốt](teacher-review/TEACHER_F_E_REPORT-VIE.md); chưa thay kết luận cũ, chưa triển khai student. **Kết quả GPU đã được kiểm chứng ngày 2026-12-07; xem mục kết quả bên dưới.** Kiểm tra local là bằng chứng pipeline, không phải điểm benchmark.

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

[Bản ghi máy](../../reports/baselines/frontend-comparison/setup-verification.json): 165 unit/regression tests qua, gồm sáu kiểm tra riêng cho frontend. Hai kiểm tra kích hoạt package trong kernel notebook qua; static check bao phủ 28 notebook và 37 config. Plugin tác giả và host đã giải nén chạy thật trên Ubuntu WSL, bootstrap chạy lại thành công. Prefix hai giây từ audio train GuitarSet/SWD tạo chroma 24D hữu hạn, không âm, phủ đủ lưới F. Probe hình dạng E padding prefix hai giây thành 25,6 giây tạo 257x24, lệch frame gần nhất tối đa 0,023175 giây. Kiểm tra backward/decode dùng đầy đủ model cũng qua. Đây là tương thích kỹ thuật, chưa phải accuracy. Đây là trạng thái tại thời điểm setup; mục kết quả bên dưới ghi nhận lượt Kaggle và kiểm chứng đã hoàn tất sau đó.


## Kết quả GPU đã kiểm chứng — 7 December 2026

Đã nhận đủ hai ZIP của b11, revision thực thi `362462da2f5fc62676580b6607bd7737ba5ee337`. Giữ đúng seed **20261119**, model F/E khởi tạo mới, train hỗn hợp GuitarSet/SWD 50–50, budget và selector đã định. Không thêm early stopping, corpus phụ, student, gold prefix hoặc đánh giá trên GuitarSet player 04 được giữ lại.

### Checkpoint được chọn

Tetrads theo thời lượng trên reference gốc, đơn vị %. Delta là chroma trừ CQT, tính trước khi làm tròn.

| Teacher | Corpus validation | CQT | NNLS chroma | Delta (điểm %) |
|---|---|---:|---:|---:|
| F / BTC | GuitarSet | 23,44 | 26,12 | +2,67 |
| F / BTC | SWD | 48,58 | 53,06 | +4,48 |
| E / TE-DS | GuitarSet | 8,33 | 10,92 | +2,59 |
| E / TE-DS | SWD | 16,46 | 18,70 | +2,24 |

Trung bình đều hai corpus: **F 36,01 → 39,59% (+3,58 điểm)**; **E 12,39 → 14,81% (+2,42 điểm)**. Đây không phải gộp toàn bộ thời lượng hoặc trung bình đều từng bài. Root/MajMin/Triads cũng tăng ở cả bốn đối chiếu; số đầy đủ nằm trong [comparison.json](../../reports/baselines/frontend-comparison/comparison.json). Mỗi metric có thể có tập reference đủ điều kiện chấm khác nhau.

Hai F cùng chọn update **1.800/2.000** theo Tetrads validation trung bình hai corpus. Hai E cùng chọn **1.800/1.800** theo token CE: CQT 2,399636; chroma 2,378126. E selected trùng terminal. F terminal vẫn tăng Tetrads **+2,70 / +5,23 điểm** trên GuitarSet/SWD, nên lợi ích không chỉ xuất hiện ở checkpoint selected.

### Điểm tiến bộ và hạn chế

- F cải thiện ở major/minor và dominant seventh thông thường; nhiều quality ít support vẫn có recall bằng 0. Không phải mọi quality đều tăng: min7 của GuitarSet giảm từ khoảng 1,02% xuống 0. Chưa có bằng chứng giải quyết được chord hiếm.
- F phân mảnh nhiều hơn: GuitarSet **1.673 → 1.885** segment dự đoán, so với 736 reference; SWD **1.092 → 1.197**, so với 812. Điểm overseg giảm trong khi underseg tăng trên cả hai corpus. Đây đều là score mà cao hơn tốt hơn: ít bỏ sót chuyển chord hơn nhưng cũng sinh thêm phân mảnh. Tetrads tăng không đồng nghĩa segmentation tốt hơn mọi mặt.
- E vẫn yếu hơn F rõ rệt. GuitarSet có **151 → 281** segment, vẫn thiếu nhiều so với 736 reference; thời lượng dự đoán X giảm **76,70 → 57,55%** nhưng còn cao. Trên SWD, thời lượng X lại tăng **5,63 → 10,72%**, và Tetrads riêng nhãn minor giảm khoảng **23,90 → 15,13%** dù tổng điểm tăng. Cả hai E đều kết thúc tự nhiên đủ 100 crop GuitarSet/66 crop SWD, không forced stop.
- Số recording có Tetrads tăng/giảm/hòa: F GuitarSet **26/12/22**, SWD **8/2/0**; E GuitarSet **12/4/44**, SWD **6/4/0**. Chỉ dùng mô tả; các bản thu có chung player/progression/composition nên không coi là mẫu thống kê độc lập.

### Đã kiểm tra những gì?

[Audit artifact/protocol](../../reports/baselines/frontend-comparison/result-verification.json) kiểm tra CRC, 1.129 file theo export manifest, bốn checkpoint selected, snapshot source/config, liên kết profile/train của **16 stage**, budget và cách chọn earliest-best. Cặp CQT/chroma khớp LR, hash sampling, exposure mẫu/supervised units và hash khởi tạo backbone/decoder chung. Reference và split khớp; metadata normalization chỉ ra fit từ train. Chưa tính lại mean/std từ toàn bộ chroma train thô.

Đã tính lại độc lập **32 bộ điểm**, bao gồm smoke/full và selected/terminal, đối chiếu F argmax/CSV event, E token/LAB và điểm theo bài/quality. Có 12 file weight terminal/smoke được chủ ý loại khỏi export; bốn checkpoint full selected đã có đủ để replay.

[CPU replay](../../reports/baselines/frontend-comparison/checkpoint-replay.json): mỗi F khớp toàn bộ **36.765 dự đoán frame**, không đổi metric; E/chroma khớp **166 chuỗi token** và forced-stop flag. E/CQT trùng checkpoint, hash cache CQT/reference và 150 file đầu ra selected/terminal với control B2 đã kiểm chứng; tái sử dụng bằng chứng CPU trước đó khớp đủ 166 crop. Inference không đổi state model. Không tuyên bố logits/feature giống từng bit giữa mọi môi trường.

Chỉ trích xuất lại audio validation bằng công cụ NNLS đã ghim. Feature E GuitarSet khớp 100/100 hash NPY, E SWD khớp 1/66, còn NPZ F không khớp byte-for-byte do các khác biệt runtime/resampling/container có thể xảy ra. Hash host/plugin/transform thực tế khớp metadata. Dù vậy, toàn bộ quyết định decode và điểm replay đều khớp. Đây là replay quyết định dưới runtime local đã ghi nhận, không chứng minh feature giống từng bit trên mọi nền tảng.

E/CQT tái hiện B2 chính xác. F/CQT không giống từng bit với B2 nhưng chênh Tetrads selected chỉ **+0,003883 / +0,006616 điểm**. Các delta CQT–chroma dùng control mới trong b11; chưa xác lập nguyên nhân chính xác của sai khác số nhỏ giữa hai lượt F.

### Chi phí và quyết định

Thời gian GPU train đã gồm validation/endpoint: F CQT/chroma khoảng **375,86 / 376,08 giây**; E **722,34 / 726,15 giây**. Peak CUDA tương ứng **428,89 / 427,13 MiB** và **639,65 / 637,76 MiB**. Số parameter: F 3.036.842 / 3.021.482; E 21.377.089 / 21.315.409. Chưa tính riêng thời gian chuẩn bị cache, nên không kết luận pipeline chroma chạy nhanh hơn đầu-cuối.

**Chroma là ứng viên đáng xác nhận thêm seed, chưa chốt thay toàn bộ CQT.** Đây là một seed trên development validation đã dùng nhiều lần, train mixture rồi chấm riêng hai corpus. Chưa phải kiểm định non-inferiority, train riêng từng corpus, benchmark khớp bài báo, hoặc bằng chứng cải thiện agreement/KD. Thay đổi bao gồm cả extractor/normalization/lớp đầu vào, không chỉ bỏ octave.

Nếu sau này thêm Billboard, cần thống nhất cấu hình extractor: lượt này dùng roll-on mặc định 0; [feature Billboard chính thức](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/) ghi rolloff 1%. Cùng 24 chiều chưa bảo đảm cùng recipe.

Sau khi người dùng đồng ý, đã chuẩn bị [b12 xác nhận seed ghép cặp](FRONTEND_REPEAT_INSTRUCTION-VIE.md) với seed 20261120/20261121; nay đã nhận ZIP, audit và chấm lại. Phân tích ba seed xác nhận lợi ích recognition lặp lại cho F; E vẫn biến động theo corpus. Giữ nguyên notebook/config b11 lịch sử. [SECD/isolated guitar](F_AUXILIARY_DATA_PLAN-VIE.md) vẫn chỉ là kế hoạch trong docs. Báo cáo teacher trước thuyết trình được giữ làm snapshot lịch sử. Lượt review này không tự khởi động train mới.

Các lệnh audit/replay và điều kiện môi trường được ghi ở cuối [bản tiếng Anh](FRONTEND_COMPARISON_INSTRUCTION.md#verified-gpu-result--7-december-2026).
