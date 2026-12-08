# BTC / TE-DS: corpus trong paper và input thực sự tiếp cận được

Review ngày 8/12/2026. [Bản tiếng Anh](PAPER_DATA_ACCESS_REVIEW.md). Chỉ kiểm tra paper/source; chưa thu thập audio, tải feature, train, thay checkpoint hay tạo notebook.

## Kết luận và điều chỉnh

**BTC gốc dùng Isophonics + Robbie Williams + USPOP2002, không dùng Billboard.** Paper TE-DS nói dùng cùng bộ 471 bài như BTC. Điều đó không có nghĩa bản annotation công khai chứa audio hoặc CQT tác giả đã dùng. Không nhầm với thí nghiệm 1.217 bài có Billboard của model phía dưới lv-chordia/DeChord; xem [review riêng](DECHORD_REVIEW-VIE.md).

Đề xuất ưu tiên pretrained F trước đó cần bổ sung điều kiện tiếp cận input: chỉ là ứng viên cho bài có audio hoặc CQT tương thích đã kiểm chứng, chưa thay thế được nghiên cứu Billboard chỉ có feature. Giữ nguyên các đối chứng F/E chroma. Thiếu audio là vấn đề tiếp cận input, chưa chứng minh chroma hoặc event modeling không phù hợp.

## Từng paper thực sự dùng gì?

| Paper | Corpus được báo cáo | Input nghiên cứu |
|---|---|---|
| Park và cộng sự, BTC, ISMIR 2019, §4.1 | Isophonics 221 bài: Beatles 171, Carole King 12, Queen 20, Zweieck 18; Robbie Williams 65; USPOP2002 185. Tổng 471. | Audio thu thập riêng + nhãn có thời gian → CQT: audio 22.050 Hz, 144 bin / 24 bin mỗi octave từ C1, hop 2.048; cửa sổ 10 giây, chồng lấn 5 giây, log và normalization fit trên train. |
| Kim và Park, TE-DS, ICASSP 2026, §3.1 | Nói dùng cùng 471 bài pop như BTC; nguồn đã đọc chưa cung cấp manifest/alignment/fold đủ để kiểm chứng từng file giống nhau. | Audio + nhãn đã căn chỉnh → CQT: 44.100 Hz, 144 bin / 24 bin mỗi octave từ C1, hop 4.410; đoạn 25,6 giây, paper mô tả log scaling. |

Nguồn: [BTC §4.1](https://arxiv.org/pdf/1907.02698), [README BTC, Data](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/README.md#data), [loader ba nguồn của BTC](https://github.com/jayg996/BTC-ISMIR19/blob/2682317be668032e6e4b269ded36adaa2ad57df0/train.py), [TE-DS §3.1](https://arxiv.org/html/2604.24386v1#S3.SS1).

BTC ghi rõ tự lấy audio từ dịch vụ nhạc trực tuyến (ví dụ Melon), rồi dịch thời gian annotation để khớp độ lệch đầu bài. Đó là quy trình căn chỉnh họ báo cáo; không bảo đảm mọi bản thu đều sửa được bằng một offset. Khác edit, bản live, tempo hoặc đoạn cắt giữa bài có thể cần tìm đúng recording hoặc realignment nhiều đoạn. Nếu nhập audio sau này phải giữ nhãn gốc và metadata căn chỉnh riêng theo phiên bản. TE-DS mô tả cặp audio/nhãn đã căn chỉnh, nhưng nguồn đã đọc chưa xác nhận cách họ có audio hoặc việc phát hành nhãn/fold BTC đã chỉnh.

Cùng 144 chiều chưa đủ dùng chung frontend: sample rate, hop, cửa sổ, scaling và normalization khác nhau. YAML TE-DS là template, có cả flag log khác mô tả paper; không tự coi template là recipe tái lập paper hoàn chỉnh.

## Nguồn công khai cung cấp những gì?

| Nguồn | Đã xác minh ở nguồn công khai | Còn thiếu để dùng hệ thống CQT gốc |
|---|---|---|
| Isophonics | LAB hợp âm theo thời gian, các nhãn harmony/structure/beat; thông tin CD/catalogue xác định bản tham chiếu. | Tự có audio đúng recording. Chưa xác minh bundle CQT native BTC/TE-DS ở những trang đã kiểm tra. |
| Robbie Williams | Provider giới thiệu chord/key/beat annotation cho năm album; BTC dùng 65 bài. | Audio matching phải có riêng; chưa xác minh CQT phát hành. Web reader không mở được ZIP provider dẫn tới nên chưa audit toàn bộ file bên trong. |
| USPOP2002 chord subset | Repo MARL ghi 195 bản transcription LAB/SVL, danh sách bài và nói rõ không có audio; BTC dùng subset 185. | Có recording riêng. Link LabROSA lịch sử chưa chứng minh hiện tải audio thành công. Chưa xác minh CQT native. |
| McGill Billboard 2.0, để đối chiếu | Metadata/index, annotation/LAB, Chordino `bothchroma.csv` + tuning, Echo Nest feature; provider nói rõ không phân phối audio gốc. | Chroma đó khác CQT 144 bin của pretrained BTC; tải corpus này chưa đủ chạy trực tiếp checkpoint ấy. |

Nguồn provider: [Isophonics, phần annotation và Audio/CD](https://isophonics.net/content/reference-annotations.html), [Robbie Williams](https://ispl.deib.polimi.it/tools/), [README USPOP/RWC](https://github.com/tmc323/Chord-Annotations/blob/4b022ff5a95ff1d9ba1057ea4c982e45484d764f/README.txt), [Billboard Audio features](https://ddmal.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/).

Repo MARL còn có annotation RWC-Pop; không vì thế mà coi RWC-Pop thuộc thí nghiệm 471 bài của BTC. Tương tự, 195 nhãn USPOP công khai không có nghĩa BTC dùng cả 195. Giữ rõ nguồn và subset.

Provider Billboard nói có thể xem xét yêu cầu feature không đảo ngược được với chi phí tính toán hợp lý. Đây chỉ là khả năng hỏi thêm, chưa phải release CQT tương thích hay cam kết cung cấp. Review này chưa liên hệ ai.

## Có checkpoint không đồng nghĩa có dataset

BTC công bố checkpoint major/minor, large-vocabulary và code inference. **Không cần audio train gốc để nhận diện một bài mới**; cần audio của **bài muốn phân tích**, hoặc feature tương thích. Annotation cần khi train supervised/đánh giá, không bắt buộc để chỉ tạo prediction. Muốn pseudo-label cho một bài chỉ có feature vẫn cần teacher nhận đúng loại feature đó.

TE-DS có code `pre_train` / `full_train`, YAML và logic load checkpoint local. Ở commit `96f5d8c15eacff7da7f24eff61252393f205e5d6`, chưa xác minh được weights phát hành. `dataset_list: [pop]` chỉ là tên nhóm của loader local, không phải gói dataset tải được. Loader full-train tìm audio trong `audio/pop`, nhãn trong `label/chord/pop`; file `.pt` còn có thể là cache preprocessing, không phải weights. Chỉ có encoder pretrained cũng chưa đủ thành recognizer event hoàn chỉnh.

Code: [checkpoint BTC](https://github.com/jayg996/BTC-ISMIR19/tree/2682317be668032e6e4b269ded36adaa2ad57df0/test), [YAML TE-DS](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/hparams.yaml), [loader input TE-DS](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/dataset.py), [load checkpoint](https://github.com/KimLeekyung/ACR_seq2seq/blob/96f5d8c15eacff7da7f24eff61252393f205e5d6/full_train/run.py).

## Hệ quả cho project

- Giữ đối chứng chroma/Billboard là nghiên cứu miền bài hát hiện chạy được; hoàn tất audit reliability/complementarity B13 trước train mới.
- Pretrained BTC CQT là **external reference tùy chọn trên audio đã có** (hiện GuitarSet/SWD), chưa nâng cấp trực tiếp cho Billboard hay chứng minh chất lượng trên bài hát đa nhạc cụ. Không cần mua đủ 471 bài train gốc chỉ để chạy inference.
- Nếu có CQT tính sẵn đúng contract, có thể inference không cần audio gốc. Phải kiểm extractor, frequency grid, hop, time origin, log/scaling và normalization checkpoint; cùng số chiều chưa đủ. Không thể nói chung tái tạo CQT gốc từ chroma.
- Để kết luận audio bài hát mới → chord, sau này cần nhập audio đa nhạc cụ/annotation matching hoặc feature đã kiểm chứng theo protocol riêng; kiểm edition/alignment và overlap pretraining. Chroma giúp dùng Billboard có feature, nhưng không tự khiến Isophonics/USPOP/Robbie chỉ có annotation thành dữ liệu train được.

Review điều chỉnh điều kiện của đề xuất, không đổi weights, kết quả, vai trò corpus hoặc tiêu chí thành công. Chưa bắt đầu thí nghiệm teacher/student mới.


## Kiểm tra thêm: nguồn chroma tính sẵn — 8/12/2026

Review provider annotation phía trên không có nghĩa Isophonics/USPOP hoàn toàn không có chroma phát hành. Tìm rộng hơn đã thấy hai nguồn chính:

- [Practical Chord Recognition của Columbia ELEN E4896](https://www.ee.columbia.edu/~dpwe/e4896/practicals.html) giới thiệu `beatchromlabs.zip` (~8 MB), chroma và nhãn Beatles. [Notebook tạo dữ liệu](https://github.com/dpwe/elene4896/blob/49e64315b7cd0da45449835d6e73f868e9b4268e/prac10/e4896_beat_sync_chroma.ipynb) có output xử lý 180 ID, dùng beat ước lượng từ audio, gom `chroma_cqt` 12 chiều theo beat, rồi rút nhãn overlap nhiều nhất về 25 category, gộp N/X và mất chi tiết quality. Đây là subset Beatles, không phải toàn Isophonics, không phải NNLS24 hay CQT pretrained BTC. Muốn dùng task chi tiết phải đối chiếu LAB gốc riêng; nhãn đã rút gọn không khôi phục được seventh/chord hiếm hay boundary bên trong beat. Output notebook chưa phải inventory ZIP đã xác minh.
- [Dự án timbre/chroma LabROSA](https://www.labrosa.org/projects/timbrechroma/) giới thiệu `chromfeats.tgz` (~114 MB), chroma theo beat của subset 18 artist USPOP2002, ban đầu dùng cho artist identification. Chưa biết giao với 195 bài có nhãn MARL/185 bài BTC, đúng recording/timestamp hay coverage chord thực tế. Nhãn artist không phải annotation hợp âm.

Web reader đọc được trang nguồn và generator Beatles, nhưng không mở được hai archive binary. Chưa tải, kiểm hash/schema hay admit archive. Đây là hướng feature-access đáng kiểm tra, chưa phải corpus train sẵn. Feature trung bình theo beat có thể dùng trong thí nghiệm chroma riêng, nhưng không tái tạo CQT, bass chroma riêng hoặc chi tiết bên trong beat. Chưa thêm adapter, notebook hay train.
