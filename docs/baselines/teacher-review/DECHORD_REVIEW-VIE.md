# DeChord: tham khảo sản phẩm và nguồn model

Review ngày 8/12/2026. [Bản tiếng Anh](DECHORD_REVIEW.md). [Provenance đã pin](../../../reports/baselines/teacher-review/dechord-source-review.json). **Chỉ đọc code/docs:** chưa chạy app, nghe thử, cài dependency/model, train hay benchmark accuracy.

## Kết luận cho project

DeChord phù hợp làm **tham khảo sản phẩm song → practice** và dẫn tới một recognizer decomposition có nguồn nghiên cứu rõ. Nên học interface/UX; giữ câu hỏi hai teacher–student của mình thành nghiên cứu có đối chứng riêng. Review này chưa chứng minh DeChord chính xác hơn hệ thống mình, cần teacher thứ ba, hoặc F/E hiện tại đủ nhãn cho vocabulary lớn hơn.

Phiên bản: DeChord `aaca21a10a67088a761b75c54f5ab217e9e984df`; lv-chordia tag v1.1.0 `990f00177029f043be24478f867005a52c6c304e` (cũng được ghi trong verification DeChord); source nghiên cứu gốc `481f4ce703f8822b99f4037e9104ba1760e21ea3`. Dependency DeChord là khoảng `lv-chordia>=1,<2`, chưa pin một bản. Adapter dùng session giữ model nếu bản cài hỗ trợ, nếu không gọi API một lần. Không tự coi upstream master mới là đúng package đã cài.

## Model thật sự nằm ở đâu?

| Tầng | Code quan sát được | Ý nghĩa |
|---|---|---|
| App DeChord | React/TypeScript + Python backend local, desktop Tauri; PyQt cũ giữ riêng | Mô tả repo PyQt cũ chưa phản ánh hết code hiện tại |
| Engine ưu tiên | `LvChordiaEngine` gọi lv-chordia pretrained | Chủ yếu tích hợp inference/sản phẩm, không phải pipeline train teacher/student |
| Engine thay thế | madmom CNN feature processor → CRF | Recognizer riêng, phạm vi major/minor/N khác engine lớn |
| Output hòa âm | Label có thời gian rồi parse ra root, quality, notes, intervals, bass | Các field parse không phải từng neural probability đã được đo/calibrate độc lập |

Nguồn: [adapter engine](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/engines/chord.py), [requirements](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/requirements-analysis.txt), [data model](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/domain/models.py), [madmom](https://github.com/CPJKU/madmom/blob/main/madmom/features/chords.py). Adapter thông thường không cung cấp model confidence, field để nullable; không biến trạng thái analysis thành công hay label parse thành target confidence 0,9.

Đường inference lv-chordia đã pin: **audio → CQT rộng → CNN + BiLSTM → sáu nhóm probability thành phần → trung bình năm mạng pretrained → HMM có chord dictionary → label và thời gian**. Extractor tạo 288 bin để hỗ trợ pitch-shift; mạng lấy lát giữa 252 bin. Không phải NNLS24 hiện tại hay CQT144 của nhánh cũ, cũng không phải cặp frame/event. Trung bình năm model lúc inference không phải KD vào student. [Inference](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/chord_recognition.py), [network](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/chordnet_ismir_naive.py), [extractor](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/extractors/cqt.py).

Các yếu tố âm nhạc gồm Root, Triad, Bass, Seventh, Ninth, Eleventh, Thirteenth. Mạng gộp **Root + Triad** trong nhóm categorical đầu; còn lại Bass/7/9/11/13. Vì vậy bảy yếu tố không đồng nghĩa bảy head độc lập. Biểu diễn gốc rất gần phương án dự trù người dùng đã đề xuất; phải ghi nhận decomposition là prior art. Package còn class loss để tương thích, nhưng đường live chỉ load weights, không chạy dataset/optimizer để train. [Entry train gốc](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition/blob/481f4ce703f8822b99f4037e9104ba1760e21ea3/chordnet_ismir_naive.py).

Paper gốc dùng 1.217 bài Isophonics/Billboard/MARL, five-fold 60/20/20, input mạng 252 bin, shift −5…+6, multitask và thử reweight. Đó là thí nghiệm gốc, chưa tái lập tại đây và không phải DeChord train. [Paper §§3–4](https://archives.ismir.net/ismir2019/paper/000078.pdf). Muốn train lại phải audit flag/variant source gốc, không chép một command rồi coi là đúng paper. Không lấy phần trăm quảng bá xấp xỉ làm benchmark của project.

Dictionary được chọn cũng quan trọng: `submission` đã pin chứa 25 template khác N trước khi transpose theo root; decoder mở rộng rồi deduplicate tuple. Không dựa số vocabulary xấp xỉ trong README hoặc coi giống task 14-quality của mình. `full` lớn hơn chưa chứng minh mọi chord đều được học tốt. [Dictionary](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/data/submission_chord_list.txt), [decoder](https://github.com/openmirlab/lv-chordia/blob/990f00177029f043be24478f867005a52c6c304e/lv_chordia/extractors/xhmm_ismir.py).

## Nên học UX/UI nào?

| Hành vi | Phù hợp mục tiêu cả bài hát | Ưu tiên |
|---|---|---|
| Import recording, trạng thái queued/analyzing/completed/failed rõ | Tách recognition nặng khỏi playback, hiển thị lỗi thật | Interface đầu tiên |
| Timeline theo giây, chord hiện tại/sắp tới, seek và loop A–B | Chuẩn bị và lặp chuyển chord; đồng bộ bằng clock audio thật | Interface đầu tiên |
| Tempo/pitch độc lập, label transpose/export nhất quán | Tập chậm không tự đổi tone; tách phân tích gốc với arrangement hiển thị | Sau player cơ bản |
| Sửa chord theo interval nhưng giữ raw prediction | Correction và provenance; không tự coi edit là nhãn train đúng | Follow-up sớm |
| Voicing/capo/sơ đồ nhạc cụ | Chuyển hòa âm sang cách chơi; shape chọn để đánh khác bass/nhạc cụ đã detect | Sau label/timing |
| Lyrics/widget/layout/desktop packaging | Tiện sản phẩm nhưng không chứng minh model tốt | Để sau vòng practice cơ bản |

Nguồn: [timeline](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/timeline/Timeline.tsx), [playback](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/playback/usePlayback.ts), [types frontend](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/types/music.ts), [ràng buộc guitar](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/frontend/src/features/guitar/model/guitar.ts).

Điểm nên học là adapter inference trả segment `start/end/label/source` theo thời gian tuyệt đối, độc lập UI. Student tương lai có thể thực hiện interface đó; app triển khai không nhất thiết chạy cả F/E. Giữ identity model/preprocessing, raw/edit/display label, X khác N, confidence tùy chọn và thành phần thật sự được hỗ trợ. Bass không được ước lượng thì để không có, không bịa bằng root.

DeChord mặc định context cả bài; mode progressive dùng context chồng lấn rồi trim theo thời gian tuyệt đối. Có liên quan lỗi crop seam của mình, nhưng là recipe inference khác cần đối chứng. Mode batch còn xóa N ngắn đầu cửa sổ và kéo dài chord tiếp theo; không chép vào scorer hay xóa im lặng thật âm thầm. [Orchestration](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/backend/services/analysis_service.py). Có BPM chưa đủ tạo beat/bar thật. Code UI và smoke bằng tín hiệu tạo sẵn chưa chứng minh chất lượng âm thanh/phân tích bài hát.

## Ảnh hưởng tới hai teacher và student

Trục nghiên cứu vẫn là **annotation thật + teacher frame F + teacher event E → một student**, so với supervised-only và ordinary KD với cùng student/data/budget. DeChord tích hợp recognizer/ensemble để thành sản phẩm; đường đã review chưa trả lời câu hỏi supervision frame/event có chọn lọc của mình. Không nhận novelty cho player hợp âm, ensemble averaging hay biểu diễn bảy yếu tố; cũng chưa khẳng định KD của mình mới/có lợi khi thiếu related-work/experiment có đối chứng.

Vocabulary BTC và token Root/Quality TE-DS hiện tại không cung cấp nhãn Bass/9/11/13. Chỉ dùng được thành phần có trong output thật. Nếu mở vocabulary student, thành phần teacher không có phải mask/unknown, không gán giả là vắng mặt. Diagnostic E với gold prefix không phải soft target dùng khi triển khai; phải căn event free-running vào frame với timing/eligibility rõ trước KD. Tone suy từ label UI cũng không phải soft distribution. Đổi head/vocab/decoder/KD cùng lúc sẽ làm lẫn tác dụng.

Thứ tự đề xuất:

1. Ghi lại pattern sản phẩm và interface output, chưa code app trong review này.
2. Giữ **audit reliability/complementarity Billboard B13** là tác vụ nghiên cứu kế tiếp.
3. Để **external reference lv-chordia đã pin** và **ablation biểu diễn component** thành hai nghiên cứu sau, không tự thay teacher hay thêm teacher thứ ba.

Model ngoài cần CQT native từ audio; NNLS24 Billboard không thể tái tạo input đó. Clone DeChord không đem về audio 1.217 bài. Ensemble pretrained có lịch sử train chứa Billboard: phải kiểm track/version/fold overlap trước khi coi điểm Billboard là unseen. So sau này phải dùng cùng raw reference, projection vocabulary, timing và metric, đồng thời ghi lợi thế pretrained-data và chi phí ensemble. Demo định tính không phải benchmark.

Code project có [MIT](https://github.com/chinmaykrishnroy/DeChord/blob/aaca21a10a67088a761b75c54f5ab217e9e984df/LICENSE); nếu tái dùng code giữ notice và xét dependency/model/sample riêng. Review này không copy code/asset vào implementation. Chỉ thêm docs/provenance; code teacher/student, dependency, dataset và notebook train giữ nguyên.
