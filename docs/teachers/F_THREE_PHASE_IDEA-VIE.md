# Ý tưởng: dạy F theo ba pha, từ dễ đến khó

[English](F_THREE_PHASE_IDEA.md)

**Trạng thái (01/01/2027): Ý TƯỞNG của PhatLavar. Chưa khóa, chưa được phép làm gì, chưa chạy gì.** Chỉ lên kế hoạch sau khi có kết quả cuối của [F-POP-v1](F_POP_V1-VIE.md). Trang này chưa định nhánh so sánh, seed, thời gian học, mức điểm, chi phí hay ngày tháng nào.

## Ý tưởng

F học giống một người mới học nhạc: **trước hết là từng hợp âm đơn, rồi đến nhạc do máy chơi, cuối cùng là bài hát thật.** Pha sau khó hơn pha trước, và mỗi pha hợp với những bộ dữ liệu khác nhau.

Chỉ thứ tự học thay đổi. Cấu trúc model, dữ liệu đầu vào NNLS24 và danh sách hợp âm vẫn giữ nguyên. Tên chung của cách học này là **curriculum learning**, tức học theo lộ trình từ dễ đến khó.

## Nằm ở đâu trong hình của báo cáo

```mermaid
flowchart TD
    subgraph NEW["Phần mới: ba pha của teacher F"]
        A["Pha 1: hợp âm đơn"] --> B["Pha 2: nhạc do máy chơi"] --> C["Pha 3: bài hát thật"]
    end
    C --> D["Chốt F, không dạy thêm"]
    subgraph OLD["Hình 5.5 trong báo cáo đã nộp, giữ nguyên"]
        E["F ghi hợp âm cho các bài hát"] --> G["Student học: giai đoạn 1, giai đoạn 2"]
    end
    D --> E
```

**"Pha" là của teacher (model thầy), "giai đoạn" là của student (model trò).** Báo cáo đã dùng "stage 1" và "stage 2" cho student, nên các bước của teacher có tên khác.

## Các bộ dữ liệu dự kiến (mới là đề xuất)

Vài tên hợp âm: `maj` là trưởng, `min` là thứ, `dim` là giảm; `7`, `maj7` và `min7` là các hợp âm bốn nốt.

| Pha | Bộ dữ liệu | Số giờ có nhãn | Có gì |
|---|---|---|---|
| 1 | jazznet | 6,10 | nhiều `7`, `maj7` và `min7`, một ít `dim`; tiếng piano do máy tạo |
| 1 | isolated-guitar-chords | 1,03 | chỉ `maj` và `min`; tiếng guitar thật |
| 2 | POP909-CL | 49,32 | bài pop Trung Quốc có thật, nhưng chỉ có bản ghi nốt (MIDI), còn âm thanh do máy tạo. Tùy vào F-POP-v1 |
| 3 | Billboard train | 19,3 | 367 bài hát thật |
| 3 | RWC-Pop | 6,03 | 93 bài F đang học; cả 100 bài có 6,78 giờ trước khi kiểm tra dữ liệu |
| 3 | GuitarSet | không ghi ở đây | 240 bản thu, người chơi 00 đến 03 |
| 3 | SWD | không ghi ở đây | 38 bản thu |

- **jazznet không chỉ có hợp âm đơn.** Trong 6.163 đoạn đã dùng, 1.471 đoạn là hợp âm đơn, còn 4.692 đoạn là chuỗi vài hợp âm ngắn ([receipt](../../reports/teachers/f-aux-v1/input-check.json)). Chưa quyết định đoạn nào thuộc pha 1.
- **Lúc đầu PhatLavar nêu AAM cho pha 2.** Bản đề xuất thay bằng POP909-CL. AAM chỉ có nhãn `maj` và `min`, và trong [F-AAM-v1](F_AAM_V1-VIE.md#train-28122026-no-useful-gain), F có AAM chỉ nhận ra 5,49% `min7`, còn nhánh đối chứng là 16,41%. Ở đó AAM được trộn chung với bài hát, không phải là một pha riêng.
- **Không dùng:** AAM và BPSD (đã thử, không nhận); SECD và JazzSAMBA (đang tạm gác). Các bài Billboard dev và test chỉ dùng để chấm điểm.

**Dữ liệu của student giữ như trong báo cáo:**

| Loại | Bài |
|---|---|
| Có nhãn | Billboard, GuitarSet và SWD: 645 bản thu |
| Chưa có nhãn | 146 bài Billboard `train_hidden`, không xem nhãn của chúng |
| Mới là phác thảo | FMA, trong [S2b](../student/S2B_SKETCH-VIE.md#31-nguồn-cc-ứng-viên-và-giấy-phép-url-do-phác-thảo-đọc-ngày-13122026); chưa tải, chưa được duyệt |

Bài chưa có nhãn phải là bài F chưa từng học.

**Phải thống nhất trước:** [phác thảo S2b](../student/S2B_SKETCH-VIE.md#5-đánh-giá) định để riêng một nửa trong 146 bài `train_hidden` làm bộ chấm điểm mới. Hai kế hoạch phải khớp nhau trước khi khóa bất kỳ kế hoạch nào.

## Những gì đã biết

- **Pha 1 rồi đến bài hát: chưa được xác nhận.** Trong [F-AUX-v2](F_AUX_V2-VIE.md#11-kết-quả-25122026), F học cả hai bộ của pha 1 trước. So với nhánh chỉ học bài hát với số lượt bằng nhau, F hơn 0,721 điểm, khoảng tin cậy [0,131; 1,400], trong khi cần 1,0. F nhận ra 19,68% hợp âm `7`, so với 8,81%. Khi đó phần học bài hát chỉ có 2.000 lượt, còn hiện nay là 8.000, nên mức lợi có thể nhỏ đi.
- **Pha 2 rồi đến pha 3:** [F-POP-v1](F_POP_V1-VIE.md) đang kiểm tra điều này và chờ chạy trên Kaggle.
- **Cả ba pha nối tiếp nhau:** chưa từng thử.

## Ý tưởng này phải chứng minh điều gì

Rằng chính **thứ tự học** có ích, không phải chỉ vì có thêm dữ liệu. Vì vậy cần so với một nhánh học đúng các dữ liệu đó, với số lượt bằng nhau, nhưng trộn chung ngay từ đầu.

## Khi nào làm, và phải quyết định gì trước

- **Nếu POP909-CL có ích trong F-POP-v1,** ý tưởng này đáng để lên kế hoạch. **Nếu không,** pha 2 mất bộ dữ liệu dự kiến và lý do để làm trở nên yếu.
- **Làm ý tưởng này là mở lại một luật.** Ngày 30/12/2026, PhatLavar đã chốt POP909-CL là [lần thử dữ liệu cuối cùng cho F](../baselines/F_AUXILIARY_DATA_PLAN-VIE.md#luật-dừng-cho-dữ-liệu-của-f-phatlavar-30122026). Chỉ PhatLavar mới mở lại được, bằng lời nói rõ ràng và có ghi lý do. **Việc này chưa được làm.**
- **Ý tưởng cũng liên quan đến [T10](T10_TEACHER_REPLACEMENT-VIE.md#7-các-kết-luận-có-thể-có).** Bản khóa của T10 ghi rằng không kết luận nào của nó dẫn đến việc dạy lại F, và chỉ cho mở các bài Billboard test thêm một lần.

## Vì sao đáng quan tâm nếu viết bài báo

PhatLavar muốn viết một bài báo về đặc trưng chroma và các bộ dữ liệu dễ tiếp cận.

### Công trình gần nhất đã có

Rowe và Tzanetakis, [Curriculum Learning for Imbalanced Classification in Large Vocabulary Automatic Chord Recognition](https://archives.ismir.net/ismir2021/paper/000073.pdf), ISMIR 2021. Phiên chính đã đọc phần tóm tắt, mục 1 đến 3 và đầu mục 4. **Chưa kiểm tra các bảng kết quả.** [Kho code](https://github.com/RLuke22/curriculum-learning-acr) của họ vẫn ghi là sẽ công bố code.

| | Bài báo 2021 | Ý tưởng của PhatLavar |
|---|---|---|
| Danh sách hợp âm | 170 hợp âm, giống F | 170 hợp âm |
| Dữ liệu đầu vào | CQT, một cách biểu diễn âm thanh khác | chroma NNLS24 |
| Bài nhạc | một bộ gồm 1.217 bản nhạc thật (Billboard, RWC-Pop, Isophonics, MARL) | nhiều nguồn khác nhau, mỗi pha một kiểu |
| Cái gì đi từ dễ đến khó | loại hợp âm: loại thường gặp trước, rồi tăng dần mức quan trọng của loại hiếm khi train | độ phức tạp của âm thanh: hợp âm đơn, nhạc do máy chơi, bài hát thật |

Các tác giả cho biết họ nhận ra loại hiếm tốt hơn các cách đã có.

- **Dùng curriculum learning để nhận diện hợp âm không phải là điều mới, và ta không được nói đó là mới.**
- **Phần có thể mới hẹp hơn:** thứ tự học các nguồn dữ liệu dễ tiếp cận, trên chroma. Bài báo không có bước riêng cho hợp âm đơn hay nhạc do máy chơi.
- **Phải trích dẫn bài báo này.** Cách tăng mức quan trọng của hợp âm hiếm là một phép so sánh hợp lý. Trang này chưa thiết kế phép so sánh nào.

### Những gì tìm được thêm

- **Một bài báo sớm hơn, [ISMIR 2011](https://archives.ismir.net/ismir2011/paper/000030.pdf):** xếp thứ tự bài hát theo độ dễ của nhãn lấy trên mạng. Mới chỉ đọc bản tóm tắt trong kết quả tìm kiếm. Bài báo 2021 viết rằng, theo các tác giả biết, McVicar và cộng sự 2011 là công trình duy nhất trước đó dùng curriculum learning để nhận diện hợp âm.
- **Lần tìm nhanh ngày 01/01/2027 chưa thấy ai dùng đúng ba pha này. Điều đó chưa chứng minh ý tưởng là mới.** Vẫn cần tìm kiếm đầy đủ.

## Quyền sử dụng

- **isolated-guitar-chords:** [trang của bộ này](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) ghi licence CC BY 4.0 và nói các bản thu được làm thủ công (xem ngày 01/01/2027). Hai câu hỏi công khai về quyền bản thu có trong [ghi chú của ta](../baselines/AUX_AUDIT_V2-VIE.md) nằm ở kho code chord-detector của tác giả: [câu hỏi 5](https://github.com/Severynson/chord-detector/issues/5) (còn mở) và [câu hỏi 6](https://github.com/Severynson/chord-detector/issues/6) (đã đóng), đều từ tháng 10/2026. Chúng hỏi tác giả có tự thu âm không, và CC BY 4.0 có áp dụng cho âm thanh không. **Cả hai chưa được trả lời** (0 bình luận, xem ngày 01/01/2027). PhatLavar chỉ dùng bộ này cho nghiên cứu. Quyết định F-AUX-D9 vẫn giữ: không phát tán lại, và kiểm tra lại trước khi công bố model. Phải ghi tên tác giả.
- **RWC-Pop:** CC BY-NC 4.0. Mọi F học bộ này, và mọi student của F đó, đều là phi thương mại.
