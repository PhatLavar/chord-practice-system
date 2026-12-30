# AUX-AUDIT-v4: kiểm tra JazzSAMBA và BPSD v3 (`aux-audit-v4`)

[English](AUX_AUDIT_V4.md)

**Trạng thái (29/12/2026): đã chạy và đã được result-verifier kiểm tra bằng code riêng. BPSD v3 được nhận (ADMIT): vào danh sách chờ train chung sau này. JazzSAMBA chưa kết luận được (INCONCLUSIVE): chưa vào danh sách, nhưng cũng không bị loại.** Lần kiểm tra này không train gì. **Cập nhật ngày 30/12/2026:** BPSD đã được thử trong [F-MIX-v1](../teachers/F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd) và không được nhận cho F.

## Tóm tắt

F còn nghe thiếu hợp âm bốn nốt, gồm `7`, `min7` (hợp âm thứ có thêm nốt bảy) và `maj7` (hợp âm trưởng có thêm nốt bảy). Máy đã tự kiểm tra thêm hai dataset, không ai phải nghe. Có ba câu hỏi: nhãn hợp âm có khớp giờ với nhạc không, có đúng với các nốt không, và nốt thứ tư có thật sự được chơi không?

- **BPSD v3** (32 chương nhạc piano của Beethoven, mỗi chương có bốn bản thu cũ): **có.** Bộ này chủ yếu cho thêm hợp âm `7`.
- **JazzSAMBA** (74 bài jazz): **chưa chứng minh được.** Các nốt mà người chơi piano đã bấm chỉ xác nhận 60,6% số nhãn. Cần ít nhất 70% mới đạt, còn từ 50% trở xuống là không đạt.

**Được nhận không có nghĩa là BPSD sẽ giúp F.** AAM cũng từng được nhận mà không giúp được.

| Mục | Đường dẫn |
|---|---|
| Config | [aux-audit-v4.json](../../configs/auxaudit/aux-audit-v4.json) |
| Code | [v4_meters.py](../../src/acr/experiments/auxaudit/v4_meters.py), [v4_download.py](../../src/acr/experiments/auxaudit/v4_download.py), [v4_audit.py](../../src/acr/experiments/auxaudit/v4_audit.py), [v4_decide.py](../../src/acr/experiments/auxaudit/v4_decide.py); [jazzsamba.py](../../src/acr/data/auxaudit/jazzsamba.py), [bpsd.py](../../src/acr/data/auxaudit/bpsd.py), [played.py](../../src/acr/data/auxaudit/played.py) |
| Test | [test_aux_audit_v4.py](../../tests/test_aux_audit_v4.py), [test_aux_audit_v4_run.py](../../tests/test_aux_audit_v4_run.py); trước khi chạy: 55 file, 778 test, đều đạt, 1 test bỏ qua |
| Receipt | [reports/aux-audit-v4/](../../reports/aux-audit-v4); quyết định: [BPSD v3](../../reports/aux-audit-v4/bpsd/g-decision.json), [JazzSAMBA](../../reports/aux-audit-v4/jazzsamba/g-decision.json) |
| Commit | `c92fb86` (code và phần B, tag `exp/aux-audit-v4`), `9285d4d` (kết quả) |
| Dữ liệu, để riêng tư, Git bỏ qua | `data/raw/aux/jazzsamba-v1` (khoảng 2,4 GB), `data/raw/aux/bpsd-v3` (2,1 GB) |

## 1. Luật

LOCKED by PhatLavar ngày 29/12/2026, với các quyết định V4-D1 đến V4-D8 theo đề xuất, gồm cả hai lần tải ([nguyên văn, tiếng Anh](AUX_AUDIT_V4.md#appendix-a-locked-protocol-v4)). Tóm tắt:

- **Mỗi dataset có kết luận riêng.** Bốn bản thu của cùng một tác phẩm Beethoven chỉ tính là một.
- **Thử công cụ đo trước.** Cả 13 phép đo đều đạt trên nhạc mà dự án đã tin dùng, trước khi mở audio, file MIDI hay nốt nào của hai dataset ([receipt](../../reports/aux-audit-v4/b-meters.json)).
- **Độ đúng của nốt (P1):** đếm xem ở bao nhiêu phần trăm số hợp âm, nhãn ghi sẵn khớp hơn cùng loại hợp âm đó khi dời sang 11 nốt gốc khác. JazzSAMBA được chấm bằng các nốt người chơi piano đã bấm (70% là đạt, 50% là không đạt). BPSD được chấm bằng đúng loại dữ liệu mà F nhìn thấy (cần 80%).
- **Nốt thứ tư:** với mỗi loại, ít nhất 70% thời gian phải được xác nhận; từ 50% trở xuống là không đạt; ở giữa là chưa kết luận được. Loại nào không giữ thì khi train sẽ bỏ qua.
- **Bỏ ra từ đầu:** bài "Almost Like Being in Love" và "Autumn Leaves", vì có thể trùng với các bài test đang giữ kín, và một bản thu BPSD bị thiếu.

## 2. Kết quả

| | BPSD v3 | JazzSAMBA |
|---|---|---|
| **Kết luận** | **ADMIT (được nhận)** | **INCONCLUSIVE (chưa kết luận được)** |
| Giữ lại | 124 trên 127 bản thu; đủ 32 tác phẩm | 45 trên 74 bài |
| Bỏ ra | 3 bản thu lệch cao độ | 24 bài vì đồng hồ của file MIDI, 5 bài không qua được phần kiểm tra giờ |
| P1, độ đúng của nốt | **88,2%**, đạt (cần 80) | **60,6%**, ở giữa (70 là đạt, 50 là không đạt) |
| Bản thu khớp hơn ở cao độ khác | 0 | 0 |
| `7`: nốt thứ tư có được chơi | 86,7% theo nốt; 0,954 theo âm thanh; giữ | 74,6% theo nốt; giữ |
| `min7` | 94,3% theo nốt; giữ | 69,2%, chưa kết luận được |
| `maj7` | quá ít tác phẩm (có 10, cần 15); bỏ qua | 60,0%, chưa kết luận được |
| Số giờ có nhãn còn lại / cần | 3,550 / 2,5, mỗi tác phẩm tính một lần | 2,056 / 3,0 |
| Hợp âm bốn nốt còn lại / cần | `7` 0,987 giờ / 0,5 giờ, mỗi tác phẩm tính một lần | 1,256 giờ / 0,9 giờ, nhưng chỉ giữ được một loại, cần hai |

Số 0,954 "theo âm thanh" là thang đo riêng: 0,50 là đoán mò, 1,00 là hoàn hảo.

- **Các phép thử ngược đều đúng như mong đợi.** Nhãn cố ý làm sai chỉ thắng 0,9% (BPSD) và 3,2% (JazzSAMBA). Khi cố ý dời cao độ 20 bản thu của mỗi bộ, máy nhận ra cả 20.
- **Ba bản thu BPSD chưa kết luận được:** `Op049No2-01_FJ62`, `Op081a-01_FG58` và `Op101-01_FJ62`. Chúng lệch 34 đến 48 cent, giới hạn là 33 (100 cent bằng khoảng cách giữa hai phím đàn liền nhau).
- **`min7` của BPSD** chỉ có khoảng 0,055 giờ khi mỗi tác phẩm tính một lần. Bộ này không có nhãn `N` (không có hợp âm).
- **P1 của JazzSAMBA** có khoảng tin cậy theo bài từ 56,1 đến 64,8% (không có receipt).

## 3. Cần biết gì về JazzSAMBA

MIDI là file ghi lại người chơi bấm nốt nào, lúc nào.

- **File MIDI của cả 25 bài thu đồng thời bị sai đồng hồ.** File ghi tốc độ 75 đến 250 nhịp mỗi phút, nhưng bài nào cũng chỉ khớp với bản nhạc ở đúng 175,0 nhịp mỗi phút, với độ trễ riêng của từng bài. Điều này đã được xác nhận bằng code khác; lỗi không nằm ở phần đọc file của dự án. Vì vậy 24 bài trong số này chưa kết luận được.
- **Bài số 58 qua được là do tình cờ.** Bỏ bài này ra thì kết quả không đổi.
- **Đồng hồ sai còn làm mất một ít nhãn.** Theo luật bỏ qua những chỗ piano im lặng, khoảng 0,23 giờ đã bị bỏ qua.
- **Chưa ai chấm các bài này với đồng hồ đã sửa.** Sẽ giữ như vậy cho đến khi có một phiên bản mới được khóa.
- **Chỉ sửa đồng hồ thì khó làm đổi kết luận.** Muốn cả bộ đạt 70%, các bài thu đồng thời phải đạt khoảng 86% (coordinator tính từ số dòng).
- **Mức 70% là một lựa chọn,** vì trên máy chưa có bộ nhạc jazz đáng tin nào có kèm nốt để so.
- **Hòa thì tính là thua.** 10,8% số đoạn hòa đúng bằng nhau. Nếu tính hòa là thắng thì P1 là 71,5% (không có receipt). Mức 70% và luật tính hòa vẫn giữ nguyên, và phiên bản sau không được dựa vào các con số này để chọn luật.

### Phép so sánh làm sau audit (29/12/2026)

**Đây không phải kết luận mới. JazzSAMBA vẫn chưa kết luận được, và các mức đã khóa vẫn giữ nguyên.** Phép so sánh này không chấm gì cho JazzSAMBA.

- **Câu hỏi:** với nhạc jazz, đòi 70% số nhãn phải khớp nốt có công bằng không?
- **Dữ liệu:** 50 file Excel của [Chord-Jazzification](https://github.com/Tsung-Ping/Chord-Jazzification) (ISMIR 2020), 1.155.155 byte, commit `b89e15990bcf3a10b957d42d878c57fbd11995e4`. PhatLavar đã duyệt việc tải ngày 29/12/2026, và mọi mã kiểm tra đều khớp. File nằm ở `data/raw/aux/chord-jazzification`, Git bỏ qua. Không thấy licence trong repository, nên chỉ dùng cho phép đo này: không train, không chia sẻ lại.
- **Sạch hơn nhạc chơi thật:** tác giả tự tay chọn nốt cho từng hợp âm từ các bản nhạc piano pop-jazz đã xuất bản, khi đã biết tên hợp âm.
- **Kết quả, theo đúng luật đã khóa:** **86,9%** số hợp âm có nhãn khớp nhất (khoảng tin cậy theo bài từ 84,6 đến 89,1), trên 5.890 hợp âm của 50 bài. Có 10,9% hòa đúng bằng nhau, 2,3% khớp hơn ở nốt gốc khác, và nhãn có nốt gốc cố ý làm sai chỉ thắng 0,3%. Đã bỏ ra 625 hợp âm mở rộng hoặc loại khác, 27 chỗ thiếu tên hợp âm hoặc thiếu nốt, và 158 hợp âm có ít hơn 3 nốt khác nhau.
- **Cách đọc, chốt trước khi tính:** nếu trên 85% thì kết quả không cho biết mức 70% có công bằng với nhạc jazz chơi thật hay không. Kết quả nằm ngay trên 85, còn khoảng tin cậy thì chạm xuống dưới một chút.
- **Hệ quả:** không lấy mức mới nào từ con số này, và không soạn bản v5 dựa trên nó.
- **Chưa được kiểm chứng độc lập,** và không có receipt trong repository.

## 4. Khi train chung, cần biết gì về BPSD

- **Chọn theo tác phẩm, không theo bản thu.** Bốn bản thu có cùng chuỗi hợp âm, và âm thanh của chúng giống nhau đến 0,94 trên 1 (không có receipt).
- **4,3% thời gian được nhận là các đoạn chép lại,** do tác giả bộ dữ liệu thêm vào để bốn bản thu dài như nhau.
- **Licence CC BY 3.0:** phải ghi công.
- `maj7` bị bỏ qua. **`maj7` vẫn là loại F thiếu nhất.**

## 5. Ghi lại cho đủ

- **Bản khóa viết sai một chỗ, không ảnh hưởng gì.** Bản khóa nói ô nhịp 322 của `Op002No3-01` không có nốt nào. Thật ra có 12 nốt, nằm trong hai hợp âm dài. Việc bỏ qua ô nhịp này vẫn đúng. Bản khóa cũng nói bảng dữ liệu không cho biết các khoảng lặng chèn thêm kết thúc lúc nào; thật ra bảng có ghi độ dài, và cả năm khoảng đều khớp với âm thanh.
- **Có một lỗi code đã biết, không ảnh hưởng đến cả hai kết luận.** Khi tính tổng "trong trường hợp tốt nhất", `v4_decide.collect` tính các bản thu dừng ở phần C là 0 giờ. Lỗi này chỉ có thể biến nhầm "chưa kết luận được" thành "loại". Code được giữ nguyên, vì sửa thì các receipt mất hiệu lực. **Phải sửa trước khi dùng lại.**
- Có 27 chỗ bản khóa để ngỏ; cách hiểu của người viết code nằm trong config.
- Verifier đã thấy chữ "ADMIT" của BPSD trong tên commit trước khi làm xong.

### CHƯA kiểm chứng

- Hai dataset này có giúp F hay không.
- Nhãn hợp âm có đúng về mặt âm nhạc hay không.
- Các bài thu đồng thời của JazzSAMBA khi đồng hồ đã được sửa.
- Verifier chưa làm lại phần B. Phép thử dời cao độ mới làm lại trên 3 và 4 bản thu, còn dữ liệu đầu vào của F mới tính lại từ audio cho 4 và 6 bản thu (JazzSAMBA và BPSD). Phép đo âm thanh riêng của v3 trên BPSD cũng chưa làm lại.
- Lần chạy toàn bộ test không có receipt. Không có file `result-verification.json`; ghi chép của verifier nằm trong handoff.

## 6. Tình trạng các dataset và bước tiếp theo

| Dataset | Tình trạng |
|---|---|
| RWC-Pop | đạt yêu cầu, và đã giúp F trong [F-RWC-v1](../teachers/F_RWC_V1-VIE.md); đã vào bộ train chính thức của F từ F-MIX-v1 |
| BPSD v3 | đạt yêu cầu; đã thử trong F-MIX-v1, không được nhận, thôi dùng cho F |
| JazzSAMBA | chưa kết luận được; chưa vào danh sách |

**Cập nhật ngày 30/12/2026:** thí nghiệm train chung [F-MIX-v1](../teachers/F_MIX_V1-VIE.md) đã chạy và đã kiểm chứng: [bài hát + RWC-Pop, không có BPSD](../teachers/F_MIX_V1-VIE.md#train-30122026-bài-hát--rwc-không-nhận-bpsd). Bước tiếp theo còn mở, PhatLavar quyết định. F + HMM hiện tại vẫn là teacher của dự án.
