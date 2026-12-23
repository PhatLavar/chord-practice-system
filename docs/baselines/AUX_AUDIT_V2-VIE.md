# AUX-AUDIT-v2: SECD strict và isolated-guitar-chords (`aux-audit-v2`)

[English](AUX_AUDIT_V2.md)

**Trạng thái (23/12/2026): phần audit trên máy cá nhân đã xong và đã được result-verifier kiểm tra. A7 (thử NNLS trên Kaggle) đang chờ PhatLavar chạy.** Chưa dataset nào được nhận, chưa train gì, và tài liệu này không cho phép train.

| Dataset | A0–A3 | A4 | A5 | A6 | A7 | A8 | Quyết định |
|---|---|---|---|---|---|---|---|
| isolated-guitar-chords | pass | **không áp dụng** (không phải pass) | pass, 1,030 giờ | pass | đang chờ | **pass** | chờ A7 |
| SECD strict | pass | pass | pass, 2,505 giờ | pass | đang chờ | **CHƯA KẾT LUẬN ĐƯỢC** (control K4 không hợp lệ) | không thể nhận |

| Mục | Đường dẫn |
|---|---|
| Config | [aux-audit-v2.json](../../configs/auxaudit/aux-audit-v2.json) |
| Code | [v2_audit.py](../../src/acr/experiments/auxaudit/v2_audit.py), [v2_pitch.py](../../src/acr/experiments/auxaudit/v2_pitch.py), [v2_decide.py](../../src/acr/experiments/auxaudit/v2_decide.py); bộ đọc ở [data/auxaudit/](../../src/acr/data/auxaudit/) |
| Test | [test_aux_audit_v2.py](../../tests/test_aux_audit_v2.py) |
| Notebook (A7) | [a03_aux_nnls_probe_v2.ipynb](../../notebooks/auxaudit/a03_aux_nnls_probe_v2.ipynb) |
| Receipt | [SECD](../../reports/aux-audit-v2/secd), [isolated-guitar-chords](../../reports/aux-audit-v2/isolated-guitar-chords), [k3.json](../../reports/aux-audit-v2/k3.json), [cài đặt](../../reports/aux-audit-v2/setup-verification.json) |
| Commit | `e3196b8` (code, tag `exp/aux-audit-v2`), `2716ccd` (kết quả), `ed7c6c1` (hash manifest cho a03) |

## 1. Câu hỏi và hai dataset

Với mỗi dataset: file, nhãn, khoảng thời gian có nhãn và cao độ audio có đạt chuẩn của dự án hay không, để sau này có thể đề xuất làm dữ liệu train cho teacher F?

- **SECD strict:** 13.266 clip khoảng 2 giây, tạo ra bằng cách cộng các nốt đàn dây đã thu sẵn. Có 8 loại hợp âm. Licence CC BY 4.0.
- **isolated-guitar-chords:** 780 clip, gồm 744 clip của một người chơi trên một cây guitar thật (chỉ maj và min), 30 clip GarageBand và 6 clip tiếng ồn. Licence CC BY 4.0 theo trang của dataset. Hai câu hỏi công khai gửi tác giả về quyền với bản thu chưa có trả lời (kiểm tra ngày 23/12/2026).

**Cả hai chỉ dùng ở phía train, không bao giờ dùng để chấm điểm F.** SECD dùng lại cùng các nốt gốc ở nhiều clip, còn isolated-guitar-chords chỉ có một người chơi và một cây đàn.

## 2. Luật

Cả hai bản đều LOCKED by PhatLavar ngày 23/12/2026. Bản nguyên văn nằm trong tài liệu tiếng Anh: [phụ lục A](AUX_AUDIT_V2.md#appendix-a-locked-protocol-v2) và [phụ lục B](AUX_AUDIT_V2.md#appendix-b-locked-amendment-v21). Tóm tắt:

- **Nhãn:** bỏ các clip SECD có âm thanh khớp với hai tên hợp âm (L2). Với isolated-guitar-chords, bỏ clip GarageBand và clip tiếng ồn (L4, L5).
- **Khoảng thời gian:** nhãn chỉ tính từ lúc máy phát hiện tiếng đàn đầu tiên, ở những phần có độ lớn từ −40 dB trở lên. Với SECD, nhãn còn dừng khi nốt ngắn nhất kết thúc. Mọi phần khác là X (bỏ qua), không bao giờ ghi là "không có hợp âm".
- **Độ lệch dây (S5):** bỏ clip bị đo là lệch quá 33 cent (100 cent bằng khoảng cách giữa hai nốt liền nhau trên đàn piano).
- **Kiểm tra cao độ (A8):** như [v1.2.1](AUX_AUDIT_V1_2-VIE.md), thêm hai phần. P4 lặp lại phép thử trên từng nửa của khoảng có nhãn. K4 thử xem công cụ đo độ lệch dây có đúng không.

### Sửa đổi v2.1

v2 còn định bỏ nửa đầu của các clip guitar gảy chậm, chọn theo số thứ tự file ghi trên trang dataset. PhatLavar quyết định giữ chúng như clip bình thường. Các lý do ghi trong bản khóa:

- Một dự án công khai, có tác giả đã nghe các file, cho biết danh sách trên trang dataset không khớp chắc chắn với file thật.
- `Test/Bm` được đánh số khác các thư mục còn lại.
- Trong ba dự án công khai đã đọc phần xử lý dữ liệu, không dự án nào bỏ nửa đầu.

Cái giá đã biết: clip gảy chậm vẫn giữ những khoảnh khắc đầu, khi chưa đủ mọi nốt vang lên.

### Những điều đã biết trước

- v2.1 được quyết định trước khi có bất kỳ điểm số nào, nhưng sau một lần đo thời điểm gảy đàn mà kết quả không đáng tin.
- Việc isolated-guitar-chords sẽ pass A3 (1,167 giờ) đã được biết trước khi khóa.
- Việc SECD có 0 trường hợp nhãn mâu thuẫn (L3) đã được biết trước khi chạy ([receipt cài đặt](../../reports/aux-audit-v2/setup-verification.json)).
- Ngưỡng 0,5 giờ của A5 không phải phép thử "mù": số giờ đã được ước lượng trước khi khóa.

## 3. Kết quả

| Bước | Yêu cầu | SECD | isolated-guitar-chords |
|---|---|---|---|
| A2, file | ≤ 2% hỏng | 13.266, 0 hỏng | 780, 0 hỏng |
| A3, số giờ có nhãn | ≥ 1 giờ | 6,239 giờ | 1,167 giờ |
| A4, so nhãn với nốt | ≥ 80% | 13.266/13.266 khớp hoàn toàn | **không áp dụng**: không có dữ liệu nốt |
| A5, số giờ sau mọi mask | ≥ 0,5 giờ | 2,505 giờ, 10.528 clip | 1,030 giờ, 735 clip |
| A6, trùng với GuitarSet hoặc SWD | 0 | 0 | 0 |
| P1, nhãn thắng mọi bản dịch | ≥ 80% | 10.002/10.528 = 95,00% | 717/735 = 97,55% |
| P3, số nhóm bị nghi sai | 0 | 0/36 | 0/48 |
| P4, nửa đầu | ≥ 80% | 10.042 = 95,38% | 716 = 97,41% |
| P4, nửa sau | ≥ 80% | 8.466 = **80,41%** | 710 = 96,60% |

SECD chỉ vượt ngưỡng nửa sau của P4 có 43 clip (cần 8.423).

| Control | Hợp lệ khi | SECD | isolated-guitar-chords |
|---|---|---|---|
| K1, dịch cao độ audio một khoảng biết trước | ≥ 90% cho thấy đúng khoảng dịch | 194/200 | 200/200 |
| K2, tráo nhãn sai | P1 phải trượt | thắng 7,98%, hợp lệ | thắng 4,63%, hợp lệ |
| K3, GuitarSet train (dùng chung) | đạt P1, P2 và P4 | 918, 909 và 884 trên 947 (P1, P4 nửa đầu, P4 nửa sau); 0/112 bị nghi sai; hợp lệ | cùng control |
| K4, làm lệch dây một khoảng biết trước | ≥ 90% đo đúng | **174/200 = 87,0%, KHÔNG HỢP LỆ** | 188/200 = 94,0%, hợp lệ |

**Chỉ báo cáo: các số thứ tự file mà trang dataset gọi là gảy chậm.**

| isolated-guitar-chords | Số clip | Nửa đầu | Nửa sau |
|---|---|---|---|
| Các số được ghi là gảy chậm | 166 | 98,19% | 97,59% |
| Mọi số còn lại | 569 | 97,19% | 96,31% |

Kết quả này phù hợp với việc không bỏ nửa đầu. Nó không chứng minh các clip đó thật sự gảy chậm.

## 4. Quyết định

- **isolated-guitar-chords: chờ A7.** Theo bảng đã khóa, nếu A7 pass thì là ADMIT-WITH-MASK (ứng viên, chỉ ở phía train); nếu A7 trượt thì là REJECT (loại).
- **SECD: A8 CHƯA KẾT LUẬN ĐƯỢC, vì control K4 không hợp lệ.** Theo bản khóa, dataset này không thể được nhận, kể cả khi A7 pass. Nếu A7 trượt thì là REJECT.

Result-verifier không tìm thấy lỗi code. Audio đã lệch đúng khoảng đặt ra ở 200/200 clip SECD, nhưng công cụ đo độ lệch dây đã khóa đo sai 26 clip. S5 dùng cùng công cụ này, nên việc S5 bỏ đúng những clip SECD nào (ở đây là 224) cũng không chắc chắn.

## 5. Giới hạn

- Phép kiểm tra không xác nhận được nốt gốc (root) của hợp âm aug, min7 hay hdim7, nốt thấp nhất (bass), hay việc mọi nốt vang đến hết khoảng có nhãn.
- Kiểm tra trùng lặp dùng hash, nên chỉ tìm được bản sao giống hệt.
- isolated-guitar-chords chỉ có maj và min, từ một người chơi và một cây đàn.

### CHƯA kiểm chứng

- A7.
- Số giờ mà cửa sổ NNLS nằm trọn trong khoảng có nhãn (theo receipt: SECD 1,418 giờ, isolated-guitar-chords 0,935 giờ).
- Dữ liệu âm thanh sau khi giải mã của SWD.
- Người chơi 04 của GuitarSet, ngoài hash của file.
- Cách chọn nhãn sai cho K2 trong receipt.
- Verifier chỉ kiểm tra mẫu: 600 + 200 clip cho khoảng có nhãn và độ lệch dây, 400 + 200 clip cho việc chấm lại. Chỉ nửa sau của SECD được chấm lại toàn bộ.
- Không có `result-verification.json`, vì verifier được yêu cầu không sửa báo cáo.

## 6. Bước tiếp theo (PhatLavar)

1. Đưa [a03](../../notebooks/auxaudit/a03_aux_nnls_probe_v2.ipynb) **lấy từ `main`** lên Kaggle: CPU, bật Internet. Bản ở tag chưa có hash manifest cuối cùng.
2. Gắn `runs/exports/aux-audit-v2-nnls-probe.zip` làm Input (sha256 `f642ccf5aa1dd3aa1aa05fb4eb1d2f85ab3dd5abafacae1cbc1ca6774f1e3b58`).
3. Chạy và gửi lại `aux-audit-v2-nnls-probe-results.zip`.

Sau đó bước import chạy trên máy cá nhân: `.venv/Scripts/python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v2.json --stage v2-import --results <zip>`
