# AUX-AUDIT-v1: audit nhận dữ liệu chord phụ cho teacher F (`aux-audit-v1`)

[English](AUX_AUDIT_V1.md)

**Trạng thái: implemented, locally checked (22/12/2026). A7 (NNLS probe, Kaggle CPU) và A8 (nghe thử) của AAM đang chờ PhatLavar. Chưa có gì ở đây được result-verifier kiểm chứng.** Chỉ là audit: tài liệu này không nhận dataset nào và không cho phép train.

> **Cập nhật, 22/12/2026.** Một sửa đổi post-hoc, [AUX-AUDIT-v1.1](AUX_AUDIT_V1_1-VIE.md) (LOCKED by PhatLavar ngày 22/12/2026), đã audit lại jazznet và Guitar-TECHS với luật nhãn và luật boundary mới, ngưỡng giữ nguyên: jazznet pass A0–A6 (A7/A8 đang chờ); Guitar-TECHS REJECT tại A5′. Kết quả v1 bên dưới giữ nguyên như đã ghi. Bước A7/A8 của AAM ở mục 5 được thay bằng lần chạy chung v1.1 (quyết định D5): Kaggle Input v1.1 chứa đúng 10 probe AAM đó, và A8 của AAM thuộc phiên nghe chung. Xem [AUX_AUDIT_V1_1-VIE.md §6](AUX_AUDIT_V1_1-VIE.md#6-hành-động-tiếp-theo-được-phép-thủ-công-phatlavar).
>
> **A7 đã trả về, 22/12/2026.** Lần chạy chung cho kết quả A7 PASS với AAM (10/10 probe), đã được result-verifier kiểm chứng; chi tiết và giới hạn ở [AUX_AUDIT_V1_1-VIE.md §8](AUX_AUDIT_V1_1-VIE.md#8-kết-quả-a7-chung-22122026). A8 vẫn đang chờ, nên AAM chưa được nhận. Các mục ghi A7 pending ở trên và bên dưới là trạng thái trước lần chạy đó.
>
> **A8 đã được thay và đã pass, 23/12/2026.** Bước nghe thử được thay bằng một phép kiểm tra cao độ audio tự động, [AUX-AUDIT-v1.2.1](AUX_AUDIT_V1_2-VIE.md). AAM pass phép kiểm tra này, nên AAM pass A0–A8. Các bảng nghe thử để trống làm hồ sơ; không làm theo bước A8 ở mục 5 nữa.
>
> **Đính chính A4 của AAM, 23/12/2026.** Các số A4 của AAM ở mục 3 (khớp 82,34%, hidden extension 19,15%) và mask mà chúng kích hoạt có tính cả file `<id>_Demo.mid`. 2.003 trong 3.000 bài có file này; đó là bản trộn chung chứa trống và giai điệu, những thứ mà luật đã khóa yêu cầu bỏ. Khi bỏ chúng, result-verifier đo được 81,60% và 0,10%, không kích hoạt mask. Các số bên dưới và receipt giữ nguyên như đã ghi. Lần chạy sửa lỗi `aux-audit-v1.2.2` xác nhận điều này, và AAM là ADMIT, không mask, ở mức ứng viên ([chi tiết](AUX_AUDIT_V1_2-VIE.md#4-aam-một-lỗi-ở-a4)).

Trạng thái cơ học từng bước theo receipt (chưa phải quyết định cuối cho AAM):

| Dataset | A0 | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | Quyết định đến lúc này |
|---|---|---|---|---|---|---|---|---|---|---|
| AAM | pass | pass | pass | pass | MASK | pass | pass | pending | pending | pending (chưa có A7/A8); mask được kích hoạt: loss chỉ root+triad (hidden extension) |
| jazznet | pass | pass | pass | pass | pass | **fail** | not run | not run | not run | **REJECT tại A5** |
| Guitar-TECHS | pass | pass | pass | pass | **fail** | not run | not run | not run | not run | **REJECT tại A4** |

Bối cảnh: [kế hoạch dữ liệu phụ cho F, khảo sát ngày 21/12/2026](F_AUXILIARY_DATA_PLAN-VIE.md#khảo-sát-và-chấm-điểm-nguồn-dữ-liệu--21-december-2026). Protocol theo khuôn của [audit SWD](SWD_CORPUS_ADMISSION.md) và [audit Billboard](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md).

| Mục | Đường dẫn |
|---|---|
| Config | [configs/auxaudit/aux-audit-v1.json](../../configs/auxaudit/aux-audit-v1.json) |
| Bộ đọc dữ liệu | [src/acr/data/auxaudit/](../../src/acr/data/auxaudit/) |
| Các stage audit và CLI probe | [src/acr/experiments/auxaudit/](../../src/acr/experiments/auxaudit/) (`run.py`, `probe.py`) |
| Notebook Kaggle (A7) | [notebooks/auxaudit/a01_aux_nnls_probe.ipynb](../../notebooks/auxaudit/a01_aux_nnls_probe.ipynb), pin vào tag `exp/aux-audit-v1` |
| Test | [tests/test_aux_audit.py](../../tests/test_aux_audit.py), [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py) |
| Setup receipt | [reports/aux-audit/setup-verification.json](../../reports/aux-audit/setup-verification.json) |
| Báo cáo theo dataset | [aam](../../reports/aux-audit/aam), [jazznet](../../reports/aux-audit/jazznet), [guitar-techs](../../reports/aux-audit/guitar-techs) |

Package và thư mục tên là `auxaudit` vì Git for Windows không chấp nhận thành phần đường dẫn `aux`.

## 1. Protocol đã khóa (LOCKED by PhatLavar ngày 21/12/2026)

Protocol được soạn trong một handoff tạm thời, bị gitignore (`.claude/handoff/01-protocol-designer.md`, sha256 `6383ee3a3d12139be28834a10538f2aa8c148693575dd5bb4384c9dc7ab7c1b1`, được pin trong config). Phần này là bản chép lại lâu dài của nó và không sửa sau khi có kết quả.

**Câu hỏi.** Với từng ứng viên (trước tiên AAM, jazznet, Guitar-TECHS; sau đó SECD, isolated-guitar-chords, CASD chỉ để đánh giá), file, nhãn, timing và cách nhóm có đạt chuẩn nhận dữ liệu của dự án (tiền lệ SWD/Billboard) để train F với vocabulary N + 12×14 không, và cần loss mask nào? Một checklist cố định, một quyết định cho mỗi dataset.

**Anti-claim.** "Nhận được vì paper hoặc data card nói vậy." Phải tìm ra trước khi train những nhãn mô tả sai audio (AAM gán maj/min trong khi hợp âm bảy đang vang, nhãn clip chép lên đoạn im lặng hoặc đuôi âm tắt dần) hoặc trùng với dữ liệu đánh giá.

Protocol train sau này là một bước riêng, không thiết kế ở đây (control GuitarSet+SWD+Billboard mới, tỷ lệ sampling, mask, seed ghép cặp).

### Checklist (giống nhau cho mọi dataset)

| ID | Bước | Đo gì | REJECT cứng nếu | Kích hoạt MASK |
|---|---|---|---|---|
| A0 | Nguồn gốc | Record ID/version, chuỗi licence, danh sách file + MD5 của nhà phát hành lấy *trước* khi tải; sau khi tải: khớp MD5, SHA-256 cục bộ, kiểm tra toàn vẹn zip/tar, số member | MD5 không khớp; licence ≠ CC BY 4.0 hoặc cấm train | — |
| A1 | Giải nén an toàn | Mỗi archive vào một thư mục mới, rỗng, dưới `data/raw/aux/<ds>/` (bị ignore); từ chối đường dẫn tuyệt đối, `..`, symlink; bộ đọc chạy `python -I`, không bao giờ chạy trong thư mục dữ liệu | Có member path-traversal (dừng, báo cáo) | — |
| A2 | Kiểm kê | Mỗi file: thời lượng từ số mẫu, sample rate, số kênh, dtype, lỗi decode; ghép audio↔nhãn; danh sách file lẻ | >2% audio không decode được hoặc không có cặp | — |
| A3 | Ngữ nghĩa nhãn | Mọi ký hiệu thô khác nhau kèm số giây; bảng chuyển thô→Harte khai báo (viết từ tài liệu *trước* khi đếm); rồi `acr.vocabulary.mapping/encode`: số giây theo quality, N, X, OOV; bass/inversion giữ trong reference thô và gộp trong target | <1 giờ encodable (không phải N, X, OOV) | — |
| A4 | Nhãn so với nội dung | Nếu có MIDI: các pitch class vang ≥50% mỗi segment nhãn (bỏ trống; bỏ track melody của AAM, rồi báo cáo thêm khi có melody). Lớp: exact / nhãn ⊂ MIDI (thừa nốt) / thiếu nốt chord / rời nhau | exact + superset <80% số giây có nhãn | **Tỷ lệ hidden extension** ≥5% số giây maj/min có 6, b7 hoặc 7 ngân dài → loss chỉ root+triad |
| A5 | Timing | Suy ra hoặc kiểm tra thời điểm segment; so với onset audio (đỉnh spectral flux) trên tập probe; im lặng = frame <−40 dB so với max của clip | <90% boundary suy ra nằm trong ±50 ms của một onset | Nhãn clip: frame trước onset hoặc dưới −40 dB → **X (bỏ qua), không bao giờ N** |
| A6 | Nhóm và trùng lặp | SHA-256 audio chính xác trong dataset và với GuitarSet cục bộ (mọi người chơi, kể cả 04 được bảo vệ) và SWD; trùng chuỗi nhãn; file group key | Bất kỳ hash nào trùng với một bản thu GuitarSet/SWD | — |
| A7 | NNLS probe | `src/acr/data/nnls.py` đã pin (Linux x86_64: Kaggle CPU hoặc WSL), soxr_hq lên 44.1 kHz, 10 file probe/dataset: hữu hạn, không âm, số frame = thời lượng ±1 frame, giây CPU trên mỗi giờ audio | Trích xuất lỗi ở bất kỳ probe nào | — |
| A8 | Nghe thử | Mẫu cố định (seed 20261221) 10 segment có nhãn mỗi dataset; PhatLavar đánh agree / disagree / unsure trong `listening.csv` | <8/10 agree, hoặc có disagree không được giải thích | — |
| A9 | Đầu ra | `reports/aux-audit/<ds>/{provenance.json, inventory.csv, labels.json, content.json, timing.json, groups.csv, leakage.json, nnls_probe.json, listening.csv}`; dữ liệu và cache không vào Git | — | — |

**Luật quyết định.** REJECT nếu có tiêu chí cứng nào fail. ADMIT-WITH-MASK nếu không fail cứng nhưng có mask được kích hoạt (nêu tên mask). ADMIT chỉ khi không có cả hai. Thứ tự A0→A8; dataset dừng ở lần fail cứng đầu tiên và các bước còn lại ghi "not run". Được nhận chỉ có nghĩa là thành ứng viên cho một protocol sau; không phải được phép train. Fail được ghi lại như một kết quả âm và không đề xuất lại nếu không có lý do mới.

### Tham số theo dataset

| | AAM (Zenodo 5794629 v1.1.0) | jazznet (Zenodo 7192653 v1) | Guitar-TECHS (Zenodo 14963133) |
|---|---|---|---|
| Tải về | `{0001-1000,1001-2000,2001-3000}-annotations-v1.1.0.zip`, `…-midis.zip` ×3, `info.zip`, tinyAAM.zip (Zenodo 6771120) | metadata.tar.gz, midi.tar.gz, chords.tar.gz, archive progressions-small | P1_chords.zip, P2_chords.zip |
| Không tải | mix (44 GB), multitrack | arpeggios, scales, progressions medium/large/full | singlenotes, scales, techniques, P3_music |
| Nguồn nhãn | chord trong .arff (maj/min + N theo paper); 'BASS NOTE EXCEPTION' → X | pattern + inversion trong metadata | tên file/thư mục + MIDI theo từng dây |
| Trọng tâm A4 | hợp âm bảy ẩn dưới nhãn maj/min (toàn bộ 3.000 MIDI) | metadata so với tập cao độ MIDI; giả định 'sixth' = maj6 | tập cao độ MIDI so với quality được đặt tên, mọi inversion |
| Timing A5 | arff so với onset MIDI (mọi track); kiểm tra audio chỉ trên tinyAAM | chord: onset → tắt dần −40 dB; progression: 60 bpm, 2 chord/ô nhịp → thời điểm từng chord; độ dài clip ≈ n×độ dài chord | note-on MIDI của dây đầu → hết nốt cuối; độ trễ từng góc thu so với DI trong ±20 ms, nếu không thì ghi thành offset |
| Group key (A6) | song ID (mix+stem+MIDI cùng nhóm); phần trùng tinyAAM↔bản chính | (pattern, quality, inversion) giữa chord và progression | (người chơi, thế bấm, vị trí); cả 4 góc thu của một lần chơi cùng nhóm |
| Ghi chú A7 | lúc khóa chưa biết sample rate của tinyAAM | 16 kHz → 44.1 kHz | 48 kHz float32 nhiều kênh; downmix = trung bình kênh |

Giả định lúc khóa (S1–S8): nhãn AAM chỉ maj/min + N (theo arXiv 2508.05878); tinyAAM khớp v1.1.0 (lúc khóa chưa kiểm chứng); progression jazznet 60 bpm, 4/4, 2 chord mỗi ô nhịp (2 giây mỗi chord); jazznet 'sixth' = maj6, 'seventh' = 7, min7b5 = hdim7; Guitar-TECHS 4 giây mỗi chord, 2 người chơi, 4 đường thu; ngưỡng như trong checklist; im lặng/khoảng trống/ngoại lệ → X; dữ liệu phụ không bao giờ dùng cho đánh giá chính.

### Quyết định lúc khóa (tất cả như đề xuất)

- D1: chỉ tải đúng danh sách trên (≈4.6 GB) từ các record Zenodo đã nêu vào `data/raw/aux/<ds>/` (bị ignore); không tải gì khác.
- D2: khóa các ngưỡng như đã viết (2%, 1 h, 80%, 5%, 90%/±50 ms, −40 dB, ±20 ms, 8/10).
- D3: dòng `BASS NOTE EXCEPTION` của AAM và im lặng/tắt dần của clip → X, không bao giờ N.
- D4: nếu tinyAAM không tương thích v1.1.0 thì audit AAM không có audio; không tải zip mix.
- D5: A7 chạy trên Kaggle CPU (máy này là Windows).
- D6: PhatLavar là người nghe A8.
- D7: thứ tự sau này SECD → isolated-guitar-chords → CASD (chỉ để đánh giá, kiểm tra split Billboard để không bao giờ chạm test). Mỗi dataset sau cần phê duyệt tải riêng.

## 2. Triển khai và kiểm tra cục bộ

Commit `f7a54a4` trên `main`, tag `exp/aux-audit-v1` (đã push). Base revision `207ef8f`. Config pin sha256 của protocol.

- Tải về: 14 file, 4.639.465.041 byte; MD5 của nhà phát hành lấy từ Zenodo API lúc 2026-12-21T14:43:16Z trước mọi lần tải; MD5 khớp 14/14. Ba archive (progressions-small.tar.gz, P1_chords.zip, P2_chords.zip) được tải tiếp sau khi server ngắt kết nối và khớp MD5 sau đó. Không tải gì khác ([setup receipt](../../reports/aux-audit/setup-verification.json)).
- Lệnh audit: `python -I -m acr.experiments.auxaudit.run --stage audit --dataset {aam,jazznet,guitar-techs}`, rồi `--stage package --output runs/exports/aux-audit-v1-nnls-probe.zip`.
- Test của implementer: 258 test, 0 failure, 2 skipped (kiểm tra tag khi tag chưa tồn tại); 33 test known-answer mới trong `tests/test_aux_audit.py`; Black sạch.
- CPU smoke: CLI probe (smoke và full) và bước export chạy trên Kaggle Input ZIP thật (cài từ ZIP, pin manifest, SHA-256 từng file, decode và số frame NNLS kỳ vọng). Bản thân NNLS **không** được chạy: Sonic Annotator/nnls-chroma cần Linux x86_64, nên trên Windows mọi probe đi vào nhánh lỗi trích xuất đã ghi. Không có kết quả A7 nào được claim.
- Main session chạy lại sau implementer: toàn bộ unittest OK (2 skipped trước khi có tag; test notebook theo tag pass sau khi tạo tag); `tools/verify_structure.py` exit 0.
- Kaggle Input: `runs/exports/aux-audit-v1-nnls-probe.zip`, sha256 `4b5b91f3468dbc981c875b76907a6e42b7004f275e99aaca9f2216f7863ad2a2`, sha256 manifest `f687f2fd65620675176b6c7ef624f00dc6b654d5edc842fcee95b3d14b235ff7`. Nội dung: 10 bản mix probe của AAM (tinyAAM mp3, seed 20261221). jazznet và Guitar-TECHS dừng trước A7.
- Sự cố tag: tag `exp/aux-audit-v1` từng bị tạo nhầm trên `207ef8f` và đã push, sau đó bị xóa ở local và remote trước khi tạo tag đúng trên `f7a54a4`.

## 3. Kết quả audit (A0–A6, locally checked; chưa được result-verifier kiểm chứng)

Mọi con số chép từ `reports/aux-audit/<ds>/*.json`. Số giây là giây nhãn theo định nghĩa trong từng receipt.

### AAM

- **A0** pass: Zenodo 5794629 v1.1.0 và 6771120 (tinyAAM), licence `cc-by-4.0` trong record API; MD5 khớp ([provenance.json](../../reports/aux-audit/aam/provenance.json)).
- **A1** pass: giải nén an toàn, mỗi archive vào thư mục mới riêng.
- **A2** pass: 155 file audio (mix và stem của tinyAAM), 0 file lỗi decode; 24.621,5 giây audio. 3.000 bài có nhãn; 2.980 bài chỉ có nhãn vì không tải mix (D1, theo thiết kế). Tương thích tinyAAM: 195 file annotation/MIDI của 20 song ID giống từng byte với v1.1.0, nên không cần phương án dự phòng D4 ([checks.json](../../reports/aux-audit/aam/checks.json)).
- **A3** pass: 207.389 segment; maj 243.868,7 giây, min 208.107,5 giây, N (`N.C.`) 9.366,4 giây, X 148,6 giây, OOV 0; **125,55 giờ encodable** ([labels.json](../../reports/aux-audit/aam/labels.json)).
- **A4** MASK: trên toàn bộ 3.000 bài (bỏ trống và các nhạc cụ vai melody), exact 208.454,5 giây, superset 163.682,3 giây, missing 78.456,2 giây, disjoint 1.383,1 giây; exact + superset **82,34%** (ngưỡng 80%: pass). **Tỷ lệ hidden extension 19,15%** số giây maj/min (ngưỡng 5%) → mask **loss chỉ root+triad**. Khi tính cả melody: 82,47% và 20,41% ([content.json](../../reports/aux-audit/aam/content.json)).
- **A5** pass: MIDI, 204.389 boundary đổi chord, 99,98% nằm trong ±50 ms của một onset MIDI (khoảng cách trung vị 0,06 ms). Audio, 10 bài probe tinyAAM, 655 boundary, **92,06%** nằm trong ±50 ms của một onset spectral flux (ngưỡng 90%). Theo từng bài, số hit thấp nhất là 33/56 (2828) và sáu bài trúng mọi boundary; offset có dấu trung vị 14–19 ms ([timing.json](../../reports/aux-audit/aam/timing.json)).
- **A6** pass: 155 file audio được hash và so với 360 reference GuitarSet và 73 reference SWD, 0 trùng; 0 trùng lặp trong dataset; 0 bài trùng chuỗi nhãn; phần trùng tinyAAM↔bản chính là 20 ID ở trên, giống từng byte. Trùng Billboard là n/a theo cách xây dựng, theo paper (CHƯA kiểm chứng) ([leakage.json](../../reports/aux-audit/aam/leakage.json), [groups.csv](../../reports/aux-audit/aam/groups.csv)).
- **A7** pending: PhatLavar chạy trên Kaggle CPU ([nnls_probe.json](../../reports/aux-audit/aam/nnls_probe.json) ghi 10 input probe).
- **A8** pending: 10 segment lấy mẫu từ 1.368 ứng viên (seed 20261221); cột `answer` của [listening.csv](../../reports/aux-audit/aam/listening.csv) còn trống. Đoạn trích nằm trong `runs/aux-audit-v1/listening/aam/` (bị ignore).

### jazznet

- **A0** pass: Zenodo 7192653 v1, licence **`cc-by-4.0` trong record Zenodo API** lấy lúc 2026-12-21T14:43:16Z ([provenance.json](../../reports/aux-audit/jazznet/provenance.json)). Điều này giải quyết dấu "Licence CHƯA kiểm chứng" trong khảo sát ngày 21/12.
- **A1** pass.
- **A2** pass: 11.401 file audio (5.876 progression, 5.525 chord), tất cả 16 kHz, 2 kênh, 0 file lỗi decode; 74.002,5 giây; 0 dòng metadata thiếu audio.
- **A3** pass: **2,98 giờ encodable** (10.714,2 giây); OOV 51.529,3 giây (nhãn progression và các mode quãng hai nốt); X 11.759,0 giây (đuôi progression); có inversion 7.653,0 giây ([labels.json](../../reports/aux-audit/jazznet/labels.json)).
- **A4** pass (chỉ clip chord): 3.570 clip chord, exact 100%; tỷ lệ hidden extension 0 (510 giây maj/min). Progression chỉ có thống kê không dùng làm gate ([content.json](../../reports/aux-audit/jazznet/content.json)).
- **A5 FAIL**: 24 boundary probe (5 clip chord + 5 clip progression), 14 hit = **58,3%** (ngưỡng 90%). Cả 10 lần trượt đều là boundary đầu tiên, ở đầu clip, của mỗi probe: 7 lần cách onset gần nhất 0,096 giây, 3 lần cách 2,016 giây (clip progression `C-6-I-i#-ii-V-188`, `F-4-I-i#-ii-V-102`, `F-4-ii-V-I-maj-18`). 14 boundary bên trong progression đều hit, trong vòng 48 ms. Số đo khác: mask clip chord để lại 1,49 giờ có nhãn và 1,48 giờ X; cả 5.876 clip progression đều dài hơn n × 2 giây đúng 2,0 giây ([timing.json](../../reports/aux-audit/jazznet/timing.json)).
- **A6–A8** not run (dừng ở A5). Quyết định cơ học: **REJECT**.

### Guitar-TECHS

- **A0** pass: Zenodo 14963133, licence `cc-by-4.0` trong record API (trường version là null) ([provenance.json](../../reports/aux-audit/guitar-techs/provenance.json)).
- **A1** pass.
- **A2** pass: 224 file audio = 56 lần chơi × 4 góc thu, 0 file lỗi decode; loại 81 mục rác `__MACOSX`; 36.563,2 giây audio.
- **A3** pass: 2.192 chord; **2,14 giờ encodable** (7.703,0 giây); X 1.425,2 giây (khoảng trống, và 8 file `aug` không có điểm neo root); có inversion 698,4 giây ([labels.json](../../reports/aux-audit/guitar-techs/labels.json)).
- **A4 FAIL**: exact 2.203,3 giây, superset 10,7 giây, missing 3.910,3 giây, disjoint 1.578,7 giây; exact + superset **28,74%** (ngưỡng 80%). Báo cáo kèm: quality được đặt tên khớp MIDI ở *một root nào đó* với 1.954/2.192 chord (238 không khớp) ([content.json](../../reports/aux-audit/guitar-techs/content.json)).
- **A5–A8** not run (dừng ở A4). Quyết định cơ học: **REJECT**.

## 4. Luật do implementer thêm và các sai lệch có thể có

Protocol để ngỏ các lựa chọn này. Implementer đã khai báo chúng trong config trước khi đếm và báo cáo lại. Ở đây chúng được ghi như sự kiện đã báo cáo. Tài liệu này không rút ra kết luận mới từ chúng. Muốn "cứu" một REJECT (ví dụ luật root hoặc luật boundary khác) thì cần một sửa đổi protocol được phê duyệt riêng, với run identity mới (RULES 2); hiện chưa được phép.

1. **Luật đọc beat vượt phần của AAM** (phát hiện khi đọc 211/3.000 bài; 207 bài bị ảnh hưởng). Một số phần của bài liệt kê nhiều beat hơn độ dài thật, nên cột thời gian nhảy lùi ở phần sau. Các dòng beat bị vượt được bỏ; nếu dòng vượt và dòng sau cùng thời điểm (trong 2 ms) mâu thuẫn thì beat đó thành X; các dòng tại hoặc sau mốc `end` bị bỏ. Số đếm: 1.268 dòng vượt (760 khớp, 259 mâu thuẫn → X, 249 không ghép được hoặc sau end), 60 dòng sau end bị bỏ.
2. **Nhãn progression của jazznet chưa được khai báo → OOV.** Không có tài liệu cục bộ nào ánh xạ tên pattern số La Mã (ví dụ `I-VI-ii-V-maj`, `ii-triV-I`) sang quality, nên nhãn progression bị chặn (OOV ở A3, loại khỏi gate A4 và A8) cho đến khi PhatLavar duyệt một bảng có tài liệu. Do đó A3 và A4 chỉ gate trên clip chord. Thống kê pitch class MIDI của progression được báo cáo như chẩn đoán không dùng làm gate. Các mode quãng hai nốt (maj2, perf5, octave và các mode khác) là OOV.
3. **Luật root đi lên chromatic của Guitar-TECHS.** Tên file chỉ cho quality, nên root được gán theo thứ tự đi lên chromatic, bắt đầu từ chord đầu tiên có tập pitch class MIDI khớp quality được đặt tên ở đúng một root. Implementer báo cáo rằng root bắt đầu lại khoảng mỗi 12 chord, nên luật này có lẽ không khớp dữ liệu và FAIL ở A4 có lẽ phản ánh luật này. Receipt cho thấy quality được đặt tên khớp MIDI ở một root nào đó với 1.954/2.192 chord.
4. **Offset boundary đầu clip của jazznet.** Boundary suy ra ở đầu clip (note-on MIDI tại 0 giây) cách onset phát hiện đầu tiên 0,096 giây ở 7/10 probe (2,016 giây ở 3 probe còn lại). Cả 14 boundary bên trong đều hit trong vòng 48 ms. FAIL ở A5 đến từ các boundary đầu clip này.

## 5. Hành động tiếp theo được phép

1. PhatLavar chạy **A7 trên Kaggle CPU**: import [notebooks/auxaudit/a01_aux_nnls_probe.ipynb](../../notebooks/auxaudit/a01_aux_nnls_probe.ipynb) (pin vào `exp/aux-audit-v1`), gắn `runs/exports/aux-audit-v1-nnls-probe.zip` (sha256 `4b5b91f3…d2a2`) làm Input, dùng CPU và bật Internet, rồi tải về `aux-audit-v1-nnls-probe-results.zip`.
2. PhatLavar điền **A8**: cột `answer` (agree / disagree / unsure) của [reports/aux-audit/aam/listening.csv](../../reports/aux-audit/aam/listening.csv), sau khi nghe `runs/aux-audit-v1/listening/aam/01.wav`–`10.wav`.
3. Sau đó result-verifier (mode B) kiểm tra A0–A8 và áp dụng luật quyết định đã khóa cho AAM.

Chưa được phép: train với bất kỳ dataset nào trong số này, nhận dataset, cứu jazznet hoặc Guitar-TECHS khi chưa có sửa đổi protocol được duyệt, hoặc tải SECD, isolated-guitar-chords, CASD (mỗi cái cần phê duyệt riêng, D7).

## 6. CHƯA kiểm chứng

- A7 trên Kaggle (NNLS chưa chạy ở đâu cả); nghe thử A8; việc upload lên Kaggle.
- Chưa có lượt result-verifier nào trên A0–A6.
- Receipt không cho thấy cách đưa results ZIP của A7 trở lại `nnls_probe.json`. `run.py` chỉ có hai stage `audit` và `package`.
- Câu "root bắt đầu lại khoảng mỗi 12 chord" của Guitar-TECHS lấy từ handoff của implementer; không có trường receipt nào ghi nó.
- Trùng Billboard của AAM (n/a theo cách xây dựng, theo paper); danh tính người chơi Guitar-TECHS so với người chơi GuitarSet (không hash nào cho thấy được).
