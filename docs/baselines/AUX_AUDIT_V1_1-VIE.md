# AUX-AUDIT-v1.1: sửa đổi post-hoc, audit lại jazznet và Guitar-TECHS (`aux-audit-v1.1`)

[English](AUX_AUDIT_V1_1.md)

**Trạng thái (22/12/2026): A7 chung (NNLS probe, Kaggle CPU) đã trả về và được result-verifier kiểm chứng: PASS cho AAM và cho jazznet ([mục 8](#8-kết-quả-a7-chung-22122026)). A8 chung (nghe thử) đang chờ PhatLavar, nên chưa dataset nào được nhận. A0–A6 đã implemented và locally checked, chưa được result-verifier kiểm chứng.** Chỉ là audit: tài liệu này không nhận dataset nào và không cho phép train.

> **Cập nhật, 23/12/2026.** A8 không còn là bước nghe thử. [AUX-AUDIT-v1.2.1](AUX_AUDIT_V1_2-VIE.md) đã thay nó bằng một phép kiểm tra cao độ audio tự động; AAM và jazznet đều pass. Không làm theo các bước nghe ở mục 6 nữa; 20 đoạn trích để trống làm hồ sơ. Result-verifier nay cũng đã kiểm tra A0–A6 của AAM và jazznet, không gồm Guitar-TECHS. jazznet là ADMIT-WITH-MASK ở mức ứng viên, với [hai mask](AUX_AUDIT_V1_2-VIE.md#5-jazznet-hai-mask-và-một-luật-chia-nhóm). AAM là ADMIT, không mask, ở mức ứng viên, sau khi [lỗi ở A4](AUX_AUDIT_V1_2-VIE.md#4-aam-một-lỗi-ở-a4) được sửa trong `aux-audit-v1.2.2`. Các chỗ ghi "A8 pending" bên dưới là trạng thái ngày 22/12. Về mục 5: cả 1.602 nhóm trùng lặp đều trải trên nhiều hơn một khóa nhóm, nên khi chia dữ liệu phải gom theo hash của audio.

Đây là một **sửa đổi post-hoc** của [AUX-AUDIT-v1](AUX_AUDIT_V1-VIE.md), viết sau khi đã thấy receipt v1. Các REJECT của v1 với jazznet (A5) và Guitar-TECHS (A4) vẫn được giữ như kết quả âm; tài liệu, config và receipt của v1 không đổi. Mọi ngưỡng của v1 giữ nguyên. AAM không được quyết định lại.

Trạng thái cơ học từng bước theo receipt (chưa phải quyết định cuối cho jazznet):

| Dataset | A0 | A1 | A2 | A3′ | A4′ | A5′ | A6 | A7 | A8 | Quyết định đến lúc này |
|---|---|---|---|---|---|---|---|---|---|---|
| jazznet | pass | pass | pass | pass | pass | pass | pass | **pass** | pending | pending (chưa trả lời A8); không mask nào được kích hoạt |
| Guitar-TECHS | pass | pass | pass | pass | pass | **fail** | not run | not run | not run | **REJECT tại A5′** |
| AAM (chỉ báo cáo C1a) | — | — | — | — | — | 92,06%, giống v1 | — | **pass** (chạy chung) | pending (phiên chung) | vẫn theo v1 |

| Mục | Đường dẫn |
|---|---|
| Config | [configs/auxaudit/aux-audit-v1.1.json](../../configs/auxaudit/aux-audit-v1.1.json) (pin sha256 của protocol v1.1, v1 và config v1) |
| Bộ đọc mới | [src/acr/data/auxaudit/](../../src/acr/data/auxaudit/) (`timing.py`, `progression.py`, `blocks.py`) |
| Stage audit mới | [src/acr/experiments/auxaudit/](../../src/acr/experiments/auxaudit/) (`amend.py`, `jazznet_v11.py`, `guitar_techs_v11.py`; `run.py` có thêm stage `session` và `merge`) |
| Notebook Kaggle (A7) | [notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb](../../notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb), pin vào tag `exp/aux-audit-v1.1`; dùng bản trên `main`, không dùng bản tại tag ([mục 8](#lần-chạy-kaggle-đầu-tiên-lỗi-setup-không-có-kết-quả)) |
| Test | [tests/test_aux_audit_v11.py](../../tests/test_aux_audit_v11.py), [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py) |
| Setup receipt | [reports/aux-audit-v1.1/setup-verification.json](../../reports/aux-audit-v1.1/setup-verification.json) |
| Báo cáo theo dataset | [jazznet](../../reports/aux-audit-v1.1/jazznet), [guitar-techs](../../reports/aux-audit-v1.1/guitar-techs), [aam C1a](../../reports/aux-audit-v1.1/aam/timing_initial_rule.json) |
| Bảng phiên nghe | [reports/aux-audit-v1.1/listening-session.csv](../../reports/aux-audit-v1.1/listening-session.csv) |

## 1. Protocol đã khóa (LOCKED by PhatLavar ngày 22/12/2026)

Protocol được soạn trong một handoff tạm thời, bị gitignore (`.claude/handoff/01-protocol-designer-v1.1.md`, sha256 `8c71538ef8221a0fbaa4a1b21d36d256a04988f26e3ded127199da03cf70cd6e`, được pin trong config). Nó sửa đổi note v1 (sha256 `6383ee3a3d12139be28834a10538f2aa8c148693575dd5bb4384c9dc7ab7c1b1`). Phần này là bản chép lại lâu dài của nó và không sửa sau khi có kết quả.

**Câu hỏi.** Các REJECT của v1 đến từ luật nhãn và luật boundary do implementer chọn. Nếu thay các luật đó bằng luật được MIDI đi kèm và nguồn gốc chính hỗ trợ, thì jazznet và Guitar-TECHS (GT) có đạt các ngưỡng v1 không đổi không?

**Anti-claim.** "Luật mới pass vì đã được khớp theo các lỗi của v1." Sửa đổi này là post-hoc. Các REJECT v1 vẫn được ghi. Mọi ngưỡng giữ nguyên, AAM không quyết định lại, không tải gì mới. Các tiêu chí mới (đánh dấu NEW) được cố định trước khi chạy bất kỳ code v1.1 nào.

**Lý do xem lại (nguồn gốc chính, đọc ngày 22/12).** Paper GT (arXiv 2501.03720) viết mỗi hợp âm được chơi "in root position and with inversions … ascending chromatically up to the 12th fret … 4 seconds per chord". Số đếm khớp với các khối inversion: 624 = 16 file triad × 39 = 3 inversion × 13; 576 = 12 file hợp âm bảy × 48 = 4 × 12. Vì vậy mô hình một dãy chromatic mod 12 duy nhất của v1 là sai. Với jazznet, cả 10 lần trượt A5 của v1 đều ở đầu clip (t = 0), và t = 0 không phải là điểm đổi hợp âm.

**Giới hạn trung thực.** v1 chưa bao giờ gate progressions-small, nhưng `content.json` của v1 đã công bố toàn bộ thống kê pitch class MIDI. Trên máy này không có dữ liệu progression nào chưa được nhìn thấy. Biện pháp giảm thiểu là seed probe A5 mới và nghe thử A8.

### Run identity và thứ tự

| Mục | v1.1 |
|---|---|
| ID / tag | `aux-audit-v1.1` / `exp/aux-audit-v1.1`; config mới `configs/auxaudit/aux-audit-v1.1.json` pin sha256 của note này và của v1 |
| Báo cáo | `reports/aux-audit-v1.1/{jazznet,guitar-techs}/`. Thư mục v1 không bị động tới. A7/A8 của AAM ghi vào `reports/aux-audit/aam/` |
| A0–A2 | Mang từ v1: hash lại archive cục bộ và yêu cầu bằng `provenance.json` của v1; không khớp thì dừng |
| Thứ tự | A3′→A4′→A5′→A6 (luật v1, chạy lần đầu)→A7 chung→A8 chung. Dừng ở lần fail cứng đầu tiên |

### Các thay đổi

| ID | Dataset | Luật (cố định lúc khóa) | Gate |
|---|---|---|---|
| C1 | mọi dataset | A5 bỏ **boundary đầu clip**: boundary suy ra cách đầu file dưới một hop (512/sr). Báo cáo riêng | 90% / ±50 ms của v1 trên các boundary còn lại |
| C1a | AAM | Báo cáo A5 tính lại (kỳ vọng giống hệt: 92,06%) trong `reports/aux-audit-v1.1/aam/timing_initial_rule.json` | không; quyết định AAM vẫn theo v1 |
| J1 | progression jazznet | Thời điểm từng hợp âm từ MIDI: cụm note-on (cụm mới bắt đầu khi cách điểm đầu cụm trước hơn 50 ms). Hợp âm k = [t_k, t_{k+1}); hợp âm cuối kết thúc ở note-off cuối; phần còn lại là X. Mask −40 dB theo năng lượng. Báo cáo max \|t_k − 2k\| so với giả định 60 bpm S3 | clip có số cụm ≠ số numeral → cả clip X. NEW: hơn 2% clip như vậy → FAIL |
| J2 | progression jazznet | Nhãn = template trong 14 quality bằng tập pitch class vang ≥ 50% đoạn hợp âm; không khớp → X. Hòa (min7/maj6, hdim7/min6, sus2/sus4, dim7, aug): D3 | A4 không gate (vòng tròn). Báo cáo độ khớp root theo numeral (I=0, #i/i#=1, triV=1, ii=2, ii#=3, iii=4, IV=5, V=7, V#=8, VI/vi=9) và độ nhất quán chuỗi tương đối trong (pattern, inversion) |
| J3 | jazznet | Tập gate A5 = probe mới gồm **10 clip progression, seed 20261222**, không gồm probe v1; chỉ boundary bên trong (khoảng 30). Probe v1 được chấm lại và chỉ báo cáo | 90% / ±50 ms của v1 |
| J4 | jazznet | Điều tra 3 clip ở 2,016 giây: RMS dB trong [0, 2) so với [2, 4), nốt MIDI trong [0, 2), onset envelope trên 10 frame đầu. Lớp D = detector bỏ sót khi audio nghe được từ đầu; R = hợp âm đầu render im lặng; U = không giải thích được. Thống kê R trên cả 5.876 clip progression | có U → FAIL. NEW: tỷ lệ R > 2% → FAIL. Frame R thành X qua mask |
| G1 | GT | Quality lấy từ tên file. Ứng viên root lấy từ MIDI: template exact = tập đang vang; nếu không có, template ⊂ tập đang vang. Không có ứng viên → X, và hợp âm **vẫn nằm trong mẫu số A4** như không khớp | A4′ = giây khớp / mọi giây có quality được đặt tên ≥ 80%; mask hidden extension như v1 |
| G2 | GT | Phá hòa: (1) lấy ứng viên duy nhất; (2) nếu không, ứng viên bằng root nhất quán theo khối (điểm đầu khối = mode của (root − index) trên các hợp âm có ứng viên duy nhất); (3) nếu không, X. **aug giữ X** | — |
| G3 | GT | Kiểm tra cấu trúc NEW (theo paper): khối 13 (triad) hoặc 12 (hợp âm bảy) root, mỗi bước +1 nửa cung, bắt đầu lại theo inversion. Đo: tỷ lệ giây đã giải có root = điểm đầu khối + index. Báo cáo số hợp âm quan sát so với kỳ vọng (2.192 so với 2.400) và độ ổn định bậc bass trong khối | một lần chơi dưới 80% → mọi hợp âm của nó X. Gộp dưới 80% → FAIL |

### A7, A8 và merge

| Mục | Luật |
|---|---|
| Gói A7 | Một Input mới, `runs/exports/aux-audit-v1.1-nnls-probe.zip`: 10 file AAM (byte và sha256 giống manifest v1) cộng 10 file cho mỗi dataset pass A3′–A6, lấy theo luật seed 20261221 của v1. Nếu không dataset nào pass thì chạy lại ZIP v1 nguyên trạng. Notebook pin vào `exp/aux-audit-v1.1`. Giữ ZIP v1 |
| Merge (mới) | `run.py --stage merge --results <zip>`: kiểm tra sha256 của results ZIP, manifest bằng Input đã pin, commit của tag khớp, sha256 từng input. Ghi `nnls_probe.json` (tiêu chí A7 của v1) và trường A7 của `checks.json`. Từ chối ghi đè một kết quả khác đã có. Không bao giờ sửa receipt v1 của jazznet/GT |
| A8 | Một phiên, 30 đoạn trích, PhatLavar nghe. Mỗi dataset giữ `listening.csv` riêng (luật và seed v1; GT dùng micamp). Thứ tự phát xáo bằng seed 20261222. Merge tính trạng thái A8 theo luật v1 (8/10) |
| Kết cục | Pass A3′–A8 → ADMIT hoặc ADMIT-WITH-MASK như *ứng viên* cho một protocol train sau. Fail → REJECT cả dưới v1.1, được ghi lại; không có v1.2 nếu không có lý do mới |

### Sổ giả định

| ID | Lựa chọn | Nguồn |
|---|---|---|
| V1 | Cấu trúc khối GT 3×13 / 4×12, bước +1 | arXiv 2501.03720 §chords + Table II |
| V2 | MIDI của GT là bản thu độc lập theo từng dây | paper: Fishman Triple Play |
| V3 | Zenodo ghi tín hiệu "may exhibit ≤100 ms misalignment" | trang Zenodo 14963133; rủi ro cho A5 của GT |
| V4 | Audio jazznet render từ MIDI đi kèm | ghi chú code "TiMidity", không từ paper |
| V5 | 0,096 giây là hiệu ứng biên của detector, không phải độ trễ render | khoảng cách bên trong 16–48 ms; kiểm tra bằng J4 |
| V6 | Ngưỡng NEW dùng lại số đã có (2%, 80%) | khóa ở D2 |

### Quyết định lúc khóa (PhatLavar, 22/12/2026, "Duyệt, khóa đi")

- D1: khóa v1.1 như một sửa đổi post-hoc; các REJECT v1 vẫn được ghi.
- D2: khóa các tiêu chí NEW: J1 số cụm lệch > 2% số clip → FAIL; J4 tỷ lệ render im lặng > 2% → FAIL, có U → FAIL; G3 tỷ lệ khớp mẫu root < 80% ở một lần chơi → tất cả X, gộp < 80% → FAIL.
- D3: phương án (b) **agree**: phá hòa bằng nốt bass, nhưng X khi bass không khớp root của numeral (numeral chỉ phủ quyết, không bao giờ gán).
- D4: seed probe A5 mới 20261222.
- D5: A7 chung (một Kaggle Input; A7 của AAM chờ jazznet/GT).
- D6: một phiên A8 gồm 30 đoạn trích, thứ tự phát xáo bằng seed 20261222.
- D7: chấp nhận: không có dữ liệu progression chưa thấy nếu không tải mới; v1.1 không tải gì mới.

## 2. Triển khai và kiểm tra cục bộ

Commit `9ec2d58` trên `main`, tag `exp/aux-audit-v1.1` (đã push). Base revision `05f3cc4`. Config pin sha256 protocol v1.1, sha256 protocol v1 và config v1 (sha256 LF `92adae63…777f`); thông số dataset đọc từ config v1.

- Tải về: không (D7). Archive được hash lại và so với `reports/aux-audit/<ds>/provenance.json` (mang A0 từ v1).
- Lệnh audit: `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage audit --dataset {guitar-techs,jazznet,aam}`, rồi `--stage package --output runs/exports/aux-audit-v1.1-nnls-probe.zip`, rồi `--stage session`.
- Chạy lại: audit jazznet và Guitar-TECHS chạy lại trên code cuối (đã format Black); mọi file báo cáo v1.1 và đoạn trích jazznet giống từng byte với lần chạy đầu.
- Test của implementer: 278 test, 0 failure, 2 skipped (kiểm tra tag khi tag chưa tồn tại); 20 test known-answer mới trong `tests/test_aux_audit_v11.py`; `tools/verify_structure.py` pass (42 notebook); Black sạch.
- CPU smoke: CLI probe (smoke và full) chạy trên Kaggle Input v1.1 thật (cài từ ZIP, `--input-name`, pin manifest, SHA-256 từng file, decode và số frame kỳ vọng cho cả 20 probe); pin manifest sai bị từ chối; export và merge vào một bản sao nháp của báo cáo AAM/jazznet được chấp nhận, commit sai bị từ chối; `package` và `session` từ chối ghi đè. Bản thân NNLS **không** được chạy (Windows không có Sonic Annotator/nnls-chroma). Không có kết quả A7 nào được claim.
- Main session sau implementer: 278 test OK (2 skipped trước khi có tag; test theo tag pass sau khi tạo tag); `tools/verify_structure.py` pass; receipt v1 và config v1 không đổi.
- Kaggle Input: `runs/exports/aux-audit-v1.1-nnls-probe.zip`, sha256 `877ec4e97c906efc0f743d58b119b77503e159d6a4da337137a2cf6b3b560070`, sha256 manifest `4335769289e8212c1cb1704d8576c253e03c0e4dcd82a3d01b0e12e1e6629614`. Nội dung: 10 AAM (member và byte giống Input v1, manifest v1 `f687f2fd…5ff7`) + 10 jazznet (luật seed 20261221 của v1: 5 clip chord + 5 clip progression). Guitar-TECHS dừng ở A5′ nên không có probe. Đầu ra kỳ vọng: `aux-audit-v1.1-nnls-probe-results.zip`.

## 3. Kết quả audit (locally checked; chưa được result-verifier kiểm chứng)

Mọi con số chép từ `reports/aux-audit-v1.1/<ds>/*.json` và setup receipt.

### jazznet

- **A0–A2** pass (mang từ v1): 11.401 file audio (5.876 progression, 5.525 chord), 0 lỗi decode, 74.002,5 giây; bằng v1 ([checks.json](../../reports/aux-audit-v1.1/jazznet/checks.json)).
- **A3′** pass: J1 lệch số cụm 0/5.876 clip progression (0%); max \|t_k − 2k\| = 0,0 giây. **11,31 giờ encodable** (40.716,2 giây); X 27.419,0 giây; OOV 5.867,3 giây; có inversion 26.163,0 giây. Số đếm theo luật J2: unique 12.404, tie-bass-agrees 2.597, tie-numeral-veto 3.048, tie-bass-not-candidate 4.782 ([labels.json](../../reports/aux-audit-v1.1/jazznet/labels.json)).
- **A4′** pass: clip chord giữ gate v1 (3.570 clip, exact 100%, tỷ lệ hidden extension 0). Progression, không gate: 22.831 hợp âm, 15.001 được giải (65,7%); độ khớp root theo numeral 1,0; độ nhất quán chuỗi tương đối 1,0 trên 1.674 nhóm (pattern, inversion) ([content.json](../../reports/aux-audit-v1.1/jazznet/content.json)).
- **A5′** pass: probe mới J3 (seed 20261222, 10 clip progression từ 5.871 ứng viên): **30/30 boundary bên trong = 100%** trong ±50 ms; bỏ 10 boundary đầu clip (C1). Probe v1 chấm lại, không gate: 14 boundary, 100%, bỏ 10 boundary đầu clip. J4: cả 3 clip thuộc lớp D, 0 U; thống kê R 0/5.876 (0%). Mask năng lượng progression: còn 6,64 giờ có nhãn sau mask, 1,67 giờ X bên trong đoạn có nhãn; mask clip chord mang từ v1 (1,49 giờ có nhãn, 1,48 giờ X) ([timing.json](../../reports/aux-audit-v1.1/jazznet/timing.json)).
- **A6** pass (chạy lần đầu): 11.401 file audio được hash và so với 360 reference GuitarSet và 73 reference SWD, 0 trùng; 1.739 nhóm (kích thước trung vị 3) ([leakage.json](../../reports/aux-audit-v1.1/jazznet/leakage.json)). Xem mục 5 về trùng lặp bên trong dataset.
- **A7** pass, đã được result-verifier kiểm chứng: xem [mục 8](#8-kết-quả-a7-chung-22122026).
- **A8** pending: 10 segment lấy mẫu từ 18.571 ứng viên; cột `answer` của [listening.csv](../../reports/aux-audit-v1.1/jazznet/listening.csv) còn trống.

### Guitar-TECHS

- **A0–A2** pass (mang từ v1): 224 file audio = 56 lần chơi × 4 góc thu, 0 lỗi decode, loại 81 mục rác `__MACOSX`, 36.563,2 giây; bằng v1 ([checks.json](../../reports/aux-audit-v1.1/guitar-techs/checks.json)).
- **A3′** pass: 2.192 hợp âm; số đếm luật G2: unique 1.866, không ứng viên 226, aug giữ X 100. **1,91 giờ encodable** (6.877,1 giây); X 2.251,1 giây; OOV 0; có inversion 4.480,8 giây ([labels.json](../../reports/aux-audit-v1.1/guitar-techs/labels.json)).
- **A4′** pass, không mask: khớp 7.236,3 giây trên 8.069,2 giây có quality được đặt tên = **89,7%** (ngưỡng 80%); loại ứng viên exact 7.199,2 giây, subset 37,1 giây, không có 832,9 giây; tỷ lệ nhãn được giải (chẩn đoán) 85,2%. Nhãn cuối: exact + superset 100%, tỷ lệ hidden extension 0,35%. Tỷ lệ G3 gộp **96,1%** (khối theo thứ tự file; ngưỡng 80%), 0 lần chơi bị đặt X; chẩn đoán: gán theo window index 94,6%, theo khoảng nghỉ 78,5%, độ ổn định bass trong khối 85,7%; hợp âm quan sát 2.192 so với kỳ vọng 2.400 (triad 1.000 so với 1.248, hợp âm bảy 1.192 so với 1.152) ([content.json](../../reports/aux-audit-v1.1/guitar-techs/content.json)).
- **A5′ FAIL**: 10 lần chơi (seed v1 20261221, góc thu DI), 456 boundary sau khi bỏ 6 boundary đầu clip, **403/456 = 88,4%** trong ±50 ms (ngưỡng 90%). 12 góc thu nằm ngoài dung sai độ trễ ±20 ms và được ghi thành offset. Mask DI: còn 1,87 giờ có nhãn sau mask ([timing.json](../../reports/aux-audit-v1.1/guitar-techs/timing.json)).
- **A6–A8** not run (dừng ở A5′). Quyết định cơ học: **REJECT** cả dưới v1.1.

### AAM (C1a, chỉ báo cáo)

A5 tính lại với C1: audio 655 boundary, 0 đầu clip, **92,06%**; MIDI 204.389 boundary, 0 đầu clip, 99,98%. Cả hai giống hệt v1 ([timing_initial_rule.json](../../reports/aux-audit-v1.1/aam/timing_initial_rule.json)). Quyết định AAM vẫn theo v1; A7 của AAM đã pass trong lần chạy chung ([mục 8](#8-kết-quả-a7-chung-22122026)), còn A8 đang chờ trong phiên nghe chung (D5, D6).

### Kích thước phiên A8

Phiên chung có **20 đoạn trích, không phải 30** (AAM 10 + jazznet 10), vì Guitar-TECHS fail ở A5′ và không có mẫu A8. Thứ tự phát: `numpy default_rng(20261222).permutation`. Đoạn trích nằm trong `runs/aux-audit-v1.1/listening/session/01.wav`–`20.wav` (bị ignore); câu trả lời ghi vào bảng riêng của từng dataset `reports/aux-audit/aam/listening.csv` và `reports/aux-audit-v1.1/jazznet/listening.csv`.

## 4. Các lựa chọn protocol không cố định (implementer khai báo trong config)

Ghi như sự kiện đã báo cáo; tài liệu này không rút ra kết luận mới từ chúng.

1. **Test vận hành J4 viết sau khi xem 3 clip.** Protocol đặt tên D/R/U nhưng không cố định test số. Implementer viết test (R: có nốt MIDI trong đoạn đầu và mọi frame RMS của đoạn đó < −40 dB; D: cụm đầu cách t = 0 dưới 1 hop, có nốt MIDI trong đoạn đầu, frame to nhất trong 10 frame RMS đầu ≥ −40 dB, không có onset phát hiện nào trong 50 ms quanh cụm đầu; còn lại là U) sau khi xem sơ bộ nốt MIDI, mức RMS và onset của 3 clip, trước khi chạy thống kê và gate A5′.
2. **G3 gán khối theo thứ tự file.** Hợp âm thứ j của file thuộc khối j // size, index j % size. Implementer chọn cách này sau khi liệt kê ứng viên root theo từng cửa sổ của 7 lần chơi. Danh sách đó cho thấy người chơi P1 có 12 hợp âm mỗi khối (triad và hợp âm bảy, có một cửa sổ 4 giây trống giữa các khối) còn P2 có 13 mỗi khối (triad không nghỉ, hợp âm bảy có nghỉ), nên kích thước 13/12 của protocol (giả định V1) không khớp triad của P1 hay hợp âm bảy của P2. Cả ba cách gán đều được báo cáo (thứ tự file 96,1%, window index 94,6%, theo khoảng nghỉ 78,5%); chỉ thứ tự file dùng làm gate. Implementer báo cáo điều này không làm đổi quyết định (GT dừng ở A5′).
3. **Cách đọc bảng numeral.** Numeral được đọc không phân biệt hoa thường sau khi bỏ chữ `7` ở cuối (nên i = 0, IV7 = 5, VI7 = 9); numeral nằm ngoài bảng phủ quyết mọi trường hợp hòa.
4. **Định nghĩa "khớp" của A4′.** "Khớp" = có ít nhất một ứng viên G1, nên các hợp âm X do G2/G3/aug mà có ứng viên vẫn tính là khớp; tỷ lệ nhãn được giải (85,2%) được báo cáo như chẩn đoán.
5. **Vị trí gate.** J1 gate ở A3′, G3 ở A4′, J4 ở A5′.
6. **Pool A8 của jazznet.** Hợp âm progression, nay có nhãn trong v1.1, được đưa vào pool ứng viên A8.
7. **Seed probe A5′ của GT.** A5′ của GT giữ seed v1 20261221 (seed mới của J3 áp dụng cho jazznet).

## 5. Trùng lặp bên trong jazznet (không gate)

A6 tìm thấy **1.602 nhóm (3.439 clip) audio giống từng byte bên trong jazznet, toàn là clip chord, mà tên file mang nhãn khác nhau** (ví dụ `A-1-aug-chord-0`, `C#-1-aug-chord-2`, `F-1-aug-chord-1`) ([leakage.json](../../reports/aux-audit-v1.1/jazznet/leakage.json), trường `within_duplicates`). A6 chỉ gate trên trùng với GuitarSet/SWD, nên điều này không đổi trạng thái nào. Nó được ghi lại vì quan trọng cho bất kỳ protocol train nào sau này.

## 6. Hành động tiếp theo được phép (thủ công, PhatLavar)

Đã xong ngày 22/12/2026: chạy A7 trên Kaggle, đưa results ZIP về và merge lần đầu (mục 8). Còn lại:

1. Điền **A8** cho 20 đoạn trích: nghe `runs/aux-audit-v1.1/listening/session/01.wav`–`20.wav` theo thứ tự trong [listening-session.csv](../../reports/aux-audit-v1.1/listening-session.csv). Ghi agree / disagree / unsure vào cột `answer` của bảng từng dataset ([AAM](../../reports/aux-audit/aam/listening.csv), [jazznet](../../reports/aux-audit-v1.1/jazznet/listening.csv)), và giải thích mọi disagree trong cột `note`.
2. Chạy lại merge với đúng ZIP đó: `python -I -m acr.experiments.auxaudit.run --config configs/auxaudit/aux-audit-v1.1.json --stage merge --results runs/imports/aux-audit-v1.1-nnls-probe-results.zip`.
3. Kiểm tra cột `note` bằng tay. Theo luật v1 đã khóa, A8 fail nếu dưới 8/10 agree **hoặc** còn disagree nào không được giải thích. Code merge (`a8_status` trong [amend.py](../../src/acr/experiments/auxaudit/amend.py)) chỉ kiểm tra số lượng, nên trạng thái A8 và quyết định mà nó in ra không bao gồm điều kiện thứ hai.
4. Sau đó result-verifier (mode B) kiểm tra AAM (v1) và jazznet (v1.1) đến A8 và áp dụng luật quyết định đã khóa.

Chưa được phép: train với bất kỳ dataset nào trong số này, nhận dataset, làm v1.2 cho Guitar-TECHS khi không có lý do mới, hoặc tải dữ liệu (SECD, isolated-guitar-chords, CASD, progressions-medium).

## 7. CHƯA kiểm chứng

- Nghe thử A8. Với A7, xem các giới hạn trong [mục 8](#chưa-kiểm-chứng-với-a7).
- Chưa có lượt result-verifier nào trên A0–A6 của v1.1 hay báo cáo C1a.
- Từ protocol: chuỗi root theo từng file của GT, thứ tự inversion trong một file, nguyên nhân chênh lệch 2.192 so với 2.400, độ trễ render của TiMidity, và ý nghĩa trường inversion của progression jazznet.
- Danh sách root theo cửa sổ của 7 lần chơi GT mà implementer xem (lựa chọn 2) tự nó không phải receipt; receipt ghi kích thước khối và tỷ lệ theo từng lần chơi.

## 8. Kết quả A7 chung (22/12/2026)

File trả về: `runs/imports/aux-audit-v1.1-nnls-probe-results.zip`, sha256 `9fab6468ad70dd97ee1426155224714072e9a8823de58d51ef5f799cd8212204`. Receipt đã merge nằm trong commit `6bc0af8`. Result-verifier đã kiểm tra độc lập (mode B) bằng script riêng. Gate là luật A7 đã khóa của v1: fail nếu trích xuất lỗi ở bất kỳ probe nào.

| A7 | AAM | jazznet |
|---|---|---|
| Trích xuất thành công | 10/10 | 10/10 |
| Số frame NNLS − số frame kỳ vọng (dung sai ±1) | 0 ở cả 10 | 0 ở cả 10 |
| Hữu hạn / không âm (báo cáo) | 10/10 | 10/10 |
| Giây CPU trên mỗi giờ audio | 43,277 | 94,848 |
| Kết luận | **PASS** | **PASS** |
| Receipt | [nnls_probe.json](../../reports/aux-audit/aam/nnls_probe.json), [checks.json](../../reports/aux-audit/aam/checks.json) | [nnls_probe.json](../../reports/aux-audit-v1.1/jazznet/nnls_probe.json), [checks.json](../../reports/aux-audit-v1.1/jazznet/checks.json) |

Verifier cũng xác nhận manifest trong kết quả giống từng byte với manifest trong Kaggle Input, commit được ghi bằng tag (`9ec2d58`), và cả 20 hash probe khớp với file trong Input và audio gốc trên máy.

**A8 vẫn đang chờ** (20 đoạn trích, chưa trả lời đoạn nào), nên chưa có quyết định nhận cho dataset nào. Trong cả hai file `checks.json`, `mechanical_decision_so_far` vẫn ghi "pending (A7/A8 not yet returned)"; chuỗi cố định này đã cũ đối với A7.

### CHƯA kiểm chứng với A7

- Giá trị chroma, cờ hữu hạn/không âm, số frame xuất ra và việc trích xuất thành công đều theo báo cáo của lần chạy: chroma không được trả về và không chạy lại trên Linux.
- Thời gian CPU chỉ được kiểm tra về phép tính.
- Việc lần chạy dùng đúng commit và công cụ đã nêu là do lần chạy tự báo cáo. ZIP không ghi notebook nào đã chạy.
- Chất lượng chroma chưa được đánh giá.

### Lần chạy Kaggle đầu tiên: lỗi setup, không có kết quả

Lần chạy a02 đầu tiên trên Kaggle lỗi ở cell setup, trước khi NNLS chạy, và không tạo ra kết quả nào. Cell này chạy `unittest` với tên có dấu chấm (`tests.test_aux_audit`), và tên đó không import được vì `tests/` không có `__init__.py`. Nguyên nhân suy ra là một package `tests` khác trên Kaggle che mất thư mục này; lỗi đã được tái hiện trên máy bằng một package như vậy. Commit `ec32f44` sửa cell bằng cách dùng test discovery và thêm một kiểm tra vào [tests/test_notebook_setup.py](../../tests/test_notebook_setup.py).

- Tag `exp/aux-audit-v1.1` không bị dời. Bản a02 tại tag vẫn giữ dòng cũ và không được dùng; hãy dùng bản trên `main`. Code mà a02 checkout vẫn là code tại tag.
- a01 giữ nguyên lỗi này theo quyết định của PhatLavar, vì nó là bản ghi v1 đã được thay thế.
- [setup-verification.json](../../reports/aux-audit-v1.1/setup-verification.json) không được tạo lại. File này vẫn có hash trước khi sửa của a02 và `tests/test_notebook_setup.py`, và hash trước khi merge của `checks.json` và `nnls_probe.json` của jazznet.

### Ràng buộc cho protocol train sau này: công thức NNLS

- Đúng như đã khóa, A7 probe transform gốc của [nnls.py](../../src/acr/data/nnls.py) (rollon 0).
- Teacher F hiện tại (B13 +Billboard, sha256 checkpoint `8e0b61a3…0b10`) được train trên cache rollon 1. [chroma.py](../../src/acr/data/chroma.py) tạo một transform rollon 1 riêng cho GuitarSet và SWD, và đọc chroma Billboard như bản phát hành. [Config B13](../../configs/baselines/billboard-mixture.json) nêu công thức này, và metadata đầu vào trong results ZIP của B13 ghi `spectral_rollon_percent: 1` cho lần chạy F. Bản phát hành Billboard ghi mức 1% ([hướng dẫn admission](BILLBOARD_ADMISSION_INSTRUCTION-VIE.md)). Các lần chạy B11/B12 trước đó dùng rollon 0.
- Vì vậy protocol train sau này phải cố định một công thức cho mọi nguồn. A7 chưa thử rollon 1 trên AAM hay jazznet.
