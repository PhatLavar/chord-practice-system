# Dàn ý báo cáo đồ án chuyên ngành

[English](REPORT_OUTLINE.md). Bản tiếng Việt này đầy đủ, không phải bản tóm tắt; báo cáo có thể sẽ được viết bằng tiếng Việt từ file này.

**Trạng thái: dàn ý đề xuất, tạo ngày 13/12/2026 theo yêu cầu của PhatLavar. Đây không phải tài liệu kết quả.** PhatLavar quyết định báo cáo gồm: ý tưởng + thí nghiệm khả thi nhỏ + kết quả + kế hoạch cho khóa luận tốt nghiệp. Chuỗi bằng chứng là Step 0 → T1 → S2a dev → S2a test ([AI_HANDOFF.md](../../AI_HANDOFF.md)).

Quy tắc cho dàn ý này và cho báo cáo viết từ nó:

- Mọi câu nói về kết quả bên dưới đều chép từ một tài liệu hoặc receipt đã verify và có link tới nguồn. Dàn ý không thêm số, diễn giải hay kết luận mới.
- **Claim được phép** = câu được ghi là được phép trong tài liệu dẫn nguồn. Trích nguyên văn; không làm mạnh thêm.
- **Không được phép** = được ghi là không được phép trong tài liệu dẫn nguồn. Không viết vào báo cáo, kể cả khi viết nhẹ đi.
- **Chưa verify** = được liệt kê là chưa verify trong receipt. Giữ nhãn này trong báo cáo.
- **Đề xuất trong dàn ý này** = chưa được ghi ở đâu trong repository trước dàn ý này; cần PhatLavar quyết định.
- **Tự viết tay** = phần văn xuôi, hình và tài liệu tham khảo do PhatLavar viết. Dàn ý không bịa trích dẫn nào; tài liệu cần thu thập được đánh dấu TODO.
- Từ trạng thái theo quy tắc dự án: proposed, implemented, locally checked, user running, received, verified, deferred. Không so sánh tiêu đề giữa metric, vocabulary, split, corpus hay frontend khác nhau (quy tắc dự án trong `.claude/agents/RULES.md`, quy tắc 7).

## Chương 1. Mở đầu

**Mục đích.** Nêu bài toán, lý do cần model student nhẹ, câu hỏi nghiên cứu của thí nghiệm khả thi và các đóng góp, chỉ phát biểu dưới dạng phát hiện đã verify.

**Ý chính.**

- Ứng dụng ([AI_HANDOFF.md §2](../../AI_HANDOFF.md)): audio bài hát nhiều nhạc cụ → hợp âm có mốc thời gian để người tập đánh đệm theo; không phải chỉ guitar hay phân loại hợp âm rời.
- Vì sao cần student: một student gọn thay cho teacher lớn. Số parameter active đo được ([S1](../student/S1_INSTRUCTION-VIE.md)): student 401.578, F frozen 3.021.482, E 21.315.409. Lưu ý đã ghi, trích nguyên văn: "chưa phải benchmark tốc độ inference hay accuracy" (bản tiếng Anh: "This is parameter reduction, not an inference-speed or accuracy benchmark.").
- Đóng góp dự định ban đầu ([AI_HANDOFF.md §2](../../AI_HANDOFF.md)): một student gọn học từ annotation của người cộng teacher dạng frame F và teacher dạng event E. Bằng chứng đã thu hẹp hướng này (Chương 4): S1 không qua screen, Step 0 bỏ vai trò boundary của E, và phương pháp được kiểm tra là một teacher F frozen cộng decode HMM. Thuật ngữ đã ghi ([S2a](../student/S2A_INSTRUCTION-VIE.md)): "segment-structured pseudo-labeling / self-training", không phải KD hai teacher.
- Câu hỏi nghiên cứu, nguyên văn từ protocol đã khóa của S2a ([S2a §1](../student/S2A_INSTRUCTION-VIE.md)): khi một student gọn học từ pseudo-label của F frozen trên những bài chưa từng thấy, nhãn được làm nhất quán theo đoạn bằng F + HMM (Step 0 H1, λ = 3.0344) có giúp nhiều hơn nhãn argmax của F hoặc nhãn F làm mượt Gaussian có cùng tỉ lệ đổi hay không? Gain (nếu có) có lớn hơn một student chỉ học nhãn người rồi decode bằng HMM hay không? (Trích câu hỏi bằng bản tiếng Việt của tài liệu S2a khi viết báo cáo.)
- Đóng góp, mỗi mục là một phát hiện đã verify (chi tiết và nguồn ở Chương 3–5):
  1. Quy trình đánh giá đăng ký trước: protocol khóa, gate cố định trước output, test một lần có ledger, receipt verify độc lập (Chương 3).
  2. Kết quả âm: trên Billboard dev đã lộ, F + HMM calibrate trên train bằng hoặc hơn E13 và B21-B về segmentation mà không mất Tetrads; gate đã khóa bác bỏ vai trò boundary của E ([Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md); một seed, là screen).
  3. Teacher: KEEP-HMM trên Billboard test giữ lại ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)).
  4. Khả thi: pseudo-label từ F frozen cải thiện student trên Billboard test giữ lại, một lần, 3 seed; CONFIRMED ([S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)).
  5. Kết quả âm: claim cấu trúc đoạn bị bác bỏ trên cả dev và test ([S2a §6–7](../student/S2A_INSTRUCTION-VIE.md)).

**Bảng/hình.** Tùy chọn: sơ đồ pipeline một trang (audio → chroma NNLS24 → F frozen → HMM → pseudo-label → student). Đề xuất trong dàn ý này; tự vẽ dựa trên [PROJECT_STRUCTURE.md](../architecture/PROJECT_STRUCTURE.md) và [S2a §1](../student/S2A_INSTRUCTION-VIE.md).

**Không được phép ở chương này.** Bất kỳ claim nào về độ trễ hay thời gian thực. Đã ghi ([báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT.md)): "Current offline, bidirectional/crop-context baselines do not establish a live/causal latency guarantee" (baseline hiện tại là offline, hai chiều/theo ngữ cảnh crop, chưa bảo đảm độ trễ live/nhân quả). Bất kỳ claim nào rằng KD hai teacher có hiệu quả.

**Tự viết tay.** Động lực từ hệ thống luyện tập (người tập cần gì ở một timeline hợp âm); một đoạn về lý do model gọn quan trọng cho ứng dụng, không đưa số tốc độ; hướng dẫn đọc các chương.

## Chương 2. Cơ sở lý thuyết và các nghiên cứu liên quan

**Mục đích.** Cung cấp các khái niệm cần cho Chương 3–5 và đặt công trình vào bối cảnh các phương pháp hiện có. Số liệu từ tài liệu khác chỉ là bối cảnh, trên split khác.

**Ý chính.**

- Nhận dạng hợp âm tự động (ACR): phân loại theo frame so với dự đoán theo đoạn/event; nhãn hợp âm Harte; vocabulary BTC 170 class (12 root × 14 quality, N và X) mà F và student dùng ([báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md), bảng kiến trúc).
- BTC, model frame dạng Transformer hai chiều, repository của tác giả [BTC-ISMIR19](https://github.com/jayg996/BTC-ISMIR19), được pin trong [UPSTREAM.md](../../src/acr/vendor/btc/UPSTREAM.md). Teacher F thuộc họ này (8 block, width 128); dự đoán bằng argmax theo frame.
- Model chuỗi event TE-DS (Kim và Park, ICASSP 2026, [arXiv 2604.24386](https://arxiv.org/html/2604.24386v1)): họ của teacher E ([LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)).
- Pseudo-labelling / self-training từ teacher BTC: Phan et al., arXiv 2602.19778. Đã ghi trong [S2a](../student/S2A_INSTRUCTION-VIE.md): pseudo-label argmax hard ở stage 1 giữ 100% frame; quy tắc selective-KD (0.1/0.9) là trọng số KD ở stage 2; Phan train hai stage; α = 0.3 là giá trị Eq. 3 của Phan. Đã ghi trong [Step 0 §4](../baselines/STEP0_F_HMM_CONTROL-VIE.md): gain đến từ khoảng 1.000+ giờ audio không nhãn; "Nhận định cuối được ghi lại từ trao đổi; tài liệu này không đọc lại paper". Giữ nhãn đó.
- Decode HMM / Viterbi trên posterior theo frame: arXiv 2512.22621 §5.1 dùng xác suất tự chuyển cố định (β = 0.15), không khớp số lần đổi; khớp số lần đổi là adaptation của dự án này ([đính chính trong Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)). Korzeniowski và Widmer, arXiv 1702.00178.
- Harmony Transformer và bài báo event là nguồn cảm hứng cho adaptation có nhận biết boundary B21; "not a faithful reproduction of either full paper" (không phải tái lập trung thực toàn bộ bài báo nào) ([AI_HANDOFF.md §6](../../AI_HANDOFF.md), [B21](../baselines/E_SEGMENTAL-VIE.md)).

**Bảng 2.1 Mốc tài liệu (chỉ là bối cảnh; corpus, split, vocabulary và metric khác nhau; không so sánh tiêu đề).** Chép từ [T1, "Mốc tài liệu"](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md) và [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md):

| Nguồn | Thiết lập / số đã ghi | Ghi ở |
|---|---|---|
| arXiv 2512.22621 §5.1/§5.7 | corpus pop 1.213 bài gồm cả Billboard, chia 60/20/20; HMM β cố định; số lần chuyển mỗi bài 167 → 102; accuracy/root/third/seventh không đổi | T1 |
| Phan et al., arXiv 2602.19778 | tập trộn 600 bài gồm cả Billboard, test 120 bài; teacher BTC trọng số gốc Tetrads 64.25, Seg 80.43, không HMM; chưa rõ trùng lặp với dữ liệu train của BTC | T1 |
| Korzeniowski & Widmer, arXiv 1702.00178 | Billboard ID ≥ 1000, 171 bài test, WCSR majmin 25 class: 77.6 / 78.1 (majority voting) / 78.9 (HMM) | T1 |
| BTC (Bảng 2 của Kim và Park; Bảng 1 của BTC gốc) | 471 bài pop, five-fold: Tetrads 65.5; BTC không train trên Billboard | LITERATURE_COMPARISON, T1 |
| TE-DS / pTE-DS (Kim và Park, ICASSP 2026) | cùng 471 bài: Tetrads 72.0 / 73.2 | LITERATURE_COMPARISON |

Lưu ý đã ghi ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)): các nguồn này chỉ được protocol designer đọc một phần, không đọc lại cho tài liệu đó. Quy tắc đã ghi ([LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)): tránh bảng "cải thiện của chúng tôi" so giữa các bài báo.

**Tài liệu cần thu thập (TODO, tự làm; dàn ý không bịa trích dẫn nào).**

- TODO: bài báo BTC, ISMIR 2019 (mục tham khảo đầy đủ).
- TODO: Kim và Park, ICASSP 2026 (TE-DS, arXiv 2604.24386).
- TODO: Phan et al., arXiv 2602.19778 (đọc lại trước khi trích số; con số 1.000+ giờ chỉ ghi từ thảo luận).
- TODO: arXiv 2512.22621 (tên bài và tác giả chưa được ghi trong repository).
- TODO: Korzeniowski và Widmer, arXiv 1702.00178.
- TODO: Harmony Transformer (bài báo dùng cho B21).
- TODO: bài báo bộ dữ liệu McGill Billboard; GuitarSet; Schubert Winterreise Dataset (SWD); chroma Chordino/NNLS.
- TODO: mir_eval (thư viện: [mir_eval chord.py](https://github.com/mir-evaluation/mir_eval/blob/main/mir_eval/chord.py)); cú pháp hợp âm Harte.
- TODO: tài liệu chung về self-training / pseudo-labelling và knowledge distillation (repository chưa ghi nguồn nào).
- Bối cảnh tùy chọn: Byambatsogt et al., Sensors 2020; Ishikawa và Nakashika, IEICE 2025 (cả hai có trong [LITERATURE_COMPARISON.md](../baselines/teacher-review/LITERATURE_COMPARISON.md)).

**Tự viết tay.** Giải thích ngắn về chroma, posterior theo frame, Viterbi với phạt đổi hợp âm và pseudo-labelling; một đoạn về vị trí của công trình (adaptation stage 1 của Phan et al. ở quy mô nhỏ, kèm một control về decode).

## Chương 3. Dữ liệu và protocol đánh giá

**Mục đích.** Mô tả corpus, split, feature và metric, và trình bày kỷ luật đăng ký trước như một điểm mạnh về phương pháp của dự án.

**Ý chính: dữ liệu.**

| Corpus | Split dùng | Vai trò và giới hạn | Nguồn |
|---|---|---|---|
| Billboard | representative: `train_labeled` 367, dev (`validation`) 110, `test` 111 (131 dòng test → 111 representative), `train_hidden` 146 | Annotation chính thức cộng chroma Chordino/NNLS được cung cấp; không có audio gốc được admit. `train_hidden` được giữ cho pseudo-labelling từ P0; F chưa từng train trên nó. Dev đã lộ nhiều lần; test được chấm một lần bởi T1 và một lần bởi S2a | [splits/billboard-v1.csv](../../splits/billboard-v1.csv), [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [S2a](../student/S2A_INSTRUCTION-VIE.md), [AI_HANDOFF.md §7](../../AI_HANDOFF.md) |
| GuitarSet | player 00–03 (240) train, player 05 (60) dev; player 04 `test` (60) được bảo vệ, không chấm | Guitar acoustic, miền phụ; dev là tập chọn checkpoint của F | [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md) |
| SWD | fold 0: 38 bản ghi train (19 tác phẩm), 10 validation (5 tác phẩm); không có vai trò test | Giọng hát/piano; tập chọn checkpoint của F | [T1 §1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md) |

- Feature: chroma NNLS24 rollon-1 toàn bản ghi (bass 12 + treble 12) ([AI_HANDOFF.md §4](../../AI_HANDOFF.md)). Chroma không khôi phục được chi tiết CQT ([AI_HANDOFF.md §7](../../AI_HANDOFF.md)).
- Chroma Billboard được cung cấp chỉ kiểm chứng nhận dạng trên feature có sẵn, không kiểm chứng toàn bộ đường trích xuất từ audio cho bài mới ([báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT-VIE.md)).

**Ý chính: metric** ([STANDARD_EVALUATION.md](../evaluation/STANDARD_EVALUATION.md), [T1 §1 Metric](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)).

| Metric | Định nghĩa đã ghi |
|---|---|
| Chính | Tetrads theo reference thô, trọng số theo thời lượng (`mir_eval.chord.tetrads`, mir_eval 0.8.2), gộp theo corpus |
| Phụ | Root, MajMin, Triads, Sevenths |
| Boundary | P/R/F1 ở ±0.1/0.2/0.5 s; boundary bên trong, bỏ hai đầu, gộp các đoạn giữ cùng hợp âm, ghép một-một |
| Phân đoạn | over-/under-segmentation, Seg = min(over, under) (quy ước mir_eval, Step 0 A4) |
| Khác | số lần đổi mỗi bài; recall theo quality |
| Bất định | bootstrap ghép cặp (theo cụm) trên bản ghi, 10.000 lần lấy mẫu; không dùng làm gate ở Step 0 và S2a; điều kiện G2 của T1 dùng cận dưới CI |

**Ý chính: kỷ luật đăng ký trước (đề nghị viết thành mục riêng, 3.3).** Mỗi mục là thực hành đã ghi, có bằng chứng:

- Quy tắc: giả thuyết, anti-claim, control, split, metric, ngân sách, selection và gate được khóa trước khi có code hay kết quả; không đổi gate sau khi thấy kết quả; giữ kết quả âm (quy tắc dự án, `.claude/agents/RULES.md`; quy ước làm việc ở [AI_HANDOFF.md §8](../../AI_HANDOFF.md)).
- Protocol khóa với hash nội dung: ghi chú Step 0 `c58f3314…5f32`; ghi chú T1 `abfddf12…1039` và config đã commit `10a5c1ce…`; ghi chú test S2a `8f9eb0d1…9f27` được pin trong [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json). Tất cả do PhatLavar khóa ([Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)).
- Test một lần có ledger: T1 [test-ledger.json](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) (đọc 111 member `full.lab`, validity V chạy trước test); S2a [test-ledger.json](../../reports/student/s2a-pseudo-labels/test/test-ledger.json) (0 file test được đọc trước ledger; lần chạy thứ hai bị từ chối với `TestAlreadyOpened`).
- Không bao giờ dùng nhãn hidden: S2a chỉ dùng feature, `full.tar.xz` không bao giờ được mở cho bài hidden hay test ([S2a §1](../student/S2A_INSTRUCTION-VIE.md)); λ và σ chỉ lấy từ train.
- Verify độc lập: Step 0 chấm lại khớp trong 5e-13; T1 chấm lại sai khác tối đa 1.4e-13; S2a dev hai receipt thống nhất, chấm lại trên CPU 1.4e-14; S2a test chấm lại 6.4e-14 (receipt ở Phụ lục A).
- Giữ lại các screen thất bại: B20, B21, selector E frozen, S1 (Chương 4).
- Mỗi thí nghiệm đều nói rõ là adaptation hay reproduction (Step 0, T1, S2a đều là adaptation).

**Bảng/hình.** Bảng 3.1 (dữ liệu, ở trên); Bảng 3.2 (metric, ở trên); Bảng 3.3 "kỷ luật → file bằng chứng" (danh sách trên viết thành bảng). Hình tùy chọn: dòng thời gian khóa protocol → chạy → verify cho từng thí nghiệm, ngày lấy từ [AI_HANDOFF.md §9](../../AI_HANDOFF.md) (đề xuất trong dàn ý này).

**Không được phép.** Gọi kết quả Billboard dev là khái quát hóa (dev đã lộ); gọi các dòng dev GuitarSet/SWD là dữ liệu giữ lại.

**Tự viết tay.** Vì sao đăng ký trước quan trọng với một nghiên cứu nhỏ có dữ liệu dev đã lộ; giải thích ngắn về ledger và quy tắc "test một lần" cho người đọc chưa quen.

## Chương 4. Teacher: từ teacher event E đến F + HMM

**Mục đích.** Giải thích cách chọn teacher: teacher event/boundary E cho kết quả âm; decode có cấu trúc trên F thay thế vai trò boundary của E (Step 0); sau đó F + HMM được kiểm chứng một lần trên test giữ lại (T1).

### 4.1 Lịch sử teacher E (đã đóng, kết quả âm)

Ý chính, mỗi ý lấy từ [AI_HANDOFF.md §6](../../AI_HANDOFF.md) và các tài liệu được link (thí nghiệm đã đóng; code ở tag `legacy/pre-refactor-2026-12-11`, xem [EXPERIMENTS.md](../EXPERIMENTS.md)):

| Nghiên cứu | Phát hiện đã ghi | Tài liệu |
|---|---|---|
| B13 | Billboard dev Tetrads F 49.80, E 25.13 (mốc chroma ba corpus; tạm thời) | [B13](../baselines/BILLBOARD_MIXTURE_INSTRUCTION-VIE.md) |
| B20 | Warmup encoder TE-DS; Billboard nhận dạng +1.13 nhưng GuitarSet −1.08 và boundary F1 −3.59; screen thất bại | [B20](../baselines/E_ENCODER_WARMUP-VIE.md) |
| B21 | B / C Billboard Tetrads 48.25 / 44.96 so với control frame A 50.50; cả hai không qua screen | [B21](../baselines/E_SEGMENTAL-VIE.md) |
| Selector E frozen | gain useful-mass trung bình +0.488, dưới gate cố định +1 điểm | [selector](../student/E_SELECTOR_QUALIFICATION-VIE.md) |
| S1 | Billboard Tetrads human/F/E/FE 46.606/46.752/46.343/46.567; screen FE thất bại | [S1](../student/S1_INSTRUCTION-VIE.md) |

Giới hạn đã ghi của các kết quả âm này, trích nguyên văn (dịch từ bản tiếng Anh của AI_HANDOFF): "A failed B21 improvement screen does not prove it cannot teach a student" (một screen cải thiện B21 thất bại không chứng minh B21 không thể dạy student) ([AI_HANDOFF.md §6](../../AI_HANDOFF.md)); kết quả S1 "does not disprove all two-teacher or soft KD" (không bác bỏ mọi dạng KD hai teacher hay soft KD) ([AI_HANDOFF.md](../../AI_HANDOFF.md), trạng thái ngày 9/12/2026).

### 4.2 Step 0: control F + HMM (dev, CPU, không train)

[Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), [receipt kết quả](../../reports/baselines/step0-f-hmm-control/result-verification.json).

- Câu hỏi (đã khóa): decode Viterbi trên F frozen, với phạt đổi hợp âm calibrate trên train, có cho segmentation trên Billboard dev ít nhất bằng E13 và B21-B mà không mất Tetrads hay không?
- Calibrate chỉ trên train: λ_count = 3.0344 (33.981 lần đổi so với 33.645 lần đổi của reference).
- Bảng 4.1: bảng chính Billboard dev (A0, H1, H2, E13, B21B), chép từ Step 0 §3.
- Gate: ΔT(H1 − A0) = +0.34; H1 so với E13 ΔB +47.46, ΔS +54.00; H1 so với B21B ΔB +12.45, ΔS +8.37; **REFUTED cho cả hai**.
- Kết cục đã khóa: bỏ vai trò boundary của E; segmentation F + HMM trở thành mặc định và là control bắt buộc; mọi vai trò của E chỉ được là identity, và cần bằng chứng mới.
- Claim được phép: "trên Billboard dev, F + HMM calibrate trên train bằng hoặc hơn E13 và B21-B về segmentation mà không mất Tetrads." Không được phép: significance hay khái quát hóa (một seed, dev đã lộ, không có test set); bất kỳ kết luận nào về thông tin identity của E.
- Ghi chú đính chính đã ghi: 2512.22621 dùng β cố định, khớp số lần đổi là adaptation của dự án; kết quả không đổi.
- Hình 4.1 (tùy chọn): quét λ trên dev D1 (Tetrads và BF1@0.2 theo λ), lấy từ bảng D1 ở Step 0 §3 / [summary.json](../../reports/baselines/step0-f-hmm-control/analysis/summary.json). Diagnostic, không phải gate.

### 4.3 T1: baseline teacher frozen (test giữ lại, một lần)

[T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [receipt kết quả](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json), [main-table.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/main-table.csv).

- Arm: A0 (F argmax), S1 (làm mượt Gaussian khớp số lần đổi trên train, σ 4.30517578125), H1 (F + Viterbi, λ 3.0344).
- Bảng 4.2: bảng chính Billboard test (A0 / S1 / H1): Tetrads 47.30 / 47.50 / 47.73; BF1@0.2 43.90 / 40.60 / 51.29; Seg 74.17 / 75.32 / 76.97; số lần đổi mỗi bài 192.80 / 96.78 / 96.64 (reference 107.62). Chép đủ các cột từ T1 §3.
- Bảng 4.3: bảng gate: G1 ΔTet +0.42; G2 ΔBF1@0.2 +7.39 [CI ghép cặp 95% 5.82, 8.96], ΔSeg +2.81; G3 so với S1 ΔBF1@0.2 +10.69, ΔTet +0.23. **KEEP-HMM**.
- Diễn giải được protocol cho phép (chép, không mở rộng): S1 và H1 có số lần đổi gần như bằng nhau trên test, nhưng làm mượt làm BF1@0.2 thấp hơn A0 (40.60 so với 43.90) trong khi F + HMM làm tăng nó (51.29). "Vì vậy lợi ích segmentation của H1 nằm ở vị trí đặt biên, không chỉ ở việc đổi hợp âm ít hơn."
- Claim được phép (receipt): "Trên Billboard test giữ lại (111 representative, một lần), F + HMM calibrate trên train: KEEP-HMM; ΔBF1@0.2(H1 − A0) = +7.39 [bootstrap cụm ghép cặp 95% 5.82, 8.96]; ΔTet(H1 − A0) = +0.42 [0.15, 0.71]; ΔBF1@0.2(H1 − S1) = +10.69; ΔTet(H1 − S1) = +0.23."
- Không được phép: significance vượt quá CI; khái quát hóa trên GuitarSet/SWD; xếp hạng so với hệ thống đã công bố; "λ tối ưu" lấy từ đường cong test; E trên test; mọi claim vượt quá một F frozen và một seed.
- Hình 4.2: đường cong đánh đổi theo λ từ [lambda-curve.csv](../../reports/teachers/t01-frozen-teacher-baseline/analysis/lambda-curve.csv), đánh dấu λ_count; các điểm test chỉ để báo cáo (D6); các điểm của đường cong λ CHƯA được verify độc lập.
- Hình 4.3: timeline đăng ký trước (reference, A0, S1, H1) cho bài test [0010](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/0010/reference.lab) (ID test đầu tiên) và [1182](../../reports/teachers/t01-frozen-teacher-baseline/analysis/timelines/1182/reference.lab) (bài có ΔTet theo bài ở trung vị, +0.17).
- Các dòng GuitarSet/SWD chỉ được xuất hiện với nhãn "dev đã lộ qua selection, chỉ báo cáo, CHƯA verify độc lập".

**Tự viết tay.** Câu chuyện vì sao thử E rồi bỏ (ngắn, đúng sự thật); vẽ Hình 4.2 và 4.3 (chưa có code vẽ cho các hình này; viết script vẽ là một việc riêng).

## Chương 5. Thí nghiệm khả thi S2a: pseudo-label từ F + HMM frozen

**Mục đích.** Trình bày thí nghiệm khả thi nhỏ: thiết kế, kết quả dev, kết quả test một lần và các claim còn đứng vững.

### 5.1 Thiết kế (PhatLavar khóa ngày 11/12/2026)

[S2a §1](../student/S2A_INSTRUCTION-VIE.md), [config](../../configs/student/s2a-pseudo-labels.json).

- Loại: adaptation stage 1 của Phan et al. (train joint một stage, target có cấu trúc HMM), không phải reproduction.
- Anti-claim cần loại trừ: gain có thể chỉ đến từ thêm feature trong miền hoặc self-training, từ việc giảm tỉ lệ đổi một cách chung chung, hoặc từ làm mượt output mà HMM lúc inference đã cho sẵn.
- Bảng 5.1 các arm: a (chỉ nhãn người), b (F argmax), c (F làm mượt Gaussian, σ khớp số lần đổi của d mà không dùng nhãn), d (F + Viterbi, λ 3.0344, treatment); a+HMM và d+HMM (control lúc inference). Arm e bị bỏ khi khóa.
- Train: luồng nhãn người giống hệt nhau ở mọi arm; 8 window pseudo dài 108 frame mỗi update; L = (1−α)L_h + αL_p, α = 0.3; CE hard 170 class, không lọc confidence; 2.000 update mỗi run; 12 run; seed 20261119/20/21; selection = điểm cực đại nghiêm ngặt sớm nhất của Billboard dev Tetrads, kiểm tra mỗi 100 update; Kaggle Tesla T4.
- Bảng 5.2 gate (chép từ S2a §1): PASS cần d − a ≥ +0.5, d − b ≥ +0.3, d − c ≥ +0.3, d ≥ a+HMM + 0.3, mỗi điều kiện đúng ở ≥ 2/3 seed, cộng các guard; PARTIAL = max(b, c) − a ≥ +0.5 nhưng d không đạt một điều kiện d so với b/c; còn lại là FAIL; test chỉ chấm một lần sau PASS hoặc PARTIAL.
- Các giả định nên nêu (sổ giả định S2a): A1 nhãn hard (soft hoãn lại), A2 không chọn theo confidence, A3 train joint với α của Phan, A7 2.000 update (chưa chứng minh hội tụ), A8 ngưỡng chọn trước.

### 5.2 Kết quả dev: PARTIAL (Billboard dev đã lộ, 110, 3 seed)

[S2a §6](../student/S2A_INSTRUCTION-VIE.md), [result-verification.json](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent-verification.json](../../reports/student/s2a-pseudo-labels/independent-verification.json).

- Bảng 5.3: Tetrads dev theo seed và trung bình 3 seed (Root/MajMin/Triads/Tetrads/BF1): a 46.36, b 48.40, c 47.93, d 48.18, a+HMM 46.58, d+HMM 48.50 (d+HMM là dòng control chỉ để báo cáo).
- Bảng 5.4: contrast của gate: d − a +1.82 (3/3), d − (a+HMM) +1.60 (3/3) đạt; d − b −0.22 (0/3), d − c +0.25 (0/3) không đạt; b − a +2.04, c − a +1.58. Guard đạt (BF1 +2.46; GuitarSet giảm −0.11; SWD giảm −0.76). Cờ tái lập S1 không bật (0.005). Kết luận **PARTIAL**; hai receipt thống nhất.
- Claim được phép: "pseudo-label từ F frozen cải thiện student trên Billboard dev đã lộ khoảng 1.6–2.0 điểm Tetrads, ổn định qua 3 seed." Không được phép: nói cấu trúc Viterbi/đoạn gây ra gain; mọi kết luận ngoài dev đã lộ.

### 5.3 Test một lần: CONFIRMED (Billboard test giữ lại, 111, 3 seed)

[S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026), [result-verification.json](../../reports/student/s2a-pseudo-labels/test/result-verification.json), [main-table.csv](../../reports/student/s2a-pseudo-labels/test/analysis/main-table.csv), [summary.json](../../reports/student/s2a-pseudo-labels/test/analysis/summary.json).

- Luật đọc kết quả đã khóa (PhatLavar, 12/12/2026, D1–D6): contrast chính b − a; CONFIRMED cần trung bình ≥ +0.3 và ≥ 2/3 seed ≥ +0.3; contrast phụ chỉ mô tả; d+HMM, BF1, Seg, Sevenths chỉ để báo cáo; bootstrap không phải gate.
- Bảng 5.5: trung bình 3 seed trên test (Root, MajMin, Triads, Tetrads, Sevenths, BF1@0.2, Seg, số lần đổi mỗi bài); Tetrads a 44.95, b 46.58, c 46.07, d 46.27, a+HMM 45.19, d+HMM 46.48.
- Bảng 5.6: contrast: **b − a +1.63** (+1.95 / +1.53 / +1.40, 3/3) → **CONFIRMED**; c − a +1.12, d − a +1.32, d − (a+HMM) +1.08 lặp lại (mỗi cái 3/3); d − b −0.31 (0/3) và d − c +0.20 (0/3) không đạt ngưỡng.
- Bảng 5.7: khoảng bootstrap ghép cặp 95% theo seed (không phải gate): b − a [1.40, 2.54], [0.82, 2.30], [0.81, 1.97]; d − b [−0.44, −0.23], [−0.37, −0.16], [−0.42, −0.25].
- Bảng 5.8: Δ Tetrads trung bình dev so với test (chỉ ghi số, chép từ S2a §7): b − a +2.04 → +1.63, v.v.
- Claim được phép (đúng như verifier nêu): pseudo-label từ F frozen cải thiện student trên Billboard test giữ lại (111 bài, một lần, 3 seed): b − a trung bình +1.63, 3/3 seed ≥ +0.3, khoảng CI theo seed đều trên 0; c − a, d − a, d − (a+HMM) lặp lại (mô tả); d − b và d − c không đạt +0.3, nên claim cấu trúc đoạn vẫn bị bác bỏ.
- Hình 5.1 (tùy chọn, đề xuất trong dàn ý này): biểu đồ điểm ghép cặp Tetrads theo seed cho a/b/c/d trên dev và test, lấy từ các bảng theo seed ở S2a §6–7.

**Tự viết tay.** Vì sao arm c và a+HMM quan trọng (đó là các control loại trừ giải thích khác); giải thích bằng lời thường về PARTIAL rồi CONFIRMED (contrast chính trên test là b − a vì kết quả dev là PARTIAL).

## Chương 6. Thảo luận

**Mục đích.** Nêu điều được và không được ủng hộ, cùng các giới hạn, không thêm diễn giải mới.

**Được ủng hộ (claim được phép, nguyên văn trong các tài liệu được link).**

- Step 0: F + HMM bằng hoặc hơn E13 và B21-B về segmentation trên Billboard dev mà không mất Tetrads ([Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md)).
- T1: KEEP-HMM trên Billboard test giữ lại với các số đã trích ở 4.3 ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)).
- S2a dev: pseudo-label giúp khoảng 1.6–2.0 Tetrads trên dev đã lộ, 3 seed ([S2a §6](../student/S2A_INSTRUCTION-VIE.md)).
- S2a test: pseudo-label từ F frozen cải thiện student trên Billboard test giữ lại, b − a +1.63, CONFIRMED ([S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)).

**Không được ủng hộ (claim không được phép, nguyên văn trong các tài liệu được link).**

- Bất kỳ lợi ích nào của cấu trúc đoạn trong pseudo-label (d hơn b/c); bị bác bỏ trên dev và test. Trên test d − b âm (trung bình −0.31, CI dưới 0), chỉ báo cáo đúng sự thật.
- Khái quát hóa ra ngoài Billboard test (corpus khác, frontend khác, triển khai).
- Bất kỳ claim nào từ d+HMM, boundary F1, Seg hay Sevenths trong S2a ngoài các dòng chỉ để báo cáo.
- Significance vượt quá cách đọc một lần, 3 seed đã khóa (S2a) hoặc vượt quá CI (T1).
- Xếp hạng so với hệ thống đã công bố; "λ tối ưu" lấy từ đường cong test của T1.
- Bất kỳ quyết định nào về S2b (PhatLavar quyết định).
- Nói KD hai teacher hoặc thông tin identity của E có ích (chưa được chứng minh; S1 thất bại, Step 0 không kết luận gì về identity của E).

**Giới hạn (mỗi mục đều đã được ghi).**

- Một corpus duy nhất cho các claim có gate: gate của T1 và S2a chỉ trên Billboard; các dòng GuitarSet/SWD là dev đã lộ qua selection ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [S2a §6](../student/S2A_INSTRUCTION-VIE.md)).
- Dev đã lộ: Billboard dev đã được xem nhiều lần; S2a chọn checkpoint trên nó; Step 0 là một seed trên dev đã lộ.
- Input Billboard là chroma được cung cấp, không phải audio gốc; chưa có pipeline audio đã kiểm chứng cho bài mới ([AI_HANDOFF.md §7](../../AI_HANDOFF.md)).
- Quy mô: pool `train_hidden` "chỉ khoảng 0.7% quy mô của Phan et al." ([S2a §1 Kết cục](../student/S2A_INSTRUCTION-VIE.md)); claim cấu trúc đoạn bị bác bỏ "ở quy mô này".
- Chấm lại trên CPU so với train trên CUDA: S2a train trên Kaggle T4; các verifier chấm lại trên CPU trong ngưỡng sai số; không có tái lập bitwise CUDA hay replay train trên GPU.
- Giới hạn thiết kế: chỉ nhãn hard, không lọc confidence, train một stage (A1–A3); 2.000 update, chưa chứng minh hội tụ (A7).
- Một F frozen, một seed cho teacher (T1).
- Chưa verify (gom thành bảng, mỗi receipt một dòng): Step 0 ([§3 Chưa verify](../baselines/STEP0_F_HMM_CONTROL-VIE.md)); T1 ([Chưa verify](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)); S2a dev ([§6 Chưa kiểm chứng](../student/S2A_INSTRUCTION-VIE.md)); S2a test ([§7 Chưa kiểm chứng](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)).
- Khoảng cách student so với teacher: cả hai đều được ghi trên cùng 111 representative của Billboard test: teacher F A0 47.30 và H1 47.73 Tetrads ([T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)); student a 44.95 và b 46.58 (trung bình 3 seed) ([S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026)). **CHƯA verify như một phép so sánh:** chưa tài liệu nào phân tích khoảng cách này, và hai run thuộc hai protocol riêng (teacher một seed so với trung bình 3 seed của student). Chỉ đặt các số cạnh nhau, hoặc verify tính tương đương của bộ chấm trước.

**Tự viết tay.** Mỗi giới hạn một đoạn về ý nghĩa của nó với khóa luận; giữ danh sách "không được phép" hiển thị rõ cho người đọc (ví dụ đóng khung thành bảng).

## Chương 7. Kế hoạch cho khóa luận tốt nghiệp (KẾ HOẠCH, không phải kết quả)

**Mục đích.** Liệt kê các bước tiếp theo. **Mọi thứ trong chương này là kế hoạch, không phải kết quả.** S2b chưa được phép; bắt đầu S2b là quyết định của PhatLavar, và mỗi mục cần protocol khóa riêng (và, với dữ liệu, cần duyệt download) trước khi làm.

| Mục kế hoạch | Đã được ghi ở đâu | Trạng thái |
|---|---|---|
| S2b: mở rộng pseudo-labelling bằng lượng lớn audio không nhãn giấy phép CC, cùng các arm | [S2a §1](../student/S2A_INSTRUCTION-VIE.md) (quyết định 1: chưa được phép, cần duyệt download riêng; Kết cục: "Đề xuất S2b (mở rộng bằng audio CC, cùng arm)"); chuẩn bị nguồn audio CC trong hướng đề xuất của [Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md); câu hỏi giấy phép NC hoãn lại (quyết định 8); đã phác thảo ngày 13/12/2026 trong [S2B_SKETCH-VIE.md](../student/S2B_SKETCH-VIE.md) (xem 7.1); D1 đã được PhatLavar quyết định ngày 13/12/2026: S2b thuộc khóa luận tốt nghiệp (không chạy cho báo cáo này); D2–D10 vẫn mở | đã phác thảo; để cho khóa luận tốt nghiệp (D1), chưa được phép |
| Nhãn soft / target forward-backward | [S2a §1](../student/S2A_INSTRUCTION-VIE.md): A1 "Nhãn soft hoãn lại"; Kết cục "target soft hoặc forward-backward"; "soft KD trung bình theo đoạn" hoãn lại. Phác thảo S2b để chúng ngoài S2b và hoãn chúng, cùng việc kiểm tra lại cấu trúc đoạn (arm d), sang một bước S2c sau ([S2B_SKETCH-VIE.md §4](../student/S2B_SKETCH-VIE.md#4-các-arm-và-control-tập-rút-gọn)) | deferred (sang S2c theo phác thảo S2b) |
| Lọc theo đoạn (vùng) và confidence | [S2a §1](../student/S2A_INSTRUCTION-VIE.md): "Lọc theo vùng … hoãn sang vòng sau"; A2 không chọn theo confidence (không dùng quy tắc selective-KD stage 2 của Phan) | deferred |
| Train hai stage (kiểu Phan) | [S2a §1](../student/S2A_INSTRUCTION-VIE.md): train hai stage hoãn lại; A3 | deferred |
| H3: ma trận chuyển ước lượng từ train cho HMM của teacher | [T1 D2](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md): hoãn sang khóa luận tốt nghiệp | deferred |
| Decode hoặc train bằng CRF / semi-CRF | Chưa được ghi là kế hoạch. Chỉ là bối cảnh: T1 A6 ghi rằng 2512.22621 báo CRF học được thì overfit | đề xuất trong dàn ý này |
| GuitarSet player 04 test làm tập giữ lại thứ hai | [T1 D4](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md): được bảo vệ cho khóa luận, chưa chấm | deferred (được bảo vệ) |
| Mọi vai trò của E | Kết cục đã khóa của [Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md): chỉ identity, cần bằng chứng mới | mở; cần bằng chứng mới |
| Triển khai vào hệ thống luyện tập (audio → timeline hợp âm để đánh theo) | Mục tiêu ứng dụng ở [AI_HANDOFF.md §2](../../AI_HANDOFF.md); chưa có kế hoạch triển khai nào được ghi; độ trễ live/nhân quả chưa được thiết lập ([báo cáo teacher](../baselines/teacher-review/TEACHER_F_E_REPORT.md)) | đề xuất trong dàn ý này |
| Thêm corpus / seed cho claim khái quát hóa | Chưa được ghi là kế hoạch | đề xuất trong dàn ý này |

### 7.1 Phác thảo S2b (13/12/2026; PHÁC THẢO, chưa khóa; S2b chưa được phép)

Nguồn: [S2B_SKETCH-VIE.md](../student/S2B_SKETCH-VIE.md) ([English](../student/S2B_SKETCH.md)), ghi lại theo yêu cầu của PhatLavar. Chưa download, chưa train, chưa khóa gì. Phác thảo này không phải protocol note đã khóa mà config T1/S2a/S2a-test ghi ở cùng đường dẫn handoff. Mọi điều dưới đây là kế hoạch; số nào được ghi là ước lượng hoặc CHƯA kiểm chứng thì giữ nhãn đó trong báo cáo.

**Quyết định D1 (PhatLavar, 13/12/2026).** S2b thuộc khóa luận tốt nghiệp; không chạy cho báo cáo này và vẫn chưa được phép bắt đầu. D2–D10 vẫn mở.

- **Câu hỏi.** Q1 (miền): mức tăng b − a của S2a có còn khi pool là audio web giấy phép CC thay vì Billboard không, và CC so với Billboard ở cùng kích thước thì thế nào? Q2 (quy mô): với ngân sách train cố định, mức tăng có thay đổi khi pool CC lớn lên 16× không? Q3 (phụ): nếu Q2 phẳng, compute có phải giới hạn không?
- **Thiết kế tóm tắt.** Luồng nhãn người, student, α, cửa sổ, seed và quy tắc chọn giống S2a; chỉ pool pseudo thay đổi. Arm: a (control chỉ nhãn người, chạy mới), bB_s (mốc Billboard, s = 4.5 h), thang CC bC 4.5 / 18 / 72 h, cặp dài tùy chọn (a-long, bC_16s-long, 8.000 update) chỉ khi Q2 phẳng. Bỏ arm c và d; target soft/forward-backward hoãn sang S2c. Thực tế ngân sách: 2.000 update rút khoảng 44.6 h audio pseudo mỗi run so với pool S2a ~9 h, nên ở ngân sách cố định pool lớn hơn kiểm tra độ đa dạng, không phải train nhiều hơn. Khuyến nghị giấy phép: chỉ CC BY, BY-SA và CC0, kèm manifest ghi công theo track (không phải tư vấn pháp lý; con số ~690 h có sẵn lấy từ thẻ bên thứ ba, CHƯA kiểm chứng).
- **Đề xuất tập đánh giá.** Split mới `billboard-v2`: 146 bài `train_hidden` → 73 pool pseudo (H-pool) + 73 H-test mới, do PhatLavar khóa trước khi đọc nhãn nào. Lưu ý đã ghi: CI rộng hơn so với 111 bài; student S2a đã thấy feature của H-test, nên không bao giờ chấm checkpoint S2a trên nó. Billboard test không chấm lại (kể cả chỉ để báo cáo); GuitarSet player 04 vẫn được bảo vệ. Bản nháp gate với ngưỡng kế thừa từ S2a (+0.5 screen, +0.3 xác nhận, 2/3 seed) và quy tắc dừng (không kéo dài, không quét, không thêm nấc; H-test chỉ mở một lần).
- **Compute (ước lượng).** Pilot CPU P0 trên khoảng 50 track với điều kiện dừng; ma trận chính 15 run ≈ 6 GPU-h (trần 8) theo ước lượng mỗi run của S2a; cặp dài tùy chọn ≈ 9 GPU-h; khoảng 8 GB audio. Throughput NNLS và quota Kaggle CHƯA đo/kiểm chứng.
- **Blocker.** Chưa có audio CC hay metadata FMA ở local; chưa kiểm chứng cách lấy tập con fma_full; chưa đọc điều khoản Jamendo API; trích xuất NNLS chỉ chạy trên Linux; cần duyệt download, số đếm giấy phép × thể loại FMA chính thức, split `billboard-v2` đã khóa và báo cáo P0 trước khi khóa thật.
- **Quyết định đang chờ (PhatLavar).** D1 đã quyết định ngày 13/12/2026 (S2b để cho khóa luận tốt nghiệp, vẫn chưa được phép); D2 tập xác nhận; D3 chính sách giấy phép; D4 nguồn và cách truy cập; D5 thang; D6 arm ngân sách; D7 bỏ c/d; D8 seed; D9 không tái dùng checkpoint S2a; D10 trần download và nơi lưu. Khuyến nghị ở [S2B_SKETCH-VIE.md §9](../student/S2B_SKETCH-VIE.md#9-quyết-định-chờ-phatlavar-d1d10).
- **Chi phí và điều kiện tiên quyết (PhatLavar, 13/12/2026).** Duyệt tải (~8 GB audio, ước lượng) và chính sách giấy phép; xử lý việc trích NNLS chỉ chạy trên Linux; chạy thử trên CPU rồi khóa; ~6 giờ GPU Kaggle (ước lượng); sau đó kiểm chứng và ghi tài liệu. Xem [S2B_SKETCH-VIE.md §13](../student/S2B_SKETCH-VIE.md#13-chi-phí-và-điều-kiện-tiên-quyết-trước-khi-s2b-có-thể-chạy).

**Tự viết tay.** Thứ tự ưu tiên và lịch trình sơ bộ (PhatLavar quyết định); với mỗi mục, giả thuyết mà nó sẽ kiểm tra, viết dưới dạng câu hỏi, không phải kết quả mong đợi.

## Phụ lục A. Khả năng tái lập

- Registry của mọi thí nghiệm, tag và revision: [EXPERIMENTS.md](../EXPERIMENTS.md). Cấu trúc và cách tái lập một thí nghiệm đã đóng từ tag: [PROJECT_STRUCTURE.md](../architecture/PROJECT_STRUCTURE.md). Pin notebook: [notebooks/README.md](../../notebooks/README.md).
- Tag: `legacy/pre-refactor-2026-12-11` (`8764dd1`; các thí nghiệm đã đóng gồm B13, B21, S1), `exp/step0-f-hmm-control-v1` (`bcf1504`), `exp/s2a-pseudo-labels-v1` (`3208916`; notebook S2a pin tag này).

| Thí nghiệm | Config | Receipt | Commit |
|---|---|---|---|
| Step 0 | [step0-f-hmm-control.json](../../configs/baselines/step0-f-hmm-control.json) | [setup](../../reports/baselines/step0-f-hmm-control/setup-verification.json), [result](../../reports/baselines/step0-f-hmm-control/result-verification.json) | `e1a18c8`; chạy lại và verify lại `bcf1504` (revision của run `9b62336`) |
| T1 | [t01-frozen-teacher-baseline.json](../../configs/teachers/t01-frozen-teacher-baseline.json) | [setup](../../reports/teachers/t01-frozen-teacher-baseline/setup-verification.json), [result](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json), [ledger](../../reports/teachers/t01-frozen-teacher-baseline/test-ledger.json) | implementation `4e78cb2`, output của run `8e7bf61`, verify `6c17fda` |
| S2a (dev) | [s2a-pseudo-labels.json](../../configs/student/s2a-pseudo-labels.json) | [setup](../../reports/student/s2a-pseudo-labels/setup-verification.json), [result](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent](../../reports/student/s2a-pseudo-labels/independent-verification.json) | implementation `e6a16d3` / `70622bd`, revision của run `3208916`, verifier `5887ca5`, verify `e2c34cb`, verify độc lập `4e9413d` |
| S2a (test) | [s2a-test-scoring.json](../../configs/student/s2a-test-scoring.json) | [setup](../../reports/student/s2a-pseudo-labels/test/setup-verification.json), [result](../../reports/student/s2a-pseudo-labels/test/result-verification.json), [ledger](../../reports/student/s2a-pseudo-labels/test/test-ledger.json) | implementation `aaaa6ea`, output của run `6647e0d`, verify `66740e7` |

- ZIP S2a trả về (local `runs/imports/`, không có trong Git): results `178d8258…5a85`, checkpoints `fa58b36b…389e` ([S2a §6](../student/S2A_INSTRUCTION-VIE.md)).
- Môi trường đã ghi cho các run CPU: torch 2.15.0+cpu, numpy 2.5.5, mir_eval 0.8.2 ([T1 §2](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md)). Train S2a: Kaggle Tesla T4.
- Lệnh đang dùng: [EXPERIMENTS.md, Live commands](../EXPERIMENTS.md). T1 và bước chấm test S2a từ chối chạy lần thứ hai.

## Phụ lục B. Claim → file nguồn → commit

| Claim (dạng ngắn; khi viết báo cáo trích nguyên văn từ nguồn) | File nguồn | Commit |
|---|---|---|
| Student 401.578 so với F 3.021.482 parameter active; chỉ là giảm parameter | [S1](../student/S1_INSTRUCTION-VIE.md) | revision của run S1 `421d83d` (registry) |
| Thất bại của E: B13 E 25.13, B20 thất bại, B21 B/C thất bại, selector +0.488 < +1, S1 FE thất bại | [AI_HANDOFF.md §6](../../AI_HANDOFF.md) và các tài liệu được link | B13 `d46707d`, B21 `ae0c8db`, S1 `421d83d` (registry); B20 và selector: không có trong registry |
| Step 0: REFUTED cho E13 và B21-B; F + HMM bằng hoặc hơn cả hai về segmentation trên dev mà không mất Tetrads | [Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), [receipt](../../reports/baselines/step0-f-hmm-control/result-verification.json) | `e1a18c8`, `bcf1504` |
| T1: KEEP-HMM; ΔBF1@0.2 +7.39 [5.82, 8.96]; ΔTet +0.42 [0.15, 0.71]; so với S1 ΔBF1 +10.69, ΔTet +0.23 | [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md), [receipt](../../reports/teachers/t01-frozen-teacher-baseline/result-verification.json) | `6c17fda` |
| T1: lợi ích nằm ở vị trí đặt biên, không chỉ ở việc đổi ít hơn (diễn giải được protocol cho phép) | [T1 §3](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md) | `6c17fda` |
| S2a dev: PARTIAL; pseudo-label +1.6–2.0 Tetrads trên dev đã lộ, 3 seed | [S2a §6](../student/S2A_INSTRUCTION-VIE.md), [receipt](../../reports/student/s2a-pseudo-labels/result-verification.json), [independent](../../reports/student/s2a-pseudo-labels/independent-verification.json) | `e2c34cb`, `4e9413d` |
| S2a test: CONFIRMED, b − a +1.63 (3/3, CI trên 0) | [S2a §7](../student/S2A_INSTRUCTION-VIE.md#7-billboard-test-một-lần-13122026), [receipt](../../reports/student/s2a-pseudo-labels/test/result-verification.json) | `66740e7` |
| Claim cấu trúc đoạn bị bác bỏ trên dev và test | [S2a §6–7](../student/S2A_INSTRUCTION-VIE.md) | `e2c34cb`, `66740e7` |
| Khớp λ theo số lần đổi là adaptation của dự án (2512.22621 dùng β = 0.15 cố định) | [đính chính Step 0](../baselines/STEP0_F_HMM_CONTROL-VIE.md), [T1](../teachers/T1_FROZEN_TEACHER_BASELINE-VIE.md) | ghi cùng T1 (`4e78cb2`–`6c17fda`) |

Các commit ghi tài liệu (cập nhật docs sau mỗi lần verify) được liệt kê trong [AI_HANDOFF.md §9](../../AI_HANDOFF.md); commit ghi kết quả test S2a là `34503b3`.
