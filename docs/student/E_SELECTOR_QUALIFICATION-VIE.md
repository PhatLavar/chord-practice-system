# Kiểm tra E frozen chọn supervision trước khi train student từ hai teacher

[English](E_SELECTOR_QUALIFICATION.md). Ngày09/12/2026.

## Mục tiêu và phạm vi

Đóng góp project vẫn là **student học từ teacher F theo frame, teacher E theo event và annotation thật**, không phải tạo hai teacher đạt SOTA. Phép kiểm tra rẻ này đánh giá một vai trò của E: lọc supervision thành phần từ F. Nếu qua, chưa thể kết luận student cải thiện hay đã có soft KD/chuyển trực tiếp nhãn riêng của E. Nếu trượt, chỉ cơ chế agreement này chưa được hỗ trợ; không đồng nghĩa mọi cách KD từ hai teacher đều không khả thi.

Skill áp dụng: `aris:experiment-plan` để khóa claim/đối chứng/metric/điều kiện dừng, `aris:analyze-results` cho đơn vị và diễn giải, `lean-build` để giới hạn implementation. [Review trước đó](../baselines/teacher-review/RESEARCH_DIRECTION_REVIEW-VIE.md) đã chốt nội dung thiết kế. Plan/tracker gộp ở docs này theo cấu trúc project; JSON/CSV ở `reports/`, mask chi tiết ở `runs/` được ignore. Đây không phải peer review độc lập hay chứng nhận novelty.

| Claim / phản biện | Bằng chứng tối thiểu | Giai đoạn |
|---|---|---|
| H1: E biết chọn thời điểm supervision hữu ích hơn, ngoài phân bố/số lượng target | Giữ nhiều thời lượng component đúng hơn mask F-target ngẫu nhiên cùng quota | Lượt này |
| Agreement chỉ lợi vì giữ ít nhãn hoặc ưu tiên chord phổ biến | Khớp từng recording × component × chord đầy đủ F dự đoán theo thời lượng chấp nhận | Lượt này |
| Student học hữu ích từ F/E + annotation | Đối chứng cùng student: human-only, F-only, E-only, F+E thường và selective F+E | Train tương lai; chưa chứng minh |

Không mở thêm architecture teacher, corpus mới, inference teacher, GPU training hay semantic MSA. B20/B21 giữ đóng. Dùng cặp B13 +Billboard frozen: F BTC, E TE-DS/SPLIT. Timeline dự đoán tự suy boundary, không nhận gold boundary/history lúc inference.

## Thí nghiệm cố định

Dùng đủ **110 đại diện Billboard development**, group theo duplicate/work IDs của split frozen. Đây là development đã xem nhiều lần, không phải independent test. ZIP và checkpoint identity giữ nguyên theo audit cũ. G/S là phân tích transfer tùy chọn sau, chưa đưa lẫn vào screen chính.

| Policy | Giá trị supervision | Thời điểm chấp nhận |
|---|---|---|
| `F_all` | Root/Triad từ F | Mọi component F có giá trị |
| `real_E` | Cùng component F đó | F/E đồng ý component |
| `matched_F_<seed>` | Cùng component F đó | Block ngẫu nhiên, quota thật của E khớp từng recording/component/chord F đầy đủ |

Chỉ Root/Triad. N không có target Root/Triad; X abstain. Reference OOV giữ root khi mapper cũ cho phép, triad không biết thì không chấm. Chọn chord component trên reference N là lỗi precision. Không thêm confidence threshold hay tự chế logits từ argmax. Agreement không thu hồi correction riêng của E khi F bất đồng.

Tạo mask từ prediction trước. Cắt interval F có component hợp lệ theo **lưới một giây tuyệt đối**, nhóm theo chord đầy đủ F dự đoán, xáo block và lấy đủ quota thời lượng của agreement thật; block cuối chỉ lấy đoạn đầu nếu cần. Không dùng boundary reference hay E để cắt block null. Quota cố ý giữ thông tin tổng của E, nhưng bỏ vị trí thời gian E chọn. Vì vậy đây là đối chứng F-target ngẫu nhiên, **không phải selector triển khai không cần E hoặc so sánh tiết kiệm compute**.

31 seed mask **20261119…20261149**, không phải31 lần train. Mỗi stratum dùng PCG64 với uint64 little-endian từ8 byte SHA256 đầu của `seed:recording:component:F_symbol`; thứ tự duyệt không thay RNG. Không chọn mask có điểm tốt nhất. Quota full chord khớp trong1e-8 giây, kể cả chấp nhận0/toàn bộ/block lẻ. Giữ coverage và tail unknown gốc.

## Metric, uncertainty và điều kiện dừng

Metric component chính: **U = số giây chấp nhận đúng / toàn bộ số giây reference component hợp lệ**. Lấy trung bình đều ΔU Root/Triad so với mean31 null. Denominator reference cố định; không giả định nhân precision với coverage cũ là ra U. Báo cáo thêm precision có chấm, coverage reference hợp lệ, tổng thời lượng operational, lỗi chọn trên N, phần không chấm được, supported non-major, từng quality, rare/unseen theo train và biến động31 mask.

Bootstrap paired theo work group:1.000 draws, seed **20261209**; giữ Root/Triad cùng group; dùng correct seconds thật/null trung bình và eligible seconds. Tính lại pooled ratio mỗi draw. Khoảng percentile95% chỉ mô tả uncertainty có điều kiện trên dữ liệu/teacher đã xem. Không xem frame/component/mask là bản thu độc lập, không gọi đó là chứng minh generalization sang bài mới.

Gate phân bổ compute đã khóa trong review, giữ nguyên ở [config thực thi](../../configs/student/e-selector.json):

- Mean ΔU ít nhất **+1 điểm phần trăm**.
- Cận dưới khoảng mô tả95% lớn hơn0.
- Không component nào giảm U quá0,5 điểm.
- Không component nào giảm precision quá1 điểm so với mean null.

Qua → có cơ sở chạy pilot student chọn supervision giới hạn; cần đối chứng E-only/F+E thông thường trước claim KD hai teacher rộng hơn. Trượt → không claim E-specific agreement value, không tự tune mask; giữ kết quả âm của cơ chế này. Các objective chuyển thông tin trực tiếp E/KD khác vẫn là giả thuyết riêng, không bị kết luận bất khả thi. Thiếu support chấm được là inconclusive, không phải bằng chứng dương. Command không tự train student.

## Code và cách chạy

- [Evaluation](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/src/acr/evaluation/selector.py): mask chỉ từ prediction, quota, tích phân interval, bootstrap và gate.
- [Runner local](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tools/qualify_e_selector.py): kiểm tra artifact frozen, phân tích toàn bộ cohort, không forward model.
- [Tests đáp án biết trước](https://github.com/PhatLavar/chord-practice-system/blob/legacy/pre-refactor-2026-12-11/tests/test_selector.py): quota lẻ/0/toàn bộ, full chord, reference independence, trực tiếp giao interval, N/X/OOV, group bootstrap và gate cố định.

```bash
python -m unittest discover -s tests -p test_selector.py
python tools/qualify_e_selector.py
```

Không cần notebook, upload Kaggle Input hoặc GPU. ZIP nguồn giữ đúng path của audit B13. Nếu output/mask đã tồn tại phải chọn path mới; không ghi đè lượt hoàn tất hay lỗi. Cap phân tích30 phút; nếu chạm thì giữ output và kiểm tra, không tự mở rộng/retry.

Sau khi checkout study đã hoàn tất này, tái lập vào path ignored mới, không ghi đè report đã commit:

```bash
python tools/qualify_e_selector.py --output runs/e-selector-recheck/reports --masks runs/e-selector-recheck/masks.npz
```

Output: `reports/student/e-selector-qualification/{plan,run,summary,bootstrap-inputs}.json`, `metrics.csv`, `quality_metrics.csv`, `per_recording.csv`, `quotas.csv`. Mask dev chi tiết ở `runs/e-selector-qualification/masks.npz`, **chỉ để đánh giá, tuyệt đối không dùng làm target train student**. Pilot tương lai phải tạo prediction train-only mới; annotation CE có ở mọi nhánh. `run.json` giữ hash source/input/ZIP, các member đã đọc, state teacher chính xác, output và runtime.

## Tracker

| Block | Mục đích | Compute | Trạng thái trước lượt full |
|---|---|---|---|
| Q0 | Khóa giả thuyết/đối chứng/gate cũ | Docs | Xong |
| Q1 | Test mask/scorer/bootstrap đáp án biết trước | CPU local | Xong:10 test qua |
| Q2 |110 recordings ×2 components ×31 null | CPU local,0 updates | Xong:90,23 giây |
| Q3 | Diễn giải gate/non-major/giới hạn | Docs | Xong; trượt gate thực dụng |
| S | Student human/F/E/F+E/selective F+E | Protocol train riêng sau này | Chưa implementation |

Kết quả sẽ được thêm bên dưới, giữ nguyên plan/gate đã khóa.

## Kết quả đã kiểm chứng — 09/12/2026

[Summary](../../reports/student/e-selector-qualification/summary.json), [verification](../../reports/student/e-selector-qualification/verification.json), [metrics](../../reports/student/e-selector-qualification/metrics.csv), [per-quality](../../reports/student/e-selector-qualification/quality_metrics.csv). Đủ110 recordings/110 groups frozen,31 mask draws và1.000 bootstrap draws,90,23 giây trên CPU; **không update hay forward model**.

| Component | Precision null trung bình | Precision E thật | U null trung bình | U E thật | ΔU điểm |
|---|---:|---:|---:|---:|---:|
| Root | 73,74% | 75,04% | 32,96% | 33,54% | **+0,581** |
| Triad | 84,40% | 84,90% | 65,38% | 65,77% | **+0,394** |

Mean ΔU **+0,488 điểm phần trăm**, khoảng bootstrap group mô tả95% **[+0,276;+0,710] điểm**. Sample std U giữa các mask là0,054/0,047 điểm Root/Triad. Các safeguard component/precision đều qua, cận dưới interval cũng qua. **Chỉ trượt yêu cầu mean gain ≥+1 điểm** đã khóa trước; `screen_pass=false`.

Đây là **tín hiệu chọn supervision dương nhỏ, chưa đạt ngưỡng thực dụng đã đặt**. Không thể nói E hoàn toàn không có thông tin hữu ích. Đồng thời chưa chứng minh student tốt lên, event architecture là nguyên nhân bắt buộc, hơn F-confidence filtering hay generalize sang song mới. Interval có điều kiện trên dev đã xem và teacher cố định;31 mask không phải31 model được train.

Precision F không lọc là71,51/80,41% Root/Triad. Chỉ so agreement với F không lọc trông như tăng3,53/4,49 điểm; khi khớp thời lượng/phân bố chord F đầy đủ, chênh precision còn1,30/0,50 điểm. Vì vậy đối chứng khớp quota đã tái tạo một phần lớn khác biệt headline. Đây là contrast có đối chứng, chưa phải phép tách nguyên nhân chính xác cho toàn bộ precision gain.

Thời lượng operational khớp là10.146,32 giây Root,16.955,40 giây Triad. Coverage reference hợp lệ của E thật43,53/75,76%; phần chấm được/unknown/N báo riêng. Không nhân coverage này với precision để suy U. Trên **supported non-major** (8.054,84 giây hợp lệ/component), ΔU Root+0,155, Triad−0,144 điểm, trung bình gần0. Với rare theo train (481,77 giây/component), ΔU−0,319/−0,006 điểm; E thật chỉ nhận đúng0,311 giây supervision Triad hiếm. Không có eligible duration cho quality unseen. Chưa có cơ sở claim lợi ích rare chord hay non-major rộng hơn.

Verification kiểm tra đủ7.260 mask lưu,7.040 đối chiếu quota theo full symbol (real+null), hash source/ZIP/output và identity teacher frozen. ALL tally E thật/F không lọc khớp audit toàn cohort trước. Sweep giao interval half-open độc lập kiểm tra33 policies ×2 components trên bốn bản thu cố định (`0022`, `0055`, `0614`, `1286`):264 row khớp; gate tính lại từ file đúng.10 test mới và tổng20 test liên quan đều qua;38 notebook parse được,564 local links trong docs cập nhật hợp lệ. Các row khác dùng scorer tích phân đã test, không phải student hay independent-song evaluation. Một lỗi dư số thực khi tạo block cuối được phát hiện lúc setup, sửa dưới quota tolerance và thêm regression test; receipt setup lỗi giữ ở ignored `runs/e-selector-qualification/failed-initial-report/`.

## Quyết định theo đúng đóng góp project

Giữ F BTC và E TE-DS là **hai hướng reference frozen khác nhau**, không phải hai teacher tối ưu mới được chứng nhận. Không quay lại tối ưu baseline, đổi threshold+1, tìm mask tốt hơn hay chạy selective pilot như thể gate đã qua. Không dùng mask dev này train student.

Làm rõ của người dùng giúp tách đóng góp lớn khỏi giả thuyết selector: **chuyển supervision từ hai teacher theo cách thông thường vẫn là thí nghiệm tiếp theo hợp lệ dù agreement chưa qua cost gate**. Bước đề xuất tiếp là khóa protocol pilot cùng student với human-only, human+F, human+E, human+F+E. Mọi nhánh đều có annotation CE; giữ khớp dạng/tổng trọng số auxiliary loss, preprocessing, initialization, source exposure và cơ hội selection. Tạo prediction teacher frozen trên **train-only**, không lấy output dev này. Export gọn hiện chỉ có hard labels; pilot hard transfer phải gọi đúng tên. Soft KD cần xuất phân bố mới và làm rõ alignment, đặc biệt với E tự hồi quy; không giả định logits F/E tương đương.

Selective F+E và control mask matched tiếp tục hoãn theo screen; nếu quay lại cần câu hỏi mới có lý do, không đổi kết quả admission này. Pilot bốn arm **chưa implementation/chạy trong lượt này**. Nó sẽ trực tiếp thử student học hai hướng teacher kèm nhãn thật, không yêu cầu mở thêm giai đoạn cải thiện teacher trước.


Implementation sau đó: [S1](S1_INSTRUCTION-VIE.md) đã có code student bốn arm thông thường và [notebook fresh-session](../../notebooks/student/s01_hard_transfer.ipynb), proof target train-only/CPU smoke thật. Gate selector phía trên vẫn trượt, selective training hoãn; pilot mới không dùng lại mask dev này. Chờ kết quả student CUDA full.
