# Global-Local INSID3 — Kết quả thực nghiệm và phân tích

Ngày thực nghiệm: 22/12/2026. Branch `experiment/global-local-prototype`, implementation tại commit `24e0526`.

## 1. Mục tiêu và cấu hình

Kiểm chứng hai thay đổi sau khi MP-INSID3 ban đầu có mIoU thấp hơn INSID3 gốc trên COCO:

- Lọc local prototype có ít hơn 4 foreground patches để giảm ảnh hưởng của các centroid có ít dữ liệu hỗ trợ.
- Kết hợp điểm similarity của global prototype và local prototypes với trọng số $\lambda$ cho local scoring.

Tất cả sáu experiments sử dụng cùng cấu hình.

| Tham số | Giá trị |
|---|---|
| Dataset | COCO2014, 80 classes (`fold=-1`) |
| Episodes | 1.000 mỗi experiment |
| Encoder | DINOv3-L/16 |
| Image size | 512 × 512 |
| Shots | 1 |
| Seed | 42 |
| SVD components | 500 |
| Clustering threshold ($\tau$) | 0.6 |
| Merge threshold | 0.2 |
| Mask refinement | Bilinear, CRF disabled |

Log và dữ liệu gốc nằm tại [`output/global_local_insid/`](../output/global_local_insid/). Cả sáu lần chạy đều hoàn thành đủ 1.000 episodes. Episode ID, class ID và số pixel foreground ground truth (`TP+FN`) khớp nhau cho toàn bộ 1.000 episodes giữa mỗi biến thể và B0. Loader sử dụng cùng seed; log chưa lưu tên từng ảnh support/query để xác minh độc lập danh tính ảnh.

## 2. Kết quả chính

mIoU được tính lại từ TP, FP, FN bằng evaluator class-wise (trung bình IoU của 80 classes). Chênh lệch được tính từ số liệu trước khi làm tròn, theo điểm phần trăm.

| Experiment | Phương pháp | mIoU (%) ↑ | Δ B0 | Δ M4 |
|---|---|---:|---:|---:|
| [B0](../output/global_local_insid/coco-fold-1-B0-512-seed42_1222_0426/log.txt) | Original INSID3 | **52.73** | 0.00 | +1.09 |
| [M4](../output/global_local_insid/coco-fold-1-M4-512-seed42_1222_0431/log.txt) | Multi-prototype, K=4 | 51.65 | -1.09 | 0.00 |
| [G4-100](../output/global_local_insid/coco-fold-1-G4-100-512-seed42_1222_0436/log.txt) | Filtered local, $\lambda=1$ | 51.96 | -0.77 | +0.32 |
| [G4-025](../output/global_local_insid/coco-fold-1-G4-025-512-seed42_1222_0441/log.txt) | Global 75%, local 25% | **52.63** | -0.10 | +0.99 |
| [G4-050](../output/global_local_insid/coco-fold-1-G4-050-512-seed42_1222_0447/log.txt) | Global 50%, local 50% | 52.38 | -0.36 | +0.73 |
| [G4-075](../output/global_local_insid/coco-fold-1-G4-075-512-seed42_1222_0452/log.txt) | Global 25%, local 75% | 52.28 | -0.46 | +0.63 |

G4-025 là biến thể cải tiến đạt mIoU cao nhất, phục hồi khoảng 91% mức suy giảm từ B0 sang M4. G4-100 cải thiện 0.32 điểm so với M4, cung cấp bằng chứng ban đầu cho tác dụng của việc lọc cluster nhỏ. Với cùng local prototypes đã lọc, giảm trọng số local từ 1.0 xuống 0.25 giúp mIoU tăng dần. B0 vẫn đạt mIoU cao nhất trong cả sáu experiments.

## 3. Phân tích precision, recall và lỗi pixel

Precision và recall ở bảng này sử dụng micro aggregation trên tổng pixel của 1.000 episodes. Mean episode IoU là trung bình IoU foreground theo episode, khác cách tính mIoU class-wise.

| Experiment | Precision (%) ↑ | Recall (%) ↑ | Mean episode IoU (%) ↑ | Empty predictions |
|---|---:|---:|---:|---:|
| B0 | 74.85 | 65.35 | 53.77 | 23 |
| M4 | 73.58 | 63.94 | 52.77 | 20 |
| G4-100 | 74.03 | 64.12 | 53.22 | 21 |
| G4-025 | 74.66 | 64.85 | 53.68 | 22 |
| G4-050 | 74.41 | 64.44 | 53.59 | 21 |
| G4-075 | 74.35 | 64.45 | 53.42 | 21 |

| Experiment | TP | FP | FN |
|---|---:|---:|---:|
| B0 | 21.060.883 | 7.076.264 | 11.166.739 |
| M4 | 20.606.596 | 7.398.065 | 11.621.026 |
| G4-100 | 20.663.639 | 7.247.404 | 11.563.983 |
| G4-025 | 20.900.892 | 7.093.827 | 11.326.730 |
| G4-050 | 20.768.195 | 7.143.753 | 11.459.427 |
| G4-075 | 20.770.878 | 7.165.368 | 11.456.744 |

- M4 tăng cả FP và FN so với B0. Hiện tượng suy giảm xuất hiện ở cả việc loại background lẫn bao phủ foreground.
- Lọc cluster nhỏ trong G4-100 giảm 150.661 FP và 57.043 FN so với M4.
- G4-025 chỉ còn nhiều hơn B0 17.563 FP nhưng vẫn nhiều hơn 159.991 FN. Phần thiếu hụt còn lại tập trung chủ yếu ở foreground bị bỏ sót.
- Số empty predictions giữa các biến thể gần nhau. Việc giảm mIoU không thể giải thích chỉ bằng số mask rỗng.

## 4. Prototype diagnostics

Quantization error là trung bình $1-\max_k x_i^\top p_k$ trên reference foreground patches mỗi episode. Đây là metric biểu diễn reference, không đo trực tiếp khả năng segmentation của target. Với GL, blended quantization error dùng điểm similarity kết hợp global và local.

| Experiment | K_eff trung bình | Episodes có cluster ≤3 patches | Local quantization error ↓ | Blended quantization error ↓ |
|---|---:|---:|---:|---:|
| M4 | 3.606 | 594/1.000 | 0.08083 | — |
| G4-100 | 2.705 | 0/1.000 | 0.09658 | 0.09658 |
| G4-025 | 2.705 | 0/1.000 | 0.09658 | 0.13312 |
| G4-050 | 2.705 | 0/1.000 | 0.09658 | 0.12094 |
| G4-075 | 2.705 | 0/1.000 | 0.09658 | 0.10876 |

Phân phối số local prototypes còn lại sau lọc:

| K_eff | M4 | Các biến thể G4 |
|---:|---:|---:|
| 1 | 41 | 223 |
| 2 | 88 | 198 |
| 3 | 95 | 230 |
| 4 | 776 | 349 |

Cả bốn biến thể G4 có cùng cluster sizes và K_eff theo từng episode. Sự khác biệt về kết quả giữa chúng đến từ trọng số scoring. Lọc cluster làm quantization error tăng nhưng mIoU cải thiện. Trong các G4, blended quantization error tăng khi $\lambda$ giảm, trong khi mIoU cũng tăng. Do đó khả năng fit reference tốt hơn không đảm bảo khi chuyển concept sang query. Centroid có ít patch có thể thiếu ổn định khi generalize sang ảnh khác.

## 5. Paired analysis và độ bất định

So sánh foreground IoU từng episode với B0. Hai episode được tính là bằng nhau nếu chênh lệch tuyệt đối IoU không vượt quá $10^{-9}$.

| Experiment | Tốt hơn | Bằng nhau | Kém hơn | Δ mean episode IoU (điểm %) |
|---|---:|---:|---:|---:|
| M4 | 67 | 842 | 91 | -1.01 |
| G4-100 | 68 | 857 | 75 | -0.56 |
| G4-025 | 29 | 952 | 19 | -0.09 |
| G4-050 | 39 | 921 | 40 | -0.18 |
| G4-075 | 55 | 886 | 59 | -0.36 |

G4-025 có IoU giống B0 trong 95.2% episodes. Trong 48 episodes thay đổi, nhiều episode cải thiện hơn suy giảm, nhưng tổng chênh lệch vẫn âm. IoU bằng nhau không đủ để khẳng định hai predicted masks giống nhau từng pixel.

Paired bootstrap stratified theo class, 4.000 lần resampling, seed 42. Mỗi lần lấy mẫu lại episodes trong từng class với replacement, sử dụng cùng tập chỉ số cho B0 và biến thể, sau đó tính chênh lệch class-wise mIoU. Khoảng dưới đây là percentile CI 95% theo điểm phần trăm.

| Experiment | Δ mIoU so với B0 | CI 95% |
|---|---:|---:|
| M4 | -1.09 | [-1.78, -0.44] |
| G4-100 | -0.77 | [-1.37, -0.15] |
| G4-025 | -0.10 | [-0.44, +0.20] |
| G4-050 | -0.36 | [-0.82, +0.10] |
| G4-075 | -0.46 | [-1.00, +0.07] |

CI của cả ba biến thể kết hợp global-local chứa 0. Kết quả này chưa đủ bằng chứng rằng chúng tốt hơn baseline hoặc tương đương baseline theo nghĩa thống kê. CI phản ánh biến thiên từ các episodes được lấy mẫu lại trên 80 classes hiện tại, chưa phản ánh thay đổi seed, dataset hay tương quan giữa episodes có ảnh trùng lặp.

## 6. Phân tích theo heterogeneity của reference

Độ đa dạng foreground được tính bằng $h=1-\lVert\frac{1}{n_f}\sum_i x_i\rVert_2$. Chia 1.000 episodes thành bốn nhóm bằng nhau dựa trên quartile của heterogeneity trong diagnostics M4 (ngưỡng xấp xỉ 0.08786, 0.13561 và 0.19171).

| Nhóm heterogeneity | Episodes | Δ mean episode IoU M4 | Δ G4-100 | Δ G4-025 |
|---|---:|---:|---:|---:|
| Q1 (thấp nhất) | 250 | -0.59 | +0.20 | +0.17 |
| Q2 | 250 | -0.20 | -0.31 | +0.11 |
| Q3 | 250 | -2.23 | -1.68 | -0.71 |
| Q4 (cao nhất) | 250 | -1.00 | -0.44 | +0.07 |

Các chênh lệch là điểm phần trăm so với B0, tính trên mean episode IoU trong từng nhóm. G4-025 phục hồi phần lớn mức suy giảm của M4 ở các nhóm, nhưng hiệu quả của local scoring không tăng đơn điệu theo heterogeneity. Đặc biệt, G4-100 còn suy giảm ở nhóm đa dạng nhất. Vì vậy, việc dùng heterogeneity làm tín hiệu độc lập để tăng local weight cần được kiểm chứng. Đây là phân tích khám phá trên kết quả hiện tại, chưa phải ablation cho adaptive weighting.

## 7. Hướng thực nghiệm tiếp theo

Hướng ưu tiên là adaptive prototype weighting, sử dụng trọng số local thay đổi theo episode thay cho $\lambda$ cố định.

- Dùng G4-025 làm fixed-weight control vì đạt kết quả tốt nhất trong các biến thể GL hiện tại.
- Thử tín hiệu từ số foreground patches, K_eff, độ lớn/tỷ lệ hỗ trợ của các local clusters và heterogeneity. Heterogeneity nên được kiểm tra cùng độ tin cậy của prototype, dựa trên kết quả quartile ở trên.
- Bổ sung ablation áp dụng global-local scoring riêng tại forward gate, seed selection và cluster aggregation, ghi candidate precision/recall, seed và số query clusters được merge để xác định nơi phát sinh FN.
- Giữ B0, M4, G4-100 và G4-025 làm controls. Chọn quy tắc và tham số trên development data, sau đó đánh giá trên tập held-out hoặc episode manifest độc lập. Giữ cùng image size, CRF, shots và threshold trong phép so sánh chính.

Kết luận của lần chạy này là việc lọc và kết hợp global-local giúp khắc phục phần lớn suy giảm của MP-INSID3. Kết quả chưa vượt baseline, và cơ chế adaptive weighting vẫn là giả thuyết nghiên cứu cần kiểm chứng.

## 8. Tài liệu và dữ liệu liên quan

- [Research plan và kết quả MP-INSID3 ban đầu](MP_INSID3_Research_Plan.md)
- [Implementation global-local](../models/gl_insid3.py)
- [Script chạy thực nghiệm](../scripts/experiment_global_local.bash)
- [Raw outputs của lần chạy này](../output/global_local_insid/), mỗi thư mục chứa `log.txt`, `episode_metrics.jsonl` và `prototype_diagnostics.jsonl` (đối với các biến thể prototype).
- [Raw outputs MP ban đầu](../output/mp_insid_first/)
