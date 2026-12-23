## Phân tích kết quả

Thực nghiệm đánh giá INSID3 gốc và hai hướng cải tiến MP-INSID3, GL-INSID3 trên COCO và PASCAL-Part. Tất cả cấu hình sử dụng DINOv3-Large, one-shot, kích thước ảnh đầu vào 512, seed 0, SVD 500 components, ngưỡng phân cụm 0,6, ngưỡng merge 0,2 và tắt CRF. Mỗi cấu hình được đánh giá trên 4 fold. COCO có 4.000 episode thuộc 80 lớp, trong khi PASCAL-Part có 8.459 episode thuộc 56 lớp bộ phận, chia thành bốn nhóm animals, indoor, person và vehicles.

Các cấu hình được so sánh gồm B0 (INSID3 gốc), M4 (MP-INSID3 với tối đa 4 prototype cục bộ) và G4 (GL-INSID3 với tối đa 4 prototype cục bộ, lọc các cụm có dưới 4 patch hỗ trợ và kết hợp điểm tương đồng toàn cục với cục bộ). Điểm tương đồng của GL-INSID3 được tính theo công thức:

$$
s(q)=(1-\lambda)s_{global}(q)+\lambda\max_k s_{local,k}(q)
$$

Trong đó, G4-025, G4-050, G4-075 và G4-100 lần lượt tương ứng với trọng số cục bộ $\lambda = 0,25$, $0,50$, $0,75$ và $1,00$.

**So sánh mIoU tổng thể**

mIoU được tính bằng trung bình IoU foreground theo từng lớp, với IoU của một lớp bằng tổng intersection chia cho tổng union trên các episode thuộc lớp đó. Kết quả tổng thể là trung bình mIoU của bốn fold với trọng số bằng nhau. Các bảng dưới đây được tính lại từ `episode_metrics.jsonl` trước khi làm tròn, vì vậy có thể chênh lệch vài phần trăm của một điểm so với `summary-*.txt`, vốn tổng hợp các giá trị fold đã làm tròn đến một chữ số thập phân. Δ biểu thị chênh lệch so với B0 theo điểm phần trăm.

*COCO (mIoU, %)*

| Phương pháp | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Trung bình | Δ so với B0 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 51,61 | **58,69** | 52,77 | **54,01** | **54,27** | 0,00 |
| M4 | 50,73 | 56,86 | 52,50 | 52,90 | 53,25 | −1,02 |
| G4-100 | 51,24 | 57,41 | 52,75 | 53,09 | 53,62 | −0,65 |
| G4-025 | **52,10** | 58,23 | 52,66 | 53,85 | 54,21 | −0,06 |
| G4-050 | 51,71 | 58,02 | **52,92** | 53,92 | 54,14 | −0,13 |
| G4-075 | 51,53 | 57,97 | 52,76 | 53,74 | 54,00 | −0,27 |

*PASCAL-Part (mIoU, %)*

| Phương pháp | Fold 0 (animals) | Fold 1 (indoor) | Fold 2 (person) | Fold 3 (vehicles) | Trung bình | Δ so với B0 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 45,00 | **52,01** | **43,94** | **52,13** | **48,27** | 0,00 |
| M4 | 44,42 | 49,59 | 42,16 | 51,07 | 46,81 | −1,46 |
| G4-100 | 44,38 | 49,62 | 42,26 | 51,21 | 46,87 | −1,40 |
| G4-025 | **45,13** | 51,79 | 43,80 | 52,12 | 48,21 | −0,06 |
| G4-050 | 45,07 | 50,82 | 43,34 | 51,82 | 47,76 | −0,51 |
| G4-075 | 44,98 | 50,12 | 42,96 | 51,48 | 47,38 | −0,89 |

M4 làm giảm mIoU trên cả hai bộ dữ liệu, đặc biệt trên PASCAL-Part với mức giảm 1,46 điểm phần trăm. Khi lọc các prototype có ít patch hỗ trợ (G4-100), mIoU tăng 0,37 điểm trên COCO và 0,06 điểm trên PASCAL-Part so với M4. GL-INSID3 đạt hiệu quả cao hơn khi kết hợp cả thông tin toàn cục và cục bộ. G4-025 là cấu hình cải tiến tốt nhất trên cả hai bộ dữ liệu, tăng 0,97 điểm trên COCO và 1,40 điểm trên PASCAL-Part so với M4, phục hồi lần lượt khoảng 94% và 96% mức suy giảm do sử dụng đa prototype.

So với INSID3 gốc, G4-025 cải thiện 0,49 điểm mIoU trên COCO fold 0 và 0,13 điểm trên PASCAL-Part fold 0 (animals). G4-050 cũng đạt mức tăng 0,15 điểm trên COCO fold 2. Tuy nhiên, xét trung bình cả bốn fold, B0 vẫn dẫn đầu với khoảng cách xấp xỉ 0,06 điểm trên mỗi bộ dữ liệu.

**Phân tích theo lớp và episode**

Khi ghép theo fold và ID episode, cả sáu cấu hình có cùng số episode, class ID và số pixel ground truth foreground. Với G4-025, số lớp có IoU tăng so với B0 là 28/80 trên COCO và 25/56 trên PASCAL-Part. Một số lớp cải thiện rõ rệt được liệt kê dưới đây (class ID là chỉ số trong bộ nạp dữ liệu, với PASCAL-Part được đánh lại riêng cho từng fold).

| Bộ dữ liệu | Fold | Class ID | IoU B0 (%) | IoU G4-025 (%) | Δ (điểm %) |
|---|---:|---:|---:|---:|---:|
| COCO | 0 | 8 | 38,96 | 42,25 | +3,29 |
| COCO | 0 | 0 | 44,31 | 47,04 | +2,73 |
| COCO | 0 | 52 | 53,48 | 55,10 | +1,62 |
| PASCAL-Part | 0 | 6 | 70,62 | 72,89 | +2,26 |
| PASCAL-Part | 1 | 2 | 42,04 | 43,93 | +1,88 |
| PASCAL-Part | 0 | 19 | 31,86 | 33,04 | +1,18 |

So sánh IoU foreground theo từng episode, hai giá trị được coi là bằng nhau nếu chênh lệch tuyệt đối không vượt quá $10^{-9}$.

| Bộ dữ liệu | Phương pháp | Tốt hơn B0 | Bằng B0 | Kém hơn B0 |
|---|---|---:|---:|---:|
| COCO | M4 | 270 | 3.381 | 349 |
| COCO | G4-100 | 267 | 3.424 | 309 |
| COCO | G4-025 | 97 | 3.813 | 90 |
| COCO | G4-050 | 166 | 3.669 | 165 |
| COCO | G4-075 | 221 | 3.537 | 242 |
| PASCAL-Part | M4 | 855 | 6.517 | 1.087 |
| PASCAL-Part | G4-100 | 836 | 6.580 | 1.043 |
| PASCAL-Part | G4-025 | 296 | 7.869 | 294 |
| PASCAL-Part | G4-050 | 535 | 7.358 | 566 |
| PASCAL-Part | G4-075 | 688 | 6.960 | 811 |

G4-025 giữ nguyên giá trị IoU của B0 ở 95,33% episode trên COCO và 93,02% trên PASCAL-Part. Trong các episode có thay đổi, số trường hợp được cải thiện nhỉnh hơn số trường hợp suy giảm. Điều này cho thấy việc kết hợp một trọng số cục bộ nhỏ giúp kết quả ổn định hơn so với M4. Các episode có cùng IoU vẫn có thể khác nhau về mặt nạ dự đoán.

**Các trường hợp cải tiến hoạt động tốt**

Bảng sau chọn một số episode có mức tăng IoU lớn, đồng thời minh họa các cơ chế cải thiện khác nhau. ID episode bắt đầu từ 0 trong mỗi fold.

| Bộ dữ liệu | Fold | Episode ID | Class ID | B0 (%) | M4 (%) | G4-100 (%) | G4-025 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCO | 1 | 435 | 5 | 0,00 | 50,82 | 50,82 | **78,93** |
| COCO | 2 | 48 | 6 | 29,61 | 92,84 | 92,84 | **92,84** |
| COCO | 2 | 579 | 54 | 47,98 | 0,00 | 87,82 | **87,82** |
| COCO | 0 | 558 | 28 | 40,01 | 52,30 | 52,30 | **84,06** |
| PASCAL-Part | 1 | 446 | 2 | 1,18 | 89,62 | 89,62 | **89,62** |
| PASCAL-Part | 1 | 858 | 2 | 0,00 | 81,34 | 81,34 | **81,34** |
| PASCAL-Part | 0 | 2207 | 6 | 31,61 | 91,26 | 91,26 | **91,26** |
| PASCAL-Part | 2 | 1077 | 2 | 9,76 | 32,60 | 32,60 | **77,18** |

- **Khôi phục vùng foreground bị bỏ sót.** Với COCO fold 2, episode 48, B0 chỉ nhận diện đúng 23.328 pixel và bỏ sót 45.119 pixel foreground (FN). G4-025 tăng TP lên 66.680, giảm FN xuống 1.767 và giảm FP từ 10.326 xuống 3.372. IoU tăng từ 29,61% lên 92,84%. Tương tự, ở PASCAL-Part fold 1, episode 446, số FN giảm từ 59.387 xuống 3.170, đưa IoU từ 1,18% lên 89,62%. M4 đã đạt mức IoU tương ứng trong hai trường hợp này, cho thấy lợi thế của biểu diễn đa prototype.
- **Hạn chế phân đoạn thừa nhờ điểm tương đồng toàn cục.** Với COCO fold 1, episode 435, B0 không nhận diện đúng pixel foreground nào (TP = 0). M4 tìm được 12.386 pixel foreground nhưng đồng thời tạo ra 11.911 FP. G4-025 giảm FP xuống 2.775 và vẫn giữ 12.027 TP, nâng IoU lên 78,93%, tăng 28,11 điểm so với M4. Điều này phù hợp với vai trò của global prototype trong việc điều chỉnh điểm đối sánh của local prototype.
- **Loại bỏ prototype có ít patch hỗ trợ.** Với COCO fold 2, episode 579, các cluster của M4 có kích thước [61, 2, 23, 67], trong đó một cluster chỉ có 2 patch. Sau khi lọc, G4 giữ lại 3 prototype với phân bố [61, 23, 69]. M4 đạt IoU 0%, trong khi G4-100 và G4-025 cùng đạt 87,82%, cao hơn B0 39,84 điểm. Đây là trường hợp thể hiện rõ lợi ích của cơ chế lọc cluster nhỏ.
- **Cải thiện đồng thời độ chính xác và độ bao phủ.** Với COCO fold 0, episode 558, M4 tạo ra 31.072 FP và 23.202 FN. G4-025 giảm các giá trị này xuống 1.679 FP và 11.775 FN, tăng IoU từ 52,30% lên 84,06%. Trên PASCAL-Part fold 1, episode 858, B0 dự đoán sai 36.004 pixel và không có TP. G4-025 đạt 18.770 TP, giảm FP còn 3.968 và FN còn 337, với IoU 81,34%.
- **Giảm dự đoán lan sang vùng ngoài bộ phận cần phân đoạn.** Với PASCAL-Part fold 0, episode 2207 (animals), B0 đã nhận diện được phần lớn foreground nhưng có 86.087 FP. G4-025 giảm FP xuống 2.786, đồng thời giữ được 39.454 trong tổng số 40.445 pixel foreground, nâng IoU từ 31,61% lên 91,26%. Kết quả này cho thấy biểu diễn đa prototype có thể giúp tăng độ chính xác khi phân vùng các bộ phận.
- **Kết hợp global-local trong reference có ít patch.** Với PASCAL-Part fold 2, episode 1077 (person), reference chỉ có 30 patch foreground. G4 lọc hai cụm nhỏ có kích thước 3 và 1 patch của M4. G4-100 đạt IoU 32,60%, còn khi giảm trọng số local xuống 0,25 thì IoU tăng lên 77,18% với FN giảm từ 26.198 xuống 6.614. So với B0, mức tăng là 67,43 điểm phần trăm.

Các phân tích này dựa trên số liệu pixel và prototype thực tế trong log. Output chỉ lưu metric và diagnostics, chưa có ảnh reference, query, ID ảnh hoặc predicted mask để xác minh trực quan vị trí các lỗi. Vì vậy, các giải thích về cơ chế chuyển giao đặc trưng là diễn giải dựa trên số liệu.

**Phân tích chất lượng prototype và lỗi pixel**

| Bộ dữ liệu | M4: số prototype trung bình | G4: số prototype trung bình | M4: quantization error | G4: quantization error |
|---|---:|---:|---:|---:|
| COCO | 3,62 | 2,77 | 0,0818 | 0,0967 |
| PASCAL-Part | 3,80 | 3,42 | 0,0849 | 0,0905 |

Quantization error đo độ sai lệch giữa đặc trưng của các patch foreground trong ảnh tham chiếu và prototype cục bộ gần nhất. Sau khi lọc cụm nhỏ, số prototype trung bình giảm và quantization error tăng. Tuy vậy, G4-100 có mIoU tốt hơn M4 trên cả hai bộ dữ liệu. Kết quả cho thấy biểu diễn càng sát ảnh tham chiếu đôi khi càng nhạy với các đặc trưng riêng của ảnh đó, khiến khả năng khái quát sang ảnh query suy giảm.

| Bộ dữ liệu | Phương pháp | Precision (%) | Recall (%) | Mean episode IoU (%) |
|---|---|---:|---:|---:|
| COCO | B0 | 75,05 | 69,94 | 54,54 |
| COCO | M4 | 73,75 | 69,54 | 53,43 |
| COCO | G4-025 | 74,73 | 70,09 | 54,53 |
| PASCAL-Part | B0 | 72,93 | 68,56 | 48,47 |
| PASCAL-Part | M4 | 71,59 | 67,44 | 47,19 |
| PASCAL-Part | G4-025 | 72,85 | 68,50 | 48,41 |

Precision và recall trong bảng được tính trên tổng TP, FP và FN của mọi episode. Mean episode IoU là trung bình IoU theo episode. G4-025 cải thiện cả precision và recall so với M4. Trên COCO, recall còn tăng 0,15 điểm so với B0, tương ứng với giảm 183.502 FN, nhưng FP tăng 558.211 pixel. Trên PASCAL-Part, G4-025 gần khôi phục cả precision và recall của B0.

Nguồn số liệu và mã tính metric: [COCO full](../output/global_local_insid_full/coco-full-512-crf-off/), [PASCAL-Part full](../output/global_local_insid_full/pascal-part-full-512-crf-off/), [AverageMeter](../utils/metrics.py), [GL-INSID3](../models/gl_insid3.py).

## Nhận xét

Kết quả thực nghiệm cho thấy việc biểu diễn foreground bằng nhiều prototype có tiềm năng cải thiện phân đoạn trong các trường hợp prototype toàn cục chưa mô tả đầy đủ đặc trưng của đối tượng hoặc bộ phận. Những episode có mức tăng IoU lớn trên cả COCO và PASCAL-Part cung cấp bằng chứng định lượng cho khả năng khôi phục vùng foreground và giảm phân đoạn nhầm. Cơ chế lọc cụm nhỏ cùng với việc duy trì thông tin toàn cục giúp hạn chế sự suy giảm của phương pháp multi-prototype ban đầu.

Tuy nhiên, cải tiến vẫn tồn tại những trường hợp thất bại nghiêm trọng. Chẳng hạn, COCO fold 2, episode 179 giảm từ 84,89% IoU ở B0 xuống 5,66% ở G4-025. Trên PASCAL-Part fold 1, episode 359, B0 đạt 95,97% IoU, trong khi cả M4 và mọi biến thể G4 cùng đạt 0%. Các trường hợp này cho thấy thay đổi cách đối sánh prototype có thể dẫn đến lựa chọn vùng phân đoạn sai, kể cả khi các cluster đều có đủ patch hỗ trợ. Mức suy giảm lớn ở một số episode bù trừ những trường hợp cải thiện, khiến mIoU chung vẫn thấp hơn baseline.

Trọng số local 0,25 đạt kết quả tốt nhất trong các cấu hình thử nghiệm trên cả hai bộ dữ liệu. Đặc biệt, PASCAL-Part nhạy hơn với việc tăng trọng số local, thể hiện ở mức giảm mIoU từ 48,21% của G4-025 xuống 46,87% của G4-100. Điều này gợi ý rằng ngữ nghĩa toàn cục vẫn đóng vai trò quan trọng khi phân biệt các bộ phận của đối tượng, còn thông tin cục bộ có thể bổ sung các đặc trưng mà prototype toàn cục bỏ sót.

Hướng phát triển tiếp theo có thể tập trung vào việc xác định trọng số local thích nghi theo từng ảnh tham chiếu, dựa trên số patch foreground, số prototype hiệu dụng, kích thước cụm và mức độ đa dạng đặc trưng. Đồng thời, việc ghi lại candidate mask, seed và các cluster được merge sẽ giúp xác định nguyên nhân cụ thể của những episode có IoU suy giảm mạnh. Cần đánh giá thêm trên nhiều seed và với quy trình chọn trọng số độc lập để kiểm chứng mức cải thiện, vì thí nghiệm hiện tại sử dụng một seed duy nhất.

Nhìn chung, GL-INSID3 đã khắc phục phần lớn hạn chế của MP-INSID3, với mIoU gần tương đương về mặt số học với INSID3 gốc (chênh lệch khoảng 0,06 điểm phần trăm trên cả COCO và PASCAL-Part). Các trường hợp cải thiện theo lớp và episode cho thấy tiềm năng của cách biểu diễn global-local. Kết quả tổng thể hiện tại chưa đủ để kết luận GL-INSID3 vượt trội hơn baseline.
