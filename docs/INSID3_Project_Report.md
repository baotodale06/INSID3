---
lang: vi-VN
papersize: a4
fontsize: 11pt
geometry: margin=2cm
---

# Khảo sát và cải tiến biểu diễn đặc trưng trong phân vùng ảnh theo ngữ cảnh với DINOv3

**Báo cáo đồ án môn Thị giác máy tính nâng cao (CS331)**

**Tóm tắt.** Phân vùng ảnh theo ngữ cảnh (in-context segmentation) xác định vùng cần phân đoạn trong ảnh truy vấn dựa trên một ảnh tham chiếu đã được gán nhãn. Đề tài khảo sát cách biểu diễn đối tượng trong INSID3, một phương pháp sử dụng DINOv3 mà không cần huấn luyện bổ sung. Hai biến thể được triển khai gồm MP-INSID3, sử dụng nhiều vector đại diện cục bộ, và GL-INSID3, kết hợp biểu diễn toàn cục với cục bộ sau khi lọc các cụm có ít đặc trưng hỗ trợ. Trên 1.000 lượt đánh giá one-shot của COCO, INSID3 đạt 52,73% mIoU, MP-INSID3 với bốn vector đại diện đạt 51,65% và GL-INSID3 tốt nhất đạt 52,63%. Kết quả cho thấy việc biểu diễn chi tiết ảnh tham chiếu chưa bảo đảm khả năng phân vùng tốt hơn trên ảnh truy vấn. Kết hợp thông tin toàn cục giúp phục hồi khoảng 91% mức suy giảm của phương pháp đa vector đại diện.

**Từ khóa.** In-context segmentation, DINOv3, INSID3, multi-prototype, global-local scoring.

## 1. Giới thiệu đề tài

Phân vùng ảnh (image segmentation) là bài toán xác định những điểm ảnh thuộc đối tượng hoặc vùng quan tâm. Khả năng phân vùng chính xác có vai trò quan trọng trong chỉnh sửa ảnh, kiểm tra sản phẩm, phân tích ảnh y tế và nhận diện các bộ phận của đối tượng. Các phương pháp học có giám sát thường cần dữ liệu gán nhãn và quá trình huấn luyện phù hợp với các lớp đối tượng cần nhận diện. Khi xuất hiện một lớp mới, việc thu thập dữ liệu và cập nhật mô hình có thể tốn nhiều thời gian và chi phí.

Phân vùng ảnh theo ngữ cảnh tiếp cận bài toán bằng cách cung cấp cho mô hình một số ảnh minh họa cùng mặt nạ phân vùng. Mô hình dựa trên những ví dụ này để xác định vùng có cùng ý nghĩa trong ảnh mới. INSID3 [1] khai thác các đặc trưng không gian của mô hình nền DINOv3 [2] đã được huấn luyện trước, đồng thời loại bỏ thành phần thiên lệch theo vị trí để cải thiện khả năng đối sánh giữa các ảnh. Phương pháp thực hiện phân vùng mà không cần huấn luyện thêm hoặc sử dụng bộ giải mã phân vùng riêng.

Trong INSID3, vùng đối tượng của ảnh tham chiếu được tổng hợp thành một vector đại diện (prototype). Cách biểu diễn này đơn giản nhưng có thể làm suy giảm thông tin về các bộ phận có đặc trưng khác biệt. Chẳng hạn, một đối tượng là người có thể bao gồm tóc, da và trang phục với hình dáng, màu sắc khác nhau. Các vùng nhỏ có thể đóng góp rất ít vào vector trung bình của toàn bộ đối tượng.

Xuất phát từ vấn đề trên và các nghiên cứu về đa prototype trong phân vùng ít mẫu [3, 4], đề tài khảo sát liệu việc sử dụng nhiều prototype có cải thiện khả năng đối sánh và phân vùng trong INSID3 hay không. Sau khi quan sát kết quả của phương pháp đa prototype, đề tài tiếp tục nghiên cứu cách kết hợp prototype toàn cục và cục bộ nhằm cân bằng mức độ chi tiết của biểu diễn với khả năng khái quát hóa giữa các ảnh.

Các nội dung chính của đề tài gồm tái lập baseline INSID3, triển khai MP-INSID3 và GL-INSID3, đánh giá có kiểm soát trên COCO và phân tích mối quan hệ giữa chất lượng biểu diễn ảnh tham chiếu với chất lượng phân vùng ảnh truy vấn.

## 2. Phát biểu bài toán

Xét bài toán phân vùng nhị phân theo ngữ cảnh với một ảnh tham chiếu (one-shot). Đầu vào của mô hình gồm:

- Ảnh tham chiếu $I_r\in\mathbb R^{H_r\times W_r\times 3}$ và mặt nạ $M_r\in\{0,1\}^{H_r\times W_r}$, trong đó giá trị 1 xác định vùng quan tâm (foreground).
- Ảnh truy vấn $I_q\in\mathbb R^{H_q\times W_q\times 3}$ cần được phân vùng.

Mục tiêu là xây dựng hàm phân vùng $f$ sao cho:

$$\hat M_q=f(I_q;I_r,M_r),\qquad
\hat M_q\in\{0,1\}^{H_q\times W_q}.$$

Mặt nạ dự đoán $\hat M_q$ cần có độ trùng khớp cao với mặt nạ thực $M_q$ của cùng khái niệm thị giác được chỉ định bởi $M_r$. Trong thực nghiệm, ảnh và mặt nạ được đưa về kích thước đánh giá thống nhất.

Các giả định của bài toán gồm:

- Ảnh tham chiếu và ảnh truy vấn là hai ảnh khác nhau, chứa đối tượng hoặc bộ phận thuộc cùng lớp ngữ nghĩa. Đối tượng có thể thay đổi về tư thế, góc nhìn, hình dạng và bối cảnh.
- Trọng số của bộ trích xuất đặc trưng DINOv3 được giữ cố định. Quá trình suy luận chỉ sử dụng ảnh tham chiếu, mặt nạ tham chiếu và ảnh truy vấn. Mặt nạ thực của ảnh truy vấn chỉ dùng để đánh giá.
- Mỗi lượt đánh giá (episode) sử dụng đúng một ảnh tham chiếu. Số prototype $K$ là số vector trích từ vùng foreground của ảnh này.

Đề tài hướng đến việc nâng cao độ chính xác phân vùng bằng cách cải tiến cách xây dựng và sử dụng prototype, trong điều kiện các thành phần chính của mô hình nền được giữ cố định.

## 3. Phương pháp giải quyết

### 3.1. Phương pháp cơ sở INSID3

Quy trình INSID3 gồm trích xuất đặc trưng, loại bỏ thiên lệch vị trí, xác định các vùng ứng viên, nhóm đặc trưng ảnh truy vấn và tổng hợp các vùng thành mặt nạ dự đoán.

**Bước 1. Trích xuất và hiệu chỉnh đặc trưng.** Ảnh tham chiếu và ảnh truy vấn được đưa qua DINOv3-L/16. Với ảnh đầu vào $512\times512$, mô hình tạo lưới $32\times32$ patch, mỗi patch có một vector đặc trưng 1.024 chiều. Gọi $F_r,F_q$ là các tập đặc trưng đã chuẩn hóa. Để giảm ảnh hưởng của thông tin vị trí, INSID3 sử dụng SVD trên đặc trưng của một ảnh đen đã chuẩn hóa nhằm ước lượng cơ sở trực chuẩn $U$ của không gian con vị trí. Với vector đặc trưng dạng hàng $v$, đặc trưng sau hiệu chỉnh được tính bằng:

$$z=\operatorname{norm}\left(v(I-UU^\top)\right),$$

trong đó $I$ là ma trận đơn vị và $\operatorname{norm}$ là phép chuẩn hóa $L_2$. Gọi $Z_r,Z_q$ là các tập đặc trưng sau hiệu chỉnh.

**Bước 2. Xây dựng prototype toàn cục.** Mặt nạ tham chiếu được đưa về kích thước lưới patch để xác định tập đặc trưng foreground $X=\{x_1,\ldots,x_{n_f}\}$, với $n_f$ là số patch foreground. Prototype toàn cục $p_g$ là trung bình đã chuẩn hóa của các đặc trưng này:

$$p_g=\operatorname{norm}\left(\frac{1}{n_f}\sum_{i=1}^{n_f}x_i\right).$$

**Bước 3. Xác định vùng ứng viên.** Với patch truy vấn có đặc trưng $z_i^q$, độ tương đồng thuận được tính bằng $f_i=(z_i^q)^\top p_g$. Patch được chấp nhận khi $f_i>0$. Nếu không có patch nào thỏa điều kiện, mô hình sử dụng ngưỡng phân vị 0,9.

Phép đối sánh ngược tìm patch gần nhất trong toàn bộ đặc trưng ảnh tham chiếu (gồm cả foreground và background):

$$b_i=m_r\left(\arg\max_l (z_i^q)^\top z_l^r\right),$$

với $m_r$ là mặt nạ tham chiếu ở độ phân giải patch. Chỉ các patch đồng thời thỏa điều kiện đối sánh thuận và có $b_i=1$ mới được đưa vào mặt nạ ứng viên $C$.

**Bước 4. Nhóm và tổng hợp vùng phân đoạn.** INSID3 sử dụng phân cụm phân cấp (agglomerative clustering) với average linkage trên đặc trưng gốc $F_q$ để tạo các cụm patch $G_j$. Gọi $a_j$ là tỷ lệ patch ứng viên trong cụm, $\mu_j$ là trung bình đặc trưng đã hiệu chỉnh của cụm và $c_j=\operatorname{norm}(\mu_j)$. Cụm hạt giống (seed) được chọn theo độ tương đồng lớn nhất với prototype:

$$j^*=\arg\max_{j:a_j>0}c_j^\top p_g.$$

Gọi $o_j$ là centroid đã chuẩn hóa của cụm trong không gian đặc trưng gốc. Điểm tổng hợp của cụm $G_j$ được xác định theo ba thành phần:

$$S_j=a_j\underbrace{(\mu_j^\top p_g)}_{u_j}
\underbrace{(o_j^\top o_{j^*})}_{v_j},$$

trong đó $u_j$ đo độ tương đồng giữa cụm và prototype tham chiếu, còn $v_j$ đo độ tương đồng giữa cụm và seed. Đặt $a_{j^*}=1$ cho seed. Các cụm có $S_j>0,2$ được hợp nhất thành mặt nạ dự đoán. Cuối cùng, mặt nạ được nội suy song tuyến tính và nhị phân hóa ở kích thước ảnh đánh giá.

### 3.2. MP-INSID3 – biểu diễn bằng nhiều prototype

Prototype toàn cục có thể chịu ảnh hưởng mạnh từ vùng chiếm phần lớn diện tích foreground. Để biểu diễn các nhóm đặc trưng đa dạng trong ảnh tham chiếu, MP-INSID3 (Multi-Prototype INSID3) sử dụng tối đa $K$ prototype cục bộ thông qua thuật toán spherical K-means. Thuật toán tìm các vector đại diện có chuẩn bằng 1 sao cho tổng sai số cosine của các patch foreground đạt giá trị nhỏ:

$$\min_{\{p_k\},\{t_i\}}\sum_{i=1}^{n_f}(1-x_i^\top p_{t_i}),
\qquad \|p_k\|_2=1.$$

Các centroid được khởi tạo từ patch gần trung bình toàn cục nhất, sau đó lần lượt chọn các patch xa tập centroid hiện có. Ở mỗi vòng lặp, một patch được gán vào centroid có cosine similarity lớn nhất, rồi centroid được cập nhật bằng tổng đã chuẩn hóa của các patch thuộc cụm. Quá trình kết thúc khi phép gán ổn định hoặc đạt 20 vòng lặp.

Số prototype khởi tạo được giới hạn bởi $K_{\rm init}=\min(K,\max(1,\lfloor n_f/4\rfloor))$ nhằm giảm số cụm khi foreground nhỏ. Các cụm rỗng hoặc suy biến được loại bỏ. Khi chỉ còn một prototype, mô hình sử dụng prototype toàn cục.

MP-INSID3 thay đổi độ tương đồng với ảnh tham chiếu ở ba bước của pipeline. Điểm thuận, điểm chọn seed và điểm đối sánh của cụm lần lượt là:

$$
\begin{aligned}
f_i^{MP}&=\max_k (z_i^q)^\top p_k,\\
t_j^{MP}&=\max_k c_j^\top p_k,\\
u_j^{MP}&=\max_k \mu_j^\top p_k.
\end{aligned}
$$

Ở cấp cụm, phương pháp tính trung bình độ tương đồng của các patch với từng prototype rồi lấy giá trị lớn nhất (max-of-mean). Điều này giúp đánh giá một vùng truy vấn dựa trên prototype phù hợp nhất với toàn bộ vùng. Điểm $u_j^{MP}$ được sử dụng trong công thức tổng hợp ở Mục 3.1. Phép đối sánh ngược, phân cụm ảnh truy vấn và cơ chế hợp nhất vùng được kế thừa từ INSID3.

### 3.3. GL-INSID3 – kết hợp thông tin toàn cục và cục bộ

Kết quả thực nghiệm ban đầu cho thấy MP-INSID3 giảm sai số biểu diễn trên ảnh tham chiếu nhưng làm giảm mIoU trên ảnh truy vấn. Một nguyên nhân tiềm năng là các prototype cục bộ được xây dựng từ rất ít patch có thể phản ánh đặc điểm riêng của ảnh tham chiếu. GL-INSID3 (Global-Local INSID3) được thiết kế để hạn chế sự phụ thuộc vào những prototype này bằng hai cải tiến.

**Lọc prototype cục bộ.** Sau khi phân cụm với tối đa $K=4$, chỉ giữ centroid có ít nhất bốn patch foreground được gán. Nếu không có centroid đạt điều kiện, sử dụng $p_g$ làm prototype dự phòng.

**Kết hợp độ tương đồng.** Với tập prototype cục bộ đã lọc, GL-INSID3 tính điểm đối sánh cho vector đặc trưng $q$ như sau:

$$s_\lambda(q)=(1-\lambda)q^\top p_g+
\lambda\max_k q^\top p_k,\quad 0\leq\lambda\leq1.$$

Trọng số $\lambda$ điều chỉnh mức đóng góp của biểu diễn cục bộ. Ví dụ, $\lambda=0,25$ sử dụng 75% điểm toàn cục và 25% điểm cục bộ. Hàm này được áp dụng tại bước tính điểm thuận, chọn seed và tính điểm đối sánh cụm, tương ứng với $q=z_i^q$, $q=c_j$ và $q=\mu_j$. Mặt nạ cuối được tạo bằng cách hợp nhất các cụm thỏa $a_j s_\lambda(\mu_j)v_j>0,2$.

Ba phương pháp sử dụng cùng đặc trưng DINOv3, hiệu chỉnh vị trí và cơ chế tổng hợp vùng. Sự khác biệt chính nằm ở các prototype được xây dựng từ foreground và cách tính điểm đối sánh với ảnh tham chiếu.

## 4. Thực nghiệm

### 4.1. Bộ dữ liệu

Ba bộ dữ liệu được xem xét theo thiết lập phân vùng theo ngữ cảnh của INSID3 [1] và [hướng dẫn chuẩn bị dữ liệu](data.md).

| Bộ dữ liệu | Đặc điểm và mục đích đánh giá |
|---|---|
| COCO-20$^i$ | Sử dụng COCO2014, gồm 80 lớp đối tượng thông dụng, chia thành bốn fold, mỗi fold có 20 lớp. Đánh giá khả năng phân vùng ở cấp đối tượng trong các cảnh tự nhiên. |
| LVIS-92$^i$ | Sử dụng ảnh COCO2017 và chú thích LVIS. Có nhiều lớp đối tượng với tần suất xuất hiện chênh lệch lớn, tạo điều kiện khảo sát khả năng khái quát hóa trên các lớp hiếm và đa dạng. |
| PASCAL-Part | Sử dụng ảnh VOC2010 cùng chú thích các bộ phận của đối tượng, chẳng hạn đầu, chân hoặc bánh xe. Loader tổ chức dữ liệu theo bốn nhóm: động vật, đồ vật trong nhà, người và phương tiện. Phù hợp để đánh giá chất lượng phân vùng ở mức bộ phận. |

Đến thời điểm báo cáo, hai vòng thực nghiệm đã hoàn thành trên COCO với toàn bộ 80 lớp. LVIS và PASCAL-Part được đưa vào phạm vi đánh giá mở rộng và chưa có kết quả định lượng đối với MP-INSID3 và GL-INSID3.

### 4.2. Cấu hình và quy trình đánh giá

Mỗi phương pháp được đánh giá trên 1.000 episode. Trong mỗi episode, loader chọn lớp đối tượng, ảnh tham chiếu và ảnh truy vấn khác nhau thuộc lớp đó. Các lần chạy sử dụng cùng seed 42, chế độ fold -1 (toàn bộ 80 lớp COCO) và thiết lập one-shot.

| Tham số | Giá trị |
|---|---|
| Backbone | DINOv3-L/16, cố định trọng số |
| Kích thước ảnh | $512\times512$ |
| SVD rank | 500 |
| Ngưỡng phân cụm / hợp nhất | 0,6 / 0,2 |
| Hậu xử lý | Nội suy song tuyến tính, không bật CRF |
| Thiết bị | CUDA |

B0 là triển khai INSID3 gốc. B1 là MP-INSID3 với $K=1$, dùng để kiểm tra tính nhất quán với B0. M2, M4 và M8 lần lượt sử dụng tối đa 2, 4 và 8 prototype. Các biến thể GL đều lọc cụm nhỏ từ tối đa bốn prototype, với $\lambda$ lần lượt là 1,00 (G4-100), 0,75 (G4-075), 0,50 (G4-050) và 0,25 (G4-025).

### 4.3. Độ đo đánh giá

Độ đo chính là Intersection over Union (IoU), xác định tỷ lệ giao trên hợp của vùng dự đoán và vùng thực. Gọi $TP_e$, $FP_e$, $FN_e$ lần lượt là số pixel foreground được dự đoán đúng, pixel background bị dự đoán nhầm thành foreground và pixel foreground bị bỏ sót trong episode $e$. Với tập lớp $\mathcal C$, mIoU được tính bằng:

$$IoU_c=\frac{\sum_{e:y_e=c} TP_e}
{\sum_{e:y_e=c}(TP_e+FP_e+FN_e)},\qquad
mIoU=\frac{100}{|\mathcal C|}\sum_{c\in\mathcal C}IoU_c.$$

mIoU tính trung bình IoU theo lớp, qua đó mỗi lớp có trọng số như nhau. Ngoài ra, precision và recall được tính trên tổng số pixel của các episode:

$$P=\frac{\sum_e TP_e}{\sum_e(TP_e+FP_e)},\qquad
R=\frac{\sum_e TP_e}{\sum_e(TP_e+FN_e)}.$$

Để phân tích chất lượng biểu diễn của các prototype trên ảnh tham chiếu, đề tài sử dụng sai số lượng tử hóa (quantization error):

$$Q=\frac{1}{n_f}\sum_{i=1}^{n_f}(1-\max_k x_i^\top p_k).$$

$Q$ nhỏ biểu thị các prototype có khả năng đại diện tốt cho đặc trưng foreground trong ảnh tham chiếu. Giá trị trong bảng là trung bình theo episode.

### 4.4. Kết quả MP-INSID3

**Bảng 1.** Kết quả thay đổi số prototype trên COCO (vòng thực nghiệm thứ nhất).

| Phương pháp | mIoU (%) ↑ | Sai số $Q$ ↓ | Episode có cụm ≤ 3 patch |
|---|---:|---:|---:|
| B0 | **52,7** | – | – |
| B1 | **52,7** | 0,1453 | 0 |
| M2 | 52,1 | 0,1094 | 317 |
| M4 | 51,6 | 0,0808 | 594 |
| M8 | 51,6 | 0,0609 | 785 |

B0 và B1 cho cùng mIoU ở độ chính xác một chữ số thập phân của log. Sáu kiểm thử MP và bốn kiểm thử GL trên dữ liệu tổng hợp đều đạt yêu cầu [5]. Kết quả hỗ trợ tính nhất quán của triển khai ở trường hợp $K=1$, mặc dù chưa đối chiếu được mặt nạ dự đoán theo từng pixel trên dữ liệu thực.

Khi tăng số prototype từ 1 lên 8, sai số $Q$ giảm khoảng 58%. Tuy nhiên, mIoU cũng giảm từ 52,7% xuống 51,6%. Tỷ lệ episode có ít nhất một cụm chứa tối đa ba patch tăng từ 31,7% ở M2 lên 78,5% ở M8. Riêng M4 có 299 episode chứa cụm chỉ gồm một patch.

Kết quả phản ánh hạn chế của việc sử dụng nhiều prototype khi số patch foreground ít hoặc các cụm mất cân bằng. Một prototype cục bộ có thể biểu diễn tốt chi tiết của ảnh tham chiếu nhưng thiếu khả năng khái quát sang ảnh truy vấn. Ngoài ra, việc chọn điểm tương đồng lớn nhất giữa nhiều prototype có thể làm tăng điểm của vùng gây nhiễu hoặc thay đổi seed. Các giả thuyết này thúc đẩy việc lọc cụm nhỏ và bổ sung điểm đối sánh toàn cục trong GL-INSID3.

### 4.5. Kết quả GL-INSID3

**Bảng 2.** So sánh các biến thể GL trên COCO (vòng thực nghiệm thứ hai).

| Phương pháp | Local weight $\lambda$ | mIoU (%) ↑ | Precision (%) ↑ | Recall (%) ↑ |
|---|---:|---:|---:|---:|
| B0 | 0 | **52,73** | **74,85** | **65,35** |
| M4 | 1,00 | 51,65 | 73,58 | 63,94 |
| G4-100 | 1,00 | 51,96 | 74,03 | 64,12 |
| G4-075 | 0,75 | 52,28 | 74,35 | 64,45 |
| G4-050 | 0,50 | 52,38 | 74,41 | 64,44 |
| G4-025 | 0,25 | **52,63** | 74,66 | 64,85 |

B0 và M4 được chạy lại cùng với các biến thể GL. Những giá trị ở Bảng 2 được tính từ thống kê theo lớp trước khi làm tròn, do đó có độ chính xác cao hơn Bảng 1.

Chỉ riêng việc lọc prototype (G4-100) đã cải thiện khoảng 0,32 điểm phần trăm mIoU so với M4. Số prototype cục bộ trung bình giảm từ 3,606 xuống 2,705 và không còn cụm có tối đa ba patch trong các episode đã đánh giá. Sai số biểu diễn cục bộ tăng từ 0,08083 lên 0,09658, đi kèm với mIoU được cải thiện.

Khi giảm trọng số cục bộ từ 1,00 xuống 0,25, mIoU tăng dần. G4-025 đạt kết quả cao nhất trong các cấu hình GL, cải thiện khoảng 0,99 điểm phần trăm so với M4 và phục hồi khoảng 91% mức suy giảm của M4 so với B0. G4-025 vẫn thấp hơn baseline 0,10 điểm phần trăm.

Precision và recall của G4-025 đều được cải thiện so với M4. So với B0, số pixel bị bỏ sót của G4-025 nhiều hơn 159.991, trong khi số pixel dự đoán nhầm thành foreground chỉ tăng 17.563. Do đó, khả năng bao phủ foreground là vấn đề cần được khảo sát thêm.

### 4.6. Phân tích độ tin cậy của kết quả

Đề tài sử dụng phương pháp bootstrap theo cặp episode trong từng lớp với 4.000 lần lấy mẫu lại để ước lượng khoảng tin cậy 95% cho chênh lệch mIoU so với B0. M4 có khoảng tin cậy $[-1,78;-0,44]$ điểm phần trăm, còn G4-025 có khoảng $[-0,44;+0,20]$. Kết quả của M4 cho thấy sự suy giảm so với baseline trong thiết lập đánh giá này. Với G4-025, khoảng tin cậy chứa giá trị 0, nên chưa đủ bằng chứng để kết luận phương pháp vượt baseline hoặc tương đương baseline theo một biên tương đương xác định.

Việc đối chiếu các episode dựa trên cùng seed, mã episode, mã lớp và số pixel foreground thực. Danh tính ảnh chưa được lưu trực tiếp trong log. Trong 1.000 episode, G4-025 cải thiện IoU ở 29 episode, suy giảm ở 19 episode và có cùng IoU với B0 ở 952 episode. Điều này cho thấy ảnh hưởng của biểu diễn cục bộ tập trung ở một số trường hợp. Phân tích theo bốn nhóm mức độ đa dạng đặc trưng foreground cũng cho thấy G4-025 cải thiện so với M4 ở cả bốn nhóm, nhưng lợi ích của prototype cục bộ chưa có quan hệ đơn điệu với mức độ đa dạng.

## 5. Nhận xét và kết luận

Đề tài đã tái lập INSID3, triển khai hai biến thể cải tiến biểu diễn foreground và tiến hành hai vòng thực nghiệm có kiểm soát trên COCO. Các kết quả cung cấp bằng chứng cho ba nhận xét chính.

Thứ nhất, tăng số prototype giúp giảm sai số khi biểu diễn ảnh tham chiếu, đồng thời làm tăng số cụm có ít đặc trưng hỗ trợ. Điều này cho thấy chất lượng biểu diễn cần được đánh giá cùng khả năng đối sánh qua các ảnh có sự khác biệt về hình thức.

Thứ hai, lọc cụm nhỏ và kết hợp prototype toàn cục với prototype cục bộ giúp cải thiện chất lượng phân vùng so với MP-INSID3. Cấu hình G4-025 đạt 52,63% mIoU, gần với mức 52,73% của INSID3 gốc. Kết quả hiện tại chưa xác nhận giả thuyết rằng đa prototype có thể cải thiện mIoU so với baseline.

Thứ ba, phạm vi thực nghiệm còn giới hạn ở một seed, một kích thước đầu vào và 1.000 episode COCO. Việc lựa chọn trọng số GL được thực hiện trên cùng tập episode đã phân tích. Khác biệt giữa các phương pháp cần được kiểm chứng trên tập đánh giá độc lập, đồng thời số liệu hiện có chưa xác định được bước nào trong quá trình đối sánh và hợp nhất vùng gây ra phần lớn lỗi bỏ sót foreground.

Hướng phát triển tiếp theo là lựa chọn trọng số $\lambda$ thích nghi với đặc điểm từng ảnh tham chiếu, chẳng hạn số patch foreground, mức độ đa dạng đặc trưng và kích thước của từng cụm. Bên cạnh đó, có thể khảo sát độc lập ảnh hưởng của cách tính điểm tại bước xác định vùng ứng viên, chọn seed và hợp nhất cụm. Việc mở rộng thực nghiệm sang LVIS và PASCAL-Part, sử dụng thêm các seed và báo cáo chi phí suy luận sẽ giúp đánh giá khả năng khái quát hóa của phương pháp.

Tóm lại, kết quả nghiên cứu nhấn mạnh vai trò của sự cân bằng giữa thông tin toàn cục và thông tin cục bộ trong phân vùng ảnh theo ngữ cảnh. GL-INSID3 là một bước tiến từ phương pháp đa prototype ban đầu, tạo cơ sở thực nghiệm cho việc nghiên cứu các biểu diễn thích nghi hơn trong điều kiện không huấn luyện bổ sung.

## Tài liệu tham khảo

[1] Cuttano, C., Trivigno, G., Reich, C., Cremers, D., Masone, C., & Roth, S. (2026). *INSID3: Training-Free In-Context Segmentation with DINOv3*. CVPR. [arXiv:2603.28480](https://arxiv.org/abs/2603.28480).

[2] Siméoni, O., et al. (2025). *DINOv3*. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104).

[3] Yang, B., Liu, C., Li, B., Jiao, J., & Ye, Q. (2020). *Prototype Mixture Models for Few-shot Semantic Segmentation*. [arXiv:2008.03898](https://arxiv.org/abs/2008.03898).

[4] Li, G., Jampani, V., Sevilla-Lara, L., Sun, D., Kim, J., & Kim, J. (2021). *Adaptive Prototype Learning and Allocation for Few-Shot Segmentation*. CVPR. [arXiv:2104.01893](https://arxiv.org/abs/2104.01893).

[5] Nhóm thực hiện (2026). [INSID3 Research Progress](INSID3_Research_Progress.md) và [GL-INSID3 Experiment Results](GL_INSID3_Experiment_Results.md). Tài liệu nghiên cứu và kết quả thực nghiệm của đề tài, cập nhật ngày 22/12/2026.
