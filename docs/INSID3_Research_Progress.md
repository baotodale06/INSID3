# Quá trình nghiên cứu INSID3, MP-INSID3 và GL-INSID3

**Cập nhật ngày 22/12/2026** — Báo cáo quá trình phát triển, kiểm chứng và cải tiến phương pháp training-free in-context segmentation dựa trên INSID3. Tài liệu tổng hợp những công việc đã thực hiện, các quyết định thiết kế, kết quả thực nghiệm và những vấn đề còn mở để phục vụ báo cáo đồ án và các vòng thực nghiệm tiếp theo.

## 1. Tổng quan quá trình nghiên cứu

Mục tiêu của đề tài là khảo sát liệu việc cải tiến cách biểu diễn visual concept từ reference mask có nâng cao chất lượng segmentation của INSID3 hay không, trong khi vẫn sử dụng frozen DINOv3 backbone và inference training-free.

Quá trình nghiên cứu được thực hiện qua ba giai đoạn. Đầu tiên, sử dụng INSID3 gốc làm baseline và kiểm tra khả năng tái lập. Tiếp theo, phát triển MP-INSID3 (Multi-Prototype INSID3) để biểu diễn foreground bằng nhiều prototype cục bộ. Sau khi kết quả COCO cho thấy MP-INSID3 làm giảm mIoU, phát triển GL-INSID3 (Global-Local INSID3), bổ sung global prototype và lọc các local cluster có ít patch hỗ trợ.

```mermaid
flowchart TD
    A[INSID3 gốc - một global prototype] --> B[Reimplementation B1 - K=1]
    B --> C[MP-INSID3 - K=2, 4, 8]
    C --> D[COCO - quantization error giảm, mIoU giảm]
    D --> E[Phân tích cluster sizes và heterogeneity]
    E --> F[GL-INSID3 - lọc local cluster và kết hợp global-local]
    F --> G[COCO - G4-025 đạt 52.63 mIoU]
    G --> H[Đề xuất adaptive weighting và ablation theo từng bước]
```

| Giai đoạn | Nội dung | Kết quả chính trên COCO | Trạng thái |
|---|---|---|---|
| INSID3 | Baseline gốc và reimplementation B1 | B0 = B1 = 52.7% ở độ chính xác log | Đã thực hiện |
| MP-INSID3 | Thay global summary bằng nhiều local prototypes | M2 = 52.1%, M4 = M8 = 51.6% | Đã thực hiện |
| GL-INSID3 | Lọc cluster nhỏ, kết hợp global và local scoring | G4-025 = 52.63%, B0 = 52.73% | Đã thực hiện |
| Adaptive weighting | Thay trọng số cố định bằng trọng số thích nghi theo episode | Chưa có kết quả | Đề xuất tiếp theo |

Hai vòng thực nghiệm đã hoàn thành đều dùng COCO, 1.000 episodes mỗi experiment, DINOv3-L/16 và input 512. G4-025 phục hồi khoảng 91% mức suy giảm của M4 nhưng chưa vượt baseline. Vì vậy, vấn đề biểu diễn visual concept đã được khảo sát và có bằng chứng định lượng, còn mục tiêu tăng mIoU so với INSID3 gốc vẫn đang được nghiên cứu.

## 2. Bài toán và các câu hỏi nghiên cứu

### 2.1. In-context segmentation

Trong một episode one-shot, model nhận một reference image $I_r$, một binary reference mask $M_r$ chỉ định concept cần phân vùng, và một query image $I_q$. Model dự đoán binary segmentation mask $\hat M_q$ trên query image.

$$\hat M_q=f(I_q;I_r,M_r).$$

Query ground truth $M_q$ chỉ được sử dụng khi tính metric. Reference và query có thể khác pose, góc nhìn, texture, ánh sáng, background, hoặc cách các bộ phận của đối tượng xuất hiện. Model cần truyền thông tin concept qua các dense feature đã được trích xuất từ backbone.

Trong toàn bộ các experiments MP và GL, số reference images $S=1$. Số prototype $K$ là số vector đại diện trích từ foreground của reference. Do đó K=4 vẫn là one-shot segmentation. Giữ một reference cho phép khảo sát hiệu quả của biểu diễn concept mà không đồng thời tăng số ảnh cung cấp cho model.

### 2.2. Các câu hỏi chính

1. Một global prototype có thể làm mất thông tin về các thành phần foreground khác nhau như thế nào?
2. Việc dùng nhiều local prototypes có làm tăng khả năng matching trên query và mIoU hay không?
3. Khi tăng K, chất lượng biểu diễn trên reference và chất lượng segmentation trên query thay đổi ra sao?
4. Có thể kết hợp global summary và local appearance modes để tăng độ ổn định của scoring hay không?
5. Có thể lựa chọn trọng số prototype thích nghi từ đặc điểm của từng episode, trong điều kiện training-free hay không?

Các câu hỏi 1–4 dẫn tới những implementations và experiments đã thực hiện. Câu hỏi 5 là hướng tiếp theo, dựa trên kết quả GL-INSID3.

## 3. Giai đoạn 1 — INSID3 gốc và baseline

### 3.1. Pipeline INSID3

INSID3 (In-context Segmentation wIth DINOv3) là phương pháp training-free dựa trên dense features của DINOv3. Repository cung cấp implementation cho semantic, part và personalized segmentation. Trong đề tài này, implementation gốc trong `models/insid3.py` được dùng làm B0. Các phương pháp sau tái sử dụng encoder, positional debiasing và cơ chế aggregation của implementation này.

```mermaid
flowchart TD
    R[Reference image và binary mask] --> E[Frozen DINOv3]
    Q[Query image] --> E
    E --> D[Positional debiasing]
    D --> P[Global foreground prototype]
    D --> B[Backward nearest-neighbor gate]
    P --> F[Forward similarity]
    D --> F
    F --> M[Candidate mask]
    B --> M
    E --> C[Agglomerative clustering trên original query features]
    M --> S[Chọn seed cluster]
    C --> S
    P --> S
    S --> A[Cross similarity × intra similarity × area weight]
    A --> O[Upsampling và optional CRF]
```

#### Bước 1 — Feature extraction

Reference và query được resize về ảnh vuông rồi chuẩn hóa theo ImageNet. DINOv3 trích xuất last-layer patch embeddings. Với DINOv3-L/16, mỗi patch có kích thước 16×16 pixels và embedding có 1.024 chiều.

| Input image size | Patch grid | Patches trên mỗi ảnh |
|---:|---:|---:|
| 512 | 32×32 | 1.024 |
| 768 | 48×48 | 2.304 |
| 1024 | 64×64 | 4.096 |

Input 512 được chọn cho hai vòng thực nghiệm để giảm lượng tính toán trên patch grid. Input lớn hơn cung cấp spatial resolution cao hơn; số phép so sánh giữa reference và query patches tăng nhanh theo số patch. Ảnh hưởng thực tế của độ phân giải khác chưa được đo trong các kết quả này.

#### Bước 2 — Positional debiasing

Feature tại một vị trí có thể phản ánh cả thông tin nội dung và positional information. INSID3 ước lượng positional subspace thông qua features của một ảnh đen đã normalize. Sau khi center features, model dùng SVD và lấy các hướng chính tạo thành ma trận cơ sở $U$. Với feature được biểu diễn dưới dạng row vector $f$, debiased feature được tính như sau:

$$z=\operatorname{norm}\left(f(I-UU^\top)\right).$$

Ký hiệu $F_r,F_q$ cho original normalized features và $Z_r,Z_q$ cho debiased normalized features. Cross-image matching sử dụng $Z_r,Z_q$. Query clustering và intra-image similarity sử dụng $F_q$. SVD rank được đặt là 500 trong mọi lần chạy.

#### Bước 3 — Global reference prototype

Reference mask được downsample về patch grid nhằm xác định tập foreground embeddings $X=\{x_i\}_{i=1}^{n_f}$, trong đó $x_i$ là một debiased foreground feature đã L2-normalize. B0 tạo một prototype duy nhất bằng normalized mean:

$$p_g=\operatorname{norm}\left(\frac{1}{n_f}\sum_{i=1}^{n_f}x_i\right).$$

Trong trường hợp nhiều shots mà implementation B0 hỗ trợ, model tính mean foreground cho từng shot, sau đó tổng hợp các shot và normalize. Tất cả experiments trong nghiên cứu này dùng one-shot nên công thức phía trên là đủ.

#### Bước 4 — Candidate localization

Với query patch $z_i^q$, forward score của B0 là:

$$f_i=z_i^{q\top}p_g.$$

Forward gate lấy patch có score lớn hơn 0. Nếu không patch nào đạt điều kiện này, code dùng ngưỡng quantile 0.9 với phép so sánh strict `>`.

Backward matching tìm reference patch gần nhất với query patch trong toàn bộ reference feature bank, gồm cả foreground và background:

$$b_i=m_r\left(\arg\max_l z_i^{q\top}z_l^r\right).$$

Candidate mask là giao của forward gate và backward gate. Background reference features cung cấp cơ chế loại bỏ query patch gần với background hơn foreground.

#### Bước 5 — Query clustering, seed selection và aggregation

Model dùng agglomerative clustering với average linkage và cosine-distance threshold $1-\tau$, trong đó $\tau=0.6$. Clustering chạy trên original query embeddings $F_q$ và tạo các nhóm patch $G_j$.

Đặt $C_i$ là candidate mask tại query patch i, $a_j$ là tỷ lệ candidate patches trong cluster, $\mu_j$ là mean debiased embedding, $c_j$ là normalized debiased centroid và $o_j$ là normalized original centroid:

$$a_j=\frac{\sum_{i\in G_j}C_i}{|G_j|},\quad \mu_j=\frac{1}{|G_j|}\sum_{i\in G_j}z_i^q,\quad c_j=\operatorname{norm}(\mu_j).$$

Seed được chọn trong các cluster có ít nhất một candidate patch:

$$j^*=\arg\max_{j:a_j>0} c_j^\top p_g.$$

Cross-image score của mỗi cluster được tính bằng mean similarity của các patch trong cluster. Intra-image score đo cosine similarity giữa original cluster centroid và seed centroid:

$$u_j=\mu_j^\top p_g,\quad v_j=o_j^\top o_{j^*}.$$

Đặt $a_{j^*}=1$ cho seed. Model lấy các cluster thỏa:

$$a_j u_j v_j > \alpha,\quad \alpha=0.2.$$

Theo implementation gốc, seed cũng phải qua merge threshold. Các công thức trong tài liệu mô tả code đang sử dụng; chi tiết pipeline trong paper và code public có thể khác ở forward gate, area weighting và seed handling.

#### Bước 6 — Final mask và CRF

Mask dự đoán ở patch resolution được nội suy bilinear và threshold thành binary mask. CLI benchmark hiện tại đặt `resize_to_orig_size=False` nên mask cuối ở input image resolution 512×512; ground truth được resize về cùng shape bằng nearest neighbor khi đánh giá.

CRF (Conditional Random Field) là bước tinh chỉnh biên tùy chọn. Trong repository, CRF có thể điều chỉnh mask theo pixel color và spatial affinity trong một narrow boundary band. Bật bằng `--crf-mask-refinement`, điều chỉnh độ phân giải bằng `--crf-size`, mặc định 640. Cả hai vòng MP và GL chạy bilinear refinement với CRF disabled để giữ cấu hình nhất quán. Chưa có kết quả đo tác động CRF riêng trên các model này.

### 3.2. Protocol thực nghiệm và metric

Kế hoạch nghiên cứu ban đầu cân nhắc SUIM và PASCAL-Part. Các kết quả thực tế đến nay được thu trên COCO2014, dùng episodic validation loader của repository. COCO có 4 folds, mỗi fold gồm 20 classes. `--fold -1` là chế độ kết hợp cả 4 folds trong loader, tức 80 classes. Loader lấy mẫu 1.000 episodes, chọn class và các ảnh reference/target theo seed, đảm bảo reference khác target trong mỗi episode.

| Cấu hình dùng cho cả hai vòng | Giá trị |
|---|---|
| Dataset | COCO2014 (`coco`), fold -1 |
| Số class | 80 |
| Episodes mỗi experiment | 1.000 |
| Model | DINOv3-L/16 (`large`), frozen pretrained weights |
| Image size | 512 |
| Shots | 1 |
| Seed | 42 |
| SVD rank | 500 |
| Clustering threshold | 0.6 |
| Merge threshold | 0.2 |
| Mask refinement | Bilinear |
| Device | CUDA (theo log server) |
| DataLoader workers | 0 |

Metric chính là class-wise mIoU. Với TP, FP, FN của episode $e$ thuộc class $c$:

$$IoU_c=\frac{\sum_{e:y_e=c}TP_e}{\sum_{e:y_e=c}(TP_e+FP_e+FN_e)},\qquad mIoU=\frac{100}{|\mathcal C|}\sum_{c\in\mathcal C}IoU_c.$$

Evaluator chặn mẫu số tối thiểu bằng 1. Mean episode IoU, precision và recall được bổ sung ở vòng GL để phân tích nguyên nhân thay đổi metric. Các số mIoU được báo cáo trong tài liệu là kết quả thực nghiệm theo code và cấu hình trên, không phải kết quả benchmark 1024 với CRF của paper.

## 4. Giai đoạn 2 — MP-INSID3

### 4.1. Động cơ cải tiến

Một foreground concept có thể gồm nhiều appearance modes, chẳng hạn ảnh người gồm tóc, quần áo, da và các bộ phận cơ thể. Khi mean-pool tất cả foreground features, mode chiếm nhiều patches có thể chi phối global prototype. Một mode nhỏ hơn dù thuộc cùng concept có thể nhận cosine similarity thấp.

Ví dụ minh họa, giả sử reference foreground có 90% unit feature $u$ và 10% unit feature $v$, với $u^\top v=0$:

$$p_g=\frac{0.9u+0.1v}{\sqrt{0.9^2+0.1^2}}.$$

Khi đó $v^\top p_g\approx0.110$, còn $u^\top p_g\approx0.994$. Nếu sử dụng hai prototypes $u,v$, feature v có max similarity bằng 1. Đây là một ví dụ về khả năng mất thông tin khi tổng hợp foreground bằng một direction duy nhất.

Backward matching của INSID3 vẫn dùng toàn bộ reference patch embeddings và query clustering vẫn biểu diễn nhiều vùng. Vì vậy, research gap tập trung vào **concept summary được dùng tại forward gate, seed selection và aggregation cross-score**. Giả thuyết là nhiều prototype có thể cung cấp thêm semantic alignment ở các bước này, đặc biệt đối với foreground nhiều thành phần.

### 4.2. Spherical K-means trên foreground features

MP-INSID3 được triển khai trong `models/mp_insid3.py`, kế thừa lớp `INSID3`. Thay vì chỉ tính global mean, model fit K foreground prototypes theo spherical K-means. Mục tiêu:

$$\min_{P,\{a_i\}}\sum_{i=1}^{n_f}(1-x_i^\top p_{a_i}),\qquad \lVert p_k\rVert_2=1.$$

Quá trình fit được thực hiện riêng cho mỗi episode:

1. Tính normalized global mean của foreground.
2. Chọn patch gần global mean nhất làm initial center đầu tiên.
3. Dùng deterministic farthest-first để khởi tạo các center còn lại.
4. Gán foreground patch vào centroid có cosine similarity lớn nhất, $a_i=\arg\max_k x_i^\top p_k$.
5. Cập nhật centroid bằng normalized sum của các patch được gán, $p_k=\operatorname{norm}(\sum_{i:a_i=k}x_i)$.
6. Loại centroid rỗng hoặc degenerate, dừng khi assignments không đổi hoặc đạt tối đa 20 iterations. Fitting local prototypes sử dụng FP32.

Để hạn chế K đối với foreground nhỏ, implementation đặt giới hạn ban đầu:

$$K_{\mathrm{init}}=\min\left(K,\max\left(1,\left\lfloor\frac{n_f}{4}\right\rfloor\right)\right).$$

Số centroid thực tế $K_{\mathrm{eff}}$ có thể tiếp tục giảm nếu các feature gần trùng nhau hoặc cluster suy biến. Khi chỉ còn một prototype, model dùng normalized global mean. Nếu reference mask hoàn toàn rỗng, MP trả empty mask và ghi diagnostics. Giới hạn `n_f // 4` chỉ kiểm soát số patch **trung bình** trên mỗi prototype; đây là chi tiết quan trọng dẫn đến cải tiến ở GL sau đó.

### 4.3. Thay đổi scoring trên pipeline INSID3

Forward patch similarity được thay bằng max cosine trên các local prototypes:

$$f_i^{MP}=\max_k z_i^{q\top}p_k.$$

Seed score sử dụng normalized query cluster centroid và chọn local prototype phù hợp nhất:

$$t_j^{MP}=\max_k c_j^\top p_k,\qquad j^*=\arg\max_{j:a_j>0}t_j^{MP}.$$

Cross-score ở bước aggregation sử dụng **max-of-mean**:

$$u_j^{MP}=\max_k\left(\frac{1}{|G_j|}\sum_{i\in G_j}z_i^{q\top}p_k\right).$$

Mỗi query cluster được đánh giá với prototype phù hợp nhất ở cấp region. Quy tắc này có tính nhất quán với việc query cluster biểu diễn một vùng feature tương đối đồng nhất. Nếu dùng mean-of-max, từng patch có thể chọn prototype khác nhau và làm tăng điểm của một cluster pha trộn nhiều modes:

$$\max_k\frac{1}{|G_j|}\sum_{i\in G_j}s_{ik}\leq\frac{1}{|G_j|}\sum_{i\in G_j}\max_k s_{ik}.$$

MP tiếp tục dùng một seed cluster, intra-image similarity, area weight và merge threshold giống B0. Backward NN được thực hiện theo từng chunk 256 query patches lên toàn bộ reference feature bank thay vì giữ tất cả pairwise similarity maps như B0. Đây là thay đổi cách tổ chức tính toán để giảm bộ nhớ, giữ cùng nguyên tắc argmax nearest neighbor.

### 4.4. Reimplementation và kiểm thử

Các experiments được tích hợp vào CLI `inference_segmentation.py --experiment`. B1 gọi MP-INSID3 với K=1. B1 là control giúp kiểm tra liệu các thay đổi trong implementation có tạo sai lệch trước khi đánh giá K>1.

| Experiment | Model class | Số prototype tối đa | Vai trò |
|---|---|---:|---|
| B0 | `INSID3` | 1 | Official-code baseline |
| B1 | `MPINSID3` | 1 | Reimplementation control |
| M2 | `MPINSID3` | 2 | Multi-prototype |
| M4 | `MPINSID3` | 4 | Biến thể chính ban đầu |
| M8 | `MPINSID3` | 8 | Kiểm tra độ nhạy theo K |

Unit tests ban đầu kiểm tra spherical K-means, foreground/background backward gate, quantile fallback, max-of-mean scoring, public API và parity trên 30 synthetic episodes với encoder giả lập. Sáu test MP đã pass. Trên COCO, B0 và B1 cùng báo cáo mIoU 52.7%. Đây là bằng chứng về parity của metric ở độ chính xác log; vòng đầu chưa ghi predicted masks hoặc intermediate tensors từng episode để xác minh parity từng pixel trên dữ liệu thực.

### 4.5. Kết quả vòng thực nghiệm MP ngày 22/12/2026

Vòng đầu chạy B0, B1, M2, M4, M8 trên cùng cấu hình. Log gốc được lưu ở [`output/mp_insid_first/`](../output/mp_insid_first/), trước đó được commit trên branch `mp_insid3` với mã `54f98e7`. Các giá trị dưới đây lấy từ log đã làm tròn một chữ số thập phân.

| Experiment | mIoU (%) ↑ | Δ B0 (điểm %) | Quantization error ↓ | Episodes có cluster ≤3 patches |
|---|---:|---:|---:|---:|
| [B0](../output/mp_insid_first/coco-fold-1-B0_1222_0342/log.txt) | **52.7** | 0.0 | — | — |
| [B1](../output/mp_insid_first/coco-fold-1-B1_1222_0347/log.txt) | **52.7** | 0.0 | 0.1453 | 0/1.000 |
| [M2](../output/mp_insid_first/coco-fold-1-M2_1222_0353/log.txt) | 52.1 | -0.6 | 0.1094 | 317/1.000 |
| [M4](../output/mp_insid_first/coco-fold-1-M4_1222_0358/log.txt) | 51.6 | -1.1 | 0.0808 | 594/1.000 |
| [M8](../output/mp_insid_first/coco-fold-1-M8_1222_0403/log.txt) | 51.6 | -1.1 | 0.0609 | 785/1.000 |

Quantization error là trung bình theo episode của sai số cosine khi biểu diễn foreground reference bằng prototype gần nhất:

$$Q(P)=\frac{1}{n_f}\sum_{i=1}^{n_f}(1-\max_k x_i^\top p_k).$$

Tăng số prototype từ 1 lên 8 giúp quantization error giảm rõ rệt. Tuy nhiên, mIoU giảm khi chuyển sang multi-prototype, và M4/M8 cùng thấp hơn B0 1.1 điểm phần trăm ở độ chính xác log.

### 4.6. Phân tích thất bại của MP-INSID3

Diagnostics của B1, M2, M4, M8 cho thấy số foreground patches trung vị là 48, trung bình khoảng 120.71. Có 399/1.000 episodes với số foreground patches nhỏ hơn 32 và 224/1.000 episodes nhỏ hơn 16.

| Experiment | K_eff trung bình | Episodes có singleton cluster | Episodes có cluster ≤3 patches |
|---|---:|---:|---:|
| M2 | 1.959 | 133 | 317 |
| M4 | 3.606 | 299 | 594 |
| M8 | 6.253 | 493 | 785 |

M8 có gần một nửa episodes chứa ít nhất một prototype chỉ được hỗ trợ bởi một foreground patch. Điều này vẫn xảy ra dù đã giới hạn số prototype dựa trên số patch trung bình, do kích thước các cluster có thể mất cân bằng.

Từ kết quả này có ba giả thuyết cần kiểm chứng:

- **Local prototypes ít patch hỗ trợ.** Centroid có thể phản ánh một chi tiết đặc thù của reference thay vì đặc trưng có khả năng generalize sang query.
- **Thay đổi phân phối similarity và seed.** Max similarity giúp một vùng query match với nhiều lựa chọn hơn, đồng thời có thể tăng score của distractor hoặc chọn một seed thiên về bộ phận nhỏ. Vì toàn bộ aggregation phụ thuộc vào một seed, lựa chọn seed thay đổi có thể gây mất vùng foreground đúng.
- **Giới hạn của một seed và ngưỡng cố định.** Một prototype cục bộ có khả năng đại diện tốt cho một vùng, nhưng luật merge vẫn sử dụng intra-similarity với một seed duy nhất và threshold 0.2. Tác động của multi-prototype tại từng bước chưa được tách riêng trong vòng MP.

Những dữ liệu đã thu xác nhận rằng tăng K làm giảm quantization error và tăng tỷ lệ episode có local cluster nhỏ. Chúng chưa xác nhận cơ chế trực tiếp dẫn đến sai mask vì vòng MP chưa ghi candidate precision/recall, seed và TP/FP/FN từng episode. Kết quả âm trở thành cơ sở để thiết kế một intervention nhỏ hơn trong vòng GL.

## 5. Giai đoạn 3 — GL-INSID3

### 5.1. Động cơ và ý tưởng

INSID3 gốc có global prototype tổng hợp tất cả foreground patch, còn MP-INSID3 dùng các centroid cục bộ và max matching. Sau vòng MP, giả thuyết mới là global prototype cung cấp thông tin ngữ nghĩa tổng quát có ích khi chuyển từ reference sang query, trong khi các centroid cục bộ bổ sung thông tin về từng appearance mode. Việc kết hợp hai nguồn scoring có thể hạn chế sự phụ thuộc vào local prototypes quá đặc thù.

GL-INSID3 được phát triển trên branch `experiment/global-local-prototype`, từ code MP đã lưu kết quả. Implementation chia thành hai thay đổi để có thể quan sát ảnh hưởng riêng của chúng:

1. Lọc local clusters dựa trên số foreground patches hỗ trợ.
2. Kết hợp điểm global cosine và max local cosine với trọng số $\lambda$.

### 5.2. Lọc local cluster nhỏ

Vẫn fit tối đa K=4 local prototypes bằng cùng spherical K-means của MP. Với local centroid $p_k$, số patch được gán là:

$$n_k=\left|\{i:\arg\max_l x_i^\top p_l=k\}\right|.$$

Giữ lại những centroid có $n_k\geq4$. Nếu không có centroid đạt ngưỡng, dùng normalized global prototype làm local prototype dự phòng. Số prototype sau lọc vẫn có thể là 1, 2, 3 hoặc 4. Implementation giữ lại các centroid đủ điều kiện và ghi cluster sizes dựa trên assignments vào tập cuối cùng. Với foreground rất nhỏ, fallback về global prototype vẫn cho phép inference tiếp tục.

GL sử dụng thêm global prototype riêng được tính từ toàn bộ foreground. Khi chỉ có local prototype fallback bằng global, hai thành phần similarity trùng nhau về mặt công thức. Mask reference hoàn toàn rỗng dùng cùng xử lý empty mask của MP.

### 5.3. Global-local scoring

Với một query embedding $q$, hàm similarity kết hợp là:

$$s_\lambda(q)=(1-\lambda)q^\top p_g+\lambda\max_k q^\top p_k,\quad 0\leq\lambda\leq1.$$

Trọng số $\lambda=0.25$ nghĩa là 25% điểm local similarity và 75% điểm global similarity. Các hệ số này áp dụng trên **similarity scores**, không phải phép trộn các vector prototype thành một vector mới.

GL sử dụng cùng hàm tại forward gate và seed selection, tương ứng với $q=z_i^q$ và $q=c_j$. Ở bước aggregation, giữ max-of-mean cho local region score:

$$u_j^{GL}=(1-\lambda)\mu_j^\top p_g+\lambda\max_k\mu_j^\top p_k.$$

$$S_j^{GL}=a_j u_j^{GL}v_j,\qquad \hat M_q=\bigcup_{j:S_j^{GL}>\alpha}G_j.$$

Với $\lambda=0$, similarity trở về global scoring. Với $\lambda=1$, scoring chỉ sử dụng tập local prototypes đã lọc. Vì G4-100 có cùng số local prototypes tối đa và cùng local scoring với M4, so sánh G4-100/M4 giúp đánh giá tác động của filter. So sánh G4-025/050/075 với G4-100 giúp đánh giá ảnh hưởng của việc kết hợp global scoring khi filter được giữ giống nhau.

### 5.4. Implementation và các experiments

Lớp `GLINSID3` trong `models/gl_insid3.py` kế thừa `MPINSID3`, ghi đè bước fit và sắp xếp prototype cho scoring. Hàm `pool_prototype_scores` trong MP module hỗ trợ cả max pooling gốc và blending khi có `local_weight`. Shared inference pipeline tiếp tục xử lý feature extraction, debiasing, backward gate, query clustering, seed, merge và final mask.

```mermaid
classDiagram
    INSID3 <|-- MPINSID3
    MPINSID3 <|-- GLINSID3
    class INSID3 {
        Feature extraction
        Positional debiasing
        Original segmentation
        Mask refinement
    }
    class MPINSID3 {
        Spherical K-means
        Prototype scoring
        Chunked backward matching
        Cluster aggregation
    }
    class GLINSID3 {
        Filter local prototypes
        Append global prototype
        Fixed local weight
    }
```

Factory trong `models/__init__.py` lựa chọn model class theo experiment ID. Tất cả B0, B1, M2, M4 và M8 vẫn có thể chạy qua CLI. Các biến thể GL được thêm trực tiếp vào experiment choices, dùng cùng evaluator và chỉ hỗ trợ one-shot như MP.

| Experiment | Số local tối đa | Lọc cluster nhỏ | Local weight | Vai trò |
|---|---:|---|---:|---|
| B0 | — | — | 0 (global scoring) | Baseline |
| M4 | 4 | Không | 1.00 | MP control |
| G4-100 | 4 | Có | 1.00 | Filter-only ablation |
| G4-025 | 4 | Có | 0.25 | Global 75%, local 25% |
| G4-050 | 4 | Có | 0.50 | Global 50%, local 50% |
| G4-075 | 4 | Có | 0.75 | Global 25%, local 75% |

Trong quá trình phát triển, thêm unit tests cho score blending, max-of-mean region blending, filtering local clusters, fallback với foreground ít patch, public API và empty mask. Tại thời điểm commit implementation GL, 10/10 tests pass (gồm 6 tests MP và 4 tests GL). CLI help và cú pháp shell script cũng được kiểm tra. Các tests synthetic kiểm chứng logic; benchmark với pretrained DINOv3 và COCO được chạy sau đó trên server.

### 5.5. Logging bổ sung

Vòng GL vẫn ghi `log.txt` chứa cấu hình và mIoU. Các biến thể prototype tiếp tục ghi `prototype_diagnostics.jsonl` với episode ID, class ID, K_eff, foreground patches, cluster sizes, heterogeneity và quantization error. GL thêm `local_weight` và `blended_quantization_error`.

Mỗi experiment, bao gồm B0, còn ghi `episode_metrics.jsonl` với TP, FP, FN, IoU, precision và recall từng episode. Precision và recall trên toàn bộ tập có thể tính bằng micro aggregation như sau:

$$P_{micro}=\frac{\sum_e TP_e}{\sum_e(TP_e+FP_e)},\qquad R_{micro}=\frac{\sum_e TP_e}{\sum_e(TP_e+FN_e)}.$$

Nhờ vậy, có thể phân tích sai số foreground/background, số empty predictions, paired IoU và khoảng tin cậy của chênh lệch mIoU, thay vì chỉ quan sát một giá trị mIoU cuối cùng.

## 6. Kết quả vòng thực nghiệm GL và so sánh toàn quá trình

### 6.1. Kết quả mIoU

Vòng GL ngày 22/12/2026 chạy đủ sáu experiments với cùng cấu hình COCO trước đó. Các con số được tính lại từ class-wise TP/FP/FN trước khi làm tròn. Log gốc nằm ở [`output/global_local_insid/`](../output/global_local_insid/).

| Experiment | mIoU (%) ↑ | Δ B0 (điểm %) | Δ M4 (điểm %) |
|---|---:|---:|---:|
| [B0](../output/global_local_insid/coco-fold-1-B0-512-seed42_1222_0426/log.txt) | **52.73** | 0.00 | +1.09 |
| [M4](../output/global_local_insid/coco-fold-1-M4-512-seed42_1222_0431/log.txt) | 51.65 | -1.09 | 0.00 |
| [G4-100](../output/global_local_insid/coco-fold-1-G4-100-512-seed42_1222_0436/log.txt) | 51.96 | -0.77 | +0.32 |
| [G4-075](../output/global_local_insid/coco-fold-1-G4-075-512-seed42_1222_0452/log.txt) | 52.28 | -0.46 | +0.63 |
| [G4-050](../output/global_local_insid/coco-fold-1-G4-050-512-seed42_1222_0447/log.txt) | 52.38 | -0.36 | +0.73 |
| [G4-025](../output/global_local_insid/coco-fold-1-G4-025-512-seed42_1222_0441/log.txt) | **52.63** | -0.10 | +0.99 |

Kết quả B0 và M4 lặp lại đúng giá trị 52.7 và 51.6 ở độ chính xác một chữ số thập phân của vòng MP. G4-100 cải thiện khoảng 0.32 điểm so với M4, cho thấy việc lọc local cluster nhỏ có tác động tích cực trong lần thử này. Tất cả biến thể kết hợp global-local cải thiện so với M4, và mIoU tăng khi giảm local weight từ 1.0 xuống 0.25 với cùng tập local prototypes đã lọc.

G4-025 phục hồi khoảng 91% mức suy giảm mIoU của M4 so với B0. Có thể xem đây là phương pháp GL tốt nhất trong các cấu hình đã đánh giá, cách baseline chính xác khoảng 0.10 điểm phần trăm.

### 6.2. Phân tích lỗi segmentation

| Experiment | Micro precision (%) ↑ | Micro recall (%) ↑ | Mean episode IoU (%) ↑ | Empty predictions |
|---|---:|---:|---:|---:|
| B0 | 74.85 | 65.35 | 53.77 | 23 |
| M4 | 73.58 | 63.94 | 52.77 | 20 |
| G4-100 | 74.03 | 64.12 | 53.22 | 21 |
| G4-075 | 74.35 | 64.45 | 53.42 | 21 |
| G4-050 | 74.41 | 64.44 | 53.59 | 21 |
| G4-025 | 74.66 | 64.85 | 53.68 | 22 |

M4 làm tăng cả false positive và false negative so với B0. Từ M4 sang G4-100, FP giảm 150.661 pixels và FN giảm 57.043 pixels trên tổng 1.000 episodes. G4-025 tiếp tục giảm hai loại lỗi. So với B0, G4-025 có thêm 17.563 FP và 159.991 FN. Điểm cần cải thiện tiếp nằm chủ yếu ở khả năng bao phủ foreground.

Empty predictions chỉ dao động từ 20–23 trên 1.000 episodes. Các chênh lệch mIoU còn liên quan đến segmentation quality của các episode có mask khác rỗng. Chưa có log intermediate để quy chính xác từng lỗi FN cho forward gate, backward gate, seed hay merge.

### 6.3. Prototype diagnostics sau khi lọc

| Experiment | K_eff trung bình | Episodes có cluster ≤3 patches | Local quantization error ↓ | Blended quantization error ↓ |
|---|---:|---:|---:|---:|
| M4 | 3.606 | 594 | 0.08083 | — |
| G4-100 | 2.705 | 0 | 0.09658 | 0.09658 |
| G4-075 | 2.705 | 0 | 0.09658 | 0.10876 |
| G4-050 | 2.705 | 0 | 0.09658 | 0.12094 |
| G4-025 | 2.705 | 0 | 0.09658 | 0.13312 |

Sau lọc, không còn episode nào chứa local cluster có ≤3 patches trong dữ liệu đã chạy. Tất cả G4 có cùng cluster sizes và K_eff theo từng episode. Mặc dù local quantization error tăng từ 0.08083 lên 0.09658, mIoU tăng từ 51.65 lên 51.96 khi chỉ áp dụng filter. Khi thêm global score với trọng số cao, blended quantization error trên reference tăng nhưng mIoU query tiếp tục cải thiện.

Đây là một insight quan trọng của toàn bộ quá trình: giảm quantization error trên foreground của reference không đủ làm tiêu chí tối ưu hóa segmentation trên query. Reference representation cần có khả năng generalize qua khác biệt appearance giữa hai ảnh.

### 6.4. Paired analysis và thống kê

Episode ID, class ID và số foreground ground-truth pixels (`TP+FN`) của 1.000 episodes đều khớp giữa từng biến thể GL/M4 và B0 ở vòng hai. Cùng dataset loader và seed cung cấp cơ sở đối chiếu paired episodes, dù tên ảnh support/query chưa được lưu trong log để xác minh danh tính trực tiếp.

| Experiment | Episodes tốt hơn B0 | IoU bằng nhau | Episodes kém hơn B0 | CI 95% của Δ mIoU (điểm %) |
|---|---:|---:|---:|---|
| M4 | 67 | 842 | 91 | [-1.78, -0.44] |
| G4-100 | 68 | 857 | 75 | [-1.37, -0.15] |
| G4-075 | 55 | 886 | 59 | [-1.00, +0.07] |
| G4-050 | 39 | 921 | 40 | [-0.82, +0.10] |
| G4-025 | 29 | 952 | 19 | [-0.44, +0.20] |

Khoảng tin cậy dùng paired bootstrap stratified theo class, 4.000 lần resampling, seed 42. Mỗi lần resampling dùng cùng episode indices với replacement trong từng class cho B0 và biến thể, rồi tính chênh lệch class-wise mIoU. IoU được xem là bằng nhau nếu chênh lệch tuyệt đối không quá $10^{-9}$.

G4-025 giống B0 về IoU ở 95.2% episodes. Có 29 episodes được cải thiện và 19 episodes suy giảm. Mặc dù số episodes cải thiện nhiều hơn, mức độ thay đổi và class-wise pixel weighting dẫn tới mIoU tổng vẫn thấp hơn B0.

CI của ba phương pháp kết hợp global-local đều chứa 0. Do đó, hiện chưa có bằng chứng thống kê rằng G4-025 vượt B0 hoặc tương đương B0 theo một equivalence margin đã định trước. Khoảng tin cậy chỉ phản ánh episode resampling trên kết quả cụ thể này, chưa bao gồm biến thiên do seed, dataset hoặc ảnh xuất hiện lặp trong nhiều episode.

### 6.5. Phân tích theo đặc điểm foreground

Heterogeneity của reference là:

$$h(X)=1-\left\lVert\frac{1}{n_f}\sum_{i=1}^{n_f}x_i\right\rVert_2.$$

Với normalized feature, giá trị lớn hơn biểu thị các directions foreground đa dạng hơn. Chia 1.000 episodes thành bốn nhóm bằng nhau, theo các quartile 0.08786, 0.13561, 0.19171 của heterogeneity. Kết quả chênh lệch mean episode IoU với B0:

| Nhóm | Episodes | M4 | G4-100 | G4-025 |
|---|---:|---:|---:|---:|
| Q1 (thấp nhất) | 250 | -0.59 | +0.20 | +0.17 |
| Q2 | 250 | -0.20 | -0.31 | +0.11 |
| Q3 | 250 | -2.23 | -1.68 | -0.71 |
| Q4 (cao nhất) | 250 | -1.00 | -0.44 | +0.07 |

Các chênh lệch trong bảng được biểu diễn bằng điểm phần trăm. G4-025 cải thiện so với M4 ở cả bốn nhóm và cải thiện nhẹ so với B0 ở ba nhóm. Q3 vẫn là nhóm có mức suy giảm lớn nhất. Hiệu quả của local scoring không tăng đơn điệu theo heterogeneity, vì vậy cần xem xét đồng thời độ đa dạng của foreground và mức hỗ trợ của từng prototype khi thiết kế adaptive weighting.

## 7. Những quyết định thiết kế và bài học rút ra

| Quyết định | Lý do ban đầu | Kết quả hoặc bài học |
|---|---|---|
| Dùng B0 làm baseline và thêm B1 | Kiểm tra parity trước khi thay concept representation | mIoU B0/B1 cùng 52.7 ở vòng MP, 6 unit tests MP pass |
| Spherical K-means K=2/4/8 | Capture nhiều appearance modes | Quantization error giảm nhưng mIoU giảm, fit reference và transfer query là hai mục tiêu khác nhau |
| Hạn chế số prototype bằng `n_f // 4` | Giảm K khi reference có ít foreground | Số patch trung bình không bảo đảm kích thước tối thiểu cho từng cluster |
| Lọc local cluster có ít hơn 4 patches | Giảm các centroid ít dữ liệu hỗ trợ | G4-100 tăng 0.32 điểm so với M4, loại hết cluster nhỏ trong tập đã chạy |
| Thêm global prototype và blend scores | Giữ semantic summary toàn cục cùng thông tin cục bộ | G4-025 phục hồi khoảng 91% mức suy giảm của M4 |
| Giữ backbone, SVD, query clustering, backward gate và merge threshold | Cô lập tác động của scoring | Có thể so sánh dưới chung cấu hình, vẫn cần ablation theo từng bước để xác định nguyên nhân |
| Ghi per-episode TP, FP, FN và prototype diagnostics | Giải thích mIoU và phân tích cơ chế | Phát hiện residual gap chủ yếu liên quan đến FN, nhiều episodes có IoU không đổi |

Các đóng góp đã thực hiện gồm reimplementation nhiều prototype, tích hợp global-local scoring, cơ chế lọc centroid và hai vòng controlled experiments. Giá trị nghiên cứu hiện tại nằm ở việc xác định khó khăn của multi-prototype trong pipeline INSID3 và định lượng cách global scoring giúp phục hồi chất lượng. Tuyên bố lựa chọn phương pháp tốt hơn INSID3 gốc cần dữ liệu kiểm chứng bổ sung.

## 8. Hướng nghiên cứu tiếp theo và tiêu chí kiểm chứng

### 8.1. Adaptive weighting

Thay $\lambda$ cố định bằng $\lambda_e$ phụ thuộc reference của mỗi episode. Các tín hiệu có thể thử gồm foreground patch count, heterogeneity, K_eff, cluster support ratio và quantization error.

Ví dụ định hướng kiểm chứng:

$$\lambda_e=g(n_f,h(X),K_{\mathrm{eff}},\{n_k/n_f\}),\qquad 0\leq\lambda_e\leq1.$$

Trong đó $g$ là một quy tắc training-free cần thiết kế và lựa chọn trên development data. Một reference đồng nhất có thể cần ít local scoring, còn reference có nhiều local cluster đủ tin cậy có thể hưởng lợi từ local scoring hơn. Phân tích heterogeneity ở giai đoạn GL cho thấy chỉ sử dụng heterogeneity để tăng trọng số local chưa đủ căn cứ.

G4-025 là control có fixed weight cần so sánh với mọi adaptive rule. B0 vẫn là baseline chính. G4-100 và M4 giúp xác định tác động của filtering và local-only scoring.

### 8.2. Ablation theo từng bước của pipeline

Hiện GL áp dụng blended scoring đồng thời tại forward gate, seed selection và aggregation. Thiết kế tiếp theo có thể giữ global scoring ở hai bước và thay đổi scoring tại một bước, sau đó đánh giá từng tổ hợp. Điều này giúp xác định ảnh hưởng của local scores tại vị trí nào tạo ra cải thiện hoặc suy giảm.

Nên bổ sung intermediate diagnostics:

- Candidate precision/recall trên patch grid, trước và sau phép giao forward/backward gate.
- Seed cluster ID, seed size, tỷ lệ candidate patches và seed IoU với query ground truth chỉ ở bước evaluation.
- Cross score, intra score, area weight và số cluster được chọn qua merge threshold.
- Số foreground patches bị loại ở mỗi bước để phân tích FN của G4-025.

Single-seed aggregation và merge threshold có thể được khảo sát sau khi xác định cơ chế lỗi. Nếu thử multi-seed hoặc điều chỉnh threshold, cần có control riêng để đo tác động của từng thay đổi.

### 8.3. Experimental validity

Những kết quả đã thu là bằng chứng khám phá trên 1.000 episodes COCO với seed 42. Các trọng số GL đã được so sánh trên cùng bộ episodes này. Để chọn phương pháp cuối cùng và đánh giá khả năng generalization, cần:

1. Định nghĩa development và held-out protocol; lưu episode manifest gồm class ID, support image/mask ID và query image/mask ID.
2. Chọn adaptive rules hoặc hyperparameters trên development data, cố định cấu hình trước held-out evaluation.
3. Lặp lại với seed hoặc episode manifest khác, ưu tiên so sánh paired episodes giữa các model.
4. Đánh giá thêm SUIM hoặc PASCAL-Part nếu có dữ liệu để kiểm tra domain heterogeneity và part-level segmentation.
5. Đo inference runtime và peak VRAM trong cùng điều kiện. So sánh resolution 1024 hoặc bật CRF cho tất cả methods nếu có điều kiện chạy thêm.

Tiêu chí thành công là cải thiện class-wise held-out mIoU so với B0, có phân tích precision/recall, paired uncertainty và chi phí inference. Kết quả âm tiếp tục có giá trị khi được báo cáo cùng phạm vi đánh giá và nguyên nhân đã được kiểm chứng.

## 9. Quản lý source code và cách tái lập thực nghiệm

### 9.1. Các mốc Git

| Commit | Branch liên quan | Công việc |
|---|---|---|
| `0c165a1` | `main` (baseline của MP branch) | Code INSID3 gốc với CRF refinement ở configurable resolution |
| `08a1ef7` | `mp_insid3` | Implement MP-INSID3 và các prototype experiments |
| `5407eef` | `mp_insid3` | Điều chỉnh script chạy COCO |
| `54f98e7` | `mp_insid3` | Commit kết quả 5 experiments MP và các thay đổi hiện tại |
| `24e0526` | `experiment/global-local-prototype` | Implement GL-INSID3, filtered prototype ablations, per-episode logging, test và research plan |

Hai branch `mp_insid3` và `experiment/global-local-prototype` đã được push lên GitHub. Việc giữ cả hai model classes và experiment IDs trong branch GL cho phép chạy lại baseline và các ablations với cùng code evaluation hiện tại.

### 9.2. Cấu trúc module

| File | Vai trò |
|---|---|
| [`models/insid3.py`](../models/insid3.py) | Original INSID3, shared encoder/debiasing và refinement |
| [`models/mp_insid3.py`](../models/mp_insid3.py) | Spherical K-means, scoring, backward matching và aggregation |
| [`models/gl_insid3.py`](../models/gl_insid3.py) | Filter local prototypes và kết hợp global-local |
| [`models/__init__.py`](../models/__init__.py) | Factory và experiment mappings |
| [`datasets/coco.py`](../datasets/coco.py) | COCO episodic loader và fold selection |
| [`utils/clustering.py`](../utils/clustering.py) | Agglomerative clustering và query cluster centroids |
| [`utils/refinement.py`](../utils/refinement.py) | Bilinear upsampling và optional CRF |
| [`utils/metrics.py`](../utils/metrics.py) | Foreground/background evaluator và class-wise mIoU |
| [`inference_segmentation.py`](../inference_segmentation.py) | Evaluation entry point, log và per-episode metrics |
| [`tests/test_mp_insid3.py`](../tests/test_mp_insid3.py) | Unit tests cho MP và baseline parity |
| [`tests/test_gl_insid3.py`](../tests/test_gl_insid3.py) | Unit tests cho filtering và blending |

### 9.3. Chạy lại hai vòng thực nghiệm

Cần môi trường Python/CUDA phù hợp, dữ liệu COCO2014 theo [hướng dẫn chuẩn bị dữ liệu](data.md) và DINOv3-L/16 pretrained weights trong `pretrain/` theo README của repository. Chạy các lệnh từ repository root.

```bash
# Reproduce MP experiments với tất cả COCO folds
FOLD=-1 bash scripts/experiment.bash

# Reproduce GL experiments
OUTPUT_DIR=output/global_local_insid bash scripts/experiment_global_local.bash
```

Script MP có mặc định fold 0 nên cần đặt `FOLD=-1` như trên để khớp thực nghiệm đã lưu. Script GL mặc định fold -1, image size 512 và seed 42. Có thể chọn một biến thể riêng bằng:

```bash
EXPERIMENTS=G4-025 OUTPUT_DIR=output/global_local_insid \
    bash scripts/experiment_global_local.bash
```

Hoặc gọi CLI trực tiếp:

```bash
python inference_segmentation.py --dataset coco --data-root data \
    --fold -1 --model-size large --image-size 512 --shots 1 \
    --seed 42 --experiment G4-025 --exp-name coco-G4-025
```

Các CLI experiments tạo output directory theo experiment name và timestamp. `output/` hiện được ignore trong Git, nên raw data tại các đường dẫn dưới đây là kết quả được lưu ở workspace. Kết quả MP ban đầu cũng tồn tại trong Git history tại `54f98e7` dưới `outputs/`.

## 10. Tổng kết hiện trạng

Đến 22/12/2026, baseline INSID3 đã được tái lập trên COCO ở mIoU 52.7% (52.73% khi tính lại ở vòng GL). MP-INSID3 chứng minh multi-prototype giúp giảm reference quantization error, đồng thời ghi nhận chất lượng segmentation suy giảm khi tăng K. Giai đoạn GL kiểm chứng việc lọc các local prototype có ít patch hỗ trợ và kết hợp global summary với local modes. Phương pháp G4-025 đạt 52.63%, cải thiện gần một điểm phần trăm so với M4 và thu hẹp khoảng cách với INSID3 gốc còn 0.10 điểm.

Những bước tiếp theo sẽ tập trung vào độ tin cậy của local prototype và các nguyên nhân gây false negative khi aggregation. Để kết luận phương pháp cải tiến tốt hơn baseline, cần triển khai adaptive weighting hoặc scoring ablations, sau đó kiểm chứng bằng held-out experiments cùng cấu hình.

## 11. Tài liệu và dữ liệu tham chiếu

- [README của INSID3](../README.md) — phương pháp, installation và inference arguments.
- [MP-INSID3 Research Plan](MP_INSID3_Research_Plan.md) — research gap, thiết kế MP ban đầu và cập nhật thiết kế GL.
- [GL-INSID3 Experiment Results](GL_INSID3_Experiment_Results.md) — kết quả chi tiết, bảng TP/FP/FN, bootstrap và phân tích heterogeneity vòng hai.
- [Raw logs và diagnostics của vòng MP](../output/mp_insid_first/).
- [Raw logs, per-episode metrics và diagnostics của vòng GL](../output/global_local_insid/).
