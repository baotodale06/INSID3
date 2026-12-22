# MP-INSID3: Multi-Prototype Concept Representation for Training-Free In-Context Segmentation

> Research proposal & implementation plan — CS406 (Xử lý ảnh và ứng dụng)  
> Base paper: INSID3, CVPR 2026 Oral  
> Phạm vi: 5 ngày, 1 GPU 32 GB VRAM, frozen DINOv3-L/16, không huấn luyện neural network.  
> Trạng thái: đã hoàn thành ablation MP trên COCO; đang kiểm chứng global-local prototypes.

## Cập nhật hướng nghiên cứu sau thực nghiệm COCO

### Kết quả MP-INSID3 ban đầu

Đã đánh giá 1.000 episodes trên COCO (80 classes, `fold=-1`), 1-shot, DINOv3-L/16, input 512, seed 42, SVD rank 500, `tau=0.6`, `merge-thresh=0.2`, bilinear refinement. Log và diagnostics nằm trong [`outputs/`](../outputs/), commit `54f98e7` trên nhánh `mp_insid3`.

| Experiment | mIoU (%) | Quantization error trung bình | Episodes có local cluster ≤3 patches |
|---|---:|---:|---:|
| B0 | 52.7 | — | — |
| B1 | 52.7 | 0.1453 | 0.0% |
| M2 | 52.1 | 0.1094 | 31.7% |
| M4 | 51.6 | 0.0808 | 59.4% |
| M8 | 51.6 | 0.0609 | 78.5% |

B0 và B1 khớp mIoU ở độ chính xác báo cáo. K tăng giúp giảm lỗi biểu diễn trên reference nhưng mIoU giảm trên target. M8 có 493/1.000 episodes chứa ít nhất một singleton cluster. Đây là cơ sở để kiểm chứng giả thuyết local prototype ít patch dễ đặc thù hóa ngoại hình của reference, đồng thời max matching có thể làm nhiễu seed selection hoặc tăng false positive. Diagnostics hiện tại chưa đủ để xác định nguyên nhân trực tiếp.

### Phương pháp mới: global-local INSID3

Giữ prototype toàn cục $p_g=\operatorname{norm}(\frac{1}{n_f}\sum_i x_i)$ và xây dựng tối đa bốn local prototypes bằng spherical K-means như M4. Gán các foreground patches về centroid cosine gần nhất, loại centroid có ít hơn 4 patches. Nếu không còn centroid hợp lệ, dùng $p_g$ làm local prototype dự phòng. Với reference mask rỗng, model trả empty mask như MP-INSID3. K_eff và cluster sizes trong diagnostics được tính trên local prototypes còn lại sau khi lọc và gán lại patches.

Với embedding chuẩn hóa $q$, điểm matching được tính bằng

$$s_\lambda(q)=(1-\lambda)q^\top p_g+\lambda\max_k q^\top p_k.$$

Áp dụng tại forward gate và seed selection (với normalized query cluster centroid). Với query cluster $G_j$, giữ nguyên max-of-mean cho local scoring:

$$s_\lambda(G_j)=(1-\lambda)\frac{1}{|G_j|}\sum_{i\in G_j}z_i^\top p_g+\lambda\max_k\frac{1}{|G_j|}\sum_{i\in G_j}z_i^\top p_k.$$

Backward NN gate, query clustering, single-seed self-similarity, area weighting, merge threshold và mask refinement dùng chung với MP-INSID3. Khi $\lambda=0$ công thức trở về global scoring; khi $\lambda=1$ chỉ dùng local scoring đã lọc. G4-100 kiểm tra ảnh hưởng riêng của lọc cluster nhỏ khi so với M4; G4-025/050/075 kiểm tra việc pha trộn global và local khi cùng áp dụng filter.

| Experiment | Phương pháp | Local weight |
|---|---|---:|
| B0 | Official INSID3 | — |
| M4 | MP-INSID3 trước khi lọc | — |
| G4-100 | Bốn local prototypes, lọc cluster nhỏ | 1.00 |
| G4-025 | Global + filtered local | 0.25 |
| G4-050 | Global + filtered local | 0.50 |
| G4-075 | Global + filtered local | 0.75 |

### Thực nghiệm tiếp theo

Implementation nằm tại [`models/gl_insid3.py`](../models/gl_insid3.py), kế thừa MPINSID3. Trên server, chạy từ root repository:

```bash
bash scripts/experiment_global_local.bash
```

Mặc định script chạy sáu experiments trong bảng trên với cấu hình COCO của lần trước. Có thể thay `DATA_ROOT`, `FOLD`, `IMAGE_SIZE`, `SEED`, `OUTPUT_DIR` và `EXPERIMENTS` qua environment variables. Ví dụ chạy riêng G4-050:

```bash
EXPERIMENTS=G4-050 bash scripts/experiment_global_local.bash
```

Mỗi lần chạy lưu `log.txt`, `episode_metrics.jsonl` gồm TP, FP, FN, IoU, precision và recall (mẫu số rỗng dùng 0), và prototype diagnostics đối với các biến thể prototype. `iou` trong JSONL là tỉ lệ từ 0 đến 1; mIoU trong log vẫn dùng evaluator class-wise gốc. So sánh paired episodes theo episode ID và class ID với cùng seed và dữ liệu; khi chọn trọng số trên lần chạy development, đánh giá lại trên tập held-out trước khi kết luận cải thiện. Không thay CRF, image size, shots hay threshold giữa các biến thể trong cùng phép so sánh. Nếu mIoU tăng, phân tích nhóm foreground nhỏ, mức heterogeneity và thay đổi precision/recall để kiểm chứng cơ chế.

Các mục phía dưới mô tả thiết kế MP ban đầu và là tài liệu tham chiếu cho baseline.

## 0. Executive summary

**Mục tiêu:** Kiểm chứng liệu việc biểu diễn một visual concept bằng nhiều prototype trong không gian đặc trưng đã loại positional bias của DINOv3 có giúp INSID3 cải thiện khả năng phân vùng, đặc biệt ở đối tượng có nhiều bộ phận hoặc ngoại hình đa dạng.

**Ý tưởng chính:** Thay reference prototype duy nhất bằng một tập prototype được xây dựng bằng spherical K-means trên foreground patch embeddings. Tính điểm cross-image matching của một query patch hoặc một query cluster dựa trên prototype phù hợp nhất. Giữ nguyên backward nearest-neighbor matching, query agglomerative clustering, single-seed aggregation và mask refinement.

**Phương pháp chính (MP-INSID3):** K=4 prototypes (giá trị khởi đầu, lựa chọn cuối cùng trên development set), cosine max matching cấp cluster nhất quán, không thêm trainable parameters.

**Experiment matrix:** B0 (official INSID3), B1 (reimplementation, K=1), M2 (K=2), M4 (K=4) và M8 (K=8). Cả ba MP variants dùng spherical K-means, max matching và max-of-mean region scoring với cùng hyperparameters.

**Dataset:** SUIM để triển khai và chạy nhanh; PASCAL-Part làm kiểm chứng ở part level. Nếu download/preprocess PASCAL-Part gây chậm, hoàn thành nghiên cứu trên SUIM trước. Không cần SPair-71k vì improvement nhằm vào segmentation concept representation, không phải keypoint correspondence.

**Success criterion:** Kết quả held-out mIoU tăng so với INSID3 trên cùng episodes và cấu hình; phân tích paired confidence interval, precision/recall, độ đa dạng support và runtime. Kết quả âm vẫn là một kết quả nghiên cứu hợp lệ.

---

## 1. Problem definition

### 1.1. In-context segmentation

Một episode one-shot gồm reference image $I_r$, binary reference mask $M_r$, query image $I_q$ và query ground-truth mask $M_q$ (chỉ dùng để đánh giá).

$$
\hat M_q = f(I_q; I_r,M_r),\quad M_r,\hat M_q\in\{0,1\}^{H\times W}.
$$

K-shot là số **reference images**; trong tài liệu này dùng $S$ cho số shots, $K$ cho số prototypes, $G$ cho số query clusters. K=4 không đồng nghĩa 4-shot. Tất cả experiments giữ S=1 nhằm cô lập ảnh hưởng của prototype representation.

Không cần train segmentation decoder, không fine-tune backbone, không dùng query mask khi inference. Spherical K-means là fitting không giám sát trên các reference foreground features của episode, không phải gradient-based training.

### 1.2. Lý do chọn INSID3

INSID3 [1] khai thác một frozen DINOv3 backbone để thực hiện in-context segmentation thông qua feature matching và within-image grouping. Paper nghiên cứu semantic, part và personalized segmentation. Methodology cốt lõi có thể reimplement độc lập với PyTorch/scikit-learn trong thời gian ngắn.

- Reimplementation tập trung toàn bộ downstream algorithm, không train lại DINOv3.
- Một intervention ở reference representation có thể giữ nguyên các module khác.
- Có thể cache đặc trưng để chạy nhiều ablations mà không forward backbone lại.
- Phù hợp nghiên cứu self-supervised visual representations và low-label segmentation.

## 2. Baseline: INSID3

### 2.1. Pipeline và notation

| Ký hiệu | Ý nghĩa | Shape |
|---|---|---|
| $F_r,F_q$ | Original L2-normalized dense patch embeddings | $N_r\times D$, $N_q\times D$ |
| $Z_r,Z_q$ | Positional-debiased, L2-normalized embeddings | $N_r\times D$, $N_q\times D$ |
| $m_r$ | Binary reference mask trên patch grid | $N_r$ |
| $X$ | Reference foreground embeddings | $n_f\times D$ |
| $p_0$ | Single global concept prototype | $D$ |
| $P$ | Tập foreground prototypes đề xuất | $K\times D$ |
| $g_i$ | Query cluster id của patch i | scalar |
| $G_j$ | Tập patch thuộc query cluster j | variable |
| $c_j$ | Debiased normalized mean của cluster | $D$ |
| $o_j$ | Original normalized mean của cluster | $D$ |
| $a_j$ | Fraction patches thuộc candidate mask | scalar |

DINOv3-L/16: D=1024; kích thước ảnh 512/768/1024 tương ứng patch grid 32/48/64 mỗi chiều và N=1024/2304/4096.

### 2.2. Feature extraction và positional debiasing

Frozen encoder trích xuất last-layer patch embeddings. Theo code public, ước lượng positional subspace từ ảnh đen đã qua normalization; SVD trên centered patch features, giữ top r=500 directions.

$$
Z=\operatorname{norm}(F-FUU^\top).
$$

Dùng original features $F_q$ để clustering và intra-image similarity; dùng $Z_r,Z_q$ để cross-image matching. Giữ nguyên debiasing trong mọi experiment chính. Không đồng thời thử soft debiasing vì sẽ gây confound.

### 2.3. Reference prototype

Với $X=\{z_i^r:m_r(i)=1\}$:

$$
p_0=\operatorname{norm}\bigg(\frac{1}{n_f}\sum_{i=1}^{n_f}x_i\bigg).
$$

Trong official implementation, mỗi shot được mean-pool foreground trước, sau đó trung bình các shot và normalize. Với S=1, công thức trên tương đương.

### 2.4. Candidate localization, seed và aggregation

**Lưu ý reproduction:** paper [1], Eq. (6)–(14), mô tả backward correspondence, region prototype và phép nhân cross/intra similarity. Code công khai [2] còn dùng forward gate, fallback quantile, candidate area weights; seed trong code không bị merge bắt buộc như Eq. (14). Chọn **official-code baseline** làm chuẩn đối chiếu chính; không trộn hai phiên bản.

Ở one-shot:
- Forward score $f_i=z_i^q\cdot p_0$. Forward mask chọn score >0; nếu không có patch nào, code dùng ngưỡng quantile 0.9 (strict >).
- Backward match:

$$b_i=m_r\big(\arg\max_l z_i^q\cdot z_l^r\big).$$

- Candidate mask $C_i=\mathbf{1}[f_i>0]\land b_i$, có forward fallback như trên.
- Query agglomerative clustering trên original features; cosine similarity threshold 0.6 theo cấu hình gốc.
- Candidate clusters: cluster có ít nhất một candidate patch.
- Seed chọn cluster có cross-similarity cao nhất trong candidate clusters:

$$j^*=\arg\max_{j:a_j>0} c_j^\top p_0,$$

$$a_j=\frac{\sum_{i\in G_j}C_i}{|G_j|}.$$

- Intra-image score $v_j=o_j^\top o_{j^*}$.
- Official code tính cross-score cho aggregation bằng trung bình **patch scores**, không sử dụng normalized cluster centroid score của bước chọn seed:

$$u_j=\frac{1}{|G_j|}\sum_{i\in G_j}z_i^q\cdot p_0.$$

- Đặt $a_{j^*}=1$. Merge nếu $a_j u_j v_j > \alpha$ với $\alpha=0.2$; xử lý empty candidates theo code.
- Upsample và optional CRF như baseline.

Hãy kiểm tra chính xác normalization trong helper `compute_cluster_prototypes` của commit được sử dụng. Giữ nguyên helper đó làm nguồn sự thật; pipeline mô tả ở đây sử dụng normalized centroid cho seed/intra, phù hợp thiết kế cosine. Nếu helper khác, tái sử dụng kết quả helper để đạt parity.

### 2.5. Paper và code cần đọc

- Section 3.1: positional debiasing.
- Section 3.3: candidate localization và reference prototype.
- Section 3.4: seed-based cluster aggregation.
- Appendix B: hyperparameters gốc.
- `models/insid3.py`: `predict_mask`, `_locate_candidates`, `_seed_and_aggregate`.
- `utils/clustering.py`: query clustering, cluster prototypes.
- `inference_segmentation.py`, `opts.py`, `datasets/`: evaluation.
- `docs/data.md`: dataset preparation.

---

## 3. Research gap và hypothesis

### 3.1. Single-prototype bottleneck

Reference mask có thể cung cấp nhiều nhóm feature khác nhau, ví dụ người gồm tóc, áo, da, tay, chân. Global mean compress chúng thành một direction. Đây là một representation bottleneck có thể làm suy giảm similarity đối với những appearance modes ít phổ biến.

Giả sử concept gồm hai mode unit vectors $u,v$, $u^\top v=0$. Mode u chiếm 90% reference foreground, v chiếm 10%:

$$p_0=\frac{0.9u+0.1v}{\sqrt{0.9^2+0.1^2}}.$$

Một query patch giống v có cosine với single prototype chỉ khoảng 0.110; patch giống u khoảng 0.994. Nếu giữ cả hai prototypes, điểm max cosine của v là 1. Ví dụ minh họa khác biệt về representation, không chứng minh mIoU thực tế sẽ tăng.

Hậu quả tiềm năng:
1. Forward matching có thể bỏ sót modes có cosine âm với global prototype.
2. Seed bị thiên về appearance mode phổ biến trong support.
3. Query regions đúng nhưng có appearance khác với dominant mode có cross-score thấp, bị loại qua merge threshold.
4. Reference/background distractor có thể gần global mean hoặc gần một prototype cục bộ dù không thuộc target.

### 3.2. Limitation chính xác cần phát biểu

INSID3 **không phải** chỉ có một vector đại diện cho mọi khâu. Backward NN đã giữ toàn bộ individual reference patch features, query clustering đã mô hình hóa nhiều vùng, và intra-image similarity hỗ trợ mask completion. Gap nằm ở **single global concept summary dùng để tính forward gate, seed score và semantic term trong aggregation**.

Vì backward NN vẫn tồn tại, cần chứng minh multi-prototype mang thông tin bổ sung hữu ích, thay vì chỉ làm cho điểm similarity lớn hơn. Nếu ứng viên đúng đã bị backward gate loại hoặc intra-score thấp, thay prototype có thể không giúp.

Câu gap dùng trong report:

> INSID3 uses dense reference correspondences but summarizes the annotated concept with a single global prototype for cross-image scoring. Such a summary may inadequately represent heterogeneous foreground appearances. We investigate whether a compact, episode-specific mixture of prototypes improves training-free in-context segmentation without changing the backbone or region aggregation structure.

### 3.3. Related work và positioning

- PMMs [3] (2020): mixture prototypes trong few-shot semantic segmentation để biểu diễn nhiều vùng/appearance.
- ASGNet [4] (CVPR 2021): adaptive multiple-prototype extraction và prototype allocation, gồm một cơ chế clustering không cần học tham số.
- INSID3 [1] (CVPR 2026): dùng single frozen DINOv3, positional debiasing và cluster-based region aggregation.

**Không claim multi-prototype learning hoặc spherical K-means là mới.** Đóng góp đồ án là adaptation và controlled evaluation trong pipeline INSID3, phân tích interaction giữa debiased DINOv3 embedding space, foreground prototype bank, dense NN gate và region scoring. Chưa thực hiện systematic novelty search; không tuyên bố first-of-its-kind.

### 3.4. Research questions

- RQ1: Multi-prototype cross-image scoring có tăng held-out mIoU so với single prototype không?
- RQ2: mIoU, precision và recall thay đổi thế nào khi tăng K từ 1 lên 2, 4 và 8?
- RQ3: Gain thay đổi thế nào theo số foreground patches, support heterogeneity, domain và concept granularity?
- RQ4: Candidate localization và region scoring thay đổi thế nào theo K? Chi phí inference tăng bao nhiêu?

### 3.5. Hypotheses (falsifiable)

- H1: K>1 cải thiện mIoU và foreground recall trên support concepts có feature heterogeneity cao.
- H2: Tăng K làm giảm prototype quantization error trên reference foreground và có thể cải thiện candidate recall trên query.
- H3: Khi K quá lớn, false positives tăng hoặc gain giảm vì prototypes nhiễu và extreme-value bias.
- H4: MP tăng chi phí prototype fitting nhưng không tăng số trainable parameters; overhead nhỏ so với backbone/clustering (cần đo).

---

## 4. Proposed method — MP-INSID3

### 4.1. Tổng quan

```mermaid
flowchart TD
    A[Reference RGB and mask] --> B[Frozen DINOv3]
    Q[Query RGB] --> B
    B --> D[Positionally debiased features]
    D --> R[Foreground reference patches]
    R --> P[Spherical K-means prototype bank]
    D --> N[Backward NN gate]
    D --> FM[Multi-prototype forward score]
    P --> FM
    FM --> C[Candidate mask]
    N --> C
    B --> G[Original query feature clustering]
    G --> GS[Region-level prototype scores]
    P --> GS
    C --> GS
    GS --> S[Single seed selection]
    S --> M[Intra-image affinity and merging]
    G --> M
    M --> O[Upsampled segmentation mask]
```

Mỗi episode fit K foreground prototypes từ reference mask. Không có thông tin từ ground-truth query, không thêm backbone và không thay query clustering. Single seed được dùng nhất quán trong cả năm experiments.

### 4.2. Prototype extraction bằng spherical K-means

Với foreground features đã L2 normalize, $X\in\mathbb R^{n_f\times D}$, tối ưu:

$$
\min_{\{p_k\},\{a_i\}}\sum_{i=1}^{n_f}(1-x_i^\top p_{a_i}),\quad \lVert p_k\rVert_2=1.
$$

Mỗi iteration:
1. Assignment $a_i=\arg\max_k x_i^\top p_k$.
2. Update $p_k=\operatorname{norm}(\sum_{i:a_i=k}x_i)$.
3. Repeat đến khi labels không đổi hoặc max_iter=20.

Initialization: deterministic farthest-first, bắt đầu từ patch gần global centroid. Dùng cùng initialization trong M2, M4 và M8. Loại empty hoặc degenerate clusters và giảm K hiệu dụng nếu cần, theo skeleton ở mục 5.3.

**Small support safeguard:** $K_{eff}=\min(K,\max(1,\lfloor n_f/m\rfloor))$, m=4 patches/prototype (heuristic tối thiểu trung bình, không đảm bảo từng cluster có đủ m). Log K_eff và cluster sizes. Nếu n_f=0 theo mask downsampling, xử lý đúng baseline đã pin hoặc định nghĩa policy chung (trả empty mask, log và đưa vào evaluation).

K=1 gọi chính xác single-prototype code path, không chạy clustering. Với một prototype, spherical objective cho nghiệm normalized mean nếu mean không bằng zero.

### 4.3. Matching ở patch level

$$f_i^{MP}=\max_{k\leq K_{eff}} z_i^{q\top}p_k.$$

Tạo forward gate và intersection với backward gate như baseline, dùng threshold 0 và cùng fallback. Background patch references trong backward NN không bị loại khỏi feature bank. Việc chỉ NN đến foreground sẽ làm mất chức năng negative filtering của INSID3.

### 4.4. Scoring cấp cluster — thiết kế chính

Giữ một semantic mode nhất quán trong mỗi query cluster khi tính cross-score. Đặt

$$
c_j=\operatorname{norm}\left(\frac{1}{|G_j|}\sum_{i\in G_j}z_i^q\right),\qquad
\mu_j=\frac{1}{|G_j|}\sum_{i\in G_j}z_i^q.
$$

Seed score:
$$t_j=\max_k c_j^\top p_k.$$

Aggregation cross-score:
$$u_j^{MP}=\max_k \mu_j^\top p_k.$$

Seed $j^*=\arg\max_{j:a_j>0}t_j$; giữ $v_j$, $a_j$, merge threshold và fallback như code baseline.

$$S_j^{MP}=a_j u_j^{MP}v_j,\qquad \hat M_q=\bigcup_{j:S_j^{MP}>\alpha}G_j.$$

Nếu K=1, các công thức trở về đúng score baseline. Với K>1, mỗi cluster có thể chọn một prototype khác nhau. Mỗi episode sử dụng một seed duy nhất.

**Tại sao max-of-mean thay vì mean-of-max?**

$$\max_k \frac{1}{|G_j|}\sum_i s_{ik}\leq\frac{1}{|G_j|}\sum_i\max_k s_{ik}.$$

Mean-of-max cho phép mỗi patch chọn prototype khác nhau, dễ đạt score cao trên một cluster pha trộn nhiều modes. Max-of-mean conservative hơn khi một query cluster được kỳ vọng tương đối đồng nhất. M2, M4 và M8 đều dùng max-of-mean để giữ nhất quán cách tính region score.

---

## 5. Implementation guide

### Chạy implementation hiện tại

Các experiment được tích hợp vào CLI của repository. B0 dùng class `INSID3` gốc; B1, M2, M4 và M8 dùng class `MPINSID3` trong `models/mp_insid3.py`, tái sử dụng backbone, positional debiasing, query clustering và mask refinement. Dùng cùng dataset, seed, resolution và các hyperparameters cho cả năm lần chạy.

```bash
for experiment in B0 B1 M2 M4 M8; do
    python inference_segmentation.py --dataset suim --model-size large \
        --shots 1 --image-size 512 --seed 42 --experiment "$experiment" \
        --exp-name "suim-${experiment}"
done
```

Python API: `build_insid3(experiment="M4")`. Giá trị mặc định là B0. B1 và các MP variants yêu cầu one-shot. File `prototype_diagnostics.jsonl` ghi K_eff, số foreground patches, cluster sizes, heterogeneity và quantization error theo episode. Với reference mask hoàn toàn rỗng, B1/MP trả empty mask; B0 giữ logic official. Các snippets ở những mục sau mô tả thiết kế, còn implementation thực tế nằm trong repository.

### 5.1. Setup và baseline execution

```bash
git clone https://github.com/visinf/INSID3.git
cd INSID3
git rev-parse HEAD > baseline_commit.txt
git switch -c experiment/multi-prototype
# Tạo môi trường Python/CUDA theo README tại commit đã pin
# Cài requirements, DINOv3 và tải official weights vào pretrain/
python inference_segmentation.py --help
python inference_segmentation.py --dataset suim --model-size large \
    --shots 1 --image-size 512 --exp-name baseline-suim-512
```

Command dựa trên CLI public [2], chưa được chạy trong lần soạn tài liệu. Cần kiểm tra README/requirements, CUDA driver, actual flags và data paths của commit. Request quyền tải DINOv3 weights từ ngày 1.

Development dùng 512 và bilinear refinement; final ở 1024 nếu khả thi, với cùng refinement cho cả năm experiments. Public repo default bilinear, CRF opt-in. Không so trực tiếp baseline 512 với proposed 1024 hay paper full-resolution.

### 5.2. Module map

| Official module | Reimplementation baseline | MP extension |
|---|---|---|
| Feature extraction | DINOv3 pretrained APIs | Unchanged |
| Positional basis/project | FP32 projection và normalize | Unchanged |
| Reference mean pooling | Match official code | Add prototype bank |
| `_locate_candidates` | Forward + backward, fallback | Replace forward score only |
| Agglomerative clustering | Match thresholds/linkage | Unchanged |
| `_seed_and_aggregate` | Region seed, patch-mean cross score, area | Replace cross scoring only |
| `_finalize_mask` | Resize/CRF | Unchanged |
| Evaluation | Same dataset, masks, metric | Same |

Không copy/paste toàn bộ official code như một reimplementation tự viết. Dùng code official làm oracle, ghi attribution và Apache-2.0 license cho các phần reuse. Với deadline, ưu tiên independent implementation ở prototype/matching/aggregation, reuse dataset, DINO encoder và helper nếu cần; report phạm vi tự viết trung thực.

### 5.3. Prototype builder (starter PyTorch code)

Đoạn dưới là skeleton đề xuất, chưa được unit-test thực tế. Dùng FP32 cho clustering/normalization.

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def spherical_prototypes(x, k=4, max_iter=20, min_avg_patches=4):
    # x: [N_fg, D], foreground debiased features
    x = F.normalize(x.float(), dim=-1)
    n, d = x.shape
    if n == 0:
        return x.new_empty((0, d))
    k = min(k, max(1, n // min_avg_patches))
    p0 = F.normalize(x.mean(0, keepdim=True), dim=-1)
    if k == 1:
        return p0  # identical one-shot mean prototype
    # Farthest-first: start at representative patch.
    first = (x @ p0.T).flatten().argmax()
    centers = [x[first]]
    closest = x @ centers[0]
    for _ in range(1, k):
        idx = closest.argmin()
        if closest[idx] >= 1 - 1e-6:
            break
        centers.append(x[idx])
        closest = torch.maximum(closest, x @ centers[-1])
    p = torch.stack(centers)
    last_labels = None
    for _ in range(max_iter):
        sims = x @ p.T
        labels = sims.argmax(-1)
        if last_labels is not None and torch.equal(last_labels, labels):
            break
        last_labels = labels
        means = torch.zeros_like(p)
        means.index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=len(p))
        good = (counts > 0) & (means.norm(dim=1) > 1e-8)
        if not good.any():
            return p0
        new_p = F.normalize(means[good], dim=-1)
        # Drop empty/degenerated centers; don't retain zero vectors.
        if len(new_p) != len(p):
            last_labels = None
        p = new_p
    return p
```

Farthest-first có thể chọn outlier. Code chọn drop empty centers thay vì reseed để đơn giản; dùng cùng chính sách ở mọi run, ghi K_eff. Trường hợp global mean gần zero cần ghi diagnostic; với K=1 giữ policy baseline để parity.

### 5.4. Matching và scoring code skeleton

```python
@torch.no_grad()
def backward_candidates(q, r, mask, chunk_size=256):
    # q: [N_q,D], r: [N_r,D], mask: flattened bool [N_r].
    # reference bank includes FG AND BG.
    out = []
    for start in range(0, len(q), chunk_size):
        sim = q[start:start + chunk_size] @ r.T
        out.append(mask[sim.argmax(dim=1)])
    return torch.cat(out)

@torch.no_grad()
def mp_scores(zq, zr, mask_r, p):
    if len(p) == 0:
        return zq.new_zeros(len(zq)), torch.zeros(
            len(zq), device=zq.device, dtype=torch.bool)
    patch_proto = zq @ p.T
    patch_score = patch_proto.max(dim=-1).values
    forward = patch_score > 0
    if not forward.any():
        forward = patch_score > torch.quantile(patch_score.float(), .9)
    backward = backward_candidates(zq, zr, mask_r)
    return patch_score, forward & backward

def cluster_means(x, labels, num_clusters):
    # Example assumes all labels valid in [0, G-1].
    means = x.new_zeros((num_clusters, x.shape[-1]))
    means.index_add_(0, labels, x)
    sizes = torch.bincount(labels, minlength=num_clusters)
    return means / sizes.clamp_min(1).unsqueeze(1), sizes

@torch.no_grad()
def mp_merge(fq, zq, labels, candidate, p, alpha=.2):
    # All inputs flat; assumes dense, valid cluster IDs.
    if not candidate.any():
        return candidate
    g = int(labels.max().item()) + 1
    mu, sizes = cluster_means(zq, labels, g)
    orig_mu, _ = cluster_means(fq, labels, g)
    c = F.normalize(mu, dim=-1)
    o = F.normalize(orig_mu, dim=-1)
    votes = torch.bincount(labels[candidate], minlength=g)
    area = votes.float() / sizes.clamp_min(1)
    seed_scores = (c @ p.T).max(dim=-1).values
    seed_scores = seed_scores.masked_fill(votes == 0, -torch.inf)
    seed = seed_scores.argmax()
    cross = (mu @ p.T).max(dim=-1).values
    intra = o @ o[seed]
    area[seed] = 1.0
    combined = cross * intra * area
    return (combined[labels] > alpha)
```

Implementation note: helper code assumes contiguous valid IDs, no padding/ignore patches, consistent dtype và unit-normalized inputs. Official model có thể dùng -1 invalid id; giữ mapping hoặc lọc invalid trước reduce. Dùng chính cluster prototype helper của commit cho baseline parity, dùng max matching cho M2, M4 và M8. Không clamp similarity hoặc force seed union ở MP nếu baseline không làm vậy.

### 5.5. Core inference pseudocode

```text
INPUT: reference image, binary support mask, query image, hyperparameters
1. Extract F_r, F_q with frozen DINOv3.
2. Project -> Z_r, Z_q; downsample reference mask exactly as baseline.
3. Select reference FG feature matrix X; handle empty FG identically.
4. Build prototype bank P (K=1 invokes original global prototype).
5. Compute backward NN gate from ALL reference patches.
6. Compute forward score from P; apply original fallback.
7. Intersect masks -> candidate patch mask.
8. Cluster original query features with original algorithm.
9. Compute original and debiased query region means.
10. Select ONE seed by maximal candidate cluster cross-score.
11. Score clusters by cross * intra * candidate-area.
12. Use original merge rule, upsampling, optional CRF.
OUTPUT: binary mask, diagnostics, timing.
```

### 5.6. Proposed project structure

```text
insid3-research/
├── configs/
│   ├── baseline.yaml
│   └── mp.yaml
├── core/
│   ├── encoder.py
│   ├── debias.py
│   ├── prototypes.py
│   ├── matching.py
│   ├── clustering.py
│   └── aggregation.py
├── experiments/
│   ├── make_episodes.py
│   ├── reproduce.py
│   ├── evaluate.py
│   ├── sweep.py
│   └── analysis.py
├── tests/
│   ├── test_prototypes.py
│   ├── test_matching.py
│   └── test_parity.py
├── cache/
├── manifests/
├── results/
├── app.py
└── README.md
```

### 5.7. Unit tests & baseline parity checklist

| Test | Expected |
|---|---|
| K=1 | Prototype vector equals normalized mean |
| Orthogonal 2-mode synthetic support | Centroids recover two modes approximately |
| Repeated identical vectors | K_eff reduces; no NaN |
| n_fg=1, 0 | Falls back to one prototype/defined empty policy |
| Invalid/empty cluster | No divide-by-zero, ignore or handle consistently |
| Backward full bank vs chunked | Exact argmax equivalent, excluding numerical ties |
| All scores <=0 | Same official quantile fallback |
| Max matching K=1 | Equals baseline score |
| Seed/merge with same P | Match official intermediate tensors |
| Final K=1 masks | Exact equality on deterministic same precision/device, or investigate all mismatches |

Run 20–30 diverse real episodes (including very small masks) for parity. Compare patch features, masks at grid level, backward mask, candidate mask, cluster labels up to permutation, seed, raw scores and final mask. Numerical tolerance e.g. 1e-5 for FP32 computations; inspect threshold-near differences. Only move to improvement after baseline parity or explicitly document any remaining mismatch.

### 5.8. Configuration (proposed, not official schema)

```yaml
encoder: dinov3_vitl16
image_size: 512  # final 1024 if feasible
weights: pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
shots: 1
debias:
  rank: 500
cluster:
  tau: 0.6
merge_threshold: 0.2
refinement: bilinear
prototype:
  count: 4  # B1: 1, M2: 2, M4: 4, M8: 8
  method: spherical_kmeans
  init: farthest_first
  max_iter: 20
  min_avg_patches: 4
  pooling: max
  aggregation: max_of_mean
eval:
  seed: 42
  episode_manifest: manifests/suim_test.jsonl
  chunk_size: 256
```

---

## 6. Experimental design

### 6.1. Data selection

| Dataset | Paper domain | Role | Preparation |
|---|---|---|---|
| SUIM | Underwater semantic segmentation | Main; quick reproduction & experiments | Repo data guide: 1,635 image/mask pairs |
| PASCAL-Part | Object part segmentation | Secondary; granularity/generalization | VOC2010 + prepared part annotations; repo guide |
| PerMIS | Personalized segmentation | Out of scope | Large video/BURST prep |

SUIM is practical but not necessarily the strongest test of heterogeneous concepts; PASCAL-Part provides a complementary test at finer granularity. Do not construct a biased handpicked test set of cases that favor MP.

- SUIM: https://www.kaggle.com/datasets/heyoujue/suim-merged
- PASCAL-Part: https://github.com/visinf/INSID3/blob/main/docs/data.md

Follow official dataset loader and split convention. Verify ignored labels, class identifiers, episodic sampling and fold indices. SUIM merged dataset is not automatically an official train/test split; use repo protocol. If dev/test split must be created for this project, define it first from permitted data, with disjoint underlying image IDs between dev and held-out test, including support/query roles; avoid near-duplicate leakage if scene/video IDs available. Label custom result as reduced-protocol experiment, not official benchmark reproduction.

### 6.2. Episode protocol

1. Use original evaluation script to attempt official reproduction on available dataset.
2. For controlled ablation, freeze support/query pairing by recording manifest; all methods run EXACT same episodes.
3. Development target: 100–200 episodes, class-balanced if dataset supports it. Test target: 500–1,000 episodes on SUIM, 300–500 on PASCAL-Part if feasible. These are proposed budgets, NOT official episode counts.
4. If official protocol takes too long, report subset fold/size and sample once independently of method performance.
5. For each line store `episode_id, dataset, fold, class_id, support_ids, query_id, support_mask_paths, query_mask_path, seed`. The query mask path must only be consumed by evaluator.
6. Run B0, B1, M2, M4 and M8 on dev and held-out test. Select the main K on dev and freeze the configuration before test; report all five predeclared results. Use the same fixed merge threshold 0.2.
7. Use one-shot for all experiments with identical reference selection.

### 6.3. Experiment matrix

| ID | Method | Change |
|---|---|---|
| B0 | Official INSID3 | Official-code reference |
| B1 | Own INSID3, K=1 | Reimplementation |
| M2 | MP-INSID3 K=2 | Spherical centroids + max matching |
| M4 | MP-INSID3 K=4 | Main starting variant |
| M8 | MP-INSID3 K=8 | Prototype count sensitivity |

B0 và B1 dùng để kiểm tra baseline parity. So sánh M2, M4 và M8 với B1 trên cùng episodes để đánh giá ảnh hưởng của số prototypes. Cả ba MP variants áp dụng multi-prototype scoring ở forward gate, seed và aggregation.

### 6.4. Fair comparison

- Freeze backbone/model weights, positional rank, pre/postprocessing, cluster threshold, refinement, query clusters and backward NN gate.
- Primary comparison at identical merge threshold 0.2 tests drop-in replacement.
- No extra reference examples, no query label or test class-specific hyperparameters.
- Report exact effective K, resolution, episode list, code version, GPU, dtype, runtime conditions.

### 6.5. Metrics và analysis

**Primary metric:** dataset evaluator's official mIoU. Verify whether it is class-wise aggregate intersection/union or average per-episode IoU. Use official metric for comparable reproduction and separately report mean episode IoU.

Episode foreground IoU:
$$\operatorname{IoU}_e=\frac{TP_e}{TP_e+FP_e+FN_e}.$$

Class-wise aggregate:
$$\operatorname{mIoU}=\frac1{|\mathcal C|}\sum_{c\in\mathcal C}\frac{\sum_{e:y_e=c}TP_e}{\sum_{e:y_e=c}(TP_e+FP_e+FN_e)}.$$

Also report foreground precision, recall, Dice (define macro/micro aggregation), empty-prediction rate, candidate recall and candidate precision at patch grid (consistent query GT downsample only in evaluation). For zero denominators, use official policy and document; do not silently exclude failed episodes. Optional Boundary F1 only if refine/boundary analysis is needed.

### 6.6. Mechanism analysis — quan trọng hơn chỉ tăng mIoU

**A. Support heterogeneity.** With unit-normalized X, define $h=1-\Vert\operatorname{mean}(X)\Vert_2$ in [0,1]. Larger h implies greater directional dispersion, not necessarily meaningful semantic multimodality (may be noise/boundary artifacts).

Group episodes into low/mid/high heterogeneity by dev quantiles; freeze cutoffs and show sample sizes. Compare paired IoU gain of M2, M4 and M8 versus B1 in each bin. Control for reference foreground size by stratifying or scatter analysis. Also plot K_eff distribution.

**B. Prototype quantization error:**
$$E_K=\frac1{n_f}\sum_i\left(1-\max_k x_i^\top p_k\right).$$
This should generally decrease with richer representation (not guaranteed for independent local fits). Lower support error alone is not evidence of segmentation improvement. Compare E_K and held-out query IoU.

**C. Candidate-stage diagnostic:** quantify baseline vs MP candidate recall/precision and cluster purity. If candidate recall rises but final IoU does not, single-seed affinity may be bottleneck. Count true FG patches lost to backward gate and merge threshold; no query labels used in inference.

**D. Score distribution:** distributions of region scores for actual FG-heavy vs BG-heavy clusters (evaluated retrospectively), and false-positive gains. Inspect shifts when K increases at the fixed merge threshold.

**E. Failure modes:** small reference region, homogeneous concepts, camouflage, foreground mask mixed with context, patch-scale boundary errors, multiple objects and occlusion. Sample at least 6 improved, 6 degraded and 6 typical episodes after test is finalized; do not only show successes.

### 6.7. Statistical reporting

- Report absolute mIoU percentage-point change (e.g. 54 -> 56 means +2 pp, not +2% relative).
- Store per-episode TP/FP/FN and IoU for all methods.
- Paired bootstrap 2,000 resamples, same episode selection for both methods; recompute official mIoU from resampled records for mIoU difference. Prefer grouping by shared query image within a class, or grouping by episode dependency blocks, because many episodes reuse images. If using a simpler episode-level CI, label it approximate, not independent-image confidence.
- Summarize mean paired IoU gain, median gain, win/tie/loss rate. If CI spans zero, conclude evidence is inconclusive; avoid claiming statistically significant improvement.
- State sample sizes, fold numbers and any excluded corrupted inputs with identical policy for all methods.

### 6.8. Runtime and resource evaluation

| Stage | Expected complexity, illustrative |
|---|---|
| Spherical K-means | O(T n_f K D), T iterations |
| Prototype-forward scores | O(N_q K D) |
| Cluster scoring | O(G K D) |
| Backward nearest neighbor | O(N_q N_r D), unchanged |
| Dense query clustering | Requires O(N_q²) pair similarity if implementation is dense |

For resolution 1024: N=4096, D=1024. Single feature map FP32 ~16 MiB; dense similarity matrix FP32 ~64 MiB, excluding temporary tensors, framework overhead and backbone. FP32 cache for 1,635 unique images at 1024 ~25.5 GiB for original features alone, ~51 GiB for both original/debiased. FP16 cache reduces halves; test numerical parity before using compressed caches. Budget disk 100 GB+ if storing feature pairs, data and logs. Avoid caching all NxN similarity matrices; cache only backward gate or NN indices per episode where useful.

Cache keys include model/checkpoint hash, preprocessing, resolution, dtype, debias config, image ID; query cluster cache adds query clustering config. Since prototype method only changes reference scoring, reuse original/debiased features, query clusters and backward NN. Candidate areas and seed must be recomputed for each variant.

32GB VRAM is plausible for inference-only DINOv3-L, not benchmarked here. Use on-device FP32 for SVD/similarity where appropriate, inference_mode, optional BF16 backbone after parity checks. Measure peak GPU memory for actual pipeline. Agglomerative clustering often CPU-bound; rent GPU with enough CPU/RAM and storage.

Timing protocol: warmup 10 episodes, evaluate ~100 representative episodes, synchronize GPU around each measured section; report median/p95 latency, throughput and peak CUDA memory. Report cold end-to-end latency including DINOv3 and clustering separately from cached ablation latency. Reset peak memory per run. Use same hardware/precision for comparison.

### 6.9. Result tables (fill only after running)

Paper reference, separate from local results: INSID3 arXiv v1 Table 1 reports SUIM 54.9 and PASCAL-Part 50.5 mIoU (%) in 1-shot. These are published results, not reproduction targets at reduced resolution/custom splits.

| Method | K requested | SUIM mIoU % | PASCAL-Part mIoU % | Precision | Recall | ms/episode |
|---|---:|---:|---:|---:|---:|---:|
| Official local B0 | 1 | — | — | — | — | — |
| Reimplemented B1 | 1 | — | — | — | — | — |
| M2 | 2 | — | — | — | — | — |
| M4 | 4 | — | — | — | — | — |
| M8 | 8 | — | — | — | — | — |

| Method | Candidate recall | Seed cross score | mIoU % | Δ vs B1 (pp) |
|---|---:|---:|---:|---:|
| B0 | — | — | — | — |
| B1 | — | — | — | — |
| M2 | — | — | — | — |
| M4 | — | — | — | — |
| M8 | — | — | — | — |

| Support heterogeneity bin | n | B1 IoU | M2 Δ vs B1 | M4 Δ vs B1 | M8 Δ vs B1 |
|---|---:|---:|---:|---:|---:|
| Low | — | — | — | — | — |
| Medium | — | — | — | — | — |
| High | — | — | — | — | — |

### 6.10. Qualitative visualization

Mỗi panel nên có reference RGB, reference mask, color-coded support prototype assignments (không đồng nghĩa các part labels), query RGB, single-prototype score map, multi-prototype max score map, prototype winner map, candidate masks, query clusters, baseline/proposed masks và GT. So sánh score maps dùng cùng color scale để tránh exaggeration. Highlight TP/FP/FN bằng overlay.

Plots: mIoU/recall/precision vs K; support heterogeneity vs paired IoU gain; runtime overhead; candidate recall vs final IoU. Visuals quan trọng cho report và app.

---

## 7. Five-day execution plan

| Ngày | Task chính | Deliverable | Gate |
|---|---|---|---|
| 1 | Request weights; pin repo; tải SUIM; official demo + 20 episodes; kiểm tra eval/data | Official baseline chạy | DINOv3, candidate/cluster output hợp lệ |
| 2 | Reimplement downstream; kiểm thử K=1; freeze manifests; cache pilot | Baseline parity & reproducible protocol | Không tiếp tục nếu parity lệch mà chưa hiểu nguyên nhân |
| 3 | Implement spherical prototype builder; MP patch/cluster scorers; dev evaluation B0/B1/M2/M4/M8 | Proposed method & dev results | Chọn K chính trên dev và khóa config trước test |
| 4 | Held-out SUIM (B0/B1/M2/M4/M8); secondary PASCAL-Part nếu kịp; ci/metrics/timing; visualize | Results tables & failure analysis | Hoàn thành kết quả của cả năm experiments |
| 5 | Viết report, prototype count analysis, demo Gradio, presentation | Final project | Documentation và scripts tái lập |

GPU rental: benchmark 50 episodes để ước lượng theo measured seconds/episode, không dựa duy nhất vào reported runtime. Chi phí = giá thuê/giờ × tổng giờ thực tế. Ưu tiên cache một lần trước các sweeps; dừng instance khi không tính toán.

Fallback:
- DINOv3 weights chậm: dùng official available smaller checkpoint chỉ nếu quyền đã có; giảm SVD rank phù hợp dimension, report reduced configuration, giữ chung cho B0/B1/M2/M4/M8. Không lấy paper Large numbers làm kết quả reproduction.
- Resolution 1024 chậm: chạy tất cả phương pháp ở 512 hoặc 768 với cùng resolution cho cả năm experiments.
- PASCAL-Part không sẵn sàng: hoàn thành SUIM, ghi limitation chưa kiểm chứng part domain.
- MP không tăng mIoU: kiểm tra upward bias, candidate recall, mode diversity và seed bottleneck; vẫn báo cáo negative results. Không thay đổi test set để có gain.

## 8. Demo application

Gradio app nhận reference RGB + binary mask + query RGB; chọn B1, M2, M4 hoặc M8, hiển thị predicted mask overlay, prototype assignment và similarity heatmap. Có so sánh side-by-side và latency. Không yêu cầu ground truth trong app. Optional download predicted binary mask. Đây là research demo, không phải production/clinical-ready system.

## 9. Expected contributions, risks and interpretation

### Expected contributions (conditional)

1. Reimplementation và verified parity của INSID3 downstream algorithm.
2. Episode-specific spherical foreground prototype bank kết hợp với region-level multi-prototype scoring.
3. Controlled analysis về representation heterogeneity, candidate/seed modules, precision-recall tradeoff và compute overhead.
4. Interactive demo training-free one-shot segmentation.

### Risks

| Risk | Hậu quả | Mitigation |
|---|---|---|
| Max score bias | False positives tăng khi K tăng | Compare precision/recall and score distributions across K |
| Tiny mask/heterogeneous boundaries | Nhiễu prototypes | K_eff cap, log small masks, consistent downsampling |
| One seed bottleneck | Correct clusters vẫn bị loại | Candidate/merge diagnostics; không trộn multi-seed |
| Appearance modes không align support/query | Prototypes miss true regions | Analyze failed episodes; no guarantee of gain |
| Score change alone explains gain | Improvement không thuyết phục | Fixed threshold and score diagnostics; causal attribution to heterogeneity remains limited |
| Data leakage via tuning | Inflated results | Fixed disjoint development/test manifests |
| Baseline mismatch | Invalid comparisons | Oracle parity checks |
| CPU clustering/disk bottleneck | Deadline risk | Reduced resolution, caching, measured cost |

**Go/no-go:** Nếu K>1 không mang lại consistent held-out gain, không claim SOTA. Kết luận có thể là đơn prototype đủ tốt nhờ dense matching và structural aggregation; multi-prototype chỉ giúp một số heterogeneous concepts nhưng làm giảm specificity. Đây là một insight có giá trị hơn việc trình bày cải tiến chưa được kiểm chứng.

## 10. References

1. Cuttano, C., Trivigno, G., Reich, C., Cremers, D., Masone, C., & Roth, S. (2026). *INSID3: Training-Free In-Context Segmentation with DINOv3.* CVPR 2026 Oral. [Paper HTML](https://arxiv.org/html/2603.28480v1) | [CVF paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf) | [Project page](https://visinf.github.io/INSID3/).
2. INSID3 official code, Apache-2.0. [Repository](https://github.com/visinf/INSID3) | [Core implementation](https://github.com/visinf/INSID3/blob/main/models/insid3.py) | [Dataset instructions](https://github.com/visinf/INSID3/blob/main/docs/data.md). Public main branch was inspected on 2026-12-21; pin an actual commit before experiments.
3. Yang, B., Liu, C., Li, B., Jiao, J., & Ye, Q. (2020). *Prototype Mixture Models for Few-shot Semantic Segmentation.* [arXiv:2008.03898](https://arxiv.org/abs/2008.03898).
4. Li, G., Jampani, V., Sevilla-Lara, L., Sun, D., Kim, J., & Kim, J. (2021). *Adaptive Prototype Learning and Allocation for Few-Shot Segmentation.* CVPR 2021. [arXiv:2104.01893](https://arxiv.org/abs/2104.01893).
5. Siméoni, O., et al. (2025). *DINOv3.* [Paper](https://arxiv.org/abs/2508.10104) | [Official repository](https://github.com/facebookresearch/dinov3).

---

**Scope note:** Tài liệu là kế hoạch nghiên cứu chi tiết, không phải implementation đã chạy. Các module đề xuất, hyperparameters mới, kích thước episode subsets, thời gian chạy và gain kỳ vọng chưa được kiểm chứng trên GPU. Các code snippets minh họa logic và cần unit-test/integration-test trong repo. Phạm vi thực nghiệm gồm B0, B1, M2, M4 và M8. Các MP variants dùng max-of-mean để giữ region consistency. Kết quả phân tích chỉ đánh giá ảnh hưởng của K trong thiết kế này. Cả original paper equations và public implementation cần được phân biệt khi báo cáo reproduction.
