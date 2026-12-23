# Demo so sánh INSID3 và G4-025

## Khởi chạy

Từ thư mục gốc INSID3, cài đặt thư viện demo vào môi trường Python đang dùng để chạy INSID3.

```bash
pip install "gradio>=6.1,<7"
python demo.py --device cuda --data-root data
```

Nếu dùng uv, có thể cài cả môi trường bằng `uv sync --extra demo`, sau đó chạy `uv run python demo.py`. Demo tự chọn CUDA nếu có, nếu không sẽ chạy CPU. Cần checkpoint `pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` và mã nguồn DINOv3 (được tải qua PyTorch Hub ở lần khởi tạo đầu tiên).

Truy cập [http://127.0.0.1:7860](http://127.0.0.1:7860).

- Ba input gồm target, reference và mask nhị phân của reference. Mask có nền đen (0) và foreground trắng (1 hoặc 255), cùng kích thước với ảnh reference. Nên sử dụng PNG cho mask.
- Bấm **Segment with both models** để nhận hai ảnh target được phủ màu xanh tại vùng foreground dự đoán, một từ baseline B0 và một từ G4-025.
- Ba ảnh input và hai ảnh output sử dụng khung hiển thị cùng chiều cao, tự phóng ảnh nhỏ theo tỷ lệ gốc để dễ quan sát. Kích thước ảnh dùng cho inference và file output vẫn theo quy trình thực nghiệm.
- Hai phương pháp dùng cùng DINOv3-Large, kích thước inference 512 × 512, SVD 500, tau 0,6, merge threshold 0,2, seed 0 và không dùng CRF, tương ứng với lần chạy full.
- Ví dụ ảnh mèo có sẵn trong repo được nạp mặc định để thử giao diện, chưa có số liệu cải thiện trong log của thực nghiệm full.
- Mở mục **Example inputs**, chọn episode rồi bấm **Load episode** để điền ba input của case. Các case cần dữ liệu gốc đã chuẩn bị theo [data.md](data.md). Có thể chỉ định đường dẫn bất kỳ bằng `--data-root /path/to/data`.

## Các input mà G4-025 cải thiện rõ rệt

Các tên file COCO dưới đây được khôi phục bằng cách tái hiện trình tự lấy mẫu của dataset với seed 0. Sử dụng split COCO của Matcher được repo chỉ định trong tài liệu dữ liệu, thứ tự class ID khớp với toàn bộ 4.000 episode trong log B0. Tất cả ảnh trong bảng nằm tại `data/COCO2014/val2014/`.

| Fold / Episode | Class ID | Target | Reference | Giá trị nhãn foreground trong mask gốc | IoU B0 | IoU G4-025 |
|---|---:|---|---|---:|---:|---:|
| 1 / 435 | 5 | COCO_val2014_000000446206.jpg | COCO_val2014_000000220041.jpg | 6 | 0,00% | 78,93% |
| 2 / 48 | 6 | COCO_val2014_000000197420.jpg | COCO_val2014_000000452461.jpg | 7 | 29,61% | 92,84% |
| 0 / 699 | 60 | COCO_val2014_000000526004.jpg | COCO_val2014_000000507979.jpg | 61 | 4,08% | 63,34% |
| 0 / 463 | 52 | COCO_val2014_000000538661.jpg | COCO_val2014_000000218736.jpg | 53 | 3,72% | 61,84% |
| 3 / 419 | 55 | COCO_val2014_000000467908.jpg | COCO_val2014_000000092602.jpg | 56 | 10,12% | 68,13% |
| 0 / 558 | 28 | COCO_val2014_000000074181.jpg | COCO_val2014_000000082465.jpg | 29 | 40,01% | 84,06% |
| 2 / 579 | 54 | COCO_val2014_000000018928.jpg | COCO_val2014_000000144373.jpg | 55 | 47,98% | 87,82% |

Mask reference gốc có cùng tên với ảnh reference, đổi đuôi thành `.png` và nằm tại `data/COCO2014/annotations/val2014/`. Ví dụ, với fold 1 episode 435, giá trị label 6 trong `COCO_val2014_000000220041.png` được chuyển thành 255, mọi giá trị còn lại thành 0. Demo tự động thực hiện chuyển đổi này khi chọn case.

Một số case nổi bật của PASCAL-Part cũng có trong menu. Vì dataset lấy mẫu ngẫu nhiên cả ảnh và đối tượng, đồng thời crop ảnh theo bounding box, demo tái hiện chính xác trình tự lấy mẫu của dataset với seed 0 khi nạp chúng. Class ID được đánh riêng trong mỗi fold.

| Fold / Episode | Nhóm | Class ID | IoU B0 | IoU G4-025 |
|---|---|---:|---:|---:|
| 1 / 446 | indoor | 2 | 1,18% | 89,62% |
| 1 / 858 | indoor | 2 | 0,00% | 81,34% |
| 0 / 1771 | animals | 4 | 3,33% | 80,88% |
| 0 / 2207 | animals | 6 | 31,61% | 91,26% |
| 2 / 1077 | person | 2 | 9,76% | 77,18% |

Để xuất ba input ra file ảnh và dùng lại độc lập với dataset:

```bash
python demo.py --data-root data --export-case coco:1:435
python demo.py --data-root data --export-case coco:2:48
python demo.py --data-root data --export-case pascal-part:1:446
```

Các thư mục `output/demo_cases/<dataset>-<fold>-<episode>/` chứa `target.png`, `reference.png`, `ref_mask.png`.

Hiện workspace chỉ có log và checkpoint, thiếu thư mục COCO2014 và Pascal-Part. Do đó, ảnh và mask của các case benchmark chưa được xuất ra file tại workspace. Tên ảnh COCO đã được đối chiếu theo trình tự class ID, còn việc xác nhận mask pixel và chạy lại inference cần bộ dữ liệu gốc. Khi có target annotation, trình nạp case kiểm tra số pixel ground truth sau resize với log benchmark. Các giá trị IoU trong bảng được lấy từ log, vì chênh lệch phần cứng có thể ảnh hưởng đến lần chạy lại.

Nguồn: [manifest case](../assets/demo_cases.json), [COCO full logs](../output/global_local_insid_full/coco-full-512-crf-off/), [PASCAL-Part full logs](../output/global_local_insid_full/pascal-part-full-512-crf-off/), [phân tích chi tiết thực nghiệm](GL_INSID3_Full_Results_Report.md).
