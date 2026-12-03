# KudaNN

Cài đặt KNN song song trên GPU bằng C/CUDA và tái hiện các thí nghiệm của paper
[Paralleled K-Nearest Neighbors Algorithm](https://drive.google.com/file/d/1DXbbC6TdyEI8BLdAaBT3mnW2IhQctxa0/view?usp=sharing).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `include/kudann.h`, `src/classifier.c` | API bộ phân loại: `kudann_init`, `kudann_fit`, `kudann_predict`, `kudann_score` |
| `src/knn_cpu.c` | KNN tuần tự trên CPU |
| `src/knn_cuda.cu` | KNN trên GPU, mỗi thread xử lý một điểm test |
| `src/knn_cuda_stub.c` | Bản thay thế khi build không có CUDA |
| `include/experiment.h`, `src/experiment.c`, `src/iris_data.c` | Dữ liệu Iris, dữ liệu tổng hợp, chia train/test có seed |
| `tests/test_known.c` | Kiểm thử với đáp án biết trước |
| `experiments/eval_iris.c` | Hình 3: accuracy trên Iris, so dự đoán CPU và CUDA từng mẫu |
| `experiments/bench.c` | Hình 4–6: thời gian theo số mẫu và theo threads/block |
| `main.c` | Ví dụ ngắn dùng API |

CPU và CUDA dùng chung một quy tắc nên luôn cho cùng kết quả: so sánh bằng bình phương khoảng cách,
hai điểm cách đều thì điểm có chỉ số nhỏ hơn đứng trước, bỏ phiếu hòa thì nhãn của láng giềng gần hơn thắng.
Khi biên dịch, FMA được tắt ở cả hai bên để khoảng cách tính ra giống hệt nhau.

## Chạy trên Colab / Kaggle

Chọn runtime có GPU, rồi:

```bash
!git clone https://github.com/Dr-Vphuc/KudaNN.git
%cd KudaNN
!make
!make paper          # = make test + make iris + make bench-run
```

Kết quả CSV nằm trong `results/`:

| File | Nội dung |
|---|---|
| `environment.csv` | GPU, compute capability, trình biên dịch |
| `iris_summary.csv`, `iris_predictions.csv` | Hình 3 |
| `benchmark_sizes.csv` | Hình 4–5: thời gian CPU/CUDA và speedup theo số mẫu (728 → 11648) |
| `benchmark_threads.csv` | Hình 6: thời gian CUDA theo threads/block (16 → 256), 7111 mẫu |
| `paper_comparison.csv` | Đối chiếu xu hướng với paper |

Tuỳ chọn: `make bench-run REPEATS=5`, `make paper OUT=ket_qua`, `make NVCC_ARCH=-arch=sm_89`.

## Máy không có GPU

```bash
make CPU_ONLY=1
make CPU_ONLY=1 test
```

Chế độ CUDA khi đó chạy bằng CPU: dùng để kiểm thử logic, không dùng để đo tốc độ.
`bench` sẽ chỉ đo CPU và bỏ qua bảng threads/block.

## Khác biệt so với paper

- Dữ liệu benchmark là dữ liệu tổng hợp (10 đặc trưng, 6 đặc trưng có ích, 3 lớp, seed 42), không phải dữ liệu gốc của paper.
- Cách chia train/test của Iris (80/20, seed 42) không trùng với sklearn nên accuracy có thể khác một chút.
- Thời gian đo gồm cả `fit` và chép dữ liệu lên GPU, lấy trung vị. Trước khi đo GPU có chạy nháp ít nhất 0,5 giây để GPU lên đủ xung nhịp.
