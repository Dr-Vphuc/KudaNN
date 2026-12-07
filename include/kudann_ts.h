#ifndef KUDANN_TS_H
#define KUDANN_TS_H

/*
 * Phần mở rộng cho chuỗi thời gian: nạp dữ liệu UCR và k-NN với các khoảng cách ED / DTW.
 * Chuỗi có cùng độ dài L, lưu phẳng theo hàng: X[i * L + t].
 *
 * Quy tắc dùng chung cho mọi bản cài đặt (CPU, về sau là CUDA), giống kudann.h:
 *   - so sánh bằng bình phương khoảng cách (không lấy căn);
 *   - khoảng cách bằng nhau thì điểm train có chỉ số nhỏ hơn đứng trước;
 *   - bỏ phiếu hòa thì chọn nhãn xuất hiện trước trong danh sách láng giềng đã sắp xếp;
 *   - k lớn hơn n_train thì dùng k = n_train.
 */

#include <stddef.h>

typedef enum {
    TS_METRIC_ED = 0,    /* Euclid bình phương */
    TS_METRIC_DTW = 1    /* DTW có cửa sổ Sakoe-Chiba, chi phí ô là (a - b)^2 */
} TsMetric;

/* Cửa sổ <0 hoặc >= L-1: DTW đầy đủ. Cửa sổ 0: tương đương ED. */
#define TS_WINDOW_FULL (-1)

/* ---- Dữ liệu ---- */

typedef struct {
    int n;
    int length;
    int n_classes;
    float *X;      /* n * length */
    int *y;        /* nhãn đã ánh xạ về 0 .. n_classes-1 */
} TsDataset;

/*
 * Nạp <dir>/<name>_TRAIN.tsv và <dir>/<name>_TEST.tsv (định dạng UCR 2018: nhãn ở cột đầu,
 * các cột còn lại là giá trị theo thời gian, ngăn cách bằng tab).
 * Nhãn của cả hai tập được ánh xạ chung về 0..C-1 theo thứ tự tăng dần của nhãn gốc.
 * Trả về 0 nếu thành công; ghi lý do lỗi ra stderr nếu thất bại.
 */
int ucr_load(const char *dir, const char *name, TsDataset *train, TsDataset *test);
void ts_dataset_free(TsDataset *ds);

/* ---- Khoảng cách ---- */

float ts_ed_distance(const float *a, const float *b, int length);

/* Bộ nhớ làm việc của DTW: 2 * (length + 1) số float. */
size_t ts_dtw_work_size(int length);
float ts_dtw_distance(const float *a, const float *b, int length, int window, float *work);

/* ---- k-NN trên CPU ---- */

/*
 * Ma trận khoảng cách n_test * n_train: dist[t * n_train + i].
 * Biên dịch với -fopenmp thì chia các cặp cho nhiều luồng (số luồng theo omp_set_num_threads
 * hoặc OMP_NUM_THREADS); kết quả không phụ thuộc số luồng. Trả về 0 nếu thành công.
 */
int ts_distance_matrix_cpu(
    TsMetric metric, int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    float *dist
);

/* ---- Ma trận khoảng cách trên GPU (hướng A: một thread mỗi cặp test-train) ---- */

typedef struct {
    double h2d_s;      /* chép dữ liệu lên GPU */
    double kernel_s;   /* kernel tính khoảng cách */
    double d2h_s;      /* chép ma trận khoảng cách về */
    int blocks;        /* kích thước lưới thực tế */
    int threads_per_block;
} TsCudaTiming;

/*
 * Cùng đầu vào và cùng kết quả (từng bit) với ts_distance_matrix_cpu.
 * timing có thể là NULL. Trả về 0 nếu thành công, 1 nếu lỗi CUDA hoặc không đủ bộ nhớ GPU,
 * 2 nếu không có GPU CUDA (hoặc build không có CUDA).
 */
int ts_cuda_distance_matrix(
    TsMetric metric, int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
);

/*
 * Hướng B (chỉ DTW): một warp xử lý một cặp, đường chéo chạy trong thanh ghi qua __shfl_up_sync,
 * hàng biên giữa các dải 32 cột nằm trong shared memory. Cùng kết quả từng bit với CPU.
 * Cùng quy ước giá trị trả về với ts_cuda_distance_matrix; threads_per_block làm tròn xuống bội của 32.
 */
int ts_cuda_dtw_warp_matrix(
    int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
);

/* Chọn k láng giềng gần nhất từ ma trận khoảng cách rồi bỏ phiếu. */
void ts_classify_from_matrix(
    const float *dist, int n_test, int n_train,
    const int *y_train, int k, int *preds
);

/* Trả về 0 nếu thành công, khác 0 nếu không đủ bộ nhớ. */
int ts_knn_cpu_predict(
    TsMetric metric, int window,
    const float *X_train, const int *y_train, int n_train,
    const float *X_test, int n_test, int length,
    int k, int *preds
);

#endif
