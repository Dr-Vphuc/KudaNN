#ifndef KUDANN_EXPERIMENT_H
#define KUDANN_EXPERIMENT_H

/* Tiện ích cho kiểm thử và benchmark: dữ liệu, chia train/test, thống kê, ghi file. */

#include <stdint.h>

#define IRIS_N_SAMPLES  150
#define IRIS_N_FEATURES 4
#define IRIS_N_CLASSES  3

extern const float IRIS_X[IRIS_N_SAMPLES * IRIS_N_FEATURES];
extern const int IRIS_Y[IRIS_N_SAMPLES];

/* Bộ sinh số giả ngẫu nhiên splitmix64: cùng seed thì cùng dãy số trên mọi máy. */
typedef struct {
    uint64_t state;
} KudaRng;

void rng_seed(KudaRng *rng, uint64_t seed);
uint64_t rng_next(KudaRng *rng);
double rng_uniform(KudaRng *rng);          /* [0, 1) */
double rng_normal(KudaRng *rng);           /* Phân phối chuẩn N(0, 1) */
int rng_below(KudaRng *rng, int bound);    /* Số nguyên trong [0, bound) */

/*
 * Dữ liệu tổng hợp kiểu make_classification: mỗi lớp là một cụm Gauss quanh một đỉnh
 * khác nhau của siêu lập phương [-1, 1]^n_informative; các đặc trưng còn lại là nhiễu N(0, 1).
 * X: n_samples * n_features, y: n_samples. Trả về 0 nếu thành công.
 */
int make_synthetic(int n_samples, int n_features, int n_informative, int n_classes,
                   uint64_t seed, float *X, int *y);

typedef struct {
    int n_features;
    int n_train;
    int n_test;
    float *X_train;
    int *y_train;
    int *train_ids;   /* Chỉ số của mẫu trong tập gốc */
    float *X_test;
    int *y_test;
    int *test_ids;
} DataSplit;

/* Xáo trộn rồi chia; số mẫu test = ceil(test_ratio * n), giống sklearn. Trả về 0 nếu thành công. */
int train_test_split(const float *X, const int *y, int n, int n_features,
                     double test_ratio, uint64_t seed, DataSplit *out);
void split_free(DataSplit *split);

/* Trung vị; mảng values bị sắp xếp lại. */
double median(double *values, int n);

/* Tạo thư mục nếu chưa có. Trả về 0 nếu thành công. */
int ensure_dir(const char *path);

#endif
