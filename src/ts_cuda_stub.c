/*
 * Bản thay thế cho src/ts_cuda.cu khi build không có CUDA (make CPU_ONLY=1).
 * Báo "không có GPU" để chương trình gọi bỏ qua phần GPU.
 */
#include "kudann_ts.h"

int ts_cuda_distance_matrix(
    TsMetric metric, int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
) {
    (void)metric; (void)window; (void)X_train; (void)n_train; (void)X_test;
    (void)n_test; (void)length; (void)threads_per_block; (void)dist; (void)timing;
    return 2;
}

int ts_cuda_dtw_warp_matrix(
    int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
) {
    (void)window; (void)X_train; (void)n_train; (void)X_test; (void)n_test; (void)length;
    (void)threads_per_block; (void)dist; (void)timing;
    return 2;
}
