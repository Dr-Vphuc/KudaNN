/*
 * Bản thay thế cho src/knn_cuda.cu khi build không có CUDA (make CPU_ONLY=1).
 * Chế độ CUDA sẽ chạy bằng CPU, dùng để kiểm thử trên máy không có nvcc.
 */
#include <stdio.h>
#include "kudann.h"

int kudann_cuda_available(void) {
    return 0;
}

int kudann_cuda_device_info(char *name, size_t name_len, int *cc_major, int *cc_minor) {
    if (name && name_len > 0) snprintf(name, name_len, "none");
    if (cc_major) *cc_major = 0;
    if (cc_minor) *cc_minor = 0;
    return 0;
}

void knn_cuda_predict(
    const float *X_train, const int *y_train, int n_train,
    const float *X_test, int n_test, int n_features,
    int k, int threads_per_block, int *preds
) {
    (void)threads_per_block;
    knn_cpu_predict(X_train, y_train, n_train, X_test, n_test, n_features, k, preds);
}
