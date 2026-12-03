#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

extern "C" {
#include "kudann.h"
}

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",               \
                __FILE__, __LINE__, cudaGetErrorString(err));      \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

/* Mỗi thread xử lý một điểm test. */
__global__ void knn_cuda_kernel(
    const float * __restrict__ X_train,
    const int * __restrict__ y_train,
    int n_train,
    const float * __restrict__ X_test,
    int n_test,
    int n_features,
    int k,
    int * __restrict__ predictions,
    float * __restrict__ dist_buffer,
    int * __restrict__ index_buffer
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) return;

    float *d_row = dist_buffer + (size_t)idx * n_train;
    int *i_row = index_buffer + (size_t)idx * n_train;
    const float *q_row = X_test + (size_t)idx * n_features;

    /* 1. Bình phương khoảng cách Euclid tới toàn bộ tập train */
    for (int i = 0; i < n_train; ++i) {
        const float *tr_row = X_train + (size_t)i * n_features;
        float dist = 0.0f;
        for (int f = 0; f < n_features; ++f) {
            float diff = tr_row[f] - q_row[f];
            dist += diff * diff;
        }
        d_row[i] = dist;
        i_row[i] = i;
    }

    /* 2. Selection sort lấy K phần tử nhỏ nhất, khoảng cách bằng nhau thì chỉ số nhỏ đứng trước */
    for (int i = 0; i < k; ++i) {
        int min_pos = i;
        for (int j = i + 1; j < n_train; ++j) {
            if (d_row[j] < d_row[min_pos] ||
                (d_row[j] == d_row[min_pos] && i_row[j] < i_row[min_pos])) {
                min_pos = j;
            }
        }
        if (min_pos != i) {
            float tmp_d = d_row[i];
            d_row[i] = d_row[min_pos];
            d_row[min_pos] = tmp_d;

            int tmp_i = i_row[i];
            i_row[i] = i_row[min_pos];
            i_row[min_pos] = tmp_i;
        }
    }

    /* 3. Bỏ phiếu đa số, cùng quy tắc với bản CPU */
    int best_label = y_train[i_row[0]];
    int best_count = 0;
    for (int i = 0; i < k; ++i) {
        int cur = y_train[i_row[i]];
        int cnt = 0;
        for (int j = 0; j < k; ++j) {
            if (y_train[i_row[j]] == cur) cnt++;
        }
        if (cnt > best_count) {
            best_count = cnt;
            best_label = cur;
        }
    }

    predictions[idx] = best_label;
}

extern "C" int kudann_cuda_available(void) {
    int device_count = 0;
    return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

extern "C" int kudann_cuda_device_info(char *name, size_t name_len, int *cc_major, int *cc_minor) {
    if (!kudann_cuda_available()) {
        if (name && name_len > 0) snprintf(name, name_len, "none");
        if (cc_major) *cc_major = 0;
        if (cc_minor) *cc_minor = 0;
        return 0;
    }
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (name && name_len > 0) snprintf(name, name_len, "%s", prop.name);
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return 1;
}

extern "C" void knn_cuda_predict(
    const float *X_train, const int *y_train, int n_train,
    const float *X_test, int n_test, int n_features,
    int k, int threads_per_block, int *preds
) {
    if (n_train <= 0 || n_test <= 0) return;
    if (k > n_train) k = n_train;
    if (k < 1) k = 1;

    if (!kudann_cuda_available()) {
        static int warned = 0;
        if (!warned) {
            fprintf(stderr, "Không tìm thấy GPU hỗ trợ CUDA, chuyển sang chạy CPU.\n");
            warned = 1;
        }
        knn_cpu_predict(X_train, y_train, n_train, X_test, n_test, n_features, k, preds);
        return;
    }

    float *d_X_train = NULL, *d_X_test = NULL, *d_dist_buf = NULL;
    int *d_y_train = NULL, *d_preds = NULL, *d_index_buf = NULL;

    size_t train_x_bytes = (size_t)n_train * n_features * sizeof(float);
    size_t train_y_bytes = (size_t)n_train * sizeof(int);
    size_t test_x_bytes  = (size_t)n_test * n_features * sizeof(float);
    size_t preds_bytes   = (size_t)n_test * sizeof(int);
    size_t buf_dist_bytes  = (size_t)n_test * n_train * sizeof(float);
    size_t buf_index_bytes = (size_t)n_test * n_train * sizeof(int);

    CUDA_CHECK(cudaMalloc((void **)&d_X_train, train_x_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_y_train, train_y_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_X_test, test_x_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_preds, preds_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_dist_buf, buf_dist_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_index_buf, buf_index_bytes));

    CUDA_CHECK(cudaMemcpy(d_X_train, X_train, train_x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_train, y_train, train_y_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X_test, X_test, test_x_bytes, cudaMemcpyHostToDevice));

    int blocks = (n_test + threads_per_block - 1) / threads_per_block;
    knn_cuda_kernel<<<blocks, threads_per_block>>>(
        d_X_train, d_y_train, n_train,
        d_X_test, n_test, n_features,
        k, d_preds, d_dist_buf, d_index_buf
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(preds, d_preds, preds_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_X_train);
    cudaFree(d_y_train);
    cudaFree(d_X_test);
    cudaFree(d_preds);
    cudaFree(d_dist_buf);
    cudaFree(d_index_buf);
}
