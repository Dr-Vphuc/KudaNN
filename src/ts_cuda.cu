/*
 * Khoảng cách chuỗi thời gian trên GPU, hướng A: một thread xử lý trọn một cặp (test, train).
 *
 *  - Lõi ED/DTW là include/ts_core.h, cùng code với bản CPU nên kết quả giống từng bit.
 *  - X_train được chuyển vị thành [thời gian][chuỗi]: các thread kề nhau (cùng điểm test, điểm
 *    train liên tiếp) đọc địa chỉ liên tiếp nên coalesced. Điểm test được cả warp dùng chung.
 *  - Bộ nhớ làm việc của DTW (2 hàng) nằm ở global memory, xếp xen kẽ theo thread
 *    (phần tử j của thread tid ở scratch[j * nthreads + tid]) để cũng coalesced.
 *  - Lưới là vòng lặp grid-stride với số thread bị chặn trên: cấp scratch cho từng cặp sẽ tốn
 *    hàng GB (Yoga có 900 nghìn cặp, mỗi cặp 3,4 KB), còn số thread chạy đồng thời thì có hạn.
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

extern "C" {
#include "kudann_ts.h"
}
#include "ts_core.h"

/* Giới hạn bộ nhớ làm việc của DTW trên GPU */
#define TS_SCRATCH_BUDGET_BYTES ((size_t)512 << 20)
/* Số block tối đa tính theo bội của số block chạy đồng thời */
#define TS_OVERSUBSCRIBE 2

__global__ void ts_pairs_kernel(
    int metric, int window,
    const float *X_train_T, int n_train, const float *X_test, int n_test, int length,
    float *scratch, float *dist
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nthreads = (long long)gridDim.x * blockDim.x;
    ts_process_pairs(tid, nthreads, metric, window, X_train_T, n_train, X_test, n_test, length,
                     scratch, dist);
}

#define TS_CHECK(call) do {                                                  \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
        fprintf(stderr, "Lỗi CUDA tại %s:%d: %s\n", __FILE__, __LINE__,      \
                cudaGetErrorString(err_));                                   \
        rc = 1;                                                              \
        goto cleanup;                                                        \
    }                                                                        \
} while (0)

extern "C" int ts_cuda_distance_matrix(
    TsMetric metric, int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
) {
    int rc = 0;
    float *h_train_T = NULL;
    float *d_train_T = NULL, *d_test = NULL, *d_dist = NULL, *d_scratch = NULL;
    cudaEvent_t ev[4] = {NULL, NULL, NULL, NULL};

    int device_count = 0, device = 0;
    cudaDeviceProp prop;
    int tpb = threads_per_block;
    long long total, needed_blocks, resident_blocks, blocks, mem_blocks;
    size_t train_bytes, test_bytes, dist_bytes, scratch_bytes = 0, bytes_per_thread;
    float ms_h2d = 0.0f, ms_kernel = 0.0f, ms_d2h = 0.0f;

    if (n_train <= 0 || n_test <= 0 || length <= 0) return 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) return 2;
    if (tpb < 1) tpb = 256;
    if (tpb > 1024) tpb = 1024;

    TS_CHECK(cudaGetDevice(&device));
    TS_CHECK(cudaGetDeviceProperties(&prop, device));

    /* Kích thước lưới: đủ để phủ mọi cặp, nhưng không quá số block chạy đồng thời (nhân 2)
     * và không để scratch của DTW vượt ngân sách bộ nhớ. */
    total = (long long)n_test * n_train;
    needed_blocks = (total + tpb - 1) / tpb;
    resident_blocks = (long long)prop.multiProcessorCount *
                      (prop.maxThreadsPerMultiProcessor / tpb > 0 ? prop.maxThreadsPerMultiProcessor / tpb : 1);
    blocks = needed_blocks;
    if (blocks > resident_blocks * TS_OVERSUBSCRIBE) blocks = resident_blocks * TS_OVERSUBSCRIBE;
    bytes_per_thread = 2 * ((size_t)length + 1) * sizeof(float);
    if (metric == TS_METRIC_DTW) {
        mem_blocks = (long long)(TS_SCRATCH_BUDGET_BYTES / ((size_t)tpb * bytes_per_thread));
        if (mem_blocks < 1) mem_blocks = 1;
        if (blocks > mem_blocks) blocks = mem_blocks;
        scratch_bytes = (size_t)blocks * tpb * bytes_per_thread;
    }
    if (blocks < 1) blocks = 1;

    train_bytes = (size_t)n_train * length * sizeof(float);
    test_bytes = (size_t)n_test * length * sizeof(float);
    dist_bytes = (size_t)total * sizeof(float);

    /* Chuyển vị X_train: [chuỗi][thời gian] -> [thời gian][chuỗi] */
    h_train_T = (float *)malloc(train_bytes);
    if (!h_train_T) {
        fprintf(stderr, "Không đủ bộ nhớ CPU để chuyển vị tập train\n");
        return 1;
    }
    for (int i = 0; i < n_train; ++i) {
        for (int t = 0; t < length; ++t) {
            h_train_T[(size_t)t * n_train + i] = X_train[(size_t)i * length + t];
        }
    }

    TS_CHECK(cudaMalloc((void **)&d_train_T, train_bytes));
    TS_CHECK(cudaMalloc((void **)&d_test, test_bytes));
    TS_CHECK(cudaMalloc((void **)&d_dist, dist_bytes));
    if (scratch_bytes > 0) TS_CHECK(cudaMalloc((void **)&d_scratch, scratch_bytes));
    for (int e = 0; e < 4; ++e) TS_CHECK(cudaEventCreate(&ev[e]));

    TS_CHECK(cudaEventRecord(ev[0]));
    TS_CHECK(cudaMemcpy(d_train_T, h_train_T, train_bytes, cudaMemcpyHostToDevice));
    TS_CHECK(cudaMemcpy(d_test, X_test, test_bytes, cudaMemcpyHostToDevice));
    TS_CHECK(cudaEventRecord(ev[1]));

    ts_pairs_kernel<<<(unsigned int)blocks, (unsigned int)tpb>>>(
        (int)metric, window, d_train_T, n_train, d_test, n_test, length, d_scratch, d_dist);
    TS_CHECK(cudaGetLastError());
    TS_CHECK(cudaEventRecord(ev[2]));

    TS_CHECK(cudaMemcpy(dist, d_dist, dist_bytes, cudaMemcpyDeviceToHost));
    TS_CHECK(cudaEventRecord(ev[3]));
    TS_CHECK(cudaEventSynchronize(ev[3]));

    TS_CHECK(cudaEventElapsedTime(&ms_h2d, ev[0], ev[1]));
    TS_CHECK(cudaEventElapsedTime(&ms_kernel, ev[1], ev[2]));
    TS_CHECK(cudaEventElapsedTime(&ms_d2h, ev[2], ev[3]));
    if (timing) {
        timing->h2d_s = ms_h2d / 1000.0;
        timing->kernel_s = ms_kernel / 1000.0;
        timing->d2h_s = ms_d2h / 1000.0;
        timing->blocks = (int)blocks;
        timing->threads_per_block = tpb;
    }

cleanup:
    for (int e = 0; e < 4; ++e) {
        if (ev[e]) cudaEventDestroy(ev[e]);
    }
    cudaFree(d_train_T);
    cudaFree(d_test);
    cudaFree(d_dist);
    cudaFree(d_scratch);
    free(h_train_T);
    return rc;
}
