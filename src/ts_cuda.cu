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
 *
 * Cuối file là hướng B (ts_cuda_dtw_warp_matrix): một warp mỗi cặp, không dùng scratch ở global memory.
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

/*
 * Hướng B: một warp (32 lane) xử lý trọn một cặp, DTW chạy theo đường chéo.
 *
 * Các cột chia thành dải 32 cột; lane l giữ cột j = 32 * s + l + 1 của dải s. Ở bước t lane l tính
 * ô (i = t - l + 1, j): các ô cùng đường chéo độc lập nhau. Với ô (i, j):
 *   up   = D(i-1, j)    giá trị cũ của chính lane (thanh ghi cur)
 *   left = D(i, j-1)    lane l-1 vừa tính ở bước trước, lấy bằng __shfl_up_sync
 *   diag = D(i-1, j-1)  chính là left của bước trước (thanh ghi leftprev)
 * Lane 0 lấy left từ hàng biên bnd[i] = D(i, 32 * s) do lane 31 của dải trước ghi; hàng biên nằm
 * trong shared memory (length + 1 float mỗi warp) nên không còn bộ nhớ làm việc ở global memory.
 *
 * D(i, j) = INF nếu |i - j| > window; ngoài ra là cost + min(diag, up, left), cùng phép tính với
 * ts_dtw_core nên kết quả giống CPU từng bit (min của ba số không phụ thuộc thứ tự).
 * Chưa tận dụng cửa sổ hẹp: mọi dải vẫn được duyệt, các ô ngoài dải chỉ bị gán INF.
 *
 * X_train giữ nguyên [chuỗi][thời gian]: trong một dải, các lane kề nhau đọc các phần tử kề nhau.
 */
__global__ void ts_dtw_warp_kernel(
    int window, const float *X_train, int n_train, const float *X_test, int n_test, int length,
    float *dist
) {
    extern __shared__ float smem[];
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    float *bnd = smem + (size_t)warp_in_block * (length + 1);
    const int w = (window < 0 || window > length - 1) ? length - 1 : window;
    const long long total = (long long)n_test * n_train;
    const long long nwarps = (long long)gridDim.x * warps_per_block;
    const int strips = (length + 31) / 32;

    for (long long p = (long long)blockIdx.x * warps_per_block + warp_in_block; p < total; p += nwarps) {
        const int t = (int)(p / n_train);
        const int idx = (int)(p % n_train);
        const float *q = X_test + (size_t)t * length;
        const float *x = X_train + (size_t)idx * length;
        float res = 0.0f;

        for (int k = lane; k <= length; k += 32) bnd[k] = INFINITY;
        if (lane == 0) bnd[0] = 0.0f;
        __syncwarp();

        for (int s = 0; s < strips; ++s) {
            const int j = 32 * s + lane + 1;
            const float bj = j <= length ? x[j - 1] : 0.0f;
            float cur = INFINITY;                       /* D(i-1, j), bắt đầu ở hàng 0 */
            float leftprev = lane == 0 ? bnd[0] : INFINITY;   /* D(i-1, j-1), bắt đầu ở hàng 0 */

            for (int step = 0; step < length + 31; ++step) {
                const int i = step - lane + 1;
                const bool act = i >= 1 && i <= length && j <= length;
                float left = __shfl_up_sync(FULL, cur, 1);
                if (lane == 0) left = step < length ? bnd[step + 1] : INFINITY;
                if (act) {
                    const float diff = q[i - 1] - bj;
                    const float cost = diff * diff;
                    float best = leftprev;
                    if (cur < best) best = cur;
                    if (left < best) best = left;
                    float val = cost + best;
                    const int off = i > j ? i - j : j - i;
                    if (off > w) val = INFINITY;
                    leftprev = left;
                    cur = val;
                    if (lane == 31) bnd[i] = val;
                    if (i == length && j == length) res = val;
                }
                __syncwarp();
            }
            if (lane == 0) bnd[0] = INFINITY;
            __syncwarp();
        }
        const float out = __shfl_sync(FULL, res, (length - 1) & 31);
        if (lane == 0) dist[p] = out;
    }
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

/* Hướng B: DTW, một warp mỗi cặp. Cùng đầu vào, đầu ra như ts_cuda_distance_matrix (metric DTW). */
extern "C" int ts_cuda_dtw_warp_matrix(
    int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    int threads_per_block, float *dist, TsCudaTiming *timing
) {
    int rc = 0;
    float *d_train = NULL, *d_test = NULL, *d_dist = NULL;
    cudaEvent_t ev[4] = {NULL, NULL, NULL, NULL};
    int device_count = 0, device = 0, active_blocks = 0;
    cudaDeviceProp prop;
    int tpb = threads_per_block;
    long long total, needed_blocks, blocks;
    size_t train_bytes, test_bytes, dist_bytes, smem_bytes;
    float ms_h2d = 0.0f, ms_kernel = 0.0f, ms_d2h = 0.0f;

    if (n_train <= 0 || n_test <= 0 || length <= 0) return 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) return 2;
    if (tpb < 32) tpb = 32;
    if (tpb > 1024) tpb = 1024;
    tpb &= ~31;

    TS_CHECK(cudaGetDevice(&device));
    TS_CHECK(cudaGetDeviceProperties(&prop, device));

    /* Mỗi warp cần (length + 1) float shared memory; giảm số warp mỗi block cho vừa 48 KB */
    while (tpb > 32 && (size_t)(tpb / 32) * (length + 1) * sizeof(float) > 48 * 1024) tpb /= 2;
    smem_bytes = (size_t)(tpb / 32) * (length + 1) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        fprintf(stderr, "Chuỗi dài %d vượt giới hạn shared memory của hướng B\n", length);
        return 1;
    }

    total = (long long)n_test * n_train;
    needed_blocks = (total + tpb / 32 - 1) / (tpb / 32);
    TS_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, ts_dtw_warp_kernel, tpb, smem_bytes));
    if (active_blocks < 1) active_blocks = 1;
    blocks = needed_blocks;
    if (blocks > (long long)prop.multiProcessorCount * active_blocks * TS_OVERSUBSCRIBE)
        blocks = (long long)prop.multiProcessorCount * active_blocks * TS_OVERSUBSCRIBE;
    if (blocks < 1) blocks = 1;

    train_bytes = (size_t)n_train * length * sizeof(float);
    test_bytes = (size_t)n_test * length * sizeof(float);
    dist_bytes = (size_t)total * sizeof(float);

    TS_CHECK(cudaMalloc((void **)&d_train, train_bytes));
    TS_CHECK(cudaMalloc((void **)&d_test, test_bytes));
    TS_CHECK(cudaMalloc((void **)&d_dist, dist_bytes));
    for (int e = 0; e < 4; ++e) TS_CHECK(cudaEventCreate(&ev[e]));

    TS_CHECK(cudaEventRecord(ev[0]));
    TS_CHECK(cudaMemcpy(d_train, X_train, train_bytes, cudaMemcpyHostToDevice));
    TS_CHECK(cudaMemcpy(d_test, X_test, test_bytes, cudaMemcpyHostToDevice));
    TS_CHECK(cudaEventRecord(ev[1]));

    ts_dtw_warp_kernel<<<(unsigned int)blocks, (unsigned int)tpb, smem_bytes>>>(
        window, d_train, n_train, d_test, n_test, length, d_dist);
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
    cudaFree(d_train);
    cudaFree(d_test);
    cudaFree(d_dist);
    return rc;
}
