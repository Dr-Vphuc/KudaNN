#ifndef KUDANN_TS_CORE_H
#define KUDANN_TS_CORE_H

/*
 * Lõi tính khoảng cách chuỗi thời gian, viết một lần cho cả CPU và GPU.
 * File .c biên dịch bằng gcc, file .cu bằng nvcc: cùng một đoạn code nên cùng một dãy phép toán
 * float, và kết quả CPU và CUDA giống nhau từng bit (với -ffp-contract=off / -fmad=false).
 *
 * Các hàm nhận bước nhảy (stride) để dùng được với bố cục xen kẽ trên GPU:
 *   b[j * sb]       phần tử thứ j của chuỗi train (sb = 1 trên CPU, n_train khi train đã chuyển vị)
 *   work[j * sw]    bộ nhớ làm việc của DTW (sw = 1 trên CPU, số thread khi xen kẽ trên GPU)
 */

#include <math.h>
#include <stddef.h>

#ifdef __CUDACC__
#define TS_HD __host__ __device__
#else
#define TS_HD
#endif

TS_HD static inline float ts_ed_core(const float *a, const float *b, size_t sb, int length) {
    float sum = 0.0f;
    for (int t = 0; t < length; ++t) {
        float diff = a[t] - b[(size_t)t * sb];
        sum += diff * diff;
    }
    return sum;
}

/*
 * DTW quy hoạch động hai hàng. Ô (i, j), 1 <= i, j <= L, chỉ được tính khi |i - j| <= w;
 * ô ngoài dải là vô cùng. prev/curr dịch một chỉ số để cột 0 làm biên.
 * diag và left giữ trong thanh ghi nên mỗi ô chỉ đọc một và ghi một phần tử bộ nhớ.
 * work cần 2 * (length + 1) phần tử (mỗi phần tử cách nhau sw).
 */
TS_HD static inline float ts_dtw_core(
    const float *a, const float *b, size_t sb, int length, int window,
    float *work, size_t sw
) {
    int w = (window < 0 || window > length - 1) ? length - 1 : window;
    float *prev = work;
    float *curr = work + (size_t)(length + 1) * sw;

    prev[0] = 0.0f;
    for (int j = 1; j <= length; ++j) prev[(size_t)j * sw] = INFINITY;

    for (int i = 1; i <= length; ++i) {
        int lo = i - w > 1 ? i - w : 1;
        int hi = i + w < length ? i + w : length;
        float ai = a[i - 1];

        curr[(size_t)(lo - 1) * sw] = INFINITY;
        float diag = prev[(size_t)(lo - 1) * sw];
        float left = INFINITY;
        for (int j = lo; j <= hi; ++j) {
            float up = prev[(size_t)j * sw];
            float diff = ai - b[(size_t)(j - 1) * sb];
            float cost = diff * diff;
            float best = diag;
            if (up < best) best = up;
            if (left < best) best = left;
            float cur = cost + best;
            curr[(size_t)j * sw] = cur;
            left = cur;
            diag = up;
        }
        if (hi < length) curr[(size_t)(hi + 1) * sw] = INFINITY;

        float *tmp = prev;
        prev = curr;
        curr = tmp;
    }
    return prev[(size_t)length * sw];
}

/*
 * Phần việc của một thread trong kernel "một thread mỗi cặp" (hướng A).
 * Thread tid trong nthreads thread xử lý các cặp p = tid, tid + nthreads, ... (grid-stride);
 * cặp p ứng với điểm test t = p / n_train và điểm train i = p % n_train, nên các thread kề nhau
 * cùng một điểm test và các điểm train liên tiếp (đọc X_train_T coalesced).
 *
 *   X_train_T   chuỗi train đã chuyển vị: phần tử j của chuỗi i nằm ở X_train_T[j * n_train + i]
 *   scratch     2 * (length + 1) * nthreads float, xen kẽ: phần tử j của thread tid ở
 *               scratch[j * nthreads + tid]; chỉ dùng cho DTW (ED truyền NULL được)
 *   metric      0 = ED, 1 = DTW
 */
TS_HD static inline void ts_process_pairs(
    long long tid, long long nthreads, int metric, int window,
    const float *X_train_T, int n_train, const float *X_test, int n_test, int length,
    float *scratch, float *dist
) {
    long long total = (long long)n_test * n_train;
    for (long long p = tid; p < total; p += nthreads) {
        int t = (int)(p / n_train);
        int i = (int)(p % n_train);
        const float *q = X_test + (size_t)t * length;
        const float *x = X_train_T + i;
        dist[p] = metric == 1
                      ? ts_dtw_core(q, x, (size_t)n_train, length, window, scratch + tid, (size_t)nthreads)
                      : ts_ed_core(q, x, (size_t)n_train, length);
    }
}

#endif
