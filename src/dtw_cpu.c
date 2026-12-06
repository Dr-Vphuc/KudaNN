#include <math.h>
#include <stdlib.h>
#include "kudann.h"
#include "kudann_ts.h"

float ts_ed_distance(const float *a, const float *b, int length) {
    float sum = 0.0f;
    for (int t = 0; t < length; ++t) {
        float diff = a[t] - b[t];
        sum += diff * diff;
    }
    return sum;
}

size_t ts_dtw_work_size(int length) {
    return 2 * ((size_t)length + 1);
}

/*
 * DTW bằng quy hoạch động hai hàng. Ô (i, j) với 1 <= i, j <= L chỉ được tính khi |i - j| <= w;
 * các ô ngoài dải có giá trị vô cùng. prev/curr được dịch một chỉ số để cột 0 làm biên.
 */
float ts_dtw_distance(const float *a, const float *b, int length, int window, float *work) {
    int w = (window < 0 || window > length - 1) ? length - 1 : window;
    float *prev = work;
    float *curr = work + (length + 1);

    prev[0] = 0.0f;
    for (int j = 1; j <= length; ++j) prev[j] = INFINITY;

    for (int i = 1; i <= length; ++i) {
        int lo = i - w > 1 ? i - w : 1;
        int hi = i + w < length ? i + w : length;
        float ai = a[i - 1];

        curr[lo - 1] = INFINITY;
        for (int j = lo; j <= hi; ++j) {
            float diff = ai - b[j - 1];
            float cost = diff * diff;
            float best = prev[j - 1];
            if (prev[j] < best) best = prev[j];
            if (curr[j - 1] < best) best = curr[j - 1];
            curr[j] = cost + best;
        }
        if (hi < length) curr[hi + 1] = INFINITY;

        float *tmp = prev;
        prev = curr;
        curr = tmp;
    }
    return prev[length];
}

/*
 * Mỗi cặp (test, train) được tính độc lập bằng cùng một phép toán, nên chia việc cho nhiều
 * luồng không làm đổi kết quả. Biên dịch với -fopenmp để bật; không có thì chạy một luồng.
 * Trả về 0 nếu thành công, khác 0 nếu không đủ bộ nhớ.
 */
int ts_distance_matrix_cpu(
    TsMetric metric, int window,
    const float *X_train, int n_train,
    const float *X_test, int n_test, int length,
    float *dist
) {
    long long total = (long long)n_test * n_train;
    /* DTW nặng nên chia từng đoạn nhỏ cho cân tải; ED nhẹ nên chia đoạn lớn để bớt chi phí điều phối */
    long long chunk = metric == TS_METRIC_DTW ? 4 : 4096;
    int failed = 0;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        float *work = NULL;
        if (metric == TS_METRIC_DTW) {
            work = (float *)malloc(ts_dtw_work_size(length) * sizeof(float));
            if (!work) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                failed = 1;
            }
        }

        /* Mọi luồng phải cùng đi qua vòng omp for; luồng thiếu bộ nhớ chỉ bỏ qua phần thân. */
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, chunk)
#endif
        for (long long p = 0; p < total; ++p) {
            if (metric == TS_METRIC_DTW && !work) continue;
            int t = (int)(p / n_train);
            int i = (int)(p % n_train);
            const float *q = X_test + (size_t)t * length;
            const float *x = X_train + (size_t)i * length;
            dist[p] = metric == TS_METRIC_DTW
                          ? ts_dtw_distance(q, x, length, window, work)
                          : ts_ed_distance(q, x, length);
        }
        free(work);
    }
    return failed;
}

void ts_classify_from_matrix(
    const float *dist, int n_test, int n_train,
    const int *y_train, int k, int *preds
) {
    if (n_train <= 0 || n_test <= 0) return;
    if (k > n_train) k = n_train;
    if (k < 1) k = 1;

    float *best_d = (float *)malloc((size_t)k * sizeof(float));
    int *best_i = (int *)malloc((size_t)k * sizeof(int));
    if (!best_d || !best_i) {
        free(best_d);
        free(best_i);
        return;
    }

    for (int t = 0; t < n_test; ++t) {
        const float *row = dist + (size_t)t * n_train;
        int count = 0;

        /* Danh sách k phần tử nhỏ nhất, luôn sắp theo (khoảng cách, chỉ số).
         * Duyệt theo chỉ số tăng dần nên phần tử mới chỉ chen vào khi nhỏ hơn hẳn. */
        for (int i = 0; i < n_train; ++i) {
            float d = row[i];
            if (count == k && !(d < best_d[k - 1])) continue;
            int pos = count < k ? count : k - 1;
            while (pos > 0 && d < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_i[pos] = best_i[pos - 1];
                --pos;
            }
            best_d[pos] = d;
            best_i[pos] = i;
            if (count < k) ++count;
        }

        int best_label = y_train[best_i[0]];
        int best_count = 0;
        for (int a = 0; a < k; ++a) {
            int cur = y_train[best_i[a]];
            int cnt = 0;
            for (int b = 0; b < k; ++b) {
                if (y_train[best_i[b]] == cur) cnt++;
            }
            if (cnt > best_count) {
                best_count = cnt;
                best_label = cur;
            }
        }
        preds[t] = best_label;
    }

    free(best_d);
    free(best_i);
}

int ts_knn_cpu_predict(
    TsMetric metric, int window,
    const float *X_train, const int *y_train, int n_train,
    const float *X_test, int n_test, int length,
    int k, int *preds
) {
    if (n_train <= 0 || n_test <= 0) return 0;

    float *dist = (float *)malloc((size_t)n_test * n_train * sizeof(float));
    if (!dist) return 1;

    int rc = ts_distance_matrix_cpu(metric, window, X_train, n_train, X_test, n_test, length, dist);
    if (rc == 0) ts_classify_from_matrix(dist, n_test, n_train, y_train, k, preds);
    free(dist);
    return rc;
}
