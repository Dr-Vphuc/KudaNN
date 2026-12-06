/*
 * Đánh giá k-NN (mặc định 1-NN) trên các bộ UCR bằng ED và DTW, chạy trên CPU.
 *
 *   eval_ucr [--data DIR] [--out DIR] [--k K] [--max-test N] [--window W] [tên bộ ...]
 *
 *   --data      thư mục chứa <tên>/<tên>_TRAIN.tsv (mặc định data/ucr/raw/UCRArchive_2018)
 *   --out       thư mục ghi ucr_cpu.csv (mặc định results/ts)
 *   --max-test  chỉ dùng N mẫu test rải đều (0 = toàn bộ), để chạy thử các bộ lớn
 *   --window    cửa sổ DTW theo số ô (mặc định -1 = DTW đầy đủ)
 *   --threads   số luồng CPU (chỉ có tác dụng khi biên dịch với -fopenmp; mặc định dùng hết)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kudann.h"
#include "kudann_ts.h"
#include "experiment.h"

#ifdef _OPENMP
#include <omp.h>
#endif

static const char *DEFAULT_SETS[] = {
    "ItalyPowerDemand", "ECG200", "GunPoint", "Yoga"
};
#define N_DEFAULT_SETS ((int)(sizeof(DEFAULT_SETS) / sizeof(DEFAULT_SETS[0])))

/* Lấy n_use mẫu test rải đều, giữ nguyên thứ tự; trả về mảng mới hoặc NULL */
static int subsample_test(const TsDataset *test, int n_use, float **X_out, int **y_out) {
    float *X = (float *)malloc((size_t)n_use * test->length * sizeof(float));
    int *y = (int *)malloc((size_t)n_use * sizeof(int));
    if (!X || !y) {
        free(X);
        free(y);
        return 1;
    }
    for (int i = 0; i < n_use; ++i) {
        int src = (int)((long long)i * test->n / n_use);
        memcpy(X + (size_t)i * test->length, test->X + (size_t)src * test->length,
               (size_t)test->length * sizeof(float));
        y[i] = test->y[src];
    }
    *X_out = X;
    *y_out = y;
    return 0;
}

int main(int argc, char **argv) {
    const char *data_dir = "data/ucr/raw/UCRArchive_2018";
    const char *out_dir = "results/ts";
    int k = 1, max_test = 0, window = TS_WINDOW_FULL, threads = 0;
    const char *names[64];
    int n_names = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-test") && i + 1 < argc) max_test = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--window") && i + 1 < argc) window = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (argv[i][0] == '-') {
            fprintf(stderr, "Tham số không hợp lệ: %s\n", argv[i]);
            return 2;
        } else if (n_names < 64) names[n_names++] = argv[i];
    }
    if (n_names == 0) {
        for (int i = 0; i < N_DEFAULT_SETS; ++i) names[n_names++] = DEFAULT_SETS[i];
    }

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    threads = omp_get_max_threads();
#else
    if (threads > 1) fprintf(stderr, "Chưa biên dịch với -fopenmp, chạy một luồng.\n");
    threads = 1;
#endif

    if (ensure_dir(out_dir) != 0) {
        fprintf(stderr, "Không tạo được thư mục %s\n", out_dir);
        return 1;
    }
    char csv_path[1024];
    snprintf(csv_path, sizeof(csv_path), "%s/ucr_cpu.csv", out_dir);
    FILE *csv = fopen(csv_path, "w");
    if (!csv) {
        fprintf(stderr, "Không mở được %s\n", csv_path);
        return 1;
    }
    fprintf(csv, "dataset,length,n_train,n_test_total,n_test_used,n_classes,metric,window,k,"
                 "threads,error,accuracy,seconds\n");

    printf("CPU: %d luồng\n", threads);
    printf("%-18s %5s %6s %7s %7s %-6s %6s %9s %9s %11s\n",
           "dataset", "L", "train", "test", "used", "metric", "window", "error", "accuracy", "seconds");

    int status = 0;
    for (int d = 0; d < n_names; ++d) {
        char dir[1024];
        snprintf(dir, sizeof(dir), "%s/%s", data_dir, names[d]);

        TsDataset train, test;
        if (ucr_load(dir, names[d], &train, &test) != 0) {
            status = 1;
            continue;
        }

        const float *X_test = test.X;
        const int *y_test = test.y;
        int n_use = test.n;
        float *X_sub = NULL;
        int *y_sub = NULL;
        if (max_test > 0 && max_test < test.n) {
            if (subsample_test(&test, max_test, &X_sub, &y_sub) != 0) {
                fprintf(stderr, "Không đủ bộ nhớ khi lấy mẫu con của %s\n", names[d]);
                status = 1;
                ts_dataset_free(&train);
                ts_dataset_free(&test);
                continue;
            }
            X_test = X_sub;
            y_test = y_sub;
            n_use = max_test;
        }

        int *preds = (int *)malloc((size_t)n_use * sizeof(int));
        if (!preds) {
            status = 1;
            free(X_sub);
            free(y_sub);
            ts_dataset_free(&train);
            ts_dataset_free(&test);
            continue;
        }

        for (int m = 0; m < 2; ++m) {
            TsMetric metric = m == 0 ? TS_METRIC_ED : TS_METRIC_DTW;
            int w = metric == TS_METRIC_ED ? -1 : window;
            double t0 = kudann_now();
            int rc = ts_knn_cpu_predict(metric, w, train.X, train.y, train.n,
                                        X_test, n_use, train.length, k, preds);
            double secs = kudann_now() - t0;
            if (rc != 0) {
                fprintf(stderr, "%s: không đủ bộ nhớ cho ma trận khoảng cách\n", names[d]);
                status = 1;
                continue;
            }
            double acc = kudann_score(y_test, preds, n_use);
            const char *metric_name = metric == TS_METRIC_ED ? "ED" : "DTW";
            char wbuf[16];
            if (metric == TS_METRIC_ED) snprintf(wbuf, sizeof(wbuf), "NA");
            else if (w < 0) snprintf(wbuf, sizeof(wbuf), "full");
            else snprintf(wbuf, sizeof(wbuf), "%d", w);

            printf("%-18s %5d %6d %7d %7d %-6s %6s %9.4f %9.4f %11.3f\n", names[d], train.length,
                   train.n, test.n, n_use, metric_name, wbuf, 1.0 - acc, acc, secs);
            fprintf(csv, "%s,%d,%d,%d,%d,%d,%s,%s,%d,%d,%.6f,%.6f,%.6f\n", names[d], train.length,
                    train.n, test.n, n_use, train.n_classes, metric_name, wbuf, k, threads,
                    1.0 - acc, acc, secs);
            fflush(stdout);
            fflush(csv);
        }

        free(preds);
        free(X_sub);
        free(y_sub);
        ts_dataset_free(&train);
        ts_dataset_free(&test);
    }

    fclose(csv);
    printf("Đã ghi %s\n", csv_path);
    return status;
}
