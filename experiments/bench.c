/*
 * Hình 4–6 của paper: thời gian CPU/CUDA theo số mẫu và thời gian CUDA theo threads/block.
 * Cách dùng: bench [so_lan_lap] [thu_muc_ket_qua]   (mặc định: 3, results)
 *
 * Mỗi phép đo gồm fit + predict (kể cả cấp phát và chép dữ liệu lên GPU),
 * chạy nháp rồi lấy trung vị của các lần lặp. Với GPU, phần chạy nháp kéo dài ít nhất
 * BENCH_GPU_WARMUP_S giây: GPU hạ xung nhịp khi rảnh (ví dụ trong lúc chờ CPU đo),
 * chỉ chạy nháp một lần ngắn thì chưa kịp tăng lại.
 */
#include <stdio.h>
#include <stdlib.h>
#include "kudann.h"
#include "experiment.h"

#define BENCH_K 5
#define BENCH_SEED 42
#define BENCH_FEATURES 10
#define BENCH_INFORMATIVE 6
#define BENCH_CLASSES 3
#define BENCH_TEST_RATIO 0.3
#define BENCH_DEFAULT_THREADS 256
#define BENCH_FIXED_SIZE 7111
#define BENCH_GPU_WARMUP_S 0.5

static const int PAPER_SIZES[] = { 728, 3751, 5824, 7111, 11648 };
static const int PAPER_THREADS[] = { 16, 32, 64, 128, 256 };
#define N_SIZES   ((int)(sizeof(PAPER_SIZES) / sizeof(PAPER_SIZES[0])))
#define N_THREADS ((int)(sizeof(PAPER_THREADS) / sizeof(PAPER_THREADS[0])))

static FILE *open_output(const char *dir, const char *name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) fprintf(stderr, "Khong mo duoc %s\n", path);
    return f;
}

static int make_benchmark_split(int size, DataSplit *s) {
    float *X = (float *)malloc((size_t)size * BENCH_FEATURES * sizeof(float));
    int *y = (int *)malloc((size_t)size * sizeof(int));
    int rc = -1;
    if (X && y &&
        make_synthetic(size, BENCH_FEATURES, BENCH_INFORMATIVE, BENCH_CLASSES, BENCH_SEED, X, y) == 0) {
        rc = train_test_split(X, y, size, BENCH_FEATURES, BENCH_TEST_RATIO, BENCH_SEED, s);
    }
    free(X);
    free(y);
    return rc;
}

/* Trung vị thời gian fit + predict; preds giữ kết quả của lần chạy cuối. */
static double measure(const DataSplit *s, KudaNNMode mode, int threads, int repeats, int *preds) {
    double *elapsed = (double *)malloc((size_t)repeats * sizeof(double));
    KudaNNClassifier clf;
    kudann_init(&clf, BENCH_K, mode, threads);

    double warmup_until = kudann_now() + (mode == MODE_CUDA ? BENCH_GPU_WARMUP_S : 0.0);
    do {
        kudann_fit(&clf, s->X_train, s->y_train, s->n_train, s->n_features);
        kudann_predict(&clf, s->X_test, s->n_test, preds);
    } while (kudann_now() < warmup_until);

    for (int r = 0; r < repeats; ++r) {
        double start = kudann_now();
        kudann_fit(&clf, s->X_train, s->y_train, s->n_train, s->n_features);
        kudann_predict(&clf, s->X_test, s->n_test, preds);
        elapsed[r] = kudann_now() - start;
    }

    kudann_free(&clf);
    double result = median(elapsed, repeats);
    free(elapsed);
    return result;
}

static int count_mismatches(const int *a, const int *b, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) count += a[i] != b[i];
    return count;
}

int main(int argc, char **argv) {
    int repeats = argc > 1 ? atoi(argv[1]) : 3;
    const char *out_dir = argc > 2 ? argv[2] : "results";
    if (repeats < 1) {
        fprintf(stderr, "So lan lap phai tu 1 tro len.\n");
        return 2;
    }
    if (ensure_dir(out_dir) != 0) {
        fprintf(stderr, "Khong tao duoc thu muc %s\n", out_dir);
        return 2;
    }

    char gpu_name[256];
    int cc_major, cc_minor;
    int has_gpu = kudann_cuda_device_info(gpu_name, sizeof(gpu_name), &cc_major, &cc_minor);

    FILE *env = open_output(out_dir, "environment.csv");
    if (env) {
        fprintf(env, "gpu,compute_capability,compiler,repeats,k,seed\n");
#ifdef __VERSION__
        const char *compiler = __VERSION__;
#else
        const char *compiler = "unknown";
#endif
        fprintf(env, "\"%s\",%d.%d,\"%s\",%d,%d,%d\n",
                gpu_name, cc_major, cc_minor, compiler, repeats, BENCH_K, BENCH_SEED);
        fclose(env);
    }

    if (has_gpu) {
        printf("GPU: %s (compute %d.%d)\n", gpu_name, cc_major, cc_minor);
    } else {
        printf("Khong co GPU CUDA: chi do CPU, bo qua cot GPU va bang threads/block.\n");
    }
    printf("k=%d, %d lan lap, %d dac trung, %d lop, test %.0f%%\n\n",
           BENCH_K, repeats, BENCH_FEATURES, BENCH_CLASSES, BENCH_TEST_RATIO * 100);

    /* Hình 4–5: theo số mẫu */
    double speedups[N_SIZES];
    FILE *sizes_csv = open_output(out_dir, "benchmark_sizes.csv");
    if (sizes_csv) {
        fprintf(sizes_csv, "samples,train_samples,test_samples,threads_per_block,cpu_s,gpu_s,"
                           "speedup,cpu_accuracy,gpu_accuracy,cpu_gpu_mismatches,repeats,k,seed\n");
    }
    printf("%8s %8s %8s %12s %12s %9s %9s\n",
           "samples", "train", "test", "cpu_s", "gpu_s", "speedup", "mismatch");

    for (int i = 0; i < N_SIZES; ++i) {
        DataSplit s;
        if (make_benchmark_split(PAPER_SIZES[i], &s) != 0) {
            fprintf(stderr, "Khong tao duoc du lieu %d mau\n", PAPER_SIZES[i]);
            return 2;
        }
        int *pred_cpu = (int *)malloc((size_t)s.n_test * sizeof(int));
        int *pred_gpu = (int *)malloc((size_t)s.n_test * sizeof(int));

        double cpu_s = measure(&s, MODE_CPU, BENCH_DEFAULT_THREADS, repeats, pred_cpu);
        double cpu_acc = kudann_score(s.y_test, pred_cpu, s.n_test);

        if (has_gpu) {
            double gpu_s = measure(&s, MODE_CUDA, BENCH_DEFAULT_THREADS, repeats, pred_gpu);
            double gpu_acc = kudann_score(s.y_test, pred_gpu, s.n_test);
            int mismatches = count_mismatches(pred_cpu, pred_gpu, s.n_test);
            speedups[i] = cpu_s / gpu_s;
            printf("%8d %8d %8d %12.6f %12.6f %8.2fx %9d\n", PAPER_SIZES[i], s.n_train, s.n_test,
                   cpu_s, gpu_s, speedups[i], mismatches);
            if (sizes_csv) {
                fprintf(sizes_csv, "%d,%d,%d,%d,%.6f,%.6f,%.4f,%.4f,%.4f,%d,%d,%d,%d\n",
                        PAPER_SIZES[i], s.n_train, s.n_test, BENCH_DEFAULT_THREADS, cpu_s, gpu_s,
                        speedups[i], cpu_acc, gpu_acc, mismatches, repeats, BENCH_K, BENCH_SEED);
            }
        } else {
            printf("%8d %8d %8d %12.6f %12s %9s %9s\n", PAPER_SIZES[i], s.n_train, s.n_test,
                   cpu_s, "NA", "NA", "NA");
            if (sizes_csv) {
                fprintf(sizes_csv, "%d,%d,%d,%d,%.6f,NA,NA,%.4f,NA,NA,%d,%d,%d\n",
                        PAPER_SIZES[i], s.n_train, s.n_test, BENCH_DEFAULT_THREADS, cpu_s,
                        cpu_acc, repeats, BENCH_K, BENCH_SEED);
            }
        }

        free(pred_cpu);
        free(pred_gpu);
        split_free(&s);
    }
    if (sizes_csv) fclose(sizes_csv);

    if (!has_gpu) return 0;

    /* Hình 6: theo threads/block */
    double thread_times[N_THREADS];
    DataSplit fixed;
    if (make_benchmark_split(BENCH_FIXED_SIZE, &fixed) != 0) {
        fprintf(stderr, "Khong tao duoc du lieu %d mau\n", BENCH_FIXED_SIZE);
        return 2;
    }
    int *pred = (int *)malloc((size_t)fixed.n_test * sizeof(int));
    FILE *threads_csv = open_output(out_dir, "benchmark_threads.csv");
    if (threads_csv) fprintf(threads_csv, "samples,threads_per_block,gpu_s,repeats,k,seed\n");
    printf("\n%8s %16s %12s\n", "samples", "threads/block", "gpu_s");

    int best = 0;
    for (int i = 0; i < N_THREADS; ++i) {
        thread_times[i] = measure(&fixed, MODE_CUDA, PAPER_THREADS[i], repeats, pred);
        if (thread_times[i] < thread_times[best]) best = i;
        printf("%8d %16d %12.6f\n", BENCH_FIXED_SIZE, PAPER_THREADS[i], thread_times[i]);
        if (threads_csv) {
            fprintf(threads_csv, "%d,%d,%.6f,%d,%d,%d\n", BENCH_FIXED_SIZE, PAPER_THREADS[i],
                    thread_times[i], repeats, BENCH_K, BENCH_SEED);
        }
    }
    if (threads_csv) fclose(threads_csv);
    free(pred);
    split_free(&fixed);

    /* Đối chiếu xu hướng với paper */
    int largest_threads = N_THREADS - 1;
    const char *trend_sizes = speedups[N_SIZES - 1] > (speedups[0] > 1.0 ? speedups[0] : 1.0)
        ? "Loi the CUDA tang giua hai dau dai do."
        : "Hai dau dai do chua cho thay loi the CUDA tang nhu paper.";
    const char *trend_threads = thread_times[best] < thread_times[largest_threads]
        ? "Co cau hinh it threads chay nhanh hon cau hinh nhieu nhat."
        : "Cau hinh nhieu threads nhat dat thoi gian tot nhat hoac dong hang.";

    printf("\nHinh 4-5: %d mau %.2fx, %d mau %.2fx. %s\n",
           PAPER_SIZES[0], speedups[0], PAPER_SIZES[N_SIZES - 1], speedups[N_SIZES - 1], trend_sizes);
    printf("Hinh 6: nhanh nhat %d threads/block (%.2f ms). %s\n",
           PAPER_THREADS[best], thread_times[best] * 1000.0, trend_threads);

    FILE *cmp = open_output(out_dir, "paper_comparison.csv");
    if (cmp) {
        fprintf(cmp, "paper,ket_qua,doi_chieu\n");
        fprintf(cmp, "\"Hinh 4-5 CPU/GPU theo so mau\",\"%d mau: %.2fx; %d mau: %.2fx\",\"%s\"\n",
                PAPER_SIZES[0], speedups[0], PAPER_SIZES[N_SIZES - 1], speedups[N_SIZES - 1], trend_sizes);
        fprintf(cmp, "\"Hinh 6 threads/block\",\"Nhanh nhat: %d threads/block (%.2f ms)\",\"%s\"\n",
                PAPER_THREADS[best], thread_times[best] * 1000.0, trend_threads);
        fclose(cmp);
    }
    return 0;
}
