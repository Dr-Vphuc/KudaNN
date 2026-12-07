/*
 * Đo thời gian ED/DTW trên các bộ UCR: CPU một luồng, CPU nhiều luồng và GPU (hướng A,
 * một thread mỗi cặp), kèm kiểm tra GPU cho cùng kết quả với CPU.
 *
 *   bench_ts [--data DIR] [--out DIR] [--repeats R] [--cpu-repeats R] [--threads N]
 *            [--tpb T] [--window W] [--k K] [tên bộ ...]
 *
 *   --repeats      số lần đo GPU, lấy trung vị (mặc định 3)
 *   --cpu-repeats  số lần đo CPU, lấy trung vị (mặc định 1 vì DTW trên CPU rất chậm)
 *   --threads      số luồng của phép đo CPU nhiều luồng (mặc định: dùng hết; chỉ có khi build -fopenmp)
 *   --tpb          threads/block của phép đo GPU chính (mặc định 128)
 *   --window       cửa sổ DTW theo số ô (mặc định -1 = DTW đầy đủ)
 *
 * Thời gian mỗi lần đo gồm toàn bộ một lần dự đoán: (với GPU) chuyển vị, cấp phát, chép lên,
 * kernel, chép về, rồi chọn láng giềng và bỏ phiếu trên CPU. Phần GPU được chạy nháp ít nhất
 * 0,5 giây trước khi đo để GPU không còn hạ xung nhịp, giống experiments/bench.c.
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

#define GPU_WARMUP_S 0.5

static const char *DEFAULT_SETS[] = {"ItalyPowerDemand", "ECG200", "GunPoint", "Yoga"};
#define N_DEFAULT_SETS ((int)(sizeof(DEFAULT_SETS) / sizeof(DEFAULT_SETS[0])))

static const int SWEEP_TPB[] = {32, 64, 128, 256, 512, 1024};
#define N_SWEEP ((int)(sizeof(SWEEP_TPB) / sizeof(SWEEP_TPB[0])))

typedef struct {
    double total_s;
    double kernel_s;
    double h2d_s;
    double d2h_s;
    int ok;
} GpuMeasure;

static FILE *open_csv(const char *dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) fprintf(stderr, "Không mở được %s\n", path);
    return f;
}

static int set_cpu_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

/* Trung vị thời gian CPU của một lần dự đoán; dist và preds giữ kết quả lần cuối. */
static double measure_cpu(TsMetric metric, int window, const TsDataset *tr, const TsDataset *te,
                          int k, int threads, int repeats, float *dist, int *preds) {
    double *elapsed = (double *)malloc((size_t)repeats * sizeof(double));
    set_cpu_threads(threads);
    for (int r = 0; r < repeats; ++r) {
        double t0 = kudann_now();
        ts_distance_matrix_cpu(metric, window, tr->X, tr->n, te->X, te->n, tr->length, dist);
        ts_classify_from_matrix(dist, te->n, tr->n, tr->y, k, preds);
        elapsed[r] = kudann_now() - t0;
    }
    double m = median(elapsed, repeats);
    free(elapsed);
    return m;
}

/* 0 = hướng A (một thread mỗi cặp), 1 = hướng B (một warp mỗi cặp, chỉ DTW) */
static int g_gpu_variant = 0;

static int gpu_once(TsMetric metric, int window, const TsDataset *tr, const TsDataset *te,
                    int k, int tpb, float *dist, int *preds, TsCudaTiming *tm, double *total_s) {
    double t0 = kudann_now();
    int rc = g_gpu_variant == 1
                 ? ts_cuda_dtw_warp_matrix(window, tr->X, tr->n, te->X, te->n, tr->length, tpb, dist, tm)
                 : ts_cuda_distance_matrix(metric, window, tr->X, tr->n, te->X, te->n, tr->length,
                                           tpb, dist, tm);
    if (rc == 0) ts_classify_from_matrix(dist, te->n, tr->n, tr->y, k, preds);
    *total_s = kudann_now() - t0;
    return rc;
}

static GpuMeasure measure_gpu(TsMetric metric, int window, const TsDataset *tr, const TsDataset *te,
                              int k, int tpb, int repeats, float *dist, int *preds) {
    GpuMeasure out = {0, 0, 0, 0, 0};
    TsCudaTiming tm;
    double total;

    double warm_until = kudann_now() + GPU_WARMUP_S;
    do {
        if (gpu_once(metric, window, tr, te, k, tpb, dist, preds, &tm, &total) != 0) return out;
    } while (kudann_now() < warm_until);

    double *tot = (double *)malloc((size_t)repeats * sizeof(double));
    double *ker = (double *)malloc((size_t)repeats * sizeof(double));
    double *h2d = (double *)malloc((size_t)repeats * sizeof(double));
    double *d2h = (double *)malloc((size_t)repeats * sizeof(double));
    int ok = 1;
    for (int r = 0; r < repeats && ok; ++r) {
        if (gpu_once(metric, window, tr, te, k, tpb, dist, preds, &tm, &total) != 0) {
            ok = 0;
            break;
        }
        tot[r] = total;
        ker[r] = tm.kernel_s;
        h2d[r] = tm.h2d_s;
        d2h[r] = tm.d2h_s;
    }
    if (ok) {
        out.total_s = median(tot, repeats);
        out.kernel_s = median(ker, repeats);
        out.h2d_s = median(h2d, repeats);
        out.d2h_s = median(d2h, repeats);
        out.ok = 1;
    }
    free(tot);
    free(ker);
    free(h2d);
    free(d2h);
    return out;
}

static long count_float_mismatches(const float *a, const float *b, size_t n) {
    long c = 0;
    for (size_t i = 0; i < n; ++i) c += memcmp(a + i, b + i, sizeof(float)) != 0;
    return c;
}

static int count_mismatches(const int *a, const int *b, int n) {
    int c = 0;
    for (int i = 0; i < n; ++i) c += a[i] != b[i];
    return c;
}

int main(int argc, char **argv) {
    const char *data_dir = "data/ucr/raw/UCRArchive_2018";
    const char *out_dir = "results/ts";
    int repeats = 3, cpu_repeats = 1, threads = 0, tpb = 128, window = TS_WINDOW_FULL, k = 1;
    const char *names[64];
    int n_names = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu-repeats") && i + 1 < argc) cpu_repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tpb") && i + 1 < argc) tpb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--window") && i + 1 < argc) window = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (argv[i][0] == '-') {
            fprintf(stderr, "Tham số không hợp lệ: %s\n", argv[i]);
            return 2;
        } else if (n_names < 64) names[n_names++] = argv[i];
    }
    if (repeats < 1 || cpu_repeats < 1) {
        fprintf(stderr, "Số lần lặp phải từ 1 trở lên.\n");
        return 2;
    }
    if (n_names == 0) {
        for (int i = 0; i < N_DEFAULT_SETS; ++i) names[n_names++] = DEFAULT_SETS[i];
    }
    if (ensure_dir(out_dir) != 0) {
        fprintf(stderr, "Không tạo được thư mục %s\n", out_dir);
        return 2;
    }

    int cpu_threads = set_cpu_threads(threads);
    char gpu_name[256];
    int cc_major, cc_minor;
    int has_gpu = kudann_cuda_device_info(gpu_name, sizeof(gpu_name), &cc_major, &cc_minor);

    FILE *env = open_csv(out_dir, "environment_ts.csv");
    if (env) {
#ifdef __VERSION__
        const char *compiler = __VERSION__;
#else
        const char *compiler = "unknown";
#endif
        fprintf(env, "gpu,compute_capability,compiler,cpu_threads,repeats,cpu_repeats,threads_per_block,window,k\n");
        fprintf(env, "\"%s\",%d.%d,\"%s\",%d,%d,%d,%d,%d,%d\n", gpu_name, cc_major, cc_minor,
                compiler, cpu_threads, repeats, cpu_repeats, tpb, window, k);
        fclose(env);
    }

    if (has_gpu) printf("GPU: %s (compute %d.%d), %d threads/block\n", gpu_name, cc_major, cc_minor, tpb);
    else printf("Không có GPU CUDA: chỉ đo CPU.\n");
    printf("CPU nhiều luồng: %d luồng; lặp GPU %d lần, CPU %d lần\n\n", cpu_threads, repeats, cpu_repeats);

    FILE *main_csv = open_csv(out_dir, "benchmark_ts.csv");
    FILE *sweep_csv = open_csv(out_dir, "benchmark_ts_threads.csv");
    FILE *warp_csv = open_csv(out_dir, "benchmark_ts_warp.csv");
    if (warp_csv) {
        fprintf(warp_csv, "dataset,length,n_train,n_test,window,threads_per_block,blocks,"
                          "gpu_s,gpu_kernel_s,gpu_h2d_s,gpu_d2h_s,kernel_a_s,speedup_kernel_vs_a,"
                          "speedup_total_vs_cpu1,speedup_total_vs_cpun,matrix_mismatches,pred_mismatches,repeats\n");
    }
    if (main_csv) {
        fprintf(main_csv, "dataset,length,n_train,n_test,metric,window,k,cpu_threads,threads_per_block,"
                          "cpu1_s,cpun_s,gpu_s,gpu_kernel_s,gpu_h2d_s,gpu_d2h_s,"
                          "speedup_vs_cpu1,speedup_vs_cpun,matrix_mismatches,pred_mismatches,"
                          "cpu_error,gpu_error,repeats,cpu_repeats\n");
    }
    if (sweep_csv) {
        fprintf(sweep_csv, "dataset,length,n_train,n_test,metric,window,threads_per_block,blocks,"
                           "gpu_s,gpu_kernel_s,repeats\n");
    }

    printf("%-17s %5s %-4s %10s %10s %10s %10s %9s %9s %9s\n", "dataset", "L", "met", "cpu1_s",
           "cpuN_s", "gpu_s", "kernel_s", "x cpu1", "x cpuN", "mismatch");

    int status = 0;
    for (int d = 0; d < n_names; ++d) {
        char dir[1024];
        snprintf(dir, sizeof(dir), "%s/%s", data_dir, names[d]);
        TsDataset tr, te;
        if (ucr_load(dir, names[d], &tr, &te) != 0) {
            status = 1;
            continue;
        }

        size_t cells = (size_t)te.n * tr.n;
        float *dist_cpu = (float *)malloc(cells * sizeof(float));
        float *dist_gpu = (float *)malloc(cells * sizeof(float));
        int *pred_cpu = (int *)malloc((size_t)te.n * sizeof(int));
        int *pred_gpu = (int *)malloc((size_t)te.n * sizeof(int));
        if (!dist_cpu || !dist_gpu || !pred_cpu || !pred_gpu) {
            fprintf(stderr, "%s: không đủ bộ nhớ\n", names[d]);
            status = 1;
            goto next;
        }

        for (int m = 0; m < 2; ++m) {
            TsMetric metric = m == 0 ? TS_METRIC_ED : TS_METRIC_DTW;
            int w = metric == TS_METRIC_ED ? -1 : window;
            const char *mname = metric == TS_METRIC_ED ? "ED" : "DTW";

            double cpu1_s = measure_cpu(metric, w, &tr, &te, k, 1, cpu_repeats, dist_cpu, pred_cpu);
            double cpun_s = cpu1_s;
            if (cpu_threads > 1) {
                cpun_s = measure_cpu(metric, w, &tr, &te, k, cpu_threads, cpu_repeats, dist_cpu, pred_cpu);
            }
            double cpu_err = 1.0 - kudann_score(te.y, pred_cpu, te.n);

            char wbuf[16];
            if (metric == TS_METRIC_ED) snprintf(wbuf, sizeof(wbuf), "NA");
            else if (w < 0) snprintf(wbuf, sizeof(wbuf), "full");
            else snprintf(wbuf, sizeof(wbuf), "%d", w);

            if (!has_gpu) {
                printf("%-17s %5d %-4s %10.4f %10.4f %10s %10s %9s %9s %9s\n", names[d], tr.length,
                       mname, cpu1_s, cpun_s, "NA", "NA", "NA", "NA", "NA");
                if (main_csv) {
                    fprintf(main_csv, "%s,%d,%d,%d,%s,%s,%d,%d,%d,%.6f,%.6f,NA,NA,NA,NA,NA,NA,NA,NA,%.6f,NA,%d,%d\n",
                            names[d], tr.length, tr.n, te.n, mname, wbuf, k, cpu_threads, tpb,
                            cpu1_s, cpun_s, cpu_err, repeats, cpu_repeats);
                }
                fflush(stdout);
                continue;
            }

            GpuMeasure g = measure_gpu(metric, w, &tr, &te, k, tpb, repeats, dist_gpu, pred_gpu);
            if (!g.ok) {
                fprintf(stderr, "%s %s: GPU báo lỗi\n", names[d], mname);
                status = 1;
                continue;
            }
            long mat_mis = count_float_mismatches(dist_cpu, dist_gpu, cells);
            int pred_mis = count_mismatches(pred_cpu, pred_gpu, te.n);
            double gpu_err = 1.0 - kudann_score(te.y, pred_gpu, te.n);
            if (mat_mis != 0) status = 1;

            printf("%-17s %5d %-4s %10.4f %10.4f %10.4f %10.4f %8.1fx %8.1fx %9ld\n", names[d],
                   tr.length, mname, cpu1_s, cpun_s, g.total_s, g.kernel_s, cpu1_s / g.total_s,
                   cpun_s / g.total_s, mat_mis);
            if (main_csv) {
                fprintf(main_csv, "%s,%d,%d,%d,%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%ld,%d,%.6f,%.6f,%d,%d\n",
                        names[d], tr.length, tr.n, te.n, mname, wbuf, k, cpu_threads, tpb, cpu1_s,
                        cpun_s, g.total_s, g.kernel_s, g.h2d_s, g.d2h_s, cpu1_s / g.total_s,
                        cpun_s / g.total_s, mat_mis, pred_mis, cpu_err, gpu_err, repeats, cpu_repeats);
                fflush(main_csv);
            }
            fflush(stdout);

            /* Quét threads/block cho DTW */
            if (metric == TS_METRIC_DTW && sweep_csv) {
                for (int s = 0; s < N_SWEEP; ++s) {
                    GpuMeasure gs = measure_gpu(metric, w, &tr, &te, k, SWEEP_TPB[s], repeats, dist_gpu, pred_gpu);
                    if (!gs.ok) continue;
                    TsCudaTiming tm;
                    double unused;
                    gpu_once(metric, w, &tr, &te, k, SWEEP_TPB[s], dist_gpu, pred_gpu, &tm, &unused);
                    fprintf(sweep_csv, "%s,%d,%d,%d,%s,%s,%d,%d,%.6f,%.6f,%d\n", names[d], tr.length,
                            tr.n, te.n, mname, wbuf, SWEEP_TPB[s], tm.blocks, gs.total_s, gs.kernel_s, repeats);
                    fflush(sweep_csv);
                    printf("    threads/block %4d: %.4f s (kernel %.4f s)\n", SWEEP_TPB[s], gs.total_s, gs.kernel_s);
                }
            }

            /* Hướng B (một warp mỗi cặp): quét threads/block, so ma trận với CPU và hướng A */
            if (metric == TS_METRIC_DTW && warp_csv) {
                g_gpu_variant = 1;
                for (int s = 0; s < N_SWEEP; ++s) {
                    GpuMeasure gb = measure_gpu(metric, w, &tr, &te, k, SWEEP_TPB[s], repeats, dist_gpu, pred_gpu);
                    if (!gb.ok) {
                        fprintf(stderr, "%s hướng B tpb=%d: GPU báo lỗi\n", names[d], SWEEP_TPB[s]);
                        status = 1;
                        continue;
                    }
                    long b_mis = count_float_mismatches(dist_cpu, dist_gpu, cells);
                    int b_pred_mis = count_mismatches(pred_cpu, pred_gpu, te.n);
                    if (b_mis != 0) status = 1;
                    TsCudaTiming tm;
                    double unused;
                    gpu_once(metric, w, &tr, &te, k, SWEEP_TPB[s], dist_gpu, pred_gpu, &tm, &unused);
                    fprintf(warp_csv, "%s,%d,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%ld,%d,%d\n",
                            names[d], tr.length, tr.n, te.n, wbuf, tm.threads_per_block, tm.blocks, gb.total_s,
                            gb.kernel_s, gb.h2d_s, gb.d2h_s, g.kernel_s, g.kernel_s / gb.kernel_s,
                            cpu1_s / gb.total_s, cpun_s / gb.total_s, b_mis, b_pred_mis, repeats);
                    fflush(warp_csv);
                    printf("    hướng B, %4d thread/block: %.4f s (kernel %.4f s) = %.2fx hướng A, so CPU %.1fx/%.1fx, lệch %ld\n",
                           tm.threads_per_block, gb.total_s, gb.kernel_s, g.kernel_s / gb.kernel_s,
                           cpu1_s / gb.total_s, cpun_s / gb.total_s, b_mis);
                }
                g_gpu_variant = 0;
            }
        }

    next:
        free(dist_cpu);
        free(dist_gpu);
        free(pred_cpu);
        free(pred_gpu);
        ts_dataset_free(&tr);
        ts_dataset_free(&te);
    }

    if (main_csv) fclose(main_csv);
    if (sweep_csv) fclose(sweep_csv);
    if (warp_csv) fclose(warp_csv);
    if (status != 0) fprintf(stderr, "\nCó lỗi hoặc GPU khác CPU, xem các dòng ở trên.\n");
    return status;
}
