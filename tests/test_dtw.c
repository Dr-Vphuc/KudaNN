/*
 * Kiểm thử DTW / ED cho chuỗi thời gian và bộ nạp UCR.
 * Trả về 0 nếu mọi ca đều đúng, 1 nếu có ca sai.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kudann.h"
#include "kudann_ts.h"
#include "ts_core.h"

#ifdef _OPENMP
#include <omp.h>
#endif

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...) do {                                   \
    g_checks++;                                                 \
    if (!(cond)) {                                              \
        g_failures++;                                           \
        printf("FAIL %s:%d: ", __FILE__, __LINE__);             \
        printf(__VA_ARGS__);                                    \
        printf("\n");                                           \
    }                                                           \
} while (0)

static unsigned long long g_state = 12345ULL;
static float rnd(void) {                       /* [-1, 1) */
    g_state = g_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((g_state >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

/* Bản tham chiếu: ma trận (L+1)^2 đầy đủ, ô ngoài dải là vô cùng. */
static float dtw_reference(const float *a, const float *b, int L, int window) {
    int w = (window < 0 || window > L - 1) ? L - 1 : window;
    size_t n = (size_t)(L + 1);
    float *D = (float *)malloc(n * n * sizeof(float));
    for (size_t i = 0; i < n * n; ++i) D[i] = INFINITY;
    D[0] = 0.0f;
    for (int i = 1; i <= L; ++i) {
        for (int j = 1; j <= L; ++j) {
            if (abs(i - j) > w) continue;
            float diff = a[i - 1] - b[j - 1];
            float best = D[(size_t)(i - 1) * n + (j - 1)];
            if (D[(size_t)(i - 1) * n + j] < best) best = D[(size_t)(i - 1) * n + j];
            if (D[(size_t)i * n + (j - 1)] < best) best = D[(size_t)i * n + (j - 1)];
            D[(size_t)i * n + j] = diff * diff + best;
        }
    }
    float r = D[(size_t)L * n + L];
    free(D);
    return r;
}

static void test_hand_computed(void) {
    const float a[] = {1, 2, 3};
    const float b[] = {2, 3, 4};
    float work[16];
    CHECK(ts_dtw_distance(a, b, 3, TS_WINDOW_FULL, work) == 2.0f, "DTW đầy đủ phải bằng 2");
    CHECK(ts_dtw_distance(a, b, 3, 1, work) == 2.0f, "DTW w=1 phải bằng 2");
    CHECK(ts_dtw_distance(a, b, 3, 0, work) == 3.0f, "DTW w=0 phải bằng ED = 3");
    CHECK(ts_ed_distance(a, b, 3) == 3.0f, "ED phải bằng 3");

    /* Độ dài 1: chỉ có một ô */
    const float c[] = {5}, d[] = {2};
    CHECK(ts_dtw_distance(c, d, 1, TS_WINDOW_FULL, work) == 9.0f, "độ dài 1");
    CHECK(ts_dtw_distance(c, d, 1, 0, work) == 9.0f, "độ dài 1, w=0");

    /* Một đỉnh lệch pha hai bước: ED phạt nặng, DTW đủ rộng thì không phạt */
    const float p[] = {0, 0, 0, 5, 0, 0, 0};
    const float q[] = {0, 5, 0, 0, 0, 0, 0};
    CHECK(ts_ed_distance(p, q, 7) == 50.0f, "ED của hai đỉnh lệch pha");
    CHECK(ts_dtw_distance(p, q, 7, 1, work) == 50.0f, "w=1 chưa đủ rộng để ghép đỉnh lệch 2 bước");
    CHECK(ts_dtw_distance(p, q, 7, 2, work) == 0.0f, "w=2 ghép được hai đỉnh");
    CHECK(ts_dtw_distance(p, q, 7, TS_WINDOW_FULL, work) == 0.0f, "DTW đầy đủ ghép được hai đỉnh");
}

static void test_dtw_vs_reference_and_properties(void) {
    enum { MAXL = 40 };
    float a[MAXL], b[MAXL], work[2 * (MAXL + 1)];
    for (int L = 1; L <= MAXL; ++L) {
        for (int rep = 0; rep < 6; ++rep) {
            for (int t = 0; t < L; ++t) { a[t] = rnd(); b[t] = rnd(); }
            float prev = INFINITY;
            for (int w = -1; w <= L + 2; ++w) {
                float got = ts_dtw_distance(a, b, L, w, work);
                float ref = dtw_reference(a, b, L, w);
                CHECK(got == ref, "L=%d w=%d: %.9g khác tham chiếu %.9g", L, w, got, ref);
            }
            /* Cửa sổ càng rộng thì khoảng cách càng nhỏ, w=0 là ED, cận trên là ED */
            float ed = ts_ed_distance(a, b, L);
            CHECK(ts_dtw_distance(a, b, L, 0, work) == ed, "L=%d: w=0 phải bằng ED", L);
            for (int w = 0; w <= L; ++w) {
                float cur = ts_dtw_distance(a, b, L, w, work);
                CHECK(cur <= prev || w == 0, "L=%d: DTW không giảm khi mở rộng cửa sổ (w=%d)", L, w);
                CHECK(cur <= ed, "L=%d w=%d: DTW lớn hơn ED", L, w);
                CHECK(cur >= 0.0f, "L=%d w=%d: DTW âm", L, w);
                prev = cur;
            }
            /* d(x, x) = 0 và đối xứng */
            for (int w = -1; w <= L; w += 3) {
                CHECK(ts_dtw_distance(a, a, L, w, work) == 0.0f, "L=%d w=%d: d(x,x) khác 0", L, w);
                CHECK(ts_dtw_distance(a, b, L, w, work) == ts_dtw_distance(b, a, L, w, work),
                      "L=%d w=%d: không đối xứng", L, w);
            }
        }
    }
}

/* ED k-NN của module chuỗi thời gian phải trùng với knn_cpu_predict có sẵn */
static void test_knn_matches_existing(void) {
    enum { NTR = 40, NTE = 25, L = 6 };
    float Xtr[NTR * L], Xte[NTE * L];
    int ytr[NTR], p_old[NTE], p_new[NTE];
    for (int i = 0; i < NTR * L; ++i) Xtr[i] = rnd();
    for (int i = 0; i < NTE * L; ++i) Xte[i] = rnd();
    for (int i = 0; i < NTR; ++i) ytr[i] = i % 3;
    /* Thêm điểm trùng để có khoảng cách bằng nhau */
    memcpy(Xtr + 7 * L, Xtr + 3 * L, L * sizeof(float));
    memcpy(Xte + 2 * L, Xtr + 3 * L, L * sizeof(float));

    for (int k = 1; k <= 7; k += 2) {
        knn_cpu_predict(Xtr, ytr, NTR, Xte, NTE, L, k, p_old);
        int rc = ts_knn_cpu_predict(TS_METRIC_ED, 0, Xtr, ytr, NTR, Xte, NTE, L, k, p_new);
        CHECK(rc == 0, "ts_knn_cpu_predict lỗi bộ nhớ");
        int diff = 0;
        for (int t = 0; t < NTE; ++t) diff += p_old[t] != p_new[t];
        CHECK(diff == 0, "k=%d: %d dự đoán khác knn_cpu_predict", k, diff);

        /* DTW với w=0 cũng phải ra đúng kết quả ED */
        int p_dtw0[NTE];
        ts_knn_cpu_predict(TS_METRIC_DTW, 0, Xtr, ytr, NTR, Xte, NTE, L, k, p_dtw0);
        diff = 0;
        for (int t = 0; t < NTE; ++t) diff += p_old[t] != p_dtw0[t];
        CHECK(diff == 0, "k=%d: DTW w=0 khác ED ở %d dự đoán", k, diff);
    }
}

/* Ma trận khoảng cách phải giống nhau từng bit dù chạy 1 hay nhiều luồng */
static void test_thread_independence(void) {
#ifdef _OPENMP
    enum { NTR = 37, NTE = 23, L = 30 };
    float Xtr[NTR * L], Xte[NTE * L];
    static float d1[NTE * NTR], dn[NTE * NTR];
    for (int i = 0; i < NTR * L; ++i) Xtr[i] = rnd();
    for (int i = 0; i < NTE * L; ++i) Xte[i] = rnd();

    int saved = omp_get_max_threads();
    for (int m = 0; m < 2; ++m) {
        TsMetric metric = m == 0 ? TS_METRIC_ED : TS_METRIC_DTW;
        for (int w = -1; w <= 5; w += 3) {
            omp_set_num_threads(1);
            CHECK(ts_distance_matrix_cpu(metric, w, Xtr, NTR, Xte, NTE, L, d1) == 0, "1 luồng lỗi");
            omp_set_num_threads(7);
            CHECK(ts_distance_matrix_cpu(metric, w, Xtr, NTR, Xte, NTE, L, dn) == 0, "7 luồng lỗi");
            CHECK(memcmp(d1, dn, sizeof(d1)) == 0, "metric=%d w=%d: 1 luồng khác 7 luồng", (int)metric, w);
        }
    }
    omp_set_num_threads(saved);
    printf("(đã kiểm tra tính độc lập số luồng, OpenMP bật, %d luồng tối đa)\n", saved);
#else
    printf("(bỏ qua kiểm tra số luồng: chưa biên dịch với -fopenmp)\n");
#endif
}


/*
 * Giả lập kernel "một thread mỗi cặp" của GPU ngay trên CPU: chạy ts_process_pairs (đúng hàm kernel
 * gọi) lần lượt cho từng tid, với train đã chuyển vị và scratch xen kẽ. Kết quả phải giống từng bit
 * ma trận khoảng cách của CPU, dù số thread nhiều hơn hay ít hơn số cặp.
 */
static void test_gpu_kernel_emulation(void) {
    enum { NTR = 19, NTE = 11, L = 23 };
    float Xtr[NTR * L], Xte[NTE * L], Xtr_T[NTR * L];
    static float expected[NTE * NTR], got[NTE * NTR];
    for (int i = 0; i < NTR * L; ++i) Xtr[i] = rnd();
    for (int i = 0; i < NTE * L; ++i) Xte[i] = rnd();
    for (int i = 0; i < NTR; ++i)
        for (int t = 0; t < L; ++t) Xtr_T[(size_t)t * NTR + i] = Xtr[(size_t)i * L + t];

    const int thread_counts[] = {1, 2, 7, 32, 64, 209, 1000};
    for (int m = 0; m < 2; ++m) {
        TsMetric metric = m == 0 ? TS_METRIC_ED : TS_METRIC_DTW;
        for (int w = -1; w <= 8; w += 3) {
            ts_distance_matrix_cpu(metric, w, Xtr, NTR, Xte, NTE, L, expected);
            for (size_t c = 0; c < sizeof(thread_counts) / sizeof(thread_counts[0]); ++c) {
                int nth = thread_counts[c];
                float *scratch = (float *)malloc(2 * (size_t)(L + 1) * nth * sizeof(float));
                /* Làm bẩn scratch: lõi không được phụ thuộc vào giá trị cũ */
                for (size_t i = 0; i < 2 * (size_t)(L + 1) * nth; ++i) scratch[i] = rnd() * 100.0f;
                for (int i = 0; i < NTE * NTR; ++i) got[i] = -1.0f;
                for (long long tid = 0; tid < nth; ++tid) {
                    ts_process_pairs(tid, nth, (int)metric, w, Xtr_T, NTR, Xte, NTE, L, scratch, got);
                }
                CHECK(memcmp(expected, got, sizeof(got)) == 0,
                      "giả lập kernel: metric=%d w=%d nthreads=%d khác CPU", (int)metric, w, nth);
                free(scratch);
            }
        }
    }
}

/* Chỉ chạy khi có GPU: ma trận khoảng cách từ GPU phải giống CPU từng bit */
static void test_gpu_matches_cpu(void) {
    if (!kudann_cuda_available()) {
        printf("(bỏ qua kiểm tra GPU: không có GPU CUDA hoặc build không có CUDA)\n");
        return;
    }
    enum { NTR = 53, NTE = 41, L = 70 };
    float Xtr[NTR * L], Xte[NTE * L];
    static float cpu[NTE * NTR], gpu[NTE * NTR];
    for (int i = 0; i < NTR * L; ++i) Xtr[i] = rnd();
    for (int i = 0; i < NTE * L; ++i) Xte[i] = rnd();

    const int tpbs[] = {32, 128, 256, 1024};
    int checked = 0;
    for (int m = 0; m < 2; ++m) {
        TsMetric metric = m == 0 ? TS_METRIC_ED : TS_METRIC_DTW;
        for (int w = -1; w <= 10; w += 11) {
            ts_distance_matrix_cpu(metric, w, Xtr, NTR, Xte, NTE, L, cpu);
            for (size_t c = 0; c < sizeof(tpbs) / sizeof(tpbs[0]); ++c) {
                for (int i = 0; i < NTE * NTR; ++i) gpu[i] = -1.0f;
                TsCudaTiming tm;
                int rc = ts_cuda_distance_matrix(metric, w, Xtr, NTR, Xte, NTE, L, tpbs[c], gpu, &tm);
                CHECK(rc == 0, "GPU metric=%d w=%d tpb=%d trả về lỗi %d", (int)metric, w, tpbs[c], rc);
                if (rc == 0) {
                    CHECK(memcmp(cpu, gpu, sizeof(gpu)) == 0,
                          "GPU khác CPU: metric=%d w=%d tpb=%d", (int)metric, w, tpbs[c]);
                    checked++;
                }
            }
        }
    }
    printf("(đã so GPU với CPU trong %d cấu hình)\n", checked);
}

/* Hướng B (một warp mỗi cặp): đủ độ dài quanh bội của 32 (một dải, nhiều dải, dải cuối lẻ) và nhiều cửa sổ */
static void test_gpu_warp_matches_cpu(void) {
    if (!kudann_cuda_available()) return;
    enum { NTR = 19, NTE = 13, LMAX = 200 };
    static float Xtr[NTR * LMAX], Xte[NTE * LMAX], cpu[NTE * NTR], gpu[NTE * NTR];
    const int lens[] = {1, 2, 5, 31, 32, 33, 63, 64, 65, 100, 200};
    const int wins[] = {-1, 0, 1, 3, 10, 40};
    const int tpbs[] = {32, 128, 1024};
    int checked = 0;
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); ++li) {
        const int L = lens[li];
        for (int i = 0; i < NTR * L; ++i) Xtr[i] = rnd();
        for (int i = 0; i < NTE * L; ++i) Xte[i] = rnd();
        for (size_t wi = 0; wi < sizeof(wins) / sizeof(wins[0]); ++wi) {
            ts_distance_matrix_cpu(TS_METRIC_DTW, wins[wi], Xtr, NTR, Xte, NTE, L, cpu);
            for (size_t c = 0; c < sizeof(tpbs) / sizeof(tpbs[0]); ++c) {
                for (int i = 0; i < NTE * NTR; ++i) gpu[i] = -1.0f;
                int rc = ts_cuda_dtw_warp_matrix(wins[wi], Xtr, NTR, Xte, NTE, L, tpbs[c], gpu, NULL);
                CHECK(rc == 0, "hướng B L=%d w=%d tpb=%d trả về lỗi %d", L, wins[wi], tpbs[c], rc);
                if (rc == 0) {
                    CHECK(memcmp(cpu, gpu, sizeof(float) * NTE * NTR) == 0,
                          "hướng B khác CPU: L=%d w=%d tpb=%d", L, wins[wi], tpbs[c]);
                    checked++;
                }
            }
        }
    }
    printf("(đã so hướng B với CPU trong %d cấu hình)\n", checked);
}

static void test_tie_breaking(void) {
    /* Hai điểm train cách đều: chỉ số nhỏ hơn thắng, giống kudann.h */
    const float X[] = {-1, 1};
    const float Q[] = {0};
    const int yA[] = {0, 1}, yB[] = {1, 0};
    int p;
    ts_knn_cpu_predict(TS_METRIC_ED, 0, X, yA, 2, Q, 1, 1, 1, &p);
    CHECK(p == 0, "hòa khoảng cách: phải chọn chỉ số nhỏ (A), được %d", p);
    ts_knn_cpu_predict(TS_METRIC_DTW, TS_WINDOW_FULL, X, yB, 2, Q, 1, 1, 1, &p);
    CHECK(p == 1, "hòa khoảng cách: phải chọn chỉ số nhỏ (B), được %d", p);

    /* Bỏ phiếu hòa 1-1: nhãn của láng giềng gần hơn thắng */
    const float VX[] = {0, 1, 3}, VQ[] = {0.4f};
    const int VY[] = {2, 1, 1};
    ts_knn_cpu_predict(TS_METRIC_ED, 0, VX, VY, 3, VQ, 1, 1, 2, &p);
    CHECK(p == 2, "bỏ phiếu hòa: phải chọn nhãn của láng giềng gần hơn, được %d", p);

    /* k lớn hơn n_train được cắt về n_train */
    ts_knn_cpu_predict(TS_METRIC_ED, 0, VX, VY, 3, VQ, 1, 1, 99, &p);
    CHECK(p == 1, "k > n_train: 2 phiếu cho nhãn 1, được %d", p);
}

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static void test_loader(void) {
    /* Nhãn -1/1 (kiểu ECG200), số dạng khoa học, dòng cuối không có xuống dòng, có dòng trống */
    write_file("tmp_ucr_TRAIN.tsv",
               "-1.0000000e+00\t1.5000000e+00\t-2.5000000e-01\t0.0000000e+00\r\n"
               "1.0000000e+00\t-1.0\t2.0\t3.0\n"
               "\n"
               "1.0000000e+00\t0.5\t0.25\t0.125\n");
    write_file("tmp_ucr_TEST.tsv",
               "1.0000000e+00\t1\t2\t3\n"
               "-1.0000000e+00\t4\t5\t6");

    TsDataset tr, te;
    int rc = ucr_load(".", "tmp_ucr", &tr, &te);
    CHECK(rc == 0, "ucr_load phải thành công");
    if (rc == 0) {
        CHECK(tr.n == 3 && te.n == 2, "số mẫu: train %d, test %d", tr.n, te.n);
        CHECK(tr.length == 3 && te.length == 3, "độ dài chuỗi %d", tr.length);
        CHECK(tr.n_classes == 2 && te.n_classes == 2, "số lớp %d", tr.n_classes);
        CHECK(tr.y[0] == 0 && tr.y[1] == 1 && tr.y[2] == 1, "ánh xạ nhãn train: %d %d %d",
              tr.y[0], tr.y[1], tr.y[2]);
        CHECK(te.y[0] == 1 && te.y[1] == 0, "ánh xạ nhãn test: %d %d", te.y[0], te.y[1]);
        CHECK(tr.X[0] == 1.5f && tr.X[1] == -0.25f && tr.X[2] == 0.0f, "giá trị hàng 0");
        CHECK(tr.X[3] == -1.0f && tr.X[5] == 3.0f, "giá trị hàng 1");
        CHECK(tr.X[8] == 0.125f, "giá trị hàng 2 (sau dòng trống)");
        CHECK(te.X[5] == 6.0f, "giá trị hàng cuối không có xuống dòng");
        ts_dataset_free(&tr);
        ts_dataset_free(&te);
    }

    /* Thiếu giá trị phải báo lỗi, không đọc sang dòng sau */
    write_file("tmp_ucr_TRAIN.tsv", "0\t1\t2\t3\n1\t4\t5\n");
    rc = ucr_load(".", "tmp_ucr", &tr, &te);
    CHECK(rc != 0, "dòng thiếu giá trị phải bị từ chối");
    if (rc == 0) {
        ts_dataset_free(&tr);
        ts_dataset_free(&te);
    }

    CHECK(ucr_load(".", "khong_ton_tai", &tr, &te) != 0, "file không tồn tại phải báo lỗi");

    remove("tmp_ucr_TRAIN.tsv");
    remove("tmp_ucr_TEST.tsv");
}

int main(void) {
    test_hand_computed();
    test_dtw_vs_reference_and_properties();
    test_knn_matches_existing();
    test_thread_independence();
    test_gpu_kernel_emulation();
    test_gpu_matches_cpu();
    test_gpu_warp_matches_cpu();
    test_tie_breaking();
    test_loader();

    printf("%d/%d kiểm tra đạt\n", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}
