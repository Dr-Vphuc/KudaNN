/*
 * Hình 3 của paper: độ chính xác trên Iris, so sánh dự đoán CPU và CUDA trên từng mẫu.
 * Cách dùng: eval_iris [thu_muc_ket_qua]   (mặc định: results)
 * Trả về 1 nếu CPU và CUDA dự đoán khác nhau ở bất kỳ mẫu nào.
 */
#include <stdio.h>
#include <stdlib.h>
#include "kudann.h"
#include "experiment.h"

#define IRIS_K 3
#define IRIS_SEED 42
#define IRIS_TEST_RATIO 0.2

static FILE *open_output(const char *dir, const char *name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) fprintf(stderr, "Khong mo duoc %s\n", path);
    return f;
}

static void predict(const DataSplit *s, KudaNNMode mode, int *preds) {
    KudaNNClassifier clf;
    kudann_init(&clf, IRIS_K, mode, 256);
    kudann_fit(&clf, s->X_train, s->y_train, s->n_train, s->n_features);
    kudann_predict(&clf, s->X_test, s->n_test, preds);
    kudann_free(&clf);
}

int main(int argc, char **argv) {
    const char *out_dir = argc > 1 ? argv[1] : "results";
    if (ensure_dir(out_dir) != 0) {
        fprintf(stderr, "Khong tao duoc thu muc %s\n", out_dir);
        return 2;
    }

    char gpu_name[256];
    int cc_major, cc_minor;
    int has_gpu = kudann_cuda_device_info(gpu_name, sizeof(gpu_name), &cc_major, &cc_minor);
    if (!has_gpu) {
        printf("Luu y: khong co GPU CUDA, che do CUDA dang chay bang CPU.\n");
    }

    DataSplit s;
    if (train_test_split(IRIS_X, IRIS_Y, IRIS_N_SAMPLES, IRIS_N_FEATURES,
                         IRIS_TEST_RATIO, IRIS_SEED, &s) != 0) {
        fprintf(stderr, "Khong chia duoc du lieu Iris\n");
        return 2;
    }

    int *pred_cpu = (int *)malloc((size_t)s.n_test * sizeof(int));
    int *pred_cuda = (int *)malloc((size_t)s.n_test * sizeof(int));
    if (!pred_cpu || !pred_cuda) return 2;

    predict(&s, MODE_CPU, pred_cpu);
    predict(&s, MODE_CUDA, pred_cuda);

    double acc_cpu = kudann_score(s.y_test, pred_cpu, s.n_test);
    double acc_cuda = kudann_score(s.y_test, pred_cuda, s.n_test);
    int mismatches = 0;

    FILE *details = open_output(out_dir, "iris_predictions.csv");
    if (details) fprintf(details, "sample_id,true_label,cpu,cuda,cpu_gpu_match\n");
    for (int i = 0; i < s.n_test; ++i) {
        int match = pred_cpu[i] == pred_cuda[i];
        if (!match) mismatches++;
        if (details) {
            fprintf(details, "%d,%d,%d,%d,%d\n",
                    s.test_ids[i], s.y_test[i], pred_cpu[i], pred_cuda[i], match);
        }
    }
    if (details) fclose(details);

    FILE *summary = open_output(out_dir, "iris_summary.csv");
    if (summary) {
        fprintf(summary, "k,seed,n_train,n_test,cpu_accuracy,cuda_accuracy,cpu_gpu_mismatches,gpu\n");
        fprintf(summary, "%d,%d,%d,%d,%.4f,%.4f,%d,\"%s\"\n",
                IRIS_K, IRIS_SEED, s.n_train, s.n_test, acc_cpu, acc_cuda, mismatches, gpu_name);
        fclose(summary);
    }

    printf("Iris | k=%d | seed=%d | train=%d | test=%d\n",
           IRIS_K, IRIS_SEED, s.n_train, s.n_test);
    printf("CPU  accuracy: %.2f%%\n", acc_cpu * 100.0);
    printf("CUDA accuracy: %.2f%%\n", acc_cuda * 100.0);
    printf("CPU va CUDA trung %d/%d nhan.\n", s.n_test - mismatches, s.n_test);
    printf("Doi chieu hinh 3: %s\n",
           (acc_cpu == 1.0 && acc_cuda == 1.0) ? "cung dat 100% nhu paper."
                                               : "accuracy khac ket qua paper (100%).");
    for (int i = 0; i < s.n_test; ++i) {
        if (pred_cpu[i] != pred_cuda[i]) {
            printf("  Lech: mau %d, nhan that %d, CPU %d, CUDA %d\n",
                   s.test_ids[i], s.y_test[i], pred_cpu[i], pred_cuda[i]);
        }
    }

    free(pred_cpu);
    free(pred_cuda);
    split_free(&s);
    return mismatches ? 1 : 0;
}
