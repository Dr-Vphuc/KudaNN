/*
 * Kiểm thử với đáp án biết trước, chạy cho cả chế độ CPU và CUDA.
 * Trả về 0 nếu mọi ca đều đúng, 1 nếu có ca sai.
 */
#include <stdio.h>
#include "kudann.h"

typedef struct {
    const char *name;
    const float *X_train;
    const int *y_train;
    int n_train;
    const float *X_test;
    int n_test;
    int n_features;
    int k;
    const int *expected;
} TestCase;

/* Bộ dữ liệu trong notebook: hai cụm trên trục hoành */
static const float LINE_X[] = { 0, 0,  2, 0,  5, 0,  9, 0 };
static const int   LINE_Y[] = { 0, 0, 1, 1 };
static const float LINE_Q[] = { 1.5f, 0,  8, 0 };
static const int   LINE_EXPECTED[] = { 0, 1 };

/* Hai điểm train cách đều điểm cần dự đoán: điểm có chỉ số nhỏ hơn thắng */
static const float TIE_X[] = { -1, 1 };
static const int   TIE_Y_A[] = { 0, 1 };
static const int   TIE_Y_B[] = { 1, 0 };
static const float TIE_Q[] = { 0 };
static const int   TIE_EXPECTED_A[] = { 0 };
static const int   TIE_EXPECTED_B[] = { 1 };

/* Bỏ phiếu hòa 1-1: nhãn của láng giềng gần hơn thắng */
static const float VOTE_X[] = { 0, 1, 3 };
static const int   VOTE_Y[] = { 2, 1, 1 };
static const float VOTE_Q[] = { 0.4f };
static const int   VOTE_EXPECTED[] = { 2 };

static int run_case(const TestCase *tc, KudaNNMode mode) {
    int preds[8];
    KudaNNClassifier clf;
    kudann_init(&clf, tc->k, mode, 256);
    kudann_fit(&clf, tc->X_train, tc->y_train, tc->n_train, tc->n_features);
    kudann_predict(&clf, tc->X_test, tc->n_test, preds);
    kudann_free(&clf);

    int failures = 0;
    for (int q = 0; q < tc->n_test; ++q) {
        int ok = preds[q] == tc->expected[q];
        printf("%-4s | %-28s | k=%d | query %d | expected %d | predicted %d | %s\n",
               mode == MODE_CUDA ? "CUDA" : "CPU", tc->name, tc->k, q,
               tc->expected[q], preds[q], ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }
    return failures;
}

int main(void) {
    const TestCase cases[] = {
        { "hai cum, k=1",              LINE_X, LINE_Y, 4, LINE_Q, 2, 2, 1, LINE_EXPECTED },
        { "hai cum, k=3",              LINE_X, LINE_Y, 4, LINE_Q, 2, 2, 3, LINE_EXPECTED },
        { "k lon hon so mau train",    LINE_X, LINE_Y, 4, LINE_Q, 2, 2, 5, LINE_EXPECTED },
        { "cach deu, chi so nho thang", TIE_X, TIE_Y_A, 2, TIE_Q, 1, 1, 1, TIE_EXPECTED_A },
        { "cach deu, doi nhan",        TIE_X, TIE_Y_B, 2, TIE_Q, 1, 1, 1, TIE_EXPECTED_B },
        { "phieu hoa, gan hon thang",  VOTE_X, VOTE_Y, 3, VOTE_Q, 1, 1, 2, VOTE_EXPECTED },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

    if (!kudann_cuda_available()) {
        printf("Luu y: khong co GPU CUDA, che do CUDA dang chay bang CPU.\n");
    }

    int failures = 0;
    for (int c = 0; c < n_cases; ++c) {
        failures += run_case(&cases[c], MODE_CPU);
        failures += run_case(&cases[c], MODE_CUDA);
    }

    if (failures) {
        printf("\n%d ca sai.\n", failures);
        return 1;
    }
    printf("\nTat ca cac ca deu dung.\n");
    return 0;
}
