#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "experiment.h"

#ifdef _WIN32
#include <direct.h>
#endif

void rng_seed(KudaRng *rng, uint64_t seed) {
    rng->state = seed;
}

uint64_t rng_next(KudaRng *rng) {
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double rng_uniform(KudaRng *rng) {
    return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

double rng_normal(KudaRng *rng) {
    /* Box-Muller; u1 thuộc (0, 1] để tránh log(0) */
    double u1 = 1.0 - rng_uniform(rng);
    double u2 = rng_uniform(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int rng_below(KudaRng *rng, int bound) {
    return (int)(rng_uniform(rng) * bound);
}

int make_synthetic(int n_samples, int n_features, int n_informative, int n_classes,
                   uint64_t seed, float *X, int *y) {
    if (n_samples <= 0 || n_classes <= 0 || n_informative <= 0 ||
        n_informative > n_features || n_informative >= 31 ||
        n_classes > (1 << n_informative)) {
        return -1;
    }

    KudaRng rng;
    rng_seed(&rng, seed);

    /* Mỗi lớp lấy một đỉnh khác nhau của siêu lập phương làm tâm cụm */
    unsigned int *vertices = (unsigned int *)malloc((size_t)n_classes * sizeof(unsigned int));
    if (!vertices) return -1;
    for (int c = 0; c < n_classes; ++c) {
        int unique;
        do {
            vertices[c] = (unsigned int)rng_below(&rng, 1 << n_informative);
            unique = 1;
            for (int prev = 0; prev < c; ++prev) {
                if (vertices[prev] == vertices[c]) unique = 0;
            }
        } while (!unique);
    }

    for (int i = 0; i < n_samples; ++i) {
        int cls = i % n_classes;
        y[i] = cls;
        float *row = X + (size_t)i * n_features;
        for (int f = 0; f < n_features; ++f) {
            double value = rng_normal(&rng);
            if (f < n_informative) {
                value += ((vertices[cls] >> f) & 1u) ? 1.0 : -1.0;
            }
            row[f] = (float)value;
        }
    }

    free(vertices);
    return 0;
}

int train_test_split(const float *X, const int *y, int n, int n_features,
                     double test_ratio, uint64_t seed, DataSplit *out) {
    memset(out, 0, sizeof(*out));
    int n_test = (int)ceil(test_ratio * n);
    if (n <= 1 || n_test <= 0 || n_test >= n) return -1;

    int *order = (int *)malloc((size_t)n * sizeof(int));
    if (!order) return -1;
    for (int i = 0; i < n; ++i) order[i] = i;

    /* Fisher-Yates */
    KudaRng rng;
    rng_seed(&rng, seed);
    for (int i = n - 1; i > 0; --i) {
        int j = rng_below(&rng, i + 1);
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }

    out->n_features = n_features;
    out->n_test = n_test;
    out->n_train = n - n_test;
    out->X_train = (float *)malloc((size_t)out->n_train * n_features * sizeof(float));
    out->y_train = (int *)malloc((size_t)out->n_train * sizeof(int));
    out->train_ids = (int *)malloc((size_t)out->n_train * sizeof(int));
    out->X_test = (float *)malloc((size_t)n_test * n_features * sizeof(float));
    out->y_test = (int *)malloc((size_t)n_test * sizeof(int));
    out->test_ids = (int *)malloc((size_t)n_test * sizeof(int));

    if (!out->X_train || !out->y_train || !out->train_ids ||
        !out->X_test || !out->y_test || !out->test_ids) {
        free(order);
        split_free(out);
        return -1;
    }

    size_t row_bytes = (size_t)n_features * sizeof(float);
    for (int i = 0; i < n_test; ++i) {
        int src = order[i];
        out->test_ids[i] = src;
        out->y_test[i] = y[src];
        memcpy(out->X_test + (size_t)i * n_features, X + (size_t)src * n_features, row_bytes);
    }
    for (int i = 0; i < out->n_train; ++i) {
        int src = order[n_test + i];
        out->train_ids[i] = src;
        out->y_train[i] = y[src];
        memcpy(out->X_train + (size_t)i * n_features, X + (size_t)src * n_features, row_bytes);
    }

    free(order);
    return 0;
}

void split_free(DataSplit *split) {
    free(split->X_train);
    free(split->y_train);
    free(split->train_ids);
    free(split->X_test);
    free(split->y_test);
    free(split->test_ids);
    memset(split, 0, sizeof(*split));
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

double median(double *values, int n) {
    if (n <= 0) return 0.0;
    qsort(values, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

int ensure_dir(const char *path) {
#ifdef _WIN32
    int rc = _mkdir(path);
#else
    int rc = mkdir(path, 0755);
#endif
    return (rc == 0 || errno == EEXIST) ? 0 : -1;
}
