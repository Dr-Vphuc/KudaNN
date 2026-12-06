#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kudann_ts.h"

/* Dữ liệu thô của một file TSV: nhãn gốc và giá trị, chưa ánh xạ nhãn. */
typedef struct {
    int n;
    int length;
    int *raw_labels;
    float *X;
} RawTsv;

static void raw_free(RawTsv *raw) {
    free(raw->raw_labels);
    free(raw->X);
    raw->raw_labels = NULL;
    raw->X = NULL;
}

static char *read_whole_file(const char *path, size_t *size_out) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Không mở được %s: %s\n", path, strerror(errno));
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)size + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[got] = '\0';
    *size_out = got;
    return buf;
}

static int is_blank_line(const char *p, const char *end) {
    for (; p < end; ++p) {
        if (*p != ' ' && *p != '\t' && *p != '\r') return 0;
    }
    return 1;
}

static int parse_tsv(const char *path, RawTsv *raw) {
    memset(raw, 0, sizeof(*raw));

    size_t size = 0;
    char *buf = read_whole_file(path, &size);
    if (!buf) return 1;

    /* Đếm số dòng khác rỗng và số cột của dòng đầu */
    int rows = 0;
    int cols = 0;
    const char *p = buf;
    const char *end = buf + size;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *line_end = nl ? nl : end;
        if (!is_blank_line(p, line_end)) {
            if (rows == 0) {
                cols = 1;
                for (const char *q = p; q < line_end; ++q) {
                    if (*q == '\t') cols++;
                }
            }
            rows++;
        }
        p = nl ? nl + 1 : end;
    }
    if (rows == 0 || cols < 2) {
        fprintf(stderr, "File rỗng hoặc sai định dạng: %s\n", path);
        free(buf);
        return 1;
    }

    raw->n = rows;
    raw->length = cols - 1;
    raw->raw_labels = (int *)malloc((size_t)rows * sizeof(int));
    raw->X = (float *)malloc((size_t)rows * raw->length * sizeof(float));
    if (!raw->raw_labels || !raw->X) {
        fprintf(stderr, "Không đủ bộ nhớ khi nạp %s\n", path);
        raw_free(raw);
        free(buf);
        return 1;
    }

    int r = 0;
    p = buf;
    while (p < end && r < rows) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *line_end = nl ? nl : end;
        if (!is_blank_line(p, line_end)) {
            char *cursor = (char *)p;
            double label = strtod(cursor, &cursor);
            raw->raw_labels[r] = (int)lround(label);
            for (int t = 0; t < raw->length; ++t) {
                char *next = NULL;
                float v = strtof(cursor, &next);
                if (next == cursor || next > line_end) {
                    fprintf(stderr, "%s: dòng %d thiếu giá trị ở cột %d\n", path, r + 1, t + 2);
                    raw_free(raw);
                    free(buf);
                    return 1;
                }
                raw->X[(size_t)r * raw->length + t] = v;
                cursor = next;
            }
            r++;
        }
        p = nl ? nl + 1 : end;
    }

    free(buf);
    return 0;
}

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static int map_label(const int *sorted_unique, int n_unique, int label) {
    int lo = 0, hi = n_unique - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (sorted_unique[mid] == label) return mid;
        if (sorted_unique[mid] < label) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

int ucr_load(const char *dir, const char *name, TsDataset *train, TsDataset *test) {
    char path[1024];
    RawTsv rt, re;
    memset(train, 0, sizeof(*train));
    memset(test, 0, sizeof(*test));

    snprintf(path, sizeof(path), "%s/%s_TRAIN.tsv", dir, name);
    if (parse_tsv(path, &rt)) return 1;
    snprintf(path, sizeof(path), "%s/%s_TEST.tsv", dir, name);
    if (parse_tsv(path, &re)) {
        raw_free(&rt);
        return 1;
    }
    if (rt.length != re.length) {
        fprintf(stderr, "%s: độ dài chuỗi train (%d) khác test (%d)\n", name, rt.length, re.length);
        raw_free(&rt);
        raw_free(&re);
        return 1;
    }

    /* Tập nhãn duy nhất của train và test, sắp tăng dần */
    int total = rt.n + re.n;
    int *labels = (int *)malloc((size_t)total * sizeof(int));
    if (!labels) {
        raw_free(&rt);
        raw_free(&re);
        return 1;
    }
    memcpy(labels, rt.raw_labels, (size_t)rt.n * sizeof(int));
    memcpy(labels + rt.n, re.raw_labels, (size_t)re.n * sizeof(int));
    qsort(labels, (size_t)total, sizeof(int), cmp_int);
    int n_unique = 0;
    for (int i = 0; i < total; ++i) {
        if (i == 0 || labels[i] != labels[i - 1]) labels[n_unique++] = labels[i];
    }

    train->n = rt.n;
    train->length = rt.length;
    train->n_classes = n_unique;
    train->X = rt.X;                       /* nhận quyền sở hữu */
    train->y = rt.raw_labels;
    for (int i = 0; i < train->n; ++i) train->y[i] = map_label(labels, n_unique, train->y[i]);

    test->n = re.n;
    test->length = re.length;
    test->n_classes = n_unique;
    test->X = re.X;
    test->y = re.raw_labels;
    for (int i = 0; i < test->n; ++i) test->y[i] = map_label(labels, n_unique, test->y[i]);

    free(labels);
    return 0;
}

void ts_dataset_free(TsDataset *ds) {
    free(ds->X);
    free(ds->y);
    ds->X = NULL;
    ds->y = NULL;
    ds->n = 0;
}
