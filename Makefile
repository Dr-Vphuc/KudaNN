# Build mặc định cần nvcc (Colab/Kaggle/Linux có GPU).
# Máy không có CUDA: make CPU_ONLY=1  (chế độ CUDA sẽ chạy bằng CPU, chỉ để kiểm thử).

CC      = gcc
NVCC    ?= nvcc
OUT     ?= results
REPEATS ?= 3

# -ffp-contract=off / -fmad=false: tắt FMA để CPU và GPU tính khoảng cách giống hệt nhau
# FPFLAGS: trên x86 32 bit (ví dụ MinGW 32 bit) FPU x87 làm tròn khác SSE, nên kết quả float lệch 1 ulp;
# khi đó build với FPFLAGS="-msse2 -mfpmath=sse". Trên x86-64 đây là mặc định, không cần đặt.
FPFLAGS   ?=
CFLAGS    = -O3 -Wall -Wextra -std=c99 -ffp-contract=off $(FPFLAGS) -Iinclude
NVCCFLAGS = -O3 -fmad=false -Iinclude $(NVCC_ARCH)
LDLIBS    = -lm

# OPENMP=1: tính khoảng cách chuỗi thời gian (ED/DTW) trên CPU bằng nhiều luồng. Kết quả không đổi.
# Số luồng chọn bằng OMP_NUM_THREADS hoặc --threads của eval_ucr.
ifeq ($(OPENMP),1)
  CFLAGS += -fopenmp
  ifeq ($(CPU_ONLY),1)
    LDLIBS += -fopenmp
  else
    LDLIBS += -Xcompiler -fopenmp
  endif
endif

CORE_OBJ = src/classifier.o src/knn_cpu.o
EXP_OBJ  = src/experiment.o src/iris_data.o
TS_OBJ   = src/dtw_cpu.o src/ucr_data.o

ifeq ($(CPU_ONLY),1)
  BACKEND_OBJ = src/knn_cuda_stub.o
  TS_BACKEND  = src/ts_cuda_stub.o
  LINK        = $(CC)
else
  BACKEND_OBJ = src/knn_cuda.o
  TS_BACKEND  = src/ts_cuda.o
  LINK        = $(NVCC) $(NVCC_ARCH)
endif

BINS = kudann_demo test_known eval_iris bench test_dtw eval_ucr bench_ts

.PHONY: all test iris bench-run paper test-ts ucr bench-ts clean

all: $(BINS)

src/%.o: src/%.c include/kudann.h include/kudann_ts.h include/ts_core.h include/experiment.h
	$(CC) $(CFLAGS) -c $< -o $@

src/knn_cuda.o: src/knn_cuda.cu include/kudann.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

src/ts_cuda.o: src/ts_cuda.cu include/kudann_ts.h include/ts_core.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

kudann_demo: main.c $(CORE_OBJ) $(BACKEND_OBJ)
	$(CC) $(CFLAGS) -c main.c -o main.o
	$(LINK) main.o $(CORE_OBJ) $(BACKEND_OBJ) $(LDLIBS) -o $@

test_known: tests/test_known.c $(CORE_OBJ) $(BACKEND_OBJ)
	$(CC) $(CFLAGS) -c tests/test_known.c -o tests/test_known.o
	$(LINK) tests/test_known.o $(CORE_OBJ) $(BACKEND_OBJ) $(LDLIBS) -o $@

eval_iris: experiments/eval_iris.c $(CORE_OBJ) $(EXP_OBJ) $(BACKEND_OBJ)
	$(CC) $(CFLAGS) -c experiments/eval_iris.c -o experiments/eval_iris.o
	$(LINK) experiments/eval_iris.o $(CORE_OBJ) $(EXP_OBJ) $(BACKEND_OBJ) $(LDLIBS) -o $@

bench: experiments/bench.c $(CORE_OBJ) $(EXP_OBJ) $(BACKEND_OBJ)
	$(CC) $(CFLAGS) -c experiments/bench.c -o experiments/bench.o
	$(LINK) experiments/bench.o $(CORE_OBJ) $(EXP_OBJ) $(BACKEND_OBJ) $(LDLIBS) -o $@

test_dtw: tests/test_dtw.c $(CORE_OBJ) $(TS_OBJ) $(BACKEND_OBJ) $(TS_BACKEND)
	$(CC) $(CFLAGS) -c tests/test_dtw.c -o tests/test_dtw.o
	$(LINK) tests/test_dtw.o $(CORE_OBJ) $(TS_OBJ) $(BACKEND_OBJ) $(TS_BACKEND) $(LDLIBS) -o $@

eval_ucr: experiments/eval_ucr.c $(CORE_OBJ) $(TS_OBJ) $(EXP_OBJ) $(BACKEND_OBJ)
	$(CC) $(CFLAGS) -c experiments/eval_ucr.c -o experiments/eval_ucr.o
	$(LINK) experiments/eval_ucr.o $(CORE_OBJ) $(TS_OBJ) $(EXP_OBJ) $(BACKEND_OBJ) $(LDLIBS) -o $@

bench_ts: experiments/bench_ts.c $(CORE_OBJ) $(TS_OBJ) $(EXP_OBJ) $(BACKEND_OBJ) $(TS_BACKEND)
	$(CC) $(CFLAGS) -c experiments/bench_ts.c -o experiments/bench_ts.o
	$(LINK) experiments/bench_ts.o $(CORE_OBJ) $(TS_OBJ) $(EXP_OBJ) $(BACKEND_OBJ) $(TS_BACKEND) $(LDLIBS) -o $@

test: test_known
	./test_known

# Phần mở rộng chuỗi thời gian (UCR); dữ liệu đặt ở data/ucr/raw/UCRArchive_2018
test-ts: test_dtw
	./test_dtw

ucr: eval_ucr
	./eval_ucr --out $(OUT)/ts

# CPU 1 luồng, CPU nhiều luồng (cần OPENMP=1) và GPU hướng A; đo cả DTW và ED
bench-ts: bench_ts
	./bench_ts --out $(OUT)/ts

iris: eval_iris
	./eval_iris $(OUT)

bench-run: bench
	./bench $(REPEATS) $(OUT)

# Chạy lại toàn bộ thí nghiệm của paper
paper: test iris bench-run

clean:
	rm -f src/*.o tests/*.o experiments/*.o main.o $(BINS)
