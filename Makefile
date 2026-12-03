# Build mặc định cần nvcc (Colab/Kaggle/Linux có GPU).
# Máy không có CUDA: make CPU_ONLY=1  (chế độ CUDA sẽ chạy bằng CPU, chỉ để kiểm thử).

CC      = gcc
NVCC    ?= nvcc
OUT     ?= results
REPEATS ?= 3

# -ffp-contract=off / -fmad=false: tắt FMA để CPU và GPU tính khoảng cách giống hệt nhau
CFLAGS    = -O3 -Wall -Wextra -std=c99 -ffp-contract=off -Iinclude
NVCCFLAGS = -O3 -fmad=false -Iinclude $(NVCC_ARCH)
LDLIBS    = -lm

CORE_OBJ = src/classifier.o src/knn_cpu.o
EXP_OBJ  = src/experiment.o src/iris_data.o

ifeq ($(CPU_ONLY),1)
  BACKEND_OBJ = src/knn_cuda_stub.o
  LINK        = $(CC)
else
  BACKEND_OBJ = src/knn_cuda.o
  LINK        = $(NVCC) $(NVCC_ARCH)
endif

BINS = kudann_demo test_known eval_iris bench

.PHONY: all test iris bench-run paper clean

all: $(BINS)

src/%.o: src/%.c include/kudann.h include/experiment.h
	$(CC) $(CFLAGS) -c $< -o $@

src/knn_cuda.o: src/knn_cuda.cu include/kudann.h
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

test: test_known
	./test_known

iris: eval_iris
	./eval_iris $(OUT)

bench-run: bench
	./bench $(REPEATS) $(OUT)

# Chạy lại toàn bộ thí nghiệm của paper
paper: test iris bench-run

clean:
	rm -f src/*.o tests/*.o experiments/*.o main.o $(BINS)
