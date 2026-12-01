#include "../include/mat.h"
#include "../src/rng.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAT_SIZE 4096
#define RUNS 10

int main(void) {
  const int m = MAT_SIZE;
  const int n = MAT_SIZE;
  const int k = MAT_SIZE;
  const int lda = k;
  const int ldb = n;
  const int ldc = n;

  const size_t elems_a = (size_t)m * (size_t)lda;
  const size_t elems_b = (size_t)k * (size_t)ldb;
  const size_t elems_c = (size_t)m * (size_t)ldc;

  float* mat_data = malloc((elems_a + elems_b + elems_c) * sizeof(*mat_data));
  if (!mat_data) {
    perror("malloc");
    return 1;
  }

  float* A = mat_data;
  float* B = mat_data + elems_a;
  float* C = mat_data + elems_a + elems_b;

  fill_random(A, elems_a);
  fill_random(B, elems_b);

  memset(C, 0, elems_c * sizeof(*C));

  double best = 0.0;
  double total = 0.0;
  for (int run = 0; run < RUNS; run++) {
    memset(C, 0, elems_c * sizeof(*C));

    const double start = omp_get_wtime();
    mat_mul(m, n, k, A, lda, B, ldb, C, ldc);
    const double elapsed = omp_get_wtime() - start;

    total += elapsed;
    if (run == 0 || elapsed < best)
      best = elapsed;
    printf("run %2d: %.4f s\n", run + 1, elapsed);
  }

  const double avg = total / (double)RUNS;
  const double flops = 2.0 * (double)m * (double)n * (double)k;
  printf("best:   %.4f s  (%.1f GFLOP/s)\n", best, flops / best / 1e9);
  printf("avg:    %.4f s  (%.1f GFLOP/s)\n", avg, flops / avg / 1e9);

  volatile float sink = C[0];
  (void)sink;

  free(mat_data);
  return 0;
}
