#include "../include/mat.h"
#include <assert.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <immintrin.h>

#define MC 72
#define NC 2048
#define KC 256
#define NR 16
#define MR 6

static void pack_A_6xK(int mb, int kb, const float* restrict A, int lda,
                        float* restrict Ap) {
  int idx = 0;
  for (int i = 0; i < mb; i += MR) {
    int rows = (i + MR <= mb) ? MR : (mb - i);
    for (int p = 0; p < kb; p++) {
      for (int r = 0; r < rows; r++) {
        Ap[idx++] = A[(i + r) * lda + p];
      }
      for (int r = rows; r < MR; r++) {
        Ap[idx++] = 0.0f;
      }
    }
  }
}

static void pack_B_Kx16(int kb, int nb, const float* restrict B, int ldb,
                        float* restrict Bp) {
  int idx = 0;
  for (int j = 0; j < nb; j += NR) {
    int cols = (j + NR <= nb) ? NR : (nb - j);
    for (int p = 0; p < kb; p++) {
      for (int c = 0; c < cols; c++) {
        Bp[idx++] = B[p * ldb + j + c];
      }
      for (int c = cols; c < NR; c++) {
        Bp[idx++] = 0.0f;
      }
    }
  }
}

static inline void kernel_6x16_packed(int k,
                                      const float* restrict Ap,
                                      const float* restrict Bp,
                                      float* restrict C, int ldc) {
  __m256 c[6][2];
  
  for (int r = 0; r < 6; r++) {
    c[r][0] = _mm256_loadu_ps(&C[r * ldc]);     // load 8 floats from C
    c[r][1] = _mm256_loadu_ps(&C[r * ldc + 8]); // load next 8 floats from C
  }

  int p = 0;
  for (; p + 3 < k; p += 4) {
    for (int u = 0; u < 4; u++) {
      __m256 b0 = _mm256_loadu_ps(Bp);     // load 8 floats from B
      __m256 b1 = _mm256_loadu_ps(Bp + 8); // load next 8 floats from B

      for (int r = 0; r < 6; r++) {
        __m256 a = _mm256_broadcast_ss(Ap + r);    // copy 1 float from A into all 8
        c[r][0] = _mm256_fmadd_ps(a, b0, c[r][0]); // c = a * b0 + c
        c[r][1] = _mm256_fmadd_ps(a, b1, c[r][1]); // c = a * b1 + c
      }

      Ap += MR;
      Bp += NR;
    }
  }

  // Cleanup for left k steps (k % 4 rows B/col A)
  for (; p < k; p++) {
    __m256 b0 = _mm256_loadu_ps(Bp);     // load 8 floats from B
    __m256 b1 = _mm256_loadu_ps(Bp + 8); // load next 8 floats from B
    for (int r = 0; r < 6; r++) {
      __m256 a = _mm256_broadcast_ss(Ap + r);    // copy 1 float from A into all 8
      c[r][0] = _mm256_fmadd_ps(a, b0, c[r][0]); // c = a * b0 + c
      c[r][1] = _mm256_fmadd_ps(a, b1, c[r][1]); // c = a * b1 + c
    }

    Ap += MR;
    Bp += NR;
  }
  
  for (int r = 0; r < 6; r++) {
    _mm256_storeu_ps(&C[r * ldc], c[r][0]);     // store the 8 floats back in C
    _mm256_storeu_ps(&C[r * ldc + 8], c[r][1]); // store the next 8 floats back in C
  }
}

static inline void kernel_6x8_packed(int k,
                                     const float* restrict Ap,
                                     const float* restrict Bp,
                                     float* restrict C, int ldc) {
  __m256 c[6];

  for (int r = 0; r < 6; r++) {
    c[r] = _mm256_loadu_ps(&C[r * ldc]);  // load 8 floats from C
  }

  for (int p = 0; p < k; p++) {
    __m256 b = _mm256_loadu_ps(Bp); // load 8 floats from B
    for (int r = 0; r < 6; r++) {
      __m256 a = _mm256_broadcast_ss(Ap + r); // copy 1 float from A into all 8
      c[r] = _mm256_fmadd_ps(a, b, c[r]);     // c = a * b + c
    }
    Ap += MR;
    Bp += NR;
  }
  
  for (int r = 0; r < 6; r++) {
    _mm256_storeu_ps(&C[r * ldc], c[r]); // store the 8 floats back in C
  }
}

static inline void kernel_1x16_packed(int k,
                                     const float* restrict Ap_row,
                                     const float* restrict Bp,
                                     float* restrict C) {
  __m256 c0 = _mm256_loadu_ps(C);     // load 8 floats from C
  __m256 c1 = _mm256_loadu_ps(C + 8); // load next 8 floats from C
  
  for (int p = 0; p < k; p++) {
    __m256 a  = _mm256_broadcast_ss(Ap_row); // copy 1 float from A into all 8
    __m256 b0 = _mm256_loadu_ps(Bp);         // load 8 floats from B
    __m256 b1 = _mm256_loadu_ps(Bp + 8);     // load next 8 floats from B
    c0 = _mm256_fmadd_ps(a, b0, c0);         // c0 = a * b0 + c0
    c1 = _mm256_fmadd_ps(a, b1, c1);         // c1 = a * b1 + c1
    Ap_row += MR;
    Bp += NR;
  }

  _mm256_storeu_ps(C, c0);     // store the 8 floats back in C
  _mm256_storeu_ps(C + 8, c1); // store next the 8 floats back in C
}

static inline void kernel_1x8_packed(int k,
                                     const float* restrict Ap_row,
                                     const float* restrict Bp,
                                     float* restrict C) {
  __m256 c = _mm256_loadu_ps(C); // load 8 floats from C
  
  for (int p = 0; p < k; p++) {
    __m256 a = _mm256_broadcast_ss(Ap_row); // copy 1 float from A into all 8
    __m256 b = _mm256_loadu_ps(Bp);         // load 8 floats from B
    c = _mm256_fmadd_ps(a, b, c);           // c = a * b + c
    Ap_row += MR;
    Bp += NR;
  }

  _mm256_storeu_ps(C, c); // store the 8 floats back in C
}

static void mat_mul_small(int m, int n, int k,
                          const float* restrict Ap,
                          const float* restrict Bp,
                          float* restrict C, int ldc) {
  int i = 0;

  // Blocks of 6 rows
  for (; i + MR - 1 < m; i += MR) {
    const float* Ap_panel = Ap + (i / MR) * (MR * k);
    
    int j = 0;
    for (; j + NR - 1 < n; j += NR) {
      const float* Bp_panel = Bp + (j / NR) * (NR * k);
      kernel_6x16_packed(k, Ap_panel, Bp_panel, &C[i * ldc + j], ldc);
    }

    // Remaining n % 16 columns
    if (j < n) {
      int j_panel_base = j;
      const float* Bp_panel = Bp + (j_panel_base / NR) * (NR * k);

      if (j + 7 < n) {
        kernel_6x8_packed(k, Ap_panel, Bp_panel, &C[i * ldc + j], ldc);
        j += 8;
      }
      
      // Scalar tail columns (n % 8)
      for (; j < n; j++) {
        int col_in_panel = j - j_panel_base;
        for (int r = 0; r < 6; r++) {
          float acc = C[(i + r) * ldc + j];
          for (int p = 0; p < k; p++) {
            acc += Ap_panel[p * MR + r] * Bp_panel[p * NR + col_in_panel];
          }
          C[(i + r) * ldc + j] = acc;
        }
      }
    }
  }

  // Rows left (m % 6)
  if (i < m) {
    const float* Ap_panel = Ap + (i / MR) * (MR * k);

    for (int r = 0; r < (m - i); r++) {
      int row_idx = r + i;

      int j = 0;
      for (; j + NR - 1 < n; j += NR) {
        const float* Bp_panel = Bp + (j / NR) * (NR * k);
        kernel_1x16_packed(k, Ap_panel + r, Bp_panel, &C[row_idx * ldc + j]);
      }

      if (j < n) {
        int j_panel_base = j;
        const float* Bp_panel = Bp + (j_panel_base / NR) * (NR * k);

        if (j + 7 < n) {
          kernel_1x8_packed(k, Ap_panel + r, Bp_panel, &C[row_idx * ldc + j]);
          j+= 8;
        }

        for (; j < n; j++) {
          int col_in_panel = j - j_panel_base;
          float acc = C[row_idx * ldc + j];
          for (int p = 0; p < k; p++) {
            acc += Ap_panel[p * MR + r] * Bp_panel[p * NR + col_in_panel];
          }
          C[row_idx * ldc + j] = acc;
        }
      }
    }
  }
}

static void mat_mul_core(int m, int n, int k,
                         const float* restrict A, int lda,
                         const float* restrict B, int ldb,
                         float* restrict C, int ldc, bool zero) {
  assert(m > 0 && n > 0 && k > 0);

  if (zero) {
    #pragma omp parallel for schedule(static) if ((size_t)m * n > 128 * 128)
    for (int i = 0; i < m; i++) {
      memset(&C[i * ldc], 0, (size_t)n * sizeof(float));
    }
  }

  size_t ap_cap = (((size_t)MC + MR - 1) / MR) * (size_t)MR * (size_t)KC;
  size_t bp_cap = (((size_t)NC + NR - 1) / NR) * (size_t)NR * (size_t)KC;

  size_t ap_bytes = ((ap_cap * sizeof(float) + 31u) / 32u) * 32u;
  size_t bp_bytes = ((bp_cap * sizeof(float) + 31u) / 32u) * 32u;

  bool use_omp = ((size_t)m * (size_t)n * (size_t)k > (128u * 128u * 128u));

  // One Bp block shared by all threads.
  float* Bp = (float*)aligned_alloc(32, bp_bytes);
  assert(Bp != NULL);

  #pragma omp parallel if (use_omp)
  {
    // Private Ap block per thread.
    float* Ap = (float*)aligned_alloc(32, ap_bytes);
    assert(Ap != NULL);

    for (int j0 = 0; j0 < n; j0 += NC) {
      const int nb = (j0 + NC <= n) ? NC : (n - j0);

      for (int p0 = 0; p0 < k; p0 += KC) {
        const int kb = (p0 + KC <= k) ? KC : (k - p0);

        // All threads are packing B
        #pragma omp for schedule(static) nowait
        for (int jj = 0; jj < nb; jj += NR) {
          const int cols = (jj + NR <= nb) ? NR : (nb - jj);
          pack_B_Kx16(kb, cols, &B[(size_t)p0 * ldb + j0 + jj], ldb,
                      Bp + (size_t)(jj / NR) * NR * kb);
        }
        #pragma omp barrier // Wait for the work Bp to be done

        // Each thread packes is own A
        #pragma omp for schedule(dynamic, 1) nowait
        for (int i0 = 0; i0 < m; i0 += MC) {
          const int mb = (i0 + MC <= m) ? MC : (m - i0);

          pack_A_6xK(mb, kb, &A[(size_t)i0 * lda + p0], lda, Ap);
          mat_mul_small(mb, nb, kb, Ap, Bp, &C[(size_t)i0 * ldc + j0], ldc);
        }
        #pragma omp barrier // Wait for the work Bp to be done
      }
    }

    free(Ap);
  }

  free(Bp);
}

void mat_mul(int m, int n, int k,
             const float* restrict A, int lda,
             const float* restrict B, int ldb,
             float* restrict C, int ldc) {
  mat_mul_core(m, n, k, A, lda, B, ldb, C, ldc, false);
}

void mat_mul_set(int m, int n, int k,
                 const float* restrict A, int lda,
                 const float* restrict B, int ldb,
                 float* restrict C, int ldc) {
  mat_mul_core(m, n, k, A, lda, B, ldb, C, ldc, true);
}
