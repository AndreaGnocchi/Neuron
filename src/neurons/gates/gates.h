#ifndef GATES_H
#define GATES_H

#include <stdio.h>

static void mat_print_gate(const float* X, const float* A2, const float* Y,
                           int batch_size, int input_dim, const char* gate) {
  printf("\nResult:\n");
  for (int i = 0; i < batch_size; i++) {
    printf("  %.0f %s %.0f = %.4f (target: %.0f)\n",
           X[i * input_dim + 0],
           gate,
           X[i * input_dim + 1],
           A2[i],
           Y[i]);
  }
}

#endif // GATES_H
