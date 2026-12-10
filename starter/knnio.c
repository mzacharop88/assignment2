/* knnio.c -- see knnio.h. */
#include "knnio.h"
#include <matio.h>
#include <stdio.h>
#include <stdlib.h>

int read_share(const char *file, int rank, int p, int64_t *n, int64_t *d,
               int64_t *first, int64_t *m, double **X) {
  mat_t *f = Mat_Open(file, MAT_ACC_RDONLY);
  if (!f) { fprintf(stderr, "cannot open %s\n", file); return -1; }
  matvar_t *v = Mat_VarReadInfo(f, "X");             /* sizes only, no data */
  if (!v || v->rank != 2 || v->class_type != MAT_C_DOUBLE) {
    fprintf(stderr, "%s: X is not a real d x n matrix of doubles\n", file);
    if (v) Mat_VarFree(v);
    Mat_Close(f); return -1;
  }
  *d = (int64_t)v->dims[0];
  *n = (int64_t)v->dims[1];
  *first = *n * rank / p;
  *m = *n * (rank + 1) / p - *first;
  *X = malloc(sizeof(double) * *d * *m);
  int start[2] = {0, (int)*first}, stride[2] = {1, 1}, edge[2] = {(int)*d, (int)*m};
  int err = !*X || Mat_VarReadData(f, v, *X, start, stride, edge);
  if (err) { fprintf(stderr, "%s: cannot read columns %lld..%lld of X\n", file,
                     (long long)*first, (long long)(*first + *m - 1)); free(*X); *X = NULL; }
  Mat_VarFree(v);
  Mat_Close(f);
  return err ? -1 : 0;
}

static uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

double *personal_share(uint64_t aem, int64_t n, int64_t d, int64_t first, int64_t m) {
  (void)n;
  uint64_t key = splitmix64(aem);
  double *X = malloc(sizeof(double) * d * m);
  for (int64_t i = 0; i < m; i++)
    for (int64_t j = 0; j < d; j++)
      X[i * d + j] = (splitmix64(key + (uint64_t)(first + i) * d + j) >> 11) * 0x1.0p-53;
  return X;
}

int write_knn(const char *file, int64_t n, int k, const int64_t *idx, const double *dist) {
  /* MATLAB stores n x k column by column: entry (i, j) at j*n + i */
  double *I = malloc(sizeof(double) * n * k), *D = malloc(sizeof(double) * n * k);
  if (!I || !D) { free(I); free(D); fprintf(stderr, "write_knn: out of memory\n"); return -1; }
  for (int64_t i = 0; i < n; i++)
    for (int j = 0; j < k; j++) {
      I[(int64_t)j * n + i] = (double)(idx[i * k + j] + 1);
      D[(int64_t)j * n + i] = dist[i * k + j];
    }
  mat_t *f = Mat_CreateVer(file, NULL, MAT_FT_MAT73);
  if (!f) { fprintf(stderr, "cannot create %s\n", file); free(I); free(D); return -1; }
  size_t dims[2] = {(size_t)n, (size_t)k};
  matvar_t *vi = Mat_VarCreate("idx", MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, I, MAT_F_DONT_COPY_DATA);
  matvar_t *vd = Mat_VarCreate("dist", MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, D, MAT_F_DONT_COPY_DATA);
  int err = !vi || !vd || Mat_VarWrite(f, vi, MAT_COMPRESSION_NONE) ||
            Mat_VarWrite(f, vd, MAT_COMPRESSION_NONE);
  if (err) fprintf(stderr, "%s: cannot write idx and dist\n", file);
  Mat_VarFree(vi); Mat_VarFree(vd);
  Mat_Close(f);
  free(I); free(D);
  return err ? -1 : 0;
}
