/* knnio.h -- input and output for Homework 2, with matio (MAT v7.3, HDF5).
 *
 * Points are stored column by column: point i is x[i*d .. i*d+d-1].
 * Process `rank` of `p` keeps the points first .. first+m-1, with
 *   first = n*rank/p,  m = n*(rank+1)/p - first.
 *
 *   double *X; int64_t n, d, first, m;
 *   read_share("/mnt/apps/share/pds-data/mnist.mat", rank, p, &n, &d, &first, &m, &X);
 *   X = personal_share(aem, n, d, first, m);         // your own data set
 *   write_knn("knn-mnist.mat", n, k, idx, dist);     // one process, all n points
 */
#ifndef HW2_KNNIO_H
#define HW2_KNNIO_H
#include <stdint.h>

/* this process's share of the points of X (d x n) in a .mat file; reads
 * only its own columns. Returns 0, or -1 on an error (message printed). */
int read_share(const char *file, int rank, int p, int64_t *n, int64_t *d,
               int64_t *first, int64_t *m, double **X);

/* points first .. first+m-1 of your personal data set (seed: your AEM) */
double *personal_share(uint64_t aem, int64_t n, int64_t d, int64_t first, int64_t m);

/* the output file: idx and dist, n x k. Neighbors of point i (0-based) are
 * idx[i*k .. i*k+k-1], 0-based, in increasing distance; dist likewise.
 * The file holds them 1-based, as MATLAB expects. Returns 0 or -1. */
int write_knn(const char *file, int64_t n, int k, const int64_t *idx, const double *dist);

#endif
