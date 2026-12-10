/* readdata.c -- every process reads (or generates) only its own points;
 * process 0 prints a summary. A first test that MPI, matio and the data work.
 *   srun ./readdata /mnt/apps/share/pds-data/mnist.mat
 *   srun ./readdata personal <your AEM>
 * With -o file, it also writes a (wrong!) output with the right format:
 * each point's "neighbors" are the next k points.
 */
#include "knnio.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  int provided, rank, p;   /* MPI's progress thread needs MPI_THREAD_MULTIPLE */
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);
  const char *out = NULL;
  if (argc >= 4 && !strcmp(argv[argc - 2], "-o")) { out = argv[argc - 1]; argc -= 2; }
  if (argc < 2) {
    if (!rank) fprintf(stderr, "usage: %s file.mat | personal AEM  [-o out.mat]\n", argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  int64_t n, d, first, m;
  double *X;
  if (!strcmp(argv[1], "personal") && argc >= 3) {
    n = 1 << 19; d = 64;
    first = n * rank / p; m = n * (rank + 1) / p - first;
    X = personal_share(strtoull(argv[2], NULL, 10), n, d, first, m);
  } else if (read_share(argv[1], rank, p, &n, &d, &first, &m, &X))
    MPI_Abort(MPI_COMM_WORLD, 2);

  double s = 0, total;
  for (int64_t t = 0; t < d * m; t++) s += X[t];
  MPI_Reduce(&s, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0)
    printf("%s: n = %lld points in d = %lld dimensions, %d processes, %lld points each\n"
           "  sum of all coordinates %.10g; process 0: point 0 starts (%g, %g, ...)\n",
           argv[1], (long long)n, (long long)d, p, (long long)m, total, X[0], X[1]);
  if (rank == 0 && provided < MPI_THREAD_MULTIPLE)
    printf("  note: MPI gave thread level %d, not MPI_THREAD_MULTIPLE\n", provided);

  if (out && rank == 0) {
    int k = 10;
    int64_t *idx = malloc(sizeof(int64_t) * n * k);
    double *dist = malloc(sizeof(double) * n * k);
    for (int64_t i = 0; i < n; i++)
      for (int j = 0; j < k; j++) { idx[i * k + j] = (i + j + 1) % n; dist[i * k + j] = j; }
    if (!write_knn(out, n, k, idx, dist)) printf("  wrote %s (format only)\n", out);
    free(idx); free(dist);
  }
  free(X);
  MPI_Finalize();
  return 0;
}
