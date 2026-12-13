#include "knnio.h"
#include <cblas.h>
#include <float.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 10

/* Ενημερώνει τους K πλησιέστερους γείτονες ενός σημείου (κρατώντας τους ταξινομημένους) */
static inline void update_knn(double *d_row, int64_t *idx_row, double cand_dist, int64_t cand_idx) {
    /* Αν δεν είναι μικρότερη από τον 10ο γείτονα, φεύγει */
    if (cand_dist >= d_row[K - 1]) return;

    /* Εύρεση της θέσης που πρέπει να μπει, οι μεγαλύτεροι δεξιά */
    int pos = K - 1;
    while (pos > 0 && cand_dist < d_row[pos - 1]) {
        d_row[pos]   = d_row[pos - 1];
        idx_row[pos] = idx_row[pos - 1];
        pos--;
    }
    d_row[pos]   = cand_dist;
    idx_row[pos] = cand_idx;
}

int main(int argc, char **argv) {
    /* ΒΗΜΑ 1: Εκκίνηση MPI */
    int provided, rank, p;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (rank == 0 && provided < MPI_THREAD_MULTIPLE) {
        fprintf(stderr, "Warning: MPI provided thread level %d < MPI_THREAD_MULTIPLE\n", provided);
    }

    const char *out_file = NULL;
    if (argc >= 4 && !strcmp(argv[argc - 2], "-o")) {
        out_file = argv[argc - 1];
        argc -= 2;
    }
    if (argc < 2) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s <file.mat | personal <AEM>> [-o out.mat]\n", argv[0]);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ΒΗΜΑ 2: Φόρτωση δεδομένων & Δέσμευση μνήμης */
    int64_t n, d, first, m; /*n=συνολικό πλήθος σημείων ολόκληρου του dataset, d=οι διαστάσεις κάθε σημείου,
			    first=global pointer του πρώτου σημείου που στην τρέχουσα διεργασία, m=πόσα σημεία ανήκουν στην τρέχουσα διεργασία*/
    double *X_own = NULL;

    if (!strcmp(argv[1], "personal") && argc >= 3) {
        n = 1LL << 19;  // 524.288 σημεία
        d = 64;         // 64 διαστάσεις
        first = n * rank / p;
        m = n * (rank + 1) / p - first;
        X_own = personal_share(strtoull(argv[2], NULL, 10), n, d, first, m);
    } else if (read_share(argv[1], rank, p, &n, &d, &first, &m, &X_own)) {
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    //Μέγιστο πλήθος σημείων οποιασδήποτε διεργασίας (1 παραπάνω για μη ακριβή διαίρεση)
    int64_t max_m = (n + p - 1) / p;

    /* Buffers για την ανταλλαγή πακέτων σημείων */
    double *X_curr = malloc(sizeof(double) * d * max_m);
    double *X_next = malloc(sizeof(double) * d * max_m);

    /* Τετράγωνα μηκών ||x||^2 για τα σημεία της p και για τα εισερχόμενα */
    double *norm_own  = malloc(sizeof(double) * m);
    double *norm_curr = malloc(sizeof(double) * max_m);

    /* Ενδιάμεσος πίνακας αποστάσεων (m * max_m) */
    double *D = malloc(sizeof(double) * m * max_m);

    /* Πίνακες αποτελεσμάτων για τα m δικά μας σημεία (m * K) */
    double  *best_dist = malloc(sizeof(double) * m * K);
    int64_t *best_idx  = malloc(sizeof(int64_t) * m * K);

    /* Αρχικοποίηση best_dist με DBL_MAX και best_idx με -1 */
    for (int64_t i = 0; i < m * K; i++) {
        best_dist[i] = DBL_MAX;
        best_idx[i]  = -1;
    }

    /* ΒΗΜΑ 3: Έναρξη χρονομέτρου */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    /* Υπολογισμός των τετραγώνων των μηκών m σημεία της τρέχουσας διεργασίας*/
    for (int64_t i = 0; i < m; i++) {
        double sum = 0.0;
        const double *col = X_own + i * d;
        for (int64_t t = 0; t < d; t++) {
            sum += col[t] * col[t];
        }
        norm_own[i] = sum;
    }

    /* ΒΗΜΑ 4: Κεντρικός βρόχος p γύρων (MPI + BLAS) */
    int next_rank = (rank + 1) % p;
    int prev_rank = (rank - 1 + p) % p;

    /* Στον γύρο 0 δουλεύουμε πάνω αρχικά δεδομένα */
    const double *active_X = X_own;
    double t_computation = MPI_Wtime() - t_start, t_wait=0.0;

    for (int step = 0; step < p; step++) {
        /* Τα σημεία ποιας διεργασίας επεξεργαζόμαστε σε αυτόν τον γύρο */
        int src_rank      = (rank + step) % p;
        int64_t src_first = n * src_rank / p;
        int64_t src_m     = n * (src_rank + 1) / p - src_first;

        /* Α. non-blocking επικοινωνία: ξεκινάει η μεταφορά του επόμενου πακέτου
              πριν ξεκινήσουν οι υπολογισμοί, ώστε να ταξιδεύει στο παρασκήνιο */
        MPI_Request reqs[2];
        if (step < p - 1) {
            int next_src_rank  = (rank + step + 1) % p;
            int64_t next_first = n * next_src_rank / p;
            int64_t next_m     = n * (next_src_rank + 1) / p - next_first;

            MPI_Irecv(X_next, (int)(d * next_m), MPI_DOUBLE, next_rank, 0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Isend(active_X, (int)(d * src_m), MPI_DOUBLE, prev_rank, 0, MPI_COMM_WORLD, &reqs[1]);
       }

	double t0_norm=MPI_Wtime();

        /* B. Υπολογισμός μηκών (norm) y του ενεργού πακέτου */
        const double *active_norm;
        if (step == 0) {
            active_norm = norm_own;
        } else {
            for (int64_t j = 0; j < src_m; j++) {
                double sum = 0.0;
                const double *col = active_X + j * d;
                for (int64_t t = 0; t < d; t++) {
                    sum += col[t] * col[t];
                }
                norm_curr[j] = sum;
            }
            active_norm = norm_curr;
        }

	t_computation += MPI_Wtime() - t0_norm;
	double t0 = MPI_Wtime();

        /* C. BLAS */
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    (int)m, (int)src_m, (int)d,
                    -2.0, X_own, (int)d, active_X, (int)d,
                    0.0, D, (int)m);

        /* D. ενημέρωση k=10 γειτόνων */
        for (int64_t j = 0; j < src_m; j++) {
            int64_t global_j = src_first + j;
            double ny = active_norm[j];
            const double *D_col = D + j * m; // Η j-οστή στήλη του D (συνεχόμενη στη μνήμη!)

            for (int64_t i = 0; i < m; i++) {
                int64_t global_i = first + i;
                if (global_i == global_j) continue; // Αγνοούμε την απόσταση από τον εαυτό μας

                double sq_dist = norm_own[i] + ny + D_col[i];
                if (sq_dist < 0.0) sq_dist = 0.0; // Υπόδειξη εκφώνησης για σφάλματα στρογγυλοποίησης

                update_knn(best_dist + i * K, best_idx + i * K, sq_dist, global_j);
            }
        }

	t_computation += MPI_Wtime() - t0;

        /* E. MPI_WaitAll και Pointer Swap */
        if (step < p - 1) {
	    double tw0 = MPI_Wtime();
            MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
            /* Ο X_next περιέχει πλέον τα δεδομένα που μόλις έφτασαν:
               τον κάνουμε X_curr, και ο παλιός X_curr γίνεται ο νέος χώρος υποδοχής X_next */
	    t_wait += MPI_Wtime() - tw0; //Ο χρόνος που η CPU έμεινε αδρανής περιμένοντας να τελειώσει η επικοινωνία στο MPI_Waitall
            if (step == 0) {
                active_X = X_curr;
                double *tmp = X_curr; X_curr = X_next; X_next = tmp;
            } else {
                double *tmp = X_curr; X_curr = X_next; X_next = tmp;
                active_X = X_curr;
            }
        }
    }

    /* ΒΗΜΑ 5: Τέλος χρονομέτρου & τετραγωνικές ρίζες */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    /* τετραγωνική ρίζα μόνο στις k=10 τελικές αποστάσεις */
    for (int64_t i = 0; i < m * K; i++) {
        best_dist[i] = sqrt(best_dist[i]);
    }

    if (rank == 0) {
        printf("Total time: %.6f s | Compute: %.6f s | Exposed Wait: %.6f s\n", t_end - t_start, t_computation, t_wait);
    }

    /* ΒΗΜΑ 6: Συγκέντρωση στη διεργασία rank== 0 & write_knn */
    if (out_file != NULL) {
        int64_t *all_idx  = NULL;
        double  *all_dist = NULL;
        int *counts = NULL;
        int *displs = NULL;

        if (rank == 0) {
            all_idx  = malloc(sizeof(int64_t) * n * K);
            all_dist = malloc(sizeof(double)  * n * K);
            counts   = malloc(sizeof(int) * p);
            displs   = malloc(sizeof(int) * p);

            /* πόσα στοιχεία στέλνει κάθε διεργασία r και πού μπαίνουν */
            for (int r = 0; r < p; r++) {
                int64_t r_first = n * r / p;
                int64_t r_m     = n * (r + 1) / p - r_first;
                counts[r] = (int)(r_m * K);
                displs[r] = (int)(r_first * K);
            }
        }

        /* Όλες οι διεργασίες στέλνουν τα κομμάτια τους στη διεργασία 0 */
        MPI_Gatherv(best_idx,  (int)(m * K), MPI_INT64_T,
                    all_idx,   counts, displs, MPI_INT64_T, 0, MPI_COMM_WORLD);
        MPI_Gatherv(best_dist, (int)(m * K), MPI_DOUBLE,
                    all_dist,  counts, displs, MPI_DOUBLE,  0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (write_knn(out_file, n, K, all_idx, all_dist) == 0) {
                printf("Wrote output to %s\n", out_file);
            }
            free(all_idx);
            free(all_dist);
            free(counts);
            free(displs);
        }
    }

    /* ΒΗΜΑ 7: Αποδέσμευση μνήμης & τερματισμός MPI */
    free(X_own);
    free(X_curr);
    free(X_next);
    free(norm_own);
    free(norm_curr);
    free(D);
    free(best_dist);
    free(best_idx);

    MPI_Finalize();
    return 0;
}
