#include "knnio.h"
#include <cblas.h>
#include <float.h>
#include <math.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 10

/* Δομή (απόσταση, δείκτης) ώστε να περνούν μαζί στο MPI_Reduce */
typedef struct {
    double  dist;
    int64_t idx;
} Neighbor;

/* Ενημερώνει τη λίστα K=10 γειτόνων ενός σημείου σε struct */
static inline void update_knn(Neighbor *row, double cand_dist, int64_t cand_idx) {
    if (cand_dist >= row[K - 1].dist) return;

    int pos = K - 1;
    while (pos > 0 && cand_dist < row[pos - 1].dist) {
        row[pos] = row[pos - 1];
        pos--;
    }
    row[pos].dist = cand_dist;
    row[pos].idx  = cand_idx;
}

/* MPI_Op για το MPI_Reduce: συγχώνευση ανά σημείο δύο ταξινομημένων λιστών K=10 γειτόνων κρατώντας τους καλύτερους */
void merge_knn_op(void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)datatype; // Αποφυγή compiler warning για αχρησιμοποίητο όρισμα
    Neighbor *in    = (Neighbor *)invec;
    Neighbor *inout = (Neighbor *)inoutvec;

    /* len=συνολικό πλήθος στοιχείων Neighbor (n * K), offset ανά K στοιχεία (μία 10άδα γειτόνων για κάθε σημείο) */
    int total_elements = *len;
    for (int offset = 0; offset < total_elements; offset += K) {
        Neighbor merged[K];
        int i = 0, j = 0;

        /* merge δύο ταξινομημένων πινάκων για τα K μικρότερα */
        for (int m = 0; m < K; m++) {
            if (in[offset + i].dist <= inout[offset + j].dist) {
                merged[m] = in[offset + i];
                i++;
            } else {
                merged[m] = inout[offset + j];
                j++;
            }
        }

        /* Αποθήκευση της συγχωνευμένης 10άδας πίσω στον inout */
        memcpy(&inout[offset], merged, sizeof(Neighbor) * K);
    }
}
int main(int argc, char **argv) {
    /* ΒΗΜΑ 2: Εκκίνηση MPI - Φόρτωση δεδομένων & δέσμευση μνήμης */
    int provided, rank, p;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (rank == 0 && provided < MPI_THREAD_MULTIPLE) {
        fprintf(stderr, "Warning: MPI provided thread level %d < MPI_THREAD_MULTIPLE\n", provided);
    }

    /* Δηλώνουμε στο MPI τη δομή Neighbor */
    MPI_Datatype mpi_neighbor_type;
    int blocklengths[2] = {1, 1};
    MPI_Aint displacements[2] = {
        offsetof(Neighbor, dist),
        offsetof(Neighbor, idx)
    };
    MPI_Datatype types[2] = {MPI_DOUBLE, MPI_INT64_T};

    MPI_Type_create_struct(2, blocklengths, displacements, types, &mpi_neighbor_type);
    MPI_Type_commit(&mpi_neighbor_type);

    /* Δηλώνουμε στο MPI την πράξη συγχώνευσης merge_knn_op */
    MPI_Op mpi_merge_op;
    MPI_Op_create(merge_knn_op, 1, &mpi_merge_op); // 1 = αντιμεταθετική (commutative)

    /* Ανάγνωση ορισμάτων γραμμής εντολών */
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


    int64_t n, d, first, m;
    double *X_own = NULL;

    if (!strcmp(argv[1], "personal") && argc >= 3) {
        n = 1LL << 19;
        d = 64;
        first = n * rank / p;
        m = n * (rank + 1) / p - first;
        X_own = personal_share(strtoull(argv[2], NULL, 10), n, d, first, m);
    } else if (read_share(argv[1], rank, p, &n, &d, &first, &m, &X_own)) {
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    int64_t max_m = (n + p - 1) / p;

    /* Buffers ανταλλαγής πακέτων & υπολογισμού BLAS */
    double *X_curr    = malloc(sizeof(double) * d * max_m);
    double *X_next    = malloc(sizeof(double) * d * max_m);
    double *norm_own  = malloc(sizeof(double) * m);
    double *norm_curr = malloc(sizeof(double) * max_m);
    double *D         = malloc(sizeof(double) * m * max_m);

    /* Διαφορά με Μέρος 1: κρατάμε τοπικούς υποψηφίους για όλα τα n σημεία (n * K) */
    Neighbor *local_knn = malloc(sizeof(Neighbor) * n * K);

    if (!X_curr || !X_next || !norm_own || !norm_curr || !D || !local_knn) {
        fprintf(stderr, "Rank %d: Out of memory!\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    /* Αρχικοποίηση όλων των n * K θέσεων με DBL_MAX και δείκτη -1 */
    for (int64_t i = 0; i < n * K; i++) {
        local_knn[i].dist = DBL_MAX;
        local_knn[i].idx  = -1;
    }
    /* ΒΗΜΑ 3: Έναρξη χρονομέτρου & Συμμετρικός βρόχος (p/2 + 1 γύροι) */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    /* Υπολογισμός norm x για τα m σημεία της τρέχουσας διεργασίας */
    for (int64_t i = 0; i < m; i++) {
        double sum = 0.0;
        const double *col = X_own + i * d;
        for (int64_t t = 0; t < d; t++) {
            sum += col[t] * col[t];
        }
        norm_own[i] = sum;
    }

    int next_rank = (rank + 1) % p;
    int prev_rank = (rank - 1 + p) % p;
    int half_p    = p / 2;

    const double *active_X = X_own;

    for (int step = 0; step <= half_p; step++) {
        int src_rank      = (rank + step) % p;
        int64_t src_first = n * src_rank / p;
        int64_t src_m     = n * (src_rank + 1) / p - src_first;

        /* Α. Εκκίνηση (ασύγχρονα) της επόμενης μεταφοράς (εκτός από τελευταίο γύρο) */
        MPI_Request reqs[2];
        if (step < half_p) {
            int next_src_rank  = (rank + step + 1) % p;
            int64_t next_first = n * next_src_rank / p;
            int64_t next_m     = n * (next_src_rank + 1) / p - next_first;

            MPI_Irecv(X_next, (int)(d * next_m), MPI_DOUBLE, next_rank, 0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Isend(active_X, (int)(d * src_m), MPI_DOUBLE, prev_rank, 0, MPI_COMM_WORLD, &reqs[1]);
        }

        /* Έλεγχος: αν το p είναι άρτιο και είμαστε στον μεσαίο γύρο (step == p/2),
           υπολογίζουν μόνο οι διεργασίες με rank < p/2 */
        int do_compute = 1;
        if (p % 2 == 0 && step == half_p && rank >= half_p) {
            do_compute = 0;
        }

        if (do_compute) {
            /* Β. Υπολογισμός norm y του ενεργού πακέτου */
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

            /* C. BLAS */
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        (int)m, (int)src_m, (int)d,
                        -2.0, X_own, (int)d, active_X, (int)d,
                        0.0, D, (int)m);

            /* D. Συμμετρική ενημέρωση γειτόνων */
            if (step == 0) {
                /* Μόνο το άνω τρίγωνο (j > i) και διπλή ενημέρωση */
                for (int64_t j = 0; j < m; j++) {
                    int64_t global_j = first + j;
                    double ny = active_norm[j];
                    const double *D_col = D + j * m;

                    for (int64_t i = 0; i < j; i++) {
                        int64_t global_i = first + i;
                        double sq_dist = norm_own[i] + ny + D_col[i];
                        if (sq_dist < 0.0) sq_dist = 0.0;

                        update_knn(local_knn + global_i * K, sq_dist, global_j);
                        update_knn(local_knn + global_j * K, sq_dist, global_i);
                    }
                }
            } else {
                /* Όλα τα ζεύγη (i, j) ανάμεσα σε X_own και active_X με διπλή ενημέρωση */
                for (int64_t j = 0; j < src_m; j++) {
                    int64_t global_j = src_first + j;
                    double ny = active_norm[j];
                    const double *D_col = D + j * m;

                    for (int64_t i = 0; i < m; i++) {
                        int64_t global_i = first + i;
                        double sq_dist = norm_own[i] + ny + D_col[i];
                        if (sq_dist < 0.0) sq_dist = 0.0;

                        update_knn(local_knn + global_i * K, sq_dist, global_j);
                        update_knn(local_knn + global_j * K, sq_dist, global_i);
                    }
                }
            }
        }

        /* E. Αναμονή δικτύου & Pointer Swap */
        if (step < half_p) {
            MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
            double *tmp = X_curr;
            X_curr = X_next;
            X_next = tmp;
            active_X = X_curr;
        }
    }

    /* ΒΗΜΑ 4: Συγχώνευση με MPI_Reduce - Ρίζες & Εγγραφή */

    /* Μόνο η διεργασία 0 χρειάζεται χώρο για το τελικό αποτέλεσμα n * K */
    Neighbor *global_knn = NULL;
    if (rank == 0) {
        global_knn = malloc(sizeof(Neighbor) * n * K);
        if (!global_knn) {
            fprintf(stderr, "Rank 0: Out of memory for global_knn!\n");
            MPI_Abort(MPI_COMM_WORLD, 4);
        }
    }

    /* Όλες οι διεργασίες στέλνουν τον local_knn (n * K στοιχεία τύπου mpi_neighbor_type)
       και η διεργασία 0 τα συγχωνεύει με τη merge_knn_op (mpi_merge_op) */
    MPI_Reduce(local_knn, global_knn, (int)(n * K),
               mpi_neighbor_type, mpi_merge_op, 0, MPI_COMM_WORLD);

    /* Υπολογισμός ριζών */
    if (rank == 0) {
        for (int64_t i = 0; i < n * K; i++) {
            global_knn[i].dist = sqrt(global_knn[i].dist);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    if (rank == 0) {
        printf("Part 2 | p = %d | n = %ld | d = %ld | Time = %.6f sec\n",
               p, (long)n, (long)d, t_end - t_start);

        if (out_file) {
	    double  *all_dist = malloc(sizeof(double)  * n * K);
            int64_t *all_idx  = malloc(sizeof(int64_t) * n * K);
            if (!all_dist || !all_idx) {
                fprintf(stderr, "Rank 0: Out of memory for output arrays!\n");
                MPI_Abort(MPI_COMM_WORLD, 5);
            }

            for (int64_t i = 0; i < n * K; i++) {
                all_idx[i]  = global_knn[i].idx;
		all_dist[i] = global_knn[i].dist;
            }

            if (write_knn(out_file, n, K, all_idx, all_dist)) {
                fprintf(stderr, "Error writing output file %s\n", out_file);
            }

            free(all_dist);
            free(all_idx);
        }
        free(global_knn);
    }

    /* Αποδέσμευση δυναμικής μνήμης και custom MPI αντικειμένων */
    free(X_own);
    free(X_curr);
    free(X_next);
    free(norm_own);
    free(norm_curr);
    free(D);
    free(local_knn);

    MPI_Op_free(&mpi_merge_op);
    MPI_Type_free(&mpi_neighbor_type);
    MPI_Finalize();
    return 0;
}
