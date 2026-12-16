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

/* Ζευγάρι (απόσταση, καθολικός δείκτης) */
typedef struct {
    double  dist;
    int64_t idx;
} Neighbor;

/* Ενημερώνει μια ταξινομημένη λίστα K=10 γειτόνων με έναν νέο υποψήφιο */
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

/* Συγχωνεύει δύο ταξινομημένες λίστες K=10 γειτόνων (list_a και list_b)
   και αποθηκεύει τους K συνολικά καλύτερους πίσω στην list_a */
static inline void merge_two_lists(Neighbor *list_a, const Neighbor *list_b) {
    Neighbor merged[K];
    int i = 0, j = 0;

    for (int m = 0; m < K; m++) {
        if (list_a[i].dist <= list_b[j].dist) {
            merged[m] = list_a[i];
            i++;
        } else {
            merged[m] = list_b[j];
            j++;
        }
    }
    memcpy(list_a, merged, sizeof(Neighbor) * K);
}

int main(int argc, char **argv) {
    /* ΒΗΜΑ 2: Εκκίνηση MPI - custom MPI_Datatype */
    int provided, rank, p;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (rank == 0 && provided < MPI_THREAD_MULTIPLE) {
        fprintf(stderr, "Warning: MPI provided thread level %d < MPI_THREAD_MULTIPLE\n", provided);
    }

    /* Δηλώνουμε στο MPI τη δομή Neighbor για να στέλνουμε με Isend/Irecv */
    MPI_Datatype mpi_neighbor_type;
    int blocklengths[2] = {1, 1};
    MPI_Aint displacements[2] = {
        offsetof(Neighbor, dist),
        offsetof(Neighbor, idx)
    };
    MPI_Datatype types[2] = {MPI_DOUBLE, MPI_INT64_T};

    MPI_Type_create_struct(2, blocklengths, displacements, types, &mpi_neighbor_type);
    MPI_Type_commit(&mpi_neighbor_type);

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

    /* ΒΗΜΑ 3: Φόρτωση δεδομένων & δέσμευση μνήμης */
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

    /* Buffers για τα σημεία στον δακτύλιο & τις αποστάσεις BLAS */
    double *X_curr    = malloc(sizeof(double) * d * max_m);
    double *X_next    = malloc(sizeof(double) * d * max_m);
    double *norm_own  = malloc(sizeof(double) * m);
    double *norm_curr = malloc(sizeof(double) * max_m);
    double *D         = malloc(sizeof(double) * m * max_m);

    /* Κρατάμε γείτονες μόνο για τα δικά μας m σημεία και για το 1 πακέτο (max_m) που ταξιδεύει στον δακτύλιο */
    Neighbor *knn_own  = malloc(sizeof(Neighbor) * m * K);
    Neighbor *knn_curr = malloc(sizeof(Neighbor) * max_m * K);
    Neighbor *knn_next = malloc(sizeof(Neighbor) * max_m * K);

    if (!X_curr || !X_next || !norm_own || !norm_curr || !D ||
        !knn_own || !knn_curr || !knn_next) {
        fprintf(stderr, "Rank %d: Out of memory!\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    /* Αρχικοποίηση μόνο των m * K θέσεων του knn_own με DBL_MAX */
    for (int64_t i = 0; i < m * K; i++) {
        knn_own[i].dist = DBL_MAX;
        knn_own[i].idx  = -1;
    }

    /* ΒΗΜΑ 4: Έναρξη χρονομέτρου & γύρος 0 */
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

    /* Προετοιμασία πακέτου (X_curr, knn_curr) με τα δεδομένα της ορισμένης διεργασίας */
    memcpy(X_curr, X_own, sizeof(double) * d * m);
    memcpy(knn_curr, knn_own, sizeof(Neighbor) * m * K);

    /* Α. Αν half_p > 0, ασύγχρονη αποστολή του πακέτου μας και υποδοχή του πακέτου του next_rank (tag 0->X, tag 1->knn) */
    MPI_Request reqs[4];
    if (half_p > 0) {
        int next_src_rank  = (rank + 1) % p;
        int64_t next_first = n * next_src_rank / p;
        int64_t next_m     = n * (next_src_rank + 1) / p - next_first;

        MPI_Irecv(X_next,   (int)(d * next_m), MPI_DOUBLE,        next_rank, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(knn_next, (int)(K * next_m), mpi_neighbor_type, next_rank, 1, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(X_curr,   (int)(d * m),      MPI_DOUBLE,        prev_rank, 0, MPI_COMM_WORLD, &reqs[2]);
        MPI_Isend(knn_curr, (int)(K * m),      mpi_neighbor_type, prev_rank, 1, MPI_COMM_WORLD, &reqs[3]);
    }

    /* Β. Τοπικός υπολογισμός (step == 0): X_own με X_own (άνω τρίγωνο -> ενημέρωση μόνο knn_own) */
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                (int)m, (int)m, (int)d,
                -2.0, X_own, (int)d, X_own, (int)d,
                0.0, D, (int)m);

    for (int64_t j = 0; j < m; j++) {
        int64_t global_j = first + j;
        double ny = norm_own[j];
        const double *D_col = D + j * m;

        for (int64_t i = 0; i < j; i++) {
            int64_t global_i = first + i;
            double sq_dist = norm_own[i] + ny + D_col[i];
            if (sq_dist < 0.0) sq_dist = 0.0;

            /* Ενημέρωση μόνο τοπικό knn_own (όχι το knn_curr που ταξιδεύει) */
            update_knn(knn_own + i * K, sq_dist, global_j);
            update_knn(knn_own + j * K, sq_dist, global_i);
        }
    }

    /* C. Αναμονή ολοκλήρωσης της 1ης ανταλλαγής & διπλό Pointer Swap */
    if (half_p > 0) {
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        double *tmp_x = X_curr;
        X_curr = X_next;
        X_next = tmp_x;

        Neighbor *tmp_knn = knn_curr;
        knn_curr = knn_next;
        knn_next = tmp_knn;
    }

    /* ΒΗΜΑ 5: Οι επόμενοι γύροι του δακτυλίου */
    for (int step = 1; step <= half_p; step++) {
        int src_rank      = (rank + step) % p;
        int64_t src_first = n * src_rank / p;
        int64_t src_m     = n * (src_rank + 1) / p - src_first;

        /* Α. Αν υπάρχει επόμενος γύρος (step < half_p), 2 Irecv και αποστολή του X_curr */
        if (step < half_p) {
            int next_src_rank  = (rank + step + 1) % p;
            int64_t next_first = n * next_src_rank / p;
            int64_t next_m     = n * (next_src_rank + 1) / p - next_first;

            MPI_Irecv(X_next,   (int)(d * next_m), MPI_DOUBLE,        next_rank, 0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Irecv(knn_next, (int)(K * next_m), mpi_neighbor_type, next_rank, 1, MPI_COMM_WORLD, &reqs[1]);
            MPI_Isend(X_curr,   (int)(d * src_m),  MPI_DOUBLE,        prev_rank, 0, MPI_COMM_WORLD, &reqs[2]);
        }

        /* Έλεγχος συμμετρίας μεσαίου γύρου για άρτιο p */
        int do_compute = 1;
        if (p % 2 == 0 && step == half_p && rank >= half_p) {
            do_compute = 0;
        }

        if (do_compute) {
            /* Β. Υπολογισμός norm των src_m εισερχόμενων σημείων */
            for (int64_t j = 0; j < src_m; j++) {
                double sum = 0.0;
                const double *col = X_curr + j * d;
                for (int64_t t = 0; t < d; t++) {
                    sum += col[t] * col[t];
                }
                norm_curr[j] = sum;
            }

            /* C. BLAS */
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        (int)m, (int)src_m, (int)d,
                        -2.0, X_own, (int)d, X_curr, (int)d,
                        0.0, D, (int)m);

            /* D. Διπλή ενημέρωση εν κινήσει: ενημέρωση του δικού μας knn_own και του ταξιδεύοντος knn_curr */
            for (int64_t j = 0; j < src_m; j++) {
                int64_t global_j = src_first + j;
                double ny = norm_curr[j];
                const double *D_col = D + j * m;

                for (int64_t i = 0; i < m; i++) {
                    int64_t global_i = first + i;
                    double sq_dist = norm_own[i] + ny + D_col[i];
                    if (sq_dist < 0.0) sq_dist = 0.0;

                    update_knn(knn_own  + i * K, sq_dist, global_j);
                    update_knn(knn_curr + j * K, sq_dist, global_i);
                }
            }
        }

        /* E. Το ενημερωμένο knn_curr (ανέπαφο αν do_compute == 0) στέλνεται στον prev_rank, Waitall (4 μεταφορές) και swap */
        if (step < half_p) {
            MPI_Isend(knn_curr, (int)(K * src_m), mpi_neighbor_type, prev_rank, 1, MPI_COMM_WORLD, &reqs[3]);
            MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

            double *tmp_x = X_curr;
            X_curr = X_next;
            X_next = tmp_x;

            Neighbor *tmp_knn = knn_curr;
            knn_curr = knn_next;
            knn_next = tmp_knn;
        }
    }

    /* ΒΗΜΑ 6: Επιστροφή απαντήσεων στον ιδιοκτήτη, συγχώνευση & έξοδος --- */
    if (half_p > 0) {
        /* Ποιανού διεργασία κρατάμε αυτή τη στιγμή στον knn_curr */
        int owner_rank      = (rank + half_p) % p;
        int64_t owner_first = n * owner_rank / p;
        int64_t owner_m     = n * (owner_rank + 1) / p - owner_first;

        /* Ποια διεργασία κρατάει τώρα το δικό μας πακέτο */
        int sender_rank = (rank - half_p + p) % p;

        /* Χρησιμοποιούμε τον knn_next (μέγεθος max_m * K) για να παραλάβουμε τα δικά μας m πακέτα γειτόνων και στέλνουμε τον knn_curr στον owner_rank */
        MPI_Request ret_reqs[2];
        MPI_Irecv(knn_next, (int)(K * m),       mpi_neighbor_type, sender_rank, 2, MPI_COMM_WORLD, &ret_reqs[0]);
        MPI_Isend(knn_curr, (int)(K * owner_m), mpi_neighbor_type, owner_rank,  2, MPI_COMM_WORLD, &ret_reqs[1]);
        MPI_Waitall(2, ret_reqs, MPI_STATUSES_IGNORE);

        /* Τοπική συγχώνευση για τα m δικά μας σημεία (μόνο m * K στοιχεία) */
        for (int64_t i = 0; i < m; i++) {
            merge_two_lists(knn_own + i * K, knn_next + i * K);
        }
    }

    	/* Ρίζες */
    for (int64_t i = 0; i < m * K; i++) {
        knn_own[i].dist = sqrt(knn_own[i].dist);
    }

    /* Ολοκληρώθηκαν όλων των υπολογισμών & επικοινωνιών */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    if (rank == 0) {
        printf("Part 3 | p = %d | n = %ld | d = %ld | Time = %.6f sec\n",
               p, (long)n, (long)d, t_end - t_start);
    }

    /* Εγγραφή αποτελεσμάτων στο αρχείο εξόδου */
    if (out_file) {
        /* Ξεπακετάρουμε το τοπικό knn_own (m * K) και παίρνουμε τις ρίζες */
        int64_t *local_idx  = malloc(sizeof(int64_t) * m * K);
        double  *local_dist = malloc(sizeof(double)  * m * K);
        if (!local_idx || !local_dist) {
            fprintf(stderr, "Rank %d: Out of memory for local output!\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 4);
        }

        for (int64_t i = 0; i < m * K; i++) {
            local_idx[i]  = knn_own[i].idx;
	    local_dist[i] = knn_own[i].dist;
        }

        int *recvcounts = NULL;
        int *displs     = NULL;
        int64_t *all_idx  = NULL;
        double  *all_dist = NULL;

        if (rank == 0) {
            recvcounts = malloc(sizeof(int) * p);
            displs     = malloc(sizeof(int) * p);
            all_idx    = malloc(sizeof(int64_t) * n * K);
            all_dist   = malloc(sizeof(double)  * n * K);
            if (!recvcounts || !displs || !all_idx || !all_dist) {
                fprintf(stderr, "Rank 0: Out of memory for Gatherv!\n");
                MPI_Abort(MPI_COMM_WORLD, 5);
            }

            for (int r = 0; r < p; r++) {
                int64_t r_first = n * r / p;
                int64_t r_m     = n * (r + 1) / p - r_first;
                recvcounts[r]   = (int)(r_m * K);
                displs[r]       = (int)(r_first * K);
            }
        }

        MPI_Gatherv(local_idx,  (int)(m * K), MPI_INT64_T, all_idx,  recvcounts, displs, MPI_INT64_T, 0, MPI_COMM_WORLD);
        MPI_Gatherv(local_dist, (int)(m * K), MPI_DOUBLE,  all_dist, recvcounts, displs, MPI_DOUBLE,  0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (write_knn(out_file, n, K, all_idx, all_dist)) {
                fprintf(stderr, "Error writing output file %s\n", out_file);
            }
            free(recvcounts);
            free(displs);
            free(all_idx);
            free(all_dist);
        }

        free(local_idx);
        free(local_dist);
    }

    /* Αποδέσμευση δυναμικής μνήμης και custom MPI datatype */
    free(X_own);
    free(X_curr);
    free(X_next);
    free(norm_own);
    free(norm_curr);
    free(D);
    free(knn_own);
    free(knn_curr);
    free(knn_next);

    MPI_Type_free(&mpi_neighbor_type);
    MPI_Finalize();
    return 0;
}
