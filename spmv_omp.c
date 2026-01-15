#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <time.h>

// Βοηθητική συνάρτηση για ανταλλαγή δεικτών (για τις επαναλήψεις)
void swap_pointers(double **a, double **b) {
    double *temp = *a;
    *a = *b;
    *b = temp;
}

int main(int argc, char *argv[]) {
    if (argc != 5) {
        printf("Usage: %s <N> <Sparsity 0.0-1.0> <Iterations> <Threads>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);              // Διαστάσεις πίνακα (NxN)
    double sparsity = atof(argv[2]);    // Ποσοστό μηδενικών (π.χ. 0.9 για 90%)
    int iterations = atoi(argv[3]);     // Αριθμός επαναλήψεων
    int n_threads = atoi(argv[4]);      // Αριθμός νημάτων

    omp_set_num_threads(n_threads);

    // 1. Δέσμευση και Αρχικοποίηση Πυκνού Πίνακα και Διανυσμάτων
    // (Δεν μετράμε χρόνο εδώ, όπως ζητήθηκε)
    double *matrix = (double *)malloc(N * N * sizeof(double));
    double *vector = (double *)malloc(N * sizeof(double));
    double *result = (double *)malloc(N * sizeof(double));
    double *result_dense = (double *)malloc(N * sizeof(double)); // Για τον dense πολλαπλασιασμό

    srand(time(NULL));

    // Γέμισμα με τυχαίες τιμές βάσει sparsity
    #pragma omp parallel for
    for (int i = 0; i < N * N; i++) {
        double r = (double)rand() / RAND_MAX;
        if (r > sparsity) {
            matrix[i] = ((double)rand() / RAND_MAX) * 10.0; // Τυχαία τιμή 0-10
        } else {
            matrix[i] = 0.0;
        }
    }

    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        vector[i] = ((double)rand() / RAND_MAX);
        result[i] = 0.0;
        result_dense[i] = 0.0;
    }

    // -----------------------------------------------------------
    // 2. Κατασκευή CSR (Parallel) - Μέτρηση Χρόνου
    // -----------------------------------------------------------
    int *csr_row_ptr = (int *)malloc((N + 1) * sizeof(int));
    double *csr_val;
    int *csr_col;
    int nnz = 0; // Number of Non-Zeros

    double start_csr_construct = omp_get_wtime();

    // Βήμα Α: Υπολογισμός μη-μηδενικών ανά γραμμή (Parallel)
    // Χρησιμοποιούμε έναν προσωρινό πίνακα για να αποφύγουμε race conditions στο row_ptr αρχικά
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        int row_count = 0;
        for (int j = 0; j < N; j++) {
            if (matrix[i * N + j] != 0.0) {
                row_count++;
            }
        }
        csr_row_ptr[i+1] = row_count; // Αποθηκεύουμε προσωρινά το count στη θέση i+1
    }

    // Βήμα Β: Prefix Sum (Serial - συνήθως γρήγορο, ή Parallel Scan)
    // Το row_ptr[0] είναι πάντα 0.
    csr_row_ptr[0] = 0;
    for (int i = 0; i < N; i++) {
        csr_row_ptr[i+1] += csr_row_ptr[i];
    }
    nnz = csr_row_ptr[N];

    // Δέσμευση μνήμης για val και col βάσει του συνολικού NNZ
    csr_val = (double *)malloc(nnz * sizeof(double));
    csr_col = (int *)malloc(nnz * sizeof(int));

    // Βήμα Γ: Γέμισμα των csr_val και csr_col (Parallel)
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        int row_start = csr_row_ptr[i];
        int count = 0;
        for (int j = 0; j < N; j++) {
            double val = matrix[i * N + j];
            if (val != 0.0) {
                csr_val[row_start + count] = val;
                csr_col[row_start + count] = j;
                count++;
            }
        }
    }

    double end_csr_construct = omp_get_wtime();
    printf("CSR_Construction_Time: %f\n", end_csr_construct - start_csr_construct);


    // -----------------------------------------------------------
    // 3. CSR Πολλαπλασιασμός (Parallel) - Μέτρηση Χρόνου
    // -----------------------------------------------------------
    // Χρειαζόμαστε αντίγραφο του αρχικού vector γιατί θα αλλάζει σε κάθε επανάληψη
    double *vec_curr = (double *)malloc(N * sizeof(double));
    double *res_curr = (double *)malloc(N * sizeof(double));
    
    #pragma omp parallel for
    for(int i=0; i<N; i++) vec_curr[i] = vector[i];

    double start_csr_mult = omp_get_wtime();

    for (int iter = 0; iter < iterations; iter++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            int start = csr_row_ptr[i];
            int end = csr_row_ptr[i+1];
            for (int k = start; k < end; k++) {
                sum += csr_val[k] * vec_curr[csr_col[k]];
            }
            res_curr[i] = sum;
        }
        // Το αποτέλεσμα γίνεται είσοδος για την επόμενη
        swap_pointers(&vec_curr, &res_curr);
    }

    double end_csr_mult = omp_get_wtime();
    printf("CSR_Multiplication_Time: %f\n", end_csr_mult - start_csr_mult);


    // -----------------------------------------------------------
    // 4. Dense Πολλαπλασιασμός (Parallel) - Μέτρηση Χρόνου
    // -----------------------------------------------------------
    // Επαναφορά του vector στην αρχική κατάσταση
    #pragma omp parallel for
    for(int i=0; i<N; i++) vec_curr[i] = vector[i];

    double start_dense_mult = omp_get_wtime();

    for (int iter = 0; iter < iterations; iter++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int j = 0; j < N; j++) {
                sum += matrix[i * N + j] * vec_curr[j];
            }
            res_curr[i] = sum;
        }
        swap_pointers(&vec_curr, &res_curr);
    }

    double end_dense_mult = omp_get_wtime();
    printf("Dense_Multiplication_Time: %f\n", end_dense_mult - start_dense_mult);

    // Καθαρισμός Μνήμης
    free(matrix); free(vector); free(result); free(result_dense);
    free(csr_row_ptr); free(csr_val); free(csr_col);
    free(vec_curr); free(res_curr);

    return 0;
}