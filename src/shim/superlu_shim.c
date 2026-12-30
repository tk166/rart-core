// Non-macOS (Windows / Linux) sparse LU bridge backed by SuperLU 7.x.
//
// Exports the three opaque-handle C ABI families expected by rart-core:
//   1. sa_superlu_{create,solve,destroy}            (real f64, CSC with long indices)
//   2. sa_sparse_lu_{create,solve,destroy}          (real f64, CSC with long colptr / int rowind)
//   3. sa_sparse_lu_complex_{create,solve,destroy}  (complex f64 interleaved re/im)
//
// All SuperLU-owned allocations use SuperLU's own allocators (superlu_malloc /
// intMalloc / int32Malloc / doubleMalloc / doublecomplexMalloc) and Destroy_* /
// SUPERLU_FREE so heap ownership always stays inside libsuperlu's CRT.

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "slu_ddefs.h"
#include "slu_zdefs.h"

static int check_int_t_range(long v) {
    if (v < 0) return 0;
#if defined(_LONGINT)
    return 1;
#else
    return v <= (long)INT_MAX;
#endif
}

// ─────────────────────────────────────────────────────────────
// Real double-precision sparse LU handle (shared by sa_superlu_* and sa_sparse_lu_*)
// ─────────────────────────────────────────────────────────────

typedef struct {
    int n;
    int factored;
    int *perm_c;
    int *perm_r;
    SuperMatrix L;
    SuperMatrix U;
} sa_superlu_real;

static void sa_superlu_real_free(sa_superlu_real *h) {
    if (!h) return;
    if (h->L.Store) {
        Destroy_SuperNode_Matrix(&h->L);
        h->L.Store = NULL;
    }
    if (h->U.Store) {
        Destroy_CompCol_Matrix(&h->U);
        h->U.Store = NULL;
    }
    if (h->perm_r) {
        SUPERLU_FREE(h->perm_r);
        h->perm_r = NULL;
    }
    if (h->perm_c) {
        SUPERLU_FREE(h->perm_c);
        h->perm_c = NULL;
    }
    SUPERLU_FREE(h);
}

static sa_superlu_real *sa_superlu_real_create_impl(
    long n,
    long nnz,
    const long *colptr,
    const long *rowind_long,
    const int *rowind_int,
    const double *data,
    int *out_info,
    int *out_arg_err
) {
    if (out_info) *out_info = 0;
    if (out_arg_err) *out_arg_err = 0;

    if (n <= 0 || n >= (long)INT_MAX || !check_int_t_range(nnz) ||
        !colptr || (!rowind_long && !rowind_int) || !data) {
        if (out_info) *out_info = -1;
        if (out_arg_err) *out_arg_err = -1;
        return NULL;
    }
    if (colptr[0] != 0 || colptr[n] != nnz) {
        if (out_info) *out_info = -1;
        if (out_arg_err) *out_arg_err = -1;
        return NULL;
    }

    const int n_int = (int)n;
    const int_t nnz_t = (int_t)nnz;
    const size_t alloc_nnz = (nnz > 0) ? (size_t)nnz : 1u;

    sa_superlu_real *h = (sa_superlu_real *)SUPERLU_MALLOC(sizeof(sa_superlu_real));
    if (!h) {
        if (out_info) *out_info = n_int + 1;
        if (out_arg_err) *out_arg_err = -2;
        return NULL;
    }
    memset(h, 0, sizeof(*h));
    h->n = n_int;

    int_t *xa = intMalloc((int_t)(n_int + 1));
    int_t *asub = intMalloc((int_t)alloc_nnz);
    double *a = doubleMalloc(alloc_nnz);
    int *etree = int32Malloc(n_int);
    h->perm_c = int32Malloc(n_int);
    h->perm_r = int32Malloc(n_int);

    if (!xa || !asub || !a || !etree || !h->perm_c || !h->perm_r) {
        if (xa) SUPERLU_FREE(xa);
        if (asub) SUPERLU_FREE(asub);
        if (a) SUPERLU_FREE(a);
        if (etree) SUPERLU_FREE(etree);
        sa_superlu_real_free(h);
        if (out_info) *out_info = n_int + 1;
        if (out_arg_err) *out_arg_err = -3;
        return NULL;
    }

    for (long j = 0; j <= n; ++j) {
        long cj = colptr[j];
        if (!check_int_t_range(cj) || (j > 0 && cj < colptr[j - 1]) || cj > nnz) {
            SUPERLU_FREE(xa);
            SUPERLU_FREE(asub);
            SUPERLU_FREE(a);
            SUPERLU_FREE(etree);
            sa_superlu_real_free(h);
            if (out_info) *out_info = -1;
            if (out_arg_err) *out_arg_err = -1;
            return NULL;
        }
        xa[j] = (int_t)cj;
    }

    if (nnz == 0) {
        asub[0] = 0;
        a[0] = 0.0;
    } else {
        for (long k = 0; k < nnz; ++k) {
            long r = rowind_long ? rowind_long[k] : (long)rowind_int[k];
            if (r < 0 || r >= n) {
                SUPERLU_FREE(xa);
                SUPERLU_FREE(asub);
                SUPERLU_FREE(a);
                SUPERLU_FREE(etree);
                sa_superlu_real_free(h);
                if (out_info) *out_info = -1;
                if (out_arg_err) *out_arg_err = -1;
                return NULL;
            }
            asub[k] = (int_t)r;
            a[k] = data[k];
        }
    }

    SuperMatrix A, AC;
    memset(&A, 0, sizeof(A));
    memset(&AC, 0, sizeof(AC));
    dCreate_CompCol_Matrix(&A, n_int, n_int, nnz_t, a, asub, xa, SLU_NC, SLU_D, SLU_GE);

    superlu_options_t options;
    set_default_options(&options);
    options.PrintStat = NO;

    SuperLUStat_t stat;
    StatInit(&stat);

    get_perm_c(options.ColPerm, &A, h->perm_c);
    sp_preorder(&options, &A, h->perm_c, etree, &AC);

    int panel_size = sp_ienv(1);
    int relax = sp_ienv(2);
    GlobalLU_t Glu;
    memset(&Glu, 0, sizeof(Glu));

    int_t linfo = 0;
    dgstrf(&options, &AC, relax, panel_size, etree, NULL, 0,
           h->perm_c, h->perm_r, &h->L, &h->U, &Glu, &stat, &linfo);

    StatFree(&stat);
    SUPERLU_FREE(etree);
    Destroy_CompCol_Permuted(&AC);
    Destroy_CompCol_Matrix(&A);

    int info_i = (linfo > (int_t)INT_MAX) ? INT_MAX : (int)linfo;
    if (out_info) *out_info = info_i;
    h->factored = (info_i == 0) ? 1 : 0;
    return h;
}

void *sa_superlu_create(long n, long nnz,
                        const long *colptr, const long *rowind,
                        const double *data, int *info) {
    return (void *)sa_superlu_real_create_impl(
        n, nnz, colptr, rowind, NULL, data, info, NULL
    );
}

int sa_superlu_solve(void *ptr, long n, const double *b, double *x) {
    if (!ptr || !b || !x || n <= 0) return -1;
    sa_superlu_real *h = (sa_superlu_real *)ptr;
    if ((long)h->n != n || !h->factored) return -1;

    memcpy(x, b, (size_t)n * sizeof(double));

    DNformat Bstore;
    Bstore.lda = h->n;
    Bstore.nzval = x;

    SuperMatrix B;
    B.Stype = SLU_DN;
    B.Dtype = SLU_D;
    B.Mtype = SLU_GE;
    B.nrow = h->n;
    B.ncol = 1;
    B.Store = &Bstore;

    SuperLUStat_t stat;
    StatInit(&stat);
    int info = 0;
    dgstrs(NOTRANS, &h->L, &h->U, h->perm_c, h->perm_r, &B, &stat, &info);
    StatFree(&stat);
    return info;
}

void sa_superlu_destroy(void *ptr) {
    sa_superlu_real_free((sa_superlu_real *)ptr);
}

// ─────────────────────────────────────────────────────────────
// sa_sparse_lu_* compatibility layer (maps to SuperLU on non-macOS)
// ─────────────────────────────────────────────────────────────

static long map_superlu_info_to_status(int info, long n) {
    if (info == 0) return 0;
    if (info < 0) return -4;       // invalid parameter
    if ((long)info <= n) return -2; // singular matrix (zero pivot on U diagonal)
    return -1;                      // factorization / allocation failure
}

int sa_sparse_lu_create(long n,
                        const long *column_starts,
                        const int *row_indices,
                        const double *values,
                        int factor_type,
                        long *out_status,
                        void **out_handle) {
    if (!out_handle || n <= 0 || !column_starts || !row_indices || !values) {
        return -1;
    }
    // SuperLU cannot satisfy an explicit request for QR.
    if (factor_type != 80) {
        return -1;
    }
    long nnz = column_starts[n];
    if (nnz < 0) return -1;

    int info = 0;
    int arg_err = 0;
    sa_superlu_real *h = sa_superlu_real_create_impl(
        n, nnz, column_starts, NULL, row_indices, values, &info, &arg_err
    );
    if (!h) {
        if (out_status) *out_status = map_superlu_info_to_status(info, n);
        *out_handle = NULL;
        return (arg_err != 0) ? arg_err : -2;
    }
    if (out_status) *out_status = map_superlu_info_to_status(info, n);
    *out_handle = (void *)h;
    return 0;
}

int sa_sparse_lu_solve(void *handle, long n, const double *b, double *x) {
    return sa_superlu_solve(handle, n, b, x);
}

void sa_sparse_lu_destroy(void *handle) {
    sa_superlu_destroy(handle);
}

// ─────────────────────────────────────────────────────────────
// Complex double-precision sparse LU (SuperLU zgstrf / zgstrs)
// ─────────────────────────────────────────────────────────────

typedef struct {
    int n;
    int factored;
    int *perm_c;
    int *perm_r;
    SuperMatrix L;
    SuperMatrix U;
} sa_superlu_complex;

static void sa_superlu_complex_free(sa_superlu_complex *h) {
    if (!h) return;
    if (h->L.Store) {
        Destroy_SuperNode_Matrix(&h->L);
        h->L.Store = NULL;
    }
    if (h->U.Store) {
        Destroy_CompCol_Matrix(&h->U);
        h->U.Store = NULL;
    }
    if (h->perm_r) {
        SUPERLU_FREE(h->perm_r);
        h->perm_r = NULL;
    }
    if (h->perm_c) {
        SUPERLU_FREE(h->perm_c);
        h->perm_c = NULL;
    }
    SUPERLU_FREE(h);
}

int sa_sparse_lu_complex_create(long n,
                                const long *column_starts,
                                const int *row_indices,
                                const double *interleaved_re_im,
                                long *out_status,
                                void **out_handle) {
    if (!out_handle || n <= 0 || n >= (long)INT_MAX ||
        !column_starts || !row_indices || !interleaved_re_im) {
        return -1;
    }
    long nnz = column_starts[n];
    if (!check_int_t_range(nnz) || column_starts[0] != 0) {
        return -1;
    }

    const int n_int = (int)n;
    const int_t nnz_t = (int_t)nnz;
    const size_t alloc_nnz = (nnz > 0) ? (size_t)nnz : 1u;

    sa_superlu_complex *h = (sa_superlu_complex *)SUPERLU_MALLOC(sizeof(sa_superlu_complex));
    if (!h) {
        if (out_status) *out_status = -1;
        *out_handle = NULL;
        return -2;
    }
    memset(h, 0, sizeof(*h));
    h->n = n_int;

    int_t *xa = intMalloc((int_t)(n_int + 1));
    int_t *asub = intMalloc((int_t)alloc_nnz);
    doublecomplex *a = doublecomplexMalloc(alloc_nnz);
    int *etree = int32Malloc(n_int);
    h->perm_c = int32Malloc(n_int);
    h->perm_r = int32Malloc(n_int);

    if (!xa || !asub || !a || !etree || !h->perm_c || !h->perm_r) {
        if (xa) SUPERLU_FREE(xa);
        if (asub) SUPERLU_FREE(asub);
        if (a) SUPERLU_FREE(a);
        if (etree) SUPERLU_FREE(etree);
        sa_superlu_complex_free(h);
        if (out_status) *out_status = -1;
        *out_handle = NULL;
        return -3;
    }

    for (long j = 0; j <= n; ++j) {
        long cj = column_starts[j];
        if (!check_int_t_range(cj) || (j > 0 && cj < column_starts[j - 1]) || cj > nnz) {
            SUPERLU_FREE(xa);
            SUPERLU_FREE(asub);
            SUPERLU_FREE(a);
            SUPERLU_FREE(etree);
            sa_superlu_complex_free(h);
            return -1;
        }
        xa[j] = (int_t)cj;
    }

    if (nnz == 0) {
        asub[0] = 0;
        a[0].r = 0.0;
        a[0].i = 0.0;
    } else {
        for (long k = 0; k < nnz; ++k) {
            int r = row_indices[k];
            if (r < 0 || (long)r >= n) {
                SUPERLU_FREE(xa);
                SUPERLU_FREE(asub);
                SUPERLU_FREE(a);
                SUPERLU_FREE(etree);
                sa_superlu_complex_free(h);
                return -1;
            }
            asub[k] = (int_t)r;
            a[k].r = interleaved_re_im[2 * (size_t)k];
            a[k].i = interleaved_re_im[2 * (size_t)k + 1];
        }
    }

    SuperMatrix A, AC;
    memset(&A, 0, sizeof(A));
    memset(&AC, 0, sizeof(AC));
    zCreate_CompCol_Matrix(&A, n_int, n_int, nnz_t, a, asub, xa, SLU_NC, SLU_Z, SLU_GE);

    superlu_options_t options;
    set_default_options(&options);
    options.PrintStat = NO;

    SuperLUStat_t stat;
    StatInit(&stat);

    get_perm_c(options.ColPerm, &A, h->perm_c);
    sp_preorder(&options, &A, h->perm_c, etree, &AC);

    int panel_size = sp_ienv(1);
    int relax = sp_ienv(2);
    GlobalLU_t Glu;
    memset(&Glu, 0, sizeof(Glu));

    int_t linfo = 0;
    zgstrf(&options, &AC, relax, panel_size, etree, NULL, 0,
           h->perm_c, h->perm_r, &h->L, &h->U, &Glu, &stat, &linfo);

    StatFree(&stat);
    SUPERLU_FREE(etree);
    Destroy_CompCol_Permuted(&AC);
    Destroy_CompCol_Matrix(&A);

    int info_i = (linfo > (int_t)INT_MAX) ? INT_MAX : (int)linfo;
    h->factored = (info_i == 0) ? 1 : 0;
    if (out_status) *out_status = map_superlu_info_to_status(info_i, n);
    *out_handle = (void *)h;
    return 0;
}

int sa_sparse_lu_complex_solve(void *handle, long n,
                               const double *b_re_im, double *x_re_im) {
    if (!handle || !b_re_im || !x_re_im || n <= 0) return -1;
    sa_superlu_complex *h = (sa_superlu_complex *)handle;
    if ((long)h->n != n || !h->factored) return -1;

    doublecomplex *bx = doublecomplexMalloc((size_t)n);
    if (!bx) return -2;
    for (long k = 0; k < n; ++k) {
        bx[k].r = b_re_im[2 * (size_t)k];
        bx[k].i = b_re_im[2 * (size_t)k + 1];
    }

    DNformat Bstore;
    Bstore.lda = h->n;
    Bstore.nzval = bx;

    SuperMatrix B;
    B.Stype = SLU_DN;
    B.Dtype = SLU_Z;
    B.Mtype = SLU_GE;
    B.nrow = h->n;
    B.ncol = 1;
    B.Store = &Bstore;

    SuperLUStat_t stat;
    StatInit(&stat);
    int info = 0;
    zgstrs(NOTRANS, &h->L, &h->U, h->perm_c, h->perm_r, &B, &stat, &info);
    StatFree(&stat);

    if (info == 0) {
        for (long k = 0; k < n; ++k) {
            x_re_im[2 * (size_t)k] = bx[k].r;
            x_re_im[2 * (size_t)k + 1] = bx[k].i;
        }
    }
    SUPERLU_FREE(bx);
    return info;
}

void sa_sparse_lu_complex_destroy(void *handle) {
    sa_superlu_complex_free((sa_superlu_complex *)handle);
}
