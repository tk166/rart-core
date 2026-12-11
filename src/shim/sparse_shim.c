// Apple Sparse 的薄封装。
//
// # 为什么需要这一层
//
// `SparseSymbolicFactorOptions` 里有 `.malloc` / `.free` **函数指针**，
// 必须初始化成 `malloc`/`free`。全零会让库内部调用空指针 ⇒ SIGSEGV。
//
// `[实测]` 在 Rust 里手工拼这个结构体的布局时踩到过这个坑，
// 而且 `SparseDefaultControl` 等枚举的默认值也会随 SDK 变化。
//
// ⇒ 与其在 Rust 侧复制结构体定义，不如在 **C 侧**用官方头文件构造，
// 只暴露「不透明句柄 + 简单函数」给 Rust。这样布局永远与 SDK 一致。

#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include "Solve.h"

struct sa_sparse_lu {
    SparseMatrix_Double matrix;      // 持有 CSC 结构（data/rowIndices/columnStarts 由调用方给）
    SparseOpaqueFactorization_Double factor;
    long *columnStarts;
    int *rowIndices;
    double *data;
};

// 默认符号选项（与 SDK 的 `_SparseDefaultSymbolicFactorOptions` 逐字段一致）
static SparseSymbolicFactorOptions default_symbolic_options(void) {
    SparseSymbolicFactorOptions o;
    memset(&o, 0, sizeof(o));
    o.control = SparseDefaultControl;
    // 排序算法可由环境变量覆盖，用于扫参（见 examples/lu_order.rs）
    const char *ord = getenv("SA_SPARSE_ORDER");
    int om = SparseOrderDefault;
    if (ord) {
        switch (atoi(ord)) {
        case 1: om = SparseOrderUser; break;
        case 2: om = SparseOrderAMD; break;
        case 3: om = SparseOrderMetis; break;
        case 4: om = SparseOrderCOLAMD; break;
        default: om = SparseOrderDefault; break;
        }
    }
    o.orderMethod = om;
    o.order = NULL;
    o.ignoreRowsAndColumns = NULL;
    o.malloc = malloc;   // ⚠️ 必须给，全零会 SIGSEGV
    o.free = free;
    return o;
}

static SparseNumericFactorOptions default_numeric_options(void) {
    SparseNumericFactorOptions o;
    memset(&o, 0, sizeof(o));
    o.control = SparseDefaultControl;
    o.scalingMethod = SparseScalingDefault;
    o.scaling = NULL;
    o.pivotTolerance = 0.01;
    o.zeroTolerance = 1e-4 * __DBL_EPSILON__;
    return o;
}

// 返回 0 成功；负数为错误码。
int sa_sparse_lu_create(long n,
                        const long *column_starts,   // 长度 n+1
                        const int *row_indices,      // 长度 nnz
                        const double *values,        // 长度 nnz
                        int factor_type,             // 80 = LU, 1 = LDLT(仅对称)
                        long *out_status,
                        void **out_handle) {
    if (n <= 0 || !column_starts || !row_indices || !values || !out_handle) return -1;
    long nnz = column_starts[n];

    struct sa_sparse_lu *h = (struct sa_sparse_lu *)calloc(1, sizeof(*h));
    if (!h) return -2;

    h->columnStarts = (long *)malloc((n + 1) * sizeof(long));
    h->rowIndices = (int *)malloc((nnz > 0 ? nnz : 1) * sizeof(int));
    h->data = (double *)malloc((nnz > 0 ? nnz : 1) * sizeof(double));
    if (!h->columnStarts || !h->rowIndices || !h->data) { free(h); return -3; }
    memcpy(h->columnStarts, column_starts, (n + 1) * sizeof(long));
    memcpy(h->rowIndices, row_indices, (size_t)nnz * sizeof(int));
    memcpy(h->data, values, (size_t)nnz * sizeof(double));

    h->matrix.structure.rowCount = (int)n;
    h->matrix.structure.columnCount = (int)n;
    h->matrix.structure.columnStarts = h->columnStarts;
    h->matrix.structure.rowIndices = h->rowIndices;
    h->matrix.structure.attributes.kind = SparseOrdinary;
    h->matrix.structure.blockSize = 1;
    h->matrix.data = h->data;

    SparseSymbolicFactorOptions sf = default_symbolic_options();
    SparseNumericFactorOptions nf = default_numeric_options();
    h->factor = SparseFactor((SparseFactorization_t)factor_type, h->matrix);

    if (out_status) *out_status = (long)h->factor.status;
    *out_handle = h;
    (void)sf; (void)nf;
    return 0;
}

// 解 (A)x = b。返回 0 成功。
int sa_sparse_lu_solve(void *handle, long n, const double *b, double *x) {
    if (!handle || !b || !x) return -1;
    struct sa_sparse_lu *h = (struct sa_sparse_lu *)handle;
    DenseMatrix_Double rhs, sol;
    memset(&rhs, 0, sizeof(rhs));
    memset(&sol, 0, sizeof(sol));
    rhs.rowCount = (int)n; rhs.columnCount = 1; rhs.columnStride = (int)n;
    rhs.attributes.kind = SparseOrdinary; rhs.data = (double *)b;
    sol.rowCount = (int)n; sol.columnCount = 1; sol.columnStride = (int)n;
    sol.attributes.kind = SparseOrdinary; sol.data = x;
    SparseSolve(h->factor, rhs, sol);
    return 0;
}

void sa_sparse_lu_destroy(void *handle) {
    if (!handle) return;
    struct sa_sparse_lu *h = (struct sa_sparse_lu *)handle;
    SparseCleanup(h->factor);
    free(h->columnStarts);
    free(h->rowIndices);
    free(h->data);
    free(h);
}

// ─────────────────────────────────────────────────────────────
// 复数版：解 (A − λI)x = b（反迭代求特征向量用）
// ─────────────────────────────────────────────────────────────
//
// 数据用**交错** (re, im) 传入，这里转成 Apple 的
// `__SPARSE_double_complex`（C99 `double _Complex`，内存布局就是两个 double）。

struct sa_sparse_lu_complex {
    SparseMatrix_Complex_Double matrix;
    SparseOpaqueFactorization_Complex_Double factor;
    long *columnStarts;
    int *rowIndices;
    __SPARSE_double_complex *data;
};

int sa_sparse_lu_complex_create(long n,
                                const long *column_starts,
                                const int *row_indices,
                                const double *interleaved_re_im,  // 长度 2*nnz
                                long *out_status,
                                void **out_handle) {
    if (n <= 0 || !column_starts || !row_indices || !interleaved_re_im || !out_handle) return -1;
    long nnz = column_starts[n];

    struct sa_sparse_lu_complex *h = calloc(1, sizeof(*h));
    if (!h) return -2;
    h->columnStarts = malloc((n + 1) * sizeof(long));
    h->rowIndices = malloc((nnz > 0 ? nnz : 1) * sizeof(int));
    h->data = malloc((nnz > 0 ? nnz : 1) * sizeof(__SPARSE_double_complex));
    if (!h->columnStarts || !h->rowIndices || !h->data) { free(h); return -3; }
    memcpy(h->columnStarts, column_starts, (n + 1) * sizeof(long));
    memcpy(h->rowIndices, row_indices, (size_t)nnz * sizeof(int));
    for (long i = 0; i < nnz; i++) {
        h->data[i] = interleaved_re_im[2*i] + interleaved_re_im[2*i+1] * I;
    }

    h->matrix.structure.rowCount = (int)n;
    h->matrix.structure.columnCount = (int)n;
    h->matrix.structure.columnStarts = h->columnStarts;
    h->matrix.structure.rowIndices = h->rowIndices;
    h->matrix.structure.attributes.kind = SparseOrdinary;
    h->matrix.structure.blockSize = 1;
    h->matrix.data = h->data;

    h->factor = SparseFactor(SparseFactorizationLU, h->matrix);
    if (out_status) *out_status = (long)h->factor.status;
    *out_handle = h;
    return 0;
}

int sa_sparse_lu_complex_solve(void *handle, long n,
                               const double *b_re_im, double *x_re_im) {
    if (!handle || !b_re_im || !x_re_im) return -1;
    struct sa_sparse_lu_complex *h = (struct sa_sparse_lu_complex *)handle;

    __SPARSE_double_complex *b = malloc(n * sizeof(__SPARSE_double_complex));
    __SPARSE_double_complex *x = malloc(n * sizeof(__SPARSE_double_complex));
    if (!b || !x) { free(b); free(x); return -2; }
    for (long i = 0; i < n; i++) b[i] = b_re_im[2*i] + b_re_im[2*i+1] * I;
    memset(x, 0, n * sizeof(__SPARSE_double_complex));

    DenseMatrix_Complex_Double rhs, sol;
    memset(&rhs, 0, sizeof(rhs));
    memset(&sol, 0, sizeof(sol));
    rhs.rowCount = (int)n; rhs.columnCount = 1; rhs.columnStride = (int)n;
    rhs.attributes.kind = SparseOrdinary; rhs.data = b;
    sol.rowCount = (int)n; sol.columnCount = 1; sol.columnStride = (int)n;
    sol.attributes.kind = SparseOrdinary; sol.data = x;

    SparseSolve(h->factor, rhs, sol);

    for (long i = 0; i < n; i++) {
        x_re_im[2*i] = creal(x[i]);
        x_re_im[2*i+1] = cimag(x[i]);
    }
    free(b); free(x);
    return 0;
}

void sa_sparse_lu_complex_destroy(void *handle) {
    if (!handle) return;
    struct sa_sparse_lu_complex *h = (struct sa_sparse_lu_complex *)handle;
    SparseCleanup(h->factor);
    free(h->columnStarts); free(h->rowIndices); free(h->data); free(h);
}
