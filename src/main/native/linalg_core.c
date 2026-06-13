/** @file linalg_core.c @brief 线性代数运算，包含LU分解、QR分解、SVD、特征值、Cholesky等 @author JDataKit */
#include "jdatakit_core.h"

/* =============== LU Decomposition =============== */

/** @brief LU分解，将矩阵A分解为下三角L和上三角U */
int linalg_lu(const NDArray* a, NDArray** L, NDArray** U) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) return -1;
    int n = a->shape[0];
    int shape_nn[2] = {n, n};
    *L = nd_zeros(2, shape_nn);
    *U = nd_zeros(2, shape_nn);
    if (!*L || !*U) return -1;

    double* ldata = (*L)->data;
    double* udata = (*U)->data;
    const double* adata = a->data;

    for (int i = 0; i < n; i++) {
        /* Upper triangular */
        for (int k = i; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++) sum += ldata[i * n + j] * udata[j * n + k];
            udata[i * n + k] = adata[i * n + k] - sum;
        }
        /* Lower triangular */
        for (int k = i; k < n; k++) {
            if (i == k) {
                ldata[i * n + i] = 1.0;
            } else {
                double sum = 0.0;
                for (int j = 0; j < i; j++) sum += ldata[k * n + j] * udata[j * n + i];
                if (fabs(udata[i * n + i]) < 1e-15) return -1;
                ldata[k * n + i] = (adata[k * n + i] - sum) / udata[i * n + i];
            }
        }
    }
    return 0;
}

/* =============== Determinant via LU =============== */

/** @brief 通过LU分解计算方阵的行列式 */
double linalg_det(const NDArray* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) return NAN;
    int n = a->shape[0];
    if (n == 1) return a->data[0];
    if (n == 2) return a->data[0] * a->data[3] - a->data[1] * a->data[2];

    NDArray *L, *U;
    if (linalg_lu(a, &L, &U) != 0) return NAN;
    double det = 1.0;
    for (int i = 0; i < n; i++) det *= U->data[i * n + i];
    nd_free(L); nd_free(U);
    return det;
}

/* =============== Matrix Inverse via Gauss-Jordan =============== */

/** @brief 使用Gauss-Jordan消元法（带列主元选取）计算矩阵的逆 */
NDArray* linalg_inv(const NDArray* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) return NULL;
    int n = a->shape[0];
    /* augmented matrix [A|I] */
    double* aug = (double*)malloc(n * 2 * n * sizeof(double));
    if (!aug) return NULL;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aug[i * 2 * n + j] = a->data[i * n + j];
            aug[i * 2 * n + n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < n; col++) {
        /* partial pivoting */
        int max_row = col;
        double max_val = fabs(aug[col * 2 * n + col]);
        for (int row = col + 1; row < n; row++) {
            double v = fabs(aug[row * 2 * n + col]);
            if (v > max_val) { max_val = v; max_row = row; }
        }
        if (max_val < 1e-15) { free(aug); return NULL; }
        if (max_row != col) {
            for (int j = 0; j < 2 * n; j++) {
                double tmp = aug[col * 2 * n + j];
                aug[col * 2 * n + j] = aug[max_row * 2 * n + j];
                aug[max_row * 2 * n + j] = tmp;
            }
        }
        /* scale pivot row */
        double pivot = aug[col * 2 * n + col];
        for (int j = 0; j < 2 * n; j++) aug[col * 2 * n + j] /= pivot;
        /* eliminate column */
        for (int row = 0; row < n; row++) {
            if (row == col) continue;
            double factor = aug[row * 2 * n + col];
            for (int j = 0; j < 2 * n; j++) aug[row * 2 * n + j] -= factor * aug[col * 2 * n + j];
        }
    }

    /* extract inverse */
    int shape2[2] = {n, n};
    NDArray* inv = nd_create(2, shape2);
    if (!inv) { free(aug); return NULL; }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            inv->data[i * n + j] = aug[i * 2 * n + n + j];
    free(aug);
    return inv;
}

/* =============== QR Decomposition (Gram-Schmidt) =============== */

/** @brief Gram-Schmidt正交化的QR分解 */
int linalg_qr(const NDArray* a, NDArray** Q, NDArray** R) {
    if (!a || a->ndim != 2) return -1;
    int m = a->shape[0];
    int n = a->shape[1];
    if (m < n) return -1;
    int shape_mn[2] = {m, n};
    int shape_nn[2] = {n, n};
    *Q = nd_zeros(2, shape_mn);
    *R = nd_zeros(2, shape_nn);
    if (!*Q || !*R) return -1;

    const double* adata = a->data;
    double* qdata = (*Q)->data;
    double* rdata = (*R)->data;

    for (int j = 0; j < n; j++) {
        /* copy column j of A */
        for (int i = 0; i < m; i++) qdata[i * n + j] = adata[i * n + j];

        /* subtract projections */
        for (int k = 0; k < j; k++) {
            double dot = 0.0;
            for (int i = 0; i < m; i++) dot += qdata[i * n + k] * adata[i * n + j];
            rdata[k * n + j] = dot;
            for (int i = 0; i < m; i++) qdata[i * n + j] -= dot * qdata[i * n + k];
        }

        /* normalize */
        double norm = 0.0;
        for (int i = 0; i < m; i++) norm += qdata[i * n + j] * qdata[i * n + j];
        norm = sqrt(norm);
        if (norm < 1e-15) return -1;
        rdata[j * n + j] = norm;
        for (int i = 0; i < m; i++) qdata[i * n + j] /= norm;
    }
    return 0;
}

/* =============== Eigenvalue decomposition =============== */

/** @brief 特征值分解，1x1/2x2用解析解，一般情况用QR迭代法 */
int linalg_eigen(const NDArray* a, NDArray** eigenvalues, NDArray** eigenvectors) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) return -1;
    int n = a->shape[0];

    /* Special case: 1x1 */
    if (n == 1) {
        int s1[1] = {1};
        *eigenvalues = nd_create(1, s1);
        int shape_1[2] = {1, 1};
        *eigenvectors = nd_create(2, shape_1);
        if (!*eigenvalues || !*eigenvectors) return -1;
        (*eigenvalues)->data[0] = a->data[0];
        (*eigenvectors)->data[0] = 1.0;
        return 0;
    }

    /* Special case: 2x2 symmetric - use quadratic formula */
    if (n == 2) {
        double a00 = a->data[0], a01 = a->data[1], a10 = a->data[2], a11 = a->data[3];
        double trace = a00 + a11;
        double det = a00 * a11 - a01 * a10;
        double disc = trace * trace - 4.0 * det;
        if (disc < 0) disc = 0;
        double sqrt_disc = sqrt(disc);
        double lam1 = (trace + sqrt_disc) / 2.0;
        double lam2 = (trace - sqrt_disc) / 2.0;

        int s1[1] = {2};
        *eigenvalues = nd_create(1, s1);
        int shape_2[2] = {2, 2};
        *eigenvectors = nd_create(2, shape_2);
        if (!*eigenvalues || !*eigenvectors) return -1;

        (*eigenvalues)->data[0] = lam1;
        (*eigenvalues)->data[1] = lam2;

        /* Eigenvectors */
        for (int idx = 0; idx < 2; idx++) {
            double lam = idx == 0 ? lam1 : lam2;
            double v0, v1;
            if (fabs(a01) > 1e-15) {
                v0 = a01;
                v1 = lam - a00;
            } else if (fabs(a10) > 1e-15) {
                v0 = lam - a11;
                v1 = a10;
            } else {
                v0 = (idx == 0) ? 1.0 : 0.0;
                v1 = (idx == 0) ? 0.0 : 1.0;
            }
            double norm = sqrt(v0 * v0 + v1 * v1);
            if (norm < 1e-15) { v0 = 1.0; v1 = 0.0; norm = 1.0; }
            (*eigenvectors)->data[idx * 2 + 0] = v0 / norm;
            (*eigenvectors)->data[idx * 2 + 1] = v1 / norm;
        }
        return 0;
    }

    /* General case: QR iteration */
    NDArray* Ak = nd_copy(a);
    if (!Ak) return -1;
    int shape_nn_eig[2] = {n, n};
    *eigenvectors = nd_zeros(2, shape_nn_eig);
    if (!*eigenvectors) { nd_free(Ak); return -1; }
    for (int i = 0; i < n; i++) (*eigenvectors)->data[i * n + i] = 1.0;

    for (int iter = 0; iter < 300; iter++) {
        NDArray *Q, *R;
        if (linalg_qr(Ak, &Q, &R) != 0) { nd_free(Ak); return -1; }
        nd_free(Ak);
        Ak = nd_matmul(R, Q);
        nd_free(R);
        NDArray* newV = nd_matmul(*eigenvectors, Q);
        nd_free(Q);
        nd_free(*eigenvectors);
        *eigenvectors = newV;
        if (!Ak) return -1;

        double off_diag = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (i != j) off_diag += fabs(Ak->data[i * n + j]);
        if (off_diag < 1e-10) break;
    }

    int shape1[1] = {n};
    *eigenvalues = nd_create(1, shape1);
    if (!*eigenvalues) { nd_free(Ak); return -1; }
    for (int i = 0; i < n; i++) (*eigenvalues)->data[i] = Ak->data[i * n + i];
    nd_free(Ak);
    return 0;
}

/* =============== SVD via eigenvalue decomposition of A^T A =============== */

/** @brief 奇异值分解(SVD)，基于A^T A的特征值分解实现 */
int linalg_svd(const NDArray* a, NDArray** U, NDArray** S, NDArray** Vt) {
    if (!a || a->ndim != 2) return -1;
    int m = a->shape[0];
    int n = a->shape[1];
    int k = m < n ? m : n;

    /* Compute A^T A (n x n symmetric) */
    NDArray* At = nd_transpose(a);
    if (!At) return -1;
    NDArray* AtA = nd_matmul(At, a);
    nd_free(At);
    if (!AtA) return -1;

    /* Get eigenvalues and eigenvectors of A^T A using existing eigen function */
    NDArray *evals, *evecs;
    if (linalg_eigen(AtA, &evals, &evecs) != 0) {
        nd_free(AtA);
        return -1;
    }
    nd_free(AtA);

    /* Sort eigenvalues descending */
    int* order = (int*)malloc(n * sizeof(int));
    if (!order) { nd_free(evals); nd_free(evecs); return -1; }
    for (int i = 0; i < n; i++) order[i] = i;
    for (int i = 0; i < n; i++) {
        int max_idx = i;
        for (int j = i + 1; j < n; j++)
            if (evals->data[order[j]] > evals->data[order[max_idx]]) max_idx = j;
        int tmp = order[i]; order[i] = order[max_idx]; order[max_idx] = tmp;
    }

    /* Build S (singular values = sqrt of eigenvalues, only first k) */
    int shape_s[1] = {k};
    *S = nd_create(1, shape_s);
    if (!*S) { free(order); nd_free(evals); nd_free(evecs); return -1; }
    for (int i = 0; i < k; i++) {
        double ev = evals->data[order[i]];
        (*S)->data[i] = sqrt(fabs(ev));
    }

    /* Build Vt (sorted eigenvectors transposed) */
    int shape_nn[2] = {n, n};
    *Vt = nd_create(2, shape_nn);
    if (!*Vt) { free(order); nd_free(evals); nd_free(evecs); return -1; }
    for (int j = 0; j < n; j++) {
        int src = order[j];
        for (int i = 0; i < n; i++) (*Vt)->data[j * n + i] = evecs->data[i * n + src];
    }

    /* Build U = A * V * diag(1/S) */
    int shape_mk[2] = {m, k};
    *U = nd_zeros(2, shape_mk);
    if (!*U) { free(order); nd_free(evals); nd_free(evecs); return -1; }
    for (int j = 0; j < k; j++) {
        double s = (*S)->data[j];
        if (fabs(s) < 1e-15) continue;
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int p = 0; p < n; p++)
                sum += a->data[i * n + p] * evecs->data[p * n + order[j]];
            (*U)->data[i * k + j] = sum / s;
        }
    }

    free(order);
    nd_free(evals);
    nd_free(evecs);
    return 0;
}

/* =============== Linear system solve Ax = b =============== */

/** @brief 使用Gauss-Jordan消元法求解线性方程组Ax=b */
NDArray* linalg_solve(const NDArray* A, const NDArray* b) {
    if (!A || !b || A->ndim != 2 || A->shape[0] != A->shape[1]) return NULL;
    int n = A->shape[0];
    if (b->size != n) return NULL;

    /* Augmented matrix [A|b] */
    double* aug = (double*)malloc(n * (n + 1) * sizeof(double));
    if (!aug) return NULL;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) aug[i * (n + 1) + j] = A->data[i * n + j];
        aug[i * (n + 1) + n] = b->data[i];
    }

    /* Gauss-Jordan with partial pivoting */
    for (int col = 0; col < n; col++) {
        int max_row = col;
        double max_val = fabs(aug[col * (n + 1) + col]);
        for (int row = col + 1; row < n; row++) {
            double v = fabs(aug[row * (n + 1) + col]);
            if (v > max_val) { max_val = v; max_row = row; }
        }
        if (max_val < 1e-15) { free(aug); return NULL; }
        if (max_row != col) {
            for (int j = 0; j <= n; j++) {
                double tmp = aug[col * (n + 1) + j];
                aug[col * (n + 1) + j] = aug[max_row * (n + 1) + j];
                aug[max_row * (n + 1) + j] = tmp;
            }
        }
        double pivot = aug[col * (n + 1) + col];
        for (int j = 0; j <= n; j++) aug[col * (n + 1) + j] /= pivot;
        for (int row = 0; row < n; row++) {
            if (row == col) continue;
            double factor = aug[row * (n + 1) + col];
            for (int j = 0; j <= n; j++) aug[row * (n + 1) + j] -= factor * aug[col * (n + 1) + j];
        }
    }

    int shape1[1] = {n};
    NDArray* x = nd_create(1, shape1);
    if (!x) { free(aug); return NULL; }
    for (int i = 0; i < n; i++) x->data[i] = aug[i * (n + 1) + n];
    free(aug);
    return x;
}

/* =============== Cholesky Decomposition =============== */

/** @brief Cholesky分解，将对称正定矩阵分解为L*L^T */
NDArray* linalg_cholesky(const NDArray* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) return NULL;
    int n = a->shape[0];
    int shape2[2] = {n, n};
    NDArray* L = nd_zeros(2, shape2);
    if (!L) return NULL;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = 0.0;
            for (int k = 0; k < j; k++) sum += L->data[i * n + k] * L->data[j * n + k];
            if (i == j) {
                double val = a->data[i * n + i] - sum;
                if (val < 0) { nd_free(L); return NULL; }
                L->data[i * n + j] = sqrt(val);
            } else {
                if (fabs(L->data[j * n + j]) < 1e-15) { nd_free(L); return NULL; }
                L->data[i * n + j] = (a->data[i * n + j] - sum) / L->data[j * n + j];
            }
        }
    }
    return L;
}

/* =============== Least squares solve =============== */

/** @brief 最小二乘法求解，通过正规方程x=(A^T A)^{-1} A^T b */
NDArray* linalg_lstsq(const NDArray* A, const NDArray* b) {
    /* x = (A^T A)^{-1} A^T b */
    NDArray* At = nd_transpose(A);
    if (!At) return NULL;
    NDArray* AtA = nd_matmul(At, A);
    if (!AtA) { nd_free(At); return NULL; }
    NDArray* AtA_inv = linalg_inv(AtA);
    nd_free(AtA);
    if (!AtA_inv) { nd_free(At); return NULL; }
    NDArray* Atb = nd_matmul(At, b);
    nd_free(At);
    if (!Atb) { nd_free(AtA_inv); return NULL; }
    NDArray* result = nd_matmul(AtA_inv, Atb);
    nd_free(AtA_inv); nd_free(Atb);
    return result;
}
