/** @file fft_core.c @brief FFT快速傅里叶变换，基于Cooley-Tukey radix-2算法，支持一维和二维变换 @author JDataKit */
#include "jdatakit_core.h"

/* =============== FFT (Cooley-Tukey radix-2) =============== */

/** @brief 计算不小于n的最小2的幂次 */
static int next_power_of_2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

/** @brief Cooley-Tukey radix-2 FFT递归核心，支持正变换和逆变换 */
static void fft_recursive(double* re, double* im, int n, int inverse) {
    if (n <= 1) return;

    /* bit-reversal permutation */
    int logn = 0;
    { int tmp = n; while (tmp > 1) { tmp >>= 1; logn++; } }

    for (int i = 0; i < n; i++) {
        int j = 0;
        for (int k = 0; k < logn; k++) j |= ((i >> k) & 1) << (logn - 1 - k);
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    /* butterfly computation */
    double sign = inverse ? 1.0 : -1.0;
    for (int size = 2; size <= n; size <<= 1) {
        int half = size >> 1;
        double angle = sign * 2.0 * M_PI / size;
        double w_r = cos(angle), w_i = sin(angle);

        for (int i = 0; i < n; i += size) {
            double cur_r = 1.0, cur_i = 0.0;
            for (int j = 0; j < half; j++) {
                int idx1 = i + j;
                int idx2 = i + j + half;
                double t_r = cur_r * re[idx2] - cur_i * im[idx2];
                double t_i = cur_r * im[idx2] + cur_i * re[idx2];
                re[idx2] = re[idx1] - t_r;
                im[idx2] = im[idx1] - t_i;
                re[idx1] += t_r;
                im[idx1] += t_i;
                double new_r = cur_r * w_r - cur_i * w_i;
                cur_i = cur_r * w_i + cur_i * w_r;
                cur_r = new_r;
            }
        }
    }
}

/** @brief 一维快速傅里叶正变换 */
int fft_1d(const double* real_in, const double* imag_in, int n,
           double* real_out, double* imag_out) {
    if (!real_in || !real_out || !imag_out) return -1;
    int padded = next_power_of_2(n);
    memcpy(real_out, real_in, n * sizeof(double));
    if (imag_in) memcpy(imag_out, imag_in, n * sizeof(double));
    else memset(imag_out, 0, n * sizeof(double));
    /* zero-pad */
    memset(real_out + n, 0, (padded - n) * sizeof(double));
    memset(imag_out + n, 0, (padded - n) * sizeof(double));
    fft_recursive(real_out, imag_out, padded, 0);
    return 0;
}

/** @brief 一维快速傅里叶逆变换 */
int ifft_1d(const double* real_in, const double* imag_in, int n,
            double* real_out, double* imag_out) {
    if (!real_in || !real_out || !imag_out) return -1;
    int padded = next_power_of_2(n);
    memcpy(real_out, real_in, n * sizeof(double));
    if (imag_in) memcpy(imag_out, imag_in, n * sizeof(double));
    else memset(imag_out, 0, n * sizeof(double));
    memset(real_out + n, 0, (padded - n) * sizeof(double));
    memset(imag_out + n, 0, (padded - n) * sizeof(double));
    fft_recursive(real_out, imag_out, padded, 1);
    /* normalize */
    for (int i = 0; i < padded; i++) {
        real_out[i] /= padded;
        imag_out[i] /= padded;
    }
    return 0;
}

/** @brief 二维快速傅里叶正变换，按行列分别执行一维FFT */
int fft_2d(const double* real_in, const double* imag_in, int rows, int cols,
           double* real_out, double* imag_out) {
    if (!real_in || !real_out || !imag_out) return -1;
    int padded_rows = next_power_of_2(rows);
    int padded_cols = next_power_of_2(cols);
    int total = padded_rows * padded_cols;

    /* Copy with zero padding */
    double* re = (double*)calloc(total, sizeof(double));
    double* im = (double*)calloc(total, sizeof(double));
    if (!re || !im) { free(re); free(im); return -1; }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            re[i * padded_cols + j] = real_in[i * cols + j];
            if (imag_in) im[i * padded_cols + j] = imag_in[i * cols + j];
        }
    }

    /* FFT on rows */
    for (int i = 0; i < padded_rows; i++) {
        fft_recursive(re + i * padded_cols, im + i * padded_cols, padded_cols, 0);
    }

    /* FFT on columns */
    double* col_re = (double*)malloc(padded_rows * sizeof(double));
    double* col_im = (double*)malloc(padded_rows * sizeof(double));
    if (!col_re || !col_im) { free(re); free(im); free(col_re); free(col_im); return -1; }

    for (int j = 0; j < padded_cols; j++) {
        for (int i = 0; i < padded_rows; i++) {
            col_re[i] = re[i * padded_cols + j];
            col_im[i] = im[i * padded_cols + j];
        }
        fft_recursive(col_re, col_im, padded_rows, 0);
        for (int i = 0; i < padded_rows; i++) {
            re[i * padded_cols + j] = col_re[i];
            im[i * padded_cols + j] = col_im[i];
        }
    }

    memcpy(real_out, re, total * sizeof(double));
    memcpy(imag_out, im, total * sizeof(double));
    free(re); free(im); free(col_re); free(col_im);
    return 0;
}
