/**
 * @file jdatakit_core.h
 * @brief JDataKit 核心头文件 — 定义所有公共数据结构与函数声明
 *
 * 本文件是整个 C 计算引擎的统一入口头文件，包含：
 *   - NDArray  N维数组结构体及全部操作函数声明
 *   - 数学运算（逐元素、归约、统计）
 *   - 线性代数（SVD、特征值、QR、LU、Cholesky）
 *   - 快速傅里叶变换（FFT / IFFT）
 *   - 随机数生成（Mersenne Twister + 多种分布）
 *   - CSV 解析器
 *   - PNG / BMP 图片编码
 *   - Broadcasting 辅助函数
 *
 * @author JDataKit
 * @version 1.0.0
 */
#ifndef JDATAKIT_CORE_H
#define JDATAKIT_CORE_H

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <float.h>

/* 若编译器未定义 M_PI，则手动定义圆周率 */
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================
 *  NDArray — N维数组结构体
 * ======================================================================== */

/**
 * @brief N维数组核心结构体，等价于 NumPy 的 ndarray
 *
 * 内存布局采用行优先（C风格），strides 记录每个维度的步长。
 * owns_data 标记该数组是否拥有 data 缓冲区的所有权（用于判断释放时机）。
 */
typedef struct {
    double* data;      /**< 数据缓冲区，按行优先存储 */
    int     ndim;      /**< 维度数量 */
    int*    shape;     /**< 各维度大小，长度为 ndim */
    int*    strides;   /**< 各维度步长，长度为 ndim */
    int     size;      /**< 元素总数 = shape 各维之积 */
    int     owns_data; /**< 1 = 拥有 data（free时释放），0 = 借用外部内存 */
} NDArray;

/* ========================================================================
 *  数组创建与销毁
 * ======================================================================== */

/** @brief 创建指定形状的零初始化数组 */
NDArray* nd_create(int ndim, const int* shape);
/** @brief 从已有数据创建数组（深拷贝 data） */
NDArray* nd_create_from_data(const double* data, int ndim, const int* shape);
/** @brief 创建全零数组 */
NDArray* nd_zeros(int ndim, const int* shape);
/** @brief 创建全一数组 */
NDArray* nd_ones(int ndim, const int* shape);
/** @brief 创建等差序列 [start, start+step, start+2*step, ...） */
NDArray* nd_arange(double start, double stop, double step);
/** @brief 创建等间距序列，在 [start, stop] 区间内取 num 个点 */
NDArray* nd_linspace(double start, double stop, int num);
/** @brief 释放数组及其内部缓冲区 */
void     nd_free(NDArray* arr);
/** @brief 深拷贝数组 */
NDArray* nd_copy(const NDArray* arr);
/** @brief 重塑数组形状（元素总数必须不变） */
NDArray* nd_reshape(const NDArray* arr, int ndim, const int* new_shape);
/** @brief 转置数组（反转所有维度） */
NDArray* nd_transpose(const NDArray* arr);
/** @brief 展平为一维数组 */
NDArray* nd_flatten(const NDArray* arr);

/* ========================================================================
 *  逐元素算术运算（支持 Broadcasting）
 * ======================================================================== */

/** @brief 逐元素加法 a + b（自动广播） */
NDArray* nd_add(const NDArray* a, const NDArray* b);
/** @brief 逐元素减法 a - b */
NDArray* nd_sub(const NDArray* a, const NDArray* b);
/** @brief 逐元素乘法 a * b */
NDArray* nd_mul(const NDArray* a, const NDArray* b);
/** @brief 逐元素除法 a / b（除零返回 NaN） */
NDArray* nd_div(const NDArray* a, const NDArray* b);
/** @brief 逐元素幂运算 a ^ b */
NDArray* nd_pow(const NDArray* a, const NDArray* b);
/** @brief 逐元素取模 a % b */
NDArray* nd_mod(const NDArray* a, const NDArray* b);

/** @brief 数组与标量加法 a + s */
NDArray* nd_add_scalar(const NDArray* a, double s);
/** @brief 数组与标量减法 a - s */
NDArray* nd_sub_scalar(const NDArray* a, double s);
/** @brief 数组与标量乘法 a * s */
NDArray* nd_mul_scalar(const NDArray* a, double s);
/** @brief 数组与标量除法 a / s */
NDArray* nd_div_scalar(const NDArray* a, double s);
/** @brief 数组的标量幂运算 a ^ s */
NDArray* nd_pow_scalar(const NDArray* a, double s);

/* ========================================================================
 *  数学函数（逐元素）
 * ======================================================================== */

NDArray* nd_abs(const NDArray* a);    /**< @brief 绝对值 */
NDArray* nd_sqrt(const NDArray* a);   /**< @brief 平方根 */
NDArray* nd_exp(const NDArray* a);    /**< @brief 自然指数 e^x */
NDArray* nd_log(const NDArray* a);    /**< @brief 自然对数 ln(x) */
NDArray* nd_log2(const NDArray* a);   /**< @brief 以2为底的对数 */
NDArray* nd_log10(const NDArray* a);  /**< @brief 以10为底的对数 */
NDArray* nd_sin(const NDArray* a);     /**< @brief 正弦 sin(x) */
NDArray* nd_cos(const NDArray* a);     /**< @brief 余弦 cos(x) */
NDArray* nd_tan(const NDArray* a);     /**< @brief 正切 tan(x) */
NDArray* nd_asin(const NDArray* a);    /**< @brief 反正弦 arcsin(x) */
NDArray* nd_acos(const NDArray* a);    /**< @brief 反余弦 arccos(x) */
NDArray* nd_atan(const NDArray* a);    /**< @brief 反正切 arctan(x) */
NDArray* nd_sinh(const NDArray* a);    /**< @brief 双曲正弦 sinh(x) */
NDArray* nd_cosh(const NDArray* a);    /**< @brief 双曲余弦 cosh(x) */
NDArray* nd_tanh(const NDArray* a);    /**< @brief 双曲正切 tanh(x) */
NDArray* nd_floor(const NDArray* a);   /**< @brief 向下取整 */
NDArray* nd_ceil(const NDArray* a);    /**< @brief 向上取整 */
NDArray* nd_clip(const NDArray* a, double lo, double hi); /**< @brief 将元素裁剪到 [lo, hi] 区间 */
NDArray* nd_sign(const NDArray* a);    /**< @brief 符号函数（正→1, 负→-1, 零→0） */

/* ========================================================================
 *  归约运算（将数组压缩为标量或降维数组）
 * ======================================================================== */

double   nd_sum(const NDArray* a);     /**< @brief 所有元素之和 */
double   nd_mean(const NDArray* a);    /**< @brief 算术平均值 */
double   nd_min(const NDArray* a);     /**< @brief 最小值 */
double   nd_max(const NDArray* a);     /**< @brief 最大值 */
double   nd_std(const NDArray* a);     /**< @brief 总体标准差 */
double   nd_var(const NDArray* a);     /**< @brief 总体方差 */
double   nd_prod(const NDArray* a);    /**< @brief 所有元素之积 */
int      nd_argmin(const NDArray* a);  /**< @brief 最小值的线性索引 */
int      nd_argmax(const NDArray* a);  /**< @brief 最大值的线性索引 */
NDArray* nd_cumsum(const NDArray* a);  /**< @brief 累加和 */
NDArray* nd_cumprod(const NDArray* a); /**< @brief 累乘积 */

/* ========================================================================
 *  矩阵运算
 * ======================================================================== */

/** @brief 向量点积 / 矩阵乘法（别名） */
NDArray* nd_dot(const NDArray* a, const NDArray* b);
/** @brief 矩阵乘法（支持 2D×2D、2D×1D、1D×1D 点积） */
NDArray* nd_matmul(const NDArray* a, const NDArray* b);

/* ========================================================================
 *  排序
 * ======================================================================== */

/** @brief 返回排序后的新数组（升序，不修改原数组） */
NDArray* nd_sort(const NDArray* a);
/** @brief 返回排序后的索引数组（argsort） */
NDArray* nd_argsort(const NDArray* a);
/** @brief 原地排序（直接修改传入数组） */
void     nd_sort_inplace(NDArray* a);

/* ========================================================================
 *  统计函数
 * ======================================================================== */

/** @brief 直方图统计，将元素分配到 bins 个等宽区间，结果写入 out_edges */
NDArray* nd_histogram(const NDArray* a, int bins, double* out_edges, int edges_len);
/** @brief 第 q 百分位数（q ∈ [0, 100]），使用线性插值 */
double   nd_percentile(const NDArray* a, double q);
/** @brief 中位数（第50百分位数） */
double   nd_median(const NDArray* a);
/** @brief 两个等长向量的 Pearson 相关系数矩阵（2×2） */
NDArray* nd_corrcoef(const NDArray* a, const NDArray* b);
/** @brief 一维数组的协方差矩阵（1×1，即总体方差） */
NDArray* nd_cov_matrix(const NDArray* a);

/* ========================================================================
 *  比较运算（返回 0.0 / 1.0 的 NDArray）
 * ======================================================================== */

NDArray* nd_equal(const NDArray* a, const NDArray* b);         /**< @brief a == b */
NDArray* nd_not_equal(const NDArray* a, const NDArray* b);     /**< @brief a != b */
NDArray* nd_greater(const NDArray* a, const NDArray* b);       /**< @brief a > b */
NDArray* nd_less(const NDArray* a, const NDArray* b);          /**< @brief a < b */
NDArray* nd_greater_equal(const NDArray* a, const NDArray* b); /**< @brief a >= b */
NDArray* nd_less_equal(const NDArray* a, const NDArray* b);    /**< @brief a <= b */
/** @brief 条件选择：cond 非零取 a，否则取 b */
NDArray* nd_where(const NDArray* cond, const NDArray* a, const NDArray* b);

/* ========================================================================
 *  线性代数
 * ======================================================================== */

/** @brief 方阵求逆（Gauss-Jordan 消元 + 部分主元） */
NDArray* linalg_inv(const NDArray* a);
/** @brief 方阵行列式（通过 LU 分解计算） */
double   linalg_det(const NDArray* a);
/** @brief 奇异值分解 A = U * diag(S) * Vt，成功返回 0 */
int      linalg_svd(const NDArray* a, NDArray** U, NDArray** S, NDArray** Vt);
/** @brief 实对称矩阵特征值分解，成功返回 0 */
int      linalg_eigen(const NDArray* a, NDArray** eigenvalues, NDArray** eigenvectors);
/** @brief 解线性方程组 Ax = b（Gauss-Jordan 消元） */
NDArray* linalg_solve(const NDArray* A, const NDArray* b);
/** @brief QR 分解（Gram-Schmidt 正交化），成功返回 0 */
int      linalg_qr(const NDArray* a, NDArray** Q, NDArray** R);
/** @brief Cholesky 分解（正定对称矩阵 A = L * L^T） */
NDArray* linalg_cholesky(const NDArray* a);
/** @brief LU 分解（无主元），成功返回 0 */
int      linalg_lu(const NDArray* a, NDArray** L, NDArray** U);
/** @brief 最小二乘解 x = (A^T A)^{-1} A^T b */
NDArray* linalg_lstsq(const NDArray* A, const NDArray* b);

/* ========================================================================
 *  快速傅里叶变换（FFT）
 * ======================================================================== */

/** @brief 一维 FFT（Cooley-Tukey radix-2），输入实数信号，输出交织复数 */
int      fft_1d(const double* real_in, const double* imag_in, int n,
                double* real_out, double* imag_out);
/** @brief 一维逆 FFT，归一化后输出实数部分 */
int      ifft_1d(const double* real_in, const double* imag_in, int n,
                 double* real_out, double* imag_out);
/** @brief 二维 FFT（先对行做 FFT，再对列做 FFT） */
int      fft_2d(const double* real_in, const double* imag_in, int rows, int cols,
                double* real_out, double* imag_out);

/* ========================================================================
 *  随机数生成（Mersenne Twister PRNG）
 * ======================================================================== */

/** @brief 设置随机种子（默认种子 5489） */
void     rand_set_seed(unsigned long seed);
/** @brief 均匀分布 U(low, high) */
double   rand_uniform(double low, double high);
/** @brief 正态分布 N(mean, std^2)（Box-Muller 变换） */
double   rand_normal(double mean, double std);
/** @brief 二项分布 Bin(n, p) */
int      rand_binomial(int n, double p);
/** @brief 泊松分布 Poisson(lambda) */
int      rand_poisson(double lambda);
/** @brief 指数分布 Exp(lambda) */
double   rand_exponential(double lambda);
/** @brief 伽马分布 Gamma(alpha, beta)（Marsaglia-Tsang 方法） */
double   rand_gamma(double alpha, double beta);
/** @brief 生成均匀分布的 NDArray */
NDArray* rand_array_uniform(int ndim, const int* shape, double low, double high);
/** @brief 生成正态分布的 NDArray */
NDArray* rand_array_normal(int ndim, const int* shape, double mean, double std);
/** @brief 从数组 a 中随机抽取 size 个元素（可重复） */
NDArray* rand_choice(const NDArray* a, int size, int replace);

/* ========================================================================
 *  CSV 解析器
 * ======================================================================== */

/**
 * @brief CSV 解析结果结构体
 *
 * 存储解析后的列数据和表头信息。
 * data 是一个二维数组：data[col][row]，按列存储。
 */
typedef struct {
    double** data;      /**< 列数据数组，data[col][row] */
    int      n_rows;    /**< 数据行数（不含表头） */
    int      n_cols;    /**< 列数 */
    int      has_header;/**< 是否有表头行 */
    char**   headers;   /**< 表头字符串数组，长度为 n_cols */
} CsvData;

/** @brief 解析 CSV 文件，返回 CsvData 结构体指针 */
CsvData* csv_parse(const char* filepath, char delimiter, int has_header);
/** @brief 释放 CsvData 及其所有内部缓冲区 */
void     csv_free(CsvData* csv);

/* ========================================================================
 *  图片编码（纯 C 实现，无外部依赖）
 * ======================================================================== */

/** @brief 将 RGBA 像素数据编码为 PNG 文件（使用 store-mode deflate 压缩） */
int png_encode(const unsigned char* rgba, int width, int height, const char* filepath);
int bmp_encode(const unsigned char* rgba, int width, int height, const char* filepath);

/* =============== Broadcasting helpers =============== */

static inline int compute_size(int ndim, const int* shape) {
    int size = 1;
    for (int i = 0; i < ndim; i++) size *= shape[i];
    return size;
}

static inline void compute_strides(int ndim, const int* shape, int* strides) {
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
}

static inline int flat_index(const int* indices, const int* strides, int ndim) {
    int idx = 0;
    for (int i = 0; i < ndim; i++) {
        idx += indices[i] * strides[i];
    }
    return idx;
}

/* Broadcasting helpers (defined in ndarray_core.c) */
int broadcast_shape(const NDArray* a, const NDArray* b, int* out_ndim, int* out_shape);
int broadcast_index(int linear_idx, const int* out_shape, int out_ndim,
                    const NDArray* arr, const int* arr_strides_computed);

#endif /* JDATAKIT_CORE_H */
