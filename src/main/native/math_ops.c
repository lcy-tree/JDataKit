/**
 * @file math_ops.c
 * @project JDataKit
 * @brief 数学运算模块——一元数学函数、归约运算、统计函数和比较运算
 *
 * 本文件实现了NDArray上的数学运算，包括：
 * - 一元数学函数：三角函数、指数、对数、取整、符号函数等
 * - 裁剪（clip）操作
 * - 归约运算：sum、mean、min、max、prod、argmin、argmax、var、std
 * - 累积运算：cumsum、cumprod
 * - 统计函数：直方图、百分位数、中位数、相关系数、协方差
 * - 比较运算：等于、不等于、大于、小于等（支持广播）
 * - 条件选择：where
 *
 * @author JDataKit
 */

#include "jdatakit_core.h"

/* =============== 一元数学运算 =============== */

/**
 * @brief 一元运算通用框架
 *
 * 复制输入数组，对每个元素应用函数fn，返回新数组。
 *
 * @param a  输入NDArray
 * @param fn 一元数学函数（如sin、cos、exp等）
 * @return 运算结果的新NDArray
 */
static NDArray* nd_unary_op(const NDArray* a, double (*fn)(double)) {
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 对每个元素逐个应用函数 */
    for (int i = 0; i < out->size; i++) out->data[i] = fn(out->data[i]);
    return out;
}

/** @brief 逐元素绝对值 */         NDArray* nd_abs(const NDArray* a)    { return nd_unary_op(a, fabs); }
/** @brief 逐元素平方根 */         NDArray* nd_sqrt(const NDArray* a)   { return nd_unary_op(a, sqrt); }
/** @brief 逐元素自然指数e^x */     NDArray* nd_exp(const NDArray* a)    { return nd_unary_op(a, exp); }
/** @brief 逐元素自然对数ln(x) */   NDArray* nd_log(const NDArray* a)    { return nd_unary_op(a, log); }
/** @brief 逐元素以2为底的对数 */    NDArray* nd_log2(const NDArray* a)   { return nd_unary_op(a, log2); }
/** @brief 逐元素以10为底的对数 */   NDArray* nd_log10(const NDArray* a)  { return nd_unary_op(a, log10); }
/** @brief 逐元素正弦 */            NDArray* nd_sin(const NDArray* a)    { return nd_unary_op(a, sin); }
/** @brief 逐元素余弦 */            NDArray* nd_cos(const NDArray* a)    { return nd_unary_op(a, cos); }
/** @brief 逐元素正切 */            NDArray* nd_tan(const NDArray* a)    { return nd_unary_op(a, tan); }
/** @brief 逐元素反正弦 */          NDArray* nd_asin(const NDArray* a)   { return nd_unary_op(a, asin); }
/** @brief 逐元素反余弦 */          NDArray* nd_acos(const NDArray* a)   { return nd_unary_op(a, acos); }
/** @brief 逐元素反正切 */          NDArray* nd_atan(const NDArray* a)   { return nd_unary_op(a, atan); }
/** @brief 逐元素双曲正弦 */        NDArray* nd_sinh(const NDArray* a)   { return nd_unary_op(a, sinh); }
/** @brief 逐元素双曲余弦 */        NDArray* nd_cosh(const NDArray* a)   { return nd_unary_op(a, cosh); }
/** @brief 逐元素双曲正切 */        NDArray* nd_tanh(const NDArray* a)   { return nd_unary_op(a, tanh); }
/** @brief 逐元素向下取整 */        NDArray* nd_floor(const NDArray* a)  { return nd_unary_op(a, floor); }
/** @brief 逐元素向上取整 */        NDArray* nd_ceil(const NDArray* a)   { return nd_unary_op(a, ceil); }

/**
 * @brief 符号函数：正数返回1，负数返回-1，零返回0
 *
 * @param x 输入值
 * @return 符号值
 */
static double fn_sign(double x) {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}
/** @brief 逐元素符号函数 */ NDArray* nd_sign(const NDArray* a) { return nd_unary_op(a, fn_sign); }

/**
 * @brief 将NDArray中每个元素裁剪到[lo, hi]范围内
 *
 * 小于lo的值被设为lo，大于hi的值被设为hi。
 *
 * @param a  输入NDArray
 * @param lo 下界
 * @param hi 上界
 * @return 裁剪后的新NDArray
 */
NDArray* nd_clip(const NDArray* a, double lo, double hi) {
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 逐元素裁剪到[lo, hi]范围 */
    for (int i = 0; i < out->size; i++) {
        if (out->data[i] < lo) out->data[i] = lo;
        if (out->data[i] > hi) out->data[i] = hi;
    }
    return out;
}

/* =============== 归约运算 =============== */

/**
 * @brief 计算NDArray所有元素之和
 *
 * @param a 输入NDArray
 * @return 所有元素的总和，NULL输入返回NaN
 */
double nd_sum(const NDArray* a) {
    if (!a) return NAN;
    double s = 0.0;
    for (int i = 0; i < a->size; i++) s += a->data[i];  /* 累加所有元素 */
    return s;
}

/**
 * @brief 计算NDArray所有元素的算术平均值
 *
 * @param a 输入NDArray
 * @return 平均值，空数组返回NaN
 */
double nd_mean(const NDArray* a) {
    if (!a || a->size == 0) return NAN;
    return nd_sum(a) / a->size;  /* 总和除以元素个数 */
}

/**
 * @brief 求NDArray所有元素的最小值
 *
 * 线性扫描所有元素，维护当前最小值。
 *
 * @param a 输入NDArray
 * @return 最小值，空数组返回NaN
 */
double nd_min(const NDArray* a) {
    if (!a || a->size == 0) return NAN;
    double m = a->data[0];
    for (int i = 1; i < a->size; i++) if (a->data[i] < m) m = a->data[i];  /* 更新最小值 */
    return m;
}

/**
 * @brief 求NDArray所有元素的最大值
 *
 * 线性扫描所有元素，维护当前最大值。
 *
 * @param a 输入NDArray
 * @return 最大值，空数组返回NaN
 */
double nd_max(const NDArray* a) {
    if (!a || a->size == 0) return NAN;
    double m = a->data[0];
    for (int i = 1; i < a->size; i++) if (a->data[i] > m) m = a->data[i];  /* 更新最大值 */
    return m;
}

/**
 * @brief 计算NDArray所有元素的乘积
 *
 * @param a 输入NDArray
 * @return 所有元素的乘积
 */
double nd_prod(const NDArray* a) {
    if (!a) return NAN;
    double p = 1.0;
    for (int i = 0; i < a->size; i++) p *= a->data[i];  /* 逐元素累乘 */
    return p;
}

/**
 * @brief 返回NDArray中最小值所在的线性索引
 *
 * @param a 输入NDArray
 * @return 最小值的索引，空数组返回-1
 */
int nd_argmin(const NDArray* a) {
    if (!a || a->size == 0) return -1;
    int idx = 0;
    double m = a->data[0];
    for (int i = 1; i < a->size; i++) {
        if (a->data[i] < m) { m = a->data[i]; idx = i; }  /* 记录最小值及其索引 */
    }
    return idx;
}

/**
 * @brief 返回NDArray中最大值所在的线性索引
 *
 * @param a 输入NDArray
 * @return 最大值的索引，空数组返回-1
 */
int nd_argmax(const NDArray* a) {
    if (!a || a->size == 0) return -1;
    int idx = 0;
    double m = a->data[0];
    for (int i = 1; i < a->size; i++) {
        if (a->data[i] > m) { m = a->data[i]; idx = i; }  /* 记录最大值及其索引 */
    }
    return idx;
}

/**
 * @brief 计算NDArray的总体方差（population variance）
 *
 * 公式：var = sum((x_i - mean)^2) / N
 *
 * @param a 输入NDArray
 * @return 总体方差，元素少于2个返回NaN
 */
double nd_var(const NDArray* a) {
    if (!a || a->size < 2) return NAN;
    double mu = nd_mean(a);  /* 先计算均值 */
    double s = 0.0;
    /* 累加每个元素与均值的偏差的平方 */
    for (int i = 0; i < a->size; i++) {
        double d = a->data[i] - mu;
        s += d * d;
    }
    return s / a->size; /* 总体方差（除以N而非N-1） */
}

/**
 * @brief 计算NDArray的标准差
 *
 * @param a 输入NDArray
 * @return 标准差（方差的平方根）
 */
double nd_std(const NDArray* a) {
    double v = nd_var(a);
    return sqrt(v);
}

/**
 * @brief 计算NDArray的累积和
 *
 * 结果[i] = data[0] + data[1] + ... + data[i]
 *
 * @param a 输入NDArray
 * @return 累积和的新NDArray
 */
NDArray* nd_cumsum(const NDArray* a) {
    if (!a) return NULL;
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 从第二个元素开始，每个元素加上前一个元素的值 */
    for (int i = 1; i < out->size; i++) out->data[i] += out->data[i - 1];
    return out;
}

/**
 * @brief 计算NDArray的累积积
 *
 * 结果[i] = data[0] * data[1] * ... * data[i]
 *
 * @param a 输入NDArray
 * @return 累积积的新NDArray
 */
NDArray* nd_cumprod(const NDArray* a) {
    if (!a) return NULL;
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 从第二个元素开始，每个元素乘以前一个元素的值 */
    for (int i = 1; i < out->size; i++) out->data[i] *= out->data[i - 1];
    return out;
}

/* =============== 统计函数 =============== */

/**
 * @brief 计算NDArray的直方图
 *
 * 将数据范围[min, max]均匀划分为bins个区间，统计每个区间内的元素个数。
 *
 * @param a          输入NDArray
 * @param bins       区间数量
 * @param out_edges  输出参数：存储各区间边界值（可为NULL）
 * @param edges_len  out_edges数组的长度
 * @return 长度为bins的一维NDArray，包含各区间的计数
 */
NDArray* nd_histogram(const NDArray* a, int bins, double* out_edges, int edges_len) {
    if (!a || bins <= 0) return NULL;
    double lo = nd_min(a);   /* 数据最小值 */
    double hi = nd_max(a);   /* 数据最大值 */
    if (lo == hi) hi = lo + 1.0;  /* 避免所有值相同时区间宽度为零 */
    double bin_width = (hi - lo) / bins;  /* 计算每个区间的宽度 */

    /* 如果调用者需要边界值，填充边界数组 */
    if (out_edges && edges_len >= bins + 1) {
        for (int i = 0; i <= bins; i++) out_edges[i] = lo + i * bin_width;
    }

    int shape1[1] = {bins};
    NDArray* counts = nd_zeros(1, shape1);
    if (!counts) return NULL;

    /* 将每个元素分配到对应的区间 */
    for (int i = 0; i < a->size; i++) {
        int bin = (int)((a->data[i] - lo) / bin_width);
        if (bin >= bins) bin = bins - 1;  /* 右边界归入最后一个区间 */
        if (bin < 0) bin = 0;
        counts->data[bin] += 1.0;
    }
    return counts;
}

/**
 * @brief 计算NDArray的第q百分位数
 *
 * 使用线性插值法：先排序，然后在排序后的数组中进行线性插值。
 *
 * @param a 输入NDArray
 * @param q 百分位数（0-100之间）
 * @return 第q百分位数的值
 */
double nd_percentile(const NDArray* a, double q) {
    if (!a || a->size == 0) return NAN;
    NDArray* sorted = nd_sort(a);  /* 先排序 */
    if (!sorted) return NAN;
    /* 计算插值索引 */
    double idx_f = q / 100.0 * (a->size - 1);
    int lo = (int)floor(idx_f);
    int hi = (int)ceil(idx_f);
    if (lo < 0) lo = 0;
    if (hi >= a->size) hi = a->size - 1;
    /* 线性插值：结果 = lo值 * (1-frac) + hi值 * frac */
    double frac = idx_f - lo;
    double result = sorted->data[lo] * (1.0 - frac) + sorted->data[hi] * frac;
    nd_free(sorted);
    return result;
}

/**
 * @brief 计算NDArray的中位数（第50百分位数）
 *
 * @param a 输入NDArray
 * @return 中位数
 */
double nd_median(const NDArray* a) {
    return nd_percentile(a, 50.0);
}

/**
 * @brief 计算两个NDArray的皮尔逊相关系数矩阵
 *
 * 返回2x2的相关系数矩阵，对角线为1.0，反对角线为a和b的相关系数。
 * 公式：r = cov(a,b) / (std(a) * std(b))
 *
 * @param a 第一个NDArray
 * @param b 第二个NDArray（长度必须与a相同）
 * @return 2x2相关系数矩阵NDArray
 */
NDArray* nd_corrcoef(const NDArray* a, const NDArray* b) {
    if (!a || !b || a->size != b->size || a->size < 2) return NULL;
    double ma = nd_mean(a), mb = nd_mean(b);  /* 计算均值 */
    double cov_ab = 0.0, var_a = 0.0, var_b = 0.0;
    /* 一次遍历同时计算协方差和方差 */
    for (int i = 0; i < a->size; i++) {
        double da = a->data[i] - ma;
        double db = b->data[i] - mb;
        cov_ab += da * db;    /* 协方差的分子 */
        var_a += da * da;     /* a的方差分子 */
        var_b += db * db;     /* b的方差分子 */
    }
    double denom = sqrt(var_a * var_b);  /* 标准差的乘积 */
    double corr = denom > 0 ? cov_ab / denom : NAN;

    /* 构建2x2相关系数矩阵 */
    int shape2[2] = {2, 2};
    NDArray* out = nd_create(2, shape2);
    if (!out) return NULL;
    out->data[0] = 1.0;   out->data[1] = corr;  /* [1, r] */
    out->data[2] = corr;  out->data[3] = 1.0;   /* [r, 1] */
    return out;
}

/**
 * @brief 计算NDArray的协方差矩阵（当前实现为1D方差的1x1矩阵）
 *
 * @param a 输入NDArray（视为一维数据）
 * @return 1x1协方差矩阵（即方差）
 */
NDArray* nd_cov_matrix(const NDArray* a) {
    if (!a || a->size < 2) return NULL;
    int shape2[2] = {1, 1};
    NDArray* out = nd_create(2, shape2);
    if (!out) return NULL;
    out->data[0] = nd_var(a);  /* 单变量的协方差矩阵就是方差 */
    return out;
}

/* =============== 比较运算 =============== */

/**
 * @brief 比较运算通用框架（支持广播）
 *
 * 对两个NDArray逐元素进行比较，返回由0.0和1.0组成的NDArray。
 * 支持广播机制，两个数组形状不同时自动扩展。
 *
 * @param a  左操作数NDArray
 * @param b  右操作数NDArray
 * @param fn 比较函数（返回int，非零表示真）
 * @return 比较结果的新NDArray（1.0=真，0.0=假）
 */
static NDArray* nd_comp_op(const NDArray* a, const NDArray* b, int (*fn)(double, double)) {
    int out_ndim;
    int* out_shape = (int*)malloc(64 * sizeof(int));
    if (!broadcast_shape(a, b, &out_ndim, out_shape)) { free(out_shape); return NULL; }
    NDArray* out = nd_create(out_ndim, out_shape);
    if (!out) { free(out_shape); return NULL; }
    /* 通过广播索引获取两个数组的对应元素并比较 */
    for (int i = 0; i < out->size; i++) {
        double va = (a->size == 1) ? a->data[0] : a->data[broadcast_index(i, out_shape, out_ndim, a, NULL)];
        double vb = (b->size == 1) ? b->data[0] : b->data[broadcast_index(i, out_shape, out_ndim, b, NULL)];
        out->data[i] = fn(va, vb) ? 1.0 : 0.0;  /* 比较结果存为1.0或0.0 */
    }
    free(out_shape);
    return out;
}

/* 比较函数定义 */
static int cmp_eq(double a, double b) { return a == b; }  /* 等于 */
static int cmp_ne(double a, double b) { return a != b; }  /* 不等于 */
static int cmp_gt(double a, double b) { return a > b; }   /* 大于 */
static int cmp_lt(double a, double b) { return a < b; }   /* 小于 */
static int cmp_ge(double a, double b) { return a >= b; }  /* 大于等于 */
static int cmp_le(double a, double b) { return a <= b; }  /* 小于等于 */

/** @brief 逐元素相等比较（支持广播） */     NDArray* nd_equal(const NDArray* a, const NDArray* b)        { return nd_comp_op(a, b, cmp_eq); }
/** @brief 逐元素不等比较（支持广播） */     NDArray* nd_not_equal(const NDArray* a, const NDArray* b)    { return nd_comp_op(a, b, cmp_ne); }
/** @brief 逐元素大于比较（支持广播） */     NDArray* nd_greater(const NDArray* a, const NDArray* b)      { return nd_comp_op(a, b, cmp_gt); }
/** @brief 逐元素小于比较（支持广播） */     NDArray* nd_less(const NDArray* a, const NDArray* b)         { return nd_comp_op(a, b, cmp_lt); }
/** @brief 逐元素大于等于比较（支持广播） */ NDArray* nd_greater_equal(const NDArray* a, const NDArray* b) { return nd_comp_op(a, b, cmp_ge); }
/** @brief 逐元素小于等于比较（支持广播） */ NDArray* nd_less_equal(const NDArray* a, const NDArray* b)   { return nd_comp_op(a, b, cmp_le); }

/**
 * @brief 条件选择运算（类似NumPy的np.where）
 *
 * 根据cond数组的值选择a或b中对应位置的元素：
 * - cond非零时取a的值
 * - cond为零时取b的值
 *
 * @param cond 条件NDArray
 * @param a    cond为真时选择的NDArray
 * @param b    cond为假时选择的NDArray
 * @return 选择结果的新NDArray
 */
NDArray* nd_where(const NDArray* cond, const NDArray* a, const NDArray* b) {
    if (!cond || !a || !b) return NULL;
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 遍历每个元素，根据条件值选择来源 */
    for (int i = 0; i < out->size; i++) {
        int ci = (cond->size == 1) ? 0 : i;  /* 支持标量条件 */
        int bi = (b->size == 1) ? 0 : i;     /* 支持标量b */
        if (cond->data[ci] == 0.0) out->data[i] = b->data[bi];  /* 条件为假则取b的值 */
    }
    return out;
}
