/**
 * @file ndarray_core.c
 * @project JDataKit
 * @brief NDArray核心实现——多维数组的内存管理、创建、算术运算、广播机制及矩阵乘法
 *
 * 本文件实现了JDataKit中NDArray（多维数组）的核心功能，包括：
 * - 各种数组创建方式（零数组、全一数组、等差数列、等距数列）
 * - 数组内存的分配与释放
 * - 形状变换（reshape、transpose、flatten）
 * - 广播（broadcasting）机制，支持不同形状数组间的运算
 * - 逐元素算术运算（加减乘除、幂、取模）
 * - 标量运算
 * - 矩阵乘法（支持1D点积、2D矩阵乘、矩阵-向量乘）
 *
 * @author JDataKit
 */

#include "jdatakit_core.h"

/* =============== 数组创建 =============== */

/**
 * @brief 创建一个指定维度和形状的NDArray，数据初始化为零
 *
 * 分配NDArray结构体、形状数组、步幅数组和数据缓冲区。
 * 使用calloc确保数据区初始为全零。
 *
 * @param ndim  数组维度数
 * @param shape 各维度大小的数组，长度为ndim
 * @return 成功返回NDArray指针，内存分配失败返回NULL
 */
NDArray* nd_create(int ndim, const int* shape) {
    NDArray* arr = (NDArray*)malloc(sizeof(NDArray));   /* 分配NDArray结构体 */
    if (!arr) return NULL;
    arr->ndim = ndim;
    arr->shape = (int*)malloc(ndim * sizeof(int));      /* 分配形状数组 */
    arr->strides = (int*)malloc(ndim * sizeof(int));    /* 分配步幅数组 */
    if (!arr->shape || !arr->strides) { free(arr); return NULL; }
    memcpy(arr->shape, shape, ndim * sizeof(int));      /* 复制形状信息 */
    compute_strides(ndim, shape, arr->strides);          /* 根据形状计算步幅 */
    arr->size = compute_size(ndim, shape);               /* 计算总元素数 */
    arr->data = (double*)calloc(arr->size, sizeof(double)); /* 分配数据缓冲区并初始化为零 */
    if (!arr->data) { free(arr->shape); free(arr->strides); free(arr); return NULL; }
    arr->owns_data = 1;   /* 标记拥有数据，释放时需一并释放数据缓冲区 */
    return arr;
}

/**
 * @brief 从已有数据创建NDArray的副本
 *
 * 先创建一个新的空NDArray，然后将源数据复制到新数组中。
 *
 * @param data  源数据指针
 * @param ndim  维度数
 * @param shape 各维度大小的数组
 * @return 成功返回NDArray指针，失败返回NULL
 */
NDArray* nd_create_from_data(const double* data, int ndim, const int* shape) {
    NDArray* arr = nd_create(ndim, shape);
    if (!arr) return NULL;
    memcpy(arr->data, data, arr->size * sizeof(double)); /* 将源数据复制到新数组 */
    return arr;
}

/**
 * @brief 创建全零NDArray
 *
 * 利用nd_create内部calloc的特性，数据自动初始化为零。
 *
 * @param ndim  维度数
 * @param shape 各维度大小的数组
 * @return NDArray指针，失败返回NULL
 */
NDArray* nd_zeros(int ndim, const int* shape) {
    return nd_create(ndim, shape); /* calloc自动将内存初始化为零 */
}

/**
 * @brief 创建全一NDArray
 *
 * 先创建全零数组，然后将所有元素设为1.0。
 *
 * @param ndim  维度数
 * @param shape 各维度大小的数组
 * @return NDArray指针，失败返回NULL
 */
NDArray* nd_ones(int ndim, const int* shape) {
    NDArray* arr = nd_create(ndim, shape);
    if (!arr) return NULL;
    /* 将每个元素赋值为1.0 */
    for (int i = 0; i < arr->size; i++) arr->data[i] = 1.0;
    return arr;
}

/**
 * @brief 创建等差数列的一维NDArray（类似NumPy的arange）
 *
 * 生成从start开始、以step为步长、直到stop（不含）的一维数组。
 * 例如：nd_arange(0, 5, 1) => [0, 1, 2, 3, 4]
 *
 * @param start 起始值
 * @param stop  终止值（不含）
 * @param step  步长，不能为0
 * @return 一维NDArray指针，参数无效返回NULL
 */
NDArray* nd_arange(double start, double stop, double step) {
    if (step == 0.0) return NULL;   /* 步长不能为零 */
    /* 计算元素个数：ceil((stop - start) / step) */
    int size = (int)ceil((stop - start) / step);
    if (size <= 0) size = 0;
    /* 手动构建一维NDArray结构 */
    NDArray* arr = (NDArray*)malloc(sizeof(NDArray));
    if (!arr) return NULL;
    arr->ndim = 1;
    arr->shape = (int*)malloc(sizeof(int));
    arr->strides = (int*)malloc(sizeof(int));
    arr->shape[0] = size;
    arr->strides[0] = 1;
    arr->size = size;
    arr->data = (double*)malloc(size * sizeof(double));
    if (!arr->data) { free(arr->shape); free(arr->strides); free(arr); return NULL; }
    arr->owns_data = 1;
    /* 按等差公式填充数据: data[i] = start + i * step */
    for (int i = 0; i < size; i++) arr->data[i] = start + i * step;
    return arr;
}

/**
 * @brief 创建等间距的一维NDArray（类似NumPy的linspace）
 *
 * 在[start, stop]区间内均匀取num个点（包含两端点）。
 * 例如：nd_linspace(0, 1, 5) => [0, 0.25, 0.5, 0.75, 1.0]
 *
 * @param start 起始值
 * @param stop  终止值（包含）
 * @param num   采样点数量，必须大于0
 * @return 一维NDArray指针，参数无效返回NULL
 */
NDArray* nd_linspace(double start, double stop, int num) {
    if (num <= 0) return NULL;
    NDArray* arr = (NDArray*)malloc(sizeof(NDArray));
    if (!arr) return NULL;
    arr->ndim = 1;
    arr->shape = (int*)malloc(sizeof(int));
    arr->strides = (int*)malloc(sizeof(int));
    arr->shape[0] = num;
    arr->strides[0] = 1;
    arr->size = num;
    arr->data = (double*)malloc(num * sizeof(double));
    if (!arr->data) { free(arr->shape); free(arr->strides); free(arr); return NULL; }
    arr->owns_data = 1;
    if (num == 1) {
        /* 只有一个点时，直接返回start */
        arr->data[0] = start;
    } else {
        /* 计算步长并填充: step = (stop - start) / (num - 1) */
        double step = (stop - start) / (num - 1);
        for (int i = 0; i < num; i++) arr->data[i] = start + i * step;
    }
    return arr;
}

/**
 * @brief 释放NDArray及其所有相关内存
 *
 * 释放顺序：数据缓冲区（仅当owns_data为1时）、形状数组、步幅数组、结构体本身。
 * 对NULL指针安全。
 *
 * @param arr 要释放的NDArray指针
 */
void nd_free(NDArray* arr) {
    if (!arr) return;
    if (arr->owns_data && arr->data) free(arr->data);  /* 仅释放拥有所有权的数据 */
    if (arr->shape) free(arr->shape);
    if (arr->strides) free(arr->strides);
    free(arr);
}

/**
 * @brief 深拷贝一个NDArray
 *
 * 创建与源数组形状和数据完全相同的新数组。
 *
 * @param arr 源NDArray指针
 * @return 新的NDArray副本，失败返回NULL
 */
NDArray* nd_copy(const NDArray* arr) {
    if (!arr) return NULL;
    return nd_create_from_data(arr->data, arr->ndim, arr->shape);
}

/* =============== 形状变换（reshape / transpose / flatten） =============== */

/**
 * @brief 重塑NDArray的形状（不改变数据）
 *
 * 要求新形状的总元素数与原数组相同。数据以行优先顺序复制到新数组。
 *
 * @param arr       源NDArray
 * @param ndim      新形状的维度数
 * @param new_shape 新形状数组
 * @return 新的NDArray指针，形状不兼容返回NULL
 */
NDArray* nd_reshape(const NDArray* arr, int ndim, const int* new_shape) {
    int new_size = compute_size(ndim, new_shape);
    if (new_size != arr->size) return NULL;  /* 新旧元素总数必须一致 */
    NDArray* out = (NDArray*)malloc(sizeof(NDArray));
    if (!out) return NULL;
    out->ndim = ndim;
    out->shape = (int*)malloc(ndim * sizeof(int));
    out->strides = (int*)malloc(ndim * sizeof(int));
    memcpy(out->shape, new_shape, ndim * sizeof(int));
    compute_strides(ndim, new_shape, out->strides);  /* 重新计算步幅 */
    out->size = new_size;
    out->data = (double*)malloc(new_size * sizeof(double));
    if (!out->data) { free(out->shape); free(out->strides); free(out); return NULL; }
    out->owns_data = 1;
    memcpy(out->data, arr->data, new_size * sizeof(double)); /* 按行优先顺序复制数据 */
    return out;
}

/**
 * @brief 转置NDArray（逆转所有维度的顺序）
 *
 * 对于2D数组等价于矩阵转置。通过计算目标索引到源索引的映射完成数据重排。
 * 对于1D数组或标量，直接返回副本。
 *
 * @param arr 源NDArray
 * @return 转置后的新NDArray，失败返回NULL
 */
NDArray* nd_transpose(const NDArray* arr) {
    if (!arr || arr->ndim < 2) return nd_copy(arr);  /* 1D数组无需转置，直接返回副本 */
    /* 计算维度排列：逆转所有维度 */
    int* new_shape = (int*)malloc(arr->ndim * sizeof(int));
    int* perm = (int*)malloc(arr->ndim * sizeof(int));
    for (int i = 0; i < arr->ndim; i++) {
        perm[i] = arr->ndim - 1 - i;         /* 维度排列：倒序 */
        new_shape[i] = arr->shape[perm[i]];   /* 新形状 = 按排列重排原形状 */
    }
    NDArray* out = nd_create(arr->ndim, new_shape);
    if (!out) { free(new_shape); free(perm); return NULL; }

    int* idx = (int*)calloc(arr->ndim, sizeof(int));
    /* 遍历输出数组的每个线性索引，映射回源数组的对应位置 */
    for (int i = 0; i < arr->size; i++) {
        int tmp = i;
        int src_idx = 0;
        /* 将输出的线性索引转换为多维坐标，再映射回源数组的线性索引 */
        for (int d = arr->ndim - 1; d >= 0; d--) {
            int coord = tmp % out->shape[d];   /* 提取当前维度的坐标 */
            tmp /= out->shape[d];
            src_idx += coord * arr->strides[perm[d]];  /* 利用排列映射到源索引 */
        }
        out->data[i] = arr->data[src_idx];
    }
    free(idx); free(new_shape); free(perm);
    return out;
}

/**
 * @brief 将NDArray展平为一维数组
 *
 * 等价于reshape(arr, {arr->size})。
 *
 * @param arr 源NDArray
 * @return 一维NDArray副本
 */
NDArray* nd_flatten(const NDArray* arr) {
    int shape1[1] = { arr->size };
    return nd_reshape(arr, 1, shape1);
}

/* =============== 广播辅助函数 =============== */

/**
 * @brief 计算两个NDArray广播后的输出形状
 *
 * 广播规则（与NumPy一致）：
 * - 从最后一个维度开始向前对齐
 * - 尺寸为1的维度可扩展至任意大小
 * - 两个维度大小不相等且都不是1时，广播失败
 *
 * @param a         第一个NDArray
 * @param b         第二个NDArray
 * @param out_ndim  输出参数：广播后的维度数
 * @param out_shape 输出参数：广播后的形状数组（需预分配足够空间）
 * @return 成功返回1，形状不兼容返回0
 */
int broadcast_shape(const NDArray* a, const NDArray* b, int* out_ndim, int* out_shape) {
    int max_ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    *out_ndim = max_ndim;
    for (int i = 0; i < max_ndim; i++) {
        /* 从右侧对齐，较短的形状前面补1 */
        int da = i < max_ndim - a->ndim ? 1 : a->shape[i - (max_ndim - a->ndim)];
        int db = i < max_ndim - b->ndim ? 1 : b->shape[i - (max_ndim - b->ndim)];
        if (da != db && da != 1 && db != 1) return 0; /* 不兼容：维度不等且均不为1 */
        out_shape[i] = da > db ? da : db;  /* 取较大值作为广播后的维度大小 */
    }
    return 1;
}

/**
 * @brief 根据广播规则将输出线性索引映射到源NDArray的线性索引
 *
 * 对于维度大小为1的维度，坐标映射为0（即广播扩展时复用该维度的数据）。
 *
 * @param linear_idx  输出数组中的线性索引
 * @param out_shape   输出数组的形状
 * @param out_ndim    输出数组的维度数
 * @param arr         源NDArray
 * @param arr_strides_computed 未使用（保留参数）
 * @return 源NDArray中对应的线性索引
 */
int broadcast_index(int linear_idx, const int* out_shape, int out_ndim,
                           const NDArray* arr, const int* arr_strides_computed) {
    int idx = 0;
    int tmp = linear_idx;
    int offset = out_ndim - arr->ndim;  /* 计算维度偏移量（较短形状前面补了1） */
    for (int d = out_ndim - 1; d >= 0; d--) {
        int coord = tmp % out_shape[d];  /* 提取当前维度的坐标 */
        tmp /= out_shape[d];
        int arr_d = d - offset;
        if (arr_d >= 0) {
            int arr_dim_size = arr->shape[arr_d];
            /* 如果该维度大小为1，则映射坐标为0（广播复用） */
            int effective_coord = (arr_dim_size == 1) ? 0 : coord;
            idx += effective_coord * arr->strides[arr_d];
        }
    }
    return idx;
}

/* =============== 二元广播运算 =============== */

/** 二元函数指针类型，接收两个double参数，返回double结果 */
typedef double (*binary_fn)(double, double);

/**
 * @brief 执行支持广播的二元逐元素运算
 *
 * 先计算广播后的形状，然后对输出数组每个元素，
 * 通过broadcast_index映射到两个源数组的对应元素，再调用函数fn计算结果。
 * 特殊优化：当某一方为标量（size==1）时，直接使用该标量值。
 *
 * @param a  左操作数NDArray
 * @param b  右操作数NDArray
 * @param fn 二元运算函数
 * @return 运算结果的新NDArray，失败返回NULL
 */
static NDArray* nd_binary_op(const NDArray* a, const NDArray* b, binary_fn fn) {
    int out_ndim;
    int* out_shape = (int*)malloc(64 * sizeof(int)); /* 最多支持64维 */
    if (!broadcast_shape(a, b, &out_ndim, out_shape)) { free(out_shape); return NULL; }
    NDArray* out = nd_create(out_ndim, out_shape);
    if (!out) { free(out_shape); return NULL; }

    int is_a_scalar = (a->size == 1);  /* 判断a是否为标量 */
    int is_b_scalar = (b->size == 1);  /* 判断b是否为标量 */

    /* 遍历输出数组的每个元素，通过广播索引获取操作数并计算 */
    for (int i = 0; i < out->size; i++) {
        double va, vb;
        if (is_a_scalar) va = a->data[0];
        else va = a->data[broadcast_index(i, out_shape, out_ndim, a, NULL)];
        if (is_b_scalar) vb = b->data[0];
        else vb = b->data[broadcast_index(i, out_shape, out_ndim, b, NULL)];
        out->data[i] = fn(va, vb);
    }
    free(out_shape);
    return out;
}

/* 二元运算函数：加、减、乘、除、幂、取模 */
static double fn_add(double a, double b) { return a + b; }
static double fn_sub(double a, double b) { return a - b; }
static double fn_mul(double a, double b) { return a * b; }
static double fn_div(double a, double b) { return b != 0.0 ? a / b : NAN; }  /* 除零返回NaN */
static double fn_pow(double a, double b) { return pow(a, b); }
static double fn_mod(double a, double b) { return b != 0.0 ? fmod(a, b) : NAN; }  /* 模零返回NaN */

/** @brief 逐元素加法（支持广播） */  NDArray* nd_add(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_add); }
/** @brief 逐元素减法（支持广播） */  NDArray* nd_sub(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_sub); }
/** @brief 逐元素乘法（支持广播） */  NDArray* nd_mul(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_mul); }
/** @brief 逐元素除法（支持广播） */  NDArray* nd_div(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_div); }
/** @brief 逐元素幂运算（支持广播） */ NDArray* nd_pow(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_pow); }
/** @brief 逐元素取模（支持广播） */  NDArray* nd_mod(const NDArray* a, const NDArray* b) { return nd_binary_op(a, b, fn_mod); }

/* =============== 标量运算 =============== */

/**
 * @brief 执行NDArray与标量的二元运算
 *
 * 先复制源数组，然后对每个元素与标量s应用函数fn。
 *
 * @param a  源NDArray
 * @param s  标量值
 * @param fn 二元运算函数
 * @return 运算结果的新NDArray
 */
static NDArray* nd_scalar_op(const NDArray* a, double s, binary_fn fn) {
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    /* 对每个元素与标量执行运算 */
    for (int i = 0; i < out->size; i++) out->data[i] = fn(out->data[i], s);
    return out;
}

/* 反向减法和反向除法，用于标量减数组和标量除数组 */
static double fn_rsub(double a, double b) { return b - a; }   /* b - a */
static double fn_rdiv(double a, double b) { return a != 0.0 ? b / a : NAN; }  /* b / a */

/** @brief 数组加标量 */   NDArray* nd_add_scalar(const NDArray* a, double s) { return nd_scalar_op(a, s, fn_add); }
/** @brief 数组减标量 */   NDArray* nd_sub_scalar(const NDArray* a, double s) { return nd_scalar_op(a, s, fn_sub); }
/** @brief 数组乘标量 */   NDArray* nd_mul_scalar(const NDArray* a, double s) { return nd_scalar_op(a, s, fn_mul); }
/** @brief 数组除标量 */   NDArray* nd_div_scalar(const NDArray* a, double s) { return nd_scalar_op(a, s, fn_div); }
/** @brief 数组的标量幂 */ NDArray* nd_pow_scalar(const NDArray* a, double s) { return nd_scalar_op(a, s, fn_pow); }

/* =============== 矩阵乘法 =============== */

/**
 * @brief 矩阵乘法的便捷入口（委托给nd_matmul）
 *
 * @param a 左操作数
 * @param b 右操作数
 * @return 乘积结果
 */
NDArray* nd_dot(const NDArray* a, const NDArray* b) {
    return nd_matmul(a, b);
}

/**
 * @brief 矩阵乘法（支持多种维度组合）
 *
 * 支持以下情况：
 * 1. 1D x 1D：向量点积，返回标量（包装为size=1的1D数组）
 * 2. 2D x 2D：标准矩阵乘法 (m,k) x (k,n) -> (m,n)
 * 3. 2D x 1D：矩阵-向量乘法 (m,k) x (k,) -> (m,)
 *
 * 使用经典的三重循环算法实现。
 *
 * @param a 左操作数
 * @param b 右操作数
 * @return 乘积结果的新NDArray，维度不兼容返回NULL
 */
NDArray* nd_matmul(const NDArray* a, const NDArray* b) {
    if (!a || !b) return NULL;

    /* 情况1：1D向量点积 —— 对应元素相乘再求和 */
    if (a->ndim == 1 && b->ndim == 1 && a->size == b->size) {
        double sum = 0.0;
        for (int i = 0; i < a->size; i++) sum += a->data[i] * b->data[i];
        int shape1[1] = {1};
        NDArray* out = nd_create(1, shape1);
        if (out) out->data[0] = sum;
        return out;
    }

    /* 情况2：2D矩阵乘法 —— (m,k) x (k,n) -> (m,n) 三重循环 */
    if (a->ndim >= 2 && b->ndim >= 2) {
        int m = a->shape[a->ndim - 2];   /* A的行数 */
        int k = a->shape[a->ndim - 1];   /* A的列数 = B的行数 */
        int n = b->shape[b->ndim - 1];   /* B的列数 */
        if (k != b->shape[b->ndim - 2]) return NULL;  /* 内维不匹配 */

        int shape2[2] = {m, n};
        NDArray* out = nd_create(2, shape2);
        if (!out) return NULL;

        /* 三重循环实现矩阵乘法 C[i][j] = sum(A[i][p] * B[p][j]) */
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int p = 0; p < k; p++) {
                    sum += a->data[i * k + p] * b->data[p * n + j];
                }
                out->data[i * n + j] = sum;
            }
        }
        return out;
    }

    /* 情况3：2D矩阵 x 1D向量 —— y = A * x */
    if (a->ndim == 2 && b->ndim == 1) {
        int m = a->shape[0];
        int k = a->shape[1];
        if (k != b->size) return NULL;  /* 列数必须等于向量长度 */
        int shape1[1] = {m};
        NDArray* out = nd_create(1, shape1);
        if (!out) return NULL;
        /* y[i] = sum(A[i][j] * x[j]) */
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int j = 0; j < k; j++) sum += a->data[i * k + j] * b->data[j];
            out->data[i] = sum;
        }
        return out;
    }

    return NULL;  /* 不支持的维度组合 */
}
