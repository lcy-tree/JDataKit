/** @file jni_bridge.c @brief JNI胶水层，桥接Java与C原生NDArray/FFT/随机数/CSV/PNG功能 @author JDataKit */
#include "jdatakit_core.h"
#include <jni.h>
#include <stdint.h>

/* =============== Helper: extract NDArray from Java handle =============== */

/** @brief 从Java long句柄提取C层NDArray指针 */
static NDArray* get_ptr(jlong handle) {
    return (NDArray*)(void*)(intptr_t)handle;
}

/** @brief 将C层NDArray指针转为Java long句柄 */
static jlong to_handle(NDArray* arr) {
    return (jlong)(intptr_t)(void*)arr;
}

/** @brief 从JNI层抛出Java RuntimeException */
static void throw_java_exception(JNIEnv* env, const char* msg) {
    jclass cls = (*env)->FindClass(env, "java/lang/RuntimeException");
    if (cls) (*env)->ThrowNew(env, cls, msg);
}

/* =============== NDArray Creation =============== */

/** @brief JNI: 创建指定形状的NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCreate
  (JNIEnv* env, jclass cls, jint ndim, jintArray shape) {
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = nd_create((int)ndim, ishape);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    if (!arr) throw_java_exception(env, "Failed to create NDArray");
    return to_handle(arr);
}

/** @brief JNI: 从已有数据和形状创建NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCreateFromData
  (JNIEnv* env, jclass cls, jdoubleArray data, jint ndim, jintArray shape) {
    jdouble* d = (*env)->GetDoubleArrayElements(env, data, NULL);
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = nd_create_from_data(d, (int)ndim, ishape);
    (*env)->ReleaseDoubleArrayElements(env, data, d, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    return to_handle(arr);
}

/** @brief JNI: 创建全零NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeZeros
  (JNIEnv* env, jclass cls, jint ndim, jintArray shape) {
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = nd_zeros((int)ndim, ishape);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    return to_handle(arr);
}

/** @brief JNI: 创建全一NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeOnes
  (JNIEnv* env, jclass cls, jint ndim, jintArray shape) {
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = nd_ones((int)ndim, ishape);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    return to_handle(arr);
}

/** @brief JNI: 创建等差序列NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeArange
  (JNIEnv* env, jclass cls, jdouble start, jdouble stop, jdouble step) {
    return to_handle(nd_arange(start, stop, step));
}

/** @brief JNI: 创建等间距线性序列NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeLinspace
  (JNIEnv* env, jclass cls, jdouble start, jdouble stop, jint num) {
    return to_handle(nd_linspace(start, stop, (int)num));
}

/** @brief JNI: 释放NDArray占用的原生内存 */
JNIEXPORT void JNICALL Java_com_jdatakit_ndarray_NDArray_nativeFree
  (JNIEnv* env, jclass cls, jlong handle) {
    nd_free(get_ptr(handle));
}

/** @brief JNI: 深拷贝NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCopy
  (JNIEnv* env, jclass cls, jlong handle) {
    return to_handle(nd_copy(get_ptr(handle)));
}

/** @brief JNI: 重塑NDArray形状 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeReshape
  (JNIEnv* env, jclass cls, jlong handle, jintArray newShape) {
    NDArray* a = get_ptr(handle);
    jint* s = (*env)->GetIntArrayElements(env, newShape, NULL);
    int ndim = (*env)->GetArrayLength(env, newShape);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* result = nd_reshape(a, ndim, ishape);
    (*env)->ReleaseIntArrayElements(env, newShape, s, JNI_ABORT);
    return to_handle(result);
}

/** @brief JNI: 矩阵转置 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeTranspose
  (JNIEnv* env, jclass cls, jlong handle) {
    return to_handle(nd_transpose(get_ptr(handle)));
}

/** @brief JNI: 将NDArray展平为一维 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeFlatten
  (JNIEnv* env, jclass cls, jlong handle) {
    return to_handle(nd_flatten(get_ptr(handle)));
}

/* =============== 属性获取JNI绑定 =============== */

/** @brief JNI: 获取NDArray数据的double数组副本 */
JNIEXPORT jdoubleArray JNICALL Java_com_jdatakit_ndarray_NDArray_nativeGetData
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray* arr = get_ptr(handle);
    if (!arr) return NULL;
    jdoubleArray result = (*env)->NewDoubleArray(env, arr->size);
    (*env)->SetDoubleArrayRegion(env, result, 0, arr->size, arr->data);
    return result;
}

/** @brief JNI: 获取NDArray的形状数组 */
JNIEXPORT jintArray JNICALL Java_com_jdatakit_ndarray_NDArray_nativeGetShape
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray* arr = get_ptr(handle);
    if (!arr) return NULL;
    jintArray result = (*env)->NewIntArray(env, arr->ndim);
    jint tmp[64];
    for (int i = 0; i < arr->ndim && i < 64; i++) tmp[i] = (jint)arr->shape[i];
    (*env)->SetIntArrayRegion(env, result, 0, arr->ndim, tmp);
    return result;
}

/** @brief JNI: 获取NDArray的维度数 */
JNIEXPORT jint JNICALL Java_com_jdatakit_ndarray_NDArray_nativeGetNdim
  (JNIEnv* env, jclass cls, jlong handle) {
    return (jint)get_ptr(handle)->ndim;
}

/** @brief JNI: 获取NDArray的元素总数 */
JNIEXPORT jint JNICALL Java_com_jdatakit_ndarray_NDArray_nativeGetSize
  (JNIEnv* env, jclass cls, jlong handle) {
    return (jint)get_ptr(handle)->size;
}

/* =============== 二元运算JNI绑定 =============== */

/** @brief 生成NDArray二元运算JNI绑定的宏 */
#define BINOP_JNI(name, cfunc) \
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_native##name \
  (JNIEnv* env, jclass cls, jlong hA, jlong hB) { \
    return to_handle(cfunc(get_ptr(hA), get_ptr(hB))); \
  }

BINOP_JNI(Add, nd_add)
BINOP_JNI(Sub, nd_sub)
BINOP_JNI(Mul, nd_mul)
BINOP_JNI(Div, nd_div)
BINOP_JNI(Pow, nd_pow)
BINOP_JNI(Mod, nd_mod)
BINOP_JNI(Matmul, nd_matmul)
BINOP_JNI(Equal, nd_equal)
BINOP_JNI(NotEqual, nd_not_equal)
BINOP_JNI(Greater, nd_greater)
BINOP_JNI(Less, nd_less)
BINOP_JNI(GreaterEqual, nd_greater_equal)
BINOP_JNI(LessEqual, nd_less_equal)

/** @brief 生成NDArray标量运算JNI绑定的宏 */
#define SCALAROP_JNI(name, cfunc) \
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_native##name \
  (JNIEnv* env, jclass cls, jlong handle, jdouble s) { \
    return to_handle(cfunc(get_ptr(handle), s)); \
  }

SCALAROP_JNI(AddScalar, nd_add_scalar)
SCALAROP_JNI(SubScalar, nd_sub_scalar)
SCALAROP_JNI(MulScalar, nd_mul_scalar)
SCALAROP_JNI(DivScalar, nd_div_scalar)
SCALAROP_JNI(PowScalar, nd_pow_scalar)

/* =============== 一元数学运算JNI绑定 =============== */

/** @brief JNI: 一元数学运算（abs, sqrt, exp, log, 三角函数等） */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeAbs
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_abs(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSqrt
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_sqrt(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeExp
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_exp(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeLog
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_log(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeLog2
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_log2(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeLog10
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_log10(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSin
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_sin(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCos
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_cos(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeTan
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_tan(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeAsin
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_asin(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeAcos
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_acos(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeAtan
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_atan(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSinh
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_sinh(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCosh
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_cosh(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeTanh
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_tanh(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeFloor
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_floor(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCeil
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_ceil(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSign
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_sign(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeClip
  (JNIEnv* env, jclass cls, jlong h, jdouble lo, jdouble hi) {
    return to_handle(nd_clip(get_ptr(h), lo, hi));
}
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSort
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_sort(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeArgsort
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_argsort(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCumsum
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_cumsum(get_ptr(h))); }
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCumprod
  (JNIEnv* env, jclass cls, jlong h) { return to_handle(nd_cumprod(get_ptr(h))); }

/** @brief JNI: 条件选择运算(cond ? a : b) */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeWhere
  (JNIEnv* env, jclass cls, jlong hCond, jlong hA, jlong hB) {
    return to_handle(nd_where(get_ptr(hCond), get_ptr(hA), get_ptr(hB)));
}

/* =============== 归约运算JNI绑定 =============== */

/** @brief JNI: 归约运算（sum, mean, min, max, std, var等） */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeSum
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_sum(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeMean
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_mean(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeMin
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_min(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeMax
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_max(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeStd
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_std(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeVar
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_var(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeProd
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_prod(get_ptr(handle)); }
JNIEXPORT jint JNICALL Java_com_jdatakit_ndarray_NDArray_nativeArgmin
  (JNIEnv* env, jclass cls, jlong handle) { return (jint)nd_argmin(get_ptr(handle)); }
JNIEXPORT jint JNICALL Java_com_jdatakit_ndarray_NDArray_nativeArgmax
  (JNIEnv* env, jclass cls, jlong handle) { return (jint)nd_argmax(get_ptr(handle)); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativePercentile
  (JNIEnv* env, jclass cls, jlong handle, jdouble q) { return (jdouble)nd_percentile(get_ptr(handle), q); }
JNIEXPORT jdouble JNICALL Java_com_jdatakit_ndarray_NDArray_nativeMedian
  (JNIEnv* env, jclass cls, jlong handle) { return (jdouble)nd_median(get_ptr(handle)); }

/** @brief JNI: 计算直方图 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeHistogram
  (JNIEnv* env, jclass cls, jlong handle, jint bins) {
    double* edges = (double*)malloc(((int)bins + 1) * sizeof(double));
    NDArray* counts = nd_histogram(get_ptr(handle), (int)bins, edges, (int)bins + 1);
    free(edges);
    return to_handle(counts);
}

/** @brief JNI: 计算两个向量的相关系数 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_ndarray_NDArray_nativeCorrcoef
  (JNIEnv* env, jclass cls, jlong hA, jlong hB) {
    return to_handle(nd_corrcoef(get_ptr(hA), get_ptr(hB)));
}

/* =============== 线性代数JNI绑定 =============== */

/** @brief JNI: 计算矩阵的逆 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_linalg_LinAlg_nativeInv
  (JNIEnv* env, jclass cls, jlong handle) {
    return to_handle(linalg_inv(get_ptr(handle)));
}

/** @brief JNI: 计算矩阵行列式 */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_linalg_LinAlg_nativeDet
  (JNIEnv* env, jclass cls, jlong handle) {
    return linalg_det(get_ptr(handle));
}

/** @brief JNI: 奇异值分解(SVD) */
JNIEXPORT jlongArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeSvd
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray *U, *S, *Vt;
    if (linalg_svd(get_ptr(handle), &U, &S, &Vt) != 0) return NULL;
    jlongArray result = (*env)->NewLongArray(env, 3);
    jlong buf[3] = {to_handle(U), to_handle(S), to_handle(Vt)};
    (*env)->SetLongArrayRegion(env, result, 0, 3, buf);
    return result;
}

/** @brief JNI: 特征值分解 */
JNIEXPORT jlongArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeEigen
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray *vals, *vecs;
    if (linalg_eigen(get_ptr(handle), &vals, &vecs) != 0) return NULL;
    jlongArray result = (*env)->NewLongArray(env, 2);
    jlong buf[2] = {to_handle(vals), to_handle(vecs)};
    (*env)->SetLongArrayRegion(env, result, 0, 2, buf);
    return result;
}

/** @brief JNI: 求解线性方程组Ax=b */
JNIEXPORT jlong JNICALL Java_com_jdatakit_linalg_LinAlg_nativeSolve
  (JNIEnv* env, jclass cls, jlong hA, jlong hb) {
    return to_handle(linalg_solve(get_ptr(hA), get_ptr(hb)));
}

/** @brief JNI: QR分解 */
JNIEXPORT jlongArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeQR
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray *Q, *R;
    if (linalg_qr(get_ptr(handle), &Q, &R) != 0) return NULL;
    jlongArray result = (*env)->NewLongArray(env, 2);
    jlong buf[2] = {to_handle(Q), to_handle(R)};
    (*env)->SetLongArrayRegion(env, result, 0, 2, buf);
    return result;
}

/** @brief JNI: Cholesky分解 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_linalg_LinAlg_nativeCholesky
  (JNIEnv* env, jclass cls, jlong handle) {
    return to_handle(linalg_cholesky(get_ptr(handle)));
}

/** @brief JNI: LU分解 */
JNIEXPORT jlongArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeLU
  (JNIEnv* env, jclass cls, jlong handle) {
    NDArray *L, *U;
    if (linalg_lu(get_ptr(handle), &L, &U) != 0) return NULL;
    jlongArray result = (*env)->NewLongArray(env, 2);
    jlong buf[2] = {to_handle(L), to_handle(U)};
    (*env)->SetLongArrayRegion(env, result, 0, 2, buf);
    return result;
}

/** @brief JNI: 最小二乘法求解 */
JNIEXPORT jlong JNICALL Java_com_jdatakit_linalg_LinAlg_nativeLstsq
  (JNIEnv* env, jclass cls, jlong hA, jlong hb) {
    return to_handle(linalg_lstsq(get_ptr(hA), get_ptr(hb)));
}

/* =============== FFT JNI绑定 =============== */

/** @brief JNI: 一维快速傅里叶正变换 */
JNIEXPORT jdoubleArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeFft
  (JNIEnv* env, jclass cls, jdoubleArray realIn) {
    jint n = (*env)->GetArrayLength(env, realIn);
    jint padded = 1;
    while (padded < n) padded <<= 1;
    jdouble* ri = (*env)->GetDoubleArrayElements(env, realIn, NULL);
    double* ro = (double*)calloc(padded, sizeof(double));
    double* io = (double*)calloc(padded, sizeof(double));
    fft_1d(ri, NULL, (int)n, ro, io);
    (*env)->ReleaseDoubleArrayElements(env, realIn, ri, JNI_ABORT);
    jdoubleArray result = (*env)->NewDoubleArray(env, padded * 2);
    double* inter = (double*)malloc(padded * 2 * sizeof(double));
    for (int i = 0; i < padded; i++) { inter[i * 2] = ro[i]; inter[i * 2 + 1] = io[i]; }
    (*env)->SetDoubleArrayRegion(env, result, 0, padded * 2, inter);
    free(ro); free(io); free(inter);
    return result;
}

/** @brief JNI: 一维快速傅里叶逆变换 */
JNIEXPORT jdoubleArray JNICALL Java_com_jdatakit_linalg_LinAlg_nativeIfft
  (JNIEnv* env, jclass cls, jdoubleArray realIn, jdoubleArray imagIn) {
    jint n = (*env)->GetArrayLength(env, realIn);
    jint padded = 1;
    while (padded < n) padded <<= 1;
    jdouble* ri = (*env)->GetDoubleArrayElements(env, realIn, NULL);
    jdouble* ii = (*env)->GetDoubleArrayElements(env, imagIn, NULL);
    double* ro = (double*)calloc(padded, sizeof(double));
    double* io = (double*)calloc(padded, sizeof(double));
    ifft_1d(ri, ii, (int)n, ro, io);
    (*env)->ReleaseDoubleArrayElements(env, realIn, ri, JNI_ABORT);
    (*env)->ReleaseDoubleArrayElements(env, imagIn, ii, JNI_ABORT);
    jdoubleArray result = (*env)->NewDoubleArray(env, padded);
    (*env)->SetDoubleArrayRegion(env, result, 0, padded, ro);
    free(ro); free(io);
    return result;
}

/* =============== 随机数JNI绑定 =============== */

/** @brief JNI: 设置随机数种子 */
JNIEXPORT void JNICALL Java_com_jdatakit_random_Random_nativeSetSeed
  (JNIEnv* env, jclass cls, jlong seed) {
    rand_set_seed((unsigned long)seed);
}

/** @brief JNI: 均匀分布随机数 */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_random_Random_nativeUniform
  (JNIEnv* env, jclass cls, jdouble low, jdouble high) {
    return rand_uniform(low, high);
}

/** @brief JNI: 正态分布随机数 */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_random_Random_nativeNormal
  (JNIEnv* env, jclass cls, jdouble mean, jdouble std) {
    return rand_normal(mean, std);
}

/** @brief JNI: 二项分布随机数 */
JNIEXPORT jint JNICALL Java_com_jdatakit_random_Random_nativeBinomial
  (JNIEnv* env, jclass cls, jint n, jdouble p) {
    return (jint)rand_binomial((int)n, p);
}

/** @brief JNI: 泊松分布随机数 */
JNIEXPORT jint JNICALL Java_com_jdatakit_random_Random_nativePoisson
  (JNIEnv* env, jclass cls, jdouble lambda) {
    return (jint)rand_poisson(lambda);
}

/** @brief JNI: 指数分布随机数 */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_random_Random_nativeExponential
  (JNIEnv* env, jclass cls, jdouble lambda) {
    return rand_exponential(lambda);
}

/** @brief JNI: 伽马分布随机数 */
JNIEXPORT jdouble JNICALL Java_com_jdatakit_random_Random_nativeGamma
  (JNIEnv* env, jclass cls, jdouble alpha, jdouble beta) {
    return rand_gamma(alpha, beta);
}

/** @brief JNI: 生成均匀分布随机NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_random_Random_nativeArrayUniform
  (JNIEnv* env, jclass cls, jintArray shape, jdouble low, jdouble high) {
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ndim = (*env)->GetArrayLength(env, shape);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = rand_array_uniform(ndim, ishape, low, high);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    return to_handle(arr);
}

/** @brief JNI: 生成正态分布随机NDArray */
JNIEXPORT jlong JNICALL Java_com_jdatakit_random_Random_nativeArrayNormal
  (JNIEnv* env, jclass cls, jintArray shape, jdouble mean, jdouble std) {
    jint* s = (*env)->GetIntArrayElements(env, shape, NULL);
    int ndim = (*env)->GetArrayLength(env, shape);
    int ishape[64];
    for (int i = 0; i < ndim && i < 64; i++) ishape[i] = (int)s[i];
    NDArray* arr = rand_array_normal(ndim, ishape, mean, std);
    (*env)->ReleaseIntArrayElements(env, shape, s, JNI_ABORT);
    return to_handle(arr);
}

/* =============== CSV JNI绑定 =============== */

/** @brief JNI: 解析CSV文件，返回[headers, data, nRows, nCols] */
JNIEXPORT jobjectArray JNICALL Java_com_jdatakit_io_CsvReader_nativeParse
  (JNIEnv* env, jclass cls, jstring jpath, jchar delim, jboolean header) {
    const char* path = (*env)->GetStringUTFChars(env, jpath, NULL);
    CsvData* csv = csv_parse(path, (char)delim, header ? 1 : 0);
    (*env)->ReleaseStringUTFChars(env, jpath, path);
    if (!csv) return NULL;

    jclass objCls = (*env)->FindClass(env, "java/lang/Object");
    jclass strCls = (*env)->FindClass(env, "java/lang/String");
    jclass dblACls = (*env)->FindClass(env, "[D");

    jobjectArray result = (*env)->NewObjectArray(env, 4, objCls, NULL);

    if (csv->headers) {
        jobjectArray headers = (*env)->NewObjectArray(env, csv->n_cols, strCls, NULL);
        for (int c = 0; c < csv->n_cols; c++) {
            jstring h = (*env)->NewStringUTF(env, csv->headers[c]);
            (*env)->SetObjectArrayElement(env, headers, c, h);
        }
        (*env)->SetObjectArrayElement(env, result, 0, headers);
    }

    jobjectArray data = (*env)->NewObjectArray(env, csv->n_cols, dblACls, NULL);
    for (int c = 0; c < csv->n_cols; c++) {
        jdoubleArray col = (*env)->NewDoubleArray(env, csv->n_rows);
        (*env)->SetDoubleArrayRegion(env, col, 0, csv->n_rows, csv->data[c]);
        (*env)->SetObjectArrayElement(env, data, c, col);
    }
    (*env)->SetObjectArrayElement(env, result, 1, data);

    jclass intCls = (*env)->FindClass(env, "java/lang/Integer");
    jmethodID intInit = (*env)->GetMethodID(env, intCls, "<init>", "(I)V");
    jobject nRows = (*env)->NewObject(env, intCls, intInit, (jint)csv->n_rows);
    jobject nCols = (*env)->NewObject(env, intCls, intInit, (jint)csv->n_cols);
    (*env)->SetObjectArrayElement(env, result, 2, nRows);
    (*env)->SetObjectArrayElement(env, result, 3, nCols);

    csv_free(csv);
    return result;
}

/* =============== PNG/BMP JNI绑定 =============== */

/** @brief JNI: 将RGBA像素数据编码为PNG文件 */
JNIEXPORT jint JNICALL Java_com_jdatakit_plot_PngRenderer_nativePngEncode
  (JNIEnv* env, jclass cls, jbyteArray rgba, jint width, jint height, jstring jpath) {
    jbyte* data = (*env)->GetByteArrayElements(env, rgba, NULL);
    const char* path = (*env)->GetStringUTFChars(env, jpath, NULL);
    int result = png_encode((const unsigned char*)data, (int)width, (int)height, path);
    (*env)->ReleaseByteArrayElements(env, rgba, data, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, jpath, path);
    return (jint)result;
}

/** @brief JNI: 将RGBA像素数据编码为BMP文件 */
JNIEXPORT jint JNICALL Java_com_jdatakit_plot_PngRenderer_nativeBmpEncode
  (JNIEnv* env, jclass cls, jbyteArray rgba, jint width, jint height, jstring jpath) {
    jbyte* data = (*env)->GetByteArrayElements(env, rgba, NULL);
    const char* path = (*env)->GetStringUTFChars(env, jpath, NULL);
    int result = bmp_encode((const unsigned char*)data, (int)width, (int)height, path);
    (*env)->ReleaseByteArrayElements(env, rgba, data, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, jpath, path);
    return (jint)result;
}
