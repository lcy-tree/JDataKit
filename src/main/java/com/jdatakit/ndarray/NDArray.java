/**
 * NDArray.java
 * 项目名称：JDataKit
 * 描述：N维数组（N-Dimensional Array）核心类，是JDataKit数值计算的基础数据结构。
 * 提供类似NumPy的多维数组操作，包括创建、变形、算术运算、数学函数、聚合统计、
 * 比较操作等。底层通过JNI调用C/C++原生库实现高性能计算，并通过AutoCloseable
 * 接口管理原生内存资源。
 *
 * @author JDataKit
 */
package com.jdatakit.ndarray;

import com.jdatakit.NativeLoader;
import java.util.Arrays;
import java.util.StringJoiner;

/**
 * N维数组类 —— JDataKit数值计算的核心数据结构。
 * <p>
 * 功能特性：
 * <ul>
 *   <li>支持任意维度的数组创建与操作（1D、2D、3D等）</li>
 *   <li>元素级和标量级算术运算（加减乘除、幂、取模）</li>
 *   <li>矩阵乘法（dot/matmul）</li>
 *   <li>丰富的数学函数（三角函数、指数、对数、绝对值等）</li>
 *   <li>聚合操作（求和、均值、最值、标准差、方差、中位数、百分位数等）</li>
 *   <li>比较运算（返回0.0/1.0的NDArray）</li>
 *   <li>数组变形（reshape、transpose、flatten）</li>
 *   <li>实现AutoCloseable接口，支持try-with-resources自动释放原生内存</li>
 * </ul>
 * <p>
 * 注意：该类的实例持有原生（native）内存句柄，使用完毕后应及时调用 {@link #close()} 释放资源。
 */
public class NDArray implements AutoCloseable {
    /** 静态初始化块：加载JNI原生库 */
    static { NativeLoader.ensureLoaded(); }

    /** 原生内存句柄，指向C/C++层分配的数组数据 */
    private long nativeHandle;
    /** 数组各维度的大小，例如[3,4]表示3行4列 */
    private int[] shape;
    /** 数组的维度数（如1D=1, 2D=2, 3D=3） */
    private int ndim;
    /** 数组中元素的总数 */
    private int size;

    /* ===== JNI原生方法声明 ===== */
    /** 创建指定形状的未初始化原生数组 */
    private static native long nativeCreate(int ndim, int[] shape);
    /** 从一维数据和形状信息创建原生数组 */
    private static native long nativeCreateFromData(double[] data, int ndim, int[] shape);
    /** 创建全零数组 */
    private static native long nativeZeros(int ndim, int[] shape);
    /** 创建全一数组 */
    private static native long nativeOnes(int ndim, int[] shape);
    /** 创建等差序列数组（指定起止值和步长） */
    private static native long nativeArange(double start, double stop, double step);
    /** 创建等间距线性数组（指定起止值和元素个数） */
    private static native long nativeLinspace(double start, double stop, int num);
    /** 释放原生数组内存 */
    private static native void nativeFree(long handle);
    /** 深拷贝原生数组 */
    private static native long nativeCopy(long handle);
    /** 原生层reshape操作 */
    private static native long nativeReshape(long handle, int[] newShape);
    /** 原生层转置操作 */
    private static native long nativeTranspose(long handle);
    /** 原生层展平操作（转为一维） */
    private static native long nativeFlatten(long handle);
    /** 从原生数组获取数据到Java double数组 */
    private static native double[] nativeGetData(long handle);
    /** 从原生数组获取形状信息 */
    private static native int[] nativeGetShape(long handle);
    /** 从原生数组获取维度数 */
    private static native int nativeGetNdim(long handle);
    /** 从原生数组获取元素总数 */
    private static native int nativeGetSize(long handle);

    /* ===== 双目运算（两数组之间的运算） ===== */
    /** 数组加法 a + b */
    private static native long nativeAdd(long a, long b);
    /** 数组减法 a - b */
    private static native long nativeSub(long a, long b);
    /** 数组逐元素乘法 a * b */
    private static native long nativeMul(long a, long b);
    /** 数组逐元素除法 a / b */
    private static native long nativeDiv(long a, long b);
    /** 数组逐元素幂运算 a ^ b */
    private static native long nativePow(long a, long b);
    /** 数组逐元素取模 a % b */
    private static native long nativeMod(long a, long b);
    /** 矩阵乘法（点积） a @ b */
    private static native long nativeMatmul(long a, long b);

    /* ===== 标量运算（数组与标量之间的运算） ===== */
    /** 数组每个元素加标量 */
    private static native long nativeAddScalar(long a, double s);
    /** 数组每个元素减标量 */
    private static native long nativeSubScalar(long a, double s);
    /** 数组每个元素乘标量 */
    private static native long nativeMulScalar(long a, double s);
    /** 数组每个元素除以标量 */
    private static native long nativeDivScalar(long a, double s);
    /** 数组每个元素求标量次幂 */
    private static native long nativePowScalar(long a, double s);

    /* ===== 一元运算（单个数组上的逐元素操作） ===== */
    /** 逐元素绝对值 */
    private static native long nativeAbs(long h);
    /** 逐元素平方根 */
    private static native long nativeSqrt(long h);
    /** 逐元素自然指数（e^x） */
    private static native long nativeExp(long h);
    /** 逐元素自然对数（ln x） */
    private static native long nativeLog(long h);
    /** 逐元素以2为底的对数 */
    private static native long nativeLog2(long h);
    /** 逐元素以10为底的对数 */
    private static native long nativeLog10(long h);
    /** 逐元素正弦 */
    private static native long nativeSin(long h);
    /** 逐元素余弦 */
    private static native long nativeCos(long h);
    /** 逐元素正切 */
    private static native long nativeTan(long h);
    /** 逐元素反正弦 */
    private static native long nativeAsin(long h);
    /** 逐元素反余弦 */
    private static native long nativeAcos(long h);
    /** 逐元素反正切 */
    private static native long nativeAtan(long h);
    /** 逐元素双曲正弦 */
    private static native long nativeSinh(long h);
    /** 逐元素双曲余弦 */
    private static native long nativeCosh(long h);
    /** 逐元素双曲正切 */
    private static native long nativeTanh(long h);
    /** 逐元素向下取整 */
    private static native long nativeFloor(long h);
    /** 逐元素向上取整 */
    private static native long nativeCeil(long h);
    /** 逐元素符号函数（-1, 0, +1） */
    private static native long nativeSign(long h);
    /** 逐元素裁剪到[lo, hi]范围 */
    private static native long nativeClip(long h, double lo, double hi);
    /** 排序（返回新数组） */
    private static native long nativeSort(long h);
    /** 返回排序后的索引 */
    private static native long nativeArgsort(long h);
    /** 计算累积和 */
    private static native long nativeCumsum(long h);
    /** 计算累积积 */
    private static native long nativeCumprod(long h);

    /* ===== 归约操作（将数组聚合为标量或低维数组） ===== */
    /** 求和：所有元素之和 */
    private static native double nativeSum(long h);
    /** 均值：所有元素的算术平均值 */
    private static native double nativeMean(long h);
    /** 最小值 */
    private static native double nativeMin(long h);
    /** 最大值 */
    private static native double nativeMax(long h);
    /** 标准差（总体标准差） */
    private static native double nativeStd(long h);
    /** 方差（总体方差） */
    private static native double nativeVar(long h);
    /** 所有元素的乘积 */
    private static native double nativeProd(long h);
    /** 最小值的索引 */
    private static native int nativeArgmin(long h);
    /** 最大值的索引 */
    private static native int nativeArgmax(long h);
    /** 第q百分位数 */
    private static native double nativePercentile(long h, double q);
    /** 中位数 */
    private static native double nativeMedian(long h);
    /** 直方图统计（指定箱数） */
    private static native long nativeHistogram(long h, int bins);
    /** 两个数组的相关系数 */
    private static native long nativeCorrcoef(long a, long b);

    /* ===== 比较运算（返回0.0/1.0组成的NDArray） ===== */
    /** 逐元素相等比较 a == b */
    private static native long nativeEqual(long a, long b);
    /** 逐元素不等比较 a != b */
    private static native long nativeNotEqual(long a, long b);
    /** 逐元素大于比较 a > b */
    private static native long nativeGreater(long a, long b);
    /** 逐元素小于比较 a < b */
    private static native long nativeLess(long a, long b);
    /** 逐元素大于等于比较 a >= b */
    private static native long nativeGreaterEqual(long a, long b);
    /** 逐元素小于等于比较 a <= b */
    private static native long nativeLessEqual(long a, long b);
    /** 条件选择：根据cond选择a或b中的元素 */
    private static native long nativeWhere(long cond, long a, long b);

    /* ===== 构造方法 ===== */

    /**
     * 包级私有构造方法：从原生句柄创建NDArray实例。
     * 根据原生句柄获取形状、维度和大小等元数据。
     *
     * @param handle 原生数组的内存句柄
     */
    NDArray(long handle) {
        this.nativeHandle = handle;
        this.shape = nativeGetShape(handle);
        this.ndim = nativeGetNdim(handle);
        this.size = nativeGetSize(handle);
    }

    /* ===== 工厂方法（静态创建方法） ===== */

    /** Create NDArray from native handle (for internal use by other JDataKit modules) */
    public static NDArray fromHandle(long handle) {
        return new NDArray(handle);
    }

    public static NDArray array(double[] data) {
        return new NDArray(nativeCreateFromData(data, 1, new int[]{data.length}));
    }

    public static NDArray array(double[][] data) {
        int rows = data.length;
        int cols = data[0].length;
        double[] flat = new double[rows * cols];
        for (int i = 0; i < rows; i++) System.arraycopy(data[i], 0, flat, i * cols, cols);
        return new NDArray(nativeCreateFromData(flat, 2, new int[]{rows, cols}));
    }

    public static NDArray array(double[][][] data) {
        int d0 = data.length, d1 = data[0].length, d2 = data[0][0].length;
        double[] flat = new double[d0 * d1 * d2];
        int idx = 0;
        for (int i = 0; i < d0; i++)
            for (int j = 0; j < d1; j++)
                for (int k = 0; k < d2; k++)
                    flat[idx++] = data[i][j][k];
        return new NDArray(nativeCreateFromData(flat, 3, new int[]{d0, d1, d2}));
    }

    public static NDArray zeros(int... shape) {
        return new NDArray(nativeZeros(shape.length, shape));
    }

    public static NDArray ones(int... shape) {
        return new NDArray(nativeOnes(shape.length, shape));
    }

    public static NDArray full(double value, int... shape) {
        NDArray arr = zeros(shape);
        arr.fill(value);
        return arr;
    }

    public static NDArray arange(double stop) {
        return arange(0, stop, 1);
    }

    public static NDArray arange(double start, double stop) {
        return arange(start, stop, 1);
    }

    public static NDArray arange(double start, double stop, double step) {
        return new NDArray(nativeArange(start, stop, step));
    }

    public static NDArray linspace(double start, double stop, int num) {
        return new NDArray(nativeLinspace(start, stop, num));
    }

    public static NDArray eye(int n) {
        NDArray arr = zeros(n, n);
        double[] data = arr.toDoubleArray();
        for (int i = 0; i < n; i++) data[i * n + i] = 1.0;
        return NDArray.array(data).reshape(n, n);
    }

    /* ===== Accessors ===== */

    public int[] shape() { return shape.clone(); }
    public int ndim() { return ndim; }
    public int size() { return size; }

    public double get(int... indices) {
        double[] data = toDoubleArray();
        int idx = 0;
        int[] strides = new Shape(shape).computeStrides();
        for (int i = 0; i < indices.length; i++) idx += indices[i] * strides[i];
        return data[idx];
    }

    public void set(double value, int... indices) {
        // This is a limitation - for setting individual elements, need native support
        // For now, work with full array operations
        throw new UnsupportedOperationException("Use array-level operations. Element set requires native support.");
    }

    /* ===== Copy ===== */

    public NDArray copy() {
        return new NDArray(nativeCopy(nativeHandle));
    }

    /* ===== Reshape ===== */

    public NDArray reshape(int... newShape) {
        return new NDArray(nativeReshape(nativeHandle, newShape));
    }

    public NDArray transpose() {
        return new NDArray(nativeTranspose(nativeHandle));
    }

    public NDArray T() { return transpose(); }

    public NDArray flatten() {
        return new NDArray(nativeFlatten(nativeHandle));
    }

    public NDArray ravel() { return flatten(); }

    /* ===== Arithmetic ===== */

    public NDArray add(NDArray other) { return new NDArray(nativeAdd(nativeHandle, other.nativeHandle)); }
    public NDArray sub(NDArray other) { return new NDArray(nativeSub(nativeHandle, other.nativeHandle)); }
    public NDArray mul(NDArray other) { return new NDArray(nativeMul(nativeHandle, other.nativeHandle)); }
    public NDArray div(NDArray other) { return new NDArray(nativeDiv(nativeHandle, other.nativeHandle)); }
    public NDArray pow(NDArray other) { return new NDArray(nativePow(nativeHandle, other.nativeHandle)); }
    public NDArray mod(NDArray other) { return new NDArray(nativeMod(nativeHandle, other.nativeHandle)); }

    public NDArray add(double s) { return new NDArray(nativeAddScalar(nativeHandle, s)); }
    public NDArray sub(double s) { return new NDArray(nativeSubScalar(nativeHandle, s)); }
    public NDArray mul(double s) { return new NDArray(nativeMulScalar(nativeHandle, s)); }
    public NDArray div(double s) { return new NDArray(nativeDivScalar(nativeHandle, s)); }
    public NDArray pow(double s) { return new NDArray(nativePowScalar(nativeHandle, s)); }

    /* Operator overloading via methods */
    public NDArray dot(NDArray other) { return new NDArray(nativeMatmul(nativeHandle, other.nativeHandle)); }
    public NDArray matmul(NDArray other) { return dot(other); }

    /* ===== Unary math ===== */

    public NDArray abs()    { return new NDArray(nativeAbs(nativeHandle)); }
    public NDArray sqrt()   { return new NDArray(nativeSqrt(nativeHandle)); }
    public NDArray exp()    { return new NDArray(nativeExp(nativeHandle)); }
    public NDArray log()    { return new NDArray(nativeLog(nativeHandle)); }
    public NDArray log2()   { return new NDArray(nativeLog2(nativeHandle)); }
    public NDArray log10()  { return new NDArray(nativeLog10(nativeHandle)); }
    public NDArray sin()    { return new NDArray(nativeSin(nativeHandle)); }
    public NDArray cos()    { return new NDArray(nativeCos(nativeHandle)); }
    public NDArray tan()    { return new NDArray(nativeTan(nativeHandle)); }
    public NDArray asin()   { return new NDArray(nativeAsin(nativeHandle)); }
    public NDArray acos()   { return new NDArray(nativeAcos(nativeHandle)); }
    public NDArray atan()   { return new NDArray(nativeAtan(nativeHandle)); }
    public NDArray sinh()   { return new NDArray(nativeSinh(nativeHandle)); }
    public NDArray cosh()   { return new NDArray(nativeCosh(nativeHandle)); }
    public NDArray tanh()   { return new NDArray(nativeTanh(nativeHandle)); }
    public NDArray floor()  { return new NDArray(nativeFloor(nativeHandle)); }
    public NDArray ceil()   { return new NDArray(nativeCeil(nativeHandle)); }
    public NDArray sign()   { return new NDArray(nativeSign(nativeHandle)); }
    public NDArray clip(double lo, double hi) { return new NDArray(nativeClip(nativeHandle, lo, hi)); }

    /* ===== Reductions ===== */

    public double sum()    { return nativeSum(nativeHandle); }
    public double mean()   { return nativeMean(nativeHandle); }
    public double min()    { return nativeMin(nativeHandle); }
    public double max()    { return nativeMax(nativeHandle); }
    public double std()    { return nativeStd(nativeHandle); }
    public double var()    { return nativeVar(nativeHandle); }
    public double prod()   { return nativeProd(nativeHandle); }
    public int argmin()    { return nativeArgmin(nativeHandle); }
    public int argmax()    { return nativeArgmax(nativeHandle); }
    public double median() { return nativeMedian(nativeHandle); }
    public double percentile(double q) { return nativePercentile(nativeHandle, q); }

    public NDArray cumsum()  { return new NDArray(nativeCumsum(nativeHandle)); }
    public NDArray cumprod() { return new NDArray(nativeCumprod(nativeHandle)); }
    public NDArray sort()    { return new NDArray(nativeSort(nativeHandle)); }
    public NDArray argsort() { return new NDArray(nativeArgsort(nativeHandle)); }
    public NDArray histogram(int bins) { return new NDArray(nativeHistogram(nativeHandle, bins)); }

    /* ===== Comparison (returns NDArray of 0.0/1.0) ===== */

    public NDArray eq(NDArray other)   { return new NDArray(nativeEqual(nativeHandle, other.nativeHandle)); }
    public NDArray neq(NDArray other)  { return new NDArray(nativeNotEqual(nativeHandle, other.nativeHandle)); }
    public NDArray gt(NDArray other)   { return new NDArray(nativeGreater(nativeHandle, other.nativeHandle)); }
    public NDArray lt(NDArray other)   { return new NDArray(nativeLess(nativeHandle, other.nativeHandle)); }
    public NDArray gte(NDArray other)  { return new NDArray(nativeGreaterEqual(nativeHandle, other.nativeHandle)); }
    public NDArray lte(NDArray other)  { return new NDArray(nativeLessEqual(nativeHandle, other.nativeHandle)); }

    public static NDArray where(NDArray condition, NDArray a, NDArray b) {
        return new NDArray(nativeWhere(condition.nativeHandle, a.nativeHandle, b.nativeHandle));
    }

    /* ===== Conversion ===== */

    public double[] toDoubleArray() {
        return nativeGetData(nativeHandle);
    }

    public double[][] toDoubleMatrix() {
        if (ndim != 2) throw new IllegalStateException("Not a 2D array");
        double[] flat = toDoubleArray();
        int rows = shape[0], cols = shape[1];
        double[][] result = new double[rows][cols];
        for (int i = 0; i < rows; i++) System.arraycopy(flat, i * cols, result[i], 0, cols);
        return result;
    }

    /* ===== Utility ===== */

    private void fill(double value) {
        // This modifies the underlying native data through a set call
        // For simplicity, recreate
        double[] data = new double[size];
        Arrays.fill(data, value);
        long newHandle = nativeCreateFromData(data, ndim, shape);
        nativeFree(nativeHandle);
        nativeHandle = newHandle;
    }

    public void print() {
        System.out.println(formatArray());
    }

    private String formatArray() {
        double[] data = toDoubleArray();
        if (ndim == 1) return format1D(data, shape[0]);
        if (ndim == 2) return format2D(data, shape[0], shape[1]);
        return "NDArray(shape=" + Arrays.toString(shape) + ", data=" + Arrays.toString(data) + ")";
    }

    private String format1D(double[] data, int n) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < n; i++) {
            if (i > 0) sb.append(", ");
            sb.append(formatDouble(data[i]));
        }
        sb.append("]");
        return sb.toString();
    }

    private String format2D(double[] data, int rows, int cols) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < rows; i++) {
            if (i > 0) sb.append(" ");
            sb.append("[");
            for (int j = 0; j < cols; j++) {
                if (j > 0) sb.append(", ");
                sb.append(formatDouble(data[i * cols + j]));
            }
            sb.append("]");
            if (i < rows - 1) sb.append("\n");
        }
        sb.append("]");
        return sb.toString();
    }

    private String formatDouble(double v) {
        if (v == (long) v && !Double.isInfinite(v)) return String.format("%d", (long) v);
        return String.format("%.4f", v);
    }

    @Override
    public String toString() {
        return "NDArray(shape=" + Arrays.toString(shape) + ", size=" + size + ")";
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof NDArray)) return false;
        NDArray other = (NDArray) o;
        if (!Arrays.equals(shape, other.shape)) return false;
        double[] a = toDoubleArray();
        double[] b = other.toDoubleArray();
        for (int i = 0; i < size; i++) {
            if (Double.compare(a[i], b[i]) != 0) return false;
        }
        return true;
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(toDoubleArray());
    }

    @Override
    public void close() {
        if (nativeHandle != 0) {
            nativeFree(nativeHandle);
            nativeHandle = 0;
        }
    }

    /* Protect against double-free in GC */
    @Override
    protected void finalize() throws Throwable {
        try {
            close();
        } finally {
            super.finalize();
        }
    }

    // ===== NumPy兼容扩展方法 =====

    /* ===== 1. 布尔/逻辑运算 ===== */

    /** 判断所有元素是否均为非零值（相当于np.all） */
    public boolean all() {
        double[] data = toDoubleArray();
        for (double v : data) if (v == 0.0) return false;
        return true;
    }

    /** 判断是否存在任意非零元素（相当于np.any） */
    public boolean any() {
        double[] data = toDoubleArray();
        for (double v : data) if (v != 0.0) return true;
        return false;
    }

    /** 返回非零元素的索引（仅适用于一维数组，相当于np.nonzero） */
    public NDArray nonzero() {
        double[] data = toDoubleArray();
        java.util.List<Integer> idx = new java.util.ArrayList<>();
        for (int i = 0; i < data.length; i++) if (data[i] != 0.0) idx.add(i);
        double[] result = new double[idx.size()];
        for (int i = 0; i < result.length; i++) result[i] = idx.get(i);
        return array(result);
    }

    /** 返回非零元素的索引（返回二维结果，每行一个索引坐标，相当于np.argwhere） */
    public NDArray argwhere() {
        double[] data = toDoubleArray();
        java.util.List<int[]> coords = new java.util.ArrayList<>();
        if (ndim == 1) {
            for (int i = 0; i < data.length; i++) if (data[i] != 0.0) coords.add(new int[]{i});
        } else {
            int[] strides = new Shape(shape).computeStrides();
            for (int i = 0; i < data.length; i++) {
                if (data[i] != 0.0) {
                    int[] coord = new int[ndim];
                    int rem = i;
                    for (int d = 0; d < ndim; d++) { coord[d] = rem / strides[d]; rem %= strides[d]; }
                    coords.add(coord);
                }
            }
        }
        double[] result = new double[coords.size() * ndim];
        for (int i = 0; i < coords.size(); i++)
            for (int d = 0; d < ndim; d++) result[i * ndim + d] = coords.get(i)[d];
        return array(result).reshape(coords.size(), ndim);
    }

    /* ===== 2. 数组操作 ===== */

    /** 翻转一维数组的元素顺序（相当于np.flip） */
    public NDArray flip() {
        if (ndim != 1) throw new IllegalStateException("flip() 仅支持一维数组");
        double[] data = toDoubleArray();
        int n = data.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) result[i] = data[n - 1 - i];
        return array(result);
    }

    /** 将一维数组重复指定次数拼接（相当于np.tile） */
    public NDArray tile(int repeats) {
        double[] data = toDoubleArray();
        double[] result = new double[data.length * repeats];
        for (int r = 0; r < repeats; r++) System.arraycopy(data, 0, result, r * data.length, data.length);
        return array(result);
    }

    /** 每个元素重复指定次数（相当于np.repeat，一维版本） */
    public NDArray repeat(int repeats) {
        double[] data = toDoubleArray();
        double[] result = new double[data.length * repeats];
        for (int i = 0; i < data.length; i++)
            for (int r = 0; r < repeats; r++) result[i * repeats + r] = data[i];
        return array(result);
    }

    /** 在一维数组前后填充零（相当于np.pad常量模式） */
    public NDArray pad(int before, int after) {
        double[] data = toDoubleArray();
        double[] result = new double[before + data.length + after];
        System.arraycopy(data, 0, result, before, data.length);
        return array(result);
    }

    /** 提取矩阵的下三角部分，对角线以上置零（相当于np.tril） */
    public NDArray tril() {
        if (ndim != 2) throw new IllegalStateException("tril() 需要二维数组");
        int rows = shape[0], cols = shape[1];
        double[] data = toDoubleArray();
        double[] result = new double[data.length];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result[i * cols + j] = (j <= i) ? data[i * cols + j] : 0.0;
        return array(result).reshape(rows, cols);
    }

    /** 提取矩阵的上三角部分，对角线以下置零（相当于np.triu） */
    public NDArray triu() {
        if (ndim != 2) throw new IllegalStateException("triu() 需要二维数组");
        int rows = shape[0], cols = shape[1];
        double[] data = toDoubleArray();
        double[] result = new double[data.length];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result[i * cols + j] = (j >= i) ? data[i * cols + j] : 0.0;
        return array(result).reshape(rows, cols);
    }

    /* ===== 3. 数学工厂与网格方法 ===== */

    /** 创建等比数列（对数等间距，相当于np.logspace） */
    public static NDArray logspace(double start, double stop, int num) {
        NDArray lin = linspace(start, stop, num);
        return lin.pow(10.0);
    }

    /** 创建等比数列（几何等间距，相当于np.geomspace） */
    public static NDArray geomspace(double start, double stop, int num) {
        if (num < 2) return array(new double[]{start});
        boolean neg = (start < 0 && stop < 0);
        double absStart = Math.abs(start), absStop = Math.abs(stop);
        double ratio = Math.pow(absStop / absStart, 1.0 / (num - 1));
        double[] result = new double[num];
        for (int i = 0; i < num; i++) {
            double v = absStart * Math.pow(ratio, i);
            result[i] = neg ? -v : v;
        }
        return array(result);
    }

    /** 生成二维网格（实例方法版本，返回NDArray[] {X, Y}，相当于np.meshgrid） */
    public NDArray[] meshgrid(NDArray other) {
        return meshgrid1d_arr(this, other);
    }

    /** 生成二维网格（静态方法版本，相当于np.meshgrid） */
    public static NDArray meshgrid1d(NDArray x, NDArray y) {
        NDArray[] grid = meshgrid1d_arr(x, y);
        // 返回展平后的二维数组 [X_flat, Y_flat]
        double[] xData = grid[0].toDoubleArray();
        double[] yData = grid[1].toDoubleArray();
        double[] result = new double[xData.length + yData.length];
        System.arraycopy(xData, 0, result, 0, xData.length);
        System.arraycopy(yData, 0, result, xData.length, yData.length);
        return array(result).reshape(2, xData.length);
    }

    /** 内部辅助方法：生成meshgrid的X和Y矩阵 */
    private static NDArray[] meshgrid1d_arr(NDArray x, NDArray y) {
        double[] xd = x.toDoubleArray(), yd = y.toDoubleArray();
        int rows = yd.length, cols = xd.length;
        double[] xv = new double[rows * cols], yv = new double[rows * cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) { xv[i * cols + j] = xd[j]; yv[i * cols + j] = yd[i]; }
        return new NDArray[]{ array(xv).reshape(rows, cols), array(yv).reshape(rows, cols) };
    }

    /* ===== 4. 索引增强 ===== */

    /** 根据整数数组进行花式索引取值（相当于np.take） */
    public NDArray take(int[] indices) {
        double[] data = toDoubleArray();
        double[] result = new double[indices.length];
        for (int i = 0; i < indices.length; i++) result[i] = data[indices[i]];
        return array(result);
    }

    /** 将指定索引处设为给定值（返回新数组，相当于np.put） */
    public NDArray put(int[] indices, double value) {
        double[] data = toDoubleArray().clone();
        for (int idx : indices) data[idx] = value;
        return array(data);
    }

    /** 布尔掩码索引（相当于np布尔索引） */
    public NDArray masked(boolean[] mask) {
        double[] data = toDoubleArray();
        java.util.List<Double> vals = new java.util.ArrayList<>();
        for (int i = 0; i < Math.min(data.length, mask.length); i++)
            if (mask[i]) vals.add(data[i]);
        double[] result = new double[vals.size()];
        for (int i = 0; i < result.length; i++) result[i] = vals.get(i);
        return array(result);
    }

    /* ===== 5. 统计方法 ===== */

    /** 计算多个百分位数（相当于np.percentile多个q值版本） */
    public NDArray percentile(double[] qs) {
        double[] data = toDoubleArray().clone();
        java.util.Arrays.sort(data);
        double[] result = new double[qs.length];
        for (int qi = 0; qi < qs.length; qi++) {
            double rank = qs[qi] / 100.0 * (data.length - 1);
            int lo = (int) Math.floor(rank), hi = Math.min(lo + 1, data.length - 1);
            result[qi] = data[lo] + (rank - lo) * (data[hi] - data[lo]);
        }
        return array(result);
    }

    /** Z-score标准化：(x - mean) / std */
    public NDArray zscore() {
        double m = mean(), s = std();
        if (s == 0.0) return sub(m);
        return sub(m).div(s);
    }

    /** Min-Max归一化到[0, 1]区间 */
    public NDArray normalize() {
        double mn = min(), mx = max();
        double range = mx - mn;
        if (range == 0.0) return zeros(shape);
        return sub(mn).div(range);
    }

    /* ===== 6. 形状操作 ===== */

    /** 移除大小为1的维度（相当于np.squeeze） */
    public NDArray squeeze() {
        java.util.List<Integer> newDims = new java.util.ArrayList<>();
        for (int s : shape) if (s != 1) newDims.add(s);
        if (newDims.isEmpty()) return array(new double[]{toDoubleArray()[0]});
        int[] newShape = new int[newDims.size()];
        for (int i = 0; i < newDims.size(); i++) newShape[i] = newDims.get(i);
        return reshape(newShape);
    }

    /** 在指定轴插入大小为1的维度（相当于np.expand_dims） */
    public NDArray expandDims(int axis) {
        if (axis < 0) axis = ndim + 1 + axis;
        int[] newShape = new int[ndim + 1];
        int j = 0;
        for (int i = 0; i < ndim + 1; i++) newShape[i] = (i == axis) ? 1 : shape[j++];
        return reshape(newShape);
    }

    /** 交换两个轴（相当于np.swapaxes） */
    public NDArray swapaxes(int a, int b) {
        if (a < 0) a += ndim;
        if (b < 0) b += ndim;
        if (a == b) return copy();
        double[] data = toDoubleArray();
        int[] newShape = shape.clone();
        int tmp = newShape[a]; newShape[a] = newShape[b]; newShape[b] = tmp;
        int[] oldStrides = new Shape(shape).computeStrides();
        int[] newStrides = new Shape(newShape).computeStrides();
        double[] result = new double[size];
        for (int i = 0; i < size; i++) {
            int[] coord = new int[ndim];
            int rem = i;
            for (int d = 0; d < ndim; d++) { coord[d] = rem / oldStrides[d]; rem %= oldStrides[d]; }
            int tc = coord[a]; coord[a] = coord[b]; coord[b] = tc;
            int newIdx = 0;
            for (int d = 0; d < ndim; d++) newIdx += coord[d] * newStrides[d];
            result[newIdx] = data[i];
        }
        return array(result).reshape(newShape);
    }

    /* ===== 7. 集合运算（静态方法） ===== */

    /** 两个一维数组的并集（去重排序，相当于np.union1d） */
    public static NDArray union1d(NDArray a, NDArray b) {
        java.util.TreeSet<Double> set = new java.util.TreeSet<>();
        for (double v : a.toDoubleArray()) set.add(v);
        for (double v : b.toDoubleArray()) set.add(v);
        double[] result = new double[set.size()]; int i = 0;
        for (double v : set) result[i++] = v;
        return array(result);
    }

    /** 两个一维数组的交集（去重排序，相当于np.intersect1d） */
    public static NDArray intersect1d(NDArray a, NDArray b) {
        java.util.TreeSet<Double> set = new java.util.TreeSet<>();
        for (double v : a.toDoubleArray()) set.add(v);
        java.util.List<Double> res = new java.util.ArrayList<>();
        java.util.TreeSet<Double> seen = new java.util.TreeSet<>();
        for (double v : b.toDoubleArray()) if (set.contains(v) && seen.add(v)) res.add(v);
        double[] result = new double[res.size()];
        for (int i = 0; i < result.length; i++) result[i] = res.get(i);
        return array(result);
    }

    /** 两个一维数组的差集（在a中但不在b中，相当于np.setdiff1d） */
    public static NDArray setdiff1d(NDArray a, NDArray b) {
        java.util.TreeSet<Double> setB = new java.util.TreeSet<>();
        for (double v : b.toDoubleArray()) setB.add(v);
        java.util.TreeSet<Double> setA = new java.util.TreeSet<>();
        for (double v : a.toDoubleArray()) if (!setB.contains(v)) setA.add(v);
        double[] result = new double[setA.size()]; int i = 0;
        for (double v : setA) result[i++] = v;
        return array(result);
    }

    public long getNativeHandle() { return nativeHandle; }

    /* ===== 高级数组操作（纯Java实现） ===== */

    /**
     * 取矩阵对角线元素。
     * @return 一维数组，包含对角线元素
     */
    public NDArray diagonal() {
        if (ndim != 2) throw new IllegalStateException("diagonal() requires 2D array");
        int n = Math.min(shape[0], shape[1]);
        double[] data = toDoubleArray();
        double[] diag = new double[n];
        for (int i = 0; i < n; i++) diag[i] = data[i * shape[1] + i];
        return array(diag);
    }

    /**
     * 矩阵迹（对角线元素之和）。
     * @return 迹的值
     */
    public double trace() {
        if (ndim != 2) throw new IllegalStateException("trace() requires 2D array");
        int n = Math.min(shape[0], shape[1]);
        double[] data = toDoubleArray();
        double tr = 0;
        for (int i = 0; i < n; i++) tr += data[i * shape[1] + i];
        return tr;
    }

    /**
     * 两个一维数组的外积（outer product）。
     * @param other 另一个一维数组
     * @return shape = [a.length, b.length] 的二维数组
     */
    public NDArray outer(NDArray other) {
        double[] a = toDoubleArray();
        double[] b = other.toDoubleArray();
        double[] result = new double[a.length * b.length];
        for (int i = 0; i < a.length; i++)
            for (int j = 0; j < b.length; j++)
                result[i * b.length + j] = a[i] * b[j];
        return array(result).reshape(a.length, b.length);
    }

    /**
     * Kronecker 积（张量积）。
     * @param other 另一个二维数组
     * @return Kronecker积结果
     */
    public NDArray kron(NDArray other) {
        double[] a = toDoubleArray(); int am = shape[0], an = shape[1];
        double[] b = other.toDoubleArray(); int bm = other.shape[0], bn = other.shape[1];
        double[] result = new double[am * bm * an * bn];
        for (int i = 0; i < am; i++)
            for (int j = 0; j < an; j++)
                for (int k = 0; k < bm; k++)
                    for (int l = 0; l < bn; l++)
                        result[(i * bm + k) * (an * bn) + (j * bn + l)] = a[i * an + j] * b[k * bn + l];
        return array(result).reshape(am * bm, an * bn);
    }

    /**
     * 去重并排序（仅适用于一维数组）。
     * @return 包含唯一值的排序数组
     */
    public NDArray unique() {
        double[] data = toDoubleArray();
        double[] sorted = data.clone();
        java.util.Arrays.sort(sorted);
        java.util.List<Double> uniq = new java.util.ArrayList<>();
        double prev = Double.NaN;
        for (double v : sorted) {
            if (Double.compare(v, prev) != 0) { uniq.add(v); prev = v; }
        }
        double[] result = new double[uniq.size()];
        for (int i = 0; i < result.length; i++) result[i] = uniq.get(i);
        return array(result);
    }

    /**
     * 计数数组（bincount）：统计 [0, max] 各整数值出现次数。
     * @return 长度为 max+1 的数组
     */
    public NDArray bincount() {
        double[] data = toDoubleArray();
        int maxVal = 0;
        for (double v : data) maxVal = Math.max(maxVal, (int) v);
        double[] counts = new double[maxVal + 1];
        for (double v : data) counts[(int) v]++;
        return array(counts);
    }

    /**
     * 差分运算（相邻元素之差）。
     * @return 长度为 n-1 的数组
     */
    public NDArray diff() {
        double[] data = toDoubleArray();
        if (data.length < 2) return array(new double[0]);
        double[] result = new double[data.length - 1];
        for (int i = 0; i < result.length; i++) result[i] = data[i + 1] - data[i];
        return array(result);
    }

    /**
     * 循环移位。
     * @param shift 移位量（正数向右移，负数向左移）
     * @return 移位后的新数组
     */
    public NDArray roll(int shift) {
        double[] data = toDoubleArray();
        int n = data.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) result[(i + shift % n + n) % n] = data[i];
        return array(result);
    }

    /**
     * 沿指定轴拼接多个数组（axis=0 纵向，axis=1 横向）。
     * @param arrays 要拼接的数组
     * @param axis   拼接轴
     * @return 拼接后的新数组
     */
    public static NDArray concatenate(NDArray[] arrays, int axis) {
        if (arrays.length == 0) return array(new double[0]);
        if (arrays.length == 1) return arrays[0].copy();
        if (axis == 0) {
            // 纵向拼接
            int totalRows = 0;
            int cols = arrays[0].shape.length > 1 ? arrays[0].shape[1] : 1;
            for (NDArray a : arrays) totalRows += a.shape[0];
            double[] result = new double[totalRows * cols];
            int pos = 0;
            for (NDArray a : arrays) {
                double[] d = a.toDoubleArray();
                System.arraycopy(d, 0, result, pos, d.length);
                pos += d.length;
            }
            return array(result).reshape(totalRows, cols);
        } else {
            // 横向拼接
            int rows = arrays[0].shape[0];
            int totalCols = 0;
            for (NDArray a : arrays) totalCols += (a.ndim() >= 2 ? a.shape[1] : 1);
            double[] result = new double[rows * totalCols];
            for (int r = 0; r < rows; r++) {
                int colPos = 0;
                for (NDArray a : arrays) {
                    double[] d = a.toDoubleArray();
                    int ac = a.ndim() >= 2 ? a.shape[1] : a.shape[0];
                    for (int c = 0; c < ac; c++) result[r * totalCols + colPos + c] = d[r * ac + c];
                    colPos += ac;
                }
            }
            return array(result).reshape(rows, totalCols);
        }
    }

    /**
     * 垂直堆叠（等价于 concatenate(arrays, 0)）。
     */
    public static NDArray vstack(NDArray[] arrays) { return concatenate(arrays, 0); }

    /**
     * 水平堆叠（等价于 concatenate(arrays, 1)）。
     */
    public static NDArray hstack(NDArray[] arrays) { return concatenate(arrays, 1); }

    /**
     * 分割数组。
     * @param sections 分割份数
     * @return 分割后的数组列表
     */
    public NDArray[] split(int sections) {
        double[] data = toDoubleArray();
        int sectionLen = data.length / sections;
        NDArray[] result = new NDArray[sections];
        for (int i = 0; i < sections; i++) {
            double[] slice = new double[sectionLen];
            System.arraycopy(data, i * sectionLen, slice, 0, sectionLen);
            result[i] = array(slice);
        }
        return result;
    }
}
