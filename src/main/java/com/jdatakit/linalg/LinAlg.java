/**
 * 文件名：LinAlg.java
 * 项目名：JDataKit
 * 描述：线性代数工具类，提供矩阵分解、线性方程组求解、FFT 等常用数值计算功能。
 *       所有核心运算委托给底层 C/C++ 原生实现以获得更高性能。
 * @author JDataKit
 */
package com.jdatakit.linalg;

import com.jdatakit.NativeLoader;
import com.jdatakit.ndarray.NDArray;

/**
 * 线性代数模块，封装常用的线性代数运算。
 * <p>
 * 提供以下核心功能：
 * <ul>
 *   <li>矩阵求逆 ({@link #inv})</li>
 *   <li>行列式计算 ({@link #det})</li>
 *   <li>奇异值分解 SVD ({@link #svd})</li>
 *   <li>特征值/特征向量分解 ({@link #eig})</li>
 *   <li>线性方程组求解 ({@link #solve})</li>
 *   <li>QR 分解 ({@link #qr})</li>
 *   <li>Cholesky 分解 ({@link #cholesky})</li>
 *   <li>LU 分解 ({@link #lu})</li>
 *   <li>最小二乘法 ({@link #lstsq})</li>
 *   <li>快速傅里叶变换 FFT / IFFT ({@link #fft}, {@link #ifft})</li>
 *   <li>向量范数与矩阵迹 ({@link #norm}, {@link #trace})</li>
 * </ul>
 * <p>
 * 注意：所有静态方法均线程安全，可放心在多线程环境中调用。
 */
public class LinAlg {
    /** 静态初始化块：确保 JNI 原生库已加载 */
    static { NativeLoader.ensureLoaded(); }

    /* ========== 原生 JNI 方法声明（底层由 C/C++ 实现） ========== */

    /** 原生方法：矩阵求逆 */
    private static native long nativeInv(long handle);
    /** 原生方法：行列式计算 */
    private static native double nativeDet(long handle);
    /** 原生方法：奇异值分解，返回 [U, S, Vt] 三个矩阵的句柄数组 */
    private static native long[] nativeSvd(long handle);
    /** 原生方法：特征值分解，返回 [特征值向量, 特征向量矩阵] 的句柄数组 */
    private static native long[] nativeEigen(long handle);
    /** 原生方法：求解线性方程组 Ax = b */
    private static native long nativeSolve(long hA, long hb);
    /** 原生方法：QR 分解，返回 [Q, R] 两个矩阵的句柄数组 */
    private static native long[] nativeQR(long handle);
    /** 原生方法：Cholesky 分解 */
    private static native long nativeCholesky(long handle);
    /** 原生方法：LU 分解，返回 [L, U] 两个矩阵的句柄数组 */
    private static native long[] nativeLU(long handle);
    /** 原生方法：最小二乘法求解 */
    private static native long nativeLstsq(long hA, long hb);
    /** 原生方法：一维快速傅里叶变换（实数输入），返回交织排列的 [re0, im0, re1, im1, ...] 数组 */
    private static native double[] nativeFft(double[] realIn);
    /** 原生方法：一维逆快速傅里叶变换，返回实数部分 */
    private static native double[] nativeIfft(double[] realIn, double[] imagIn);

    /**
     * 计算方阵的逆矩阵。
     * <p>
     * 对于可逆矩阵 A，返回其逆矩阵 A<sup>-1</sup>，满足 A * A<sup>-1</sup> = I。
     * 若矩阵不可逆（奇异），将抛出运行时异常。
     *
     * @param a 输入的方阵（NDArray，形状为 n x n）
     * @return 逆矩阵 A<sup>-1</sup>（NDArray，形状为 n x n）
     * @throws RuntimeException 如果矩阵奇异或原生计算失败
     */
    public static NDArray inv(NDArray a) {
        return NDArray.fromHandle(nativeInv(a.getNativeHandle()));
    }

    /**
     * 计算方阵的行列式。
     * <p>
     * 行列式是方阵的一个标量属性，可用于判断矩阵是否可逆（行列式非零即可逆）。
     *
     * @param a 输入的方阵（NDArray，形状为 n x n）
     * @return 行列式的值（double）
     * @throws RuntimeException 如果原生计算失败
     */
    public static double det(NDArray a) {
        return nativeDet(a.getNativeHandle());
    }

    /**
     * 奇异值分解（SVD）。
     * <p>
     * 将矩阵 A 分解为 A = U * S * V<sup>T</sup>，其中：
     * <ul>
     *   <li>U — 左奇异向量矩阵（m x m 正交矩阵）</li>
     *   <li>S — 奇异值向量（对角矩阵的对角线元素，按降序排列）</li>
     *   <li>Vt — 右奇异向量矩阵的转置（n x n 正交矩阵）</li>
     * </ul>
     * SVD 广泛用于降维、数据压缩、推荐系统等场景。
     *
     * @param a 输入矩阵（NDArray，形状为 m x n）
     * @return 包含三个 NDArray 的数组：{U, S, Vt}
     * @throws RuntimeException 如果分解失败
     */
    public static NDArray[] svd(NDArray a) {
        long[] handles = nativeSvd(a.getNativeHandle());
        if (handles == null) throw new RuntimeException("SVD failed");
        return new NDArray[]{
            NDArray.fromHandle(handles[0]),
            NDArray.fromHandle(handles[1]),
            NDArray.fromHandle(handles[2])
        };
    }

    /**
     * 特征值分解。
     * <p>
     * 对方阵 A 求解特征值和特征向量，满足 A * v = lambda * v。
     * 输入矩阵应为方阵，对于非对称矩阵结果可能包含复数特征值。
     *
     * @param a 输入的方阵（NDArray，形状为 n x n）
     * @return 包含两个 NDArray 的数组：{特征值向量, 特征向量矩阵}
     * @throws RuntimeException 如果分解失败
     */
    public static NDArray[] eig(NDArray a) {
        long[] handles = nativeEigen(a.getNativeHandle());
        if (handles == null) throw new RuntimeException("Eigenvalue decomposition failed");
        return new NDArray[]{
            NDArray.fromHandle(handles[0]),
            NDArray.fromHandle(handles[1])
        };
    }

    /**
     * 求解线性方程组 Ax = b。
     * <p>
     * 给定系数矩阵 A 和常数向量 b，计算解向量 x。
     * 内部使用 LU 分解等高效算法。
     *
     * @param A 系数矩阵（NDArray，形状为 n x n）
     * @param b 常数向量（NDArray，形状为 n）
     * @return 解向量 x（NDArray，形状为 n）
     * @throws RuntimeException 如果方程组无解或原生计算失败
     */
    public static NDArray solve(NDArray A, NDArray b) {
        return NDArray.fromHandle(nativeSolve(A.getNativeHandle(), b.getNativeHandle()));
    }

    /**
     * QR 分解。
     * <p>
     * 将矩阵 A 分解为 A = Q * R，其中：
     * <ul>
     *   <li>Q — 正交矩阵（列向量两两正交）</li>
     *   <li>R — 上三角矩阵</li>
     * </ul>
     * QR 分解常用于求解最小二乘问题和特征值计算。
     *
     * @param a 输入矩阵（NDArray，形状为 m x n）
     * @return 包含两个 NDArray 的数组：{Q, R}
     * @throws RuntimeException 如果分解失败
     */
    public static NDArray[] qr(NDArray a) {
        long[] handles = nativeQR(a.getNativeHandle());
        if (handles == null) throw new RuntimeException("QR decomposition failed");
        return new NDArray[]{
            NDArray.fromHandle(handles[0]),
            NDArray.fromHandle(handles[1])
        };
    }

    /**
     * Cholesky 分解。
     * <p>
     * 将正定对称矩阵 A 分解为 A = L * L<sup>T</sup>，其中 L 为下三角矩阵。
     * 此分解比 LU 分解快约两倍，但仅适用于正定对称矩阵。
     *
     * @param a 输入的正定对称矩阵（NDArray，形状为 n x n）
     * @return 下三角矩阵 L（NDArray，形状为 n x n）
     * @throws RuntimeException 如果矩阵非正定或分解失败
     */
    public static NDArray cholesky(NDArray a) {
        return NDArray.fromHandle(nativeCholesky(a.getNativeHandle()));
    }

    /**
     * LU 分解。
     * <p>
     * 将矩阵 A 分解为 A = L * U，其中：
     * <ul>
     *   <li>L — 下三角矩阵（对角线元素为 1）</li>
     *   <li>U — 上三角矩阵</li>
     * </ul>
     * LU 分解是求解线性方程组和计算行列式的基础算法。
     *
     * @param a 输入矩阵（NDArray，形状为 n x n）
     * @return 包含两个 NDArray 的数组：{L, U}
     * @throws RuntimeException 如果分解失败
     */
    public static NDArray[] lu(NDArray a) {
        long[] handles = nativeLU(a.getNativeHandle());
        if (handles == null) throw new RuntimeException("LU decomposition failed");
        return new NDArray[]{
            NDArray.fromHandle(handles[0]),
            NDArray.fromHandle(handles[1])
        };
    }

    /**
     * 最小二乘法求解。
     * <p>
     * 求解超定方程组（方程个数多于未知数个数），即最小化 ||Ax - b||<sub>2</sub>。
     * 当方程组无精确解时，返回残差平方和最小的近似解。
     *
     * @param A 系数矩阵（NDArray，形状为 m x n，通常 m > n）
     * @param b 观测值向量（NDArray，形状为 m）
     * @return 最小二乘解 x（NDArray，形状为 n）
     * @throws RuntimeException 如果原生计算失败
     */
    public static NDArray lstsq(NDArray A, NDArray b) {
        return NDArray.fromHandle(nativeLstsq(A.getNativeHandle(), b.getNativeHandle()));
    }

    /**
     * 一维快速傅里叶变换（FFT）。
     * <p>
     * 对实数输入信号执行离散傅里叶变换，返回频域表示。
     * 输出为交织排列的复数数组：[实部0, 虚部0, 实部1, 虚部1, ...]。
     * 输入长度应为 2 的幂次以获得最佳性能。
     *
     * @param signal 输入的实数时域信号数组
     * @return 交织排列的复数频域结果，长度为输入的两倍
     */
    public static double[] fft(double[] signal) {
        return nativeFft(signal);
    }

    /**
     * 一维逆快速傅里叶变换（IFFT）。
     * <p>
     * 将频域信号转换回时域，仅返回实数部分。
     * 与 {@link #fft} 配合使用可实现信号的完整往返变换。
     *
     * @param real 频域信号的实部数组
     * @param imag 频域信号的虚部数组
     * @return 时域信号的实数部分数组
     */
    public static double[] ifft(double[] real, double[] imag) {
        return nativeIfft(real, imag);
    }

    /**
     * 计算向量的 L2 范数（欧几里得范数）。
     * <p>
     * 即 sqrt(x<sub>1</sub><sup>2</sup> + x<sub>2</sub><sup>2</sup> + ... + x<sub>n</sub><sup>2</sup>)，
     * 表示向量在欧几里得空间中的"长度"。
     * 此方法为纯 Java 实现，无需调用原生库。
     *
     * @param a 输入向量（NDArray，一维数组）
     * @return 向量的 L2 范数值（double）
     */
    public static double norm(NDArray a) {
        double sum = 0;
        double[] data = a.toDoubleArray();
        // 遍历所有元素，累加平方和
        for (double v : data) sum += v * v;
        // 对平方和取平方根即为 L2 范数
        return Math.sqrt(sum);
    }

    /**
     * 计算方阵的迹（trace）。
     * <p>
     * 矩阵的迹定义为对角线元素之和：tr(A) = a<sub>11</sub> + a<sub>22</sub> + ... + a<sub>nn</sub>。
     * 迹等于所有特征值之和，是矩阵的一个重要不变量。
     * 此方法为纯 Java 实现，无需调用原生库。
     *
     * @param a 输入矩阵（NDArray，形状为 m x n）
     * @return 矩阵的迹（double）
     * @throws IllegalArgumentException 如果输入不是二维矩阵
     */
    public static double trace(NDArray a) {
        if (a.ndim() != 2) throw new IllegalArgumentException("Not a matrix");
        // 取行数和列数的较小值作为对角线长度
        int n = Math.min(a.shape()[0], a.shape()[1]);
        double[] data = a.toDoubleArray();
        int cols = a.shape()[1];
        double tr = 0;
        // 沿主对角线累加元素：data[i][i] 在一维存储中的索引为 i * cols + i
        for (int i = 0; i < n; i++) tr += data[i * cols + i];
        return tr;
    }
}
