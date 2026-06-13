/**
 * 文件名：ArrayMath.java
 * 项目名：JDataKit
 * 描述：纯 Java 数组数学运算库，提供一维和二维数组的常用数学运算。
 *       作为 JNI/Native 加速库不可用时的回退实现，适用于小数组场景。
 * @author JDataKit
 */
package com.jdatakit.core;

import java.util.Arrays;

/**
 * 纯 Java 数组数学运算。
 * <p>
 * 所有方法均为纯静态函数，不依赖 JNI 或外部库。
 * 对于小数组（几千元素以内），性能与原生实现相当；
 * 大数组建议使用 JNI 加速版本。
 *
 * <p>使用示例：
 * <pre>{@code
 * double[] a = {1, 2, 3};
 * double[] b = {4, 5, 6};
 * double[] sum = ArrayMath.add(a, b);       // {5, 7, 9}
 * double dot = ArrayMath.dot(a, b);          // 32.0
 * double mean = ArrayMath.mean(a);           // 2.0
 * double[][] C = ArrayMath.matmul(A, B);     // 矩阵乘法
 * }</pre>
 */
public final class ArrayMath {

    /** 不允许实例化 */
    private ArrayMath() { }

    /* ===== 逐元素二元运算 ===== */

    /**
     * 逐元素加法 c[i] = a[i] + b[i]。
     *
     * @param a 第一个数组
     * @param b 第二个数组（长度必须与 a 相同）
     * @return 新的结果数组
     * @throws IllegalArgumentException 如果长度不匹配
     */
    public static double[] add(double[] a, double[] b) {
        checkSameLength(a, b);
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = a[i] + b[i];
        }
        return result;
    }

    /**
     * 逐元素减法 c[i] = a[i] - b[i]。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 新的结果数组
     */
    public static double[] sub(double[] a, double[] b) {
        checkSameLength(a, b);
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = a[i] - b[i];
        }
        return result;
    }

    /**
     * 逐元素乘法 c[i] = a[i] * b[i]。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 新的结果数组
     */
    public static double[] mul(double[] a, double[] b) {
        checkSameLength(a, b);
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = a[i] * b[i];
        }
        return result;
    }

    /**
     * 逐元素除法 c[i] = a[i] / b[i]。
     * <p>
     * 除以零返回 {@link Double#NaN}，不抛出异常。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 新的结果数组
     */
    public static double[] div(double[] a, double[] b) {
        checkSameLength(a, b);
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = b[i] == 0.0 ? Double.NaN : a[i] / b[i];
        }
        return result;
    }

    /* ===== 标量运算 ===== */

    /**
     * 数组加标量 result[i] = a[i] + scalar。
     *
     * @param a      输入数组
     * @param scalar 标量值
     * @return 新的结果数组
     */
    public static double[] add(double[] a, double scalar) {
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = a[i] + scalar;
        }
        return result;
    }

    /**
     * 数组乘标量 result[i] = a[i] * scalar。
     *
     * @param a      输入数组
     * @param scalar 标量值
     * @return 新的结果数组
     */
    public static double[] scale(double[] a, double scalar) {
        double[] result = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            result[i] = a[i] * scalar;
        }
        return result;
    }

    /* ===== 向量运算 ===== */

    /**
     * 计算点积（内积） dot = sum(a[i] * b[i])。
     *
     * @param a 第一个向量
     * @param b 第二个向量
     * @return 点积结果
     */
    public static double dot(double[] a, double[] b) {
        checkSameLength(a, b);
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /* ===== 聚合运算 ===== */

    /**
     * 计算数组元素之和。
     *
     * @param a 输入数组
     * @return 元素之和
     */
    public static double sum(double[] a) {
        double s = 0;
        for (double v : a) s += v;
        return s;
    }

    /**
     * 计算数组元素均值。
     *
     * @param a 输入数组
     * @return 均值，空数组返回 NaN
     */
    public static double mean(double[] a) {
        if (a.length == 0) return Double.NaN;
        return sum(a) / a.length;
    }

    /**
     * 查找数组最小值。
     *
     * @param a 输入数组
     * @return 最小值，空数组返回 Infinity
     */
    public static double min(double[] a) {
        if (a.length == 0) return Double.POSITIVE_INFINITY;
        double m = a[0];
        for (int i = 1; i < a.length; i++) {
            if (a[i] < m) m = a[i];
        }
        return m;
    }

    /**
     * 查找数组最大值。
     *
     * @param a 输入数组
     * @return 最大值，空数组返回 -Infinity
     */
    public static double max(double[] a) {
        if (a.length == 0) return Double.NEGATIVE_INFINITY;
        double m = a[0];
        for (int i = 1; i < a.length; i++) {
            if (a[i] > m) m = a[i];
        }
        return m;
    }

    /**
     * 计算样本标准差（无偏估计，分母为 n-1）。
     *
     * @param a 输入数组
     * @return 样本标准差，空数组或单元素数组返回 NaN
     */
    public static double std(double[] a) {
        if (a.length <= 1) return Double.NaN;
        double m = mean(a);
        double sumSq = 0;
        for (double v : a) {
            double diff = v - m;
            sumSq += diff * diff;
        }
        return Math.sqrt(sumSq / (a.length - 1));
    }

    /* ===== 矩阵运算 ===== */

    /**
     * 矩阵乘法 C = A * B。
     * <p>
     * A 为 (m x k) 矩阵，B 为 (k x n) 矩阵，结果 C 为 (m x n) 矩阵。
     * 使用简单的三层循环实现，适用于中小矩阵。
     *
     * @param a 矩阵 A（二维数组，a.length 行，a[0].length 列）
     * @param b 矩阵 B（行数必须等于 A 的列数）
     * @return 乘积矩阵 C
     * @throws IllegalArgumentException 如果矩阵维度不兼容
     */
    public static double[][] matmul(double[][] a, double[][] b) {
        int m = a.length;
        int k = a[0].length;
        int n = b[0].length;

        if (b.length != k) {
            throw new IllegalArgumentException(
                "矩阵维度不兼容: A(" + m + "x" + k + ") * B(" + b.length + "x" + n + ")");
        }

        double[][] c = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int l = 0; l < k; l++) {
                    sum += a[i][l] * b[l][j];
                }
                c[i][j] = sum;
            }
        }
        return c;
    }

    /**
     * 矩阵转置。
     *
     * @param a 输入矩阵
     * @return 转置后的矩阵
     */
    public static double[][] transpose(double[][] a) {
        int m = a.length;
        int n = a[0].length;
        double[][] t = new double[n][m];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                t[j][i] = a[i][j];
            }
        }
        return t;
    }

    /* ===== 广播运算 ===== */

    /**
     * 广播加法。
     * <p>
     * 将较小的数组广播到较大数组的形状后执行逐元素加法。
     * 广播规则：沿指定轴重复较小数组以匹配较大数组的形状。
     *
     * @param a      第一个数组（较长）
     * @param b      第二个数组（较短，将被广播）
     * @param aShape 第一个数组的形状描述（用于广播逻辑）
     * @param bShape 第二个数组的形状描述
     * @return 广播加法的结果数组
     * @throws IllegalArgumentException 如果形状不兼容
     */
    public static double[] broadcastAdd(double[] a, double[] b, int[] aShape, int[] bShape) {
        if (a.length == b.length) {
            return add(a, b);
        }

        // 情况：标量广播到整个数组
        if (b.length == 1) {
            return add(a, b[0]);
        }
        if (a.length == 1) {
            return add(b, a[0]);
        }

        // 情况：行向量广播到矩阵（按行重复）
        if (bShape.length == 1 && aShape.length == 2) {
            int rows = aShape[0];
            int cols = aShape[1];
            if (b.length != cols) {
                throw new IllegalArgumentException("广播维度不兼容");
            }
            double[] result = new double[a.length];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    result[r * cols + c] = a[r * cols + c] + b[c];
                }
            }
            return result;
        }

        throw new IllegalArgumentException("不支持的广播形状组合");
    }

    /**
     * 广播乘法。
     * <p>
     * 将较小的数组广播到较大数组的形状后执行逐元素乘法。
     *
     * @param a      第一个数组
     * @param b      第二个数组（将被广播）
     * @param aShape 第一个数组的形状描述
     * @param bShape 第二个数组的形状描述
     * @return 广播乘法的结果数组
     */
    public static double[] broadcastMul(double[] a, double[] b, int[] aShape, int[] bShape) {
        if (a.length == b.length) {
            return mul(a, b);
        }

        // 标量广播
        if (b.length == 1) {
            return scale(a, b[0]);
        }
        if (a.length == 1) {
            return scale(b, a[0]);
        }

        // 行向量广播到矩阵
        if (bShape.length == 1 && aShape.length == 2) {
            int rows = aShape[0];
            int cols = aShape[1];
            if (b.length != cols) {
                throw new IllegalArgumentException("广播维度不兼容");
            }
            double[] result = new double[a.length];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    result[r * cols + c] = a[r * cols + c] * b[c];
                }
            }
            return result;
        }

        throw new IllegalArgumentException("不支持的广播形状组合");
    }

    /* ===== 辅助方法 ===== */

    /**
     * 检查两个数组长度是否相同。
     */
    private static void checkSameLength(double[] a, double[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                "数组长度不匹配: " + a.length + " vs " + b.length);
        }
    }
}
