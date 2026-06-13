/**
 * 文件名：ArrayUtil.java
 * 项目名：JDataKit
 * 描述：数组工具类，提供一维和二维 double 数组的常用操作，
 *       包括展平、深拷贝、重塑、排序索引、去重、随机采样等。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.Random;

/**
 * 数组工具类。
 * <p>
 * 所有方法均为纯静态函数，不会修改传入的原始数组（除 shuffle 外）。
 *
 * <p>使用示例：
 * <pre>{@code
 * double[] flat = ArrayUtil.flatten(new double[][]{{1,2},{3,4}});
 * int[] indices = ArrayUtil.argsort(new double[]{3,1,2});
 * double[] unique = ArrayUtil.unique(new double[]{1,2,2,3,3,3});
 * }</pre>
 */
public final class ArrayUtil {

    /** 默认随机种子，用于可复现的采样 */
    private static final Random DEFAULT_RANDOM = new Random(42);

    /** 不允许实例化 */
    private ArrayUtil() { }

    /* ===== 二维数组操作 ===== */

    /**
     * 将二维数组展平为一维数组（行优先顺序）。
     *
     * @param data 二维数组
     * @return 展平后的一维数组
     */
    public static double[] flatten(double[][] data) {
        int totalLength = 0;
        for (double[] row : data) {
            totalLength += row.length;
        }
        double[] result = new double[totalLength];
        int offset = 0;
        for (double[] row : data) {
            System.arraycopy(row, 0, result, offset, row.length);
            offset += row.length;
        }
        return result;
    }

    /**
     * 深拷贝二维数组。
     * <p>
     * 返回的数组与原数组完全独立，修改互不影响。
     *
     * @param data 原二维数组
     * @return 深拷贝后的新数组
     */
    public static double[][] deepCopy(double[][] data) {
        double[][] copy = new double[data.length][];
        for (int i = 0; i < data.length; i++) {
            copy[i] = data[i].clone();
        }
        return copy;
    }

    /**
     * 将一维数组重塑为二维数组（按指定列数分行）。
     * <p>
     * 若 data.length 不能被 cols 整除，最后一行将短于其他行。
     *
     * @param data 一维数组
     * @param cols 每行的列数
     * @return 重塑后的二维数组
     * @throws IllegalArgumentException 如果 cols <= 0
     */
    public static double[][] to2D(double[] data, int cols) {
        if (cols <= 0) {
            throw new IllegalArgumentException("列数必须大于 0: " + cols);
        }
        int rows = (data.length + cols - 1) / cols;  // 向上取整
        double[][] result = new double[rows][];
        for (int r = 0; r < rows; r++) {
            int start = r * cols;
            int end = Math.min(start + cols, data.length);
            result[r] = Arrays.copyOfRange(data, start, end);
        }
        return result;
    }

    /* ===== 一维数组操作 ===== */

    /**
     * 对数组进行间接排序，返回排序后的索引数组。
     * <p>
     * 不修改原数组。返回的索引 i 满足 data[indices[0]] <= data[indices[1]] <= ...
     *
     * @param data 待排序数组
     * @return 排序后的索引数组（升序）
     */
    public static int[] argsort(double[] data) {
        Integer[] indices = new Integer[data.length];
        for (int i = 0; i < data.length; i++) {
            indices[i] = i;
        }
        Arrays.sort(indices, (a, b) -> Double.compare(data[a], data[b]));

        int[] result = new int[data.length];
        for (int i = 0; i < data.length; i++) {
            result[i] = indices[i];
        }
        return result;
    }

    /**
     * 获取数组中的唯一值（保持首次出现的顺序）。
     *
     * @param data 输入数组
     * @return 去重后的数组（保持原始顺序）
     */
    public static double[] unique(double[] data) {
        LinkedHashSet<Double> seen = new LinkedHashSet<>();
        for (double v : data) {
            seen.add(v);
        }
        double[] result = new double[seen.size()];
        int i = 0;
        for (Double v : seen) {
            result[i++] = v;
        }
        return result;
    }

    /**
     * 生成从 0 到 n-1 的连续整数数组。
     *
     * @param n 数组长度
     * @return [0, 1, 2, ..., n-1]
     */
    public static double[] range(int n) {
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            result[i] = i;
        }
        return result;
    }

    /**
     * 就地随机打乱数组（Fisher-Yates 洗牌算法）。
     * <p>
     * 注意：此方法会修改传入的数组。
     *
     * @param data 待打乱的数组
     */
    public static void shuffle(double[] data) {
        shuffle(data, DEFAULT_RANDOM);
    }

    /**
     * 使用指定随机源就地随机打乱数组。
     *
     * @param data   待打乱的数组
     * @param random 随机源
     */
    public static void shuffle(double[] data, Random random) {
        for (int i = data.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            double temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    }

    /**
     * 从数组中随机采样 n 个元素（不放回）。
     * <p>
     * 使用洗牌后截取前 n 个元素的策略，不修改原数组。
     *
     * @param data 源数组
     * @param n    采样数量
     * @return 采样后的数组
     * @throws IllegalArgumentException 如果 n > data.length
     */
    public static double[] sample(double[] data, int n) {
        if (n > data.length) {
            throw new IllegalArgumentException(
                "采样数 " + n + " 不能大于数组长度 " + data.length);
        }
        double[] copy = data.clone();
        shuffle(copy, DEFAULT_RANDOM);
        return Arrays.copyOf(copy, n);
    }

    /**
     * 将两个数组组合为 {@link Pair} 对象。
     * <p>
     * 两个数组长度必须相同。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 包含两个数组的 Pair 对象
     * @throws IllegalArgumentException 如果数组长度不同
     */
    public static Pair<double[], double[]> zip(double[] a, double[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                "数组长度不匹配: " + a.length + " vs " + b.length);
        }
        return Pair.of(a.clone(), b.clone());
    }

    /**
     * 将 {@link Pair} 对象解包为两个独立的数组。
     *
     * @param pair 包含两个数组的 Pair 对象
     * @return 包含 first 和 second 的数组的 Pair
     */
    public static Pair<double[], double[]> unzip(Pair<double[], double[]> pair) {
        return Pair.of(pair.getFirst().clone(), pair.getSecond().clone());
    }
}
