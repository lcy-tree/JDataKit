package com.jdatakit.core.shape;

/**
 * 步幅（Stride）计算工具类。
 * <p>
 * 步幅描述了在多维数组的线性存储中，沿各维度移动一个位置时需要跳过的元素数量。
 * 该类支持两种常见的内存布局约定：
 * <ul>
 *   <li><b>C-order（行优先）</b>: 最右边的维度变化最快，如 NumPy 默认</li>
 *   <li><b>Fortran-order（列优先）</b>: 最左边的维度变化最快，如 MATLAB/Fortran 默认</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 步幅计算示例（C-order）:
 *   形状 [2, 3, 4] -> 步幅 [12, 4, 1]
 *   含义: 沿第0维移动1个位置跳12个元素，沿第1维跳4个元素，沿第2维跳1个元素
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class StrideUtil {

    /** 内存布局枚举：C顺序（行优先）和Fortran顺序（列优先） */
    public enum Order {
        /** C顺序（行优先），最右维度变化最快 */
        C,
        /** Fortran顺序（列优先），最左维度变化最快 */
        FORTRAN
    }

    /**
     * 私有构造器，防止实例化工具类。
     */
    private StrideUtil() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    /**
     * 使用默认的 C-order 计算步幅数组。
     *
     * @param shape 张量形状
     * @return 步幅数组
     */
    public static int[] computeStrides(Shape shape) {
        return computeStrides(shape, Order.C);
    }

    /**
     * 计算指定内存布局的步幅数组。
     *
     * @param shape 张量形状
     * @param order 内存布局（C-order 或 Fortran-order）
     * @return 步幅数组
     */
    public static int[] computeStrides(Shape shape, Order order) {
        int ndim = shape.ndim();
        int[] strides = new int[ndim];

        if (order == Order.C) {
            // C-order: 最右维度步幅为1，从右向左累乘
            strides[ndim - 1] = 1;
            for (int i = ndim - 2; i >= 0; i--) {
                strides[i] = strides[i + 1] * shape.get(i + 1);
            }
        } else {
            // Fortran-order: 最左维度步幅为1，从左向右累乘
            strides[0] = 1;
            for (int i = 1; i < ndim; i++) {
                strides[i] = strides[i - 1] * shape.get(i - 1);
            }
        }
        return strides;
    }

    /**
     * 根据多维索引和步幅计算线性偏移量。
     * <p>
     * 将多维坐标 [i0, i1, i2, ...] 映射到线性存储中的偏移量：
     * offset = i0 * strides[0] + i1 * strides[1] + i2 * strides[2] + ...
     * </p>
     *
     * @param indices 多维索引数组
     * @param strides 步幅数组
     * @return 线性偏移量
     * @throws IllegalArgumentException 如果 indices 和 strides 长度不一致
     */
    public static int offset(int[] indices, int[] strides) {
        if (indices.length != strides.length) {
            throw new IllegalArgumentException(
                "索引维度数(" + indices.length + ")与步幅维度数(" + strides.length + ")不匹配");
        }
        int off = 0;
        for (int i = 0; i < indices.length; i++) {
            off += indices[i] * strides[i];
        }
        return off;
    }

    /**
     * 根据线性偏移量和步幅反向计算多维索引。
     * <p>
     * 通过整除和取模运算，将线性偏移量分解为各维度的坐标。
     * </p>
     *
     * @param offset 线性偏移量
     * @param strides 步幅数组
     * @param shape 张量形状（用于边界校验）
     * @return 多维索引数组
     * @throws IllegalArgumentException 如果偏移量超出形状表示的范围
     */
    public static int[] indices(int offset, int[] strides, int[] shape) {
        if (strides.length != shape.length) {
            throw new IllegalArgumentException(
                "步幅维度数(" + strides.length + ")与形状维度数(" + shape.length + ")不匹配");
        }
        int ndim = shape.length;
        int[] result = new int[ndim];
        int remaining = offset;

        for (int i = 0; i < ndim; i++) {
            if (strides[i] > 0) {
                result[i] = remaining / strides[i];
                remaining %= strides[i];
            } else {
                result[i] = 0;
            }
            // 边界校验
            if (result[i] < 0 || result[i] >= shape[i]) {
                throw new IllegalArgumentException(
                    "偏移量 " + offset + " 在形状 " + java.util.Arrays.toString(shape) +
                    " 中无效：第 " + i + " 维索引 " + result[i] + " 超出范围 [0, " + shape[i] + ")");
            }
        }
        return result;
    }

    /**
     * 验证多维索引是否在给定形状的有效范围内。
     *
     * @param indices 多维索引
     * @param shape   张量形状
     * @return 如果所有索引均在有效范围内返回 {@code true}
     */
    public static boolean isValidIndices(int[] indices, int[] shape) {
        if (indices.length != shape.length) {
            return false;
        }
        for (int i = 0; i < indices.length; i++) {
            if (indices[i] < 0 || indices[i] >= shape[i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * 计算给定形状对应的连续存储所需的总元素数。
     * <p>
     * 等同于所有维度大小的乘积。
     * </p>
     *
     * @param shape 张量形状
     * @return 总元素数
     */
    public static int totalSize(int[] shape) {
        int size = 1;
        for (int dim : shape) {
            size *= dim;
        }
        return size;
    }

    /**
     * 判断给定的步幅是否对应连续存储布局（C-order）。
     *
     * @param shape   张量形状
     * @param strides 步幅数组
     * @return 如果是连续存储返回 {@code true}
     */
    public static boolean isContiguousC(int[] shape, int[] strides) {
        if (shape.length != strides.length) {
            return false;
        }
        int ndim = shape.length;
        int expected = 1;
        for (int i = ndim - 1; i >= 0; i--) {
            if (strides[i] != expected) {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }
}
