package com.jdatakit.ndarray;

import java.util.Arrays;

/**
 * Shape.java — 数组形状描述类
 * <p>
 * 所属项目：JDataKit
 * <p>
 * 描述：封装 N 维数组的形状（各维度大小）信息，并提供步幅（strides）计算功能。
 * 步幅用于将多维索引映射到一维连续内存中的线性偏移量，
 * 是 NDArray 元素寻址的核心数据结构。
 * </p>
 * <p>
 * 例如：形状为 [2, 3, 4] 的三维数组，其步幅为 [12, 4, 1]，
 * 访问元素 (i, j, k) 对应的内存偏移为 i*12 + j*4 + k*1。
 * </p>
 *
 * @author JDataKit
 */
public class Shape {

    /** 各维度大小的数组，例如 [2, 3, 4] 表示 2 行 3 列 4 深的三维数组 */
    private final int[] dims;

    /**
     * 通过各维度大小构造 Shape 对象。
     *
     * @param dims 可变参数，依次传入每个维度的大小，例如 {@code new Shape(2, 3, 4)}
     */
    public Shape(int... dims) {
        this.dims = dims.clone();  // 防御性拷贝，避免外部修改影响内部状态
    }

    /**
     * 返回数组的维度数（即 ndim）。
     *
     * @return 维度数，例如二维数组返回 2
     */
    public int ndim() { return dims.length; }

    /**
     * 返回第 i 个维度的大小。
     *
     * @param i 维度索引（从 0 开始）
     * @return 第 i 个维度的大小
     * @throws ArrayIndexOutOfBoundsException 如果索引越界
     */
    public int get(int i) { return dims[i]; }

    /**
     * 返回维度数组的防御性拷贝。
     *
     * @return 各维度大小的数组副本
     */
    public int[] getDims() { return dims.clone(); }

    /**
     * 计算数组中所有元素的总数（即各维度大小的乘积）。
     * <p>
     * 例如形状 [2, 3, 4] 的 size 为 2*3*4 = 24。
     * </p>
     *
     * @return 元素总数
     */
    public int size() {
        int s = 1;
        for (int d : dims) s *= d;
        return s;
    }

    /**
     * 根据当前形状计算行优先（C 风格）步幅数组。
     * <p>
     * 步幅定义了沿每个维度移动一个单位时，在一维连续内存中需要跳过的元素个数。
     * 计算规则：最后一维步幅为 1，其余维度步幅 = 后一维步幅 * 后一维大小。
     * </p>
     * <p>
     * 例如：形状 [2, 3, 4] 的步幅为 [12, 4, 1]。
     * </p>
     *
     * @return 步幅数组，长度与维度数相同
     */
    public int[] computeStrides() {
        int[] strides = new int[dims.length];
        if (dims.length == 0) return strides;
        // 从最后一维开始，步幅为 1
        strides[dims.length - 1] = 1;
        // 向前递推：strides[i] = strides[i+1] * dims[i+1]
        for (int i = dims.length - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        return strides;
    }

    /**
     * 比较两个 Shape 对象是否相等（维度数组完全相同）。
     *
     * @param o 待比较的对象
     * @return 如果维度数组完全相同则返回 {@code true}
     */
    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Shape)) return false;
        return Arrays.equals(dims, ((Shape) o).dims);
    }

    /**
     * 基于维度数组计算哈希码。
     *
     * @return 哈希码值
     */
    @Override
    public int hashCode() { return Arrays.hashCode(dims); }

    /**
     * 返回形状的字符串表示，格式如 "[2, 3, 4]"。
     *
     * @return 形状的可读字符串
     */
    @Override
    public String toString() { return Arrays.toString(dims); }
}
