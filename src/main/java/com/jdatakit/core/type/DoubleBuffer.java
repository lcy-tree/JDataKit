package com.jdatakit.core.type;

import java.util.Arrays;

/**
 * double 类型数据缓冲区实现。
 * <p>
 * 通过包装 Java 原生 {@code double[]} 数组实现 {@link DataBuffer} 接口，
 * 提供高性能的数值数据存储和操作能力。
 * </p>
 *
 * <p>
 * 特有功能：
 * <ul>
 *   <li>{@link #fill(double)} - 用指定值填充整个缓冲区</li>
 *   <li>{@link #sort()} - 对缓冲区内容进行升序排序</li>
 *   <li>{@link #min()} / {@link #max()} - 查找最小值/最大值</li>
 *   <li>{@link #sum()} / {@link #mean()} - 求和/求均值</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   DoubleBuffer buf = new DoubleBuffer(1024);
 *   buf.set(0, 3.14);
 *   double val = buf.get(0);
 *   DoubleBuffer sorted = buf.copy();
 *   sorted.sort();
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class DoubleBuffer implements DataBuffer<Double> {

    /** 底层数据存储数组 */
    private final double[] data;

    /** 缓冲区视图的起始偏移量（用于 slice 操作） */
    private final int offset;

    /** 缓冲区中的有效元素数量 */
    private final int length;

    /**
     * 创建指定容量的空缓冲区。
     * <p>
     * 所有元素初始化为 0.0。
     * </p>
     *
     * @param capacity 缓冲区容量（元素数量）
     * @throws IllegalArgumentException 如果容量为负数
     */
    public DoubleBuffer(int capacity) {
        if (capacity < 0) {
            throw new IllegalArgumentException("缓冲区容量不能为负数: " + capacity);
        }
        this.data = new double[capacity];
        this.offset = 0;
        this.length = capacity;
    }

    /**
     * 用已有的数组创建缓冲区。
     * <p>
     * 注意：此构造器直接引用传入的数组（不复制），外部修改数组会影响缓冲区。
     * 如需独立副本，请使用 {@link #copy()}。
     * </p>
     *
     * @param data 原始数据数组
     */
    public DoubleBuffer(double[] data) {
        if (data == null) {
            throw new IllegalArgumentException("数据数组不能为null");
        }
        this.data = data;
        this.offset = 0;
        this.length = data.length;
    }

    /**
     * 内部构造器：用于创建切片视图。
     *
     * @param data   底层数组引用
     * @param offset 起始偏移量
     * @param length 有效元素数量
     */
    private DoubleBuffer(double[] data, int offset, int length) {
        this.data = data;
        this.offset = offset;
        this.length = length;
    }

    /**
     * 获取指定索引位置的 double 值。
     *
     * @param index 元素索引，范围 [0, size())
     * @return 该位置的 double 值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    @Override
    public Double get(int index) {
        checkIndex(index);
        return data[offset + index];
    }

    /**
     * 获取指定索引位置的原始 double 值（自动拆箱优化）。
     *
     * @param index 元素索引
     * @return 原始 double 值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    public double getDouble(int index) {
        checkIndex(index);
        return data[offset + index];
    }

    /**
     * 设置指定索引位置的值。
     *
     * @param index 元素索引，范围 [0, size())
     * @param value 要设置的 double 值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    @Override
    public void set(int index, Double value) {
        checkIndex(index);
        data[offset + index] = value;
    }

    /**
     * 设置指定索引位置的原始 double 值（避免装箱开销）。
     *
     * @param index 元素索引
     * @param value 要设置的原始 double 值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    public void setDouble(int index, double value) {
        checkIndex(index);
        data[offset + index] = value;
    }

    /**
     * 获取缓冲区中的元素数量。
     *
     * @return 元素数量
     */
    @Override
    public int size() {
        return length;
    }

    /**
     * 创建该缓冲区的深拷贝。
     * <p>
     * 返回的新缓冲区拥有独立的底层数组，修改不会相互影响。
     * </p>
     *
     * @return 独立的缓冲区副本
     */
    @Override
    public DataBuffer<Double> copy() {
        double[] copied = new double[length];
        System.arraycopy(data, offset, copied, 0, length);
        return new DoubleBuffer(copied);
    }

    /**
     * 创建该缓冲区的切片视图。
     * <p>
     * 视图与原始缓冲区共享底层数据，对视图的修改会反映到原始缓冲区。
     * </p>
     *
     * @param start 起始索引（包含）
     * @param end   结束索引（不包含）
     * @return 切片视图
     * @throws IndexOutOfBoundsException 如果索引超出范围
     * @throws IllegalArgumentException  如果 start > end
     */
    @Override
    public DataBuffer<Double> slice(int start, int end) {
        if (start < 0 || end > length) {
            throw new IndexOutOfBoundsException(
                "切片范围[" + start + ", " + end + ")超出缓冲区大小" + length);
        }
        if (start > end) {
            throw new IllegalArgumentException(
                "起始索引(" + start + ")不能大于结束索引(" + end + ")");
        }
        return new DoubleBuffer(data, offset + start, end - start);
    }

    /**
     * 获取数据类型。
     *
     * @return {@link DataType#FLOAT64}
     */
    @Override
    public DataType dataType() {
        return DataType.FLOAT64;
    }

    /**
     * 用指定值填充整个缓冲区。
     *
     * @param value 填充值
     */
    public void fill(double value) {
        Arrays.fill(data, offset, offset + length, value);
    }

    /**
     * 对缓冲区内容进行升序排序。
     * <p>
     * 直接在底层数组的视图范围内进行排序，会影响所有共享同一底层数组的视图。
     * </p>
     */
    public void sort() {
        // 复制到临时数组排序后再写回，避免破坏偏移量语义
        double[] temp = new double[length];
        System.arraycopy(data, offset, temp, 0, length);
        Arrays.sort(temp);
        System.arraycopy(temp, 0, data, offset, length);
    }

    /**
     * 查找缓冲区中的最小值。
     *
     * @return 最小值
     * @throws IllegalStateException 如果缓冲区为空
     */
    public double min() {
        if (length == 0) {
            throw new IllegalStateException("空缓冲区无最小值");
        }
        double min = data[offset];
        for (int i = 1; i < length; i++) {
            if (data[offset + i] < min) {
                min = data[offset + i];
            }
        }
        return min;
    }

    /**
     * 查找缓冲区中的最大值。
     *
     * @return 最大值
     * @throws IllegalStateException 如果缓冲区为空
     */
    public double max() {
        if (length == 0) {
            throw new IllegalStateException("空缓冲区无最大值");
        }
        double max = data[offset];
        for (int i = 1; i < length; i++) {
            if (data[offset + i] > max) {
                max = data[offset + i];
            }
        }
        return max;
    }

    /**
     * 计算缓冲区中所有元素的总和。
     *
     * @return 元素总和
     */
    public double sum() {
        double total = 0.0;
        for (int i = 0; i < length; i++) {
            total += data[offset + i];
        }
        return total;
    }

    /**
     * 计算缓冲区中所有元素的算术平均值。
     *
     * @return 算术平均值
     * @throws IllegalStateException 如果缓冲区为空
     */
    public double mean() {
        if (length == 0) {
            throw new IllegalStateException("空缓冲区无法计算均值");
        }
        return sum() / length;
    }

    /**
     * 将缓冲区内容转换为新的 double 数组。
     *
     * @return 包含缓冲区所有元素的数组副本
     */
    public double[] toArray() {
        double[] arr = new double[length];
        System.arraycopy(data, offset, arr, 0, length);
        return arr;
    }

    /**
     * 检查索引是否在有效范围内。
     *
     * @param index 待检查的索引
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    private void checkIndex(int index) {
        if (index < 0 || index >= length) {
            throw new IndexOutOfBoundsException(
                "索引 " + index + " 超出范围 [0, " + length + ")");
        }
    }

    /**
     * 返回缓冲区的字符串表示。
     *
     * @return 格式化的字符串
     */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("DoubleBuffer[");
        int limit = Math.min(length, 20); // 最多显示20个元素
        for (int i = 0; i < limit; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(data[offset + i]);
        }
        if (length > 20) {
            sb.append(", ...(").append(length).append("个元素)");
        }
        sb.append("]");
        return sb.toString();
    }
}
