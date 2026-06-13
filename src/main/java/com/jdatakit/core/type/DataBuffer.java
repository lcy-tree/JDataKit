package com.jdatakit.core.type;

/**
 * 泛型数据缓冲区接口。
 * <p>
 * 定义了用于存储和操作一维数据序列的统一契约，支持按索引读写、
 * 复制、切片等基本操作。具体实现可针对不同数据类型（如 double、int、long）
 * 提供高性能的原生数组包装。
 * </p>
 *
 * <p>
 * 设计要点：
 * <ul>
 *   <li>不可变契约：{@link #copy()} 返回独立副本，不与原缓冲区共享数据</li>
 *   <li>切片语义：{@link #slice(int, int)} 返回的视图与原缓冲区共享底层数据</li>
 *   <li>边界检查：所有索引操作均需进行越界校验</li>
 * </ul>
 * </p>
 *
 * @param <T> 缓冲区中存储的元素类型
 * @author JDataKit Team
 * @since 1.0
 */
public interface DataBuffer<T> {

    /**
     * 获取指定索引位置的元素值。
     *
     * @param index 元素索引，范围 [0, size())
     * @return 该位置的元素值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    T get(int index);

    /**
     * 设置指定索引位置的元素值。
     *
     * @param index 元素索引，范围 [0, size())
     * @param value 要设置的值
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    void set(int index, T value);

    /**
     * 获取缓冲区中元素的数量。
     *
     * @return 元素数量
     */
    int size();

    /**
     * 创建该缓冲区的深拷贝。
     * <p>
     * 返回的新缓冲区包含相同的数据，但底层数组是独立的，
     * 修改新缓冲区不会影响原始缓冲区。
     * </p>
     *
     * @return 缓冲区的独立副本
     */
    DataBuffer<T> copy();

    /**
     * 创建该缓冲区的切片视图。
     * <p>
     * 返回的视图与原始缓冲区共享底层数据，对视图的修改会反映到原始缓冲区。
     * 切片范围为 [start, end)，即包含 start 但不包含 end。
     * </p>
     *
     * @param start 起始索引（包含）
     * @param end   结束索引（不包含）
     * @return 指定范围的切片视图
     * @throws IndexOutOfBoundsException 如果 start 或 end 超出范围
     * @throws IllegalArgumentException  如果 start > end
     */
    DataBuffer<T> slice(int start, int end);

    /**
     * 获取该缓冲区对应的数据类型。
     *
     * @return 数据类型枚举值
     */
    DataType dataType();
}
