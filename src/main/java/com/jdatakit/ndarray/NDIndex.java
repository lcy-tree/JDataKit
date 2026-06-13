package com.jdatakit.ndarray;

import com.jdatakit.NativeLoader;

/**
 * NDIndex.java — 多维索引工具类
 * <p>
 * 所属项目：JDataKit
 * <p>
 * 描述：提供类似 NumPy 风格的多维索引构造工具。支持以下索引方式：
 * <ul>
 *   <li>{@code all()} — 全选（对应 Python 的 {@code :}）</li>
 *   <li>{@code at(i)} — 选取指定位置</li>
 *   <li>{@code range(start, end)} — 切片范围</li>
 *   <li>{@code range(start, end, step)} — 带步长的切片范围</li>
 * </ul>
 * 使用 {@link #of(Object...)} 工厂方法将多个维度的索引组合成一个 NDIndex 对象，
 * 用于 NDArray 的高级索引和切片操作。
 * </p>
 *
 * @author JDataKit
 */
public class NDIndex {

    /** 各维度的索引描述，可以是字符串 ":"、整数、或 int[] 切片范围 */
    private final Object[] indices;

    /**
     * 构造多维索引对象。
     *
     * @param indices 各维度的索引描述，例如 {@code NDIndex.all(), NDIndex.at(3)}
     */
    public NDIndex(Object... indices) {
        this.indices = indices;
    }

    /**
     * 工厂方法，构造多维索引对象。
     * <p>
     * 用法示例：
     * <pre>{@code
     *   NDIndex idx = NDIndex.of(NDIndex.all(), NDIndex.at(2));
     * }</pre>
     * </p>
     *
     * @param indices 各维度的索引描述
     * @return 新的 NDIndex 实例
     */
    public static NDIndex of(Object... indices) {
        return new NDIndex(indices);
    }

    /**
     * 获取内部的索引描述数组。
     *
     * @return 索引描述数组
     */
    public Object[] getIndices() { return indices; }

    /**
     * 返回"全选"索引标记，对应 Python/NumPy 中的 {@code :}。
     * <p>
     * 表示选取该维度的所有元素。
     * </p>
     *
     * @return 全选索引标记（字符串 ":"）
     */
    public static Object all() { return ":"; }

    /**
     * 返回指定位置的索引，对应 Python/NumPy 中的 {@code i}。
     *
     * @param i 要选取的位置索引（从 0 开始）
     * @return 整数索引值
     */
    public static Object at(int i) { return i; }

    /**
     * 返回切片范围索引（步长为 1），对应 Python/NumPy 中的 {@code start:end}。
     *
     * @param start 起始位置（包含）
     * @param end   结束位置（不包含）
     * @return 包含 [start, end] 的整数数组
     */
    public static Object range(int start, int end) { return new int[]{start, end}; }

    /**
     * 返回带步长的切片范围索引，对应 Python/NumPy 中的 {@code start:end:step}。
     *
     * @param start 起始位置（包含）
     * @param end   结束位置（不包含）
     * @param step  步长
     * @return 包含 [start, end, step] 的整数数组
     */
    public static Object range(int start, int end, int step) { return new int[]{start, end, step}; }
}
