/**
 * 文件名：Pair.java
 * 项目名：JDataKit
 * 描述：泛型不可变二元组（Pair），用于封装两个相关联的值。
 *       支持工厂方法构造、投影映射、相等比较和哈希。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.util.Objects;
import java.util.function.Function;

/**
 * 泛型不可变二元组 {@code Pair<A, B>}。
 * <p>
 * 存储两个不同类型的值，常用作方法的多返回值或 Map 的键。
 * 对象一旦创建后不可修改，两个成员字段均为 final。
 *
 * @param <A> 第一个元素的类型
 * @param <B> 第二个元素的类型
 *
 * <p>使用示例：
 * <pre>{@code
 * Pair<String, Integer> p = Pair.of("age", 25);
 * String key = p.getFirst();     // "age"
 * int val = p.getSecond();       // 25
 *
 * Pair<String, String> mapped = p.mapSecond(v -> String.valueOf(v * 2));
 * // Pair("age", "50")
 * }</pre>
 */
public final class Pair<A, B> {

    /** 第一个元素 */
    private final A first;

    /** 第二个元素 */
    private final B second;

    /**
     * 构造二元组。
     *
     * @param first  第一个元素
     * @param second 第二个元素
     */
    public Pair(A first, B second) {
        this.first = first;
        this.second = second;
    }

    /**
     * 工厂方法，创建二元组实例。
     * <p>
     * 利用类型推断，比直接调用构造器更简洁。
     *
     * @param <A>   第一个元素的类型
     * @param <B>   第二个元素的类型
     * @param first 第一个元素
     * @param second 第二个元素
     * @return 新建的 Pair 实例
     */
    public static <A, B> Pair<A, B> of(A first, B second) {
        return new Pair<>(first, second);
    }

    /**
     * 获取第一个元素。
     *
     * @return 第一个元素
     */
    public A getFirst() {
        return first;
    }

    /**
     * 获取第二个元素。
     *
     * @return 第二个元素
     */
    public B getSecond() {
        return second;
    }

    /**
     * 将第一个元素映射为新类型，返回新的二元组。
     *
     * @param <C>   映射后的类型
     * @param mapper 第一个元素的映射函数
     * @return 新的 Pair，第一个元素已映射，第二个保持不变
     */
    public <C> Pair<C, B> mapFirst(Function<? super A, ? extends C> mapper) {
        return new Pair<>(mapper.apply(first), second);
    }

    /**
     * 将第二个元素映射为新类型，返回新的二元组。
     *
     * @param <C>   映射后的类型
     * @param mapper 第二个元素的映射函数
     * @return 新的 Pair，第二个元素已映射，第一个保持不变
     */
    public <C> Pair<A, C> mapSecond(Function<? super B, ? extends C> mapper) {
        return new Pair<>(first, mapper.apply(second));
    }

    /**
     * 交换两个元素的位置，返回新的二元组。
     *
     * @return 交换后的 Pair
     */
    public Pair<B, A> swap() {
        return new Pair<>(second, first);
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Pair)) return false;
        Pair<?, ?> pair = (Pair<?, ?>) o;
        return Objects.equals(first, pair.first) &&
               Objects.equals(second, pair.second);
    }

    @Override
    public int hashCode() {
        return Objects.hash(first, second);
    }

    @Override
    public String toString() {
        return "Pair(" + first + ", " + second + ")";
    }
}
