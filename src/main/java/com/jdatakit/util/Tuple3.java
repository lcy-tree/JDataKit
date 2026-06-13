/**
 * 文件名：Tuple3.java
 * 项目名：JDataKit
 * 描述：泛型不可变三元组（Tuple3），用于封装三个相关联的值。
 *       常用于三维坐标、三字段组合键等场景。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.util.Objects;
import java.util.function.Function;

/**
 * 泛型不可变三元组 {@code Tuple3<A, B, C>}。
 * <p>
 * 存储三个不同类型的值，对象创建后不可修改。
 *
 * @param <A> 第一个元素的类型
 * @param <B> 第二个元素的类型
 * @param <C> 第三个元素的类型
 *
 * <p>使用示例：
 * <pre>{@code
 * Tuple3<Double, Double, Double> coord = Tuple3.of(1.0, 2.0, 3.0);
 * double x = coord.getFirst();   // 1.0
 * double y = coord.getSecond();  // 2.0
 * double z = coord.getThird();   // 3.0
 * }</pre>
 */
public final class Tuple3<A, B, C> {

    /** 第一个元素 */
    private final A first;
    /** 第二个元素 */
    private final B second;
    /** 第三个元素 */
    private final C third;

    /**
     * 构造三元组。
     *
     * @param first  第一个元素
     * @param second 第二个元素
     * @param third  第三个元素
     */
    public Tuple3(A first, B second, C third) {
        this.first  = first;
        this.second = second;
        this.third  = third;
    }

    /**
     * 工厂方法，创建三元组实例。
     *
     * @param <A>   第一个元素的类型
     * @param <B>   第二个元素的类型
     * @param <C>   第三个元素的类型
     * @param first 第一个元素
     * @param second 第二个元素
     * @param third 第三个元素
     * @return 新建的 Tuple3 实例
     */
    public static <A, B, C> Tuple3<A, B, C> of(A first, B second, C third) {
        return new Tuple3<>(first, second, third);
    }

    /** 获取第一个元素 */
    public A getFirst() { return first; }

    /** 获取第二个元素 */
    public B getSecond() { return second; }

    /** 获取第三个元素 */
    public C getThird() { return third; }

    /**
     * 将第一个元素映射为新类型。
     *
     * @param <D>    映射后的类型
     * @param mapper 映射函数
     * @return 新的 Tuple3，第一个元素已映射
     */
    public <D> Tuple3<D, B, C> mapFirst(Function<? super A, ? extends D> mapper) {
        return new Tuple3<>(mapper.apply(first), second, third);
    }

    /**
     * 将第二个元素映射为新类型。
     *
     * @param <D>    映射后的类型
     * @param mapper 映射函数
     * @return 新的 Tuple3，第二个元素已映射
     */
    public <D> Tuple3<A, D, C> mapSecond(Function<? super B, ? extends D> mapper) {
        return new Tuple3<>(first, mapper.apply(second), third);
    }

    /**
     * 将第三个元素映射为新类型。
     *
     * @param <D>    映射后的类型
     * @param mapper 映射函数
     * @return 新的 Tuple3，第三个元素已映射
     */
    public <D> Tuple3<A, B, D> mapThird(Function<? super C, ? extends D> mapper) {
        return new Tuple3<>(first, second, mapper.apply(third));
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Tuple3)) return false;
        Tuple3<?, ?, ?> t = (Tuple3<?, ?, ?>) o;
        return Objects.equals(first, t.first) &&
               Objects.equals(second, t.second) &&
               Objects.equals(third, t.third);
    }

    @Override
    public int hashCode() {
        return Objects.hash(first, second, third);
    }

    @Override
    public String toString() {
        return "Tuple3(" + first + ", " + second + ", " + third + ")";
    }
}
