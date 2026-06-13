package com.jdatakit.stats.distribution;

import java.util.Random;

/**
 * 均匀分布实现。
 * <p>
 * 连续均匀分布 U(a, b) 的概率密度函数为：
 * <pre>
 *   f(x) = 1/(b-a),  当 a <= x <= b
 *   f(x) = 0,         其他
 * </pre>
 * </p>
 *
 * <p>
 * 累积分布函数：
 * <pre>
 *   F(x) = 0,                当 x < a
 *   F(x) = (x-a)/(b-a),     当 a <= x <= b
 *   F(x) = 1,                当 x > b
 * </pre>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   UniformDistribution dist = new UniformDistribution(0.0, 1.0);
 *   double density = dist.pdf(0.5);   // 1.0
 *   double prob = dist.cdf(0.75);     // 0.75
 *   double sample = dist.sample();    // [0, 1) 之间的随机数
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class UniformDistribution implements Distribution {

    /** 区间下界 */
    private final double a;

    /** 区间上界 */
    private final double b;

    /** 区间宽度（缓存值） */
    private final double width;

    /** 随机数生成器 */
    private final Random random;

    /**
     * 构造标准均匀分布 U(0, 1)。
     */
    public UniformDistribution() {
        this(0.0, 1.0);
    }

    /**
     * 构造指定区间的均匀分布。
     *
     * @param a 区间下界
     * @param b 区间上界（必须大于 a）
     * @throws IllegalArgumentException 如果 a >= b
     */
    public UniformDistribution(double a, double b) {
        this(a, b, new Random());
    }

    /**
     * 构造指定区间的均匀分布，使用自定义随机数生成器。
     *
     * @param a      区间下界
     * @param b      区间上界
     * @param random 自定义随机数生成器
     * @throws IllegalArgumentException 如果 a >= b 或 random 为 null
     */
    public UniformDistribution(double a, double b, Random random) {
        if (a >= b) {
            throw new IllegalArgumentException(
                "下界(" + a + ")必须小于上界(" + b + ")");
        }
        if (random == null) {
            throw new IllegalArgumentException("随机数生成器不能为null");
        }
        this.a = a;
        this.b = b;
        this.width = b - a;
        this.random = random;
    }

    /**
     * 计算概率密度函数值。
     *
     * @param x 自变量
     * @return 概率密度值（在 [a, b] 范围内为 1/(b-a)，否则为 0）
     */
    @Override
    public double pdf(double x) {
        if (x >= a && x <= b) {
            return 1.0 / width;
        }
        return 0.0;
    }

    /**
     * 计算累积分布函数值。
     *
     * @param x 自变量
     * @return 累积概率值，范围 [0, 1]
     */
    @Override
    public double cdf(double x) {
        if (x < a) {
            return 0.0;
        }
        if (x > b) {
            return 1.0;
        }
        return (x - a) / width;
    }

    /**
     * 计算分位数（CDF 的逆函数）。
     * <p>
     * 公式: quantile(p) = a + p * (b - a)
     * </p>
     *
     * @param p 概率值，范围 (0, 1)
     * @return 对应的分位数
     * @throws IllegalArgumentException 如果 p 超出 (0, 1) 范围
     */
    @Override
    public double quantile(double p) {
        if (p <= 0.0 || p >= 1.0) {
            throw new IllegalArgumentException("概率值必须在(0,1)范围内，收到: " + p);
        }
        return a + p * width;
    }

    /**
     * 生成均匀分布随机样本。
     *
     * @return [a, b) 范围内的随机数
     */
    @Override
    public double sample() {
        return a + random.nextDouble() * width;
    }

    /**
     * 获取分布均值。
     * <p>
     * 均匀分布的均值 = (a + b) / 2
     * </p>
     *
     * @return 均值
     */
    @Override
    public double mean() {
        return (a + b) / 2.0;
    }

    /**
     * 获取分布方差。
     * <p>
     * 均匀分布的方差 = (b - a)^2 / 12
     * </p>
     *
     * @return 方差
     */
    @Override
    public double variance() {
        return width * width / 12.0;
    }

    /**
     * 获取区间下界。
     *
     * @return 下界 a
     */
    public double getA() {
        return a;
    }

    /**
     * 获取区间上界。
     *
     * @return 上界 b
     */
    public double getB() {
        return b;
    }

    /**
     * 返回分布的可读描述。
     *
     * @return 格式如 "Uniform(a=0.0, b=1.0)"
     */
    @Override
    public String toString() {
        return String.format("Uniform(a=%.4f, b=%.4f)", a, b);
    }
}
