package com.jdatakit.stats.distribution;

import java.util.Random;

/**
 * 指数分布实现。
 * <p>
 * 指数分布 Exp(lambda) 常用于描述独立随机事件之间的时间间隔，
 * 其概率密度函数为：
 * <pre>
 *   f(x) = lambda * e^(-lambda * x),  当 x >= 0
 *   f(x) = 0,                          当 x < 0
 * </pre>
 * 其中 lambda > 0 为速率参数。
 * </p>
 *
 * <p>
 * 累积分布函数：
 * <pre>
 *   F(x) = 1 - e^(-lambda * x),  当 x >= 0
 *   F(x) = 0,                     当 x < 0
 * </pre>
 * </p>
 *
 * <p>
 * 实现细节：
 * <ul>
 *   <li><b>随机采样</b>：使用逆变换法，即 X = -ln(U) / lambda</li>
 *   <li><b>分位数</b>：解析解 quantile(p) = -ln(1-p) / lambda</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   ExponentialDistribution dist = new ExponentialDistribution(2.0);
 *   double density = dist.pdf(0.5);    // 2*e^(-1) ~ 0.7358
 *   double prob = dist.cdf(1.0);       // 1 - e^(-2) ~ 0.8647
 *   double sample = dist.sample();     // 随机间隔时间
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class ExponentialDistribution implements Distribution {

    /** 速率参数 lambda */
    private final double lambda;

    /** lambda 的倒数（缓存值，用于均值和方差计算） */
    private final double oneOverLambda;

    /** 随机数生成器 */
    private final Random random;

    /**
     * 构造标准指数分布 Exp(1)。
     */
    public ExponentialDistribution() {
        this(1.0);
    }

    /**
     * 构造指定速率参数的指数分布。
     *
     * @param lambda 速率参数（必须为正数）
     * @throws IllegalArgumentException 如果 lambda <= 0
     */
    public ExponentialDistribution(double lambda) {
        this(lambda, new Random());
    }

    /**
     * 构造指定速率参数的指数分布，使用自定义随机数生成器。
     *
     * @param lambda 速率参数
     * @param random 自定义随机数生成器
     * @throws IllegalArgumentException 如果参数不合法
     */
    public ExponentialDistribution(double lambda, Random random) {
        if (lambda <= 0) {
            throw new IllegalArgumentException("速率参数必须为正数，收到: " + lambda);
        }
        if (random == null) {
            throw new IllegalArgumentException("随机数生成器不能为null");
        }
        this.lambda = lambda;
        this.oneOverLambda = 1.0 / lambda;
        this.random = random;
    }

    /**
     * 计算概率密度函数值。
     *
     * @param x 自变量
     * @return 概率密度值（x < 0 时返回 0）
     */
    @Override
    public double pdf(double x) {
        if (x < 0) {
            return 0.0;
        }
        return lambda * Math.exp(-lambda * x);
    }

    /**
     * 计算累积分布函数值。
     *
     * @param x 自变量
     * @return 累积概率值，范围 [0, 1)
     */
    @Override
    public double cdf(double x) {
        if (x < 0) {
            return 0.0;
        }
        return 1.0 - Math.exp(-lambda * x);
    }

    /**
     * 计算分位数函数（CDF 的逆函数）。
     * <p>
     * 解析解: quantile(p) = -ln(1 - p) / lambda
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
        return -Math.log(1.0 - p) * oneOverLambda;
    }

    /**
     * 生成指数分布随机样本。
     * <p>
     * 使用逆变换法: X = -ln(U) / lambda
     * 其中 U 为 [0,1) 上的均匀随机数。
     * </p>
     *
     * @return 非负随机样本
     */
    @Override
    public double sample() {
        double u;
        do {
            u = random.nextDouble();
        } while (u == 0.0); // 避免 log(0)
        return -Math.log(u) * oneOverLambda;
    }

    /**
     * 获取分布均值。
     * <p>
     * 指数分布的均值 = 1 / lambda
     * </p>
     *
     * @return 均值
     */
    @Override
    public double mean() {
        return oneOverLambda;
    }

    /**
     * 获取分布方差。
     * <p>
     * 指数分布的方差 = 1 / lambda^2
     * </p>
     *
     * @return 方差
     */
    @Override
    public double variance() {
        return oneOverLambda * oneOverLambda;
    }

    /**
     * 获取速率参数。
     *
     * @return lambda
     */
    public double getLambda() {
        return lambda;
    }

    /**
     * 返回分布的可读描述。
     *
     * @return 格式如 "Exponential(lambda=2.0000)"
     */
    @Override
    public String toString() {
        return String.format("Exponential(lambda=%.4f)", lambda);
    }
}
