package com.jdatakit.stats.distribution;

/**
 * 概率分布统一接口。
 * <p>
 * 为所有概率分布提供统一的契约，支持以下核心操作：
 * <ul>
 *   <li><b>概率密度/质量函数</b>（PDF/PMF）：{@link #pdf(double)}</li>
 *   <li><b>累积分布函数</b>（CDF）：{@link #cdf(double)}</li>
 *   <li><b>分位数函数</b>（逆CDF）：{@link #quantile(double)}</li>
 *   <li><b>随机采样</b>：{@link #sample()}</li>
 *   <li><b>理论矩</b>：{@link #mean()}、{@link #variance()}</li>
 * </ul>
 * </p>
 *
 * <p>
 * 设计策略模式：不同的分布（正态、均匀、二项等）各自实现此接口，
 * 上层代码通过接口多态使用不同分布。
 * </p>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public interface Distribution {

    /**
     * 计算概率密度函数（连续分布）或概率质量函数（离散分布）在 x 处的值。
     * <p>
     * 对于连续分布，返回概率密度值（注意：可以大于1，但积分结果为1）。
     * 对于离散分布，返回 x 处的概率质量。
     * </p>
     *
     * @param x 自变量
     * @return 概率密度或概率质量值
     */
    double pdf(double x);

    /**
     * 计算累积分布函数在 x 处的值。
     * <p>
     * CDF(x) = P(X <= x)，即随机变量 X 小于等于 x 的概率。
     * 返回值范围为 [0, 1]。
     * </p>
     *
     * @param x 自变量
     * @return 累积概率值，范围 [0, 1]
     */
    double cdf(double x);

    /**
     * 计算分位数函数（CDF 的逆函数）。
     * <p>
     * 给定概率值 p，返回满足 CDF(x) = p 的 x 值。
     * 参数 p 的范围为 (0, 1)。
     * </p>
     *
     * @param p 概率值，范围 (0, 1)
     * @return 对应的分位数
     * @throws IllegalArgumentException 如果 p 超出 (0, 1) 范围
     */
    double quantile(double p);

    /**
     * 从该分布中随机抽取一个样本。
     * <p>
     * 使用内部的伪随机数生成器产生符合该分布的随机数。
     * </p>
     *
     * @return 随机样本
     */
    double sample();

    /**
     * 获取该分布的理论均值（期望）。
     *
     * @return 分布的均值
     */
    double mean();

    /**
     * 获取该分布的理论方差。
     *
     * @return 分布的方差
     */
    double variance();

    /**
     * 获取该分布的理论标准差。
     * <p>
     * 默认实现为方差的平方根。
     * </p>
     *
     * @return 分布的标准差
     */
    default double standardDeviation() {
        return Math.sqrt(variance());
    }

    /**
     * 判断该分布是否为离散分布。
     * <p>
     * 默认返回 {@code false}（连续分布）。离散分布的实现应覆盖此方法。
     * </p>
     *
     * @return 如果是离散分布返回 {@code true}
     */
    default boolean isDiscrete() {
        return false;
    }

    /**
     * 从该分布中抽取指定数量的样本。
     * <p>
     * 默认实现循环调用 {@link #sample()}。
     * </p>
     *
     * @param n 样本数量
     * @return 样本数组
     * @throws IllegalArgumentException 如果 n 为负数
     */
    default double[] sample(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("样本数量不能为负数: " + n);
        }
        double[] samples = new double[n];
        for (int i = 0; i < n; i++) {
            samples[i] = sample();
        }
        return samples;
    }
}
