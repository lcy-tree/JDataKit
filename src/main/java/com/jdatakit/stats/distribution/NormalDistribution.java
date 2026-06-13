package com.jdatakit.stats.distribution;

import java.util.Random;

/**
 * 正态（高斯）分布实现。
 * <p>
 * 正态分布是最重要的连续概率分布，其概率密度函数为：
 * <pre>
 *   f(x) = (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((x - mu) / sigma)^2)
 * </pre>
 * 其中 mu 为均值，sigma 为标准差。
 * </p>
 *
 * <p>
 * 实现细节：
 * <ul>
 *   <li><b>随机采样</b>：使用 Box-Muller 变换生成标准正态随机数</li>
 *   <li><b>CDF 计算</b>：使用误差函数（erf）的有理逼近近似计算</li>
 *   <li><b>分位数</b>：使用 Peter Acklam 的近似算法</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   NormalDistribution dist = new NormalDistribution(0.0, 1.0); // 标准正态分布
 *   double density = dist.pdf(0.0);   // ~0.3989
 *   double prob = dist.cdf(1.96);     // ~0.975
 *   double sample = dist.sample();    // 随机样本
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class NormalDistribution implements Distribution {

    /** 分布均值 mu */
    private final double mu;

    /** 分布标准差 sigma */
    private final double sigma;

    /** 方差（缓存值） */
    private final double variance;

    /** 随机数生成器 */
    private final Random random;

    /** Box-Muller 缓存：是否有一个预生成的样本待使用 */
    private boolean hasSpareSample;

    /** Box-Muller 缓存：预生成的备用样本 */
    private double spareSample;

    /**
     * 构造标准正态分布 N(0, 1)。
     */
    public NormalDistribution() {
        this(0.0, 1.0);
    }

    /**
     * 构造指定参数的正态分布。
     *
     * @param mu    均值
     * @param sigma 标准差（必须为正数）
     * @throws IllegalArgumentException 如果 sigma <= 0
     */
    public NormalDistribution(double mu, double sigma) {
        this(mu, sigma, new Random());
    }

    /**
     * 构造指定参数的正态分布，使用自定义随机数生成器。
     *
     * @param mu     均值
     * @param sigma  标准差（必须为正数）
     * @param random 自定义随机数生成器
     * @throws IllegalArgumentException 如果 sigma <= 0
     */
    public NormalDistribution(double mu, double sigma, Random random) {
        if (sigma <= 0) {
            throw new IllegalArgumentException("标准差必须为正数，收到: " + sigma);
        }
        if (random == null) {
            throw new IllegalArgumentException("随机数生成器不能为null");
        }
        this.mu = mu;
        this.sigma = sigma;
        this.variance = sigma * sigma;
        this.random = random;
        this.hasSpareSample = false;
    }

    /**
     * 计算概率密度函数值。
     *
     * @param x 自变量
     * @return 概率密度值
     */
    @Override
    public double pdf(double x) {
        double z = (x - mu) / sigma;
        return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2.0 * Math.PI));
    }

    /**
     * 计算累积分布函数值。
     * <p>
     * 使用误差函数 erf 的高精度有理逼近实现。
     * </p>
     *
     * @param x 自变量
     * @return 累积概率值，范围 (0, 1)
     */
    @Override
    public double cdf(double x) {
        return 0.5 * (1.0 + erf((x - mu) / (sigma * Math.sqrt(2.0))));
    }

    /**
     * 计算分位数（CDF 的逆函数）。
     * <p>
     * 使用 Peter Acklam 的高精度近似算法计算标准正态分布的分位数，
     * 然后通过线性变换转换为 N(mu, sigma^2)。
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
        return mu + sigma * normalQuantile(p);
    }

    /**
     * 使用 Box-Muller 变换生成正态分布随机样本。
     * <p>
     * Box-Muller 方法每调用一次产生两个独立的标准正态随机数，
     * 其中一个被缓存以供下次使用，从而提高效率。
     * </p>
     *
     * @return 随机样本
     */
    @Override
    public double sample() {
        if (hasSpareSample) {
            hasSpareSample = false;
            return mu + sigma * spareSample;
        }

        // Box-Muller 变换
        double u1, u2;
        do {
            u1 = random.nextDouble();
        } while (u1 == 0.0); // 避免 log(0)
        u2 = random.nextDouble();

        double r = Math.sqrt(-2.0 * Math.log(u1));
        double theta = 2.0 * Math.PI * u2;

        // 缓存一个样本
        spareSample = r * Math.sin(theta);
        hasSpareSample = true;

        return mu + sigma * r * Math.cos(theta);
    }

    /**
     * 获取分布均值。
     *
     * @return 均值 mu
     */
    @Override
    public double mean() {
        return mu;
    }

    /**
     * 获取分布方差。
     *
     * @return 方差 sigma^2
     */
    @Override
    public double variance() {
        return variance;
    }

    /**
     * 获取均值参数。
     *
     * @return mu
     */
    public double getMu() {
        return mu;
    }

    /**
     * 获取标准差参数。
     *
     * @return sigma
     */
    public double getSigma() {
        return sigma;
    }

    /**
     * 返回分布的可读描述。
     *
     * @return 格式如 "Normal(mu=0.0, sigma=1.0)"
     */
    @Override
    public String toString() {
        return String.format("Normal(mu=%.4f, sigma=%.4f)", mu, sigma);
    }

    // ========== 内部数学工具方法 ==========

    /**
     * 误差函数 erf 的有理逼近实现。
     * <p>
     * 使用 Abramowitz 和 Stegun 的近似公式，最大误差约 1.5 * 10^-7。
     * </p>
     *
     * @param x 自变量
     * @return erf(x) 的近似值
     */
    private static double erf(double x) {
        // erf 是奇函数，利用对称性
        double sign = Math.signum(x);
        double absX = Math.abs(x);

        // 常数
        double a1 = 0.254829592;
        double a2 = -0.284496736;
        double a3 = 1.421413741;
        double a4 = -1.453152027;
        double a5 = 1.061405429;
        double p = 0.3275911;

        double t = 1.0 / (1.0 + p * absX);
        double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-absX * absX);

        return sign * y;
    }

    /**
     * 标准正态分布分位数近似计算（Peter Acklam 算法）。
     * <p>
     * 给定概率 p (0,1)，返回标准正态分布 N(0,1) 的分位数。
     * 相对误差约 1.15 * 10^-9。
     * </p>
     *
     * @param p 概率值，范围 (0, 1)
     * @return 标准正态分位数
     */
    private static double normalQuantile(double p) {
        // 系数
        double a1 = -3.969683028665376e+01;
        double a2 = 2.209460984245205e+02;
        double a3 = -2.759285104469687e+02;
        double a4 = 1.383577518672690e+02;
        double a5 = -3.066479806614716e+01;
        double a6 = 2.506628277459239e+00;

        double b1 = -5.447609879822406e+01;
        double b2 = 1.615858368580409e+02;
        double b3 = -1.556989798598866e+02;
        double b4 = 6.680131188771972e+01;
        double b5 = -1.328068155288572e+01;

        double c1 = -7.784894002430293e-03;
        double c2 = -3.223964580411365e-01;
        double c3 = -2.400758277161838e+00;
        double c4 = -2.549732539343734e+00;
        double c5 = 4.374664141464968e+00;
        double c6 = 2.938163982698783e+00;

        double d1 = 7.784695709041462e-03;
        double d2 = 3.224671290700398e-01;
        double d3 = 2.445134137142996e+00;
        double d4 = 3.754408661907416e+00;

        double pLow = 0.02425;
        double pHigh = 1.0 - pLow;
        double q, r;

        if (p < pLow) {
            // 下尾区域
            q = Math.sqrt(-2.0 * Math.log(p));
            return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        } else if (p <= pHigh) {
            // 中间区域
            q = p - 0.5;
            r = q * q;
            return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
                   (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
        } else {
            // 上尾区域
            q = Math.sqrt(-2.0 * Math.log(1.0 - p));
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        }
    }
}
