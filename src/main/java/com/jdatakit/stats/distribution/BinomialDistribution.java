package com.jdatakit.stats.distribution;

import java.util.Random;

/**
 * 二项分布实现。
 * <p>
 * 二项分布 B(n, p) 描述了 n 次独立伯努利试验中成功次数的概率分布，
 * 每次试验的成功概率为 p。其概率质量函数为：
 * <pre>
 *   P(X = k) = C(n, k) * p^k * (1-p)^(n-k),  k = 0, 1, ..., n
 * </pre>
 * </p>
 *
 * <p>
 * 实现细节：
 * <ul>
 *   <li><b>PMF 计算</b>：使用对数空间计算避免阶乘溢出</li>
 *   <li><b>CDF 计算</b>：利用正则化不完全 Beta 函数的递推关系</li>
 *   <li><b>随机采样</b>：使用逆变换法（基于 CDF 反查）</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   BinomialDistribution dist = new BinomialDistribution(10, 0.5);
 *   double prob = dist.pdf(5);        // P(X=5) ~ 0.246
 *   double cumProb = dist.cdf(3);     // P(X<=3) ~ 0.172
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class BinomialDistribution implements Distribution {

    /** 试验次数 */
    private final int n;

    /** 单次成功概率 */
    private final double p;

    /** 失败概率 q = 1 - p */
    private final double q;

    /** 随机数生成器 */
    private final Random random;

    /**
     * 构造二项分布。
     *
     * @param n 试验次数（正整数）
     * @param p 单次成功概率，范围 (0, 1)
     * @throws IllegalArgumentException 如果 n <= 0 或 p 超出 (0, 1) 范围
     */
    public BinomialDistribution(int n, double p) {
        this(n, p, new Random());
    }

    /**
     * 构造二项分布，使用自定义随机数生成器。
     *
     * @param n      试验次数
     * @param p      单次成功概率
     * @param random 自定义随机数生成器
     * @throws IllegalArgumentException 如果参数不合法
     */
    public BinomialDistribution(int n, double p, Random random) {
        if (n <= 0) {
            throw new IllegalArgumentException("试验次数必须为正整数，收到: " + n);
        }
        if (p <= 0.0 || p >= 1.0) {
            throw new IllegalArgumentException("概率必须在(0,1)范围内，收到: " + p);
        }
        if (random == null) {
            throw new IllegalArgumentException("随机数生成器不能为null");
        }
        this.n = n;
        this.p = p;
        this.q = 1.0 - p;
        this.random = random;
    }

    /**
     * 计算概率质量函数（PMF）在 k 处的值。
     * <p>
     * 使用对数空间计算组合数以避免大数阶乘溢出。
     * </p>
     *
     * @param k 成功次数（非整数将被截断为整数）
     * @return 概率质量值
     */
    @Override
    public double pdf(double k) {
        int ki = (int) Math.floor(k);
        if (ki < 0 || ki > n) {
            return 0.0;
        }
        return Math.exp(logPmf(ki));
    }

    /**
     * 计算累积分布函数（CDF）在 k 处的值。
     * <p>
     * 使用正则化不完全 Beta 函数的递推关系计算。
     * </p>
     *
     * @param k 自变量（非整数将被截断）
     * @return 累积概率值 P(X <= k)
     */
    @Override
    public double cdf(double k) {
        int ki = (int) Math.floor(k);
        if (ki < 0) {
            return 0.0;
        }
        if (ki >= n) {
            return 1.0;
        }
        // 使用正则化不完全 Beta 函数: P(X<=k) = I(1-p, n-k, k+1)
        return 1.0 - regularizedIncompleteBeta(p, ki + 1, n - ki);
    }

    /**
     * 计算分位数函数（CDF 的逆函数）。
     * <p>
     * 使用逆变换搜索法：从最小值开始递增，直到 CDF(k) >= p。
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
        // 线性搜索（对于大的 n 值效率较低，但足够精确）
        double cumProb = 0.0;
        for (int k = 0; k <= n; k++) {
            cumProb += Math.exp(logPmf(k));
            if (cumProb >= p) {
                return k;
            }
        }
        return n;
    }

    /**
     * 生成二项分布随机样本。
     * <p>
     * 使用逆变换法：生成均匀随机数 u，然后找到满足 CDF(k) >= u 的最小 k。
     * 对于大 n，此方法效率可接受。
     * </p>
     *
     * @return 随机样本（整数值，以 double 返回）
     */
    @Override
    public double sample() {
        double u = random.nextDouble();
        double cumProb = 0.0;
        for (int k = 0; k <= n; k++) {
            cumProb += Math.exp(logPmf(k));
            if (cumProb >= u) {
                return k;
            }
        }
        return n;
    }

    /**
     * 判断该分布是否为离散分布。
     *
     * @return {@code true}，二项分布是离散分布
     */
    @Override
    public boolean isDiscrete() {
        return true;
    }

    /**
     * 获取分布均值。
     * <p>
     * 二项分布的均值 = n * p
     * </p>
     *
     * @return 均值
     */
    @Override
    public double mean() {
        return n * p;
    }

    /**
     * 获取分布方差。
     * <p>
     * 二项分布的方差 = n * p * (1 - p)
     * </p>
     *
     * @return 方差
     */
    @Override
    public double variance() {
        return n * p * q;
    }

    /**
     * 获取试验次数。
     *
     * @return n
     */
    public int getN() {
        return n;
    }

    /**
     * 获取成功概率。
     *
     * @return p
     */
    public double getP() {
        return p;
    }

    /**
     * 返回分布的可读描述。
     *
     * @return 格式如 "Binomial(n=10, p=0.5000)"
     */
    @Override
    public String toString() {
        return String.format("Binomial(n=%d, p=%.4f)", n, p);
    }

    // ========== 内部数学工具方法 ==========

    /**
     * 计算 PMF 的对数值。
     * <p>
     * log P(X=k) = log(C(n,k)) + k*log(p) + (n-k)*log(1-p)
     * </p>
     *
     * @param k 成功次数
     * @return log(PMF(k))
     */
    private double logPmf(int k) {
        return logBinomialCoeff(n, k) + k * Math.log(p) + (n - k) * Math.log(q);
    }

    /**
     * 计算对数组合数 log(C(n, k))。
     * <p>
     * 使用对数 Gamma 函数避免大数溢出。
     * </p>
     *
     * @param n 总数
     * @param k 选择数
     * @return log(C(n, k))
     */
    private static double logBinomialCoeff(int n, int k) {
        if (k == 0 || k == n) {
            return 0.0;
        }
        if (k == 1 || k == n - 1) {
            return Math.log(n);
        }
        return logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1);
    }

    /**
     * 对数 Gamma 函数的近似计算（Stirling 近似 + Lanczos 逼近）。
     *
     * @param x 自变量（正数）
     * @return log(Gamma(x))
     */
    private static double logGamma(double x) {
        // Lanczos 系数
        double[] g = {7.0, 0.99999999999980993, 676.5203681218851,
            -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905,
            -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7};

        if (x < 0.5) {
            // 利用反射公式: Gamma(z)*Gamma(1-z) = pi/sin(pi*z)
            return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1.0 - x);
        }

        x -= 1.0;
        double a = g[0];
        double t = x + g.length - 1.5;
        for (int i = 1; i < g.length; i++) {
            a += g[i] / (x + i);
        }

        return 0.5 * Math.log(2.0 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
    }

    /**
     * 正则化不完全 Beta 函数 I_x(a, b) 的近似计算。
     * <p>
     * 使用连分数展开法（Lentz 算法）。
     * </p>
     *
     * @param x 自变量，范围 [0, 1]
     * @param a 参数 a
     * @param b 参数 b
     * @return I_x(a, b) 的近似值
     */
    private static double regularizedIncompleteBeta(double x, double a, double b) {
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;

        // 计算 log(Beta(a, b))
        double logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);

        // 前因子
        double front = Math.exp(Math.log(x) * a + Math.log(1.0 - x) * b - logBeta) / a;

        // 连分数展开（Lentz 方法）
        double f = 1.0;
        double c = 1.0;
        double d = 1.0 - (a + b) * x / (a + 1.0);
        if (Math.abs(d) < 1e-30) d = 1e-30;
        d = 1.0 / d;
        f = d;

        int maxIter = 200;
        for (int m = 1; m <= maxIter; m++) {
            // 偶数步
            double numerator = (double) m * (b - m) * x /
                ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
            d = 1.0 + numerator * d;
            if (Math.abs(d) < 1e-30) d = 1e-30;
            d = 1.0 / d;
            c = 1.0 + numerator / c;
            if (Math.abs(c) < 1e-30) c = 1e-30;
            f *= d * c;

            // 奇数步
            double denominator = -(a + m) * (a + b + m) * x /
                ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
            d = 1.0 + denominator * d;
            if (Math.abs(d) < 1e-30) d = 1e-30;
            d = 1.0 / d;
            c = 1.0 + denominator / c;
            if (Math.abs(c) < 1e-30) c = 1e-30;
            double delta = d * c;
            f *= delta;

            if (Math.abs(delta - 1.0) < 1e-8) break;
        }
        return front * (f - 1.0);
    }
}
