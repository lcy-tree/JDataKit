package com.jdatakit.stats.distribution;

import java.util.Random;

/**
 * 泊松分布实现。
 * <p>
 * 泊松分布 Poisson(lambda) 描述了单位时间（或单位空间）内随机事件发生的次数，
 * 其概率质量函数为：
 * <pre>
 *   P(X = k) = (lambda^k * e^(-lambda)) / k!,  k = 0, 1, 2, ...
 * </pre>
 * 其中 lambda > 0 为事件发生的平均速率。
 * </p>
 *
 * <p>
 * 实现细节：
 * <ul>
 *   <li><b>PMF 计算</b>：使用对数空间避免阶乘溢出</li>
 *   <li><b>CDF 计算</b>：利用正则化不完全 Gamma 函数</li>
 *   <li><b>随机采样</b>：对于小 lambda 使用逆变换法，对于大 lambda 使用 Knuth 算法</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   PoissonDistribution dist = new PoissonDistribution(3.0);
 *   double prob = dist.pdf(5);        // P(X=5) ~ 0.1008
 *   double cumProb = dist.cdf(2);     // P(X<=2) ~ 0.4232
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class PoissonDistribution implements Distribution {

    /** 事件平均速率参数 lambda */
    private final double lambda;

    /** e^(-lambda)，缓存值 */
    private final double expNegLambda;

    /** 随机数生成器 */
    private final Random random;

    /**
     * 构造泊松分布。
     *
     * @param lambda 平均速率参数（必须为正数）
     * @throws IllegalArgumentException 如果 lambda <= 0
     */
    public PoissonDistribution(double lambda) {
        this(lambda, new Random());
    }

    /**
     * 构造泊松分布，使用自定义随机数生成器。
     *
     * @param lambda 平均速率参数
     * @param random 自定义随机数生成器
     * @throws IllegalArgumentException 如果参数不合法
     */
    public PoissonDistribution(double lambda, Random random) {
        if (lambda <= 0) {
            throw new IllegalArgumentException("lambda必须为正数，收到: " + lambda);
        }
        if (random == null) {
            throw new IllegalArgumentException("随机数生成器不能为null");
        }
        this.lambda = lambda;
        this.expNegLambda = Math.exp(-lambda);
        this.random = random;
    }

    /**
     * 计算概率质量函数（PMF）在 k 处的值。
     * <p>
     * 使用对数空间计算: log P(X=k) = k*log(lambda) - lambda - log(k!)
     * </p>
     *
     * @param k 事件次数（非整数将被截断为整数）
     * @return 概率质量值
     */
    @Override
    public double pdf(double k) {
        int ki = (int) Math.floor(k);
        if (ki < 0) {
            return 0.0;
        }
        return Math.exp(logPmf(ki));
    }

    /**
     * 计算累积分布函数（CDF）在 k 处的值。
     * <p>
     * 使用正则化不完全 Gamma 函数的上部分: P(X<=k) = GammaInc(k+1, lambda) / Gamma(k+1)
     * </p>
     *
     * @param k 自变量
     * @return 累积概率值 P(X <= k)
     */
    @Override
    public double cdf(double k) {
        int ki = (int) Math.floor(k);
        if (ki < 0) {
            return 0.0;
        }
        // 使用正则化不完全 Gamma 函数: P(X<=k) = Q(k+1, lambda) = 1 - P(k+1, lambda)
        // 等价于：上不完全 Gamma 函数
        return 1.0 - regularizedLowerIncompleteGamma(ki + 1, lambda);
    }

    /**
     * 计算分位数函数（CDF 的逆函数）。
     * <p>
     * 使用逆变换搜索法。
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
        double cumProb = 0.0;
        for (int k = 0; k <= (int) (lambda * 5 + 100); k++) {
            cumProb += Math.exp(logPmf(k));
            if (cumProb >= p) {
                return k;
            }
        }
        // 兜底：使用均值
        return lambda;
    }

    /**
     * 生成泊松分布随机样本。
     * <p>
     * 使用 Knuth 算法（逆变换法的乘积形式）：
     * <pre>
     *   1. 初始化 L = e^(-lambda), k = 0, p = 1
     *   2. 重复: k++, p *= U(0,1)，直到 p < L
     *   3. 返回 k - 1
     * </pre>
     * </p>
     *
     * @return 随机样本（非负整数值）
     */
    @Override
    public double sample() {
        // Knuth 算法
        double L = expNegLambda;
        int k = 0;
        double p = 1.0;
        do {
            k++;
            p *= random.nextDouble();
        } while (p >= L);
        return k - 1;
    }

    /**
     * 判断该分布是否为离散分布。
     *
     * @return {@code true}，泊松分布是离散分布
     */
    @Override
    public boolean isDiscrete() {
        return true;
    }

    /**
     * 获取分布均值。
     * <p>
     * 泊松分布的均值 = lambda
     * </p>
     *
     * @return 均值
     */
    @Override
    public double mean() {
        return lambda;
    }

    /**
     * 获取分布方差。
     * <p>
     * 泊松分布的方差 = lambda（均值和方差相等是泊松分布的重要性质）
     * </p>
     *
     * @return 方差
     */
    @Override
    public double variance() {
        return lambda;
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
     * @return 格式如 "Poisson(lambda=3.0000)"
     */
    @Override
    public String toString() {
        return String.format("Poisson(lambda=%.4f)", lambda);
    }

    // ========== 内部数学工具方法 ==========

    /**
     * 计算 PMF 的对数值。
     * <p>
     * log P(X=k) = k * log(lambda) - lambda - logGamma(k+1)
     * </p>
     *
     * @param k 非负整数
     * @return log(PMF(k))
     */
    private double logPmf(int k) {
        return k * Math.log(lambda) - lambda - logFactorial(k);
    }

    /**
     * 计算对数阶乘 log(k!)。
     *
     * @param k 非负整数
     * @return log(k!)
     */
    private static double logFactorial(int k) {
        if (k <= 1) return 0.0;
        // 使用 Stirling 近似（对较大的 k 效率高）
        if (k > 20) {
            return 0.5 * Math.log(2.0 * Math.PI * k) + k * Math.log(k) - k;
        }
        // 小值精确计算
        double result = 0.0;
        for (int i = 2; i <= k; i++) {
            result += Math.log(i);
        }
        return result;
    }

    /**
     * 计算正则化下不完全 Gamma 函数 P(a, x) 的近似值。
     * <p>
     * P(a, x) = gamma(a, x) / Gamma(a)
     * 使用级数展开法。
     * </p>
     *
     * @param a 参数 a（正整数）
     * @param x 参数 x
     * @return P(a, x) 的近似值
     */
    private static double regularizedLowerIncompleteGamma(int a, double x) {
        if (x == 0) return 0.0;
        if (x < 0) return 0.0;

        // 级数展开: P(a,x) = e^(-x) * x^a * sum(x^n / (a*(a+1)*...*(a+n))) / Gamma(a)
        // 对于整数 a，Gamma(a) = (a-1)!
        double sum = 1.0 / a;
        double term = 1.0 / a;
        for (int n = 1; n <= 200; n++) {
            term *= x / (a + n);
            sum += term;
            if (Math.abs(term) < Math.abs(sum) * 1e-12) {
                break;
            }
        }
        // 乘以前因子: e^(-x) * x^a / Gamma(a)
        double logFront = -x + a * Math.log(x) - logFactorial(a - 1);
        return Math.exp(logFront) * sum;
    }
}
