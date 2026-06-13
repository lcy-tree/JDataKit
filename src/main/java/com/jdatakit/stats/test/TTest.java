package com.jdatakit.stats.test;

/**
 * t 检验实现。
 * <p>
 * 支持三种常见的 t 检验类型：
 * <ul>
 *   <li><b>单样本 t 检验</b>：检验样本均值是否等于指定值</li>
 *   <li><b>独立双样本 t 检验</b>：检验两个独立样本的均值是否相等</li>
 *   <li><b>配对样本 t 检验</b>：检验配对差值的均值是否为零</li>
 * </ul>
 * </p>
 *
 * <p>
 * P 值通过 t 分布的近似计算得到，使用 Beta 不完全函数的连分数展开。
 * </p>
 *
 * <pre>
 * 使用示例:
 *   TTest tTest = new TTest();
 *
 *   // 单样本 t 检验
 *   double[] sample = {5.1, 4.9, 5.0, 5.2, 4.8};
 *   TestResult r1 = tTest.oneSampleTTest(sample, 5.0);
 *
 *   // 独立双样本 t 检验
 *   double[] a = {1.2, 1.5, 1.8, 2.0};
 *   double[] b = {2.1, 2.5, 2.8, 3.0};
 *   TestResult r2 = tTest.twoSampleTTest(a, b);
 *
 *   // 配对样本 t 检验
 *   double[] before = {85, 88, 90, 92, 87};
 *   double[] after = {88, 91, 93, 95, 90};
 *   TestResult r3 = tTest.pairedTTest(before, after);
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class TTest implements HypothesisTest {

    /** 显著性水平 */
    private final double alpha;

    /**
     * 创建默认的 t 检验实例（alpha = 0.05）。
     */
    public TTest() {
        this(0.05);
    }

    /**
     * 创建指定显著性水平的 t 检验实例。
     *
     * @param alpha 显著性水平（通常为 0.05 或 0.01）
     * @throws IllegalArgumentException 如果 alpha 超出 (0, 1) 范围
     */
    public TTest(double alpha) {
        if (alpha <= 0.0 || alpha >= 1.0) {
            throw new IllegalArgumentException("alpha必须在(0,1)范围内，收到: " + alpha);
        }
        this.alpha = alpha;
    }

    /**
     * 执行独立双样本 t 检验（默认实现）。
     * <p>
     * 检验两个独立样本的均值是否有显著差异。
     * 使用 Welch t 检验（不假设方差相等）。
     * </p>
     *
     * @param sample1 第一个样本
     * @param sample2 第二个样本
     * @return 检验结果
     */
    @Override
    public TestResult test(double[] sample1, double[] sample2) {
        return twoSampleTTest(sample1, sample2);
    }

    /**
     * 执行单样本 t 检验。
     * <p>
     * 原假设 H0: 样本均值 = mu0
     * 备择假设 H1: 样本均值 != mu0（双侧检验）
     * </p>
     *
     * @param sample 样本数据
     * @param mu0    假设的总体均值
     * @return 检验结果
     * @throws IllegalArgumentException 如果样本为空或元素不足
     */
    public TestResult oneSampleTTest(double[] sample, double mu0) {
        validateSample(sample, 2, "单样本t检验");
        int n = sample.length;

        // 计算样本均值和标准差
        double mean = 0.0;
        for (double v : sample) {
            mean += v;
        }
        mean /= n;

        double sumSqDiff = 0.0;
        for (double v : sample) {
            double diff = v - mean;
            sumSqDiff += diff * diff;
        }
        double s = Math.sqrt(sumSqDiff / (n - 1));

        if (s == 0.0) {
            // 所有样本值相同
            if (mean == mu0) {
                return new TestResult(0.0, 1.0, alpha, "单样本t");
            } else {
                // 标准差为零但均值不等于mu0，这在理论上P值为0
                return new TestResult(Double.POSITIVE_INFINITY, 0.0, alpha, "单样本t");
            }
        }

        // 计算 t 统计量
        double tStat = (mean - mu0) / (s / Math.sqrt(n));
        double df = n - 1;

        // 计算双侧 P 值
        double pValue = twoSidedPValue(tStat, df);

        return new TestResult(tStat, pValue, alpha, "单样本t");
    }

    /**
     * 执行独立双样本 t 检验（Welch t 检验）。
     * <p>
     * 原假设 H0: mu1 = mu2
     * 备择假设 H1: mu1 != mu2（双侧检验）
     * 不假设两个总体方差相等（Welch 校正）。
     * </p>
     *
     * @param sample1 第一个样本
     * @param sample2 第二个样本
     * @return 检验结果
     * @throws IllegalArgumentException 如果样本为空或元素不足
     */
    public TestResult twoSampleTTest(double[] sample1, double[] sample2) {
        validateSample(sample1, 2, "双样本t检验-样本1");
        validateSample(sample2, 2, "双样本t检验-样本2");

        int n1 = sample1.length;
        int n2 = sample2.length;

        double mean1 = mean(sample1);
        double mean2 = mean(sample2);
        double var1 = variance(sample1);
        double var2 = variance(sample2);

        // Welch t 统计量
        double se = Math.sqrt(var1 / n1 + var2 / n2);

        if (se == 0.0) {
            if (mean1 == mean2) {
                return new TestResult(0.0, 1.0, alpha, "独立双样本t(Welch)");
            } else {
                return new TestResult(Double.POSITIVE_INFINITY, 0.0, alpha, "独立双样本t(Welch)");
            }
        }

        double tStat = (mean1 - mean2) / se;

        // Welch-Satterthwaite 自由度
        double df = welchDegreesOfFreedom(var1, n1, var2, n2);

        // 计算双侧 P 值
        double pValue = twoSidedPValue(tStat, df);

        return new TestResult(tStat, pValue, alpha, "独立双样本t(Welch)");
    }

    /**
     * 执行配对样本 t 检验。
     * <p>
     * 原假设 H0: 差值的均值 = 0
     * 备择假设 H1: 差值的均值 != 0（双侧检验）
     * </p>
     *
     * @param before 处理前（或组1）的样本
     * @param after  处理后（或组2）的样本
     * @return 检验结果
     * @throws IllegalArgumentException 如果样本长度不一致或不足
     */
    public TestResult pairedTTest(double[] before, double[] after) {
        if (before == null || after == null) {
            throw new IllegalArgumentException("样本数据不能为null");
        }
        if (before.length != after.length) {
            throw new IllegalArgumentException(
                "配对检验要求两个样本长度一致，当前: " + before.length + " vs " + after.length);
        }
        if (before.length < 2) {
            throw new IllegalArgumentException("配对t检验至少需要2对数据");
        }

        // 计算差值
        int n = before.length;
        double[] diff = new double[n];
        for (int i = 0; i < n; i++) {
            diff[i] = before[i] - after[i];
        }

        // 对差值进行单样本 t 检验（mu0 = 0）
        return oneSampleTTest(diff, 0.0);
    }

    /**
     * 获取显著性水平。
     *
     * @return alpha 值
     */
    public double getAlpha() {
        return alpha;
    }

    // ========== 内部数学工具方法 ==========

    /**
     * 计算 Welch-Satterthwaite 自由度。
     *
     * @param v1 第一个样本的方差
     * @param n1 第一个样本的大小
     * @param v2 第二个样本的方差
     * @param n2 第二个样本的大小
     * @return 自由度
     */
    private static double welchDegreesOfFreedom(double v1, int n1, double v2, int n2) {
        double s1 = v1 / n1;
        double s2 = v2 / n2;
        double numerator = (s1 + s2) * (s1 + s2);
        double denom1 = s1 * s1 / (n1 - 1.0);
        double denom2 = s2 * s2 / (n2 - 1.0);
        return numerator / (denom1 + denom2);
    }

    /**
     * 计算 t 分布的双侧 P 值。
     * <p>
     * P 值 = 2 * (1 - CDF(|t|, df))
     * 使用正则化不完全 Beta 函数计算 t 分布的 CDF。
     * </p>
     *
     * @param t  t 统计量
     * @param df 自由度
     * @return 双侧 P 值
     */
    private static double twoSidedPValue(double t, double df) {
        double absT = Math.abs(t);
        // t 分布的 CDF 通过 Beta 函数计算
        // CDF(t, df) = 1 - 0.5 * I_x(df/2, 1/2) 其中 x = df/(df + t^2)
        double x = df / (df + absT * absT);
        double p = regularizedIncompleteBeta(x, df / 2.0, 0.5);
        return Math.min(1.0, Math.max(0.0, p));
    }

    /**
     * 计算样本均值。
     */
    private static double mean(double[] data) {
        double sum = 0.0;
        for (double v : data) {
            sum += v;
        }
        return sum / data.length;
    }

    /**
     * 计算样本方差（Bessel 校正）。
     */
    private static double variance(double[] data) {
        double m = mean(data);
        double sumSq = 0.0;
        for (double v : data) {
            double diff = v - m;
            sumSq += diff * diff;
        }
        return sumSq / (data.length - 1);
    }

    /**
     * 验证样本数据的有效性。
     */
    private static void validateSample(double[] sample, int minSize, String label) {
        if (sample == null || sample.length < minSize) {
            throw new IllegalArgumentException(
                label + " 至少需要 " + minSize + " 个数据点");
        }
    }

    /**
     * 正则化不完全 Beta 函数 I_x(a, b)（连分数展开法）。
     *
     * @param x 自变量
     * @param a 参数 a
     * @param b 参数 b
     * @return I_x(a, b)
     */
    private static double regularizedIncompleteBeta(double x, double a, double b) {
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;

        // 计算对数 Beta 函数
        double logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);

        // 前因子
        double front = Math.exp(Math.log(x) * a + Math.log(1.0 - x) * b - logBeta) / a;

        // 连分数展开
        double f = 1.0;
        double c = 1.0;
        double d = 1.0 - (a + b) * x / (a + 1.0);
        if (Math.abs(d) < 1e-30) d = 1e-30;
        d = 1.0 / d;
        f = d;

        for (int m = 1; m <= 200; m++) {
            double mVal = m;
            // 偶数步
            double num = mVal * (b - mVal) * x / ((a + 2.0 * mVal - 1.0) * (a + 2.0 * mVal));
            d = 1.0 + num * d;
            if (Math.abs(d) < 1e-30) d = 1e-30;
            d = 1.0 / d;
            c = 1.0 + num / c;
            if (Math.abs(c) < 1e-30) c = 1e-30;
            f *= d * c;

            // 奇数步
            double den = -(a + mVal) * (a + b + mVal) * x / ((a + 2.0 * mVal) * (a + 2.0 * mVal + 1.0));
            d = 1.0 + den * d;
            if (Math.abs(d) < 1e-30) d = 1e-30;
            d = 1.0 / d;
            c = 1.0 + den / c;
            if (Math.abs(c) < 1e-30) c = 1e-30;
            double delta = d * c;
            f *= delta;

            if (Math.abs(delta - 1.0) < 1e-8) break;
        }
        return Math.min(1.0, Math.max(0.0, front * (f - 1.0)));
    }

    /**
     * 对数 Gamma 函数的 Lanczos 逼近。
     */
    private static double logGamma(double x) {
        double[] g = {7.0, 0.99999999999980993, 676.5203681218851,
            -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905,
            -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7};

        if (x < 0.5) {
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
}
