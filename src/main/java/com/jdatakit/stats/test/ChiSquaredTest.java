package com.jdatakit.stats.test;

/**
 * 卡方检验实现。
 * <p>
 * 支持两种卡方检验：
 * <ul>
 *   <li><b>拟合优度检验</b>（Goodness of Fit）：检验观测频数分布是否符合理论分布</li>
 *   <li><b>独立性检验</b>（Independence）：检验两个分类变量是否独立</li>
 * </ul>
 * </p>
 *
 * <p>
 * 检验统计量公式（Pearson 卡方）：
 * <pre>
 *   chi^2 = sum((observed_i - expected_i)^2 / expected_i)
 * </pre>
 * 该统计量近似服从自由度为 k-1（拟合优度）或 (r-1)(c-1)（独立性）的卡方分布。
 * </p>
 *
 * <pre>
 * 使用示例:
 *   ChiSquaredTest test = new ChiSquaredTest();
 *
 *   // 拟合优度检验
 *   double[] observed = {50, 30, 20};
 *   double[] expected = {40, 40, 20};
 *   TestResult r1 = test.goodnessOfFit(observed, expected);
 *
 *   // 独立性检验
 *   double[][] table = {{10, 20, 30}, {20, 15, 25}};
 *   TestResult r2 = test.independence(table);
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class ChiSquaredTest implements HypothesisTest {

    /** 显著性水平 */
    private final double alpha;

    /**
     * 创建默认的卡方检验实例（alpha = 0.05）。
     */
    public ChiSquaredTest() {
        this(0.05);
    }

    /**
     * 创建指定显著性水平的卡方检验实例。
     *
     * @param alpha 显著性水平
     * @throws IllegalArgumentException 如果 alpha 超出 (0, 1) 范围
     */
    public ChiSquaredTest(double alpha) {
        if (alpha <= 0.0 || alpha >= 1.0) {
            throw new IllegalArgumentException("alpha必须在(0,1)范围内，收到: " + alpha);
        }
        this.alpha = alpha;
    }

    /**
     * 执行默认检验（拟合优度检验）。
     * <p>
     * 将 sample1 视为观测频数，sample2 视为期望频数。
     * </p>
     *
     * @param sample1 观测频数数组
     * @param sample2 期望频数数组
     * @return 检验结果
     */
    @Override
    public TestResult test(double[] sample1, double[] sample2) {
        return goodnessOfFit(sample1, sample2);
    }

    /**
     * 执行卡方拟合优度检验。
     * <p>
     * 原假设 H0: 观测频数分布与期望频数分布一致
     * 备择假设 H1: 观测频数分布与期望频数分布不一致
     * </p>
     *
     * @param observed 观测频数数组（每个元素必须 >= 0）
     * @param expected 期望频数数组（每个元素必须 > 0）
     * @return 检验结果
     * @throws IllegalArgumentException 如果数组为null、长度不一致或包含无效值
     */
    public TestResult goodnessOfFit(double[] observed, double[] expected) {
        if (observed == null || expected == null) {
            throw new IllegalArgumentException("频数数组不能为null");
        }
        if (observed.length != expected.length) {
            throw new IllegalArgumentException(
                "观测频数长度(" + observed.length + ")与期望频数长度(" +
                expected.length + ")不一致");
        }
        if (observed.length < 2) {
            throw new IllegalArgumentException("至少需要2个类别");
        }

        // 计算卡方统计量
        double chiSq = 0.0;
        for (int i = 0; i < observed.length; i++) {
            if (observed[i] < 0) {
                throw new IllegalArgumentException(
                    "观测频数不能为负: observed[" + i + "] = " + observed[i]);
            }
            if (expected[i] <= 0) {
                throw new IllegalArgumentException(
                    "期望频数必须为正: expected[" + i + "] = " + expected[i]);
            }
            double diff = observed[i] - expected[i];
            chiSq += (diff * diff) / expected[i];
        }

        // 自由度 = 类别数 - 1
        int df = observed.length - 1;

        // 计算 P 值
        double pValue = chiSquaredPValue(chiSq, df);

        return new TestResult(chiSq, pValue, alpha, "卡方拟合优度");
    }

    /**
     * 执行卡方独立性检验。
     * <p>
     * 原假设 H0: 两个分类变量独立
     * 备择假设 H1: 两个分类变量不独立
     * </p>
     *
     * <p>
     * 计算步骤：
     * <ol>
     *   <li>计算行和、列和、总和</li>
     *   <li>计算期望频数: E_ij = (行i之和 * 列j之和) / 总和</li>
     *   <li>计算卡方统计量: chi^2 = sum((O_ij - E_ij)^2 / E_ij)</li>
     *   <li>自由度: (行数-1) * (列数-1)</li>
     * </ol>
     * </p>
     *
     * @param contingencyTable 列联表（二维数组，行表示第一个变量的类别，列表示第二个变量的类别）
     * @return 检验结果
     * @throws IllegalArgumentException 如果表格为null、维度不足或包含无效值
     */
    public TestResult independence(double[][] contingencyTable) {
        if (contingencyTable == null || contingencyTable.length < 2) {
            throw new IllegalArgumentException("列联表至少需要2行");
        }
        int rows = contingencyTable.length;
        int cols = contingencyTable[0].length;
        if (cols < 2) {
            throw new IllegalArgumentException("列联表至少需要2列");
        }

        // 验证并计算行和、列和
        double[] rowSums = new double[rows];
        double[] colSums = new double[cols];
        double totalSum = 0.0;

        for (int i = 0; i < rows; i++) {
            if (contingencyTable[i].length != cols) {
                throw new IllegalArgumentException(
                    "列联表第" + i + "行长度(" + contingencyTable[i].length +
                    ")与第0行长度(" + cols + ")不一致");
            }
            for (int j = 0; j < cols; j++) {
                if (contingencyTable[i][j] < 0) {
                    throw new IllegalArgumentException(
                        "频数不能为负: table[" + i + "][" + j + "] = " + contingencyTable[i][j]);
                }
                rowSums[i] += contingencyTable[i][j];
                colSums[j] += contingencyTable[i][j];
                totalSum += contingencyTable[i][j];
            }
        }

        if (totalSum == 0) {
            throw new IllegalArgumentException("列联表总频数为零");
        }

        // 计算卡方统计量
        double chiSq = 0.0;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                double expected = rowSums[i] * colSums[j] / totalSum;
                if (expected == 0) {
                    // 如果期望频数为0，跳过（通常不建议）
                    continue;
                }
                double diff = contingencyTable[i][j] - expected;
                chiSq += (diff * diff) / expected;
            }
        }

        // 自由度 = (行数-1) * (列数-1)
        int df = (rows - 1) * (cols - 1);

        // 计算 P 值
        double pValue = chiSquaredPValue(chiSq, df);

        return new TestResult(chiSq, pValue, alpha, "卡方独立性");
    }

    /**
     * 获取显著性水平。
     *
     * @return alpha
     */
    public double getAlpha() {
        return alpha;
    }

    // ========== 内部数学工具方法 ==========

    /**
     * 计算卡方分布的右尾概率 P(X > x)。
     * <p>
     * 使用正则化上不完全 Gamma 函数。
     * </p>
     *
     * @param x  卡方统计量
     * @param df 自由度
     * @return P 值（右尾概率）
     */
    private static double chiSquaredPValue(double x, int df) {
        if (x <= 0) return 1.0;
        // P(X > x) = 1 - P(df/2, x/2) 其中 P 是正则化下不完全 Gamma 函数
        double a = df / 2.0;
        double pGamma = regularizedLowerIncompleteGamma(a, x / 2.0);
        return Math.max(0.0, Math.min(1.0, 1.0 - pGamma));
    }

    /**
     * 正则化下不完全 Gamma 函数 P(a, x)。
     * <p>
     * 使用级数展开法计算。
     * </p>
     *
     * @param a 参数 a
     * @param x 参数 x
     * @return P(a, x)
     */
    private static double regularizedLowerIncompleteGamma(double a, double x) {
        if (x <= 0) return 0.0;
        if (x < a + 1.0) {
            // 级数展开法（在 x < a+1 时收敛较快）
            return gammaSeries(a, x);
        } else {
            // 连分数法（在 x >= a+1 时收敛较快）
            return 1.0 - gammaContinuedFraction(a, x);
        }
    }

    /**
     * 使用级数展开计算 Gamma(a, x) / Gamma(a)。
     */
    private static double gammaSeries(double a, double x) {
        double sum = 1.0 / a;
        double term = 1.0 / a;
        for (int n = 1; n <= 200; n++) {
            term *= x / (a + n);
            sum += term;
            if (Math.abs(term) < Math.abs(sum) * 1e-12) break;
        }
        double logFront = -x + a * Math.log(x) - logGamma(a);
        return Math.exp(logFront) * sum;
    }

    /**
     * 使用连分数法计算上不完全 Gamma 函数的值。
     */
    private static double gammaContinuedFraction(double a, double x) {
        double f = 1e-30;
        double c = f;
        double d = 1.0 / (1.0 - (a - 1.0) / x);
        f = d;
        for (int n = 1; n <= 200; n++) {
            double an = n * (a - n);
            double bn = x - a + 2.0 * n + 1.0;
            d = bn + an / d;
            if (Math.abs(d) < 1e-30) d = 1e-30;
            d = 1.0 / d;
            c = bn + an / c;
            if (Math.abs(c) < 1e-30) c = 1e-30;
            f *= c * d;
            if (Math.abs(c * d - 1.0) < 1e-12) break;
        }
        double logFront = -x + a * Math.log(x) - logGamma(a);
        return Math.exp(logFront) * f;
    }

    /**
     * 对数 Gamma 函数（Lanczos 逼近）。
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
