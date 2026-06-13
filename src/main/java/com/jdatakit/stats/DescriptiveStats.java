package com.jdatakit.stats;

import java.util.Arrays;

/**
 * 描述性统计计算工具类。
 * <p>
 * 提供全面的单变量描述性统计计算方法，包括集中趋势、离散程度、
 * 分布形状等指标。所有方法均为静态方法，接受 {@code double[]} 作为输入。
 * </p>
 *
 * <p>
 * 核心功能：
 * <ul>
 *   <li>集中趋势：均值、中位数</li>
 *   <li>离散程度：方差、标准差、分位数、四分位距</li>
 *   <li>分布形状：偏度、峰度</li>
 *   <li>综合报告：{@link #summary(double[])} 一次性计算所有统计量</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   double[] data = {1.0, 2.0, 3.0, 4.0, 5.0};
 *   double avg = DescriptiveStats.mean(data);           // 3.0
 *   double std = DescriptiveStats.std(data);            // ~1.581
 *   StatsSummary s = DescriptiveStats.summary(data);    // 包含所有统计量
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class DescriptiveStats {

    /**
     * 私有构造器，防止实例化工具类。
     */
    private DescriptiveStats() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    /**
     * 统计摘要内部类。
     * <p>
     * 包含一组数据的所有常用描述性统计指标，采用不可变模式。
     * 通过 {@link DescriptiveStats#summary(double[])} 工厂方法创建。
     * </p>
     */
    public static final class StatsSummary {
        /** 样本数量 */
        public final long count;
        /** 算术平均值 */
        public final double mean;
        /** 样本标准差（Bessel校正，分母为 n-1） */
        public final double std;
        /** 最小值 */
        public final double min;
        /** 第一四分位数（25%分位数） */
        public final double q1;
        /** 中位数（50%分位数） */
        public final double median;
        /** 第三四分位数（75%分位数） */
        public final double q3;
        /** 最大值 */
        public final double max;
        /** 偏度（衡量分布的不对称程度） */
        public final double skewness;
        /** 峰度（衡量分布的尾部厚度，超额峰度） */
        public final double kurtosis;

        /**
         * 构造统计摘要。
         *
         * @param count    样本数量
         * @param mean     均值
         * @param std      标准差
         * @param min      最小值
         * @param q1       第一四分位数
         * @param median   中位数
         * @param q3       第三四分位数
         * @param max      最大值
         * @param skewness 偏度
         * @param kurtosis 峰度
         */
        public StatsSummary(long count, double mean, double std,
                            double min, double q1, double median,
                            double q3, double max,
                            double skewness, double kurtosis) {
            this.count = count;
            this.mean = mean;
            this.std = std;
            this.min = min;
            this.q1 = q1;
            this.median = median;
            this.q3 = q3;
            this.max = max;
            this.skewness = skewness;
            this.kurtosis = kurtosis;
        }

        /**
         * 返回格式化的统计摘要报告。
         *
         * @return 包含所有统计量的多行字符串
         */
        @Override
        public String toString() {
            return String.format(
                "统计摘要:%n" +
                "  样本数: %d%n" +
                "  均值: %.6f%n" +
                "  标准差: %.6f%n" +
                "  最小值: %.6f%n" +
                "  Q1 (25%%): %.6f%n" +
                "  中位数: %.6f%n" +
                "  Q3 (75%%): %.6f%n" +
                "  最大值: %.6f%n" +
                "  偏度: %.6f%n" +
                "  峰度: %.6f",
                count, mean, std, min, q1, median, q3, max, skewness, kurtosis);
        }
    }

    /**
     * 计算样本算术平均值。
     * <p>
     * 公式: mean = (1/n) * sum(x_i)
     * </p>
     *
     * @param data 数据数组
     * @return 算术平均值
     * @throws IllegalArgumentException 如果数据为空或为null
     */
    public static double mean(double[] data) {
        validate(data);
        double sum = 0.0;
        for (double v : data) {
            sum += v;
        }
        return sum / data.length;
    }

    /**
     * 计算样本方差（使用 Bessel 校正，分母为 n-1）。
     * <p>
     * 公式: var = (1/(n-1)) * sum((x_i - mean)^2)
     * </p>
     *
     * @param data 数据数组
     * @return 样本方差
     * @throws IllegalArgumentException 如果数据少于2个元素
     */
    public static double variance(double[] data) {
        validate(data);
        if (data.length < 2) {
            throw new IllegalArgumentException("方差计算至少需要2个数据点，当前: " + data.length);
        }
        double m = mean(data);
        double sumSq = 0.0;
        for (double v : data) {
            double diff = v - m;
            sumSq += diff * diff;
        }
        return sumSq / (data.length - 1);
    }

    /**
     * 计算总体方差（分母为 n）。
     * <p>
     * 公式: var = (1/n) * sum((x_i - mean)^2)
     * </p>
     *
     * @param data 数据数组
     * @return 总体方差
     * @throws IllegalArgumentException 如果数据为空
     */
    public static double variancePopulation(double[] data) {
        validate(data);
        double m = mean(data);
        double sumSq = 0.0;
        for (double v : data) {
            double diff = v - m;
            sumSq += diff * diff;
        }
        return sumSq / data.length;
    }

    /**
     * 计算样本标准差（Bessel 校正版本）。
     * <p>
     * 公式: std = sqrt(variance)
     * </p>
     *
     * @param data 数据数组
     * @return 样本标准差
     */
    public static double std(double[] data) {
        return Math.sqrt(variance(data));
    }

    /**
     * 计算中位数。
     * <p>
     * 对数据排序后，奇数个元素取中间值，偶数个元素取中间两个值的平均。
     * </p>
     *
     * @param data 数据数组
     * @return 中位数
     * @throws IllegalArgumentException 如果数据为空
     */
    public static double median(double[] data) {
        validate(data);
        double[] sorted = Arrays.copyOf(data, data.length);
        Arrays.sort(sorted);
        int n = sorted.length;
        if (n % 2 == 1) {
            return sorted[n / 2];
        } else {
            return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
        }
    }

    /**
     * 计算指定百分位数。
     * <p>
     * 使用线性插值法，p 的取值范围为 [0, 100]。
     * 例如 p=50 等同于中位数。
     * </p>
     *
     * @param data 数据数组
     * @param p    百分位数（0-100）
     * @return 百分位数对应的值
     * @throws IllegalArgumentException 如果数据为空或 p 超出范围
     */
    public static double percentile(double[] data, double p) {
        validate(data);
        if (p < 0 || p > 100) {
            throw new IllegalArgumentException("百分位数必须在[0,100]范围内，收到: " + p);
        }
        double[] sorted = Arrays.copyOf(data, data.length);
        Arrays.sort(sorted);
        if (p == 0) {
            return sorted[0];
        }
        if (p == 100) {
            return sorted[sorted.length - 1];
        }
        // 线性插值
        double index = p / 100.0 * (sorted.length - 1);
        int lower = (int) Math.floor(index);
        int upper = (int) Math.ceil(index);
        if (lower == upper) {
            return sorted[lower];
        }
        double fraction = index - lower;
        return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
    }

    /**
     * 计算四分位数（Q1, Q2/中位数, Q3）。
     *
     * @param data 数据数组
     * @return 长度为3的数组：[Q1, Q2, Q3]
     * @throws IllegalArgumentException 如果数据为空
     */
    public static double[] quartiles(double[] data) {
        return new double[]{
            percentile(data, 25),
            percentile(data, 50),
            percentile(data, 75)
        };
    }

    /**
     * 计算四分位距（IQR = Q3 - Q1）。
     * <p>
     * IQR 是一种稳健的离散程度度量，不受极端值影响。
     * </p>
     *
     * @param data 数据数组
     * @return 四分位距
     */
    public static double iqr(double[] data) {
        return percentile(data, 75) - percentile(data, 25);
    }

    /**
     * 计算样本偏度（Fisher 定义）。
     * <p>
     * 偏度衡量分布的不对称程度：
     * <ul>
     *   <li>偏度 > 0：右偏（正偏），尾部偏右</li>
     *   <li>偏度 < 0：左偏（负偏），尾部偏左</li>
     *   <li>偏度 = 0：对称分布</li>
     * </ul>
     * 公式: skew = (n/((n-1)(n-2))) * sum(((x_i - mean)/s)^3)
     * </p>
     *
     * @param data 数据数组
     * @return 偏度值
     * @throws IllegalArgumentException 如果数据少于3个元素
     */
    public static double skewness(double[] data) {
        validate(data);
        int n = data.length;
        if (n < 3) {
            throw new IllegalArgumentException("偏度计算至少需要3个数据点，当前: " + n);
        }
        double m = mean(data);
        double s = std(data);
        if (s == 0) {
            return 0.0; // 所有值相同时偏度为0
        }
        double sumCubed = 0.0;
        for (double v : data) {
            double z = (v - m) / s;
            sumCubed += z * z * z;
        }
        // Fisher修正系数
        return (double) n / ((n - 1.0) * (n - 2.0)) * sumCubed;
    }

    /**
     * 计算样本超额峰度（Fisher 定义，正态分布的超额峰度为 0）。
     * <p>
     * 峰度衡量分布尾部的厚度：
     * <ul>
     *   <li>峰度 > 0：尖峰厚尾（Leptokurtic）</li>
     *   <li>峰度 < 0：平峰薄尾（Platykurtic）</li>
     *   <li>峰度 = 0：正态分布（Mesokurtic）</li>
     * </ul>
     * 公式: kurt = (n(n+1)/((n-1)(n-2)(n-3))) * sum(((x_i-mean)/s)^4) - 3(n-1)^2/((n-2)(n-3))
     * </p>
     *
     * @param data 数据数组
     * @return 超额峰度值
     * @throws IllegalArgumentException 如果数据少于4个元素
     */
    public static double kurtosis(double[] data) {
        validate(data);
        int n = data.length;
        if (n < 4) {
            throw new IllegalArgumentException("峰度计算至少需要4个数据点，当前: " + n);
        }
        double m = mean(data);
        double s = std(data);
        if (s == 0) {
            return 0.0;
        }
        double sumFourth = 0.0;
        for (double v : data) {
            double z = (v - m) / s;
            sumFourth += z * z * z * z;
        }
        // Fisher超额峰度修正公式
        double term1 = (double) (n * (n + 1)) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * sumFourth;
        double term2 = 3.0 * (n - 1.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
        return term1 - term2;
    }

    /**
     * 一次性计算所有描述性统计量并返回统计摘要对象。
     * <p>
     * 等效于分别调用各个统计方法，但只需遍历一次排序数据。
     * </p>
     *
     * @param data 数据数组
     * @return 包含所有统计量的 {@link StatsSummary} 对象
     * @throws IllegalArgumentException 如果数据少于4个元素
     */
    public static StatsSummary summary(double[] data) {
        validate(data);
        if (data.length < 4) {
            throw new IllegalArgumentException("综合统计至少需要4个数据点");
        }

        // 需要排序后的数据用于分位数计算
        double[] sorted = Arrays.copyOf(data, data.length);
        Arrays.sort(sorted);

        int n = data.length;

        // 计算均值和标准差
        double m = mean(data);
        double s = std(data);

        // 最小值和最大值
        double min = sorted[0];
        double max = sorted[n - 1];

        // 四分位数
        double q1 = percentile(data, 25);
        double med = median(data);
        double q3 = percentile(data, 75);

        // 偏度和峰度
        double skew = skewness(data);
        double kurt = kurtosis(data);

        return new StatsSummary(n, m, s, min, q1, med, q3, max, skew, kurt);
    }

    /**
     * 计算数据的变异系数（CV = 标准差/均值）。
     * <p>
     * 变异系数是一个无量纲的相对离散度量，适合比较不同量纲或不同均值的数据集。
     * </p>
     *
     * @param data 数据数组
     * @return 变异系数
     * @throws ArithmeticException 如果均值为零
     */
    public static double coefficientOfVariation(double[] data) {
        double m = mean(data);
        if (m == 0) {
            throw new ArithmeticException("均值为零，无法计算变异系数");
        }
        return std(data) / Math.abs(m);
    }

    /**
     * 计算数据的几何平均值。
     * <p>
     * 公式: geometric_mean = (x1 * x2 * ... * xn)^(1/n)
     * 等价于: exp(mean(ln(x_i)))
     * </p>
     *
     * @param data 数据数组（所有值必须为正数）
     * @return 几何平均值
     * @throws IllegalArgumentException 如果数据为空或包含非正数
     */
    public static double geometricMean(double[] data) {
        validate(data);
        double logSum = 0.0;
        for (double v : data) {
            if (v <= 0) {
                throw new IllegalArgumentException("几何平均要求所有值为正数，发现: " + v);
            }
            logSum += Math.log(v);
        }
        return Math.exp(logSum / data.length);
    }

    /**
     * 计算数据的调和平均值。
     * <p>
     * 公式: harmonic_mean = n / sum(1/x_i)
     * </p>
     *
     * @param data 数据数组（所有值必须为正数）
     * @return 调和平均值
     * @throws IllegalArgumentException 如果数据为空或包含非正数
     */
    public static double harmonicMean(double[] data) {
        validate(data);
        double reciprocalSum = 0.0;
        for (double v : data) {
            if (v <= 0) {
                throw new IllegalArgumentException("调和平均要求所有值为正数，发现: " + v);
            }
            reciprocalSum += 1.0 / v;
        }
        return data.length / reciprocalSum;
    }

    /**
     * 验证输入数据的有效性。
     *
     * @param data 数据数组
     * @throws IllegalArgumentException 如果数据为null或为空
     */
    private static void validate(double[] data) {
        if (data == null || data.length == 0) {
            throw new IllegalArgumentException("数据数组不能为空或null");
        }
    }
}
