package com.jdatakit.stats.test;

/**
 * 假设检验统一接口。
 * <p>
 * 为各种统计假设检验提供统一的契约。不同的检验方法（t检验、卡方检验等）
 * 各自实现此接口，上层代码通过接口多态进行调用。
 * </p>
 *
 * <p>
 * 设计策略模式：假设检验的具体策略由各实现类定义，
 * 调用方只需通过 {@link #test(double[], double[])} 获取标准化的检验结果。
 * </p>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public interface HypothesisTest {

    /**
     * 执行假设检验。
     *
     * @param sample1 第一个样本数据
     * @param sample2 第二个样本数据
     * @return 检验结果对象
     */
    TestResult test(double[] sample1, double[] sample2);

    /**
     * 检验结果内部类（不可变）。
     * <p>
     * 封装假设检验的标准输出，包括检验统计量、P 值和决策结果。
     * </p>
     */
    final class TestResult {
        /** 检验统计量（如 t 值、卡方值等） */
        public final double testStatistic;

        /** P 值（观测到的显著性水平） */
        public final double pValue;

        /** 是否拒绝原假设 */
        public final boolean rejectNull;

        /** 显著性水平 alpha */
        public final double alpha;

        /** 检验名称 */
        public final String testName;

        /**
         * 构造检验结果。
         *
         * @param testStatistic 检验统计量
         * @param pValue        P 值
         * @param alpha         显著性水平
         * @param testName      检验名称
         */
        public TestResult(double testStatistic, double pValue,
                          double alpha, String testName) {
            this.testStatistic = testStatistic;
            this.pValue = pValue;
            this.alpha = alpha;
            this.rejectNull = pValue < alpha;
            this.testName = testName;
        }

        /**
         * 返回检验结果的格式化报告。
         *
         * @return 包含所有检验统计量的多行字符串
         */
        @Override
        public String toString() {
            return String.format(
                "%s 检验结果:%n" +
                "  检验统计量: %.6f%n" +
                "  P 值: %.6f%n" +
                "  显著性水平 (alpha): %.4f%n" +
                "  结论: %s",
                testName, testStatistic, pValue, alpha,
                rejectNull ? "拒绝原假设" : "不拒绝原假设");
        }
    }
}
