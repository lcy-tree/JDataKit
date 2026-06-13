package com.jdatakit.stats.regression;

import java.util.Arrays;

/**
 * 一元线性回归实现（最小二乘法）。
 * <p>
 * 通过最小化残差平方和来拟合线性模型 y = slope * x + intercept。
 * 使用解析公式直接计算回归系数，无需迭代优化。
 * </p>
 *
 * <p>
 * 核心功能：
 * <ul>
 *   <li>{@link #fit(double[], double[])} - 使用最小二乘法拟合模型</li>
 *   <li>{@link #predict(double)} - 使用拟合模型进行预测</li>
 *   <li>{@link #getCoefficients()} - 获取回归系数 [slope, intercept]</li>
 *   <li>{@link #getRSquared()} - 获取决定系数 R^2</li>
 *   <li>{@link #getResiduals()} - 获取残差数组</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   double[] x = {1, 2, 3, 4, 5};
 *   double[] y = {2, 4, 5, 4, 5};
 *   LinearRegression lr = new LinearRegression();
 *   lr.fit(x, y);
 *   double predicted = lr.predict(6.0);
 *   System.out.println("R^2 = " + lr.getRSquared());
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class LinearRegression {

    /**
     * 回归结果内部类（不可变）。
     * <p>
     * 包含一次完整拟合后的所有统计信息。
     * </p>
     */
    public static final class RegressionResult {
        /** 回归斜率（回归系数 beta_1） */
        public final double slope;

        /** 回归截距（回归系数 beta_0） */
        public final double intercept;

        /** 决定系数 R^2，衡量模型解释的变异比例 */
        public final double rSquared;

        /** 残差数组（观测值 - 预测值） */
        public final double[] residuals;

        /** 斜率的标准误差 */
        public final double standardError;

        /**
         * 构造回归结果。
         *
         * @param slope          斜率
         * @param intercept      截距
         * @param rSquared       R^2 值
         * @param residuals      残差数组
         * @param standardError  斜率标准误差
         */
        public RegressionResult(double slope, double intercept,
                                double rSquared, double[] residuals,
                                double standardError) {
            this.slope = slope;
            this.intercept = intercept;
            this.rSquared = rSquared;
            this.residuals = Arrays.copyOf(residuals, residuals.length);
            this.standardError = standardError;
        }

        /**
         * 返回回归结果的格式化报告。
         *
         * @return 包含所有回归统计量的多行字符串
         */
        @Override
        public String toString() {
            return String.format(
                "回归结果:%n" +
                "  斜率 (slope): %.6f%n" +
                "  截距 (intercept): %.6f%n" +
                "  R^2: %.6f%n" +
                "  斜率标准误差: %.6f%n" +
                "  模型方程: y = %.6fx + %.6f",
                slope, intercept, rSquared, standardError, slope, intercept);
        }
    }

    /** 拟合后的斜率 */
    private double slope;

    /** 拟合后的截距 */
    private double intercept;

    /** R^2 值 */
    private double rSquared;

    /** 残差数组 */
    private double[] residuals;

    /** 斜率标准误差 */
    private double standardError;

    /** 是否已拟合模型 */
    private boolean fitted;

    /**
     * 创建线性回归实例。
     */
    public LinearRegression() {
        this.slope = 0.0;
        this.intercept = 0.0;
        this.rSquared = 0.0;
        this.residuals = new double[0];
        this.standardError = 0.0;
        this.fitted = false;
    }

    /**
     * 使用最小二乘法拟合线性回归模型。
     * <p>
     * 最小二乘公式：
     * <pre>
     *   slope = sum((x_i - x_mean)(y_i - y_mean)) / sum((x_i - x_mean)^2)
     *   intercept = y_mean - slope * x_mean
     *   R^2 = 1 - SS_res / SS_tot
     * </pre>
     * </p>
     *
     * @param x 自变量数组
     * @param y 因变量数组
     * @return 回归结果对象
     * @throws IllegalArgumentException 如果数组为null、为空或长度不一致
     */
    public RegressionResult fit(double[] x, double[] y) {
        if (x == null || y == null) {
            throw new IllegalArgumentException("数据数组不能为null");
        }
        if (x.length != y.length) {
            throw new IllegalArgumentException(
                "自变量数组长度(" + x.length + ")与因变量数组长度(" + y.length + ")不一致");
        }
        int n = x.length;
        if (n < 2) {
            throw new IllegalArgumentException("至少需要2个数据点进行线性回归");
        }

        // 计算均值
        double xMean = 0.0;
        double yMean = 0.0;
        for (int i = 0; i < n; i++) {
            xMean += x[i];
            yMean += y[i];
        }
        xMean /= n;
        yMean /= n;

        // 计算斜率和截距
        double ssXY = 0.0;  // sum((x_i - x_mean)(y_i - y_mean))
        double ssXX = 0.0;  // sum((x_i - x_mean)^2)
        for (int i = 0; i < n; i++) {
            double dx = x[i] - xMean;
            double dy = y[i] - yMean;
            ssXY += dx * dy;
            ssXX += dx * dx;
        }

        if (ssXX == 0.0) {
            throw new IllegalArgumentException("自变量方差为零，无法拟合回归模型");
        }

        this.slope = ssXY / ssXX;
        this.intercept = yMean - slope * xMean;

        // 计算残差和 R^2
        double ssRes = 0.0; // 残差平方和
        double ssTot = 0.0; // 总平方和
        this.residuals = new double[n];
        for (int i = 0; i < n; i++) {
            double predicted = slope * x[i] + intercept;
            this.residuals[i] = y[i] - predicted;
            ssRes += residuals[i] * residuals[i];
            double dy = y[i] - yMean;
            ssTot += dy * dy;
        }

        this.rSquared = (ssTot == 0.0) ? 1.0 : 1.0 - ssRes / ssTot;

        // 计算斜率的标准误差
        double mse = ssRes / (n - 2); // 均方误差（自由度 n-2）
        this.standardError = Math.sqrt(mse / ssXX);

        this.fitted = true;

        return new RegressionResult(slope, intercept, rSquared, residuals, standardError);
    }

    /**
     * 使用拟合模型进行预测。
     *
     * @param x 自变量值
     * @return 预测的因变量值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double predict(double x) {
        ensureFitted();
        return slope * x + intercept;
    }

    /**
     * 批量预测。
     *
     * @param xValues 自变量数组
     * @return 预测值数组
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] predict(double[] xValues) {
        ensureFitted();
        double[] predictions = new double[xValues.length];
        for (int i = 0; i < xValues.length; i++) {
            predictions[i] = slope * xValues[i] + intercept;
        }
        return predictions;
    }

    /**
     * 获取回归系数 [slope, intercept]。
     *
     * @return 长度为2的数组，第一个元素为斜率，第二个元素为截距
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getCoefficients() {
        ensureFitted();
        return new double[]{slope, intercept};
    }

    /**
     * 获取决定系数 R^2。
     * <p>
     * R^2 表示模型解释的因变量变异比例，取值范围 [0, 1]。
     * 越接近 1 表示拟合效果越好。
     * </p>
     *
     * @return R^2 值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getRSquared() {
        ensureFitted();
        return rSquared;
    }

    /**
     * 获取残差数组（观测值 - 预测值）。
     *
     * @return 残差数组的副本
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getResiduals() {
        ensureFitted();
        return Arrays.copyOf(residuals, residuals.length);
    }

    /**
     * 获取斜率。
     *
     * @return 斜率值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getSlope() {
        ensureFitted();
        return slope;
    }

    /**
     * 获取截距。
     *
     * @return 截距值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getIntercept() {
        ensureFitted();
        return intercept;
    }

    /**
     * 获取斜率的标准误差。
     *
     * @return 标准误差
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getStandardError() {
        ensureFitted();
        return standardError;
    }

    /**
     * 计算残差的标准差（均方根误差 RMSE）。
     *
     * @return RMSE 值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getRMSE() {
        ensureFitted();
        double sumSq = 0.0;
        for (double r : residuals) {
            sumSq += r * r;
        }
        return Math.sqrt(sumSq / residuals.length);
    }

    /**
     * 确保模型已拟合。
     *
     * @throws IllegalStateException 如果模型尚未拟合
     */
    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("模型尚未拟合，请先调用 fit() 方法");
        }
    }
}
