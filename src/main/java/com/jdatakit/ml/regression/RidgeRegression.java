package com.jdatakit.ml.regression;

import com.jdatakit.ml.Model;

/**
 * 岭回归（Ridge Regression，L2正则化线性回归）。
 * <p>
 * 在普通最小二乘法基础上加入L2正则化项，通过封闭解直接求解最优参数。
 * 适用于多重共线性数据或特征数较多的场景。
 * </p>
 *
 * <h3>数学原理：</h3>
 * <ul>
 *   <li>损失函数：L = ||y - Xw||² + λ||w||²</li>
 *   <li>封闭解：w = (X'X + λI)^(-1) X'y</li>
 *   <li>截距：b = mean(y) - mean(X)·w</li>
 *   <li>L2正则化使权重趋向于小值但不为零，不产生稀疏解</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * RidgeRegression ridge = new RidgeRegression.Builder()
 *     .lambda(1.0)
 *     .build();
 * ridge.fit(X_train, y_train);
 * double[] coefficients = ridge.getCoefficients();
 * double r2 = ridge.score(X_test, y_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class RidgeRegression implements Model {

    /** L2正则化系数λ */
    private final double lambda;

    /** 模型回归系数 */
    private double[] coefficients;

    /** 模型截距 */
    private double intercept;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造岭回归。
     *
     * @param builder 构建器实例
     */
    private RidgeRegression(Builder builder) {
        this.lambda = builder.lambda;
        this.trained = false;
    }

    /**
     * 训练岭回归模型。
     * <p>
     * 使用封闭解 w = (X'X + λI)^(-1) X'y 直接计算最优参数。
     * 需要进行矩阵求逆运算。
     * </p>
     *
     * @param X 特征矩阵，每行一个样本
     * @param y 目标值向量
     */
    @Override
    public void fit(double[][] X, double[] y) {
        if (X == null || y == null) {
            throw new IllegalArgumentException("输入数据不能为null");
        }
        if (X.length != y.length) {
            throw new IllegalArgumentException("特征矩阵行数必须与标签向量长度一致");
        }

        int n = X.length;
        int p = X[0].length;

        // 数据中心化（去掉均值）
        double[] xMean = new double[p];
        double yMean = 0;
        for (int i = 0; i < n; i++) {
            yMean += y[i];
            for (int j = 0; j < p; j++) {
                xMean[j] += X[i][j];
            }
        }
        yMean /= n;
        for (int j = 0; j < p; j++) {
            xMean[j] /= n;
        }

        // 构建中心化矩阵 X_c 和 y_c
        double[][] Xc = new double[n][p];
        double[] yc = new double[n];
        for (int i = 0; i < n; i++) {
            yc[i] = y[i] - yMean;
            for (int j = 0; j < p; j++) {
                Xc[i][j] = X[i][j] - xMean[j];
            }
        }

        // 计算 X'X + λI （p×p矩阵）
        double[][] XtX = new double[p][p];
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                double sum = 0;
                for (int k = 0; k < n; k++) {
                    sum += Xc[k][i] * Xc[k][j];
                }
                XtX[i][j] = sum;
            }
            // 加上正则化项 λI
            XtX[i][i] += lambda;
        }

        // 计算 X'y （p维向量）
        double[] Xty = new double[p];
        for (int i = 0; i < p; i++) {
            double sum = 0;
            for (int k = 0; k < n; k++) {
                sum += Xc[k][i] * yc[k];
            }
            Xty[i] = sum;
        }

        // 求解线性方程组 (X'X + λI) w = X'y
        this.coefficients = solveLinearSystem(XtX, Xty);

        // 计算截距
        this.intercept = yMean;
        for (int j = 0; j < p; j++) {
            this.intercept -= xMean[j] * coefficients[j];
        }

        this.trained = true;
    }

    /**
     * 对单个样本进行预测。
     *
     * @param x 特征向量
     * @return 预测值
     * @throws IllegalStateException 如果模型尚未训练
     */
    @Override
    public double predict(double[] x) {
        checkTrained();
        return dot(coefficients, x) + intercept;
    }

    /**
     * 对多个样本进行批量预测。
     *
     * @param X 特征矩阵
     * @return 预测值数组
     */
    @Override
    public double[] predict(double[][] X) {
        checkTrained();
        double[] results = new double[X.length];
        for (int i = 0; i < X.length; i++) {
            results[i] = predict(X[i]);
        }
        return results;
    }

    /**
     * 计算R²决定系数。
     *
     * @param X 特征矩阵
     * @param y 真实值
     * @return R²值
     */
    @Override
    public double score(double[][] X, double[] y) {
        double[] preds = predict(X);
        double mean = 0;
        for (double v : y) mean += v;
        mean /= y.length;

        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < y.length; i++) {
            ssRes += (y[i] - preds[i]) * (y[i] - preds[i]);
            ssTot += (y[i] - mean) * (y[i] - mean);
        }
        return ssTot == 0 ? 1.0 : 1.0 - ssRes / ssTot;
    }

    /**
     * 获取回归系数的副本。
     *
     * @return 系数数组
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[] getCoefficients() {
        checkTrained();
        return coefficients.clone();
    }

    /**
     * 获取截距。
     *
     * @return 截距值
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double getIntercept() {
        checkTrained();
        return intercept;
    }

    /**
     * 使用高斯消元法求解线性方程组 Ax = b。
     * <p>
     * 使用部分主元选择（partial pivoting）提高数值稳定性。
     * </p>
     *
     * @param A 系数矩阵（n×n）
     * @param b 右侧向量
     * @return 解向量
     */
    private double[] solveLinearSystem(double[][] A, double[] b) {
        int n = b.length;
        // 构建增广矩阵
        double[][] aug = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, aug[i], 0, n);
            aug[i][n] = b[i];
        }

        // 前向消元（带部分主元选择）
        for (int col = 0; col < n; col++) {
            // 选择主元（绝对值最大的行）
            int maxRow = col;
            double maxVal = Math.abs(aug[col][col]);
            for (int row = col + 1; row < n; row++) {
                if (Math.abs(aug[row][col]) > maxVal) {
                    maxVal = Math.abs(aug[row][col]);
                    maxRow = row;
                }
            }

            // 交换行
            double[] temp = aug[col];
            aug[col] = aug[maxRow];
            aug[maxRow] = temp;

            // 如果主元为零（或接近零），矩阵奇异
            if (Math.abs(aug[col][col]) < 1e-12) {
                // 添加小的正则化项
                aug[col][col] = 1e-12;
            }

            // 消元
            for (int row = col + 1; row < n; row++) {
                double factor = aug[row][col] / aug[col][col];
                for (int j = col; j <= n; j++) {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }

        // 回代求解
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = aug[i][n];
            for (int j = i + 1; j < n; j++) {
                sum -= aug[i][j] * x[j];
            }
            x[i] = sum / aug[i][i];
        }
        return x;
    }

    /**
     * 计算两个向量的点积。
     */
    private double dot(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * 检查模型是否已训练。
     */
    private void checkTrained() {
        if (!trained) {
            throw new IllegalStateException("模型尚未训练，请先调用fit()方法");
        }
    }

    /**
     * 岭回归的构建器。
     *
     * <p>示例：</p>
     * <pre>{@code
     * RidgeRegression model = new RidgeRegression.Builder()
     *     .lambda(0.5)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 正则化系数，默认1.0 */
        private double lambda = 1.0;

        /**
         * 设置L2正则化系数。
         *
         * @param lambda 正则化系数，必须 >= 0
         * @return 当前构建器实例
         */
        public Builder lambda(double lambda) {
            if (lambda < 0) {
                throw new IllegalArgumentException("正则化系数不能为负，当前值：" + lambda);
            }
            this.lambda = lambda;
            return this;
        }

        /**
         * 构建岭回归实例。
         *
         * @return 配置好的RidgeRegression实例
         */
        public RidgeRegression build() {
            return new RidgeRegression(this);
        }
    }
}
