package com.jdatakit.ml.regression;

import com.jdatakit.ml.Model;

/**
 * LASSO回归（Least Absolute Shrinkage and Selection Operator，L1正则化线性回归）。
 * <p>
 * 在最小二乘法基础上加入L1正则化项，使用坐标下降法求解。L1正则化能够产生
 * 稀疏解（部分系数为零），因此兼具特征选择功能。
 * </p>
 *
 * <h3>数学原理：</h3>
 * <ul>
 *   <li>损失函数：L = (1/2n) ||y - Xw||² + λ Σ|w_j|</li>
 *   <li>坐标下降法：每次优化一个维度，固定其他维度</li>
 *   <li>软阈值函数：w_j = sign(z) * max(0, |z| - λ)，其中 z = (1/n) Σ x_j(y - 预测残差)</li>
 *   <li>L1正则化产生稀疏解，可用于特征选择</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * LassoRegression lasso = new LassoRegression.Builder()
 *     .lambda(0.1)
 *     .maxIterations(1000)
 *     .tolerance(1e-6)
 *     .build();
 * lasso.fit(X_train, y_train);
 * double[] coefficients = lasso.getCoefficients();
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class LassoRegression implements Model {

    /** L1正则化系数 */
    private final double lambda;

    /** 最大迭代次数 */
    private final int maxIterations;

    /** 收敛容差 */
    private final double tolerance;

    /** 回归系数 */
    private double[] coefficients;

    /** 截距 */
    private double intercept;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造LASSO回归。
     *
     * @param builder 构建器实例
     */
    private LassoRegression(Builder builder) {
        this.lambda = builder.lambda;
        this.maxIterations = builder.maxIterations;
        this.tolerance = builder.tolerance;
        this.trained = false;
    }

    /**
     * 训练LASSO回归模型。
     * <p>
     * 使用坐标下降法迭代优化每个维度的系数。每次更新一个系数，
     * 使用软阈值函数处理L1正则化项。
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

        // 数据中心化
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

        // 构建中心化数据
        double[][] Xc = new double[n][p];
        double[] yc = new double[n];
        for (int i = 0; i < n; i++) {
            yc[i] = y[i] - yMean;
            for (int j = 0; j < p; j++) {
                Xc[i][j] = X[i][j] - xMean[j];
            }
        }

        // 初始化系数
        this.coefficients = new double[p];

        // 预计算每列的平方和（用于坐标下降更新公式的分母）
        double[] colNormSq = new double[p];
        for (int j = 0; j < p; j++) {
            double sum = 0;
            for (int i = 0; i < n; i++) {
                sum += Xc[i][j] * Xc[i][j];
            }
            colNormSq[j] = sum;
        }

        // 计算残差 r = y - X*w（初始时w=0，所以r=y）
        double[] residual = yc.clone();

        // 坐标下降迭代
        for (int iter = 0; iter < maxIterations; iter++) {
            double maxChange = 0;

            for (int j = 0; j < p; j++) {
                // 计算 z_j = (1/n) * X_j' * r + w_j
                double rho = 0;
                for (int i = 0; i < n; i++) {
                    rho += Xc[i][j] * residual[i];
                }
                rho = rho / n + coefficients[j] * colNormSq[j] / n;

                // 软阈值函数更新
                double oldWj = coefficients[j];
                double newWj;
                double lambdaNorm = lambda; // 标准化后的lambda

                if (rho > lambdaNorm) {
                    newWj = (rho - lambdaNorm) / (colNormSq[j] / n);
                } else if (rho < -lambdaNorm) {
                    newWj = (rho + lambdaNorm) / (colNormSq[j] / n);
                } else {
                    newWj = 0.0;
                }

                // 更新残差
                if (Double.compare(oldWj, newWj) != 0) {
                    double diff = newWj - oldWj;
                    for (int i = 0; i < n; i++) {
                        residual[i] -= Xc[i][j] * diff;
                    }
                    coefficients[j] = newWj;
                }

                maxChange = Math.max(maxChange, Math.abs(newWj - oldWj));
            }

            // 收敛检查
            if (maxChange < tolerance) {
                break;
            }
        }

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
     * <p>
     * LASSO回归的系数中可能包含零值，这对应被"选中"的特征。
     * </p>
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
     * 获取被选择的特征（非零系数对应的特征）索引。
     *
     * @return 被选中特征的索引数组
     * @throws IllegalStateException 如果模型尚未训练
     */
    public int[] getSelectedFeatures() {
        checkTrained();
        int count = 0;
        for (double c : coefficients) {
            if (Math.abs(c) > 1e-10) {
                count++;
            }
        }
        int[] selected = new int[count];
        int idx = 0;
        for (int j = 0; j < coefficients.length; j++) {
            if (Math.abs(coefficients[j]) > 1e-10) {
                selected[idx++] = j;
            }
        }
        return selected;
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
     * LASSO回归的构建器。
     *
     * <p>示例：</p>
     * <pre>{@code
     * LassoRegression model = new LassoRegression.Builder()
     *     .lambda(0.05)
     *     .maxIterations(2000)
     *     .tolerance(1e-8)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** L1正则化系数，默认0.1 */
        private double lambda = 0.1;

        /** 最大迭代次数，默认1000 */
        private int maxIterations = 1000;

        /** 收敛容差，默认1e-6 */
        private double tolerance = 1e-6;

        /**
         * 设置L1正则化系数。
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
         * 设置最大迭代次数。
         *
         * @param maxIterations 最大迭代次数，必须大于0
         * @return 当前构建器实例
         */
        public Builder maxIterations(int maxIterations) {
            if (maxIterations <= 0) {
                throw new IllegalArgumentException("最大迭代次数必须大于0，当前值：" + maxIterations);
            }
            this.maxIterations = maxIterations;
            return this;
        }

        /**
         * 设置收敛容差。
         *
         * @param tolerance 容差值，必须大于0
         * @return 当前构建器实例
         */
        public Builder tolerance(double tolerance) {
            if (tolerance <= 0) {
                throw new IllegalArgumentException("容差必须大于0，当前值：" + tolerance);
            }
            this.tolerance = tolerance;
            return this;
        }

        /**
         * 构建LASSO回归实例。
         *
         * @return 配置好的LassoRegression实例
         */
        public LassoRegression build() {
            return new LassoRegression(this);
        }
    }
}
