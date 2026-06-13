package com.jdatakit.ml.regression;

import com.jdatakit.ml.Model;

/**
 * 机器学习版线性回归（梯度下降优化）。
 * <p>
 * 使用梯度下降法求解线性回归参数，支持L2正则化。与解析解（正规方程）不同，
 * 梯度下降法适用于大规模数据集，且支持在线学习。
 * </p>
 *
 * <h3>数学原理：</h3>
 * <ul>
 *   <li>模型：y = w·x + b</li>
 *   <li>损失函数：L = (1/2n) Σ(y - ŷ)² + (λ/2)||w||²</li>
 *   <li>梯度更新：w -= lr * (∂L/∂w)，b -= lr * (∂L/∂b)</li>
 *   <li>权重梯度：∂L/∂w = -(1/n) Σ(y - ŷ)·x + λw</li>
 *   <li>偏置梯度：∂L/∂b = -(1/n) Σ(y - ŷ)</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * LinearRegressionML model = new LinearRegressionML.Builder()
 *     .learningRate(0.001)
 *     .maxIterations(5000)
 *     .regularization(0.01)
 *     .build();
 * model.fit(X_train, y_train);
 * double[] coefficients = model.getCoefficients();
 * double intercept = model.getIntercept();
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class LinearRegressionML implements Model {

    /** 学习率 */
    private final double learningRate;

    /** 最大迭代次数 */
    private final int maxIterations;

    /** L2正则化系数 */
    private final double lambda;

    /** 模型权重（系数）向量 */
    private double[] coefficients;

    /** 模型截距 */
    private double intercept;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造线性回归模型。
     *
     * @param builder 构建器实例
     */
    private LinearRegressionML(Builder builder) {
        this.learningRate = builder.learningRate;
        this.maxIterations = builder.maxIterations;
        this.lambda = builder.lambda;
        this.trained = false;
    }

    /**
     * 训练线性回归模型。
     * <p>
     * 使用梯度下降法迭代优化权重和截距。支持特征标准化以加速收敛。
     * </p>
     *
     * @param X 特征矩阵，每行一个样本
     * @param y 目标值向量
     * @throws IllegalArgumentException 如果维度不匹配
     */
    @Override
    public void fit(double[][] X, double[] y) {
        if (X == null || y == null) {
            throw new IllegalArgumentException("输入数据不能为null");
        }
        if (X.length != y.length) {
            throw new IllegalArgumentException("特征矩阵行数必须与标签向量长度一致");
        }
        if (X.length == 0) {
            throw new IllegalArgumentException("输入数据不能为空");
        }

        int nSamples = X.length;
        int nFeatures = X[0].length;

        // 初始化参数
        this.coefficients = new double[nFeatures];
        this.intercept = 0.0;

        // 梯度下降迭代
        for (int iter = 0; iter < maxIterations; iter++) {
            double[] dw = new double[nFeatures];
            double db = 0.0;

            // 计算所有样本的梯度
            for (int i = 0; i < nSamples; i++) {
                double predicted = dot(coefficients, X[i]) + intercept;
                double error = predicted - y[i];

                // 累加权重梯度
                for (int j = 0; j < nFeatures; j++) {
                    dw[j] += error * X[i][j];
                }
                db += error;
            }

            // 平均梯度 + L2正则化项
            for (int j = 0; j < nFeatures; j++) {
                dw[j] = dw[j] / nSamples + lambda * coefficients[j];
            }
            db /= nSamples;

            // 更新参数
            for (int j = 0; j < nFeatures; j++) {
                coefficients[j] -= learningRate * dw[j];
            }
            intercept -= learningRate * db;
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
     * 计算模型在给定数据集上的R²决定系数。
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
     * 获取模型回归系数（权重向量）的副本。
     *
     * @return 系数数组的防御性拷贝
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[] getCoefficients() {
        checkTrained();
        return coefficients.clone();
    }

    /**
     * 获取模型截距（偏置项）。
     *
     * @return 截距值
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double getIntercept() {
        checkTrained();
        return intercept;
    }

    /**
     * 计算两个向量的点积。
     *
     * @param a 向量a
     * @param b 向量b
     * @return 点积结果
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
     *
     * @throws IllegalStateException 如果模型尚未训练
     */
    private void checkTrained() {
        if (!trained) {
            throw new IllegalStateException("模型尚未训练，请先调用fit()方法");
        }
    }

    /**
     * 线性回归模型的构建器。
     *
     * <p>示例：</p>
     * <pre>{@code
     * LinearRegressionML model = new LinearRegressionML.Builder()
     *     .learningRate(0.01)
     *     .maxIterations(10000)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 学习率，默认0.01 */
        private double learningRate = 0.01;

        /** 最大迭代次数，默认5000 */
        private int maxIterations = 5000;

        /** L2正则化系数，默认0 */
        private double lambda = 0.0;

        /**
         * 设置学习率。
         *
         * @param learningRate 学习率，必须大于0
         * @return 当前构建器实例
         */
        public Builder learningRate(double learningRate) {
            if (learningRate <= 0) {
                throw new IllegalArgumentException("学习率必须大于0，当前值：" + learningRate);
            }
            this.learningRate = learningRate;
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
         * 设置L2正则化系数。
         *
         * @param lambda 正则化系数，必须 >= 0
         * @return 当前构建器实例
         */
        public Builder regularization(double lambda) {
            if (lambda < 0) {
                throw new IllegalArgumentException("正则化系数不能为负，当前值：" + lambda);
            }
            this.lambda = lambda;
            return this;
        }

        /**
         * 构建线性回归模型实例。
         *
         * @return 配置好的LinearRegressionML实例
         */
        public LinearRegressionML build() {
            return new LinearRegressionML(this);
        }
    }
}
