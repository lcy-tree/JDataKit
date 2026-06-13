package com.jdatakit.ml.classification;

import com.jdatakit.ml.Model;

/**
 * 逻辑回归二分类器。
 * <p>
 * 使用梯度下降法优化二元交叉熵损失函数，支持L2正则化防止过拟合。
 * 通过Sigmoid函数将线性组合映射到 [0, 1] 概率空间。
 * </p>
 *
 * <h3>数学原理：</h3>
 * <ul>
 *   <li>模型：P(y=1|x) = σ(w·x + b)，其中 σ(z) = 1/(1+e^(-z))</li>
 *   <li>损失函数：L = -(1/n) Σ[y·log(ŷ) + (1-y)·log(1-ŷ)] + (λ/2)||w||²</li>
 *   <li>梯度更新：w -= lr * ∂L/∂w，b -= lr * ∂L/∂b</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * LogisticRegression model = new LogisticRegression.Builder()
 *     .learningRate(0.01)
 *     .maxIterations(1000)
 *     .regularization(0.1)
 *     .build();
 * model.fit(X_train, y_train);
 * double[] probabilities = model.predictProba(X_test);
 * double accuracy = model.score(X_test, y_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class LogisticRegression implements Model {

    /** 学习率，控制梯度下降的步长 */
    private final double learningRate;

    /** 最大迭代次数 */
    private final int maxIterations;

    /** L2正则化系数（lambda） */
    private final double lambda;

    /** 模型权重向量 */
    private double[] weights;

    /** 模型偏置项 */
    private double bias;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造逻辑回归模型。
     *
     * @param builder 构建器实例
     */
    private LogisticRegression(Builder builder) {
        this.learningRate = builder.learningRate;
        this.maxIterations = builder.maxIterations;
        this.lambda = builder.lambda;
        this.trained = false;
    }

    /**
     * 训练逻辑回归模型。
     * <p>
     * 使用梯度下降法迭代优化权重和偏置，最小化交叉熵损失。
     * </p>
     *
     * @param X 特征矩阵，每行一个样本，每列一个特征
     * @param y 标签向量，值应为0或1
     * @throws IllegalArgumentException 如果X和y维度不匹配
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

        // 初始化权重和偏置为零
        this.weights = new double[nFeatures];
        this.bias = 0.0;

        // 梯度下降迭代优化
        for (int iter = 0; iter < maxIterations; iter++) {
            double[] dw = new double[nFeatures];
            double db = 0.0;

            // 计算所有样本的梯度
            for (int i = 0; i < nSamples; i++) {
                double z = dot(weights, X[i]) + bias;
                double predicted = sigmoid(z);
                double error = predicted - y[i];

                // 累加权重梯度
                for (int j = 0; j < nFeatures; j++) {
                    dw[j] += error * X[i][j];
                }
                db += error;
            }

            // 平均梯度 + L2正则化
            for (int j = 0; j < nFeatures; j++) {
                dw[j] = dw[j] / nSamples + lambda * weights[j];
            }
            db /= nSamples;

            // 更新参数
            for (int j = 0; j < nFeatures; j++) {
                weights[j] -= learningRate * dw[j];
            }
            bias -= learningRate * db;
        }
        this.trained = true;
    }

    /**
     * 对单个样本进行预测（返回类别标签）。
     *
     * @param x 特征向量
     * @return 预测标签（0.0或1.0）
     * @throws IllegalStateException 如果模型尚未训练
     */
    @Override
    public double predict(double[] x) {
        checkTrained();
        return sigmoid(dot(weights, x) + bias) >= 0.5 ? 1.0 : 0.0;
    }

    /**
     * 对多个样本进行批量预测（返回类别标签）。
     *
     * @param X 特征矩阵
     * @return 预测标签数组
     * @throws IllegalStateException 如果模型尚未训练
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
     * 预测单个样本属于正类的概率。
     *
     * @param x 特征向量
     * @return 正类概率，取值范围 [0, 1]
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double predictProba(double[] x) {
        checkTrained();
        return sigmoid(dot(weights, x) + bias);
    }

    /**
     * 批量预测多个样本属于正类的概率。
     *
     * @param X 特征矩阵
     * @return 概率数组，每个元素取值范围 [0, 1]
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[] predictProba(double[][] X) {
        checkTrained();
        double[] probas = new double[X.length];
        for (int i = 0; i < X.length; i++) {
            probas[i] = predictProba(X[i]);
        }
        return probas;
    }

    /**
     * 计算模型在给定数据集上的准确率。
     *
     * @param X 特征矩阵
     * @param y 真实标签
     * @return 准确率
     */
    @Override
    public double score(double[][] X, double[] y) {
        double[] preds = predict(X);
        int correct = 0;
        for (int i = 0; i < y.length; i++) {
            if (Double.compare(y[i], preds[i]) == 0) {
                correct++;
            }
        }
        return (double) correct / y.length;
    }

    /**
     * 获取模型权重向量的副本。
     *
     * @return 权重数组的防御性拷贝
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[] getWeights() {
        checkTrained();
        return weights.clone();
    }

    /**
     * 获取模型偏置项。
     *
     * @return 偏置值
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double getBias() {
        checkTrained();
        return bias;
    }

    /**
     * Sigmoid激活函数。
     * <p>
     * σ(z) = 1 / (1 + e^(-z))
     * </p>
     *
     * @param z 输入值
     * @return sigmoid输出，取值范围 (0, 1)
     */
    private double sigmoid(double z) {
        // 防止溢出：对大负数和大正数分别处理
        if (z >= 0) {
            return 1.0 / (1.0 + Math.exp(-z));
        } else {
            double expZ = Math.exp(z);
            return expZ / (1.0 + expZ);
        }
    }

    /**
     * 计算两个向量的点积。
     *
     * @param a 第一个向量
     * @param b 第二个向量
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
     * 逻辑回归模型的构建器。
     * <p>
     * 提供流式API配置模型超参数，所有参数均有合理默认值。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * LogisticRegression model = new LogisticRegression.Builder()
     *     .learningRate(0.01)
     *     .maxIterations(500)
     *     .regularization(0.01)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 学习率，默认0.01 */
        private double learningRate = 0.01;

        /** 最大迭代次数，默认1000 */
        private int maxIterations = 1000;

        /** L2正则化系数，默认0（不使用正则化） */
        private double lambda = 0.0;

        /**
         * 设置学习率。
         *
         * @param learningRate 学习率，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果学习率 <= 0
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
         * @throws IllegalArgumentException 如果迭代次数 <= 0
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
         * @throws IllegalArgumentException 如果lambda < 0
         */
        public Builder regularization(double lambda) {
            if (lambda < 0) {
                throw new IllegalArgumentException("正则化系数不能为负，当前值：" + lambda);
            }
            this.lambda = lambda;
            return this;
        }

        /**
         * 构建逻辑回归模型实例。
         *
         * @return 配置好的LogisticRegression实例
         */
        public LogisticRegression build() {
            return new LogisticRegression(this);
        }
    }
}
