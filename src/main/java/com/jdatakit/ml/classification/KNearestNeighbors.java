package com.jdatakit.ml.classification;

import com.jdatakit.ml.Model;

import java.util.*;

/**
 * K近邻分类器（K-Nearest Neighbors, KNN）。
 * <p>
 * 基于实例的学习算法，通过计算待预测样本与训练集中所有样本的距离，
 * 找到最近的K个邻居，采用多数投票法确定分类结果。
 * </p>
 *
 * <h3>算法原理：</h3>
 * <ul>
 *   <li>给定待预测样本x，计算x与所有训练样本的距离</li>
 *   <li>选择距离最近的K个训练样本</li>
 *   <li>分类：对K个邻居的标签进行多数投票</li>
 *   <li>概率预测：返回各类别在K个邻居中的比例</li>
 * </ul>
 *
 * <h3>支持的距离度量：</h3>
 * <ul>
 *   <li>欧氏距离（Euclidean）：√Σ(x_i - y_i)²</li>
 *   <li>曼哈顿距离（Manhattan）：Σ|x_i - y_i|</li>
 *   <li>闵可夫斯基距离（Minkowski）：(Σ|x_i - y_i|^p)^(1/p)</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * KNearestNeighbors knn = new KNearestNeighbors.Builder()
 *     .k(5)
 *     .distanceMetric(DistanceMetric.EUCLIDEAN)
 *     .build();
 * knn.fit(X_train, y_train);
 * double[] predictions = knn.predict(X_test);
 * double[] probabilities = knn.predictProba(X_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class KNearestNeighbors implements Model {

    /** 距离度量枚举 */
    public enum DistanceMetric {
        /** 欧氏距离 */
        EUCLIDEAN,
        /** 曼哈顿距离 */
        MANHATTAN,
        /** 闵可夫斯基距离 */
        MINKOWSKI
    }

    /** 近邻数量K */
    private final int k;

    /** 距离度量方式 */
    private final DistanceMetric distanceMetric;

    /** 闵可夫斯基距离的p参数 */
    private final double minkowskiP;

    /** 训练数据特征矩阵 */
    private double[][] trainX;

    /** 训练数据标签向量 */
    private double[] trainY;

    /** 所有唯一类别标签（排序后） */
    private double[] uniqueLabels;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造KNN分类器。
     *
     * @param builder 构建器实例
     */
    private KNearestNeighbors(Builder builder) {
        this.k = builder.k;
        this.distanceMetric = builder.distanceMetric;
        this.minkowskiP = builder.minkowskiP;
        this.trained = false;
    }

    /**
     * 训练KNN模型（存储训练数据）。
     * <p>
     * KNN是惰性学习算法，fit方法仅存储训练数据，不进行显式训练过程。
     * </p>
     *
     * @param X 特征矩阵，每行一个样本
     * @param y 标签向量
     */
    @Override
    public void fit(double[][] X, double[] y) {
        if (X == null || y == null) {
            throw new IllegalArgumentException("输入数据不能为null");
        }
        if (X.length != y.length) {
            throw new IllegalArgumentException("特征矩阵行数必须与标签向量长度一致");
        }
        if (X.length < k) {
            throw new IllegalArgumentException("训练样本数(" + X.length + ")不能小于K值(" + k + ")");
        }

        // 存储训练数据（防御性拷贝）
        this.trainX = new double[X.length][];
        for (int i = 0; i < X.length; i++) {
            this.trainX[i] = X[i].clone();
        }
        this.trainY = y.clone();

        // 提取唯一标签并排序
        TreeSet<Double> labelSet = new TreeSet<>();
        for (double label : y) {
            labelSet.add(label);
        }
        this.uniqueLabels = new double[labelSet.size()];
        int idx = 0;
        for (Double label : labelSet) {
            this.uniqueLabels[idx++] = label;
        }

        this.trained = true;
    }

    /**
     * 对单个样本进行预测。
     *
     * @param x 特征向量
     * @return 预测的类别标签
     * @throws IllegalStateException 如果模型尚未训练
     */
    @Override
    public double predict(double[] x) {
        checkTrained();
        // 使用优先队列找到K个最近邻
        PriorityQueue<int[]> neighbors = findKNearest(x);
        // 多数投票
        return majorityVote(neighbors);
    }

    /**
     * 对多个样本进行批量预测。
     *
     * @param X 特征矩阵
     * @return 预测标签数组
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
     * 预测单个样本属于各类别的概率。
     * <p>
     * 返回的数组中每个元素对应 {@link #uniqueLabels} 中对应位置类别的概率。
     * </p>
     *
     * @param x 特征向量
     * @return 各类别概率数组，长度等于类别数
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[] predictProba(double[] x) {
        checkTrained();
        PriorityQueue<int[]> neighbors = findKNearest(x);
        double[] probas = new double[uniqueLabels.length];

        // 统计K个邻居中各类别的数量
        int count = 0;
        for (int[] neighbor : neighbors) {
            int labelIdx = indexOfLabel(trainY[neighbor[0]]);
            probas[labelIdx]++;
            count++;
        }

        // 归一化为概率
        for (int i = 0; i < probas.length; i++) {
            probas[i] /= count;
        }
        return probas;
    }

    /**
     * 批量预测多个样本属于各类别的概率。
     *
     * @param X 特征矩阵
     * @return 概率矩阵，每行对应一个样本的各类别概率
     */
    public double[][] predictProba(double[][] X) {
        checkTrained();
        double[][] probas = new double[X.length][uniqueLabels.length];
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
     * 获取唯一类别标签数组的副本。
     *
     * @return 排序后的类别标签数组
     */
    public double[] getUniqueLabels() {
        return uniqueLabels.clone();
    }

    /**
     * 使用优先队列找到K个最近邻。
     * <p>
     * 使用最大堆维护K个距离最小的邻居。堆顶是当前K个邻居中距离最大的。
     * </p>
     *
     * @param x 待预测样本的特征向量
     * @return 最近邻队列，每个元素为 [训练样本索引, 无用值]
     */
    private PriorityQueue<int[]> findKNearest(double[] x) {
        // 最大堆：按距离降序排列，方便替换最远的邻居
        PriorityQueue<int[]> maxHeap = new PriorityQueue<>(
                (a, b) -> Double.compare(
                        computeDistance(x, trainX[b[0]]),
                        computeDistance(x, trainX[a[0]])
                )
        );

        for (int i = 0; i < trainX.length; i++) {
            if (maxHeap.size() < k) {
                maxHeap.offer(new int[]{i});
            } else {
                // 如果当前样本比堆顶（最远邻居）更近，则替换
                double currentDist = computeDistance(x, trainX[i]);
                double farthestDist = computeDistance(x, trainX[maxHeap.peek()[0]]);
                if (currentDist < farthestDist) {
                    maxHeap.poll();
                    maxHeap.offer(new int[]{i});
                }
            }
        }
        return maxHeap;
    }

    /**
     * 对K个邻居进行多数投票。
     *
     * @param neighbors K个最近邻
     * @return 得票最多的类别标签
     */
    private double majorityVote(PriorityQueue<int[]> neighbors) {
        Map<Double, Integer> voteCount = new HashMap<>();
        for (int[] neighbor : neighbors) {
            double label = trainY[neighbor[0]];
            voteCount.merge(label, 1, Integer::sum);
        }

        // 找到票数最多的类别
        double bestLabel = -1;
        int maxVotes = -1;
        for (Map.Entry<Double, Integer> entry : voteCount.entrySet()) {
            if (entry.getValue() > maxVotes) {
                maxVotes = entry.getValue();
                bestLabel = entry.getKey();
            }
        }
        return bestLabel;
    }

    /**
     * 根据配置的距离度量方式计算两个样本之间的距离。
     *
     * @param a 第一个样本
     * @param b 第二个样本
     * @return 距离值
     */
    private double computeDistance(double[] a, double[] b) {
        switch (distanceMetric) {
            case EUCLIDEAN:
                return euclideanDistance(a, b);
            case MANHATTAN:
                return manhattanDistance(a, b);
            case MINKOWSKI:
                return minkowskiDistance(a, b, minkowskiP);
            default:
                return euclideanDistance(a, b);
        }
    }

    /**
     * 计算欧氏距离。
     *
     * @param a 向量a
     * @param b 向量b
     * @return 欧氏距离
     */
    private double euclideanDistance(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }

    /**
     * 计算曼哈顿距离。
     *
     * @param a 向量a
     * @param b 向量b
     * @return 曼哈顿距离
     */
    private double manhattanDistance(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    /**
     * 计算闵可夫斯基距离。
     *
     * @param a 向量a
     * @param b 向量b
     * @param p 闵可夫斯基距离的阶数
     * @return 闵可夫斯基距离
     */
    private double minkowskiDistance(double[] a, double[] b, double p) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += Math.pow(Math.abs(a[i] - b[i]), p);
        }
        return Math.pow(sum, 1.0 / p);
    }

    /**
     * 查找标签在唯一标签数组中的索引。
     *
     * @param label 标签值
     * @return 索引位置
     */
    private int indexOfLabel(double label) {
        for (int i = 0; i < uniqueLabels.length; i++) {
            if (Double.compare(uniqueLabels[i], label) == 0) {
                return i;
            }
        }
        return -1;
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
     * KNN分类器的构建器。
     * <p>
     * 提供流式API配置K值和距离度量方式。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * KNearestNeighbors knn = new KNearestNeighbors.Builder()
     *     .k(3)
     *     .distanceMetric(DistanceMetric.MANHATTAN)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 近邻数量K，默认5 */
        private int k = 5;

        /** 距离度量方式，默认欧氏距离 */
        private DistanceMetric distanceMetric = DistanceMetric.EUCLIDEAN;

        /** 闵可夫斯基距离的p参数，默认2（等同于欧氏距离） */
        private double minkowskiP = 2.0;

        /**
         * 设置近邻数量K。
         *
         * @param k 近邻数量，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果k <= 0
         */
        public Builder k(int k) {
            if (k <= 0) {
                throw new IllegalArgumentException("K值必须大于0，当前值：" + k);
            }
            this.k = k;
            return this;
        }

        /**
         * 设置距离度量方式。
         *
         * @param metric 距离度量枚举值，不能为null
         * @return 当前构建器实例
         */
        public Builder distanceMetric(DistanceMetric metric) {
            if (metric == null) {
                throw new IllegalArgumentException("距离度量方式不能为null");
            }
            this.distanceMetric = metric;
            return this;
        }

        /**
         * 设置闵可夫斯基距离的p参数。
         *
         * @param p 阶数参数，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果p <= 0
         */
        public Builder minkowskiP(double p) {
            if (p <= 0) {
                throw new IllegalArgumentException("闵可夫斯基p参数必须大于0，当前值：" + p);
            }
            this.minkowskiP = p;
            return this;
        }

        /**
         * 构建KNN分类器实例。
         *
         * @return 配置好的KNearestNeighbors实例
         */
        public KNearestNeighbors build() {
            return new KNearestNeighbors(this);
        }
    }
}
