package com.jdatakit.ml.classification;

import com.jdatakit.ml.Model;

import java.util.*;

/**
 * 决策树分类器。
 * <p>
 * 基于CART（Classification and Regression Trees）算法实现，使用基尼不纯度（Gini Impurity）
 * 作为分裂准则。通过递归地选择最优特征和阈值进行分裂，构建二叉决策树。
 * </p>
 *
 * <h3>算法原理：</h3>
 * <ul>
 *   <li>基尼不纯度：Gini(t) = 1 - Σ p(i|t)²，衡量节点的纯度</li>
 *   <li>信息增益：ΔGini = Gini(parent) - (n_left/n)*Gini(left) - (n_right/n)*Gini(right)</li>
 *   <li>选择使信息增益最大的特征和阈值进行分裂</li>
 *   <li>满足停止条件时，节点成为叶子节点，预测为多数类</li>
 * </ul>
 *
 * <h3>停止条件：</h3>
 * <ul>
 *   <li>达到最大深度 maxDepth</li>
 *   <li>节点样本数小于 minSamplesSplit</li>
 *   <li>分裂后子节点样本数小于 minSamplesLeaf</li>
 *   <li>节点中所有样本属于同一类别</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * DecisionTree tree = new DecisionTree.Builder()
 *     .maxDepth(10)
 *     .minSamplesSplit(5)
 *     .minSamplesLeaf(2)
 *     .build();
 * tree.fit(X_train, y_train);
 * double[] predictions = tree.predict(X_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class DecisionTree implements Model {

    /**
     * 决策树节点内部类。
     * <p>
     * 每个节点要么是叶子节点（包含预测值），要么是分裂节点（包含特征索引和阈值）。
     * </p>
     */
    public static class TreeNode {

        /** 分裂特征的索引（仅分裂节点有效） */
        private final int feature;

        /** 分裂阈值（仅分裂节点有效） */
        private final double threshold;

        /** 左子节点（特征值 <= 阈值时走左子树） */
        private final TreeNode left;

        /** 右子节点（特征值 > 阈值时走右子树） */
        private final TreeNode right;

        /** 叶子节点的预测类别（仅叶子节点有效） */
        private final double prediction;

        /** 是否为叶子节点 */
        private final boolean isLeaf;

        /**
         * 构造叶子节点。
         *
         * @param prediction 叶子节点的预测类别值
         */
        TreeNode(double prediction) {
            this.isLeaf = true;
            this.prediction = prediction;
            this.feature = -1;
            this.threshold = 0;
            this.left = null;
            this.right = null;
        }

        /**
         * 构造分裂节点。
         *
         * @param feature   分裂特征索引
         * @param threshold 分裂阈值
         * @param left      左子节点
         * @param right     右子节点
         */
        TreeNode(int feature, double threshold, TreeNode left, TreeNode right) {
            this.isLeaf = false;
            this.feature = feature;
            this.threshold = threshold;
            this.left = left;
            this.right = right;
            this.prediction = 0;
        }

        /**
         * 获取分裂特征索引。
         *
         * @return 特征索引，叶子节点返回-1
         */
        public int getFeature() {
            return feature;
        }

        /**
         * 获取分裂阈值。
         *
         * @return 阈值，叶子节点返回0
         */
        public double getThreshold() {
            return threshold;
        }

        /**
         * 获取左子节点。
         *
         * @return 左子节点，叶子节点返回null
         */
        public TreeNode getLeft() {
            return left;
        }

        /**
         * 获取右子节点。
         *
         * @return 右子节点，叶子节点返回null
         */
        public TreeNode getRight() {
            return right;
        }

        /**
         * 获取叶子节点的预测值。
         *
         * @return 预测类别值
         */
        public double getPrediction() {
            return prediction;
        }

        /**
         * 判断是否为叶子节点。
         *
         * @return 如果是叶子节点返回true
         */
        public boolean isLeaf() {
            return isLeaf;
        }
    }

    /** 最大树深度 */
    private final int maxDepth;

    /** 分裂所需最小样本数 */
    private final int minSamplesSplit;

    /** 叶子节点最小样本数 */
    private final int minSamplesLeaf;

    /** 决策树根节点 */
    private TreeNode root;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造决策树。
     *
     * @param builder 构建器实例
     */
    private DecisionTree(Builder builder) {
        this.maxDepth = builder.maxDepth;
        this.minSamplesSplit = builder.minSamplesSplit;
        this.minSamplesLeaf = builder.minSamplesLeaf;
        this.trained = false;
    }

    /**
     * 训练决策树模型。
     * <p>
     * 递归地选择最优分裂特征和阈值，构建完整的决策树。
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

        // 创建索引数组用于追踪样本
        int[] indices = new int[X.length];
        for (int i = 0; i < X.length; i++) {
            indices[i] = i;
        }

        // 从根节点开始递归构建树
        this.root = buildTree(X, y, indices, 0);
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
        return traverseTree(root, x);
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
     * 获取决策树根节点。
     *
     * @return 根节点
     * @throws IllegalStateException 如果模型尚未训练
     */
    public TreeNode getRoot() {
        checkTrained();
        return root;
    }

    /**
     * 获取决策树的深度。
     *
     * @return 树的最大深度
     * @throws IllegalStateException 如果模型尚未训练
     */
    public int getTreeDepth() {
        checkTrained();
        return computeDepth(root);
    }

    /**
     * 递归构建决策树。
     *
     * @param X        特征矩阵
     * @param y        标签向量
     * @param indices  当前节点包含的样本索引
     * @param depth    当前深度
     * @return 构建好的树节点
     */
    private TreeNode buildTree(double[][] X, double[] y, int[] indices, int depth) {
        int nSamples = indices.length;

        // 停止条件：节点纯（所有样本同一类别）
        if (isPure(y, indices)) {
            return new TreeNode(y[indices[0]]);
        }

        // 停止条件：达到最大深度
        if (depth >= maxDepth) {
            return new TreeNode(majorityClass(y, indices));
        }

        // 停止条件：样本数不足
        if (nSamples < minSamplesSplit) {
            return new TreeNode(majorityClass(y, indices));
        }

        // 寻找最优分裂
        int bestFeature = -1;
        double bestThreshold = 0;
        double bestGini = Double.MAX_VALUE;
        int[] bestLeftIndices = null;
        int[] bestRightIndices = null;

        int nFeatures = X[0].length;

        for (int feature = 0; feature < nFeatures; feature++) {
            // 获取该特征的所有唯一值作为候选阈值
            double[] values = new double[nSamples];
            for (int i = 0; i < nSamples; i++) {
                values[i] = X[indices[i]][feature];
            }
            Arrays.sort(values);

            // 尝试每个唯一值作为阈值
            for (int i = 0; i < nSamples - 1; i++) {
                if (Double.compare(values[i], values[i + 1]) == 0) {
                    continue; // 跳过重复值
                }
                double threshold = (values[i] + values[i + 1]) / 2.0;

                // 分裂样本
                int[] leftIdx = new int[nSamples];
                int[] rightIdx = new int[nSamples];
                int leftCount = 0, rightCount = 0;

                for (int j = 0; j < nSamples; j++) {
                    if (X[indices[j]][feature] <= threshold) {
                        leftIdx[leftCount++] = indices[j];
                    } else {
                        rightIdx[rightCount++] = indices[j];
                    }
                }

                // 检查最小叶子样本约束
                if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) {
                    continue;
                }

                // 计算分裂后的基尼不纯度
                double gini = weightedGini(y, leftIdx, leftCount, rightIdx, rightCount);

                if (gini < bestGini) {
                    bestGini = gini;
                    bestFeature = feature;
                    bestThreshold = threshold;
                    bestLeftIndices = Arrays.copyOf(leftIdx, leftCount);
                    bestRightIndices = Arrays.copyOf(rightIdx, rightCount);
                }
            }
        }

        // 如果找不到有效分裂，返回叶子节点
        if (bestFeature == -1) {
            return new TreeNode(majorityClass(y, indices));
        }

        // 递归构建子树
        TreeNode left = buildTree(X, y, bestLeftIndices, depth + 1);
        TreeNode right = buildTree(X, y, bestRightIndices, depth + 1);

        return new TreeNode(bestFeature, bestThreshold, left, right);
    }

    /**
     * 沿着决策树遍历，找到叶子节点的预测值。
     *
     * @param node 当前节点
     * @param x    样本特征向量
     * @return 预测类别
     */
    private double traverseTree(TreeNode node, double[] x) {
        if (node.isLeaf()) {
            return node.getPrediction();
        }
        if (x[node.getFeature()] <= node.getThreshold()) {
            return traverseTree(node.getLeft(), x);
        } else {
            return traverseTree(node.getRight(), x);
        }
    }

    /**
     * 判断节点是否纯（所有样本属于同一类别）。
     *
     * @param y       标签向量
     * @param indices 样本索引
     * @return 如果纯则返回true
     */
    private boolean isPure(double[] y, int[] indices) {
        double firstLabel = y[indices[0]];
        for (int i = 1; i < indices.length; i++) {
            if (Double.compare(y[indices[i]], firstLabel) != 0) {
                return false;
            }
        }
        return true;
    }

    /**
     * 找到多数类（出现次数最多的类别）。
     *
     * @param y       标签向量
     * @param indices 样本索引
     * @return 多数类标签
     */
    private double majorityClass(double[] y, int[] indices) {
        Map<Double, Integer> count = new HashMap<>();
        for (int idx : indices) {
            count.merge(y[idx], 1, Integer::sum);
        }
        double bestLabel = y[indices[0]];
        int maxCount = 0;
        for (Map.Entry<Double, Integer> entry : count.entrySet()) {
            if (entry.getValue() > maxCount) {
                maxCount = entry.getValue();
                bestLabel = entry.getKey();
            }
        }
        return bestLabel;
    }

    /**
     * 计算加权基尼不纯度。
     *
     * @param y          标签向量
     * @param leftIdx    左子集索引
     * @param leftCount  左子集大小
     * @param rightIdx   右子集索引
     * @param rightCount 右子集大小
     * @return 加权基尼不纯度
     */
    private double weightedGini(double[] y, int[] leftIdx, int leftCount,
                                 int[] rightIdx, int rightCount) {
        int total = leftCount + rightCount;
        double leftGini = giniImpurity(y, leftIdx, leftCount);
        double rightGini = giniImpurity(y, rightIdx, rightCount);
        return (leftCount * leftGini + rightCount * rightGini) / total;
    }

    /**
     * 计算基尼不纯度。
     * <p>
     * Gini = 1 - Σ p_i²
     * </p>
     *
     * @param y       标签向量
     * @param indices 样本索引
     * @param count   有效索引数量
     * @return 基尼不纯度值
     */
    private double giniImpurity(double[] y, int[] indices, int count) {
        if (count == 0) return 0.0;
        Map<Double, Integer> freq = new HashMap<>();
        for (int i = 0; i < count; i++) {
            freq.merge(y[indices[i]], 1, Integer::sum);
        }
        double gini = 1.0;
        for (int c : freq.values()) {
            double p = (double) c / count;
            gini -= p * p;
        }
        return gini;
    }

    /**
     * 计算树的深度。
     *
     * @param node 当前节点
     * @return 以该节点为根的子树深度
     */
    private int computeDepth(TreeNode node) {
        if (node == null || node.isLeaf()) {
            return 0;
        }
        return 1 + Math.max(computeDepth(node.getLeft()), computeDepth(node.getRight()));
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
     * 决策树分类器的构建器。
     * <p>
     * 提供流式API配置树的超参数。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * DecisionTree tree = new DecisionTree.Builder()
     *     .maxDepth(15)
     *     .minSamplesSplit(10)
     *     .minSamplesLeaf(5)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 最大树深度，默认不限制 */
        private int maxDepth = Integer.MAX_VALUE;

        /** 分裂所需最小样本数，默认2 */
        private int minSamplesSplit = 2;

        /** 叶子节点最小样本数，默认1 */
        private int minSamplesLeaf = 1;

        /**
         * 设置最大树深度。
         *
         * @param maxDepth 最大深度，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果maxDepth <= 0
         */
        public Builder maxDepth(int maxDepth) {
            if (maxDepth <= 0) {
                throw new IllegalArgumentException("最大深度必须大于0，当前值：" + maxDepth);
            }
            this.maxDepth = maxDepth;
            return this;
        }

        /**
         * 设置分裂所需最小样本数。
         *
         * @param minSamplesSplit 最小样本数，必须大于1
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果值 < 2
         */
        public Builder minSamplesSplit(int minSamplesSplit) {
            if (minSamplesSplit < 2) {
                throw new IllegalArgumentException("最小分裂样本数必须 >= 2，当前值：" + minSamplesSplit);
            }
            this.minSamplesSplit = minSamplesSplit;
            return this;
        }

        /**
         * 设置叶子节点最小样本数。
         *
         * @param minSamplesLeaf 最小样本数，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果值 <= 0
         */
        public Builder minSamplesLeaf(int minSamplesLeaf) {
            if (minSamplesLeaf <= 0) {
                throw new IllegalArgumentException("最小叶子样本数必须大于0，当前值：" + minSamplesLeaf);
            }
            this.minSamplesLeaf = minSamplesLeaf;
            return this;
        }

        /**
         * 构建决策树分类器实例。
         *
         * @return 配置好的DecisionTree实例
         */
        public DecisionTree build() {
            return new DecisionTree(this);
        }
    }
}
