package com.jdatakit.ml.classification;

import com.jdatakit.ml.Model;

import java.util.*;

/**
 * 随机森林分类器。
 * <p>
 * 集成学习算法，通过Bagging（Bootstrap Aggregating）和特征随机选择策略
 * 构建多棵决策树，最终使用多数投票法进行预测。
 * </p>
 *
 * <h3>算法原理：</h3>
 * <ul>
 *   <li>Bagging：从训练集中有放回地抽取n个样本构建每棵树的训练集</li>
 *   <li>特征随机选择：每次分裂时只考虑随机选取的maxFeatures个特征</li>
 *   <li>多数投票：最终预测为所有决策树投票最多的类别</li>
 *   <li>泛化能力：通过随机性降低方差，减少过拟合风险</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * RandomForest forest = new RandomForest.Builder()
 *     .nEstimators(100)
 *     .maxDepth(10)
 *     .maxFeatures(0)  // 0表示使用sqrt(nFeatures)
 *     .build();
 * forest.fit(X_train, y_train);
 * double[] predictions = forest.predict(X_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class RandomForest implements Model {

    /** 决策树数量 */
    private final int nEstimators;

    /** 每棵树的最大深度 */
    private final int maxDepth;

    /** 每次分裂考虑的最大特征数（0表示sqrt(nFeatures)） */
    private final int maxFeatures;

    /** 决策树集合 */
    private List<DecisionTree> trees;

    /** 训练时的特征数量 */
    private int nFeatures;

    /** 每棵树使用的特征索引集合 */
    private List<int[]> featureSubsets;

    /** 随机数生成器 */
    private final Random random;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造随机森林。
     *
     * @param builder 构建器实例
     */
    private RandomForest(Builder builder) {
        this.nEstimators = builder.nEstimators;
        this.maxDepth = builder.maxDepth;
        this.maxFeatures = builder.maxFeatures;
        this.random = new Random(builder.seed);
        this.trained = false;
    }

    /**
     * 训练随机森林模型。
     * <p>
     * 通过Bagging策略生成多棵决策树，每棵树使用不同的训练子集和特征子集。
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

        int nSamples = X.length;
        this.nFeatures = X[0].length;
        int actualMaxFeatures = this.maxFeatures > 0
                ? this.maxFeatures
                : (int) Math.ceil(Math.sqrt(nFeatures));

        this.trees = new ArrayList<>();
        this.featureSubsets = new ArrayList<>();

        for (int t = 0; t < nEstimators; t++) {
            // 1. Bagging：有放回抽样生成训练子集
            int[] sampleIndices = bootstrapSample(nSamples);
            double[][] XSub = new double[nSamples][];
            double[] ySub = new double[nSamples];
            for (int i = 0; i < nSamples; i++) {
                XSub[i] = X[sampleIndices[i]];
                ySub[i] = y[sampleIndices[i]];
            }

            // 2. 随机选择特征子集
            int[] featureSubset = selectFeatures(nFeatures, actualMaxFeatures);
            featureSubsets.add(featureSubset);

            // 3. 构建特征子集对应的训练数据
            double[][] XFeatureSubset = new double[nSamples][featureSubset.length];
            for (int i = 0; i < nSamples; i++) {
                for (int j = 0; j < featureSubset.length; j++) {
                    XFeatureSubset[i][j] = XSub[i][featureSubset[j]];
                }
            }

            // 4. 训练决策树
            DecisionTree tree = new DecisionTree.Builder()
                    .maxDepth(maxDepth)
                    .minSamplesSplit(2)
                    .minSamplesLeaf(1)
                    .build();
            tree.fit(XFeatureSubset, ySub);
            trees.add(tree);
        }

        this.trained = true;
    }

    /**
     * 对单个样本进行预测（多数投票）。
     *
     * @param x 特征向量
     * @return 预测的类别标签
     * @throws IllegalStateException 如果模型尚未训练
     */
    @Override
    public double predict(double[] x) {
        checkTrained();
        // 收集所有树的预测结果
        Map<Double, Integer> votes = new HashMap<>();
        for (int t = 0; t < trees.size(); t++) {
            // 提取该树使用的特征子集
            int[] subset = featureSubsets.get(t);
            double[] xSubset = new double[subset.length];
            for (int j = 0; j < subset.length; j++) {
                xSubset[j] = x[subset[j]];
            }
            double pred = trees.get(t).predict(xSubset);
            votes.merge(pred, 1, Integer::sum);
        }

        // 多数投票
        double bestLabel = -1;
        int maxVotes = -1;
        for (Map.Entry<Double, Integer> entry : votes.entrySet()) {
            if (entry.getValue() > maxVotes) {
                maxVotes = entry.getValue();
                bestLabel = entry.getKey();
            }
        }
        return bestLabel;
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
     * 获取森林中决策树的数量。
     *
     * @return 决策树数量
     */
    public int getNEstimators() {
        return trees != null ? trees.size() : nEstimators;
    }

    /**
     * 获取所有决策树的列表（只读）。
     *
     * @return 决策树列表的不可变视图
     * @throws IllegalStateException 如果模型尚未训练
     */
    public List<DecisionTree> getTrees() {
        checkTrained();
        return Collections.unmodifiableList(trees);
    }

    /**
     * Bagging：有放回抽样。
     *
     * @param n 样本总数
     * @return 抽样得到的索引数组
     */
    private int[] bootstrapSample(int n) {
        int[] sample = new int[n];
        for (int i = 0; i < n; i++) {
            sample[i] = random.nextInt(n);
        }
        return sample;
    }

    /**
     * 随机选择特征子集。
     *
     * @param totalFeatures  总特征数
     * @param selectFeatures 要选择的特征数
     * @return 选中的特征索引数组（已排序）
     */
    private int[] selectFeatures(int totalFeatures, int selectFeatures) {
        selectFeatures = Math.min(selectFeatures, totalFeatures);
        Set<Integer> selected = new TreeSet<>();
        while (selected.size() < selectFeatures) {
            selected.add(random.nextInt(totalFeatures));
        }
        int[] result = new int[selected.size()];
        int idx = 0;
        for (int s : selected) {
            result[idx++] = s;
        }
        return result;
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
     * 随机森林的构建器。
     * <p>
     * 提供流式API配置集成模型的超参数。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * RandomForest forest = new RandomForest.Builder()
     *     .nEstimators(200)
     *     .maxDepth(15)
     *     .maxFeatures(5)
     *     .seed(42)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 决策树数量，默认100 */
        private int nEstimators = 100;

        /** 每棵树的最大深度，默认不限制 */
        private int maxDepth = Integer.MAX_VALUE;

        /** 每次分裂考虑的最大特征数，默认0表示sqrt(nFeatures) */
        private int maxFeatures = 0;

        /** 随机种子，默认42 */
        private long seed = 42;

        /**
         * 设置决策树数量。
         *
         * @param nEstimators 树的数量，必须大于0
         * @return 当前构建器实例
         * @throws IllegalArgumentException 如果nEstimators <= 0
         */
        public Builder nEstimators(int nEstimators) {
            if (nEstimators <= 0) {
                throw new IllegalArgumentException("决策树数量必须大于0，当前值：" + nEstimators);
            }
            this.nEstimators = nEstimators;
            return this;
        }

        /**
         * 设置每棵树的最大深度。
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
         * 设置每次分裂考虑的最大特征数。
         * <p>
         * 值为0时表示使用 sqrt(nFeatures) 作为默认值。
         * </p>
         *
         * @param maxFeatures 最大特征数，必须 >= 0
         * @return 当前构建器实例
         */
        public Builder maxFeatures(int maxFeatures) {
            if (maxFeatures < 0) {
                throw new IllegalArgumentException("最大特征数不能为负，当前值：" + maxFeatures);
            }
            this.maxFeatures = maxFeatures;
            return this;
        }

        /**
         * 设置随机种子。
         *
         * @param seed 随机种子
         * @return 当前构建器实例
         */
        public Builder seed(long seed) {
            this.seed = seed;
            return this;
        }

        /**
         * 构建随机森林实例。
         *
         * @return 配置好的RandomForest实例
         */
        public RandomForest build() {
            return new RandomForest(this);
        }
    }
}
