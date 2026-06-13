package com.jdatakit.ml.clustering;

/**
 * K-Means聚类算法。
 * <p>
 * 将数据划分为K个簇，通过迭代优化簇内误差平方和（SSE）来确定最优簇中心。
 * 支持随机初始化和K-Means++智能初始化两种方式。
 * </p>
 *
 * <h3>算法原理：</h3>
 * <ul>
 *   <li>初始化：选择K个初始质心（随机或K-Means++）</li>
 *   <li>分配步骤：将每个样本分配到最近的质心所属簇</li>
 *   <li>更新步骤：重新计算每个簇的质心</li>
 *   <li>重复分配和更新步骤直到收敛或达到最大迭代次数</li>
 * </ul>
 *
 * <h3>K-Means++初始化策略：</h3>
 * <ul>
 *   <li>随机选择第一个质心</li>
 *   <li>后续质心按与已选质心的距离成正比的概率选择</li>
 *   <li>重复直到选出K个质心</li>
 *   <li>优势：减少初始质心选择不当导致的局部最优问题</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * KMeans kmeans = new KMeans.Builder()
 *     .k(3)
 *     .maxIterations(300)
 *     .initMethod("kmeans++")
 *     .seed(42)
 *     .build();
 * kmeans.fit(data);
 * int[] labels = kmeans.getLabels();
 * double[][] centroids = kmeans.getCentroids();
 * double inertia = kmeans.getInertia();
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class KMeans {

    /** 簇数量K */
    private final int k;

    /** 最大迭代次数 */
    private final int maxIterations;

    /** 初始化方式："random"或"kmeans++" */
    private final String initMethod;

    /** 随机种子 */
    private final long seed;

    /** 质心数组 centroids[cluster][feature] */
    private double[][] centroids;

    /** 每个样本的簇标签 */
    private int[] labels;

    /** 簇内误差平方和（Inertia） */
    private double inertia;

    /** 标记模型是否已训练 */
    private boolean trained;

    /**
     * 通过Builder模式构造K-Means聚类。
     *
     * @param builder 构建器实例
     */
    private KMeans(Builder builder) {
        this.k = builder.k;
        this.maxIterations = builder.maxIterations;
        this.initMethod = builder.initMethod;
        this.seed = builder.seed;
        this.trained = false;
    }

    /**
     * 训练K-Means聚类模型。
     * <p>
     * 初始化质心后，交替执行分配和更新步骤直到收敛。
     * </p>
     *
     * @param X 数据矩阵，每行一个样本
     * @throws IllegalArgumentException 如果样本数少于K
     */
    public void fit(double[][] X) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("输入数据不能为null或空");
        }
        if (X.length < k) {
            throw new IllegalArgumentException("样本数(" + X.length + ")不能少于K(" + k + ")");
        }

        int n = X.length;
        int d = X[0].length;
        java.util.Random rng = new java.util.Random(seed);

        // 初始化质心
        this.centroids = new double[k][d];
        if ("kmeans++".equalsIgnoreCase(initMethod)) {
            initKMeansPlusPlus(X, rng);
        } else {
            initRandom(X, rng);
        }

        // 初始化标签
        this.labels = new int[n];

        // 迭代优化
        for (int iter = 0; iter < maxIterations; iter++) {
            // 分配步骤：将每个样本分配到最近的质心
            boolean changed = false;
            for (int i = 0; i < n; i++) {
                int nearest = nearestCentroid(X[i]);
                if (nearest != labels[i]) {
                    labels[i] = nearest;
                    changed = true;
                }
            }

            // 如果没有样本改变簇分配，则收敛
            if (!changed) {
                break;
            }

            // 更新步骤：重新计算质心
            updateCentroids(X);
        }

        // 计算最终的簇内误差平方和
        this.inertia = computeInertia(X);
        this.trained = true;
    }

    /**
     * 对新数据进行簇预测（分配到最近质心）。
     *
     * @param X 数据矩阵
     * @return 簇标签数组
     * @throws IllegalStateException 如果模型尚未训练
     */
    public int[] predict(double[][] X) {
        checkTrained();
        int[] result = new int[X.length];
        for (int i = 0; i < X.length; i++) {
            result[i] = nearestCentroid(X[i]);
        }
        return result;
    }

    /**
     * 获取质心数组。
     *
     * @return 质心二维数组，centroids[k]为第k个簇的质心
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double[][] getCentroids() {
        checkTrained();
        double[][] copy = new double[centroids.length][];
        for (int i = 0; i < centroids.length; i++) {
            copy[i] = centroids[i].clone();
        }
        return copy;
    }

    /**
     * 获取训练数据的簇标签。
     *
     * @return 标签数组的防御性拷贝
     * @throws IllegalStateException 如果模型尚未训练
     */
    public int[] getLabels() {
        checkTrained();
        return labels.clone();
    }

    /**
     * 获取簇内误差平方和（Inertia / WCSS）。
     * <p>
     * inertia = Σ ||x_i - centroid(c_i)||²
     * </p>
     *
     * @return 簇内误差平方和
     * @throws IllegalStateException 如果模型尚未训练
     */
    public double getInertia() {
        checkTrained();
        return inertia;
    }

    /**
     * 随机初始化质心。
     * <p>
     * 从数据集中随机选择K个不重复的样本作为初始质心。
     * </p>
     *
     * @param X   数据矩阵
     * @param rng 随机数生成器
     */
    private void initRandom(double[][] X, java.util.Random rng) {
        int n = X.length;
        int d = X[0].length;

        // Fisher-Yates洗牌选取K个不重复索引
        int[] indices = new int[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }
        for (int i = n - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int temp = indices[i];
            indices[i] = indices[j];
            indices[j] = temp;
        }

        for (int i = 0; i < k; i++) {
            centroids[i] = X[indices[i]].clone();
        }
    }

    /**
     * K-Means++初始化质心。
     * <p>
     * 选择概率与到已选质心的最短距离平方成正比，使得初始质心分散分布。
     * </p>
     *
     * @param X   数据矩阵
     * @param rng 随机数生成器
     */
    private void initKMeansPlusPlus(double[][] X, java.util.Random rng) {
        int n = X.length;
        int d = X[0].length;

        // 第一个质心随机选择
        int firstIdx = rng.nextInt(n);
        centroids[0] = X[firstIdx].clone();

        // 存储每个样本到最近已选质心的距离平方
        double[] minDistSq = new double[n];
        for (int i = 0; i < n; i++) {
            minDistSq[i] = distanceSquared(X[i], centroids[0]);
        }

        // 依次选择剩余K-1个质心
        for (int c = 1; c < k; c++) {
            // 计算累积概率（与距离平方成正比）
            double totalDist = 0;
            for (int i = 0; i < n; i++) {
                totalDist += minDistSq[i];
            }

            // 按概率选择下一个质心
            double r = rng.nextDouble() * totalDist;
            double cumulative = 0;
            int selectedIdx = 0;
            for (int i = 0; i < n; i++) {
                cumulative += minDistSq[i];
                if (cumulative >= r) {
                    selectedIdx = i;
                    break;
                }
            }
            centroids[c] = X[selectedIdx].clone();

            // 更新最近距离
            for (int i = 0; i < n; i++) {
                double dist = distanceSquared(X[i], centroids[c]);
                minDistSq[i] = Math.min(minDistSq[i], dist);
            }
        }
    }

    /**
     * 重新计算每个簇的质心（取均值）。
     *
     * @param X 数据矩阵
     */
    private void updateCentroids(double[][] X) {
        int n = X.length;
        int d = X[0].length;

        // 累加每个簇的样本
        double[][] sum = new double[k][d];
        int[] count = new int[k];

        for (int i = 0; i < n; i++) {
            int cluster = labels[i];
            count[cluster]++;
            for (int j = 0; j < d; j++) {
                sum[cluster][j] += X[i][j];
            }
        }

        // 计算均值作为新质心
        for (int c = 0; c < k; c++) {
            if (count[c] > 0) {
                for (int j = 0; j < d; j++) {
                    centroids[c][j] = sum[c][j] / count[c];
                }
            }
            // 如果某个簇没有分配到样本，保持原质心不变
        }
    }

    /**
     * 找到距离样本最近的质心索引。
     *
     * @param x 样本特征向量
     * @return 最近质心的索引
     */
    private int nearestCentroid(double[] x) {
        int nearest = 0;
        double minDist = distanceSquared(x, centroids[0]);
        for (int c = 1; c < k; c++) {
            double dist = distanceSquared(x, centroids[c]);
            if (dist < minDist) {
                minDist = dist;
                nearest = c;
            }
        }
        return nearest;
    }

    /**
     * 计算簇内误差平方和。
     *
     * @param X 数据矩阵
     * @return Inertia值
     */
    private double computeInertia(double[][] X) {
        double sum = 0;
        for (int i = 0; i < X.length; i++) {
            sum += distanceSquared(X[i], centroids[labels[i]]);
        }
        return sum;
    }

    /**
     * 计算两个向量之间欧氏距离的平方。
     *
     * @param a 向量a
     * @param b 向量b
     * @return 距离的平方
     */
    private double distanceSquared(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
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
     * K-Means聚类的构建器。
     *
     * <p>示例：</p>
     * <pre>{@code
     * KMeans kmeans = new KMeans.Builder()
     *     .k(5)
     *     .maxIterations(500)
     *     .initMethod("kmeans++")
     *     .seed(123)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** 簇数量，默认3 */
        private int k = 3;

        /** 最大迭代次数，默认300 */
        private int maxIterations = 300;

        /** 初始化方式，默认kmeans++ */
        private String initMethod = "kmeans++";

        /** 随机种子，默认42 */
        private long seed = 42;

        /**
         * 设置簇数量。
         *
         * @param k 簇数量，必须大于0
         * @return 当前构建器实例
         */
        public Builder k(int k) {
            if (k <= 0) {
                throw new IllegalArgumentException("K值必须大于0，当前值：" + k);
            }
            this.k = k;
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
         * 设置初始化方式。
         *
         * @param method "random" 或 "kmeans++"
         * @return 当前构建器实例
         */
        public Builder initMethod(String method) {
            if (!"random".equalsIgnoreCase(method) && !"kmeans++".equalsIgnoreCase(method)) {
                throw new IllegalArgumentException("初始化方式必须为 'random' 或 'kmeans++'");
            }
            this.initMethod = method;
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
         * 构建K-Means聚类实例。
         *
         * @return 配置好的KMeans实例
         */
        public KMeans build() {
            return new KMeans(this);
        }
    }
}
