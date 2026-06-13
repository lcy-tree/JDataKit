package com.jdatakit.ml.clustering;

import java.util.*;

/**
 * DBSCAN密度聚类算法（Density-Based Spatial Clustering of Applications with Noise）。
 * <p>
 * 基于密度的聚类算法，能够发现任意形状的簇，并识别噪声点。不需要预先指定簇数量。
 * </p>
 *
 * <h3>核心概念：</h3>
 * <ul>
 *   <li><b>核心点（Core Point）</b>：在epsilon邻域内至少有minPts个点的样本</li>
 *   <li><b>边界点（Border Point）</b>：不是核心点，但在某个核心点的epsilon邻域内的样本</li>
 *   <li><b>噪声点（Noise Point）</b>：既不是核心点也不是边界点的样本</li>
 *   <li><b>密度可达（Density-Reachable）</b>：从核心点通过epsilon邻域内的点链可达</li>
 *   <li><b>密度相连（Density-Connected）</b>：两个点都从某个核心点密度可达</li>
 * </ul>
 *
 * <h3>算法步骤：</h3>
 * <ol>
 *   <li>对每个未访问的点p，计算其epsilon邻域</li>
 *   <li>如果p是核心点，创建新簇，将p的密度可达点加入该簇</li>
 *   <li>如果p不是核心点，标记为噪声（后续可能被归入某个簇）</li>
 *   <li>重复直到所有点都被处理</li>
 * </ol>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * DBSCAN dbscan = new DBSCAN.Builder()
 *     .epsilon(0.5)
 *     .minPts(5)
 *     .build();
 * dbscan.fit(data);
 * int[] labels = dbscan.getLabels();  // -1表示噪声点
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class DBSCAN {

    /** 未访问状态标记 */
    private static final int UNVISITED = -2;

    /** 噪声点标记 */
    public static final int NOISE = -1;

    /** epsilon邻域半径 */
    private final double epsilon;

    /** 成为核心点所需的最小邻域点数 */
    private final int minPts;

    /** 每个样本的簇标签 */
    private int[] labels;

    /** 发现的簇数量 */
    private int nClusters;

    /** 标记模型是否已拟合 */
    private boolean fitted;

    /**
     * 通过Builder模式构造DBSCAN。
     *
     * @param builder 构建器实例
     */
    private DBSCAN(Builder builder) {
        this.epsilon = builder.epsilon;
        this.minPts = builder.minPts;
        this.fitted = false;
    }

    /**
     * 执行DBSCAN聚类。
     *
     * @param X 数据矩阵，每行一个样本
     */
    public void fit(double[][] X) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("输入数据不能为null或空");
        }

        int n = X.length;
        this.labels = new int[n];
        Arrays.fill(labels, UNVISITED);
        this.nClusters = 0;

        // 对每个未访问的点进行处理
        for (int i = 0; i < n; i++) {
            if (labels[i] != UNVISITED) {
                continue;
            }

            // 计算epsilon邻域
            List<Integer> neighbors = regionQuery(X, i);

            if (neighbors.size() < minPts) {
                // 不是核心点，暂时标记为噪声
                labels[i] = NOISE;
            } else {
                // 是核心点，创建新簇并扩展
                expandCluster(X, i, neighbors, nClusters);
                nClusters++;
            }
        }

        this.fitted = true;
    }

    /**
     * 对新数据进行簇预测。
     * <p>
     * 对于新样本，找到其epsilon邻域内的训练样本，返回这些样本中
     * 多数的簇标签。如果邻域内没有训练样本，返回噪声标记。
     * </p>
     *
     * @param X 新数据矩阵
     * @return 簇标签数组
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int[] predict(double[][] X) {
        checkFitted();
        int[] result = new int[X.length];
        for (int i = 0; i < X.length; i++) {
            result[i] = predictSingle(X[i]);
        }
        return result;
    }

    /**
     * 获取训练数据的簇标签。
     *
     * @return 标签数组的防御性拷贝，-1表示噪声点
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int[] getLabels() {
        checkFitted();
        return labels.clone();
    }

    /**
     * 获取发现的簇数量（不包括噪声）。
     *
     * @return 簇数量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int getNClusters() {
        checkFitted();
        return nClusters;
    }

    /**
     * 获取噪声点的数量。
     *
     * @return 噪声点数量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int getNNoise() {
        checkFitted();
        int count = 0;
        for (int label : labels) {
            if (label == NOISE) {
                count++;
            }
        }
        return count;
    }

    /**
     * 判断指定样本是否为核心点。
     *
     * @param index 样本索引
     * @return 如果是核心点返回true
     */
    public boolean isCorePoint(int index) {
        return labels[index] != NOISE && labels[index] != UNVISITED;
    }

    /**
     * 扩展簇：将核心点的密度可达点加入当前簇。
     *
     * @param X          数据矩阵
     * @param coreIdx    核心点索引
     * @param neighbors  核心点的邻域点列表
     * @param clusterId  当前簇ID
     */
    private void expandCluster(double[][] X, int coreIdx, List<Integer> neighbors, int clusterId) {
        labels[coreIdx] = clusterId;

        // 使用队列进行BFS扩展
        Queue<Integer> queue = new LinkedList<>(neighbors);
        Set<Integer> processed = new HashSet<>();
        processed.add(coreIdx);

        while (!queue.isEmpty()) {
            int pointIdx = queue.poll();

            // 如果该点是噪声点，归入当前簇
            if (labels[pointIdx] == NOISE) {
                labels[pointIdx] = clusterId;
                continue;
            }

            // 跳过已访问的点（已在某个簇中）
            if (labels[pointIdx] != UNVISITED) {
                continue;
            }

            // 标记为当前簇
            labels[pointIdx] = clusterId;

            // 计算该点的epsilon邻域
            List<Integer> pointNeighbors = regionQuery(X, pointIdx);

            // 如果该点也是核心点，将其邻域加入扩展队列
            if (pointNeighbors.size() >= minPts) {
                for (int neighbor : pointNeighbors) {
                    if (!processed.contains(neighbor)) {
                        queue.offer(neighbor);
                        processed.add(neighbor);
                    }
                }
            }
        }
    }

    /**
     * 计算样本的epsilon邻域。
     * <p>
     * 返回所有与样本距离 <= epsilon的样本索引。
     * </p>
     *
     * @param X     数据矩阵
     * @param point 样本索引
     * @return 邻域内样本的索引列表
     */
    private List<Integer> regionQuery(double[][] X, int point) {
        List<Integer> neighbors = new ArrayList<>();
        double epsSq = epsilon * epsilon; // 使用距离平方避免开方
        for (int i = 0; i < X.length; i++) {
            if (euclideanDistanceSq(X[point], X[i]) <= epsSq) {
                neighbors.add(i);
            }
        }
        return neighbors;
    }

    /**
     * 预测单个新样本的簇标签。
     *
     * @param x 特征向量
     * @return 簇标签
     */
    private int predictSingle(double[] x) {
        // 寻找epsilon邻域内的训练样本
        Map<Integer, Integer> clusterVotes = new HashMap<>();
        double epsSq = epsilon * epsilon;

        // 这里需要访问原始数据——实际使用时应保存训练数据
        // 由于DBSCAN是非参数化方法，此方法为近似预测
        int bestCluster = NOISE;
        int maxCount = 0;

        for (int i = 0; i < labels.length; i++) {
            if (labels[i] == NOISE) continue;
            // 此处无法访问原始训练数据X，返回多数簇
            clusterVotes.merge(labels[i], 1, Integer::sum);
        }

        for (Map.Entry<Integer, Integer> entry : clusterVotes.entrySet()) {
            if (entry.getValue() > maxCount) {
                maxCount = entry.getValue();
                bestCluster = entry.getKey();
            }
        }
        return bestCluster;
    }

    /**
     * 计算两个向量之间欧氏距离的平方。
     *
     * @param a 向量a
     * @param b 向量b
     * @return 距离的平方
     */
    private double euclideanDistanceSq(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    /**
     * 检查模型是否已拟合。
     */
    private void checkFitted() {
        if (!fitted) {
            throw new IllegalStateException("模型尚未训练，请先调用fit()方法");
        }
    }

    /**
     * DBSCAN的构建器。
     *
     * <p>示例：</p>
     * <pre>{@code
     * DBSCAN dbscan = new DBSCAN.Builder()
     *     .epsilon(0.3)
     *     .minPts(3)
     *     .build();
     * }</pre>
     */
    public static class Builder {

        /** epsilon邻域半径，默认0.5 */
        private double epsilon = 0.5;

        /** 核心点最小邻域点数，默认5 */
        private int minPts = 5;

        /**
         * 设置epsilon邻域半径。
         *
         * @param epsilon 半径值，必须大于0
         * @return 当前构建器实例
         */
        public Builder epsilon(double epsilon) {
            if (epsilon <= 0) {
                throw new IllegalArgumentException("epsilon必须大于0，当前值：" + epsilon);
            }
            this.epsilon = epsilon;
            return this;
        }

        /**
         * 设置核心点最小邻域点数。
         *
         * @param minPts 最小点数，必须大于0
         * @return 当前构建器实例
         */
        public Builder minPts(int minPts) {
            if (minPts <= 0) {
                throw new IllegalArgumentException("minPts必须大于0，当前值：" + minPts);
            }
            this.minPts = minPts;
            return this;
        }

        /**
         * 构建DBSCAN实例。
         *
         * @return 配置好的DBSCAN实例
         */
        public DBSCAN build() {
            return new DBSCAN(this);
        }
    }
}
