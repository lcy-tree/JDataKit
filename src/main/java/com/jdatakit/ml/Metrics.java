package com.jdatakit.ml;

import java.util.Arrays;

/**
 * 机器学习评估指标工具类。
 * <p>
 * 提供分类、回归和聚类任务的常用评估指标计算方法。所有方法均为静态方法，
 * 线程安全且无副作用。
 * </p>
 *
 * <h3>分类指标：</h3>
 * <ul>
 *   <li>{@link #accuracy(double[], double[])} - 准确率</li>
 *   <li>{@link #precision(double[], double[])} - 精确率</li>
 *   <li>{@link #recall(double[], double[])} - 召回率</li>
 *   <li>{@link #f1Score(double[], double[])} - F1分数</li>
 *   <li>{@link #confusionMatrix(double[], double[])} - 混淆矩阵</li>
 *   <li>{@link #rocAuc(double[], double[])} - ROC曲线下面积</li>
 * </ul>
 *
 * <h3>回归指标：</h3>
 * <ul>
 *   <li>{@link #mse(double[], double[])} - 均方误差</li>
 *   <li>{@link #rmse(double[], double[])} - 均方根误差</li>
 *   <li>{@link #mae(double[], double[])} - 平均绝对误差</li>
 *   <li>{@link #r2Score(double[], double[])} - R²决定系数</li>
 *   <li>{@link #adjustedR2(double[], double[], int)} - 调整R²</li>
 * </ul>
 *
 * <h3>聚类指标：</h3>
 * <ul>
 *   <li>{@link #silhouetteScore(double[][], int[])} - 轮廓系数</li>
 *   <li>{@link #inertia(double[][], int[], double[][])} - 簇内误差平方和</li>
 * </ul>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public final class Metrics {

    /**
     * 私有构造函数，防止实例化工具类。
     */
    private Metrics() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    // ========================= 分类指标 =========================

    /**
     * 计算准确率（Accuracy）。
     * <p>
     * 准确率 = 预测正确的样本数 / 总样本数
     * </p>
     *
     * @param yTrue 真实标签数组，不能为null
     * @param yPred 预测标签数组，不能为null，长度必须与yTrue相同
     * @return 准确率，取值范围 [0, 1]
     * @throws IllegalArgumentException 如果数组长度不匹配或为null
     */
    public static double accuracy(double[] yTrue, double[] yPred) {
        validateSameLength(yTrue, yPred);
        int correct = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (Double.compare(yTrue[i], yPred[i]) == 0) {
                correct++;
            }
        }
        return (double) correct / yTrue.length;
    }

    /**
     * 计算精确率（Precision）。
     * <p>
     * 将第一个出现的唯一值视为正类（positive class），其余为负类。
     * 精确率 = TP / (TP + FP)
     * </p>
     *
     * @param yTrue      真实标签数组，不能为null
     * @param yPred      预测标签数组，不能为null，长度必须与yTrue相同
     * @param positiveLabel 正类标签值
     * @return 精确率，取值范围 [0, 1]，如果分母为0则返回0
     * @throws IllegalArgumentException 如果数组长度不匹配或为null
     */
    public static double precision(double[] yTrue, double[] yPred, double positiveLabel) {
        validateSameLength(yTrue, yPred);
        double tp = 0, fp = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (Double.compare(yPred[i], positiveLabel) == 0) {
                if (Double.compare(yTrue[i], positiveLabel) == 0) {
                    tp++;
                } else {
                    fp++;
                }
            }
        }
        return (tp + fp) == 0 ? 0.0 : tp / (tp + fp);
    }

    /**
     * 计算精确率（Precision），自动将第一个唯一值视为正类。
     *
     * @param yTrue 真实标签数组，不能为null
     * @param yPred 预测标签数组，不能为null
     * @return 精确率
     */
    public static double precision(double[] yTrue, double[] yPred) {
        double positiveLabel = findFirstLabel(yTrue);
        return precision(yTrue, yPred, positiveLabel);
    }

    /**
     * 计算召回率（Recall）。
     * <p>
     * 召回率 = TP / (TP + FN)
     * </p>
     *
     * @param yTrue         真实标签数组，不能为null
     * @param yPred         预测标签数组，不能为null
     * @param positiveLabel 正类标签值
     * @return 召回率，取值范围 [0, 1]，如果分母为0则返回0
     */
    public static double recall(double[] yTrue, double[] yPred, double positiveLabel) {
        validateSameLength(yTrue, yPred);
        double tp = 0, fn = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (Double.compare(yTrue[i], positiveLabel) == 0) {
                if (Double.compare(yPred[i], positiveLabel) == 0) {
                    tp++;
                } else {
                    fn++;
                }
            }
        }
        return (tp + fn) == 0 ? 0.0 : tp / (tp + fn);
    }

    /**
     * 计算召回率（Recall），自动将第一个唯一值视为正类。
     *
     * @param yTrue 真实标签数组
     * @param yPred 预测标签数组
     * @return 召回率
     */
    public static double recall(double[] yTrue, double[] yPred) {
        double positiveLabel = findFirstLabel(yTrue);
        return recall(yTrue, yPred, positiveLabel);
    }

    /**
     * 计算F1分数（F1-Score）。
     * <p>
     * F1 = 2 * (precision * recall) / (precision + recall)
     * 为精确率和召回率的调和平均数。
     * </p>
     *
     * @param yTrue 真实标签数组，不能为null
     * @param yPred 预测标签数组，不能为null
     * @return F1分数，取值范围 [0, 1]
     */
    public static double f1Score(double[] yTrue, double[] yPred) {
        double p = precision(yTrue, yPred);
        double r = recall(yTrue, yPred);
        return (p + r) == 0 ? 0.0 : 2.0 * p * r / (p + r);
    }

    /**
     * 计算F1分数，指定正类标签。
     *
     * @param yTrue         真实标签数组
     * @param yPred         预测标签数组
     * @param positiveLabel 正类标签值
     * @return F1分数
     */
    public static double f1Score(double[] yTrue, double[] yPred, double positiveLabel) {
        double p = precision(yTrue, yPred, positiveLabel);
        double r = recall(yTrue, yPred, positiveLabel);
        return (p + r) == 0 ? 0.0 : 2.0 * p * r / (p + r);
    }

    /**
     * 计算混淆矩阵（Confusion Matrix）。
     * <p>
     * 自动识别所有唯一标签，构建 n×n 的混淆矩阵。
     * matrix[i][j] 表示真实标签为第i个类别、预测为第j个类别的样本数。
     * </p>
     *
     * @param yTrue 真实标签数组，不能为null
     * @param yPred 预测标签数组，不能为null
     * @return 混淆矩阵，行索引对应真实标签，列索引对应预测标签
     * @throws IllegalArgumentException 如果数组长度不匹配
     */
    public static double[][] confusionMatrix(double[] yTrue, double[] yPred) {
        validateSameLength(yTrue, yPred);
        // 收集所有唯一标签并排序
        double[] labels = collectUniqueLabels(yTrue, yPred);
        int n = labels.length;
        double[][] matrix = new double[n][n];

        for (int i = 0; i < yTrue.length; i++) {
            int trueIdx = indexOfLabel(labels, yTrue[i]);
            int predIdx = indexOfLabel(labels, yPred[i]);
            matrix[trueIdx][predIdx]++;
        }
        return matrix;
    }

    /**
     * 计算ROC曲线下面积（ROC AUC）。
     * <p>
     * 使用梯形法则近似计算AUC值。输入为真实二值标签和预测概率分数。
     * 按照预测概率从高到低排序，逐步计算TPR和FPR。
     * </p>
     *
     * @param yTrue    真实二值标签（0或1），不能为null
     * @param yScore   预测概率分数，不能为null，长度必须与yTrue相同
     * @return AUC值，取值范围 [0, 1]，0.5表示随机猜测
     * @throws IllegalArgumentException 如果数组长度不匹配
     */
    public static double rocAuc(double[] yTrue, double[] yScore) {
        validateSameLength(yTrue, yScore);
        int n = yTrue.length;

        // 创建索引数组用于排序
        Integer[] indices = new Integer[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }
        // 按预测分数降序排列
        Arrays.sort(indices, (a, b) -> Double.compare(yScore[b], yScore[a]));

        double auc = 0.0;
        double tp = 0, fp = 0;
        double prevTp = 0, prevFp = 0;
        double totalPositive = 0, totalNegative = 0;

        // 统计正负样本总数
        for (double label : yTrue) {
            if (Double.compare(label, 1.0) == 0) {
                totalPositive++;
            } else {
                totalNegative++;
            }
        }

        if (totalPositive == 0 || totalNegative == 0) {
            return 0.5; // 无法计算
        }

        // 使用梯形法则计算AUC
        for (int idx : indices) {
            if (Double.compare(yTrue[idx], 1.0) == 0) {
                tp++;
            } else {
                fp++;
            }
            // 梯形面积：((fp - prevFp) * (tp + prevTp)) / 2
            auc += (fp - prevFp) * (tp + prevTp) / 2.0;
            prevTp = tp;
            prevFp = fp;
        }

        // 归一化
        auc = auc / (totalPositive * totalNegative);
        return auc;
    }

    // ========================= 回归指标 =========================

    /**
     * 计算均方误差（Mean Squared Error, MSE）。
     * <p>
     * MSE = (1/n) * Σ(y_true - y_pred)²
     * </p>
     *
     * @param yTrue 真实值数组，不能为null
     * @param yPred 预测值数组，不能为null
     * @return 均方误差，值 >= 0
     */
    public static double mse(double[] yTrue, double[] yPred) {
        validateSameLength(yTrue, yPred);
        double sum = 0;
        for (int i = 0; i < yTrue.length; i++) {
            double diff = yTrue[i] - yPred[i];
            sum += diff * diff;
        }
        return sum / yTrue.length;
    }

    /**
     * 计算均方根误差（Root Mean Squared Error, RMSE）。
     * <p>
     * RMSE = √MSE
     * </p>
     *
     * @param yTrue 真实值数组
     * @param yPred 预测值数组
     * @return 均方根误差，值 >= 0
     */
    public static double rmse(double[] yTrue, double[] yPred) {
        return Math.sqrt(mse(yTrue, yPred));
    }

    /**
     * 计算平均绝对误差（Mean Absolute Error, MAE）。
     * <p>
     * MAE = (1/n) * Σ|y_true - y_pred|
     * </p>
     *
     * @param yTrue 真实值数组
     * @param yPred 预测值数组
     * @return 平均绝对误差，值 >= 0
     */
    public static double mae(double[] yTrue, double[] yPred) {
        validateSameLength(yTrue, yPred);
        double sum = 0;
        for (int i = 0; i < yTrue.length; i++) {
            sum += Math.abs(yTrue[i] - yPred[i]);
        }
        return sum / yTrue.length;
    }

    /**
     * 计算R²决定系数（Coefficient of Determination）。
     * <p>
     * R² = 1 - SS_res / SS_tot
     * 其中 SS_res = Σ(y_true - y_pred)²，SS_tot = Σ(y_true - y_mean)²
     * </p>
     *
     * @param yTrue 真实值数组
     * @param yPred 预测值数组
     * @return R²值，最优为1.0，可为负数（表示模型比均值预测还差）
     */
    public static double r2Score(double[] yTrue, double[] yPred) {
        validateSameLength(yTrue, yPred);
        double mean = 0;
        for (double v : yTrue) {
            mean += v;
        }
        mean /= yTrue.length;

        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < yTrue.length; i++) {
            ssRes += (yTrue[i] - yPred[i]) * (yTrue[i] - yPred[i]);
            ssTot += (yTrue[i] - mean) * (yTrue[i] - mean);
        }
        return ssTot == 0 ? 1.0 : 1.0 - ssRes / ssTot;
    }

    /**
     * 计算调整R²（Adjusted R²）。
     * <p>
     * 调整R²考虑了模型中特征数量的影响，防止过拟合。
     * Adjusted R² = 1 - (1 - R²) * (n - 1) / (n - p - 1)
     * </p>
     *
     * @param yTrue        真实值数组
     * @param yPred        预测值数组
     * @param numFeatures  模型中使用的特征数量
     * @return 调整R²值
     */
    public static double adjustedR2(double[] yTrue, double[] yPred, int numFeatures) {
        int n = yTrue.length;
        double r2 = r2Score(yTrue, yPred);
        if (n - numFeatures - 1 <= 0) {
            return 0.0;
        }
        return 1.0 - (1.0 - r2) * (n - 1.0) / (n - numFeatures - 1.0);
    }

    // ========================= 聚类指标 =========================

    /**
     * 计算轮廓系数（Silhouette Score）。
     * <p>
     * 轮廓系数衡量样本与其自身簇的紧密度与其他簇的分离度。
     * s(i) = (b(i) - a(i)) / max(a(i), b(i))
     * 其中 a(i) 为样本i到同簇其他点的平均距离，b(i) 为样本i到最近其他簇的平均距离。
     * </p>
     *
     * @param X      数据矩阵，每行是一个样本
     * @param labels 每个样本的簇标签
     * @return 轮廓系数，取值范围 [-1, 1]，越接近1越好
     */
    public static double silhouetteScore(double[][] X, int[] labels) {
        if (X.length != labels.length) {
            throw new IllegalArgumentException("数据矩阵行数必须与标签数组长度一致");
        }
        int n = X.length;
        if (n <= 1) {
            return 0.0;
        }

        double totalScore = 0;
        for (int i = 0; i < n; i++) {
            // 计算 a(i)：同簇内平均距离
            double ai = averageIntraClusterDistance(X, labels, i);
            // 计算 b(i)：最近其他簇的平均距离
            double bi = minInterClusterDistance(X, labels, i);

            double maxAB = Math.max(ai, bi);
            if (maxAB == 0) {
                totalScore += 0.0;
            } else {
                totalScore += (bi - ai) / maxAB;
            }
        }
        return totalScore / n;
    }

    /**
     * 计算簇内误差平方和（Inertia / Within-Cluster Sum of Squares）。
     * <p>
     * inertia = Σ ||x_i - centroid(c_i))||²
     * 其中 c_i 是样本i所属簇的质心。
     * </p>
     *
     * @param X         数据矩阵
     * @param labels    簇标签数组
     * @param centroids 各簇的质心数组，centroids[k]是第k个簇的质心
     * @return 簇内误差平方和，值 >= 0
     */
    public static double inertia(double[][] X, int[] labels, double[][] centroids) {
        double sum = 0;
        for (int i = 0; i < X.length; i++) {
            int cluster = labels[i];
            double dist = euclideanDistanceSquared(X[i], centroids[cluster]);
            sum += dist;
        }
        return sum;
    }

    // ========================= 内部辅助方法 =========================

    /**
     * 验证两个数组长度是否一致。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @throws IllegalArgumentException 如果长度不匹配或数组为null
     */
    private static void validateSameLength(double[] a, double[] b) {
        if (a == null || b == null) {
            throw new IllegalArgumentException("输入数组不能为null");
        }
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "数组长度不匹配：a.length=" + a.length + ", b.length=" + b.length);
        }
    }

    /**
     * 找到数组中第一个出现的唯一值作为正类标签。
     *
     * @param labels 标签数组
     * @return 第一个唯一值
     */
    private static double findFirstLabel(double[] labels) {
        if (labels.length == 0) {
            return 1.0;
        }
        double first = labels[0];
        for (double label : labels) {
            if (Double.compare(label, first) != 0) {
                return first;
            }
        }
        return first;
    }

    /**
     * 收集两个标签数组中的所有唯一标签并排序。
     *
     * @param yTrue 真实标签
     * @param yPred 预测标签
     * @return 排序后的唯一标签数组
     */
    private static double[] collectUniqueLabels(double[] yTrue, double[] yPred) {
        java.util.TreeSet<Double> set = new java.util.TreeSet<>();
        for (double v : yTrue) set.add(v);
        for (double v : yPred) set.add(v);
        double[] result = new double[set.size()];
        int idx = 0;
        for (Double v : set) {
            result[idx++] = v;
        }
        return result;
    }

    /**
     * 在标签数组中查找指定标签的索引位置。
     *
     * @param labels 标签数组
     * @param value  要查找的标签值
     * @return 索引位置
     */
    private static int indexOfLabel(double[] labels, double value) {
        for (int i = 0; i < labels.length; i++) {
            if (Double.compare(labels[i], value) == 0) {
                return i;
            }
        }
        return -1;
    }

    /**
     * 计算样本到同簇其他点的平均距离。
     *
     * @param X      数据矩阵
     * @param labels 簇标签
     * @param idx    样本索引
     * @return 平均距离
     */
    private static double averageIntraClusterDistance(double[][] X, int[] labels, int idx) {
        int cluster = labels[idx];
        double sum = 0;
        int count = 0;
        for (int i = 0; i < X.length; i++) {
            if (i != idx && labels[i] == cluster) {
                sum += euclideanDistance(X[idx], X[i]);
                count++;
            }
        }
        return count == 0 ? 0.0 : sum / count;
    }

    /**
     * 计算样本到最近其他簇的平均距离。
     *
     * @param X      数据矩阵
     * @param labels 簇标签
     * @param idx    样本索引
     * @return 最近其他簇的平均距离
     */
    private static double minInterClusterDistance(double[][] X, int[] labels, int idx) {
        int cluster = labels[idx];
        // 找到所有不同的簇
        java.util.Set<Integer> otherClusters = new java.util.TreeSet<>();
        for (int label : labels) {
            if (label != cluster) {
                otherClusters.add(label);
            }
        }

        double minAvgDist = Double.MAX_VALUE;
        for (int otherCluster : otherClusters) {
            double sum = 0;
            int count = 0;
            for (int i = 0; i < X.length; i++) {
                if (labels[i] == otherCluster) {
                    sum += euclideanDistance(X[idx], X[i]);
                    count++;
                }
            }
            if (count > 0) {
                double avgDist = sum / count;
                minAvgDist = Math.min(minAvgDist, avgDist);
            }
        }
        return minAvgDist == Double.MAX_VALUE ? 0.0 : minAvgDist;
    }

    /**
     * 计算两个向量之间的欧氏距离。
     *
     * @param a 第一个向量
     * @param b 第二个向量
     * @return 欧氏距离
     */
    private static double euclideanDistance(double[] a, double[] b) {
        return Math.sqrt(euclideanDistanceSquared(a, b));
    }

    /**
     * 计算两个向量之间欧氏距离的平方（避免开方运算提高性能）。
     *
     * @param a 第一个向量
     * @param b 第二个向量
     * @return 欧氏距离的平方
     */
    private static double euclideanDistanceSquared(double[] a, double[] b) {
        double sum = 0;
        int len = Math.min(a.length, b.length);
        for (int i = 0; i < len; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }
}
