package com.jdatakit.stats;

/**
 * 相关性分析工具类。
 * <p>
 * 提供三种常用的相关系数计算方法，以及相关性矩阵生成：
 * <ul>
 *   <li><b>Pearson 相关系数</b>：衡量线性相关性，假设数据近似正态分布</li>
 *   <li><b>Spearman 等级相关系数</b>：基于秩次的单调相关性度量，不要求正态性</li>
 *   <li><b>Kendall 等级相关系数</b>：基于一致/不一致配对对数的相关性度量</li>
 *   <li><b>相关性矩阵</b>：多变量间的两两相关性矩阵</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   double[] x = {1, 2, 3, 4, 5};
 *   double[] y = {2, 4, 5, 4, 5};
 *
 *   double pearsonR = Correlation.pearson(x, y);
 *   double spearmanR = Correlation.spearman(x, y);
 *   double kendallTau = Correlation.kendall(x, y);
 *
 *   double[][] data = {x, y, z};
 *   double[][] matrix = Correlation.corrMatrix(data);
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class Correlation {

    /**
     * 私有构造器，防止实例化工具类。
     */
    private Correlation() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    /**
     * 计算 Pearson 相关系数。
     * <p>
     * 公式:
     * <pre>
     *   r = sum((x_i - x_mean)(y_i - y_mean)) / sqrt(sum((x_i - x_mean)^2) * sum((y_i - y_mean)^2))
     * </pre>
     * 返回值范围 [-1, 1]：
     * <ul>
     *   <li>r = 1：完全正线性相关</li>
     *   <li>r = 0：无线性相关</li>
     *   <li>r = -1：完全负线性相关</li>
     * </ul>
     * </p>
     *
     * @param x 第一个变量的数据
     * @param y 第二个变量的数据
     * @return Pearson 相关系数
     * @throws IllegalArgumentException 如果数据为空或长度不一致
     */
    public static double pearson(double[] x, double[] y) {
        validate(x, y);
        int n = x.length;

        // 计算均值
        double xMean = 0.0;
        double yMean = 0.0;
        for (int i = 0; i < n; i++) {
            xMean += x[i];
            yMean += y[i];
        }
        xMean /= n;
        yMean /= n;

        // 计算协方差和标准差
        double covXY = 0.0;
        double varX = 0.0;
        double varY = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = x[i] - xMean;
            double dy = y[i] - yMean;
            covXY += dx * dy;
            varX += dx * dx;
            varY += dy * dy;
        }

        if (varX == 0.0 || varY == 0.0) {
            // 某变量方差为零，相关系数未定义，返回0
            return 0.0;
        }

        return covXY / Math.sqrt(varX * varY);
    }

    /**
     * 计算 Spearman 等级相关系数。
     * <p>
     * Spearman 相关系数是将数据转换为秩次后计算的 Pearson 相关系数。
     * 它衡量两个变量之间的单调关系（不一定是线性的）。
     * <pre>
     *   rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1))
     * </pre>
     * 其中 d_i 为配对秩次之差。
     * </p>
     *
     * @param x 第一个变量的数据
     * @param y 第二个变量的数据
     * @return Spearman 等级相关系数
     * @throws IllegalArgumentException 如果数据为空或长度不一致
     */
    public static double spearman(double[] x, double[] y) {
        validate(x, y);
        int n = x.length;

        // 计算秩次
        double[] rankX = rank(x);
        double[] rankY = rank(y);

        // 对秩次计算 Pearson 相关系数
        return pearson(rankX, rankY);
    }

    /**
     * 计算 Kendall 等级相关系数（tau-b，处理结）。
     * <p>
     * Kendall tau 基于一致对和不一致对的计数：
     * <pre>
     *   tau = (n_concordant - n_discordant) / sqrt((n_0 - n_x) * (n_0 - n_y))
     * </pre>
     * 其中 n_0 = n(n-1)/2，n_x 和 n_y 为处理 x 和 y 中结的校正项。
     * </p>
     *
     * @param x 第一个变量的数据
     * @param y 第二个变量的数据
     * @return Kendall tau 相关系数
     * @throws IllegalArgumentException 如果数据为空或长度不一致
     */
    public static double kendall(double[] x, double[] y) {
        validate(x, y);
        int n = x.length;
        if (n < 2) {
            return 0.0;
        }

        long concordant = 0;   // 一致对数
        long discordant = 0;   // 不一致对数

        // 统计 x 和 y 中的结
        long[] tiesX = countTies(x);
        long[] tiesY = countTies(y);

        // 计算一致对和不一致对
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = x[j] - x[i];
                double dy = y[j] - y[i];
                double product = dx * dy;
                if (product > 0) {
                    concordant++;
                } else if (product < 0) {
                    discordant++;
                }
                // product == 0 表示存在结，既不计入一致也不计入不一致
            }
        }

        // n_0 = 总配对数 = n(n-1)/2
        long n0 = (long) n * (n - 1) / 2;

        // 计算结的校正项
        double n0x = 0.0;
        for (long t : tiesX) {
            n0x += t * (t - 1) / 2.0;
        }
        double n0y = 0.0;
        for (long t : tiesY) {
            n0y += t * (t - 1) / 2.0;
        }

        // tau-b 分母
        double denom = Math.sqrt((n0 - n0x) * (n0 - n0y));

        if (denom == 0.0) {
            return 0.0;
        }

        return (concordant - discordant) / denom;
    }

    /**
     * 计算多变量之间的相关性矩阵（使用 Pearson 相关系数）。
     * <p>
     * 输入为二维数组 {@code data[p][n]}，其中 p 为变量数，n 为样本数。
     * 返回 p x p 的相关性矩阵，对角线元素恒为 1。
     * </p>
     *
     * @param data 多变量数据矩阵 [变量数][样本数]
     * @return 相关性矩阵 [变量数][变量数]
     * @throws IllegalArgumentException 如果数据为null或各变量长度不一致
     */
    public static double[][] corrMatrix(double[][] data) {
        if (data == null || data.length == 0) {
            throw new IllegalArgumentException("数据矩阵不能为空");
        }
        int p = data.length; // 变量数
        int n = data[0].length; // 样本数

        for (int i = 1; i < p; i++) {
            if (data[i].length != n) {
                throw new IllegalArgumentException(
                    "各变量的样本数必须一致，变量0有" + n + "个，变量" + i + "有" + data[i].length + "个");
            }
        }

        double[][] matrix = new double[p][p];
        for (int i = 0; i < p; i++) {
            matrix[i][i] = 1.0; // 对角线
            for (int j = i + 1; j < p; j++) {
                double r = pearson(data[i], data[j]);
                matrix[i][j] = r;
                matrix[j][i] = r; // 对称
            }
        }
        return matrix;
    }

    /**
     * 计算多变量之间的 Spearman 相关性矩阵。
     *
     * @param data 多变量数据矩阵 [变量数][样本数]
     * @return Spearman 相关性矩阵
     */
    public static double[][] spearmanCorrMatrix(double[][] data) {
        if (data == null || data.length == 0) {
            throw new IllegalArgumentException("数据矩阵不能为空");
        }
        int p = data.length;
        int n = data[0].length;

        for (int i = 1; i < p; i++) {
            if (data[i].length != n) {
                throw new IllegalArgumentException("各变量的样本数必须一致");
            }
        }

        double[][] matrix = new double[p][p];
        for (int i = 0; i < p; i++) {
            matrix[i][i] = 1.0;
            for (int j = i + 1; j < p; j++) {
                double r = spearman(data[i], data[j]);
                matrix[i][j] = r;
                matrix[j][i] = r;
            }
        }
        return matrix;
    }

    /**
     * 计算两个变量之间的协方差。
     * <p>
     * 公式: cov(x, y) = sum((x_i - x_mean)(y_i - y_mean)) / (n - 1)
     * </p>
     *
     * @param x 第一个变量的数据
     * @param y 第二个变量的数据
     * @return 样本协方差
     */
    public static double covariance(double[] x, double[] y) {
        validate(x, y);
        int n = x.length;

        double xMean = 0.0;
        double yMean = 0.0;
        for (int i = 0; i < n; i++) {
            xMean += x[i];
            yMean += y[i];
        }
        xMean /= n;
        yMean /= n;

        double cov = 0.0;
        for (int i = 0; i < n; i++) {
            cov += (x[i] - xMean) * (y[i] - yMean);
        }
        return cov / (n - 1);
    }

    // ========== 内部工具方法 ==========

    /**
     * 计算数组的秩次（平均秩处理结）。
     * <p>
     * 如果有重复值（结），则取这些位置秩次的平均值。
     * </p>
     *
     * @param data 输入数组
     * @return 秩次数组
     */
    private static double[] rank(double[] data) {
        int n = data.length;
        // 创建索引数组用于排序
        Integer[] indices = new Integer[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }
        // 按数据值排序
        java.util.Arrays.sort(indices, (a, b) -> Double.compare(data[a], data[b]));

        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            // 找到结的范围
            while (j < n - 1 && data[indices[j + 1]] == data[indices[j]]) {
                j++;
            }
            // 结的平均秩
            double avgRank = (i + j) / 2.0 + 1.0; // 秩从1开始
            for (int k = i; k <= j; k++) {
                ranks[indices[k]] = avgRank;
            }
            i = j + 1;
        }
        return ranks;
    }

    /**
     * 统计数组中每个值的重复次数（结）。
     *
     * @param data 输入数组
     * @return 每个重复组的重复次数数组
     */
    private static long[] countTies(double[] data) {
        double[] sorted = java.util.Arrays.copyOf(data, data.length);
        java.util.Arrays.sort(sorted);

        java.util.List<Long> tieCounts = new java.util.ArrayList<>();
        int i = 0;
        while (i < sorted.length) {
            int j = i;
            while (j < sorted.length - 1 && sorted[j + 1] == sorted[j]) {
                j++;
            }
            if (j > i) {
                tieCounts.add((long) (j - i + 1));
            }
            i = j + 1;
        }

        long[] result = new long[tieCounts.size()];
        for (int k = 0; k < tieCounts.size(); k++) {
            result[k] = tieCounts.get(k);
        }
        return result;
    }

    /**
     * 验证输入数据的有效性。
     */
    private static void validate(double[] x, double[] y) {
        if (x == null || y == null) {
            throw new IllegalArgumentException("数据数组不能为null");
        }
        if (x.length == 0) {
            throw new IllegalArgumentException("数据数组不能为空");
        }
        if (x.length != y.length) {
            throw new IllegalArgumentException(
                "两个变量的样本数必须一致: x有" + x.length + "个，y有" + y.length + "个");
        }
        if (x.length < 2) {
            throw new IllegalArgumentException("至少需要2个数据点计算相关系数");
        }
    }
}
