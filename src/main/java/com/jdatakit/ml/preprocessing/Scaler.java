package com.jdatakit.ml.preprocessing;

/**
 * 数据预处理缩放器工具类。
 * <p>
 * 提供三种常用的特征缩放方法：标准化（Z-Score）、归一化（MinMax）、鲁棒缩放（Robust Scaler）。
 * 每种缩放器都支持一维和二维数组的fit/transform操作。
 * </p>
 *
 * <h3>缩放方法：</h3>
 * <ul>
 *   <li><b>StandardScaler</b>：z = (x - μ) / σ，适用于正态分布数据</li>
 *   <li><b>MinMaxScaler</b>：z = (x - min) / (max - min)，将数据缩放到[0,1]</li>
 *   <li><b>RobustScaler</b>：z = (x - median) / IQR，对异常值鲁棒</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * Scaler.StandardScaler scaler = new Scaler.StandardScaler();
 * scaler.fit(data);
 * double[][] scaled = scaler.transform(data);
 * double[][] original = scaler.inverseTransform(scaled);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public final class Scaler {

    /**
     * 私有构造函数，防止实例化工具类。
     */
    private Scaler() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    // ========================= StandardScaler =========================

    /**
     * 标准化缩放器（Z-Score标准化）。
     * <p>
     * 将特征转换为均值为0、标准差为1的分布。
     * z = (x - mean) / std
     * </p>
     *
     * <p>适用场景：特征近似正态分布，或算法对特征尺度敏感（如SVM、KNN、神经网络）。</p>
     */
    public static class StandardScaler {

        /** 每个特征的均值 */
        private double[] mean;

        /** 每个特征的标准差 */
        private double[] std;

        /** 特征数量 */
        private int nFeatures;

        /** 标记是否已拟合 */
        private boolean fitted;

        /**
         * 默认构造函数。
         */
        public StandardScaler() {
            this.fitted = false;
        }

        /**
         * 拟合一维数据（单特征）。
         *
         * @param data 一维数据数组
         */
        public void fit(double[] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = 1;
            this.mean = new double[]{computeMean(data)};
            this.std = new double[]{computeStd(data, mean[0])};
            this.fitted = true;
        }

        /**
         * 拟合二维数据（按列计算每个特征的统计量）。
         *
         * @param data 二维数据矩阵，每行一个样本，每列一个特征
         */
        public void fit(double[][] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = data[0].length;
            this.mean = new double[nFeatures];
            this.std = new double[nFeatures];

            for (int j = 0; j < nFeatures; j++) {
                double[] column = extractColumn(data, j);
                mean[j] = computeMean(column);
                std[j] = computeStd(column, mean[j]);
            }
            this.fitted = true;
        }

        /**
         * 转换一维数据。
         *
         * @param data 一维数据数组
         * @return 标准化后的数组
         */
        public double[] transform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            for (int i = 0; i < data.length; i++) {
                result[i] = std[0] == 0 ? 0.0 : (data[i] - mean[0]) / std[0];
            }
            return result;
        }

        /**
         * 转换二维数据（按列标准化）。
         *
         * @param data 二维数据矩阵
         * @return 标准化后的矩阵
         */
        public double[][] transform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    result[i][j] = std[j] == 0 ? 0.0 : (data[i][j] - mean[j]) / std[j];
                }
            }
            return result;
        }

        /**
         * 拟合并转换一维数据。
         *
         * @param data 一维数据
         * @return 标准化后的数组
         */
        public double[] fitTransform(double[] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 拟合并转换二维数据。
         *
         * @param data 二维数据
         * @return 标准化后的矩阵
         */
        public double[][] fitTransform(double[][] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 逆转换：将标准化数据还原为原始尺度。
         *
         * @param data 标准化后的一维数据
         * @return 原始尺度的数据
         */
        public double[] inverseTransform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            for (int i = 0; i < data.length; i++) {
                result[i] = data[i] * std[0] + mean[0];
            }
            return result;
        }

        /**
         * 逆转换二维数据。
         *
         * @param data 标准化后的二维数据
         * @return 原始尺度的数据
         */
        public double[][] inverseTransform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    result[i][j] = data[i][j] * std[j] + mean[j];
                }
            }
            return result;
        }

        /**
         * 获取每个特征的均值。
         *
         * @return 均值数组
         */
        public double[] getMean() {
            checkFitted();
            return mean.clone();
        }

        /**
         * 获取每个特征的标准差。
         *
         * @return 标准差数组
         */
        public double[] getStd() {
            checkFitted();
            return std.clone();
        }

        private void checkFitted() {
            if (!fitted) {
                throw new IllegalStateException("缩放器尚未拟合，请先调用fit()方法");
            }
        }
    }

    // ========================= MinMaxScaler =========================

    /**
     * 最小-最大归一化缩放器。
     * <p>
     * 将特征线性缩放到指定范围（默认[0, 1]）。
     * z = (x - min) / (max - min) * (featureMax - featureMin) + featureMin
     * </p>
     *
     * <p>适用场景：特征分布非正态，或需要将特征约束到固定范围。</p>
     */
    public static class MinMaxScaler {

        /** 每个特征的最小值 */
        private double[] min;

        /** 每个特征的最大值 */
        private double[] max;

        /** 目标范围下界 */
        private final double featureMin;

        /** 目标范围上界 */
        private final double featureMax;

        /** 特征数量 */
        private int nFeatures;

        /** 标记是否已拟合 */
        private boolean fitted;

        /**
         * 默认构造函数，将数据缩放到[0, 1]。
         */
        public MinMaxScaler() {
            this(0.0, 1.0);
        }

        /**
         * 指定目标范围的构造函数。
         *
         * @param featureMin 目标范围下界
         * @param featureMax 目标范围上界
         */
        public MinMaxScaler(double featureMin, double featureMax) {
            if (featureMin >= featureMax) {
                throw new IllegalArgumentException("目标范围下界必须小于上界");
            }
            this.featureMin = featureMin;
            this.featureMax = featureMax;
            this.fitted = false;
        }

        /**
         * 拟合一维数据。
         *
         * @param data 一维数据数组
         */
        public void fit(double[] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = 1;
            double minVal = Double.MAX_VALUE;
            double maxVal = Double.MIN_VALUE;
            for (double v : data) {
                minVal = Math.min(minVal, v);
                maxVal = Math.max(maxVal, v);
            }
            this.min = new double[]{minVal};
            this.max = new double[]{maxVal};
            this.fitted = true;
        }

        /**
         * 拟合二维数据（按列计算min和max）。
         *
         * @param data 二维数据矩阵
         */
        public void fit(double[][] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = data[0].length;
            this.min = new double[nFeatures];
            this.max = new double[nFeatures];
            java.util.Arrays.fill(min, Double.MAX_VALUE);
            java.util.Arrays.fill(max, Double.MIN_VALUE);

            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    min[j] = Math.min(min[j], data[i][j]);
                    max[j] = Math.max(max[j], data[i][j]);
                }
            }
            this.fitted = true;
        }

        /**
         * 转换一维数据。
         *
         * @param data 一维数据
         * @return 归一化后的数组
         */
        public double[] transform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            double range = max[0] - min[0];
            for (int i = 0; i < data.length; i++) {
                result[i] = range == 0 ? featureMin
                        : (data[i] - min[0]) / range * (featureMax - featureMin) + featureMin;
            }
            return result;
        }

        /**
         * 转换二维数据。
         *
         * @param data 二维数据
         * @return 归一化后的矩阵
         */
        public double[][] transform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    double range = max[j] - min[j];
                    result[i][j] = range == 0 ? featureMin
                            : (data[i][j] - min[j]) / range * (featureMax - featureMin) + featureMin;
                }
            }
            return result;
        }

        /**
         * 拟合并转换一维数据。
         *
         * @param data 一维数据
         * @return 归一化后的数组
         */
        public double[] fitTransform(double[] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 拟合并转换二维数据。
         *
         * @param data 二维数据
         * @return 归一化后的矩阵
         */
        public double[][] fitTransform(double[][] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 逆转换。
         *
         * @param data 归一化后的一维数据
         * @return 原始尺度数据
         */
        public double[] inverseTransform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            double range = max[0] - min[0];
            for (int i = 0; i < data.length; i++) {
                result[i] = (data[i] - featureMin) / (featureMax - featureMin) * range + min[0];
            }
            return result;
        }

        /**
         * 逆转换二维数据。
         *
         * @param data 归一化后的二维数据
         * @return 原始尺度数据
         */
        public double[][] inverseTransform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    double range = max[j] - min[j];
                    result[i][j] = (data[i][j] - featureMin) / (featureMax - featureMin) * range + min[j];
                }
            }
            return result;
        }

        private void checkFitted() {
            if (!fitted) {
                throw new IllegalStateException("缩放器尚未拟合，请先调用fit()方法");
            }
        }
    }

    // ========================= RobustScaler =========================

    /**
     * 鲁棒缩放器（基于中位数和IQR）。
     * <p>
     * 使用中位数和四分位距（IQR = Q3 - Q1）进行缩放，对异常值不敏感。
     * z = (x - median) / IQR
     * </p>
     *
     * <p>适用场景：数据中存在异常值或离群点。</p>
     */
    public static class RobustScaler {

        /** 每个特征的中位数 */
        private double[] median;

        /** 每个特征的四分位距 IQR = Q3 - Q1 */
        private double[] iqr;

        /** 特征数量 */
        private int nFeatures;

        /** 标记是否已拟合 */
        private boolean fitted;

        /**
         * 默认构造函数。
         */
        public RobustScaler() {
            this.fitted = false;
        }

        /**
         * 拟合一维数据。
         *
         * @param data 一维数据数组
         */
        public void fit(double[] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = 1;
            double[] sorted = data.clone();
            java.util.Arrays.sort(sorted);
            this.median = new double[]{computeMedian(sorted)};
            double q1 = computePercentile(sorted, 25);
            double q3 = computePercentile(sorted, 75);
            this.iqr = new double[]{q3 - q1};
            this.fitted = true;
        }

        /**
         * 拟合二维数据（按列计算中位数和IQR）。
         *
         * @param data 二维数据矩阵
         */
        public void fit(double[][] data) {
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("输入数据不能为null或空");
            }
            this.nFeatures = data[0].length;
            this.median = new double[nFeatures];
            this.iqr = new double[nFeatures];

            for (int j = 0; j < nFeatures; j++) {
                double[] column = extractColumn(data, j);
                java.util.Arrays.sort(column);
                median[j] = computeMedian(column);
                double q1 = computePercentile(column, 25);
                double q3 = computePercentile(column, 75);
                iqr[j] = q3 - q1;
            }
            this.fitted = true;
        }

        /**
         * 转换一维数据。
         *
         * @param data 一维数据
         * @return 鲁棒缩放后的数组
         */
        public double[] transform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            for (int i = 0; i < data.length; i++) {
                result[i] = iqr[0] == 0 ? 0.0 : (data[i] - median[0]) / iqr[0];
            }
            return result;
        }

        /**
         * 转换二维数据。
         *
         * @param data 二维数据
         * @return 鲁棒缩放后的矩阵
         */
        public double[][] transform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    result[i][j] = iqr[j] == 0 ? 0.0 : (data[i][j] - median[j]) / iqr[j];
                }
            }
            return result;
        }

        /**
         * 拟合并转换一维数据。
         *
         * @param data 一维数据
         * @return 缩放后的数组
         */
        public double[] fitTransform(double[] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 拟合并转换二维数据。
         *
         * @param data 二维数据
         * @return 缩放后的矩阵
         */
        public double[][] fitTransform(double[][] data) {
            fit(data);
            return transform(data);
        }

        /**
         * 逆转换。
         *
         * @param data 缩放后的一维数据
         * @return 原始尺度数据
         */
        public double[] inverseTransform(double[] data) {
            checkFitted();
            double[] result = new double[data.length];
            for (int i = 0; i < data.length; i++) {
                result[i] = data[i] * iqr[0] + median[0];
            }
            return result;
        }

        /**
         * 逆转换二维数据。
         *
         * @param data 缩放后的二维数据
         * @return 原始尺度数据
         */
        public double[][] inverseTransform(double[][] data) {
            checkFitted();
            double[][] result = new double[data.length][nFeatures];
            for (int i = 0; i < data.length; i++) {
                for (int j = 0; j < nFeatures; j++) {
                    result[i][j] = data[i][j] * iqr[j] + median[j];
                }
            }
            return result;
        }

        private void checkFitted() {
            if (!fitted) {
                throw new IllegalStateException("缩放器尚未拟合，请先调用fit()方法");
            }
        }
    }

    // ========================= 通用辅助方法 =========================

    /**
     * 计算均值。
     *
     * @param data 数据数组
     * @return 均值
     */
    private static double computeMean(double[] data) {
        double sum = 0;
        for (double v : data) {
            sum += v;
        }
        return sum / data.length;
    }

    /**
     * 计算标准差。
     *
     * @param data 数据数组
     * @param mean 均值
     * @return 标准差
     */
    private static double computeStd(double[] data, double mean) {
        double sumSq = 0;
        for (double v : data) {
            double diff = v - mean;
            sumSq += diff * diff;
        }
        return Math.sqrt(sumSq / data.length);
    }

    /**
     * 计算中位数（要求已排序）。
     *
     * @param sorted 已排序数组
     * @return 中位数
     */
    private static double computeMedian(double[] sorted) {
        int n = sorted.length;
        if (n % 2 == 0) {
            return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
        } else {
            return sorted[n / 2];
        }
    }

    /**
     * 计算百分位数（线性插值法）。
     *
     * @param sorted    已排序数组
     * @param percentile 百分位数（0-100）
     * @return 百分位数对应的值
     */
    private static double computePercentile(double[] sorted, double percentile) {
        if (sorted.length == 1) return sorted[0];
        double index = percentile / 100.0 * (sorted.length - 1);
        int lower = (int) Math.floor(index);
        int upper = (int) Math.ceil(index);
        if (lower == upper) {
            return sorted[lower];
        }
        double fraction = index - lower;
        return sorted[lower] * (1 - fraction) + sorted[upper] * fraction;
    }

    /**
     * 提取二维数组的某一列。
     *
     * @param data 二维数组
     * @param col  列索引
     * @return 列数据数组
     */
    private static double[] extractColumn(double[][] data, int col) {
        double[] column = new double[data.length];
        for (int i = 0; i < data.length; i++) {
            column[i] = data[i][col];
        }
        return column;
    }
}
