package com.jdatakit.ml.decomposition;

/**
 * 主成分分析（Principal Component Analysis, PCA）。
 * <p>
 * 一种经典的线性降维方法，通过正交变换将高维数据投影到低维空间，
 * 同时尽可能保留数据中的方差信息。
 * </p>
 *
 * <h3>算法原理：</h3>
 * <ul>
 *   <li>数据中心化：减去每列的均值</li>
 *   <li>计算协方差矩阵：C = (1/(n-1)) * X'X</li>
 *   <li>特征值分解：C = V Λ V'，其中V是特征向量矩阵，Λ是特征值对角矩阵</li>
 *   <li>选取前nComponents个最大特征值对应的特征向量作为主成分</li>
 *   <li>投影：将数据投影到主成分空间</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * PCA pca = new PCA();
 * pca.fit(data, 2);  // 降到2维
 * double[][] transformed = pca.transform(data);
 * double[] varianceRatio = pca.getExplainedVarianceRatio();
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class PCA {

    /** 主成分（特征向量）矩阵，每行是一个主成分 */
    private double[][] components;

    /** 各主成分解释的方差 */
    private double[] explainedVariance;

    /** 各主成分解释的方差比例 */
    private double[] explainedVarianceRatio;

    /** 数据均值（用于中心化） */
    private double[] mean;

    /** 主成分数量 */
    private int nComponents;

    /** 原始特征数 */
    private int nFeatures;

    /** 标记模型是否已拟合 */
    private boolean fitted;

    /**
     * 默认构造函数。
     */
    public PCA() {
        this.fitted = false;
    }

    /**
     * 拟合PCA模型并同时进行数据转换。
     * <p>
     * 等价于先调用fit再调用transform。
     * </p>
     *
     * @param X            数据矩阵，每行一个样本
     * @param nComponents  要保留的主成分数量
     * @return 降维后的数据矩阵
     */
    public double[][] fitTransform(double[][] X, int nComponents) {
        fit(X, nComponents);
        return transform(X);
    }

    /**
     * 拟合PCA模型。
     * <p>
     * 计算数据的协方差矩阵并进行特征值分解，选取指定数量的主成分。
     * </p>
     *
     * @param X            数据矩阵，每行一个样本
     * @param nComponents  要保留的主成分数量，不能大于 min(样本数, 特征数)
     * @throws IllegalArgumentException 如果参数无效
     */
    public void fit(double[][] X, int nComponents) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("输入数据不能为null或空");
        }
        if (nComponents <= 0) {
            throw new IllegalArgumentException("主成分数量必须大于0，当前值：" + nComponents);
        }

        int n = X.length;
        int p = X[0].length;

        if (nComponents > Math.min(n, p)) {
            throw new IllegalArgumentException(
                    "主成分数量不能大于 min(样本数, 特征数) = " + Math.min(n, p));
        }

        this.nFeatures = p;
        this.nComponents = nComponents;

        // 1. 数据中心化
        this.mean = new double[p];
        for (int j = 0; j < p; j++) {
            double sum = 0;
            for (int i = 0; i < n; i++) {
                sum += X[i][j];
            }
            mean[j] = sum / n;
        }

        double[][] Xc = new double[n][p];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < p; j++) {
                Xc[i][j] = X[i][j] - mean[j];
            }
        }

        // 2. 计算协方差矩阵 C = (1/(n-1)) * X'X
        double[][] cov = new double[p][p];
        double scale = 1.0 / (n - 1);
        for (int i = 0; i < p; i++) {
            for (int j = i; j < p; j++) {
                double sum = 0;
                for (int k = 0; k < n; k++) {
                    sum += Xc[k][i] * Xc[k][j];
                }
                cov[i][j] = sum * scale;
                cov[j][i] = cov[i][j]; // 对称矩阵
            }
        }

        // 3. 特征值分解（使用雅可比方法）
        double[] eigenvalues = new double[p];
        double[][] eigenvectors = new double[p][p];
        jacobiEigenvalue(cov, eigenvalues, eigenvectors);

        // 4. 按特征值降序排列
        Integer[] indices = new Integer[p];
        for (int i = 0; i < p; i++) {
            indices[i] = i;
        }
        Arrays.sort(indices, (a, b) -> Double.compare(eigenvalues[b], eigenvalues[a]));

        // 5. 选取前nComponents个主成分
        this.components = new double[nComponents][p];
        this.explainedVariance = new double[nComponents];
        this.explainedVarianceRatio = new double[nComponents];

        double totalVariance = 0;
        for (int i = 0; i < p; i++) {
            totalVariance += Math.max(0, eigenvalues[i]);
        }

        for (int i = 0; i < nComponents; i++) {
            int idx = indices[i];
            this.explainedVariance[i] = Math.max(0, eigenvalues[idx]);
            this.explainedVarianceRatio[i] = totalVariance > 0
                    ? explainedVariance[i] / totalVariance : 0;
            // 特征向量作为主成分（行向量）
            for (int j = 0; j < p; j++) {
                this.components[i][j] = eigenvectors[j][idx];
            }
        }

        this.fitted = true;
    }

    /**
     * 将数据投影到主成分空间（降维）。
     *
     * @param X 数据矩阵，每行一个样本
     * @return 降维后的数据矩阵
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[][] transform(double[][] X) {
        checkFitted();
        int n = X.length;
        double[][] result = new double[n][nComponents];

        for (int i = 0; i < n; i++) {
            // 中心化
            double[] centered = new double[nFeatures];
            for (int j = 0; j < nFeatures; j++) {
                centered[j] = X[i][j] - mean[j];
            }
            // 投影到主成分空间
            for (int c = 0; c < nComponents; c++) {
                double sum = 0;
                for (int j = 0; j < nFeatures; j++) {
                    sum += centered[j] * components[c][j];
                }
                result[i][c] = sum;
            }
        }
        return result;
    }

    /**
     * 获取主成分矩阵。
     *
     * @return 主成分矩阵，components[i]为第i个主成分向量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[][] getComponents() {
        checkFitted();
        double[][] copy = new double[components.length][];
        for (int i = 0; i < components.length; i++) {
            copy[i] = components[i].clone();
        }
        return copy;
    }

    /**
     * 获取各主成分解释的方差。
     *
     * @return 方差数组
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getExplainedVariance() {
        checkFitted();
        return explainedVariance.clone();
    }

    /**
     * 获取各主成分解释的方差比例。
     *
     * @return 方差比例数组，总和 <= 1
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getExplainedVarianceRatio() {
        checkFitted();
        return explainedVarianceRatio.clone();
    }

    /**
     * 获取主成分数量。
     *
     * @return 主成分数量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int getNComponents() {
        checkFitted();
        return nComponents;
    }

    /**
     * 雅可比方法求实对称矩阵的特征值和特征向量。
     * <p>
     * 通过一系列旋转操作将矩阵化为对角形式。
     * </p>
     *
     * @param A             输入的实对称矩阵（会被修改）
     * @param eigenvalues   输出的特征值数组
     * @param eigenvectors  输出的特征向量矩阵（列向量）
     */
    private void jacobiEigenvalue(double[][] A, double[] eigenvalues, double[][] eigenvectors) {
        int n = A.length;
        // 复制矩阵，避免修改原始数据
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, a[i], 0, n);
        }

        // 初始化特征向量为单位矩阵
        for (int i = 0; i < n; i++) {
            Arrays.fill(eigenvectors[i], 0);
            eigenvectors[i][i] = 1.0;
        }

        // 最大迭代次数
        int maxIter = 100 * n * n;
        for (int iter = 0; iter < maxIter; iter++) {
            // 找到最大非对角元素
            int p = 0, q = 1;
            double maxOffDiag = Math.abs(a[0][1]);
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    if (Math.abs(a[i][j]) > maxOffDiag) {
                        maxOffDiag = Math.abs(a[i][j]);
                        p = i;
                        q = j;
                    }
                }
            }

            // 收敛检查
            if (maxOffDiag < 1e-12) {
                break;
            }

            // 计算旋转角度
            double theta;
            if (Math.abs(a[p][p] - a[q][q]) < 1e-15) {
                theta = Math.PI / 4;
            } else {
                theta = 0.5 * Math.atan2(2.0 * a[p][q], a[p][p] - a[q][q]);
            }

            double c = Math.cos(theta);
            double s = Math.sin(theta);

            // 应用Givens旋转
            double[][] newA = new double[n][n];
            for (int i = 0; i < n; i++) {
                System.arraycopy(a[i], 0, newA[i], 0, n);
            }

            newA[p][p] = c * c * a[p][p] + 2 * s * c * a[p][q] + s * s * a[q][q];
            newA[q][q] = s * s * a[p][p] - 2 * s * c * a[p][q] + c * c * a[q][q];
            newA[p][q] = 0;
            newA[q][p] = 0;

            for (int i = 0; i < n; i++) {
                if (i != p && i != q) {
                    newA[i][p] = c * a[i][p] + s * a[i][q];
                    newA[p][i] = newA[i][p];
                    newA[i][q] = -s * a[i][p] + c * a[i][q];
                    newA[q][i] = newA[i][q];
                }
            }

            // 更新特征向量
            for (int i = 0; i < n; i++) {
                double vp = eigenvectors[i][p];
                double vq = eigenvectors[i][q];
                eigenvectors[i][p] = c * vp + s * vq;
                eigenvectors[i][q] = -s * vp + c * vq;
            }

            a = newA;
        }

        // 提取特征值
        for (int i = 0; i < n; i++) {
            eigenvalues[i] = a[i][i];
        }
    }

    /**
     * 检查模型是否已拟合。
     */
    private void checkFitted() {
        if (!fitted) {
            throw new IllegalStateException("模型尚未训练，请先调用fit()方法");
        }
    }

    // 需要的工具类导入
    private static class Arrays {
        static void fill(double[] a, double val) {
            java.util.Arrays.fill(a, val);
        }

        static void fill(int[] a, int val) {
            java.util.Arrays.fill(a, val);
        }

        static <T> void sort(T[] a, java.util.Comparator<? super T> c) {
            java.util.Arrays.sort(a, c);
        }
    }
}
