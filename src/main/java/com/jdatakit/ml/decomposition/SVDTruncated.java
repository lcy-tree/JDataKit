package com.jdatakit.ml.decomposition;

import java.util.Arrays;

/**
 * 截断SVD分解（Truncated Singular Value Decomposition）。
 * <p>
 * SVD将矩阵分解为 X = U Σ V'，截断SVD只保留前k个最大的奇异值及其对应的向量。
 * 常用于降维、潜在语义分析（LSA）和推荐系统中的矩阵降噪。
 * </p>
 *
 * <h3>与PCA的区别：</h3>
 * <ul>
 *   <li>PCA需要先中心化数据，截断SVD不需要</li>
 *   <li>截断SVD可以直接应用于稀疏矩阵</li>
 *   <li>PCA的主成分 = 截断SVD的右奇异向量（对中心化数据而言）</li>
 * </ul>
 *
 * <h3>数学原理：</h3>
 * <ul>
 *   <li>计算 X'X 的特征值分解得到 V（右奇异向量）</li>
 *   <li>奇异值 σ_i = √λ_i</li>
 *   <li>左奇异向量 u_i = X v_i / σ_i</li>
 *   <li>截断保留前k个奇异三元组</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * SVDTruncated svd = new SVDTruncated();
 * svd.fit(data, 5);  // 保留前5个成分
 * double[][] transformed = svd.transform(data);
 * double[] singularValues = svd.getSingularValues();
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public class SVDTruncated {

    /** 左奇异向量矩阵 U（每列一个向量） */
    private double[][] U;

    /** 奇异值数组 Σ */
    private double[] singularValues;

    /** 右奇异向量矩阵 V'（每行一个向量） */
    private double[][] Vt;

    /** 截断维度 */
    private int nComponents;

    /** 原始特征数 */
    private int nFeatures;

    /** 标记模型是否已拟合 */
    private boolean fitted;

    /**
     * 默认构造函数。
     */
    public SVDTruncated() {
        this.fitted = false;
    }

    /**
     * 拟合SVD模型。
     *
     * @param X            数据矩阵，每行一个样本
     * @param nComponents  要保留的奇异值/向量数量
     * @throws IllegalArgumentException 如果参数无效
     */
    public void fit(double[][] X, int nComponents) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("输入数据不能为null或空");
        }
        if (nComponents <= 0) {
            throw new IllegalArgumentException("截断维度必须大于0，当前值：" + nComponents);
        }

        int n = X.length;
        int p = X[0].length;
        int maxComponents = Math.min(n, p);

        if (nComponents > maxComponents) {
            throw new IllegalArgumentException(
                    "截断维度不能大于 min(样本数, 特征数) = " + maxComponents);
        }

        this.nFeatures = p;
        this.nComponents = nComponents;

        // 计算 X'X 的特征值分解
        // X'X 是 p×p 的对称半正定矩阵
        double[][] XtX = new double[p][p];
        for (int i = 0; i < p; i++) {
            for (int j = i; j < p; j++) {
                double sum = 0;
                for (int k = 0; k < n; k++) {
                    sum += X[k][i] * X[k][j];
                }
                XtX[i][j] = sum;
                XtX[j][i] = sum;
            }
        }

        // 雅可比方法特征值分解
        double[] eigenvalues = new double[p];
        double[][] eigenvectors = new double[p][p];
        jacobiEigenvalue(XtX, eigenvalues, eigenvectors);

        // 按特征值降序排列
        Integer[] indices = new Integer[p];
        for (int i = 0; i < p; i++) {
            indices[i] = i;
        }
        Arrays.sort(indices, (a, b) -> Double.compare(eigenvalues[b], eigenvalues[a]));

        // 取前nComponents个
        this.singularValues = new double[nComponents];
        this.Vt = new double[nComponents][p];
        this.U = new double[n][nComponents];

        for (int k = 0; k < nComponents; k++) {
            int idx = indices[k];
            double lambda = Math.max(0, eigenvalues[idx]);
            double sigma = Math.sqrt(lambda);
            singularValues[k] = sigma;

            // 右奇异向量
            for (int j = 0; j < p; j++) {
                Vt[k][j] = eigenvectors[j][idx];
            }

            // 左奇异向量：u = X * v / σ
            if (sigma > 1e-12) {
                for (int i = 0; i < n; i++) {
                    double sum = 0;
                    for (int j = 0; j < p; j++) {
                        sum += X[i][j] * Vt[k][j];
                    }
                    U[i][k] = sum / sigma;
                }
            }
        }

        this.fitted = true;
    }

    /**
     * 拟合并同时转换数据。
     * <p>
     * 等价于 fit(X, nComponents) + transform(X)。
     * </p>
     *
     * @param X            数据矩阵
     * @param nComponents  截断维度
     * @return 降维后的数据矩阵
     */
    public double[][] fitTransform(double[][] X, int nComponents) {
        fit(X, nComponents);
        return transform(X);
    }

    /**
     * 将数据投影到SVD的左奇异向量空间。
     * <p>
     * 降维后的数据 = X * V * Σ^(-1)（等价于U在原始数据上的投影）
     * 实际上直接返回 X * V 的前nComponents列。
     * </p>
     *
     * @param X 数据矩阵
     * @return 降维后的数据矩阵，每行nComponents维
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[][] transform(double[][] X) {
        checkFitted();
        int n = X.length;
        double[][] result = new double[n][nComponents];

        // result = X * Vt'，即 result[i][k] = Σ_j X[i][j] * Vt[k][j]
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < nComponents; k++) {
                double sum = 0;
                for (int j = 0; j < nFeatures; j++) {
                    sum += X[i][j] * Vt[k][j];
                }
                result[i][k] = sum;
            }
        }
        return result;
    }

    /**
     * 获取奇异值数组。
     *
     * @return 奇异值（按降序排列）
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getSingularValues() {
        checkFitted();
        return singularValues.clone();
    }

    /**
     * 获取左奇异向量矩阵 U。
     *
     * @return U矩阵，U[i][k]表示第i个样本在第k个左奇异向量上的分量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[][] getU() {
        checkFitted();
        double[][] copy = new double[U.length][];
        for (int i = 0; i < U.length; i++) {
            copy[i] = U[i].clone();
        }
        return copy;
    }

    /**
     * 获取右奇异向量矩阵 V'。
     *
     * @return V'矩阵，Vt[k]表示第k个右奇异向量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[][] getVt() {
        checkFitted();
        double[][] copy = new double[Vt.length][];
        for (int i = 0; i < Vt.length; i++) {
            copy[i] = Vt[i].clone();
        }
        return copy;
    }

    /**
     * 获取各成分解释的方差比例。
     * <p>
     * 方差比例 = σ_i² / Σ σ_j²
     * </p>
     *
     * @return 方差比例数组
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getExplainedVarianceRatio() {
        checkFitted();
        double totalVar = 0;
        for (double s : singularValues) {
            totalVar += s * s;
        }
        double[] ratio = new double[nComponents];
        for (int i = 0; i < nComponents; i++) {
            ratio[i] = totalVar > 0 ? (singularValues[i] * singularValues[i]) / totalVar : 0;
        }
        return ratio;
    }

    /**
     * 雅可比方法求实对称矩阵的特征值和特征向量。
     *
     * @param A             输入的实对称矩阵（会被修改）
     * @param eigenvalues   输出的特征值数组
     * @param eigenvectors  输出的特征向量矩阵
     */
    private void jacobiEigenvalue(double[][] A, double[] eigenvalues, double[][] eigenvectors) {
        int n = A.length;
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, a[i], 0, n);
        }

        // 初始化为单位矩阵
        for (int i = 0; i < n; i++) {
            Arrays.fill(eigenvectors[i], 0);
            eigenvectors[i][i] = 1.0;
        }

        int maxIter = 100 * n * n;
        for (int iter = 0; iter < maxIter; iter++) {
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

            if (maxOffDiag < 1e-12) {
                break;
            }

            double theta;
            if (Math.abs(a[p][p] - a[q][q]) < 1e-15) {
                theta = Math.PI / 4;
            } else {
                theta = 0.5 * Math.atan2(2.0 * a[p][q], a[p][p] - a[q][q]);
            }

            double c = Math.cos(theta);
            double s = Math.sin(theta);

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

            for (int i = 0; i < n; i++) {
                double vp = eigenvectors[i][p];
                double vq = eigenvectors[i][q];
                eigenvectors[i][p] = c * vp + s * vq;
                eigenvectors[i][q] = -s * vp + c * vq;
            }

            a = newA;
        }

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
}
