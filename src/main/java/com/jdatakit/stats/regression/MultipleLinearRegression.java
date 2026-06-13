package com.jdatakit.stats.regression;

import java.util.Arrays;

/**
 * 多元线性回归实现（正规方程法）。
 * <p>
 * 多元线性回归模型为 y = X * beta + epsilon，其中：
 * <ul>
 *   <li>X 为 n x p 设计矩阵（n 个样本，p 个特征）</li>
 *   <li>y 为 n x 1 响应向量</li>
 *   <li>beta 为 p x 1 回归系数向量</li>
 * </ul>
 * 使用正规方程（Normal Equation）求解：
 * <pre>
 *   beta = (X'X)^{-1} X'y
 * </pre>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   double[][] X = {{1, 2}, {1, 3}, {1, 5}, {1, 7}};
 *   double[] y = {1.5, 2.5, 4.5, 6.5};
 *   MultipleLinearRegression mlr = new MultipleLinearRegression();
 *   mlr.fit(X, y);
 *   double[] beta = mlr.getCoefficients();
 *   double predicted = mlr.predict(new double[]{1, 6});
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public class MultipleLinearRegression {

    /** 回归系数向量（包含截距项） */
    private double[] coefficients;

    /** 残差向量 */
    private double[] residuals;

    /** R^2 值 */
    private double rSquared;

    /** 调整 R^2 值 */
    private double adjustedRSquared;

    /** 是否已拟合 */
    private boolean fitted;

    /**
     * 创建多元线性回归实例。
     */
    public MultipleLinearRegression() {
        this.fitted = false;
    }

    /**
     * 使用正规方程拟合多元线性回归模型。
     * <p>
     * 步骤：
     * <ol>
     *   <li>计算 X'X（p x p 矩阵）</li>
     *   <li>计算 X'y（p x 1 向量）</li>
     *   <li>求解 (X'X)^{-1} X'y</li>
     * </ol>
     * 如果输入矩阵未包含截距列（常数列1），将自动添加。
     * </p>
     *
     * @param X 设计矩阵，形状 [n][p]，n 为样本数，p 为特征数
     * @param y 响应向量，长度为 n
     * @return 拟合后的回归系数
     * @throws IllegalArgumentException 如果维度不匹配或数据不足
     */
    public double[] fit(double[][] X, double[] y) {
        if (X == null || y == null) {
            throw new IllegalArgumentException("数据矩阵和响应向量不能为null");
        }
        int n = X.length;
        if (n == 0) {
            throw new IllegalArgumentException("数据矩阵不能为空");
        }
        if (y.length != n) {
            throw new IllegalArgumentException(
                "样本数不匹配: X有" + n + "行，y有" + y.length + "个元素");
        }

        int p = X[0].length;

        // 检查是否需要添加截距列（如果第一列不是全1，则自动添加）
        boolean needsIntercept = true;
        boolean allOne = true;
        for (int i = 0; i < n; i++) {
            if (X[i].length != p) {
                throw new IllegalArgumentException("X矩阵第" + i + "行长度与第0行不一致");
            }
            if (X[i][0] != 1.0) {
                allOne = false;
                break;
            }
        }
        needsIntercept = !allOne;

        double[][] XDesign;
        int totalP;
        if (needsIntercept) {
            // 添加截距列
            XDesign = new double[n][p + 1];
            totalP = p + 1;
            for (int i = 0; i < n; i++) {
                XDesign[i][0] = 1.0;
                System.arraycopy(X[i], 0, XDesign[i], 1, p);
            }
        } else {
            XDesign = X;
            totalP = p;
        }

        if (n < totalP) {
            throw new IllegalArgumentException(
                "样本数(" + n + ")必须大于特征数(" + totalP + ")（含截距项）");
        }

        // 计算 X'X
        double[][] XtX = matMul(transpose(XDesign), XDesign);

        // 计算 X'y
        double[] XtY = matVecMul(transpose(XDesign), y);

        // 使用高斯消元法求解正规方程
        this.coefficients = solveLinearSystem(XtX, XtY);

        // 计算残差
        double[] yPred = new double[n];
        for (int i = 0; i < n; i++) {
            yPred[i] = dot(XDesign[i], coefficients);
        }
        this.residuals = new double[n];
        for (int i = 0; i < n; i++) {
            this.residuals[i] = y[i] - yPred[i];
        }

        // 计算 R^2
        double yMean = 0.0;
        for (double v : y) {
            yMean += v;
        }
        yMean /= n;

        double ssRes = 0.0;
        double ssTot = 0.0;
        for (int i = 0; i < n; i++) {
            ssRes += residuals[i] * residuals[i];
            double dy = y[i] - yMean;
            ssTot += dy * dy;
        }

        this.rSquared = (ssTot == 0.0) ? 1.0 : 1.0 - ssRes / ssTot;

        // 调整 R^2
        this.adjustedRSquared = (n <= totalP) ? rSquared :
            1.0 - (1.0 - rSquared) * (n - 1.0) / (n - totalP - 1.0);

        this.fitted = true;

        return Arrays.copyOf(coefficients, coefficients.length);
    }

    /**
     * 使用拟合模型进行预测。
     *
     * @param x 特征向量（不含截距项，截距会自动添加）
     * @return 预测值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double predict(double[] x) {
        ensureFitted();
        if (x.length == coefficients.length - 1) {
            // 不含截距项，自动添加
            double[] xDesign = new double[x.length + 1];
            xDesign[0] = 1.0;
            System.arraycopy(x, 0, xDesign, 1, x.length);
            return dot(xDesign, coefficients);
        } else if (x.length == coefficients.length) {
            return dot(x, coefficients);
        } else {
            throw new IllegalArgumentException(
                "特征维度(" + x.length + ")与模型不匹配（期望" +
                (coefficients.length - 1) + "个特征）");
        }
    }

    /**
     * 批量预测。
     *
     * @param X 设计矩阵，每行为一个样本
     * @return 预测值数组
     */
    public double[] predictBatch(double[][] X) {
        double[] predictions = new double[X.length];
        for (int i = 0; i < X.length; i++) {
            predictions[i] = predict(X[i]);
        }
        return predictions;
    }

    /**
     * 获取回归系数向量。
     *
     * @return 回归系数数组（第一个元素为截距，后续为各特征的系数）
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getCoefficients() {
        ensureFitted();
        return Arrays.copyOf(coefficients, coefficients.length);
    }

    /**
     * 获取决定系数 R^2。
     *
     * @return R^2 值
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getRSquared() {
        ensureFitted();
        return rSquared;
    }

    /**
     * 获取调整后的 R^2 值。
     * <p>
     * 调整 R^2 考虑了特征数量的影响，防止过多特征导致的过拟合。
     * </p>
     *
     * @return 调整后的 R^2
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double getAdjustedRSquared() {
        ensureFitted();
        return adjustedRSquared;
    }

    /**
     * 获取残差数组。
     *
     * @return 残差数组的副本
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public double[] getResiduals() {
        ensureFitted();
        return Arrays.copyOf(residuals, residuals.length);
    }

    /**
     * 获取特征数量（不含截距项）。
     *
     * @return 特征数量
     * @throws IllegalStateException 如果模型尚未拟合
     */
    public int getFeatureCount() {
        ensureFitted();
        return coefficients.length - 1;
    }

    // ========== 线性代数工具方法 ==========

    /**
     * 计算两个向量的点积。
     */
    private static double dot(double[] a, double[] b) {
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * 矩阵转置。
     */
    private static double[][] transpose(double[][] mat) {
        int rows = mat.length;
        int cols = mat[0].length;
        double[][] result = new double[cols][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result[j][i] = mat[i][j];
            }
        }
        return result;
    }

    /**
     * 矩阵乘法。
     */
    private static double[][] matMul(double[][] a, double[][] b) {
        int m = a.length;
        int k = b.length;
        int n = b[0].length;
        double[][] result = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int l = 0; l < k; l++) {
                    sum += a[i][l] * b[l][j];
                }
                result[i][j] = sum;
            }
        }
        return result;
    }

    /**
     * 矩阵乘以向量。
     */
    private static double[] matVecMul(double[][] mat, double[] vec) {
        int m = mat.length;
        int n = vec.length;
        double[] result = new double[m];
        for (int i = 0; i < m; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += mat[i][j] * vec[j];
            }
            result[i] = sum;
        }
        return result;
    }

    /**
     * 使用高斯消元法（带部分主元选择）求解线性方程组 Ax = b。
     *
     * @param A 系数矩阵
     * @param b 右侧向量
     * @return 解向量
     * @throws ArithmeticException 如果矩阵奇异（无法求解）
     */
    private static double[] solveLinearSystem(double[][] A, double[] b) {
        int n = A.length;
        // 增广矩阵
        double[][] aug = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, aug[i], 0, n);
            aug[i][n] = b[i];
        }

        // 前向消元（带部分主元选择）
        for (int col = 0; col < n; col++) {
            // 找主元
            int maxRow = col;
            double maxVal = Math.abs(aug[col][col]);
            for (int row = col + 1; row < n; row++) {
                double val = Math.abs(aug[row][col]);
                if (val > maxVal) {
                    maxVal = val;
                    maxRow = row;
                }
            }
            // 交换行
            if (maxRow != col) {
                double[] temp = aug[col];
                aug[col] = aug[maxRow];
                aug[maxRow] = temp;
            }

            if (Math.abs(aug[col][col]) < 1e-12) {
                throw new ArithmeticException("矩阵奇异，无法求解线性方程组");
            }

            // 消元
            for (int row = col + 1; row < n; row++) {
                double factor = aug[row][col] / aug[col][col];
                for (int j = col; j <= n; j++) {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }

        // 回代
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = aug[i][n];
            for (int j = i + 1; j < n; j++) {
                sum -= aug[i][j] * x[j];
            }
            x[i] = sum / aug[i][i];
        }
        return x;
    }

    /**
     * 确保模型已拟合。
     */
    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("模型尚未拟合，请先调用 fit() 方法");
        }
    }

    /**
     * 返回模型摘要。
     *
     * @return 格式化的模型描述
     */
    @Override
    public String toString() {
        if (!fitted) {
            return "MultipleLinearRegression(未拟合)";
        }
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("多元线性回归结果:%n"));
        sb.append(String.format("  特征数: %d%n", getFeatureCount()));
        sb.append(String.format("  R^2: %.6f%n", rSquared));
        sb.append(String.format("  调整 R^2: %.6f%n", adjustedRSquared));
        sb.append("  回归系数: ").append(Arrays.toString(coefficients));
        return sb.toString();
    }
}
