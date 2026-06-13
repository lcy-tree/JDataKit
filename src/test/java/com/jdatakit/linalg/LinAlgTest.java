package com.jdatakit.linalg;

import com.jdatakit.ndarray.NDArray;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * 线性代数模块单元测试
 * <p>
 * 测试 LinAlg 类的核心功能，包括：
 * 矩阵求逆、行列式、线性方程组求解、QR分解、SVD、
 * Cholesky分解、LU分解、向量范数和矩阵迹。
 * 每个测试通过重建原始矩阵来验证分解结果的正确性。
 * </p>
 *
 * @author JDataKit
 */
public class LinAlgTest {

    /** 浮点比较容差 */
    private static final double EPS = 1e-6;

    /** 测试矩阵求逆：验证 A * A^{-1} = I */
    @Test
    public void testInv() {
        NDArray a = NDArray.array(new double[][]{{4, 7}, {2, 6}});
        NDArray inv = LinAlg.inv(a);
        // Verify A * A^{-1} = I
        NDArray I = a.dot(inv);
        assertEquals(1.0, I.get(0, 0), EPS);
        assertEquals(0.0, I.get(0, 1), EPS);
        assertEquals(0.0, I.get(1, 0), EPS);
        assertEquals(1.0, I.get(1, 1), EPS);
    }

    @Test
    public void testDet() {
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}});
        assertEquals(-2.0, LinAlg.det(a), EPS);
    }

    @Test
    public void testSolve() {
        NDArray A = NDArray.array(new double[][]{{2, 1}, {5, 7}});
        NDArray b = NDArray.array(new double[]{11, 13});
        NDArray x = LinAlg.solve(A, b);
        // Verify Ax = b
        NDArray result = A.dot(x);
        assertEquals(11.0, result.get(0), EPS);
        assertEquals(13.0, result.get(1), EPS);
    }

    @Test
    public void testQR() {
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        NDArray[] qr = LinAlg.qr(a);
        NDArray Q = qr[0], R = qr[1];
        // Verify Q*R = A
        NDArray reconstructed = Q.dot(R);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                assertEquals(a.get(i, j), reconstructed.get(i, j), EPS);
    }

    @Test
    public void testSVD() {
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        NDArray[] svd = LinAlg.svd(a);
        NDArray U = svd[0], S = svd[1], Vt = svd[2];
        // Construct Sigma as k x k diagonal matrix (not m x n)
        int m = a.shape()[0], n = a.shape()[1];
        int k = Math.min(m, n);
        double[][] sigmaData = new double[k][n];
        for (int i = 0; i < k; i++) sigmaData[i][i] = S.get(i);
        NDArray Sigma = NDArray.array(sigmaData);
        // Reconstruct: U (m x k) * Sigma (k x n) * Vt (n x n) = m x n
        NDArray reconstructed = U.dot(Sigma).dot(Vt);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                assertEquals(a.get(i, j), reconstructed.get(i, j), EPS);
    }

    @Test
    public void testCholesky() {
        NDArray a = NDArray.array(new double[][]{{4, 2}, {2, 3}});
        NDArray L = LinAlg.cholesky(a);
        // Verify L * L^T = A
        NDArray LLt = L.dot(L.transpose());
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                assertEquals(a.get(i, j), LLt.get(i, j), EPS);
    }

    @Test
    public void testLU() {
        NDArray a = NDArray.array(new double[][]{{2, 1}, {4, 3}});
        NDArray[] lu = LinAlg.lu(a);
        NDArray L = lu[0], U = lu[1];
        NDArray reconstructed = L.dot(U);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                assertEquals(a.get(i, j), reconstructed.get(i, j), EPS);
    }

    @Test
    public void testNorm() {
        NDArray a = NDArray.array(new double[]{3, 4});
        assertEquals(5.0, LinAlg.norm(a), EPS);
    }

    @Test
    public void testTrace() {
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}});
        assertEquals(5.0, LinAlg.trace(a), EPS);
    }
}
