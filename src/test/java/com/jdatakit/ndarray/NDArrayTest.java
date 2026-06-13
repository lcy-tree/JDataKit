package com.jdatakit.ndarray;

import org.junit.Test;
import static org.junit.Assert.*;

/**
 * NDArray 单元测试
 * <p>
 * 测试 N维数组的核心功能，包括：
 * 创建（1D/2D）、工厂方法（zeros/ones/arange/linspace/eye）、
 * 算术运算、矩阵乘法、归约运算、数学函数、转置、reshape、比较和排序。
 * </p>
 *
 * @author JDataKit
 */
public class NDArrayTest {

    /** 测试一维数组的创建与数据访问 */
    @Test
    public void testCreateAndAccess() {
        NDArray arr = NDArray.array(new double[]{1, 2, 3, 4, 5});
        assertEquals(5, arr.size());
        assertEquals(1, arr.ndim());
        assertArrayEquals(new int[]{5}, arr.shape());
        assertArrayEquals(new double[]{1, 2, 3, 4, 5}, arr.toDoubleArray(), 1e-10);
    }

    @Test
    public void test2DArray() {
        NDArray arr = NDArray.array(new double[][]{{1, 2}, {3, 4}});
        assertEquals(4, arr.size());
        assertEquals(2, arr.ndim());
        assertArrayEquals(new int[]{2, 2}, arr.shape());
        double[][] m = arr.toDoubleMatrix();
        assertEquals(1.0, m[0][0], 1e-10);
        assertEquals(4.0, m[1][1], 1e-10);
    }

    @Test
    public void testZeros() {
        NDArray arr = NDArray.zeros(3, 3);
        assertEquals(9, arr.size());
        for (double v : arr.toDoubleArray()) assertEquals(0.0, v, 1e-10);
    }

    @Test
    public void testOnes() {
        NDArray arr = NDArray.ones(2, 3);
        for (double v : arr.toDoubleArray()) assertEquals(1.0, v, 1e-10);
    }

    @Test
    public void testArange() {
        NDArray arr = NDArray.arange(0, 10, 2);
        assertArrayEquals(new double[]{0, 2, 4, 6, 8}, arr.toDoubleArray(), 1e-10);
    }

    @Test
    public void testLinspace() {
        NDArray arr = NDArray.linspace(0, 1, 5);
        double[] expected = {0, 0.25, 0.5, 0.75, 1.0};
        assertArrayEquals(expected, arr.toDoubleArray(), 1e-10);
    }

    @Test
    public void testAdd() {
        NDArray a = NDArray.array(new double[]{1, 2, 3});
        NDArray b = NDArray.array(new double[]{4, 5, 6});
        NDArray c = a.add(b);
        assertArrayEquals(new double[]{5, 7, 9}, c.toDoubleArray(), 1e-10);
    }

    @Test
    public void testScalarOps() {
        NDArray a = NDArray.array(new double[]{1, 2, 3});
        NDArray result = a.mul(2).add(1);
        assertArrayEquals(new double[]{3, 5, 7}, result.toDoubleArray(), 1e-10);
    }

    @Test
    public void testMatmul() {
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}});
        NDArray b = NDArray.array(new double[][]{{5, 6}, {7, 8}});
        NDArray c = a.dot(b);
        double[][] expected = {{19, 22}, {43, 50}};
        assertArrayEquals(expected, c.toDoubleMatrix());
    }

    @Test
    public void testReductions() {
        NDArray arr = NDArray.array(new double[]{1, 2, 3, 4, 5});
        assertEquals(15.0, arr.sum(), 1e-10);
        assertEquals(3.0, arr.mean(), 1e-10);
        assertEquals(1.0, arr.min(), 1e-10);
        assertEquals(5.0, arr.max(), 1e-10);
        assertEquals(0, arr.argmin());
        assertEquals(4, arr.argmax());
    }

    @Test
    public void testMath() {
        NDArray arr = NDArray.array(new double[]{1, 4, 9});
        NDArray sq = arr.sqrt();
        assertArrayEquals(new double[]{1, 2, 3}, sq.toDoubleArray(), 1e-10);

        NDArray arr2 = NDArray.array(new double[]{0, 1, 2});
        NDArray s = arr2.sin();
        assertEquals(0.0, s.toDoubleArray()[0], 1e-10);
    }

    @Test
    public void testTranspose() {
        NDArray arr = NDArray.array(new double[][]{{1, 2, 3}, {4, 5, 6}});
        NDArray t = arr.transpose();
        assertArrayEquals(new int[]{3, 2}, t.shape());
        assertEquals(1.0, t.get(0, 0), 1e-10);
        assertEquals(4.0, t.get(0, 1), 1e-10);
    }

    @Test
    public void testReshape() {
        NDArray arr = NDArray.arange(12);
        NDArray reshaped = arr.reshape(3, 4);
        assertArrayEquals(new int[]{3, 4}, reshaped.shape());
        assertEquals(12, reshaped.size());
    }

    @Test
    public void testComparison() {
        NDArray a = NDArray.array(new double[]{1, 2, 3});
        NDArray b = NDArray.array(new double[]{2, 2, 2});
        NDArray gt = a.gt(b);
        assertArrayEquals(new double[]{0, 0, 1}, gt.toDoubleArray(), 1e-10);
    }

    @Test
    public void testSort() {
        NDArray arr = NDArray.array(new double[]{5, 3, 1, 4, 2});
        NDArray sorted = arr.sort();
        assertArrayEquals(new double[]{1, 2, 3, 4, 5}, sorted.toDoubleArray(), 1e-10);
    }

    @Test
    public void testEye() {
        NDArray eye = NDArray.eye(3);
        assertArrayEquals(new int[]{3, 3}, eye.shape());
        assertEquals(1.0, eye.get(0, 0), 1e-10);
        assertEquals(0.0, eye.get(0, 1), 1e-10);
        assertEquals(1.0, eye.get(1, 1), 1e-10);
    }
}
