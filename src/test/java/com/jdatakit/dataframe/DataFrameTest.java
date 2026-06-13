package com.jdatakit.dataframe;

import org.junit.Test;
import static org.junit.Assert.*;

/**
 * DataFrame 与 Series 单元测试
 * <p>
 * 测试数据框的核心功能，包括：
 * 创建、列选择、过滤、排序、统计描述（describe）、分组聚合（groupBy）、
 * 合并（merge）、头尾截取、缺失值填充以及 Series 基本操作。
 * </p>
 *
 * @author JDataKit
 */
public class DataFrameTest {

    /** 测试 DataFrame 的基本创建与数据访问 */
    @Test
    public void testCreate() {
        DataFrame df = new DataFrame(
            new String[]{"A", "B", "C"},
            new double[][]{
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
            }
        );
        assertEquals(3, df.nRows());
        assertEquals(3, df.nCols());
        assertEquals(1.0, df.get(0, "A"), 1e-10);
        assertEquals(6.0, df.get(1, "C"), 1e-10);
    }

    @Test
    public void testSelect() {
        DataFrame df = new DataFrame(
            new String[]{"A", "B", "C"},
            new double[][]{{1, 2, 3}, {4, 5, 6}}
        );
        DataFrame sel = df.select("A", "C");
        assertEquals(2, sel.nCols());
        assertEquals(1.0, sel.get(0, "A"), 1e-10);
    }

    @Test
    public void testFilter() {
        DataFrame df = new DataFrame(
            new String[]{"age", "score"},
            new double[][]{{25, 90}, {30, 80}, {35, 95}}
        );
        DataFrame filtered = df.filter("age", 28, true);
        assertEquals(2, filtered.nRows());
    }

    @Test
    public void testSort() {
        DataFrame df = new DataFrame(
            new String[]{"name", "value"},
            new double[][]{{0, 30}, {0, 10}, {0, 20}}
        );
        DataFrame sorted = df.sortValues("value");
        assertEquals(10.0, sorted.get(0, "value"), 1e-10);
        assertEquals(20.0, sorted.get(1, "value"), 1e-10);
        assertEquals(30.0, sorted.get(2, "value"), 1e-10);
    }

    @Test
    public void testDescribe() {
        DataFrame df = new DataFrame(
            new String[]{"x", "y"},
            new double[][]{{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}}
        );
        DataFrame desc = df.describe();
        assertEquals(8, desc.nRows()); // count, mean, std, min, 25%, 50%, 75%, max
    }

    @Test
    public void testGroupBy() {
        DataFrame df = new DataFrame(
            new String[]{"group", "value"},
            new double[][]{{1, 10}, {1, 20}, {2, 30}, {2, 40}}
        );
        DataFrame grouped = df.groupBy("group").sum();
        // Should have 2 groups
        assertEquals(2, grouped.nRows());
    }

    @Test
    public void testMerge() {
        DataFrame left = new DataFrame(
            new String[]{"id", "name"},
            new double[][]{{1, 100}, {2, 200}, {3, 300}}
        );
        DataFrame right = new DataFrame(
            new String[]{"id", "score"},
            new double[][]{{1, 90}, {2, 85}, {3, 95}}
        );
        DataFrame merged = left.merge(right, "id");
        assertEquals(3, merged.nRows());
        assertEquals(3, merged.nCols()); // id, name, score
    }

    @Test
    public void testHeadTail() {
        DataFrame df = new DataFrame(
            new String[]{"a"},
            new double[][]{{1}, {2}, {3}, {4}, {5}}
        );
        assertEquals(3, df.head(3).nRows());
        assertEquals(2, df.tail(2).nRows());
    }

    @Test
    public void testFillNa() {
        DataFrame df = new DataFrame(
            new String[]{"a", "b"},
            new double[][]{{1, Double.NaN}, {Double.NaN, 2}}
        );
        DataFrame filled = df.fillNa(0);
        assertEquals(0.0, filled.get(0, "b"), 1e-10);
        assertEquals(0.0, filled.get(1, "a"), 1e-10);
    }

    @Test
    public void testSeries() {
        Series s = new Series(new double[]{1, 2, 3, 4, 5}, "test");
        assertEquals(15.0, s.sum(), 1e-10);
        assertEquals(3.0, s.mean(), 1e-10);
        assertEquals(5, s.length());

        Series sorted = s.sortValues();
        assertEquals(1.0, sorted.get(0), 1e-10);
    }
}
