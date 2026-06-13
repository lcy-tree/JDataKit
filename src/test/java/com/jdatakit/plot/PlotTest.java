package com.jdatakit.plot;

import com.jdatakit.ndarray.NDArray;
import com.jdatakit.random.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * 绘图引擎单元测试
 * <p>
 * 测试 Figure/Axes 绘图系统的核心功能，包括：
 * 折线图、柱状图、散点图、直方图、热力图和多子图布局。
 * 每个测试生成 PNG 图片文件并验证文件是否成功创建。
 * </p>
 *
 * @author JDataKit
 */
public class PlotTest {

    /** 测试折线图的创建和 PNG 导出 */
    @Test
    public void testLinePlot() {
        Figure fig = new Figure();
        Axes ax = fig.gca();
        double[] x = {0, 1, 2, 3, 4};
        double[] y = {0, 1, 4, 9, 16};
        ax.plot(x, y, "r", "squares");
        ax.setTitle("Test Line Plot");
        ax.setXLabel("x");
        ax.setYLabel("y");
        fig.savefig("test_line.png");
        assertTrue(new java.io.File("test_line.png").exists());
    }

    @Test
    public void testBarChart() {
        Figure fig = new Figure();
        Axes ax = fig.gca();
        ax.bar(new double[]{0, 1, 2}, new double[]{10, 20, 15}, "b");
        ax.setTitle("Test Bar Chart");
        fig.savefig("test_bar.png");
        assertTrue(new java.io.File("test_bar.png").exists());
    }

    @Test
    public void testScatter() {
        Figure fig = new Figure();
        Axes ax = fig.gca();
        Random.setSeed(42);
        double[] x = new double[20], y = new double[20];
        for (int i = 0; i < 20; i++) { x[i] = Random.normal(); y[i] = Random.normal(); }
        ax.scatter(x, y, "g", "random");
        ax.setTitle("Test Scatter");
        fig.savefig("test_scatter.png");
        assertTrue(new java.io.File("test_scatter.png").exists());
    }

    @Test
    public void testHistogram() {
        Figure fig = new Figure();
        Axes ax = fig.gca();
        Random.setSeed(42);
        double[] data = new double[200];
        for (int i = 0; i < 200; i++) data[i] = Random.normal(0, 1);
        ax.hist(data, 15);
        ax.setTitle("Test Histogram");
        fig.savefig("test_hist.png");
        assertTrue(new java.io.File("test_hist.png").exists());
    }

    @Test
    public void testHeatmap() {
        Figure fig = new Figure();
        Axes ax = fig.gca();
        double[][] data = new double[5][5];
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
                data[i][j] = i + j;
        ax.heatmap(data);
        fig.savefig("test_heatmap.png");
        assertTrue(new java.io.File("test_heatmap.png").exists());
    }

    @Test
    public void testSubplots() {
        Figure fig = new Figure(2, 2, 800, 600);
        Axes ax0 = fig.subplot(0, 0);
        ax0.plot(new double[]{0, 1, 2}, new double[]{0, 1, 4}, "r");
        ax0.setTitle("Plot 1");

        Axes ax1 = fig.subplot(0, 1);
        ax1.bar(new double[]{0, 1, 2}, new double[]{3, 1, 4}, "b");
        ax1.setTitle("Plot 2");

        fig.savefig("test_subplots.png");
        assertTrue(new java.io.File("test_subplots.png").exists());
    }
}
