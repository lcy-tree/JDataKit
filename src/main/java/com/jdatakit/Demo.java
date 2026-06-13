/**
 * 文件名：Demo.java
 * 项目名：JDataKit
 * 描述：JDataKit 功能演示程序，展示各模块的核心用法，
 *       包括 NDArray 数组操作、线性代数、随机数生成、DataFrame 数据处理和绘图。
 * @author JDataKit
 */
package com.jdatakit;

import com.jdatakit.ndarray.*;
import com.jdatakit.linalg.LinAlg;
import com.jdatakit.random.Random;
import com.jdatakit.dataframe.*;
import com.jdatakit.io.CsvWriter;
import com.jdatakit.plot.*;

import java.awt.*;

/**
 * JDataKit 功能演示主程序。
 */
public class Demo {

    public static void main(String[] args) {
        System.out.println("=== JDataKit Demo ===\n");
        demoNDArray();
        demoLinearAlgebra();
        demoRandom();
        demoDataFrame();
        demoPlot();
        System.out.println("\n=== 所有演示完成！请查看生成的图片文件 ===");
    }

    static void demoNDArray() {
        System.out.println("----- NDArray（类NumPy多维数组）-----");

        NDArray a = NDArray.array(new double[]{1, 2, 3, 4, 5});
        System.out.print("a = "); a.print();

        System.out.print("arange(0,10,2) = "); NDArray.arange(0, 10, 2).print();
        System.out.print("linspace(0,1,5) = "); NDArray.linspace(0, 1, 5).print();

        NDArray m = NDArray.array(new double[][]{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        System.out.print("\n3x3矩阵:\n"); m.print();

        System.out.print("\na + 10 = "); a.add(10).print();
        System.out.print("a * 2 = "); a.mul(2).print();
        System.out.print("矩阵转置:\n"); m.transpose().print();
        System.out.print("矩阵乘法:\n"); m.dot(m).print();

        System.out.println("\nsum=" + m.sum() + " mean=" + m.mean() + " min=" + m.min() + " max=" + m.max());
        System.out.print("sort([5,3,1,4,2]) = "); NDArray.array(new double[]{5,3,1,4,2}).sort().print();
        System.out.println();
    }

    static void demoLinearAlgebra() {
        System.out.println("----- 线性代数 -----");

        NDArray A = NDArray.array(new double[][]{{4, 7}, {2, 6}});
        System.out.print("A =\n"); A.print();
        System.out.print("A的逆 =\n"); LinAlg.inv(A).print();
        System.out.println("det(A) = " + LinAlg.det(A));

        NDArray x = LinAlg.solve(A, NDArray.array(new double[]{1, 0}));
        System.out.print("解 Ax=[1,0]: x = "); x.print();

        NDArray M = NDArray.array(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        NDArray[] svd = LinAlg.svd(M);
        System.out.print("SVD 奇异值: "); svd[1].print();

        NDArray[] eig = LinAlg.eig(NDArray.array(new double[][]{{4, 2}, {2, 3}}));
        System.out.print("特征值: "); eig[0].print();
        System.out.println("||[3,4]|| = " + LinAlg.norm(NDArray.array(new double[]{3, 4})));
        System.out.println();
    }

    static void demoRandom() {
        System.out.println("----- 随机数 -----");
        Random.setSeed(42);
        System.out.println("uniform(0,1) = " + String.format("%.4f", Random.uniform(0, 1)));
        System.out.println("normal(0,1)  = " + String.format("%.4f", Random.normal(0, 1)));
        System.out.println("binomial(10, 0.5) = " + Random.binomial(10, 0.5));
        System.out.print("随机3x3矩阵:\n"); Random.normal(0, 1, 3, 3).print();
        System.out.println();
    }

    static void demoDataFrame() {
        System.out.println("----- DataFrame（类Pandas数据框）-----");

        DataFrame df = new DataFrame(
            new String[]{"姓名", "年龄", "薪资"},
            new double[][]{
                {1, 25, 50000}, {2, 30, 60000}, {3, 35, 70000},
                {4, 28, 55000}, {5, 40, 80000}
            }
        );
        System.out.println("数据框:");
        df.show();

        System.out.println("\n统计描述:");
        df.describe().show();

        System.out.println("\n按薪资排序:");
        df.sortValues("薪资").show();

        System.out.println("\n年龄>28的数据:");
        df.filter("年龄", 28, true).show();

        // 导出HTML
        CsvWriter.toHtmlFile(df, "demo_table.html");
        System.out.println("\n已导出HTML表格: demo_table.html\n");
    }

    static void demoPlot() {
        System.out.println("----- 绘图（类Matplotlib）-----");

        // 1. 折线图（含中文标题和标签）
        Figure fig1 = new Figure();
        Axes ax1 = fig1.gca();
        double[] x = new double[100];
        double[] y1 = new double[100], y2 = new double[100];
        for (int i = 0; i < 100; i++) {
            x[i] = i * 0.1;
            y1[i] = Math.sin(x[i]);
            y2[i] = Math.cos(x[i]);
        }
        ax1.plot(x, y1, "r", "sin(x)");
        ax1.plot(x, y2, "b", "cos(x)");
        ax1.setTitle("三角函数图像");
        ax1.setXLabel("X 轴");
        ax1.setYLabel("Y 轴");
        ax1.legend();
        fig1.savefig("demo_trig.png");
        System.out.println("  已保存: demo_trig.png（三角函数折线图）");

        // 2. 柱状图（String标签）
        Figure fig2 = new Figure();
        Axes ax2 = fig2.gca();
        ax2.bar(new String[]{"苹果", "香蕉", "橘子", "葡萄", "西瓜"},
                new double[]{45, 32, 28, 55, 38}, "b");
        ax2.setTitle("水果销量统计");
        ax2.setYLabel("销量（箱）");
        fig2.savefig("demo_bar.png");
        System.out.println("  已保存: demo_bar.png（柱状图，含中文标签）");

        // 3. 散点图 + 误差棒 + 面积填充
        Figure fig3 = new Figure();
        Axes ax3 = fig3.gca();
        Random.setSeed(42);
        double[] sx = new double[50], sy = new double[50], syerr = new double[50];
        for (int i = 0; i < 50; i++) {
            sx[i] = Random.normal(0, 1);
            sy[i] = sx[i] * 2 + Random.normal(0, 0.5);
            syerr[i] = 0.3 + Random.uniform(0, 0.5);
        }
        ax3.scatter(sx, sy, "r", "数据点");
        ax3.errorbar(new double[]{-2, 0, 2}, new double[]{-4, 0, 4},
                     new double[]{0.5, 0.5, 0.5}, "b");
        ax3.setTitle("散点图与误差棒");
        ax3.setXLabel("X");
        ax3.setYLabel("Y");
        ax3.legend();
        fig3.savefig("demo_scatter.png");
        System.out.println("  已保存: demo_scatter.png（散点图+误差棒）");

        // 4. 直方图
        Figure fig4 = new Figure();
        Axes ax4 = fig4.gca();
        double[] histData = new double[1000];
        for (int i = 0; i < 1000; i++) histData[i] = Random.normal(0, 1);
        ax4.hist(histData, 20);
        ax4.setTitle("正态分布直方图");
        ax4.setXLabel("值");
        ax4.setYLabel("频次");
        fig4.savefig("demo_hist.png");
        System.out.println("  已保存: demo_hist.png（直方图）");

        // 5. 饼图（含中文标签）
        Figure fig5 = new Figure();
        Axes ax5 = fig5.gca();
        ax5.pie(new double[]{30, 25, 20, 15, 10},
                new String[]{"Python", "Java", "C++", "JavaScript", "Go"});
        ax5.setTitle("编程语言使用占比");
        fig5.savefig("demo_pie.png");
        System.out.println("  已保存: demo_pie.png（饼图）");

        // 6. 热力图
        Figure fig6 = new Figure();
        Axes ax6 = fig6.gca();
        double[][] heat = new double[10][10];
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 10; j++)
                heat[i][j] = Math.sin(i * 0.5) * Math.cos(j * 0.5);
        ax6.heatmap(heat);
        ax6.setTitle("相关性热力图");
        fig6.savefig("demo_heatmap.png");
        System.out.println("  已保存: demo_heatmap.png（热力图）");

        // 7. 面积填充图
        Figure fig7 = new Figure();
        Axes ax7 = fig7.gca();
        double[] fx = new double[100], fy1 = new double[100], fy2 = new double[100];
        for (int i = 0; i < 100; i++) {
            fx[i] = i * 0.1;
            fy1[i] = Math.sin(fx[i]) + 0.5;
            fy2[i] = Math.sin(fx[i]) - 0.5;
        }
        ax7.fillBetween(fx, fy1, fy2, "b");
        ax7.plot(fx, new double[100], "k"); // x轴参考线
        ax7.setTitle("面积填充图");
        fig7.savefig("demo_fill.png");
        System.out.println("  已保存: demo_fill.png（面积填充）");

        // 8. 箱线图
        Figure fig8 = new Figure();
        Axes ax8 = fig8.gca();
        double[][] boxData = new double[4][50];
        for (int g = 0; g < 4; g++)
            for (int i = 0; i < 50; i++)
                boxData[g][i] = Random.normal(10 + g * 5, 2 + g);
        ax8.boxplot(boxData, new String[]{"A组", "B组", "C组", "D组"});
        ax8.setTitle("各组数据分布（箱线图）");
        fig8.savefig("demo_boxplot.png");
        System.out.println("  已保存: demo_boxplot.png（箱线图）");

        // 9. 多子图
        Figure fig9 = new Figure(2, 2, 1000, 800);
        Axes a00 = fig9.subplot(0, 0);
        a00.plot(x, y1, "r"); a00.setTitle("sin(x)");
        Axes a01 = fig9.subplot(0, 1);
        a01.plot(x, y2, "b"); a01.setTitle("cos(x)");
        Axes a10 = fig9.subplot(1, 0);
        a10.scatter(sx, sy, "g"); a10.setTitle("散点图");
        Axes a11 = fig9.subplot(1, 1);
        a11.hist(histData, 15); a11.setTitle("直方图");
        fig9.savefig("demo_subplots.png");
        System.out.println("  已保存: demo_subplots.png（多子图布局）");
    }
}
