/**
 * 文件名：Figure.java
 * 项目名：JDataKit
 * 描述：图形容器类，管理一个或多个坐标轴（Axes）子图。
 *       使用 Java2D (BufferedImage + Graphics2D) 渲染，支持中文、抗锯齿、
 *       通过 javax.imageio.ImageIO 导出 PNG/JPEG/BMP，无需原生库。
 *
 * @author JDataKit
 */
package com.jdatakit.plot;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * 图形容器，类似 Matplotlib 的 Figure。
 * <p>
 * 一个 Figure 可以包含 rows × cols 个子图（{@link Axes}），
 * 通过 {@link #subplot(int, int)} 获取或创建。最常见的单图场景直接用 {@link #gca()}。
 * <p>
 * 渲染流程：
 * <ol>
 *   <li>创建 Figure 和 Axes，绑定数据</li>
 *   <li>调用 {@link #savefig(String)} 将图形渲染为 PNG 文件</li>
 * </ol>
 * <p>
 * 示例：
 * <pre>{@code
 *   Figure fig = new Figure();
 *   Axes ax = fig.gca();
 *   ax.plot(xData, yData, "r", "sin(x)");
 *   ax.setTitle("三角函数");
 *   fig.savefig("output.png");
 * }</pre>
 */
public class Figure {

    /** 子图网格的行数 */
    private int rows;
    /** 子图网格的列数 */
    private int cols;
    /** 子图列表，索引 = row * cols + col */
    private List<Axes> axesList;
    /** 图像宽度（像素） */
    private int width;
    /** 图像高度（像素） */
    private int height;
    /** 图形背景色 */
    private Color backgroundColor = Color.WHITE;

    /**
     * 创建默认的单子图 Figure（1×1 布局，800×600 像素）。
     */
    public Figure() {
        this(1, 1);
    }

    /**
     * 创建指定行列数的多子图 Figure，默认尺寸 800×600 像素。
     *
     * @param rows 子图网格行数
     * @param cols 子图网格列数
     */
    public Figure(int rows, int cols) {
        this(rows, cols, 800, 600);
    }

    /**
     * 创建指定行列数和尺寸的多子图 Figure。
     *
     * @param rows   子图网格行数
     * @param cols   子图网格列数
     * @param width  图像宽度（像素）
     * @param height 图像高度（像素）
     */
    public Figure(int rows, int cols, int width, int height) {
        this.rows = rows;
        this.cols = cols;
        this.width = width;
        this.height = height;
        this.axesList = new ArrayList<>();
        for (int i = 0; i < rows * cols; i++) axesList.add(null);
    }

    /**
     * 获取或创建指定位置的子图 Axes。
     *
     * @param row 行索引（从 0 开始）
     * @param col 列索引（从 0 开始）
     * @return 对应位置的 Axes 对象
     */
    public Axes subplot(int row, int col) {
        int index = row * cols + col;
        if (axesList.get(index) == null) {
            int subplotW = width / cols;
            int subplotH = height / rows;
            int x = col * subplotW;
            int y = row * subplotH;
            axesList.set(index, new Axes(this, x, y, subplotW, subplotH));
        }
        return axesList.get(index);
    }

    /**
     * 获取当前唯一的子图 Axes（1×1 布局的快捷方法）。
     *
     * @return subplot(0, 0)
     */
    public Axes gca() {
        return subplot(0, 0);
    }

    /**
     * 设置图形背景色。
     *
     * @param color 背景颜色
     */
    public void setBackgroundColor(Color color) {
        this.backgroundColor = color;
    }

    /**
     * 渲染并保存为图片文件。
     * <p>
     * 支持的格式由文件扩展名决定：
     * <ul>
     *   <li>.png — PNG 格式（默认，推荐）</li>
     *   <li>.jpg / .jpeg — JPEG 格式</li>
     *   <li>.bmp — BMP 格式</li>
     * </ul>
     *
     * @param path 输出文件路径
     * @throws RuntimeException 如果保存失败
     */
    public void savefig(String path) {
        BufferedImage image = renderToImage();
        // 根据扩展名确定格式
        String format = "png";
        if (path.endsWith(".jpg") || path.endsWith(".jpeg")) format = "jpg";
        else if (path.endsWith(".bmp")) format = "bmp";
        try {
            ImageIO.write(image, format, new File(path));
        } catch (IOException e) {
            throw new RuntimeException("保存图片失败: " + path, e);
        }
    }

    /**
     * 在弹窗中显示图形（Swing 窗口）。
     * <p>
     * 创建一个 JFrame 窗口显示当前图形，窗口可关闭。
     * 适用于交互式调试和数据探索。
     */
    public void show() {
        BufferedImage image = renderToImage();
        javax.swing.SwingUtilities.invokeLater(() -> {
            javax.swing.JFrame frame = new javax.swing.JFrame("JDataKit Figure");
            frame.setDefaultCloseOperation(javax.swing.JFrame.DISPOSE_ON_CLOSE);
            frame.getContentPane().add(new javax.swing.JLabel(new javax.swing.ImageIcon(image)));
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }

    /**
     * 渲染为 BufferedImage 对象。
     * <p>
     * 创建 BufferedImage，使用 Graphics2D 进行高质量渲染（抗锯齿、
     * 中文字体支持），依次调用各子图的 render 方法。
     *
     * @return 渲染完成的 BufferedImage
     */
    public BufferedImage renderToImage() {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = image.createGraphics();

        // 全局渲染设置：抗锯齿
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_LCD_HRGB);
        g.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL, RenderingHints.VALUE_STROKE_PURE);

        // 填充背景
        g.setColor(backgroundColor);
        g.fillRect(0, 0, width, height);

        // 渲染每个子图
        for (Axes ax : axesList) {
            if (ax != null) ax.render(g);
        }

        g.dispose();
        return image;
    }

    /** 获取图像宽度 */
    public int getWidth() { return width; }
    /** 获取图像高度 */
    public int getHeight() { return height; }
}
