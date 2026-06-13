/**
 * 文件名：PlotStyle.java
 * 项目名：JDataKit
 * 描述：绘图样式配置类（不可变对象），采用 Builder 模式构建。
 *       封装图表中所有的视觉参数，包括颜色、字体、线宽等。
 *       提供多种预设样式，可快速切换图表外观。
 * @author JDataKit
 */
package com.jdatakit.plot.style;

import java.awt.Color;
import java.util.Arrays;

/**
 * 绘图样式配置（不可变对象）。
 * <p>
 * 使用 {@link Builder} 模式构造，所有字段在构建后不可修改。
 * 提供多种预设样式（{@link #GGPLOT}、{@link #SEABORN} 等），
 * 也支持完全自定义的样式。
 *
 * <p>使用示例：
 * <pre>{@code
 * // 使用预设
 * PlotStyle style = PlotStyle.GGPLOT;
 *
 * // 自定义构建
 * PlotStyle custom = PlotStyle.builder()
 *     .backgroundColor(new Color(30, 30, 30))
 *     .gridColor(new Color(60, 60, 60))
 *     .lineWidth(2.0)
 *     .build();
 * }</pre>
 */
public final class PlotStyle {

    /* ===== 预设样式 ===== */

    /** ggplot2 风格：灰色背景网格，白色网格线 */
    public static final PlotStyle GGPLOT = builder()
        .backgroundColor(new Color(229, 229, 229))
        .gridColor(Color.WHITE)
        .gridAlpha(0.8)
        .titleFont("SansSerif", 14, true)
        .labelFont("SansSerif", 12, false)
        .tickFont("SansSerif", 10, false)
        .colorPalette(new Color[]{
            new Color(230, 159,   0), new Color( 86, 180, 233),
            new Color(  0, 158, 115), new Color(240, 228,  66),
            new Color(  0, 114, 178), new Color(213,  94,   0),
            new Color(158,  58, 178), new Color(204, 121, 167)
        })
        .lineWidth(1.5)
        .markerSize(6.0)
        .build();

    /** Seaborn 风格：白色背景，浅灰网格 */
    public static final PlotStyle SEABORN = builder()
        .backgroundColor(Color.WHITE)
        .gridColor(new Color(220, 220, 220))
        .gridAlpha(0.6)
        .titleFont("SansSerif", 14, true)
        .labelFont("SansSerif", 12, false)
        .tickFont("SansSerif", 10, false)
        .colorPalette(new Color[]{
            new Color(  4, 102, 168), new Color(216,  57,  49),
            new Color( 37, 158,  53), new Color(246, 162,   0),
            new Color(112,  60, 170), new Color(  0, 167, 187)
        })
        .lineWidth(1.2)
        .markerSize(5.0)
        .build();

    /** 暗色主题：深色背景，适合演示和屏幕显示 */
    public static final PlotStyle DARK = builder()
        .backgroundColor(new Color(34, 34, 34))
        .gridColor(new Color(70, 70, 70))
        .gridAlpha(0.5)
        .titleFont("SansSerif", 14, true)
        .labelFont("SansSerif", 12, false)
        .tickFont("SansSerif", 10, false)
        .colorPalette(new Color[]{
            new Color(  0, 174, 239), new Color(255, 128,   0),
            new Color(128, 255,   0), new Color(255,  51, 102),
            new Color(178, 102, 255), new Color(255, 255,  51)
        })
        .lineWidth(1.8)
        .markerSize(6.0)
        .build();

    /** FiveThirtyEight 风格：接近白色背景，橙色调色板 */
    public static final PlotStyle FIVETHIRTYEIGHT = builder()
        .backgroundColor(new Color(248, 248, 248))
        .gridColor(new Color(218, 218, 218))
        .gridAlpha(0.7)
        .titleFont("SansSerif", 16, true)
        .labelFont("SansSerif", 12, false)
        .tickFont("SansSerif", 10, false)
        .colorPalette(new Color[]{
            new Color(255, 129,  58), new Color(  0, 145, 210),
            new Color(113, 193,  67), new Color(206,  64,  91),
            new Color(119,  90, 168), new Color(255, 192,   0)
        })
        .lineWidth(2.0)
        .markerSize(7.0)
        .build();

    /** BMH（Bayesian Methods for Hackers）风格 */
    public static final PlotStyle BMH = builder()
        .backgroundColor(new Color(234, 234, 242))
        .gridColor(Color.WHITE)
        .gridAlpha(0.9)
        .titleFont("SansSerif", 14, true)
        .labelFont("SansSerif", 12, false)
        .tickFont("SansSerif", 10, false)
        .colorPalette(new Color[]{
            new Color( 51,  68, 102), new Color(130,  48,  48),
            new Color( 57, 115,  68), new Color(187, 137,  51),
            new Color(102,  60, 131), new Color(  0, 132, 152)
        })
        .lineWidth(1.5)
        .markerSize(5.0)
        .build();

    /** 经典风格：白底黑框，无网格 */
    public static final PlotStyle CLASSIC = builder()
        .backgroundColor(Color.WHITE)
        .gridColor(new Color(200, 200, 200))
        .gridAlpha(0.0)
        .titleFont("Serif", 14, true)
        .labelFont("Serif", 12, false)
        .tickFont("Serif", 10, false)
        .colorPalette(new Color[]{
            new Color(  0, 114, 178), new Color(213,  94,   0),
            new Color(  0, 158, 115), new Color(204, 121, 167),
            new Color( 86, 180, 233), new Color(230, 159,   0)
        })
        .lineWidth(1.0)
        .markerSize(4.0)
        .build();

    /* ===== 字体信息内部类 ===== */

    /**
     * 字体信息（不可变）。
     * <p>
     * 仅记录字体的逻辑属性（名称、大小、是否加粗），
     * 实际渲染时由 AWT/Swing 或渲染器自行解析。
     */
    public static final class FontInfo {
        /** 字体族名称（如 "SansSerif"、"Serif"、"Monospaced"） */
        private final String family;
        /** 字体大小（磅值） */
        private final int size;
        /** 是否加粗 */
        private final boolean bold;

        /**
         * 构造字体信息。
         *
         * @param family 字体族名称
         * @param size   字体大小（磅值）
         * @param bold   是否加粗
         */
        public FontInfo(String family, int size, boolean bold) {
            this.family = family;
            this.size = size;
            this.bold = bold;
        }

        /** 获取字体族名称 */
        public String getFamily() { return family; }
        /** 获取字体大小 */
        public int getSize() { return size; }
        /** 是否加粗 */
        public boolean isBold() { return bold; }

        @Override
        public String toString() {
            return family + "-" + size + (bold ? "-Bold" : "-Plain");
        }
    }

    /* ===== 不可变字段 ===== */

    /** 背景颜色 */
    private final Color backgroundColor;
    /** 网格线颜色 */
    private final Color gridColor;
    /** 网格线透明度（0.0 ~ 1.0） */
    private final double gridAlpha;
    /** 标题字体 */
    private final FontInfo titleFont;
    /** 轴标签字体 */
    private final FontInfo labelFont;
    /** 刻度字体 */
    private final FontInfo tickFont;
    /** 颜色调色板（防御性副本） */
    private final Color[] colorPalette;
    /** 线宽 */
    private final double lineWidth;
    /** 标记点大小 */
    private final double markerSize;

    /**
     * 私有构造方法，通过 {@link Builder} 调用。
     *
     * @param builder 构建器实例
     */
    private PlotStyle(Builder builder) {
        this.backgroundColor = builder.backgroundColor;
        this.gridColor       = builder.gridColor;
        this.gridAlpha       = builder.gridAlpha;
        this.titleFont       = builder.titleFont;
        this.labelFont       = builder.labelFont;
        this.tickFont        = builder.tickFont;
        this.colorPalette    = builder.colorPalette.clone();
        this.lineWidth       = builder.lineWidth;
        this.markerSize      = builder.markerSize;
    }

    /* ===== 访问器 ===== */

    /** 获取背景颜色 */
    public Color getBackgroundColor()  { return backgroundColor; }
    /** 获取网格线颜色 */
    public Color getGridColor()        { return gridColor; }
    /** 获取网格线透明度 */
    public double getGridAlpha()       { return gridAlpha; }
    /** 获取标题字体 */
    public FontInfo getTitleFont()     { return titleFont; }
    /** 获取轴标签字体 */
    public FontInfo getLabelFont()     { return labelFont; }
    /** 获取刻度字体 */
    public FontInfo getTickFont()      { return tickFont; }
    /** 获取线宽 */
    public double getLineWidth()       { return lineWidth; }
    /** 获取标记点大小 */
    public double getMarkerSize()      { return markerSize; }

    /**
     * 获取颜色调色板的副本。
     *
     * @return 颜色数组的防御性副本
     */
    public Color[] getColorPalette()   { return colorPalette.clone(); }

    /**
     * 获取调色板中指定索引的颜色（循环使用）。
     *
     * @param index 颜色索引
     * @return 循环取色后的颜色
     */
    public Color getColor(int index) {
        return colorPalette[Math.floorMod(index, colorPalette.length)];
    }

    /* ===== Builder ===== */

    /**
     * 创建新的构建器实例。
     *
     * @return 空的 PlotStyle 构建器（所有字段使用默认值）
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * PlotStyle 的构建器。
     * <p>
     * 支持链式调用设置各项参数，最终调用 {@link #build()} 生成不可变对象。
     * 默认值采用简洁的白底风格。
     */
    public static final class Builder {
        private Color backgroundColor = Color.WHITE;
        private Color gridColor       = new Color(220, 220, 220);
        private double gridAlpha      = 0.5;
        private FontInfo titleFont    = new FontInfo("SansSerif", 14, true);
        private FontInfo labelFont    = new FontInfo("SansSerif", 12, false);
        private FontInfo tickFont     = new FontInfo("SansSerif", 10, false);
        private Color[] colorPalette  = new Color[]{
            new Color(31, 119, 180), new Color(255, 127, 14),
            new Color(44, 160, 44),  new Color(214, 39, 40),
            new Color(148, 103, 189), new Color(140, 86, 75)
        };
        private double lineWidth      = 1.5;
        private double markerSize     = 5.0;

        /** 私有构造方法 */
        private Builder() { }

        /**
         * 设置背景颜色。
         *
         * @param color 背景颜色
         * @return 当前构建器
         */
        public Builder backgroundColor(Color color) {
            this.backgroundColor = color;
            return this;
        }

        /**
         * 设置网格线颜色。
         *
         * @param color 网格线颜色
         * @return 当前构建器
         */
        public Builder gridColor(Color color) {
            this.gridColor = color;
            return this;
        }

        /**
         * 设置网格线透明度。
         *
         * @param alpha 透明度（0.0 为完全透明，1.0 为完全不透明）
         * @return 当前构建器
         */
        public Builder gridAlpha(double alpha) {
            this.gridAlpha = alpha;
            return this;
        }

        /**
         * 设置标题字体。
         *
         * @param family 字体族名称
         * @param size   字体大小（磅值）
         * @param bold   是否加粗
         * @return 当前构建器
         */
        public Builder titleFont(String family, int size, boolean bold) {
            this.titleFont = new FontInfo(family, size, bold);
            return this;
        }

        /**
         * 设置轴标签字体。
         *
         * @param family 字体族名称
         * @param size   字体大小（磅值）
         * @param bold   是否加粗
         * @return 当前构建器
         */
        public Builder labelFont(String family, int size, boolean bold) {
            this.labelFont = new FontInfo(family, size, bold);
            return this;
        }

        /**
         * 设置刻度字体。
         *
         * @param family 字体族名称
         * @param size   字体大小（磅值）
         * @param bold   是否加粗
         * @return 当前构建器
         */
        public Builder tickFont(String family, int size, boolean bold) {
            this.tickFont = new FontInfo(family, size, bold);
            return this;
        }

        /**
         * 设置颜色调色板。
         *
         * @param palette 颜色数组
         * @return 当前构建器
         */
        public Builder colorPalette(Color[] palette) {
            this.colorPalette = palette;
            return this;
        }

        /**
         * 设置线宽。
         *
         * @param width 线宽（像素）
         * @return 当前构建器
         */
        public Builder lineWidth(double width) {
            this.lineWidth = width;
            return this;
        }

        /**
         * 设置标记点大小。
         *
         * @param size 标记点直径（像素）
         * @return 当前构建器
         */
        public Builder markerSize(double size) {
            this.markerSize = size;
            return this;
        }

        /**
         * 构建不可变的 PlotStyle 对象。
         *
         * @return 新建的 PlotStyle 实例
         */
        public PlotStyle build() {
            return new PlotStyle(this);
        }
    }

    @Override
    public String toString() {
        return "PlotStyle{bg=" + backgroundColor +
               ", lineWidth=" + lineWidth +
               ", markerSize=" + markerSize +
               ", palette=" + colorPalette.length + " colors}";
    }
}
