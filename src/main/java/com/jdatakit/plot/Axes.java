/**
 * 文件名：Axes.java
 * 项目名：JDataKit
 * 描述：坐标轴和渲染引擎，使用 Java2D (Graphics2D) 实现高质量图形渲染。
 *       支持中文字体、抗锯齿、多种图表类型、自适应边距和图例。
 *
 * @author JDataKit
 */
package com.jdatakit.plot;

import java.awt.*;
import java.awt.geom.*;
import java.util.ArrayList;
import java.util.List;

/**
 * 坐标轴对象，管理单个绘图区域的所有图形元素和渲染逻辑。
 * <p>
 * 提供类似 Matplotlib Axes 的 API，支持：
 * <ul>
 *   <li>折线图 ({@link #plot})</li>
 *   <li>柱状图 ({@link #bar})</li>
 *   <li>散点图 ({@link #scatter})</li>
 *   <li>直方图 ({@link #hist})</li>
 *   <li>饼图 ({@link #pie})</li>
 *   <li>热力图 ({@link #heatmap})</li>
 *   <li>面积填充 ({@link #fillBetween})</li>
 *   <li>误差棒 ({@link #errorbar})</li>
 *   <li>箱线图 ({@link #boxplot})</li>
 *   <li>文字标注 ({@link #annotate})</li>
 * </ul>
 * <p>
 * 渲染基于 Java2D {@link Graphics2D}，支持抗锯齿、系统字体（含中文）、
 * 线宽和虚线等高级效果。
 */
public class Axes {

    /* ===== 位置与尺寸 ===== */
    private Figure figure;
    private int x, y, w, h;
    private int marginLeft = 70, marginRight = 30, marginTop = 50, marginBottom = 60;

    /* ===== 标题与标签 ===== */
    private String title = "";
    private String xlabel = "";
    private String ylabel = "";

    /* ===== 数据范围 ===== */
    private double xMin = Double.MAX_VALUE, xMax = -Double.MAX_VALUE;
    private double yMin = Double.MAX_VALUE, yMax = -Double.MAX_VALUE;
    private boolean userXLim = false, userYLim = false;

    /* ===== 样式设置 ===== */
    private boolean showGrid = true;
    private boolean showLegend = false;
    private Font titleFont = new Font("Microsoft YaHei", Font.BOLD, 18);
    private Font labelFont = new Font("Microsoft YaHei", Font.PLAIN, 14);
    private Font tickFont  = new Font("Microsoft YaHei", Font.PLAIN, 11);
    private Font legendFont = new Font("Microsoft YaHei", Font.PLAIN, 12);
    private Font annotFont  = new Font("Microsoft YaHei", Font.PLAIN, 12);

    /* ===== 绘图元素 ===== */
    private List<PlotElement> elements = new ArrayList<>();
    private List<String> legendLabels = new ArrayList<>();
    private List<Color> legendColors = new ArrayList<>();
    private List<Annotation> annotations = new ArrayList<>();

    /* ===== 新增：对数坐标与样式 ===== */
    private boolean xLogScale = false;
    private boolean yLogScale = false;
    private String styleName = null;
    private boolean showColorbar = false;
    private int markerSize = 10;
    private float lineWidth = 2.0f;
    private String lineStyle = "solid";

    /* ===== 预定义调色板（Matplotlib tab10） ===== */
    private static final Color[] PALETTE = {
        new Color(31, 119, 180),   // 蓝
        new Color(255, 127, 14),   // 橙
        new Color(44, 160, 44),    // 绿
        new Color(214, 39, 40),    // 红
        new Color(148, 103, 189),  // 紫
        new Color(140, 86, 75),    // 棕
        new Color(227, 119, 194),  // 粉
        new Color(127, 127, 127),  // 灰
        new Color(188, 189, 34),   // 黄绿
        new Color(23, 190, 207),   // 青
    };

    /** 构造 Axes（通常由 Figure.subplot() 调用） */
    public Axes(Figure figure, int x, int y, int w, int h) {
        this.figure = figure;
        this.x = x;
        this.y = y;
        this.w = w;
        this.h = h;
    }

    /* ===================== 绘图命令 ===================== */

    /**
     * 绘制折线图。
     *
     * @param xData X 轴数据
     * @param yData Y 轴数据
     */
    public void plot(double[] xData, double[] yData) { plot(xData, yData, null, null); }
    public void plot(double[] xData, double[] yData, String color) { plot(xData, yData, color, null); }
    public void plot(double[] xData, double[] yData, String color, String label) {
        updateLimits(xData, yData);
        Color c = parseColor(color, elements.size());
        elements.add(new LineElement(xData, yData, c));
        addLegendEntry(label, c);
    }

    /**
     * 绘制柱状图。
     *
     * @param labels 类别标签
     * @param values 数值
     * @param color  颜色（可为null）
     */
    public void bar(String[] labels, double[] values, String color) {
        double[] xData = new double[values.length];
        for (int i = 0; i < values.length; i++) xData[i] = i;
        double[] yData = values.clone();
        updateLimits(xData, yData);
        Color c = parseColor(color, elements.size());
        elements.add(new BarElement(labels, values, c));
    }

    /** 绘制柱状图（double 类别，兼容旧 API） */
    public void bar(double[] categories, double[] values, String color) {
        String[] labels = new String[categories.length];
        for (int i = 0; i < categories.length; i++) labels[i] = formatVal(categories[i]);
        bar(labels, values, color);
    }
    public void bar(double[] categories, double[] values) { bar(categories, values, null); }

    /** 绘制散点图 */
    public void scatter(double[] xData, double[] yData) { scatter(xData, yData, null, null); }
    public void scatter(double[] xData, double[] yData, String color) { scatter(xData, yData, color, null); }
    public void scatter(double[] xData, double[] yData, String color, String label) {
        updateLimits(xData, yData);
        Color c = parseColor(color, elements.size());
        elements.add(new ScatterElement(xData, yData, c));
        addLegendEntry(label, c);
    }

    /** 绘制直方图 */
    public void hist(double[] data) { hist(data, 10); }
    public void hist(double[] data, int bins) {
        double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
        for (double v : data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (lo == hi) hi = lo + 1;
        double binW = (hi - lo) / bins;
        double[] counts = new double[bins];
        for (double v : data) {
            int b = Math.min((int)((v - lo) / binW), bins - 1);
            if (b < 0) b = 0;
            counts[b]++;
        }
        double[] centers = new double[bins];
        for (int i = 0; i < bins; i++) centers[i] = lo + (i + 0.5) * binW;
        updateLimits(centers, counts);
        Color c = PALETTE[elements.size() % PALETTE.length];
        elements.add(new HistogramElement(centers, counts, binW * 0.9, c));
    }

    /** 绘制饼图 */
    public void pie(double[] values) { pie(values, null); }
    public void pie(double[] values, String[] labels) {
        Color[] colors = new Color[values.length];
        for (int i = 0; i < values.length; i++) colors[i] = PALETTE[i % PALETTE.length];
        elements.add(new PieElement(values, labels, colors));
    }

    /** 绘制热力图 */
    public void heatmap(double[][] data) {
        elements.add(new HeatmapElement(data));
        if (!userXLim) { xMin = 0; xMax = data[0].length; }
        if (!userYLim) { yMin = 0; yMax = data.length; }
    }

    /** 绘制面积填充（fill_between） */
    public void fillBetween(double[] x, double[] y1, double[] y2, String color) {
        updateLimits(x, y1); updateLimits(x, y2);
        Color c = parseColor(color, elements.size());
        elements.add(new FillBetweenElement(x, y1, y2, new Color(c.getRed(), c.getGreen(), c.getBlue(), 60)));
    }
    public void fillBetween(double[] x, double[] y1, double[] y2) { fillBetween(x, y1, y2, null); }

    /** 绘制误差棒 */
    public void errorbar(double[] x, double[] y, double[] yerr, String color) {
        updateLimits(x, y);
        Color c = parseColor(color, elements.size());
        elements.add(new ErrorbarElement(x, y, yerr, c));
    }
    public void errorbar(double[] x, double[] y, double[] yerr) { errorbar(x, y, yerr, null); }

    /** 绘制箱线图 */
    public void boxplot(double[][] groups, String[] labels) {
        elements.add(new BoxplotElement(groups, labels));
    }

    /** 添加文字标注 */
    public void annotate(String text, double x, double y) {
        annotations.add(new Annotation(text, x, y));
    }

    /* ===== 样式设置 ===== */

    public void setTitle(String title) { this.title = title; }
    public void setXLabel(String label) { this.xlabel = label; }
    public void setYLabel(String label) { this.ylabel = label; }
    public void setXlim(double min, double max) { xMin = min; xMax = max; userXLim = true; }
    public void setYlim(double min, double max) { yMin = min; yMax = max; userYLim = true; }
    public void legend() { this.showLegend = true; }
    public void setGrid(boolean show) { this.showGrid = show; }
    public void setTitleFont(Font f) { this.titleFont = f; }
    public void setLabelFont(Font f) { this.labelFont = f; }
    public void setTickFont(Font f) { this.tickFont = f; }

    /* ===================== 渲染 ===================== */

    /**
     * 将所有图形元素渲染到 Graphics2D 上。
     *
     * @param g 由 Figure 提供的 Graphics2D 上下文
     */
    public void render(Graphics2D g) {
        // 为饼图特殊处理（不使用坐标轴）
        boolean hasPie = elements.stream().anyMatch(e -> e instanceof PieElement);
        if (hasPie) {
            for (PlotElement elem : elements) {
                if (elem instanceof PieElement) ((PieElement) elem).drawPie(g, x, y, w, h);
            }
            return;
        }

        // 计算绘图区域
        // 根据标签动态调整边距
        g.setFont(tickFont);
        FontMetrics tfm = g.getFontMetrics(tickFont);
        marginLeft = Math.max(70, tfm.stringWidth(formatVal(yMin)) + 30);
        marginBottom = Math.max(55, tfm.getHeight() + 25);

        int plotX = x + marginLeft;
        int plotY = y + marginTop;
        int plotW = w - marginLeft - marginRight;
        int plotH = h - marginTop - marginBottom;
        if (plotW < 50 || plotH < 50) return;

        // 补充数据范围边距
        if (!userXLim && xMin < xMax) {
            double pad = (xMax - xMin) * 0.05;
            if (pad == 0) pad = 1;
            xMin -= pad; xMax += pad;
        }
        if (!userYLim && yMin < yMax) {
            double pad = (yMax - yMin) * 0.05;
            if (pad == 0) pad = 1;
            yMin -= pad; yMax += pad;
        }

        // 绘制背景
        g.setColor(new Color(248, 249, 250));
        g.fillRect(plotX, plotY, plotW, plotH);

        // 绘制网格
        if (showGrid) drawGrid(g, plotX, plotY, plotW, plotH);

        // 绘制数据元素（裁剪到绘图区域）
        Shape oldClip = g.getClip();
        g.setClip(plotX, plotY, plotW, plotH);
        for (PlotElement elem : elements) {
            elem.draw(g, plotX, plotY, plotW, plotH, xMin, xMax, yMin, yMax);
        }
        // 绘制标注
        g.setFont(annotFont);
        for (Annotation ann : annotations) {
            if (ann instanceof ReferenceLine) {
                ReferenceLine ref = (ReferenceLine) ann;
                g.setColor(new Color(180, 180, 180));
                g.setStroke(new BasicStroke(1.0f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER,
                        10.0f, new float[]{6.0f, 4.0f}, 0.0f));
                if (ref.orientation.equals("h")) {
                    int ry = plotY + plotH - (int)((ref.pos - yMin) / (yMax - yMin) * plotH);
                    g.drawLine(plotX, ry, plotX + plotW, ry);
                } else {
                    int rx = plotX + (int)((ref.pos - xMin) / (xMax - xMin) * plotW);
                    g.drawLine(rx, plotY, rx, plotY + plotH);
                }
                g.setStroke(new BasicStroke(1.0f));
            } else if (ann instanceof SpanElement) {
                SpanElement span = (SpanElement) ann;
                g.setColor(new Color(200, 200, 200, 80));
                if (span.orientation.equals("h")) {
                    int sy1 = plotY + plotH - (int)((span.v1 - yMin) / (yMax - yMin) * plotH);
                    int sy2 = plotY + plotH - (int)((span.v2 - yMin) / (yMax - yMin) * plotH);
                    g.fillRect(plotX, Math.min(sy1, sy2), plotW, Math.abs(sy2 - sy1));
                } else {
                    int sx1 = plotX + (int)((span.v1 - xMin) / (xMax - xMin) * plotW);
                    int sx2 = plotX + (int)((span.v2 - xMin) / (xMax - xMin) * plotW);
                    g.fillRect(Math.min(sx1, sx2), plotY, Math.abs(sx2 - sx1), plotH);
                }
            } else if (ann instanceof TextAnnotation) {
                TextAnnotation ta = (TextAnnotation) ann;
                int px = plotX + (int)((ta.x - xMin) / (xMax - xMin) * plotW);
                int py = plotY + plotH - (int)((ta.y - yMin) / (yMax - yMin) * plotH);
                g.setFont(new Font(tickFont.getFamily(), Font.PLAIN, ta.fontSize));
                g.setColor(Color.BLACK);
                g.drawString(ta.text, px, py);
            } else {
                int px = plotX + (int)((ann.x - xMin) / (xMax - xMin) * plotW);
                int py = plotY + plotH - (int)((ann.y - yMin) / (yMax - yMin) * plotH);
                g.setColor(Color.BLACK);
                g.drawString(ann.text, px, py);
            }
        }
        g.setClip(oldClip);

        // 绘制边框
        g.setColor(Color.DARK_GRAY);
        g.drawRect(plotX, plotY, plotW, plotH);

        // 绘制刻度和标签
        drawTicks(g, plotX, plotY, plotW, plotH);

        // 绘制标题
        if (!title.isEmpty()) {
            g.setFont(titleFont);
            FontMetrics fm = g.getFontMetrics();
            int titleW = fm.stringWidth(title);
            g.setColor(Color.BLACK);
            g.drawString(title, x + (w - titleW) / 2, y + marginTop - 15);
        }

        // 绘制 X 轴标签
        if (!xlabel.isEmpty()) {
            g.setFont(labelFont);
            FontMetrics fm = g.getFontMetrics();
            int labelW = fm.stringWidth(xlabel);
            g.setColor(Color.BLACK);
            g.drawString(xlabel, plotX + (plotW - labelW) / 2, y + h - 8);
        }

        // 绘制 Y 轴标签（旋转90°）
        if (!ylabel.isEmpty()) {
            g.setFont(labelFont);
            FontMetrics fm = g.getFontMetrics();
            int labelW = fm.stringWidth(ylabel);
            Graphics2D g2 = (Graphics2D) g.create();
            g2.setColor(Color.BLACK);
            g2.translate(x + 12, plotY + (plotH + labelW) / 2);
            g2.rotate(-Math.PI / 2);
            g2.drawString(ylabel, 0, 0);
            g2.dispose();
        }

        // 绘制图例
        if (showLegend && !legendLabels.isEmpty()) {
            drawLegend(g, plotX + plotW - 10, plotY + 10);
        }

        // 绘制色条（当 showColorbar 为 true 且存在热力图元素时）
        if (showColorbar) {
            boolean hasHeatmap = elements.stream().anyMatch(e -> e instanceof HeatmapElement);
            if (hasHeatmap) {
                drawColorbar(g, plotX + plotW + 10, plotY, 20, plotH);
            }
        }
    }

    /* ===================== 绘图辅助方法 ===================== */

    /** 坐标转换：数据X → 像素X */
    private int toPixelX(double dataX, int plotX, int plotW) {
        if (xLogScale) {
            double logMin = Math.log10(Math.max(xMin, 1e-300));
            double logMax = Math.log10(Math.max(xMax, 1e-300));
            double logVal = Math.log10(Math.max(dataX, 1e-300));
            return plotX + (int)((logVal - logMin) / (logMax - logMin) * plotW);
        }
        return plotX + (int)((dataX - xMin) / (xMax - xMin) * plotW);
    }

    /** 坐标转换：数据Y → 像素Y */
    private int toPixelY(double dataY, int plotY, int plotH) {
        if (yLogScale) {
            double logMin = Math.log10(Math.max(yMin, 1e-300));
            double logMax = Math.log10(Math.max(yMax, 1e-300));
            double logVal = Math.log10(Math.max(dataY, 1e-300));
            return plotY + plotH - (int)((logVal - logMin) / (logMax - logMin) * plotH);
        }
        return plotY + plotH - (int)((dataY - yMin) / (yMax - yMin) * plotH);
    }

    private void drawGrid(Graphics2D g, int px, int py, int pw, int ph) {
        g.setColor(new Color(220, 220, 220));
        g.setStroke(new BasicStroke(0.5f));
        int nTicks = 5;
        for (int i = 1; i < nTicks; i++) {
            double t = (double) i / nTicks;
            int gx = px + (int)(t * pw);
            int gy = py + (int)(t * ph);
            g.drawLine(gx, py, gx, py + ph);
            g.drawLine(px, gy, px + pw, gy);
        }
    }

    private void drawTicks(Graphics2D g, int px, int py, int pw, int ph) {
        g.setFont(tickFont);
        g.setColor(Color.BLACK);
        FontMetrics fm = g.getFontMetrics();
        int nTicks = 5;
        for (int i = 0; i <= nTicks; i++) {
            double t = (double) i / nTicks;
            double xVal = xMin + t * (xMax - xMin);
            double yVal = yMin + t * (yMax - yMin);

            // X 刻度
            int tx = px + (int)(t * pw);
            g.drawLine(tx, py + ph, tx, py + ph + 5);
            String xl = formatVal(xVal);
            int xlw = fm.stringWidth(xl);
            g.drawString(xl, tx - xlw / 2, py + ph + 18);

            // Y 刻度
            int ty = py + ph - (int)(t * ph);
            g.drawLine(px - 5, ty, px, ty);
            String yl = formatVal(yVal);
            int ylw = fm.stringWidth(yl);
            g.drawString(yl, px - ylw - 8, ty + fm.getAscent() / 2);
        }
    }

    private void drawLegend(Graphics2D g, int rx, int ry) {
        g.setFont(legendFont);
        FontMetrics fm = g.getFontMetrics();
        int maxLabelW = 0;
        for (String label : legendLabels) maxLabelW = Math.max(maxLabelW, fm.stringWidth(label));
        int boxW = maxLabelW + 40;
        int lineHeight = fm.getHeight() + 4;
        int boxH = lineHeight * legendLabels.size() + 8;

        // 图例背景
        g.setColor(new Color(255, 255, 255, 220));
        g.fillRoundRect(rx - boxW, ry, boxW, boxH, 8, 8);
        g.setColor(Color.GRAY);
        g.drawRoundRect(rx - boxW, ry, boxW, boxH, 8, 8);

        // 图例条目
        for (int i = 0; i < legendLabels.size(); i++) {
            int ly = ry + 8 + i * lineHeight;
            g.setColor(legendColors.get(i));
            g.fillRect(rx - boxW + 8, ly, 15, fm.getAscent());
            g.setColor(Color.BLACK);
            g.drawString(legendLabels.get(i), rx - boxW + 28, ly + fm.getAscent());
        }
    }

    private void drawColorbar(Graphics2D g, int cx, int cy, int cw, int ch) {
        // 绘制渐变色条
        for (int i = 0; i < ch; i++) {
            double t = (double) i / ch;
            int r, gc, b;
            if (t < 0.5) {
                r = (int)(t * 2 * 255); gc = (int)(t * 2 * 255); b = 255;
            } else {
                r = 255; gc = (int)((1 - t) * 2 * 255); b = (int)((1 - t) * 2 * 255);
            }
            g.setColor(new Color(Math.min(255, r), Math.min(255, gc), Math.min(255, b)));
            g.fillRect(cx, cy + ch - i - 1, cw, 1);
        }
        g.setColor(Color.DARK_GRAY);
        g.drawRect(cx, cy, cw, ch);
        // 绘制刻度
        g.setFont(tickFont);
        g.setColor(Color.BLACK);
        FontMetrics fm = g.getFontMetrics();
        g.drawString("max", cx + cw + 3, cy + fm.getAscent());
        g.drawString("min", cx + cw + 3, cy + ch);
    }

    private void updateLimits(double[] xd, double[] yd) {
        for (double v : xd) { if (!userXLim) { xMin = Math.min(xMin, v); xMax = Math.max(xMax, v); } }
        for (double v : yd) { if (!userYLim) { yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); } }
    }

    private void addLegendEntry(String label, Color c) {
        if (label != null) { legendLabels.add(label); legendColors.add(c); }
    }

    private Color parseColor(String color, int index) {
        if (color == null) return PALETTE[index % PALETTE.length];
        switch (color.toLowerCase()) {
            case "r": case "red":     return Color.RED;
            case "g": case "green":   return Color.GREEN;
            case "b": case "blue":    return Color.BLUE;
            case "o": case "orange":  return Color.ORANGE;
            case "k": case "black":   return Color.BLACK;
            case "w": case "white":   return Color.WHITE;
            case "y": case "yellow":  return Color.YELLOW;
            case "c": case "cyan":    return Color.CYAN;
            case "m": case "magenta": return Color.MAGENTA;
            case "p": case "purple":  return new Color(148, 103, 189);
            default: return PALETTE[index % PALETTE.length];
        }
    }

    private String formatVal(double v) {
        if (Double.isNaN(v)) return "NaN";
        if (Math.abs(v) >= 1e6 || (Math.abs(v) < 0.01 && v != 0)) return String.format("%.2e", v);
        if (v == (long) v) return String.valueOf((long) v);
        return String.format("%.4g", v);
    }

    /* ===== Scale ===== */

    /** 设置 X 轴刻度类型："log" 或 "linear" */
    public void setXScale(String scale) {
        if ("log".equalsIgnoreCase(scale)) {
            this.xLogScale = true;
        } else {
            this.xLogScale = false;
        }
    }

    /** 设置 Y 轴刻度类型："log" 或 "linear" */
    public void setYScale(String scale) {
        if ("log".equalsIgnoreCase(scale)) {
            this.yLogScale = true;
        } else {
            this.yLogScale = false;
        }
    }

    /* ===== New chart types ===== */

    /**
     * 绘制小提琴图（近似实现：使用镜像直方图）。
     *
     * @param groups 每组的数据数组
     * @param labels 每组的标签
     */
    public void violin(double[][] groups, String[] labels) {
        elements.add(new ViolinElement(groups, labels));
    }

    /**
     * 显示图像（heatmap 的别名，自动显示色条）。
     *
     * @param data 二维数据矩阵
     */
    public void imshow(double[][] data) {
        elements.add(new HeatmapElement(data));
        if (!userXLim) { xMin = 0; xMax = data[0].length; }
        if (!userYLim) { yMin = 0; yMax = data.length; }
        this.showColorbar = true;
    }

    /**
     * 绘制等高线图（简化实现：绘制填充等高带）。
     *
     * @param data   二维数据矩阵
     * @param levels 等高线层级数
     */
    public void contour(double[][] data, int levels) {
        elements.add(new ContourElement(data, levels));
        if (!userXLim) { xMin = 0; xMax = data[0].length; }
        if (!userYLim) { yMin = 0; yMax = data.length; }
    }

    /* ===== Styling ===== */

    /**
     * 设置绘图样式。
     *
     * @param style 样式名称："ggplot", "seaborn", "dark_background"
     */
    public void setStyle(String style) {
        this.styleName = style;
        switch (style.toLowerCase()) {
            case "ggplot":
                this.titleFont = new Font("Microsoft YaHei", Font.BOLD, 16);
                this.labelFont = new Font("Microsoft YaHei", Font.PLAIN, 13);
                this.tickFont  = new Font("Microsoft YaHei", Font.PLAIN, 11);
                this.legendFont = new Font("Microsoft YaHei", Font.PLAIN, 11);
                this.showGrid = true;
                break;
            case "seaborn":
                this.titleFont = new Font("Segoe UI", Font.BOLD, 16);
                this.labelFont = new Font("Segoe UI", Font.PLAIN, 13);
                this.tickFont  = new Font("Segoe UI", Font.PLAIN, 11);
                this.legendFont = new Font("Segoe UI", Font.PLAIN, 11);
                this.showGrid = true;
                break;
            case "dark_background":
                this.titleFont = new Font("Consolas", Font.BOLD, 16);
                this.labelFont = new Font("Consolas", Font.PLAIN, 13);
                this.tickFont  = new Font("Consolas", Font.PLAIN, 11);
                this.legendFont = new Font("Consolas", Font.PLAIN, 11);
                this.showGrid = true;
                break;
            default:
                break;
        }
    }

    /** 设置是否显示色条（用于热力图/imshow） */
    public void setColorbar(boolean show) { this.showColorbar = show; }

    /** 设置散点图的标记大小 */
    public void setMarkerSize(int size) { this.markerSize = size; }

    /** 设置折线图的线宽 */
    public void setLineWidth(float width) { this.lineWidth = width; }

    /**
     * 设置折线图的线型。
     *
     * @param style 线型："solid", "dashed", "dotted"
     */
    public void setLineStyle(String style) { this.lineStyle = style; }

    /* ===== Annotations ===== */

    /** 绘制水平参考线 */
    public void axhline(double y) {
        annotations.add(new ReferenceLine("h", y, 0, 0));
    }

    /** 绘制垂直参考线 */
    public void axvline(double x) {
        annotations.add(new ReferenceLine("v", 0, x, 0));
    }

    /** 绘制水平跨度填充 */
    public void axhspan(double y1, double y2) {
        annotations.add(new SpanElement("h", y1, y2, 0, 0));
    }

    /** 绘制垂直跨度填充 */
    public void axvspan(double x1, double x2) {
        annotations.add(new SpanElement("v", 0, 0, x1, x2));
    }

    /**
     * 在数据坐标处添加文字。
     *
     * @param text    文字内容
     * @param x       X 坐标
     * @param y       Y 坐标
     * @param fontSize 字体大小
     */
    public void text(String text, double x, double y, int fontSize) {
        annotations.add(new TextAnnotation(text, x, y, fontSize));
    }

    /* ===== Twin axes ===== */

    /**
     * 创建共享 X 轴但使用不同 Y 轴的双轴对象。
     *
     * @return 新的 Axes 对象（共享同一 Figure 和 X 轴）
     */
    public Axes twinx() {
        Axes twin = new Axes(this.figure, this.x, this.y, this.w, this.h);
        twin.xMin = this.xMin;
        twin.xMax = this.xMax;
        twin.userXLim = this.userXLim;
        twin.marginRight = 70;
        return twin;
    }

    /* ===================== 绘图元素接口 ===================== */

    private interface PlotElement {
        void draw(Graphics2D g, int plotX, int plotY, int plotW, int plotH,
                  double xMin, double xMax, double yMin, double yMax);
    }

    /* ===================== 折线图 ===================== */
    private class LineElement implements PlotElement {
        double[] xd, yd; Color color;
        LineElement(double[] xd, double[] yd, Color color) { this.xd = xd; this.yd = yd; this.color = color; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            g.setColor(color);
            g.setStroke(new BasicStroke(2.0f));
            for (int i = 0; i < xd.length - 1; i++) {
                int x1 = px + (int)((xd[i] - xMin) / (xMax - xMin) * pw);
                int y1 = py + ph - (int)((yd[i] - yMin) / (yMax - yMin) * ph);
                int x2 = px + (int)((xd[i + 1] - xMin) / (xMax - xMin) * pw);
                int y2 = py + ph - (int)((yd[i + 1] - yMin) / (yMax - yMin) * ph);
                g.drawLine(x1, y1, x2, y2);
            }
            // 绘制数据点
            for (int i = 0; i < xd.length; i++) {
                int cx = px + (int)((xd[i] - xMin) / (xMax - xMin) * pw);
                int cy = py + ph - (int)((yd[i] - yMin) / (yMax - yMin) * ph);
                g.fillOval(cx - 3, cy - 3, 6, 6);
            }
        }
    }

    /* ===================== 柱状图 ===================== */
    private class BarElement implements PlotElement {
        String[] labels; double[] values; Color color;
        BarElement(String[] labels, double[] values, Color color) { this.labels = labels; this.values = values; this.color = color; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int n = values.length;
            double barW = (double) pw / n * 0.7;
            double gap = (double) pw / n * 0.15;
            int baseY = py + ph - (int)((0 - yMin) / (yMax - yMin) * ph);
            for (int i = 0; i < n; i++) {
                int bx = px + (int)(gap + i * (barW + 2 * gap));
                int by = py + ph - (int)((values[i] - yMin) / (yMax - yMin) * ph);
                int bh = Math.abs(baseY - by);
                int drawY = Math.min(by, baseY);
                g.setColor(color);
                g.fillRoundRect(bx, drawY, (int) barW, bh, 4, 4);
                g.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 180));
                g.drawRoundRect(bx, drawY, (int) barW, bh, 4, 4);
                // 类别标签
                if (labels != null && i < labels.length) {
                    g.setColor(Color.BLACK);
                    g.setFont(tickFont);
                    FontMetrics fm = g.getFontMetrics();
                    int lw = fm.stringWidth(labels[i]);
                    g.drawString(labels[i], bx + (int)(barW / 2) - lw / 2, py + ph + 18);
                }
            }
        }
    }

    /* ===================== 散点图 ===================== */
    private class ScatterElement implements PlotElement {
        double[] xd, yd; Color color;
        ScatterElement(double[] xd, double[] yd, Color color) { this.xd = xd; this.yd = yd; this.color = color; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            g.setColor(color);
            for (int i = 0; i < xd.length; i++) {
                int cx = px + (int)((xd[i] - xMin) / (xMax - xMin) * pw);
                int cy = py + ph - (int)((yd[i] - yMin) / (yMax - yMin) * ph);
                g.fillOval(cx - 5, cy - 5, 10, 10);
            }
        }
    }

    /* ===================== 直方图 ===================== */
    private class HistogramElement implements PlotElement {
        double[] centers, counts; double barW; Color color;
        HistogramElement(double[] centers, double[] counts, double barW, Color color) {
            this.centers = centers; this.counts = counts; this.barW = barW; this.color = color;
        }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int baseY = py + ph - (int)((0 - yMin) / (yMax - yMin) * ph);
            for (int i = 0; i < centers.length; i++) {
                int bx = px + (int)((centers[i] - barW / 2 - xMin) / (xMax - xMin) * pw);
                int bw = Math.max(1, (int)(barW / (xMax - xMin) * pw));
                int by = py + ph - (int)((counts[i] - yMin) / (yMax - yMin) * ph);
                int bh = Math.abs(baseY - by);
                g.setColor(color);
                g.fillRect(bx, Math.min(by, baseY), bw, bh);
            }
        }
    }

    /* ===================== 饼图 ===================== */
    private class PieElement implements PlotElement {
        double[] values; String[] labels; Color[] colors;
        PieElement(double[] values, String[] labels, Color[] colors) {
            this.values = values; this.labels = labels; this.colors = colors;
        }
        // 饼图不使用坐标系，直接在区域中心绘制
        void drawPie(Graphics2D g, int rx, int ry, int rw, int rh) {
            double total = 0;
            for (double v : values) total += v;
            int cx = rx + rw / 2, cy = ry + rh / 2;
            int radius = Math.min(rw, rh) / 3;
            double startAngle = 90;
            for (int i = 0; i < values.length; i++) {
                double sweep = values[i] / total * 360;
                g.setColor(colors[i]);
                g.fillArc(cx - radius, cy - radius, radius * 2, radius * 2,
                          (int) startAngle, (int) -sweep);
                // 标签
                if (labels != null && i < labels.length) {
                    double midAngle = Math.toRadians(startAngle - sweep / 2);
                    int lx = cx + (int)((radius + 20) * Math.cos(midAngle));
                    int ly = cy - (int)((radius + 20) * Math.sin(midAngle));
                    g.setColor(Color.BLACK);
                    g.setFont(legendFont);
                    FontMetrics fm = g.getFontMetrics();
                    g.drawString(labels[i], lx - fm.stringWidth(labels[i]) / 2, ly);
                }
                startAngle -= sweep;
            }
        }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {}
    }

    /* ===================== 热力图 ===================== */
    private class HeatmapElement implements PlotElement {
        double[][] data;
        HeatmapElement(double[][] data) { this.data = data; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int rows = data.length, cols = data[0].length;
            double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
            for (double[] row : data) for (double v : row) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
            if (lo == hi) hi = lo + 1;
            double cellW = (double) pw / cols, cellH = (double) ph / rows;
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    double t = (data[r][c] - lo) / (hi - lo);
                    Color color = heatmapColor(t);
                    g.setColor(color);
                    g.fillRect(px + (int)(c * cellW), py + (int)(r * cellH),
                               (int) cellW + 1, (int) cellH + 1);
                }
            }
        }
        private Color heatmapColor(double t) {
            // 蓝→白→红 渐变
            int r, gc, b;
            if (t < 0.5) {
                r = (int)(t * 2 * 255); gc = (int)(t * 2 * 255); b = 255;
            } else {
                r = 255; gc = (int)((1 - t) * 2 * 255); b = (int)((1 - t) * 2 * 255);
            }
            return new Color(Math.min(255, r), Math.min(255, gc), Math.min(255, b));
        }
    }

    /* ===================== 面积填充 ===================== */
    private class FillBetweenElement implements PlotElement {
        double[] x, y1, y2; Color color;
        FillBetweenElement(double[] x, double[] y1, double[] y2, Color color) {
            this.x = x; this.y1 = y1; this.y2 = y2; this.color = color;
        }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            Path2D path = new Path2D.Double();
            path.moveTo(px + (x[0] - xMin) / (xMax - xMin) * pw,
                        py + ph - (y1[0] - yMin) / (yMax - yMin) * ph);
            for (int i = 1; i < x.length; i++)
                path.lineTo(px + (x[i] - xMin) / (xMax - xMin) * pw,
                            py + ph - (y1[i] - yMin) / (yMax - yMin) * ph);
            for (int i = x.length - 1; i >= 0; i--)
                path.lineTo(px + (x[i] - xMin) / (xMax - xMin) * pw,
                            py + ph - (y2[i] - yMin) / (yMax - yMin) * ph);
            path.closePath();
            g.setColor(color);
            g.fill(path);
        }
    }

    /* ===================== 误差棒 ===================== */
    private class ErrorbarElement implements PlotElement {
        double[] xd, yd, yerr; Color color;
        ErrorbarElement(double[] xd, double[] yd, double[] yerr, Color color) {
            this.xd = xd; this.yd = yd; this.yerr = yerr; this.color = color;
        }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            g.setColor(color);
            g.setStroke(new BasicStroke(1.5f));
            for (int i = 0; i < xd.length; i++) {
                int cx = px + (int)((xd[i] - xMin) / (xMax - xMin) * pw);
                int cy = py + ph - (int)((yd[i] - yMin) / (yMax - yMin) * ph);
                int ytop = py + ph - (int)((yd[i] + yerr[i] - yMin) / (yMax - yMin) * ph);
                int ybot = py + ph - (int)((yd[i] - yerr[i] - yMin) / (yMax - yMin) * ph);
                g.drawLine(cx, ytop, cx, ybot);        // 竖线
                g.drawLine(cx - 4, ytop, cx + 4, ytop); // 上横线
                g.drawLine(cx - 4, ybot, cx + 4, ybot); // 下横线
                g.fillOval(cx - 3, cy - 3, 6, 6);       // 中心点
            }
        }
    }

    /* ===================== 箱线图 ===================== */
    private class BoxplotElement implements PlotElement {
        double[][] groups; String[] labels;
        BoxplotElement(double[][] groups, String[] labels) { this.groups = groups; this.labels = labels; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int n = groups.length;
            double boxW = (double) pw / n * 0.6;
            for (int i = 0; i < n; i++) {
                double[] sorted = groups[i].clone();
                java.util.Arrays.sort(sorted);
                double q1 = percentile(sorted, 25);
                double med = percentile(sorted, 50);
                double q3 = percentile(sorted, 75);
                double iqr = q3 - q1;
                double whiskerLow = Math.max(sorted[0], q1 - 1.5 * iqr);
                double whiskerHigh = Math.min(sorted[sorted.length - 1], q3 + 1.5 * iqr);
                int cx = px + (int)((i + 0.5) * pw / n);
                int bx = (int)(cx - boxW / 2);

                g.setColor(PALETTE[i % PALETTE.length]);
                // 箱体
                int boxTop = py + ph - (int)((q3 - yMin) / (yMax - yMin) * ph);
                int boxBot = py + ph - (int)((q1 - yMin) / (yMax - yMin) * ph);
                g.fillRect(bx, boxTop, (int) boxW, boxBot - boxTop);
                g.setColor(Color.BLACK);
                g.drawRect(bx, boxTop, (int) boxW, boxBot - boxTop);
                // 中位数线
                int medY = py + ph - (int)((med - yMin) / (yMax - yMin) * ph);
                g.setStroke(new BasicStroke(2.5f));
                g.drawLine(bx, medY, bx + (int) boxW, medY);
                g.setStroke(new BasicStroke(1f));
                // 须线
                int wHigh = py + ph - (int)((whiskerHigh - yMin) / (yMax - yMin) * ph);
                int wLow = py + ph - (int)((whiskerLow - yMin) / (yMax - yMin) * ph);
                g.drawLine(cx, boxTop, cx, wHigh);
                g.drawLine(cx, boxBot, cx, wLow);
                g.drawLine(bx, wHigh, bx + (int) boxW, wHigh);
                g.drawLine(bx, wLow, bx + (int) boxW, wLow);
                // 标签
                if (labels != null && i < labels.length) {
                    g.setFont(tickFont);
                    FontMetrics fm = g.getFontMetrics();
                    g.drawString(labels[i], cx - fm.stringWidth(labels[i]) / 2, py + ph + 18);
                }
            }
        }
        private double percentile(double[] sorted, double p) {
            double idx = p / 100.0 * (sorted.length - 1);
            int lo = (int) Math.floor(idx), hi = (int) Math.ceil(idx);
            double frac = idx - lo;
            return sorted[lo] * (1 - frac) + sorted[hi] * frac;
        }
    }

    /* ===================== 小提琴图 ===================== */
    private class ViolinElement implements PlotElement {
        double[][] groups; String[] labels;
        ViolinElement(double[][] groups, String[] labels) { this.groups = groups; this.labels = labels; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int n = groups.length;
            double segW = (double) pw / n;
            for (int gi = 0; gi < n; gi++) {
                double[] data = groups[gi];
                double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
                for (double v : data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
                if (lo == hi) hi = lo + 1;
                int bins = 20;
                double binW = (hi - lo) / bins;
                int[] counts = new int[bins];
                for (double v : data) {
                    int b = Math.min((int)((v - lo) / binW), bins - 1);
                    if (b < 0) b = 0;
                    counts[b]++;
                }
                int maxCount = 0;
                for (int c : counts) maxCount = Math.max(maxCount, c);
                double halfBox = segW * 0.35;
                int cx = px + (int)((gi + 0.5) * segW);
                g.setColor(PALETTE[gi % PALETTE.length]);
                // 绘制镜像直方图
                for (int b = 0; b < bins; b++) {
                    double ratio = (double) counts[b] / maxCount;
                    int w = (int)(ratio * halfBox);
                    double centerVal = lo + (b + 0.5) * binW;
                    int cy = py + ph - (int)((centerVal - yMin) / (yMax - yMin) * ph);
                    int halfH = Math.max(1, (int)(binW / (yMax - yMin) * ph / 2));
                    g.setColor(new Color(PALETTE[gi % PALETTE.length].getRed(),
                                         PALETTE[gi % PALETTE.length].getGreen(),
                                         PALETTE[gi % PALETTE.length].getBlue(), 150));
                    g.fillRect(cx - w, cy - halfH, 2 * w, halfH * 2);
                }
                // 中位数线
                java.util.Arrays.sort(data);
                double median = data[data.length / 2];
                int medY = py + ph - (int)((median - yMin) / (yMax - yMin) * ph);
                g.setColor(Color.BLACK);
                g.setStroke(new BasicStroke(2.0f));
                g.drawLine(cx - 6, medY, cx + 6, medY);
                // 标签
                if (labels != null && gi < labels.length) {
                    g.setFont(tickFont);
                    FontMetrics fm = g.getFontMetrics();
                    g.drawString(labels[gi], cx - fm.stringWidth(labels[gi]) / 2, py + ph + 18);
                }
            }
        }
    }

    /* ===================== 等高线图 ===================== */
    private class ContourElement implements PlotElement {
        double[][] data; int levels;
        ContourElement(double[][] data, int levels) { this.data = data; this.levels = levels; }
        public void draw(Graphics2D g, int px, int py, int pw, int ph,
                         double xMin, double xMax, double yMin, double yMax) {
            int rows = data.length, cols = data[0].length;
            double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
            for (double[] row : data) for (double v : row) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
            if (lo == hi) hi = lo + 1;
            double cellW = (double) pw / cols, cellH = (double) ph / rows;
            // 绘制填充等高带
            for (int lv = 0; lv < levels; lv++) {
                double threshold = lo + (lv + 1.0) / levels * (hi - lo);
                double t = (double) lv / levels;
                Color bandColor = new Color(
                    (int)(t * 40 + 80), (int)(t * 80 + 100), (int)((1 - t) * 200 + 55), 100);
                g.setColor(bandColor);
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < cols; c++) {
                        if (data[r][c] >= threshold) {
                            g.fillRect(px + (int)(c * cellW), py + (int)(r * cellH),
                                       (int) cellW + 1, (int) cellH + 1);
                        }
                    }
                }
            }
        }
    }

    /* ===================== 标注 ===================== */
    private static class Annotation {
        String text; double x, y;
        Annotation(String text, double x, double y) { this.text = text; this.x = x; this.y = y; }
    }

    /* ===================== 参考线 ===================== */
    private static class ReferenceLine extends Annotation {
        String orientation; // "h" = horizontal, "v" = vertical
        double pos; // y 值（水平）或 x 值（垂直）
        ReferenceLine(String orientation, double y, double x, double dummy) {
            super("", x, y);
            this.orientation = orientation;
            this.pos = orientation.equals("h") ? y : x;
        }
    }

    /* ===================== 跨度填充 ===================== */
    private static class SpanElement extends Annotation {
        String orientation;
        double v1, v2;
        SpanElement(String orientation, double y1, double y2, double x1, double x2) {
            super("", 0, 0);
            this.orientation = orientation;
            if (orientation.equals("h")) { this.v1 = y1; this.v2 = y2; }
            else { this.v1 = x1; this.v2 = x2; }
        }
    }

    /* ===================== 文字标注 ===================== */
    private static class TextAnnotation extends Annotation {
        int fontSize;
        TextAnnotation(String text, double x, double y, int fontSize) {
            super(text, x, y);
            this.fontSize = fontSize;
        }
    }
}
