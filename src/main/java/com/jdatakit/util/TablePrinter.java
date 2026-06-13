/**
 * 文件名：TablePrinter.java
 * 项目名：JDataKit
 * 描述：表格打印器，支持自适应列宽、多种对齐方式、边框样式、
 *       长内容截断和数字格式化，用于在控制台美观地展示表格数据。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * 表格打印器。
 * <p>
 * 将二维数据以对齐的文本表格形式输出到指定的 {@link PrintStream}。
 * 支持自定义对齐方式、边框样式、列宽限制和数字格式。
 *
 * <p>使用示例：
 * <pre>{@code
 * TablePrinter printer = new TablePrinter();
 * String[] headers = {"姓名", "年龄", "薪资"};
 * List<String[]> rows = new ArrayList<>();
 * rows.add(new String[]{"张三", "28", "15000.50"});
 * rows.add(new String[]{"李四", "35", "22000.00"});
 * printer.print(headers, rows, System.out);
 * }</pre>
 *
 * <p>输出效果：
 * <pre>
 * +------+------+----------+
 * | 姓名 | 年龄 |   薪资   |
 * +------+------+----------+
 * | 张三 |  28  | 15000.50 |
 * | 李四 |  35  | 22000.00 |
 * +------+------+----------+
 * </pre>
 */
public class TablePrinter {

    /**
     * 表格配置（可变）。
     * <p>
     * 通过 {@link TablePrinter#getConfig()} 获取并修改。
     */
    public static class TableConfig {
        /** 文本对齐方式 */
        public enum Alignment { LEFT, CENTER, RIGHT }

        /** 对齐方式（默认 LEFT） */
        private Alignment align = Alignment.LEFT;
        /** 单元格最大宽度（超过则截断，默认 40） */
        private int maxWidth = 40;
        /** 边框样式 */
        private BorderStyle borderStyle = BorderStyle.BOX;
        /** 数字格式化模式（null 表示不格式化） */
        private String numberFormat = null;

        /** 获取对齐方式 */
        public Alignment getAlign() { return align; }
        /** 设置对齐方式 */
        public void setAlign(Alignment align) { this.align = align; }

        /** 获取最大列宽 */
        public int getMaxWidth() { return maxWidth; }
        /** 设置最大列宽 */
        public void setMaxWidth(int maxWidth) { this.maxWidth = maxWidth; }

        /** 获取边框样式 */
        public BorderStyle getBorderStyle() { return borderStyle; }
        /** 设置边框样式 */
        public void setBorderStyle(BorderStyle borderStyle) { this.borderStyle = borderStyle; }

        /** 获取数字格式 */
        public String getNumberFormat() { return numberFormat; }
        /** 设置数字格式（如 "%.2f"） */
        public void setNumberFormat(String numberFormat) { this.numberFormat = numberFormat; }
    }

    /**
     * 边框样式枚举。
     */
    public enum BorderStyle {
        /** 经典方框边框（使用 Unicode 制表符） */
        BOX("┌", "┐", "└", "┘", "─", "│", "┬", "┴", "┼", "├", "┤"),

        /** ASCII 边框（纯 ASCII 字符，兼容性最好） */
        ASCII("+", "+", "+", "+", "-", "|", "+", "+", "+", "+", "+"),

        /** 无边框（仅有空格分隔） */
        NONE("", "", "", "", "", " ", "", "", "", "", "");

        final String topLeft, topRight, bottomLeft, bottomRight;
        final String horizontal, vertical;
        final String topCross, bottomCross, centerCross, leftCross, rightCross;

        BorderStyle(String tl, String tr, String bl, String br,
                    String h, String v,
                    String tc, String bc, String cc, String lc, String rc) {
            this.topLeft      = tl;  this.topRight     = tr;
            this.bottomLeft   = bl;  this.bottomRight  = br;
            this.horizontal   = h;   this.vertical     = v;
            this.topCross     = tc;  this.bottomCross  = bc;
            this.centerCross  = cc;  this.leftCross    = lc;
            this.rightCross   = rc;
        }
    }

    /** 表格配置 */
    private final TableConfig config;

    /**
     * 使用默认配置构造表格打印器。
     */
    public TablePrinter() {
        this.config = new TableConfig();
    }

    /**
     * 使用指定配置构造表格打印器。
     *
     * @param config 表格配置
     */
    public TablePrinter(TableConfig config) {
        this.config = config;
    }

    /**
     * 获取表格配置（可修改）。
     *
     * @return 表格配置对象
     */
    public TableConfig getConfig() {
        return config;
    }

    /**
     * 将表格打印到指定输出流。
     *
     * @param headers 列名数组
     * @param rows    数据行列表，每行为字符串数组
     * @param out     输出流
     */
    public void print(String[] headers, List<String[]> rows, PrintStream out) {
        if (headers == null || headers.length == 0) {
            out.println("(空表)");
            return;
        }

        int nCols = headers.length;

        // 格式化所有单元格
        List<String[]> formattedRows = new ArrayList<>();
        for (String[] row : rows) {
            String[] formatted = new String[nCols];
            for (int c = 0; c < nCols; c++) {
                String cell = c < row.length ? row[c] : "";
                formatted[c] = formatCell(cell);
            }
            formattedRows.add(formatted);
        }

        // 计算列宽（取表头和数据的最大宽度）
        int[] colWidths = new int[nCols];
        for (int c = 0; c < nCols; c++) {
            colWidths[c] = displayWidth(headers[c]);
            for (String[] row : formattedRows) {
                colWidths[c] = Math.max(colWidths[c], displayWidth(row[c]));
            }
            colWidths[c] = Math.min(colWidths[c], config.maxWidth);
        }

        BorderStyle bs = config.borderStyle;

        // 无边框模式简化输出
        if (bs == BorderStyle.NONE) {
            printRow(headers, colWidths, bs, out);
            for (String[] row : formattedRows) {
                printRow(row, colWidths, bs, out);
            }
            return;
        }

        // 顶边框
        out.println(buildHorizontalLine(colWidths, bs.topLeft, bs.topCross, bs.topRight));

        // 表头
        printRow(headers, colWidths, bs, out);

        // 表头与数据之间的分隔线
        out.println(buildHorizontalLine(colWidths, bs.leftCross, bs.centerCross, bs.rightCross));

        // 数据行
        for (String[] row : formattedRows) {
            printRow(row, colWidths, bs, out);
        }

        // 底边框
        out.println(buildHorizontalLine(colWidths, bs.bottomLeft, bs.bottomCross, bs.bottomRight));
    }

    /**
     * 将表格转换为字符串。
     *
     * @param headers 列名数组
     * @param rows    数据行列表
     * @return 表格文本
     */
    public String toString(String[] headers, List<String[]> rows) {
        java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
        print(headers, rows, new PrintStream(baos));
        return baos.toString();
    }

    /* ===== 内部实现 ===== */

    /**
     * 格式化单元格内容（数字格式化、截断）。
     */
    private String formatCell(String cell) {
        if (cell == null) return "";

        // 尝试数字格式化
        if (config.numberFormat != null) {
            try {
                double num = Double.parseDouble(cell);
                cell = String.format(Locale.US, config.numberFormat, num);
            } catch (NumberFormatException ignored) {
                // 非数字，保持原样
            }
        }

        // 截断过长内容
        if (displayWidth(cell) > config.maxWidth) {
            cell = truncate(cell, config.maxWidth);
        }
        return cell;
    }

    /**
     * 打印一行数据。
     */
    private void printRow(String[] cells, int[] colWidths, BorderStyle bs, PrintStream out) {
        if (bs != BorderStyle.NONE) {
            out.print(bs.vertical);
        }
        for (int c = 0; c < colWidths.length; c++) {
            String cell = c < cells.length ? cells[c] : "";
            out.print(" ");
            out.print(padCell(cell, colWidths[c], config.align));
            out.print(" ");
            if (bs != BorderStyle.NONE) {
                out.print(bs.vertical);
            }
        }
        out.println();
    }

    /**
     * 构建水平分隔线。
     */
    private String buildHorizontalLine(int[] colWidths, String left, String cross, String right) {
        StringBuilder sb = new StringBuilder();
        sb.append(left);
        for (int c = 0; c < colWidths.length; c++) {
            sb.append(config.borderStyle.horizontal.repeat(colWidths[c] + 2));
            sb.append(c < colWidths.length - 1 ? cross : right);
        }
        return sb.toString();
    }

    /**
     * 根据对齐方式填充单元格。
     */
    private static String padCell(String text, int width, TableConfig.Alignment align) {
        int textWidth = displayWidth(text);
        int padding = Math.max(0, width - textWidth);

        switch (align) {
            case RIGHT:
                return repeat(' ', padding) + text;
            case CENTER:
                int leftPad = padding / 2;
                int rightPad = padding - leftPad;
                return repeat(' ', leftPad) + text + repeat(' ', rightPad);
            case LEFT:
            default:
                return text + repeat(' ', padding);
        }
    }

    /**
     * 截断字符串到指定显示宽度。
     */
    private static String truncate(String s, int maxWidth) {
        int currentWidth = 0;
        int charIndex = 0;
        for (int i = 0; i < s.length(); i++) {
            int w = charWidth(s.charAt(i));
            if (currentWidth + w > maxWidth - 1) break; // 留 1 位给省略号
            currentWidth += w;
            charIndex = i + 1;
        }
        return s.substring(0, charIndex) + "…"; // Unicode 省略号
    }

    /**
     * 计算字符串的显示宽度（CJK 字符占 2 列）。
     */
    private static int displayWidth(String s) {
        int width = 0;
        for (int i = 0; i < s.length(); i++) {
            width += charWidth(s.charAt(i));
        }
        return width;
    }

    /**
     * 获取单个字符的显示宽度。
     */
    private static int charWidth(char c) {
        // CJK 统一汉字、CJK 扩展、全角标点等占 2 列
        if ((c >= 0x4E00 && c <= 0x9FFF) ||
            (c >= 0x3000 && c <= 0x303F) ||
            (c >= 0xFF00 && c <= 0xFFEF) ||
            (c >= 0x3400 && c <= 0x4DBF)) {
            return 2;
        }
        return 1;
    }

    /**
     * 重复字符生成字符串。
     */
    private static String repeat(char c, int count) {
        char[] chars = new char[Math.max(0, count)];
        java.util.Arrays.fill(chars, c);
        return new String(chars);
    }
}
