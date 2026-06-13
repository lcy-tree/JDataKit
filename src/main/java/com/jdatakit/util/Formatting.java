/**
 * 文件名：Formatting.java
 * 项目名：JDataKit
 * 描述：数值格式化工具类，提供双精度浮点数格式化、科学计数法、千分位分隔、
 *       表格格式化和进度条生成等实用方法。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.util.Locale;

/**
 * 数值格式化工具类。
 * <p>
 * 提供一系列静态方法，用于将数值转换为美观的文本表示。
 * 所有方法均为纯函数，无副作用。
 *
 * <p>使用示例：
 * <pre>{@code
 * Formatting.formatDouble(3.14159, 2);        // "3.14"
 * Formatting.formatScientific(0.00123);        // "1.23E-3"
 * Formatting.formatWithCommas(1234567.89);     // "1,234,567.89"
 * Formatting.formatProgressBar(7, 10, 20);     // "[=========>   ] 70%"
 * }</pre>
 */
public final class Formatting {

    /** 不允许实例化 */
    private Formatting() { }

    /**
     * 将双精度浮点数格式化为指定小数位数的字符串。
     * <p>
     * 特殊值处理：
     * <ul>
     *   <li>NaN → "NaN"</li>
     *   <li>+Infinity → "Inf"</li>
     *   <li>-Infinity → "-Inf"</li>
     *   <li>整数值（如 3.0）→ 去除小数部分 "3"</li>
     * </ul>
     *
     * @param value    待格式化的数值
     * @param decimals 保留的小数位数（>= 0）
     * @return 格式化后的字符串
     */
    public static String formatDouble(double value, int decimals) {
        if (Double.isNaN(value))    return "NaN";
        if (Double.isInfinite(value)) return value > 0 ? "Inf" : "-Inf";
        if (decimals < 0) decimals = 0;

        // 整数值直接输出整数形式
        if (decimals == 0 || (value == Math.floor(value) && !Double.isInfinite(value))) {
            return String.valueOf((long) value);
        }
        return String.format(Locale.US, "%." + decimals + "f", value);
    }

    /**
     * 将数值格式化为科学计数法。
     * <p>
     * 格式为 "a.bcdE±e"，其中 a 为 1~9 的整数，bcd 为尾数小数部分。
     *
     * @param value 待格式化的数值
     * @return 科学计数法字符串
     */
    public static String formatScientific(double value) {
        if (Double.isNaN(value))    return "NaN";
        if (Double.isInfinite(value)) return value > 0 ? "Inf" : "-Inf";
        if (value == 0.0) return "0.00E0";
        return String.format(Locale.US, "%.2E", value);
    }

    /**
     * 将数值格式化为带千分位分隔符的字符串。
     * <p>
     * 整数部分每三位用逗号分隔，小数部分保留两位。
     *
     * @param value 待格式化的数值
     * @return 带千分位分隔符的字符串
     */
    public static String formatWithCommas(double value) {
        if (Double.isNaN(value))    return "NaN";
        if (Double.isInfinite(value)) return value > 0 ? "Inf" : "-Inf";

        // 整数值不显示小数部分
        if (value == Math.floor(value) && !Double.isInfinite(value)) {
            return String.format(Locale.US, "%,d", (long) value);
        }
        return String.format(Locale.US, "%,.2f", value);
    }

    /**
     * 将二维数据格式化为对齐的文本表格。
     * <p>
     * 表头居中对齐，数据右对齐，列宽自适应。
     * 数据使用 {@link #formatDouble(double, int)} 格式化（默认 4 位小数）。
     * 若行数超过 maxRows，末尾添加截断提示。
     *
     * @param headers 列名数组
     * @param data    二维数据数组（data[行][列]）
     * @param maxRows 最多显示的行数
     * @return 格式化后的表格字符串
     */
    public static String formatTable(String[] headers, double[][] data, int maxRows) {
        if (headers == null || headers.length == 0) return "";
        int nCols = headers.length;
        int displayRows = Math.min(data.length, maxRows);

        // 计算每列宽度（取表头和数据的最大宽度）
        int[] widths = new int[nCols];
        for (int c = 0; c < nCols; c++) {
            widths[c] = headers[c].length();
        }
        String[][] formatted = new String[displayRows][nCols];
        for (int r = 0; r < displayRows; r++) {
            for (int c = 0; c < nCols; c++) {
                formatted[r][c] = formatDouble(data[r][c], 4);
                widths[c] = Math.max(widths[c], formatted[r][c].length());
            }
        }

        StringBuilder sb = new StringBuilder();

        // 表头（居中对齐）
        for (int c = 0; c < nCols; c++) {
            if (c > 0) sb.append(" | ");
            sb.append(padCenter(headers[c], widths[c]));
        }
        sb.append('\n');

        // 分隔线
        for (int c = 0; c < nCols; c++) {
            if (c > 0) sb.append("-+-");
            sb.append(repeat('-', widths[c]));
        }
        sb.append('\n');

        // 数据行（右对齐）
        for (int r = 0; r < displayRows; r++) {
            for (int c = 0; c < nCols; c++) {
                if (c > 0) sb.append(" | ");
                sb.append(padLeft(formatted[r][c], widths[c]));
            }
            sb.append('\n');
        }

        if (data.length > maxRows) {
            sb.append("... (").append(data.length - maxRows).append(" more rows)\n");
        }
        return sb.toString();
    }

    /**
     * 生成文本进度条。
     * <p>
     * 格式：{@code [=========>   ] 70%}
     *
     * @param current 当前进度值
     * @param total   总计数值
     * @param width   进度条总宽度（含方括号）
     * @return 进度条字符串
     */
    public static String formatProgressBar(int current, int total, int width) {
        if (width < 5) width = 5;
        if (total <= 0) total = 1;
        double ratio = Math.max(0.0, Math.min(1.0, (double) current / total));

        int innerWidth = width - 2; // 去除方括号
        int filled = (int) (ratio * innerWidth);

        StringBuilder sb = new StringBuilder();
        sb.append('[');
        for (int i = 0; i < innerWidth; i++) {
            if (i < filled) {
                sb.append('=');
            } else if (i == filled && filled < innerWidth) {
                sb.append('>');
            } else {
                sb.append(' ');
            }
        }
        sb.append(']');
        sb.append(String.format(Locale.US, " %.0f%%", ratio * 100));
        return sb.toString();
    }

    /* ===== 内部辅助方法 ===== */

    /**
     * 字符串右对齐（左侧填充空格）。
     */
    private static String padLeft(String s, int width) {
        if (s.length() >= width) return s;
        return repeat(' ', width - s.length()) + s;
    }

    /**
     * 字符串居中对齐。
     */
    private static String padCenter(String s, int width) {
        if (s.length() >= width) return s;
        int leftPad = (width - s.length()) / 2;
        int rightPad = width - s.length() - leftPad;
        return repeat(' ', leftPad) + s + repeat(' ', rightPad);
    }

    /**
     * 重复字符。
     */
    private static String repeat(char c, int count) {
        char[] chars = new char[count];
        java.util.Arrays.fill(chars, c);
        return new String(chars);
    }
}
