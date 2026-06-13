/**
 * 文件名：CsvWriter.java
 * 项目名：JDataKit
 * 描述：CSV和HTML文件写入器，负责将DataFrame对象导出为CSV文件或HTML表格，
 *       支持自定义分隔符和表头选项，HTML导出支持内联样式和分页显示。
 * @author JDataKit
 */
package com.jdatakit.io;

import com.jdatakit.dataframe.DataFrame;
import com.jdatakit.dataframe.Series;
import java.io.*;
import java.util.List;

/**
 * DataFrame数据导出工具类，支持CSV和HTML两种格式的写入。
 * <p>
 * CSV写入特性：
 * <ul>
 *   <li>支持自定义分隔符（逗号、制表符、分号等）</li>
 *   <li>可选择是否写入表头行</li>
 *   <li>NaN值输出为空字符串</li>
 *   <li>整数值自动去除小数点</li>
 * </ul>
 * <p>
 * HTML导出特性：
 * <ul>
 *   <li>生成完整的HTML文档（含DOCTYPE、head、body）</li>
 *   <li>包含内联CSS样式（交替行颜色、悬停高亮、表头着色）</li>
 *   <li>默认最多显示100行，超出部分有截断提示</li>
 *   <li>支持自定义标题</li>
 * </ul>
 */
public class CsvWriter {

    /**
     * 将DataFrame写入CSV文件（使用默认参数：逗号分隔，含表头行）。
     *
     * @param df   要写入的DataFrame
     * @param path 输出CSV文件路径
     * @throws RuntimeException 如果文件写入失败
     */
    public static void writeCsv(DataFrame df, String path) {
        writeCsv(df, path, ',', true);
    }

    /**
     * 使用指定参数将DataFrame写入CSV文件。
     * <p>
     * 按行遍历所有数据，每行中各列以指定分隔符连接。
     * NaN值输出为空字符串，整数值去除小数部分。
     *
     * @param df          要写入的DataFrame
     * @param path        输出CSV文件路径
     * @param delimiter   列分隔符
     * @param writeHeader 是否写入表头行
     * @throws RuntimeException 如果文件写入失败
     */
    public static void writeCsv(DataFrame df, String path, char delimiter, boolean writeHeader) {
        try (PrintWriter writer = new PrintWriter(new FileWriter(path))) {
            List<String> colNames = df.columnNames();

            // 写入表头行
            if (writeHeader) {
                for (int c = 0; c < colNames.size(); c++) {
                    if (c > 0) writer.print(delimiter);
                    writer.print(colNames.get(c));
                }
                writer.println();
            }

            // 逐行写入数据
            int nRows = df.nRows();
            for (int r = 0; r < nRows; r++) {
                for (int c = 0; c < colNames.size(); c++) {
                    if (c > 0) writer.print(delimiter);
                    double val = df.get(r, colNames.get(c));
                    // NaN输出为空，整数去除小数点，其他保留原始精度
                    if (Double.isNaN(val)) writer.print("");
                    else if (val == (long) val) writer.print((long) val);
                    else writer.print(val);
                }
                writer.println();
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to write CSV: " + path, e);
        }
    }

    /**
     * 将DataFrame转换为完整的HTML表格字符串（使用默认标题）。
     *
     * @param df 要转换的DataFrame
     * @return 包含完整HTML文档的字符串
     */
    public static String toHtml(DataFrame df) {
        return toHtml(df, "JDataKit DataFrame");
    }

    /**
     * 将DataFrame转换为完整的HTML表格字符串。
     * <p>
     * 生成的HTML文档包含：
     * <ul>
     *   <li>内联CSS样式（表格边框、交替行颜色、悬停效果）</li>
     *   <li>带行号的表头（第一列为行号"#", 后续列为数据列名）</li>
     *   <li>最多100行数据，超出部分显示截断提示</li>
     *   <li>底部行数和列数统计</li>
     * </ul>
     *
     * @param df    要转换的DataFrame
     * @param title HTML页面标题
     * @return 包含完整HTML文档的字符串
     */
    public static String toHtml(DataFrame df, String title) {
        StringBuilder sb = new StringBuilder();
        // HTML文档头和内联CSS样式
        sb.append("<!DOCTYPE html><html><head><meta charset='UTF-8'>\n");
        sb.append("<style>\n");
        sb.append("table { border-collapse: collapse; font-family: monospace; font-size: 13px; }\n");
        sb.append("th, td { padding: 6px 12px; text-align: right; border: 1px solid #ddd; }\n");
        sb.append("th { background: #4CAF50; color: white; }\n");
        sb.append("tr:nth-child(even) { background: #f2f2f2; }\n");
        sb.append("tr:hover { background: #ddd; }\n");
        sb.append("</style></head><body>\n");
        sb.append("<h3>").append(title).append("</h3>\n");
        // 表头（含行号列）
        sb.append("<table><thead><tr>");
        sb.append("<th>#</th>");
        for (String col : df.columnNames()) sb.append("<th>").append(col).append("</th>");
        sb.append("</tr></thead><tbody>\n");

        // 最多显示100行数据
        int maxRows = Math.min(df.nRows(), 100);
        for (int r = 0; r < maxRows; r++) {
            sb.append("<tr><td>").append(r).append("</td>");
            for (String col : df.columnNames()) {
                double v = df.get(r, col);
                // NaN显示为"NaN"，整数去除小数点，其他保留4位小数
                if (Double.isNaN(v)) sb.append("<td>NaN</td>");
                else if (v == (long) v) sb.append("<td>").append((long) v).append("</td>");
                else sb.append("<td>").append(String.format("%.4f", v)).append("</td>");
            }
            sb.append("</tr>\n");
        }
        sb.append("</tbody></table>\n");
        // 超出行数提示
        if (df.nRows() > 100) sb.append("<p>... ").append(df.nRows() - 100).append(" more rows</p>\n");
        // 底部统计信息
        sb.append("<p>").append(df.nRows()).append(" rows x ").append(df.nCols()).append(" columns</p>\n");
        sb.append("</body></html>");
        return sb.toString();
    }

    /**
     * 将DataFrame导出为HTML文件。
     *
     * @param df   要导出的DataFrame
     * @param path 输出HTML文件路径
     * @throws RuntimeException 如果文件写入失败
     */
    public static void toHtmlFile(DataFrame df, String path) {
        try (PrintWriter writer = new PrintWriter(new FileWriter(path))) {
            writer.print(toHtml(df));
        } catch (IOException e) {
            throw new RuntimeException("Failed to write HTML: " + path, e);
        }
    }
}
