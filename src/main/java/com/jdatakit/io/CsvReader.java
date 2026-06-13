/**
 * 文件名：CsvReader.java
 * 项目名：JDataKit
 * 描述：CSV文件读取器，支持通过JNI调用原生C解析器进行高性能读取，
 *       并提供纯Java回退实现以确保跨平台兼容性。
 * @author JDataKit
 */
package com.jdatakit.io;

import com.jdatakit.NativeLoader;
import com.jdatakit.dataframe.DataFrame;
import com.jdatakit.dataframe.Series;
import java.io.*;
import java.util.*;

/**
 * CSV文件读取器，负责将CSV文件解析为DataFrame对象。
 * <p>
 * 读取策略采用双层降级机制：
 * <ol>
 *   <li><b>优先使用原生解析器</b>：通过JNI调用C语言实现的高性能CSV解析器</li>
 *   <li><b>回退到Java解析器</b>：当原生库不可用或解析失败时，使用纯Java实现</li>
 * </ol>
 * <p>
 * 特性：
 * <ul>
 *   <li>支持自定义分隔符（逗号、制表符、分号等）</li>
 *   <li>支持有表头和无表头两种模式</li>
 *   <li>非数值数据自动转换为NaN</li>
 *   <li>自动跳过空行</li>
 * </ul>
 */
public class CsvReader {
    /** 静态初始化块：确保原生C库已加载 */
    static { NativeLoader.ensureLoaded(); }

    /**
     * JNI原生CSV解析方法（由C语言实现）。
     * <p>
     * 返回Object数组：[String[] headers, double[][] data, Integer nRows, Integer nCols]，
     * 若原生解析失败则返回null。
     *
     * @param path       文件路径
     * @param delimiter  列分隔符
     * @param hasHeader  是否包含表头行
     * @return 解析结果数组，失败时返回null
     */
    private static native Object[] nativeParse(String path, char delimiter, boolean hasHeader);

    /**
     * 读取CSV文件（使用默认参数：逗号分隔，含表头行）。
     *
     * @param path CSV文件路径
     * @return 解析后的DataFrame对象
     * @throws RuntimeException 如果文件读取失败
     */
    public static DataFrame readCsv(String path) {
        return readCsv(path, ',', true);
    }

    /**
     * 使用指定参数读取CSV文件。
     * <p>
     * 优先调用原生C解析器，若原生解析失败或不可用则自动回退到Java解析器。
     *
     * @param path       CSV文件路径
     * @param delimiter  列分隔符
     * @param hasHeader  是否包含表头行
     * @return 解析后的DataFrame对象
     * @throws RuntimeException 如果文件读取失败
     */
    public static DataFrame readCsv(String path, char delimiter, boolean hasHeader) {
        try {
            // 尝试使用原生C解析器（高性能）
            Object[] result = nativeParse(path, delimiter, hasHeader);
            if (result == null) return readCsvJava(path, delimiter, hasHeader);

            String[] headers = (String[]) result[0];
            double[][] data = (double[][]) result[1];
            int nRows = ((Integer) result[2]);
            int nCols = ((Integer) result[3]);

            // 将原生解析结果转换为DataFrame
            LinkedHashMap<String, Series> columns = new LinkedHashMap<>();
            for (int c = 0; c < nCols; c++) {
                String colName = (headers != null && c < headers.length) ? headers[c] : "col_" + c;
                columns.put(colName, new Series(data[c], colName));
            }
            return new DataFrame(columns);
        } catch (Exception e) {
            // 原生解析失败，回退到Java解析器
            return readCsvJava(path, delimiter, hasHeader);
        }
    }

    /**
     * 纯Java实现的CSV读取器（回退方案）。
     * <p>
     * 逐行读取文件，按分隔符拆分每行数据，将数值单元格解析为double，
     * 非数值单元格解析为NaN。适用于原生库不可用的环境。
     *
     * @param path       CSV文件路径
     * @param delimiter  列分隔符
     * @param hasHeader  是否包含表头行
     * @return 解析后的DataFrame对象
     * @throws RuntimeException 如果文件读取失败
     */
    public static DataFrame readCsvJava(String path, char delimiter, boolean hasHeader) {
        try (BufferedReader reader = new BufferedReader(new FileReader(path))) {
            // 逐行读取所有数据行（跳过空行）
            List<String[]> rows = new ArrayList<>();
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty()) continue;
                rows.add(line.split(String.valueOf(delimiter), -1));
            }

            if (rows.isEmpty()) return new DataFrame(new LinkedHashMap<>());

            // 确定数据起始行和列数
            int startRow = hasHeader ? 1 : 0;
            int nCols = rows.get(0).length;
            int nRows = rows.size() - startRow;

            // 提取或生成列头
            String[] headers = new String[nCols];
            if (hasHeader) {
                for (int c = 0; c < nCols; c++) headers[c] = rows.get(0)[c].trim();
            } else {
                for (int c = 0; c < nCols; c++) headers[c] = "col_" + c;
            }

            // 将字符串数据转换为double数组
            LinkedHashMap<String, Series> columns = new LinkedHashMap<>();
            for (int c = 0; c < nCols; c++) {
                double[] colData = new double[nRows];
                for (int r = 0; r < nRows; r++) {
                    String cell = rows.get(r + startRow)[c].trim();
                    // 尝试解析为数值，非数值标记为NaN
                    try { colData[r] = Double.parseDouble(cell); }
                    catch (NumberFormatException e) { colData[r] = Double.NaN; }
                }
                columns.put(headers[c], new Series(colData, headers[c]));
            }
            return new DataFrame(columns);
        } catch (IOException e) {
            throw new RuntimeException("Failed to read CSV: " + path, e);
        }
    }
}
