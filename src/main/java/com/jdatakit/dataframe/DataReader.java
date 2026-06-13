/**
 * 文件名：DataReader.java
 * 项目名：JDataKit
 * 描述：数据读写门面类（Facade），提供统一的静态方法接口用于读取CSV文件、
 *       写入CSV文件、导出HTML表格等操作，底层委托给CsvReader和CsvWriter实现。
 * @author JDataKit
 */
package com.jdatakit.dataframe;

import com.jdatakit.io.CsvReader;
import com.jdatakit.io.CsvWriter;

/**
 * 数据读写门面类，为DataFrame提供统一的数据读写接口。
 * <p>
 * 作为外观模式（Facade Pattern）的实现，DataReader将底层的CSV读取、CSV写入、
 * HTML导出等操作统一封装为简洁的静态方法，方便用户调用。
 * <p>
 * 使用示例：
 * <pre>
 *   // 读取CSV文件
 *   DataFrame df = DataReader.readCsv("data.csv");
 *
 *   // 读取自定义分隔符的CSV
 *   DataFrame df = DataReader.readCsv("data.tsv", '\t', true);
 *
 *   // 写入CSV文件
 *   DataReader.toCsv(df, "output.csv");
 *
 *   // 导出为HTML文件
 *   DataReader.toHtml(df, "output.html");
 *
 *   // 获取HTML字符串（如嵌入到Web页面中）
 *   String html = DataReader.toHtmlString(df);
 * </pre>
 */
public class DataReader {

    /**
     * 读取CSV文件（使用默认参数：逗号分隔，含表头行）。
     *
     * @param path CSV文件路径
     * @return 读取到的DataFrame对象
     * @throws RuntimeException 如果文件读取失败
     */
    public static DataFrame readCsv(String path) {
        return CsvReader.readCsv(path);
    }

    /**
     * 使用指定参数读取CSV文件。
     *
     * @param path       CSV文件路径
     * @param delimiter  列分隔符（如逗号','、制表符'\t'、分号';'等）
     * @param hasHeader  是否包含表头行（第一行是否为列名）
     * @return 读取到的DataFrame对象
     * @throws RuntimeException 如果文件读取失败
     */
    public static DataFrame readCsv(String path, char delimiter, boolean hasHeader) {
        return CsvReader.readCsv(path, delimiter, hasHeader);
    }

    /**
     * 将DataFrame写入CSV文件（使用默认参数：逗号分隔，含表头行）。
     *
     * @param df   要写入的DataFrame
     * @param path 输出CSV文件路径
     * @throws RuntimeException 如果文件写入失败
     */
    public static void toCsv(DataFrame df, String path) {
        CsvWriter.writeCsv(df, path);
    }

    /**
     * 将DataFrame导出为HTML表格文件。
     * <p>
     * 生成的HTML文件包含内联CSS样式，具有交替行颜色和悬停高亮效果。
     *
     * @param df   要导出的DataFrame
     * @param path 输出HTML文件路径
     * @throws RuntimeException 如果文件写入失败
     */
    public static void toHtml(DataFrame df, String path) {
        CsvWriter.toHtmlFile(df, path);
    }

    /**
     * 将DataFrame转换为HTML表格字符串。
     * <p>
     * 返回完整的HTML文档字符串，可直接嵌入到Web页面或写入文件。
     *
     * @param df 要转换的DataFrame
     * @return 包含完整HTML表格的字符串
     */
    public static String toHtmlString(DataFrame df) {
        return CsvWriter.toHtml(df);
    }
}
