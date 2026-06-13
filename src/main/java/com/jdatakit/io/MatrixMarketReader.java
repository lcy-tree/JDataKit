/**
 * 文件名：MatrixMarketReader.java
 * 项目名：JDataKit
 * 描述：Matrix Market格式（.mtx）文件读取器，支持读取稀疏和稠密两种矩阵格式，
 *       将Matrix Market文件解析为NDArray对象。
 * @author JDataKit
 */
package com.jdatakit.io;

import com.jdatakit.ndarray.NDArray;
import java.io.*;
import java.util.ArrayList;
import java.util.List;

/**
 * Matrix Market格式（.mtx）文件读取器。
 * <p>
 * Matrix Market是一种广泛使用的矩阵交换格式，由NIST定义，
 * 常用于稀疏矩阵数据的存储和交换（如SuiteSparse矩阵集合）。
 * <p>
 * 文件格式说明：
 * <ul>
 *   <li>以"%"开头的行为注释行，会被跳过</li>
 *   <li>第一个非注释行为矩阵维度信息：行数 列数 [非零元素数]</li>
 *   <li><b>稀疏格式</b>：每行包含"行号 列号 值"三个字段（1-indexed），仅存储非零元素</li>
 *   <li><b>稠密格式</b>：每行一个数值，按行优先顺序排列</li>
 * </ul>
 * <p>
 * 注意：稀疏矩阵最终以稠密NDArray存储，对于超大稀疏矩阵可能占用较多内存。
 */
public class MatrixMarketReader {

    /**
     * 读取Matrix Market格式的矩阵文件。
     * <p>
     * 根据头部信息自动判断是稀疏格式还是稠密格式：
     * <ul>
     *   <li>稀疏格式：头部包含3个字段（行数、列数、非零元素数），数据行格式为"行号 列号 值"</li>
     *   <li>稠密格式：头部包含2个字段（行数、列数），数据按行优先顺序排列</li>
     * </ul>
     * <p>
     * 注意：Matrix Market规范中行号和列号为1-indexed（从1开始），
     * 读取时自动转换为0-indexed。
     *
     * @param path Matrix Market文件路径（.mtx）
     * @return 解析后的二维NDArray对象
     * @throws RuntimeException 如果文件读取失败或格式错误
     */
    public static NDArray readMtx(String path) {
        try (BufferedReader reader = new BufferedReader(new FileReader(path))) {
            String line;
            int rows = 0, cols = 0;
            boolean isSparse = false;

            // 跳过注释行（以"%"开头），读取矩阵维度头部信息
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("%")) continue;
                String[] parts = line.trim().split("\\s+");
                rows = Integer.parseInt(parts[0]);
                cols = Integer.parseInt(parts[1]);
                // 头部含3个字段则为稀疏格式（第3个字段为非零元素数）
                isSparse = parts.length > 2;
                break;
            }

            if (isSparse) {
                // 稀疏格式：每行 "行号 列号 值"（1-indexed），读取后转为稠密矩阵
                double[][] matrix = new double[rows][cols];
                while ((line = reader.readLine()) != null) {
                    if (line.trim().isEmpty() || line.startsWith("%")) continue;
                    String[] parts = line.trim().split("\\s+");
                    int r = Integer.parseInt(parts[0]) - 1; // 1-indexed转0-indexed
                    int c = Integer.parseInt(parts[1]) - 1;
                    double v = Double.parseDouble(parts[2]);
                    matrix[r][c] = v;
                }
                return NDArray.array(matrix);
            } else {
                // 稠密格式：数据按行优先顺序排列，每行一个数值
                double[][] matrix = new double[rows][cols];
                int r = 0, c = 0;
                while ((line = reader.readLine()) != null) {
                    if (line.trim().isEmpty() || line.startsWith("%")) continue;
                    matrix[r][c] = Double.parseDouble(line.trim());
                    c++;
                    // 当前行填满后换到下一行
                    if (c >= cols) { c = 0; r++; }
                }
                return NDArray.array(matrix);
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to read Matrix Market file: " + path, e);
        }
    }
}
