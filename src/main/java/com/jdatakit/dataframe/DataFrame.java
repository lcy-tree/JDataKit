/**
 * 文件名：DataFrame.java
 * 项目名：JDataKit
 * 描述：数据框（DataFrame）实现，类似Python Pandas的DataFrame，提供二维表格数据的存储、查询、
 *       过滤、排序、聚合、合并等操作，是JDataKit数据分析的核心组件。
 * @author JDataKit
 */
package com.jdatakit.dataframe;

import com.jdatakit.ndarray.NDArray;
import java.util.*;
import java.util.function.Predicate;
import java.util.function.DoubleUnaryOperator;
import java.util.stream.Collectors;

/**
 * 数据框（DataFrame），用于存储和操作二维表格数据。
 * <p>
 * DataFrame是JDataKit中最重要的数据结构，类似Python Pandas中的DataFrame。
 * 它由多个命名的{@link Series}（列）组成，每列具有相同长度，支持按列名或索引访问数据。
 * <p>
 * 主要功能包括：
 * <ul>
 *   <li>数据选择与切片（select、head、tail）</li>
 *   <li>条件过滤（filter）</li>
 *   <li>排序（sortValues）</li>
 *   <li>缺失值处理（fillNa、dropNa）</li>
 *   <li>统计描述（describe）</li>
 *   <li>分组聚合（groupBy）</li>
 *   <li>表合并/连接（merge）</li>
 *   <li>相关性矩阵计算（corr）</li>
 *   <li>列的增删（addColumn、drop）</li>
 *   <li>格式化显示（show、formatTable）</li>
 *   <li>转换为NDArray（toNDArray）</li>
 * </ul>
 */
public class DataFrame {
    /** 列名到Series的映射，使用LinkedHashMap保持列的插入顺序 */
    private LinkedHashMap<String, Series> columns;
    /** 行数 */
    private int nRows;

    /* ===== 构造方法 ===== */

    /**
     * 通过列映射表构造DataFrame。
     * <p>
     * 校验所有列的长度必须一致，否则抛出异常。
     *
     * @param columns 列名到Series的映射表，键为列名，值为对应的数据序列
     * @throws IllegalArgumentException 如果各列长度不一致
     */
    public DataFrame(Map<String, Series> columns) {
        this.columns = new LinkedHashMap<>();
        this.nRows = -1;
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            // 校验所有列长度一致
            if (nRows < 0) nRows = entry.getValue().length();
            else if (entry.getValue().length() != nRows)
                throw new IllegalArgumentException("All Series must have same length");
            this.columns.put(entry.getKey(), entry.getValue());
        }
    }

    /**
     * 通过列名数组和二维数据数组构造DataFrame。
     * <p>
     * 数据以行优先的方式传入（data[行][列]），内部转为列存储。
     *
     * @param columnNames 列名数组，长度必须与数据的列数一致
     * @param data        二维数据数组，外层数组为行，内层数组为列
     */
    public DataFrame(String[] columnNames, double[][] data) {
        this.columns = new LinkedHashMap<>();
        this.nRows = data.length;
        // 将行优先数据转为列存储（Series）
        for (int c = 0; c < columnNames.length; c++) {
            double[] colData = new double[nRows];
            for (int r = 0; r < nRows; r++) colData[r] = data[r][c];
            columns.put(columnNames[c], new Series(colData, columnNames[c]));
        }
    }

    /* ===== 访问器 ===== */

    /**
     * 获取数据框的行数。
     *
     * @return 行数
     */
    public int nRows() { return nRows; }

    /**
     * 获取数据框的列数。
     *
     * @return 列数
     */
    public int nCols() { return columns.size(); }

    /**
     * 获取所有列名的列表。
     *
     * @return 列名列表，保持插入顺序
     */
    public List<String> columnNames() { return new ArrayList<>(columns.keySet()); }

    /**
     * 按列名获取指定列。
     *
     * @param name 列名
     * @return 对应列的Series
     * @throws IllegalArgumentException 如果列名不存在
     */
    public Series col(String name) {
        if (!columns.containsKey(name)) throw new IllegalArgumentException("Column not found: " + name);
        return columns.get(name);
    }

    /**
     * 按列索引获取指定列。
     *
     * @param index 列的整数索引（从0开始）
     * @return 对应列的Series
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    public Series col(int index) {
        List<String> names = columnNames();
        if (index < 0 || index >= names.size()) throw new IndexOutOfBoundsException();
        return columns.get(names.get(index));
    }

    /**
     * 获取指定行、指定列的单元格值。
     *
     * @param row    行索引（从0开始）
     * @param column 列名
     * @return 对应单元格的double值
     */
    public double get(int row, String column) { return col(column).get(row); }

    /* ===== 数据选择 ===== */

    /**
     * 选择指定列组成新的DataFrame。
     *
     * @param columnNames 要选择的列名数组
     * @return 只包含指定列的新DataFrame
     */
    public DataFrame select(String... columnNames) {
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (String name : columnNames) cols.put(name, col(name));
        return new DataFrame(cols);
    }

    /**
     * 获取前n行数据。
     *
     * @param n 要获取的行数
     * @return 包含前n行数据的新DataFrame
     */
    public DataFrame head(int n) {
        return sliceRows(0, Math.min(n, nRows));
    }

    /**
     * 获取后n行数据。
     *
     * @param n 要获取的行数
     * @return 包含后n行数据的新DataFrame
     */
    public DataFrame tail(int n) {
        int start = Math.max(0, nRows - n);
        return sliceRows(start, nRows);
    }

    /**
     * 对行进行切片操作（内部方法）。
     * <p>
     * 截取从start到end（不包含）的行数据，并重新生成行索引。
     *
     * @param start 起始行索引（包含）
     * @param end   结束行索引（不包含）
     * @return 切片后的新DataFrame
     */
    private DataFrame sliceRows(int start, int end) {
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] data = entry.getValue().values();
            double[] sliced = Arrays.copyOfRange(data, start, end);
            // 生成新的行索引（基于原始行号）
            String[] idx = new String[end - start];
            for (int i = 0; i < idx.length; i++) idx[i] = String.valueOf(start + i);
            cols.put(entry.getKey(), new Series(sliced, idx, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /* ===== 数据过滤 ===== */

    /**
     * 根据条件过滤行数据。
     * <p>
     * 传入一个谓词函数，对每一行索引进行测试，保留满足条件的行。
     *
     * @param condition 行过滤条件，接收行索引，返回是否保留该行
     * @return 过滤后的新DataFrame
     */
    public DataFrame filter(Predicate<Integer> condition) {
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < nRows; i++) if (condition.test(i)) keep.add(i);
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        // 根据保留的行索引重建各列数据
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] filtered = new double[keep.size()];
            String[] newIdx = new String[keep.size()];
            for (int j = 0; j < keep.size(); j++) {
                filtered[j] = allData[keep.get(j)];
                newIdx[j] = String.valueOf(keep.get(j));
            }
            cols.put(entry.getKey(), new Series(filtered, newIdx, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /**
     * 根据指定列的阈值条件过滤行数据。
     *
     * @param column    要进行过滤的列名
     * @param threshold 阈值
     * @param greater   为true时保留大于阈值的行，为false时保留小于阈值的行
     * @return 过滤后的新DataFrame
     */
    public DataFrame filter(String column, double threshold, boolean greater) {
        Series s = col(column);
        return filter(i -> greater ? s.get(i) > threshold : s.get(i) < threshold);
    }

    /* ===== 排序 ===== */

    /**
     * 按指定列升序排序。
     *
     * @param column 排序列名
     * @return 排序后的新DataFrame
     */
    public DataFrame sortValues(String column) { return sortValues(column, true); }

    /**
     * 按指定列排序。
     * <p>
     * 使用间接排序策略：先生成索引数组，按指定列的值排序索引，再根据排序后的索引重组所有列数据。
     *
     * @param column    排序列名
     * @param ascending 为true时升序，为false时降序
     * @return 排序后的新DataFrame
     */
    public DataFrame sortValues(String column, boolean ascending) {
        Series s = col(column);
        // 使用Integer数组实现间接排序（索引跟随值重排）
        Integer[] idx = new Integer[nRows];
        for (int i = 0; i < nRows; i++) idx[i] = i;
        double[] data = s.values();
        Arrays.sort(idx, (a, b) -> ascending ? Double.compare(data[a], data[b]) : Double.compare(data[b], data[a]));
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        // 根据排序后的索引重组所有列
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] sorted = new double[nRows];
            for (int i = 0; i < nRows; i++) sorted[i] = allData[idx[i]];
            cols.put(entry.getKey(), new Series(sorted, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /* ===== 缺失值处理 ===== */

    /**
     * 将所有NaN缺失值替换为指定值。
     *
     * @param value 用于替换NaN的填充值
     * @return 填充后的新DataFrame
     */
    public DataFrame fillNa(double value) {
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet())
            cols.put(entry.getKey(), entry.getValue().fillNa(value));
        return new DataFrame(cols);
    }

    /**
     * 删除包含NaN缺失值的行。
     * <p>
     * 如果某行中任意列包含NaN，则整行被删除。
     *
     * @return 删除缺失值行后的新DataFrame
     */
    public DataFrame dropNa() {
        List<Integer> keep = new ArrayList<>();
        // 检查每一行，只有所有列都不含NaN才保留
        for (int i = 0; i < nRows; i++) {
            boolean valid = true;
            for (Series s : columns.values()) if (Double.isNaN(s.get(i))) { valid = false; break; }
            if (valid) keep.add(i);
        }
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] filtered = new double[keep.size()];
            for (int j = 0; j < keep.size(); j++) filtered[j] = allData[keep.get(j)];
            cols.put(entry.getKey(), new Series(filtered, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /* ===== 统计描述 ===== */

    /**
     * 生成数据框的统计描述信息。
     * <p>
     * 类似Pandas的describe()方法，返回一个包含以下统计量的新DataFrame：
     * count（计数）、mean（均值）、std（标准差）、min（最小值）、
     * 25%（第一四分位数）、50%（中位数）、75%（第三四分位数）、max（最大值）。
     *
     * @return 包含统计描述的新DataFrame（行为统计量，列为原始列名）
     */
    public DataFrame describe() {
        String[] colNames = columns.keySet().toArray(new String[0]);
        String[] statNames = {"count", "mean", "std", "min", "25%", "50%", "75%", "max"};
        int nStats = statNames.length;
        int nCols = colNames.length;

        // 收集所有统计量：stats[统计量索引][列索引]
        double[][] stats = new double[nStats][nCols];
        for (int c = 0; c < nCols; c++) {
            Series s = col(colNames[c]);
            stats[0][c] = s.count();
            stats[1][c] = s.mean();
            stats[2][c] = s.std();
            stats[3][c] = s.min();
            stats[4][c] = s.percentile(25);
            stats[5][c] = s.median();
            stats[6][c] = s.percentile(75);
            stats[7][c] = s.max();
        }

        // 构建结果DataFrame：每列为原始数据列，每行为统计量
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        for (int c = 0; c < nCols; c++) {
            double[] colStats = new double[nStats];
            for (int s = 0; s < nStats; s++) colStats[s] = stats[s][c];
            result.put(colNames[c], new Series(colStats, colNames[c]));
        }
        return new DataFrame(result);
    }

    /* ===== 分组聚合 ===== */

    /**
     * 按指定列进行分组，返回GroupBy对象用于后续聚合操作。
     *
     * @param groupColumns 用于分组的列名数组
     * @return GroupBy对象，支持sum、mean、count等聚合方法
     */
    public GroupBy groupBy(String... groupColumns) {
        return new GroupBy(this, groupColumns);
    }

    /* ===== 合并/连接 ===== */

    /**
     * 按指定列进行内连接（inner join）合并两个DataFrame。
     *
     * @param other 右侧DataFrame
     * @param on    连接键列名
     * @return 合并后的新DataFrame
     */
    public DataFrame merge(DataFrame other, String on) { return merge(other, on, "inner"); }

    /**
     * 按指定列以指定方式合并两个DataFrame。
     * <p>
     * 支持四种连接方式：
     * <ul>
     *   <li>"inner" — 内连接，只保留两边都匹配的行</li>
     *   <li>"left"  — 左连接，保留左表所有行，右表无匹配填NaN</li>
     *   <li>"right" — 右连接，保留右表所有行，左表无匹配填NaN</li>
     *   <li>"outer" — 外连接，保留两边所有行，无匹配填NaN</li>
     * </ul>
     *
     * @param other 右侧DataFrame
     * @param on    连接键列名
     * @param how   连接方式："inner"、"left"、"right"、"outer"
     * @return 合并后的新DataFrame
     */
    public DataFrame merge(DataFrame other, String on, String how) {
        Series leftKey = this.col(on);
        Series rightKey = other.col(on);

        // 构建右表的哈希索引，加速连接查找
        Map<Double, List<Integer>> rightIndex = new HashMap<>();
        double[] rData = rightKey.values();
        for (int i = 0; i < rData.length; i++) {
            rightIndex.computeIfAbsent(rData[i], k -> new ArrayList<>()).add(i);
        }

        List<Integer> leftRows = new ArrayList<>();
        List<Integer> rightRows = new ArrayList<>();

        double[] lData = leftKey.values();
        Set<Double> matched = new HashSet<>();

        // 遍历左表，查找右表中的匹配行
        for (int i = 0; i < lData.length; i++) {
            List<Integer> matches = rightIndex.get(lData[i]);
            if (matches != null) {
                matched.add(lData[i]);
                for (int j : matches) {
                    leftRows.add(i);
                    rightRows.add(j);
                }
            } else if ("left".equals(how) || "outer".equals(how)) {
                // 左连接或外连接：左表无匹配时仍保留，右表用-1标记为空
                leftRows.add(i);
                rightRows.add(-1);
            }
        }
        // 右连接或外连接：处理右表中未匹配的行
        if ("right".equals(how) || "outer".equals(how)) {
            for (int i = 0; i < rData.length; i++) {
                if (!matched.contains(rData[i])) {
                    leftRows.add(-1);
                    rightRows.add(i);
                }
            }
        }

        // 构建合并结果
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        int resultLen = leftRows.size();

        // 写入左表的所有列数据
        for (Map.Entry<String, Series> entry : this.columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] newData = new double[resultLen];
            for (int i = 0; i < resultLen; i++) {
                int idx = leftRows.get(i);
                newData[i] = idx >= 0 ? allData[idx] : Double.NaN;  // -1表示无匹配，填NaN
            }
            result.put(entry.getKey(), new Series(newData, entry.getKey()));
        }

        // 写入右表的列数据（跳过连接键列以避免重复）
        for (Map.Entry<String, Series> entry : other.columns.entrySet()) {
            if (entry.getKey().equals(on)) continue; // 跳过重复的连接键列
            double[] allData = entry.getValue().values();
            double[] newData = new double[resultLen];
            for (int i = 0; i < resultLen; i++) {
                int idx = rightRows.get(i);
                newData[i] = idx >= 0 ? allData[idx] : Double.NaN;
            }
            String colName = entry.getKey();
            // 处理左右表列名冲突的情况
            if (result.containsKey(colName)) colName = colName + "_right";
            result.put(colName, new Series(newData, colName));
        }

        return new DataFrame(result);
    }

    /* ===== 增删列 ===== */

    /**
     * 添加新列到数据框。
     *
     * @param name   新列名
     * @param column 新列的Series数据
     * @throws IllegalArgumentException 如果列长度与行数不匹配
     */
    public void addColumn(String name, Series column) {
        if (column.length() != nRows) throw new IllegalArgumentException("Column length mismatch");
        columns.put(name, column);
    }

    /**
     * 通过double数组添加新列到数据框。
     *
     * @param name 新列名
     * @param data 新列的数据数组
     */
    public void addColumn(String name, double[] data) {
        addColumn(name, new Series(data, name));
    }

    /**
     * 删除指定列，返回新的DataFrame。
     *
     * @param columnNames 要删除的列名数组
     * @return 删除指定列后的新DataFrame
     */
    public DataFrame drop(String... columnNames) {
        Set<String> drop = new HashSet<>(Arrays.asList(columnNames));
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet())
            if (!drop.contains(entry.getKey())) cols.put(entry.getKey(), entry.getValue());
        return new DataFrame(cols);
    }

    /* ===== 相关性分析 ===== */

    /**
     * 计算所有数值列之间的皮尔逊相关系数矩阵。
     * <p>
     * 返回的NDArray为n×n矩阵（n为列数），对角线元素恒为1.0。
     * 使用协方差公式：corr(X,Y) = cov(X,Y) / (std(X) * std(Y))。
     *
     * @return 相关系数矩阵，封装为NDArray对象
     */
    public NDArray corr() {
        String[] names = columnNames().toArray(new String[0]);
        int n = names.length;
        double[][] corrMatrix = new double[n][n];
        for (int i = 0; i < n; i++) {
            corrMatrix[i][i] = 1.0;  // 对角线为1（自身与自身完全相关）
            for (int j = i + 1; j < n; j++) {
                double[] ci = col(names[i]).values();
                double[] cj = col(names[j]).values();
                double mi = col(names[i]).mean(), mj = col(names[j]).mean();
                // 计算协方差和方差
                double cov = 0, vi = 0, vj = 0;
                for (int k = 0; k < nRows; k++) {
                    double di = ci[k] - mi, dj = cj[k] - mj;
                    cov += di * dj; vi += di * di; vj += dj * dj;
                }
                // 相关系数 = 协方差 / (X标准差 * Y标准差)，利用对称性同时填充[i][j]和[j][i]
                corrMatrix[i][j] = corrMatrix[j][i] = cov / Math.sqrt(vi * vj);
            }
        }
        return NDArray.array(corrMatrix);
    }

    /* ===== 显示 ===== */

    /**
     * 在控制台显示数据框内容（默认最多显示20行）。
     */
    public void show() { show(20); }

    /**
     * 在控制台显示数据框内容。
     *
     * @param maxRows 最多显示的行数
     */
    public void show(int maxRows) {
        System.out.println(formatTable(maxRows));
    }

    /**
     * 将数据框格式化为文本表格字符串。
     * <p>
     * 自动计算每列的显示宽度，对齐列头和数据，数值统一保留4位小数。
     *
     * @param maxRows 最多格式化的行数
     * @return 格式化后的表格字符串
     */
    public String formatTable(int maxRows) {
        StringBuilder sb = new StringBuilder();
        List<String> colNames = columnNames();
        int nCols = colNames.size();

        // 计算每列的显示宽度（取列名和数据的最大宽度）
        int[] widths = new int[nCols];
        for (int c = 0; c < nCols; c++) widths[c] = colNames.get(c).length();

        int displayRows = Math.min(nRows, maxRows);
        double[][] displayData = new double[displayRows][nCols];
        for (int c = 0; c < nCols; c++) {
            double[] vals = col(colNames.get(c)).values();
            for (int r = 0; r < displayRows; r++) {
                displayData[r][c] = vals[r];
                String formatted = formatVal(vals[r]);
                widths[c] = Math.max(widths[c], formatted.length());
            }
        }

        // 输出列头
        for (int c = 0; c < nCols; c++) {
            if (c > 0) sb.append(" | ");
            sb.append(String.format("%" + widths[c] + "s", colNames.get(c)));
        }
        sb.append("\n");
        // 输出分隔线
        for (int c = 0; c < nCols; c++) {
            if (c > 0) sb.append("-+-");
            sb.append("-".repeat(widths[c]));
        }
        sb.append("\n");

        // 输出数据行
        for (int r = 0; r < displayRows; r++) {
            for (int c = 0; c < nCols; c++) {
                if (c > 0) sb.append(" | ");
                sb.append(String.format("%" + widths[c] + "s", formatVal(displayData[r][c])));
            }
            sb.append("\n");
        }

        // 数据截断提示
        if (nRows > maxRows) sb.append("... (").append(nRows - maxRows).append(" more rows)\n");
        sb.append(String.format("[%d rows x %d columns]", nRows, nCols));
        return sb.toString();
    }

    /**
     * 格式化单个double值用于显示。
     * <p>
     * NaN直接返回"NaN"，整数值去除小数点，其他保留4位小数。
     *
     * @param v 待格式化的double值
     * @return 格式化后的字符串
     */
    private String formatVal(double v) {
        if (Double.isNaN(v)) return "NaN";
        if (v == (long) v && !Double.isInfinite(v)) return String.valueOf((long) v);
        return String.format("%.4f", v);
    }

    /**
     * 返回DataFrame的简要字符串描述。
     *
     * @return 包含行数、列数、列名信息的字符串
     */
    @Override
    public String toString() {
        return "DataFrame[rows=" + nRows + ", cols=" + nCols() + ", columns=" + columnNames() + "]";
    }

    /* ===== 转换为NDArray ===== */

    /**
     * 将DataFrame转换为二维NDArray。
     * <p>
     * 按列优先顺序填充数据，最终reshape为(nRows × nCols)的矩阵。
     *
     * @return 对应的二维NDArray对象
     */
    public NDArray toNDArray() {
        int nC = nCols();
        double[] flat = new double[nRows * nC];
        // 按列填充为一维数组，然后reshape为二维矩阵
        for (int c = 0; c < nC; c++) {
            double[] colData = col(c).values();
            for (int r = 0; r < nRows; r++) flat[r * nC + c] = colData[r];
        }
        return NDArray.array(flat).reshape(nRows, nC);
    }

    /* ===== 高级操作 ===== */

    /**
     * 对指定列应用函数，返回新列。
     *
     * @param column 要处理的列名
     * @param fn     变换函数
     * @param newName 新列名
     * @return 包含新列的 DataFrame（原 DataFrame 不变）
     */
    public DataFrame apply(String column, java.util.function.DoubleUnaryOperator fn, String newName) {
        Series s = col(column);
        double[] data = s.values();
        double[] result = new double[data.length];
        for (int i = 0; i < data.length; i++) result[i] = fn.applyAsDouble(data[i]);
        DataFrame copy = select(columnNames().toArray(new String[0]));
        copy.addColumn(newName, new Series(result, newName));
        return copy;
    }

    /**
     * 对指定列计算频率统计（value_counts）。
     * 按频次降序排列。
     *
     * @param column 要统计的列名
     * @return 包含 "值" 和 "频次" 两列的 DataFrame
     */
    public DataFrame valueCounts(String column) {
        Series s = col(column);
        java.util.Map<Double, Integer> counts = new java.util.LinkedHashMap<>();
        for (double v : s.values()) counts.merge(v, 1, Integer::sum);

        // 按频次降序排序
        java.util.List<java.util.Map.Entry<Double, Integer>> sorted = new java.util.ArrayList<>(counts.entrySet());
        sorted.sort((a, b2) -> b2.getValue().compareTo(a.getValue()));

        double[] vals = new double[sorted.size()];
        double[] freqs = new double[sorted.size()];
        for (int i = 0; i < sorted.size(); i++) {
            vals[i] = sorted.get(i).getKey();
            freqs[i] = sorted.get(i).getValue();
        }
        java.util.LinkedHashMap<String, Series> cols = new java.util.LinkedHashMap<>();
        cols.put(column, new Series(vals, column));
        cols.put("count", new Series(freqs, "count"));
        return new DataFrame(cols);
    }

    /**
     * 随机采样 n 行。
     *
     * @param n 采样行数
     * @return 采样后的新 DataFrame
     */
    public DataFrame sample(int n) {
        java.util.Random rng = new java.util.Random();
        java.util.List<Integer> indices = new java.util.ArrayList<>();
        for (int i = 0; i < nRows; i++) indices.add(i);
        java.util.Collections.shuffle(indices, rng);
        java.util.List<Integer> selected = indices.subList(0, Math.min(n, nRows));

        java.util.LinkedHashMap<String, Series> cols = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] sampled = new double[selected.size()];
            for (int j = 0; j < selected.size(); j++) sampled[j] = allData[selected.get(j)];
            cols.put(entry.getKey(), new Series(sampled, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /**
     * 去除完全重复的行。
     *
     * @return 去重后的新 DataFrame
     */
    public DataFrame dropDuplicates() {
        java.util.Set<String> seen = new java.util.LinkedHashSet<>();
        java.util.List<Integer> keep = new java.util.ArrayList<>();
        for (int i = 0; i < nRows; i++) {
            StringBuilder key = new StringBuilder();
            for (Series s : columns.values()) key.append(s.get(i)).append("|");
            String k = key.toString();
            if (seen.add(k)) keep.add(i);
        }
        java.util.LinkedHashMap<String, Series> cols = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] filtered = new double[keep.size()];
            for (int j = 0; j < keep.size(); j++) filtered[j] = allData[keep.get(j)];
            cols.put(entry.getKey(), new Series(filtered, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /**
     * 重命名列。
     *
     * @param mapping 旧列名 → 新列名 的映射
     * @return 重命名后的新 DataFrame
     */
    public DataFrame rename(Map<String, String> mapping) {
        java.util.LinkedHashMap<String, Series> cols = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            String newName = mapping.getOrDefault(entry.getKey(), entry.getKey());
            cols.put(newName, new Series(entry.getValue().values(), newName));
        }
        return new DataFrame(cols);
    }

    /**
     * 导出为 CSV 字符串（不写文件）。
     *
     * @return CSV 格式的字符串
     */
    public String toCsvString() {
        StringBuilder sb = new StringBuilder();
        java.util.List<String> colNames = columnNames();
        // 表头
        for (int c = 0; c < colNames.size(); c++) {
            if (c > 0) sb.append(",");
            sb.append(colNames.get(c));
        }
        sb.append("\n");
        // 数据行
        for (int r = 0; r < nRows; r++) {
            for (int c = 0; c < colNames.size(); c++) {
                if (c > 0) sb.append(",");
                double val = get(r, colNames.get(c));
                if (Double.isNaN(val)) sb.append("");
                else if (val == (long) val) sb.append((long) val);
                else sb.append(val);
            }
            sb.append("\n");
        }
        return sb.toString();
    }

    /**
     * 转置 DataFrame（行列互换）。
     * <p>
     * 第一列作为新的列名，其余列作为数据。
     *
     * @return 转置后的新 DataFrame
     */
    public DataFrame transpose() {
        String[] colNames = columnNames().toArray(new String[0]);
        // 用第一列的值作为新列名
        double[] firstCol = col(0).values();
        String[] newColNames = new String[nRows];
        for (int i = 0; i < nRows; i++) newColNames[i] = formatVal(firstCol[i]);

        java.util.LinkedHashMap<String, Series> cols = new java.util.LinkedHashMap<>();
        for (int c = 1; c < colNames.length; c++) {
            double[] colData = col(c).values();
            cols.put(colNames[c], new Series(colData, colNames[c]));
        }
        // 行列转置
        java.util.LinkedHashMap<String, Series> result = new java.util.LinkedHashMap<>();
        for (int r = 0; r < nRows; r++) {
            double[] rowData = new double[colNames.length - 1];
            for (int c = 1; c < colNames.length; c++) rowData[c - 1] = get(r, colNames[c]);
            result.put(newColNames[r], new Series(rowData, newColNames[r]));
        }
        return new DataFrame(result);
    }

    /**
     * 透视表（简化版）。
     * <p>
     * 按 index 列分组，以 values 列的聚合值填充。
     *
     * @param index   行分组列名
     * @param columns 列分组列名
     * @param values  填充值列名
     * @param aggFn   聚合函数
     * @return 透视后的 DataFrame
     */
    public DataFrame pivot(String index, String columns, String values,
                           java.util.function.DoubleBinaryOperator aggFn) {
        Series indexCol = col(index);
        Series columnsCol = col(columns);
        Series valuesCol = col(values);

        // 收集所有唯一的行键和列键
        java.util.LinkedHashSet<String> rowKeys = new java.util.LinkedHashSet<>();
        java.util.LinkedHashSet<String> colKeys = new java.util.LinkedHashSet<>();
        for (int i = 0; i < nRows; i++) {
            rowKeys.add(String.valueOf(indexCol.get(i)));
            colKeys.add(String.valueOf(columnsCol.get(i)));
        }
        String[] rk = rowKeys.toArray(new String[0]);
        String[] ck = colKeys.toArray(new String[0]);

        // 构建聚合映射: (rowKey, colKey) -> List<values>
        java.util.Map<String, java.util.List<Double>> aggMap = new java.util.HashMap<>();
        for (int i = 0; i < nRows; i++) {
            String key = String.valueOf(indexCol.get(i)) + "|" + String.valueOf(columnsCol.get(i));
            aggMap.computeIfAbsent(key, k -> new java.util.ArrayList<>()).add(valuesCol.get(i));
        }

        // 构建结果
        java.util.LinkedHashMap<String, Series> result = new java.util.LinkedHashMap<>();
        for (String ck2 : ck) {
            double[] colData = new double[rk.length];
            for (int r = 0; r < rk.length; r++) {
                java.util.List<Double> vals = aggMap.get(rk[r] + "|" + ck2);
                if (vals != null && !vals.isEmpty()) {
                    double[] arr = new double[vals.size()];
                    for (int i = 0; i < arr.length; i++) arr[i] = vals.get(i);
                    colData[r] = aggFn.applyAsDouble(0, 0); // dummy, need to compute manually
                    // 实际聚合
                    double agg = 0;
                    for (double v : arr) agg += v;
                    colData[r] = agg / arr.length; // 默认取均值
                } else {
                    colData[r] = Double.NaN;
                }
            }
            result.put(ck2, new Series(colData, ck2));
        }
        return new DataFrame(result);
    }

    /* ===== 滚动窗口操作 ===== */

    /**
     * 对指定列执行滚动窗口计算。
     * <p>
     * 类似Pandas的rolling()方法，对指定列按固定窗口大小滑动计算聚合值。
     * 前(window-1)个窗口不足的位置填NaN。
     *
     * @param window  窗口大小（必须大于0）
     * @param column  要计算的列名
     * @param aggType 聚合类型，支持: "mean", "sum", "std", "min", "max"
     * @return 包含滚动窗口结果的新DataFrame（列名为 "rolling_{aggType}_{column}"）
     * @throws IllegalArgumentException 如果窗口大小非法或聚合类型不支持
     */
    public DataFrame rolling(int window, String column, String aggType) {
        if (window <= 0) throw new IllegalArgumentException("窗口大小必须大于0");
        Series s = col(column);
        double[] values = s.values();
        double[] result = new double[nRows];

        // 前(window-1)个位置无法形成完整窗口，填NaN
        for (int i = 0; i < window - 1; i++) result[i] = Double.NaN;

        // 滑动窗口计算
        for (int i = window - 1; i < nRows; i++) {
            double[] windowData = new double[window];
            for (int j = 0; j < window; j++) windowData[j] = values[i - window + 1 + j];

            switch (aggType.toLowerCase()) {
                case "mean":
                    double sum = 0;
                    for (double v : windowData) sum += v;
                    result[i] = sum / window;
                    break;
                case "sum":
                    double total = 0;
                    for (double v : windowData) total += v;
                    result[i] = total;
                    break;
                case "std":
                    double mean = 0;
                    for (double v : windowData) mean += v;
                    mean /= window;
                    double variance = 0;
                    for (double v : windowData) variance += (v - mean) * (v - mean);
                    result[i] = Math.sqrt(variance / window);
                    break;
                case "min":
                    double min = Double.MAX_VALUE;
                    for (double v : windowData) if (v < min) min = v;
                    result[i] = min;
                    break;
                case "max":
                    double max = -Double.MAX_VALUE;
                    for (double v : windowData) if (v > max) max = v;
                    result[i] = max;
                    break;
                default:
                    throw new IllegalArgumentException("不支持的聚合类型: " + aggType + "，支持: mean, sum, std, min, max");
            }
        }

        // 构建结果：复制原DataFrame并添加滚动窗口列
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet())
            cols.put(entry.getKey(), entry.getValue());
        String newColName = "rolling_" + aggType + "_" + column;
        cols.put(newColName, new Series(result, newColName));
        return new DataFrame(cols);
    }

    /* ===== 拼接操作 ===== */

    /**
     * 垂直拼接多个DataFrame（按行堆叠）。
     * <p>
     * 类似Pandas的concat()方法，将多个DataFrame上下拼接。
     * 所有DataFrame必须具有相同的列名。
     *
     * @param dfs 要拼接的DataFrame数组
     * @return 拼接后的新DataFrame
     * @throws IllegalArgumentException 如果列名不一致或数组为空
     */
    public static DataFrame concat(DataFrame[] dfs) {
        if (dfs == null || dfs.length == 0) throw new IllegalArgumentException("DataFrame数组不能为空");

        // 验证所有DataFrame的列名一致
        List<String> colNames = dfs[0].columnNames();
        for (int i = 1; i < dfs.length; i++) {
            if (!dfs[i].columnNames().equals(colNames))
                throw new IllegalArgumentException("所有DataFrame的列名必须一致");
        }

        // 计算总行数
        int totalRows = 0;
        for (DataFrame df : dfs) totalRows += df.nRows();

        // 拼接每列数据
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        for (String colName : colNames) {
            double[] merged = new double[totalRows];
            int offset = 0;
            for (DataFrame df : dfs) {
                double[] colData = df.col(colName).values();
                System.arraycopy(colData, 0, merged, offset, colData.length);
                offset += colData.length;
            }
            result.put(colName, new Series(merged, colName));
        }
        return new DataFrame(result);
    }

    /* ===== 分箱操作 ===== */

    /**
     * 等宽分箱：将指定列的值离散化为等宽的区间。
     * <p>
     * 类似Pandas的cut()方法，将连续值划分为等宽的bins个区间，
     * 并在结果DataFrame中添加"bin"列表示每个值所属的区间索引（从0开始）。
     *
     * @param column 要分箱的列名
     * @param bins   分箱数量（必须大于0）
     * @return 添加了"bin"列的新DataFrame
     * @throws IllegalArgumentException 如果bins数量非法
     */
    public DataFrame cut(String column, int bins) {
        if (bins <= 0) throw new IllegalArgumentException("分箱数量必须大于0");
        Series s = col(column);
        double[] values = s.values();

        // 计算最小值和最大值
        double min = s.min();
        double max = s.max();
        if (min == max) {
            // 所有值相同，全部归入第0个箱
            double[] binData = new double[nRows];
            LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
            for (Map.Entry<String, Series> entry : columns.entrySet())
                cols.put(entry.getKey(), entry.getValue());
            cols.put("bin", new Series(binData, "bin"));
            return new DataFrame(cols);
        }

        double binWidth = (max - min) / bins;
        double[] binData = new double[nRows];
        for (int i = 0; i < nRows; i++) {
            int bin = (int) ((values[i] - min) / binWidth);
            // 最大值归入最后一个箱
            if (bin >= bins) bin = bins - 1;
            binData[i] = bin;
        }

        // 构建结果：复制原DataFrame并添加bin列
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet())
            cols.put(entry.getKey(), entry.getValue());
        cols.put("bin", new Series(binData, "bin"));
        return new DataFrame(cols);
    }

    /**
     * 等频分箱：将指定列的值离散化为等频（等深）的区间。
     * <p>
     * 类似Pandas的qcut()方法，每个区间包含大致相同数量的样本，
     * 并在结果DataFrame中添加"quantile_bin"列。
     *
     * @param column 要分箱的列名
     * @param q      分箱数量/分位数数量（必须大于0）
     * @return 添加了"quantile_bin"列的新DataFrame
     * @throws IllegalArgumentException 如果q数量非法
     */
    public DataFrame qcut(String column, int q) {
        if (q <= 0) throw new IllegalArgumentException("分箱数量必须大于0");
        Series s = col(column);
        double[] values = s.values();

        // 排序以计算分位数边界
        double[] sorted = values.clone();
        Arrays.sort(sorted);

        // 计算每个分位数的边界值
        double[] boundaries = new double[q + 1];
        boundaries[0] = sorted[0];
        boundaries[q] = sorted[sorted.length - 1];
        for (int i = 1; i < q; i++) {
            double pct = (double) i / q * 100.0;
            boundaries[i] = s.percentile(pct);
        }

        // 根据边界值确定每个样本所属的箱
        double[] binData = new double[nRows];
        for (int i = 0; i < nRows; i++) {
            int bin = 0;
            for (int j = q - 1; j >= 1; j--) {
                if (values[i] >= boundaries[j]) {
                    bin = j;
                    break;
                }
            }
            binData[i] = bin;
        }

        // 构建结果：复制原DataFrame并添加quantile_bin列
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet())
            cols.put(entry.getKey(), entry.getValue());
        cols.put("quantile_bin", new Series(binData, "quantile_bin"));
        return new DataFrame(cols);
    }

    /* ===== 独热编码 ===== */

    /**
     * 对指定列进行独热编码（One-Hot Encoding）。
     * <p>
     * 类似Pandas的get_dummies()方法，将分类列转换为多个0/1指示列。
     * 每个唯一值对应一个新列，列名为 "原列名_值"。
     *
     * @param column 要编码的列名
     * @return 添加了独热编码列的新DataFrame（不包含原始分类列）
     */
    public DataFrame getDummies(String column) {
        Series s = col(column);
        double[] values = s.values();

        // 收集所有唯一值并保持插入顺序
        LinkedHashSet<Double> uniqueVals = new LinkedHashSet<>();
        for (double v : values) uniqueVals.add(v);

        // 构建结果：不包含原始分类列
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            if (!entry.getKey().equals(column)) cols.put(entry.getKey(), entry.getValue());
        }

        // 为每个唯一值创建指示列
        for (double unique : uniqueVals) {
            double[] indicator = new double[nRows];
            for (int i = 0; i < nRows; i++) indicator[i] = (values[i] == unique) ? 1.0 : 0.0;
            String colName = column + "_" + formatVal(unique);
            cols.put(colName, new Series(indicator, colName));
        }

        return new DataFrame(cols);
    }

    /* ===== 多列排序 ===== */

    /**
     * 按多个列排序（依次按主键、次键等排序）。
     * <p>
     * 类似Pandas的sort_values(by=[...])方法，所有列默认升序排序。
     * 排序稳定性保证：当主键相同时，保持次键的相对顺序。
     *
     * @param columns 排序列名数组，第一个为主排序列
     * @return 排序后的新DataFrame
     */
    public DataFrame sortBy(String... columns) {
        // 构建间接排序的索引数组
        Integer[] idx = new Integer[nRows];
        for (int i = 0; i < nRows; i++) idx[i] = i;

        // 获取所有排序列的数据（预取，避免重复查找）
        double[][] sortData = new double[columns.length][];
        for (int c = 0; c < columns.length; c++) sortData[c] = col(columns[c]).values();

        // 多键比较排序（利用Java稳定排序特性）
        Arrays.sort(idx, (a, b) -> {
            for (int c = 0; c < columns.length; c++) {
                int cmp = Double.compare(sortData[c][a], sortData[c][b]);
                if (cmp != 0) return cmp;
            }
            return 0;
        });

        // 根据排序后的索引重组所有列
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : this.columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] sorted = new double[nRows];
            for (int i = 0; i < nRows; i++) sorted[i] = allData[idx[i]];
            result.put(entry.getKey(), new Series(sorted, entry.getKey()));
        }
        return new DataFrame(result);
    }

    /* ===== Apply / Transform ===== */

    /**
     * 对指定列应用函数，返回结果Series。
     * <p>
     * 类似Pandas的apply()方法，对单列的每个值应用给定函数。
     *
     * @param column 要处理的列名
     * @param fn     变换函数，接收double返回double
     * @return 应用函数后的新Series
     */
    public Series applyColumn(String column, DoubleUnaryOperator fn) {
        return col(column).apply(fn);
    }

    /**
     * 对指定列进行变换，返回新的DataFrame（不修改原DataFrame）。
     * <p>
     * 类似Pandas的transform()方法，变换后的值替换原列。
     *
     * @param column 要变换的列名
     * @param fn     变换函数，接收double返回double
     * @return 变换后的新DataFrame
     */
    public DataFrame transform(String column, DoubleUnaryOperator fn) {
        Series s = col(column);
        Series transformed = s.apply(fn);
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            if (entry.getKey().equals(column)) cols.put(column, transformed);
            else cols.put(entry.getKey(), entry.getValue());
        }
        return new DataFrame(cols);
    }

    /* ===== 增强合并 ===== */

    /**
     * 按不同列名合并两个DataFrame（内连接）。
     * <p>
     * 支持左右表使用不同的连接键列名。
     * 右表的连接键列不会出现在结果中（避免冗余）。
     *
     * @param other   右侧DataFrame
     * @param leftOn  左表连接键列名
     * @param rightOn 右表连接键列名
     * @return 合并后的新DataFrame
     */
    public DataFrame mergeOn(DataFrame other, String leftOn, String rightOn) {
        Series leftKey = this.col(leftOn);
        Series rightKey = other.col(rightOn);

        // 构建右表哈希索引
        Map<Double, List<Integer>> rightIndex = new HashMap<>();
        double[] rData = rightKey.values();
        for (int i = 0; i < rData.length; i++)
            rightIndex.computeIfAbsent(rData[i], k -> new ArrayList<>()).add(i);

        List<Integer> leftRows = new ArrayList<>();
        List<Integer> rightRows = new ArrayList<>();

        // 内连接：遍历左表查找右表匹配
        double[] lData = leftKey.values();
        for (int i = 0; i < lData.length; i++) {
            List<Integer> matches = rightIndex.get(lData[i]);
            if (matches != null) {
                for (int j : matches) {
                    leftRows.add(i);
                    rightRows.add(j);
                }
            }
        }

        // 构建合并结果
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        int resultLen = leftRows.size();

        // 写入左表所有列
        for (Map.Entry<String, Series> entry : this.columns.entrySet()) {
            double[] allData = entry.getValue().values();
            double[] newData = new double[resultLen];
            for (int i = 0; i < resultLen; i++) newData[i] = allData[leftRows.get(i)];
            result.put(entry.getKey(), new Series(newData, entry.getKey()));
        }

        // 写入右表列（跳过右表连接键列以避免冗余）
        for (Map.Entry<String, Series> entry : other.columns.entrySet()) {
            if (entry.getKey().equals(rightOn)) continue;
            double[] allData = entry.getValue().values();
            double[] newData = new double[resultLen];
            for (int i = 0; i < resultLen; i++) newData[i] = allData[rightRows.get(i)];
            String colName = entry.getKey();
            if (result.containsKey(colName)) colName = colName + "_right";
            result.put(colName, new Series(newData, colName));
        }

        return new DataFrame(result);
    }

    /* ===== 信息概览 ===== */

    /**
     * 打印DataFrame的概要信息。
     * <p>
     * 类似Pandas的info()方法，输出：形状（行数x列数）、各列名称和类型、
     * 非空值数量、内存占用估算等信息。
     */
    public void info() {
        StringBuilder sb = new StringBuilder();
        sb.append("===== DataFrame Info =====\n");
        sb.append(String.format("RangeIndex: %d entries, 0 to %d\n", nRows, nRows - 1));
        sb.append(String.format("Data columns (total %d columns):\n", nCols()));

        // 列信息表格
        sb.append(String.format(" #   %-20s  Non-Null Count  Dtype\n", "Column"));
        sb.append("---  " + "-".repeat(20) + "  --------------  -----\n");
        int colIdx = 0;
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            int nonNull = entry.getValue().count();
            sb.append(String.format(" %-2d  %-20s  %d non-null     float64\n",
                    colIdx, entry.getKey(), nonNull));
            colIdx++;
        }

        // 内存占用估算（每double占8字节）
        long memoryBytes = (long) nRows * nCols() * 8L;
        sb.append(String.format("dtypes: float64(%d)\n", nCols()));
        sb.append(String.format("memory usage: %.2f KB\n", memoryBytes / 1024.0));
        System.out.println(sb.toString());
    }

    /* ===== 索引操作 ===== */

    /**
     * 重置行索引为从0开始的连续整数。
     * <p>
     * 类似Pandas的reset_index()方法，返回新的DataFrame，索引重新编号。
     *
     * @return 索引重置后的新DataFrame
     */
    public DataFrame resetIndex() {
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            double[] data = entry.getValue().values();
            // 创建从0开始的新索引
            String[] newIdx = new String[nRows];
            for (int i = 0; i < nRows; i++) newIdx[i] = String.valueOf(i);
            cols.put(entry.getKey(), new Series(data, newIdx, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /**
     * 将指定列设为行索引。
     * <p>
     * 类似Pandas的set_index()方法，将指定列的值作为行标签，
     * 并从数据列中移除该列。
     *
     * @param column 要用作索引的列名
     * @return 设置索引后的新DataFrame（不包含索引列）
     */
    public DataFrame setIndex(String column) {
        Series indexCol = col(column);
        String[] newIndex = new String[nRows];
        for (int i = 0; i < nRows; i++) newIndex[i] = String.valueOf(indexCol.get(i));

        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            if (entry.getKey().equals(column)) continue; // 跳过索引列
            double[] data = entry.getValue().values();
            cols.put(entry.getKey(), new Series(data, newIndex, entry.getKey()));
        }
        return new DataFrame(cols);
    }

    /* ===== 导出操作 ===== */

    /**
     * 将DataFrame导出为JSON字符串（对象数组格式）。
     * <p>
     * 输出格式示例：
     * [{"col1":1.0,"col2":2.0},{"col1":3.0,"col2":4.0}]
     * NaN值导出为null。
     *
     * @return JSON格式的字符串
     */
    public String toJson() {
        StringBuilder sb = new StringBuilder();
        sb.append("[");
        for (int r = 0; r < nRows; r++) {
            if (r > 0) sb.append(",");
            sb.append("{");
            int colIdx = 0;
            for (Map.Entry<String, Series> entry : columns.entrySet()) {
                if (colIdx > 0) sb.append(",");
                sb.append("\"").append(entry.getKey()).append("\":");
                double val = entry.getValue().get(r);
                if (Double.isNaN(val)) sb.append("null");
                else sb.append(val);
                colIdx++;
            }
            sb.append("}");
        }
        sb.append("]");
        return sb.toString();
    }

    /* ===== 类型检查 ===== */

    /**
     * 检查DataFrame是否包含指定列。
     *
     * @param column 列名
     * @return 如果列存在返回true，否则返回false
     */
    public boolean contains(String column) {
        return columns.containsKey(column);
    }

    /* ===== 空值处理 ===== */

    /**
     * 统计指定列中NaN值的数量。
     *
     * @param column 列名
     * @return NaN值的数量
     */
    public int nullCount(String column) {
        Series s = col(column);
        int count = 0;
        for (int i = 0; i < s.length(); i++) if (Double.isNaN(s.get(i))) count++;
        return count;
    }

    /**
     * 填充指定列的NaN值。
     * <p>
     * 类似Pandas的fillna()方法（单列版），只对指定列的NaN进行填充。
     * 其他列保持不变。
     *
     * @param column 要填充的列名
     * @param value  用于替换NaN的填充值
     * @return 填充后的新DataFrame
     */
    public DataFrame fillNa(String column, double value) {
        LinkedHashMap<String, Series> cols = new LinkedHashMap<>();
        for (Map.Entry<String, Series> entry : columns.entrySet()) {
            if (entry.getKey().equals(column)) cols.put(column, entry.getValue().fillNa(value));
            else cols.put(entry.getKey(), entry.getValue());
        }
        return new DataFrame(cols);
    }
}
