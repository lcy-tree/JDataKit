/**
 * 文件名：GroupBy.java
 * 项目名：JDataKit
 * 描述：分组聚合（GroupBy）实现，类似Python Pandas的GroupBy，支持按指定列分组后
 *       对各组执行聚合计算（求和、均值、计数、最值、标准差等）。
 * @author JDataKit
 */
package com.jdatakit.dataframe;

import java.util.*;
import java.util.function.DoubleBinaryOperator;

/**
 * 分组聚合操作类，用于对DataFrame按指定列进行分组并执行聚合计算。
 * <p>
 * 类似Python Pandas中的DataFrame.groupby()，使用流程如下：
 * <pre>
 *   DataFrame df = ...;
 *   // 按单列分组求和
 *   DataFrame result = df.groupby("category").sum();
 *   // 按多列分组求均值
 *   DataFrame result = df.groupby("year", "month").mean();
 *   // 自定义聚合函数
 *   DataFrame result = df.groupby("category").agg("value", data -> { ... });
 * </pre>
 * <p>
 * 分组使用HashMap实现，将分组列的值拼接为复合键（以"|"分隔），
 * 每个键映射到该组的行索引列表。
 */
public class GroupBy {
    /** 源数据框 */
    private final DataFrame df;
    /** 分组列名数组 */
    private final String[] groupColumns;
    /** 分组映射表：复合键 -> 行索引列表 */
    private final Map<String, List<Integer>> groups;

    /**
     * 构造GroupBy对象，立即执行分组操作。
     * <p>
     * 遍历DataFrame的每一行，将分组列的值拼接为复合键（以"|"分隔），
     * 构建键到行索引列表的映射。
     *
     * @param df           源数据框
     * @param groupColumns 用于分组的列名数组
     */
    public GroupBy(DataFrame df, String[] groupColumns) {
        this.df = df;
        this.groupColumns = groupColumns;
        this.groups = new LinkedHashMap<>();

        // 构建分组索引：将每行的分组列值拼接为复合键
        for (int i = 0; i < df.nRows(); i++) {
            StringBuilder key = new StringBuilder();
            for (int c = 0; c < groupColumns.length; c++) {
                if (c > 0) key.append("|");
                key.append(df.get(i, groupColumns[c]));
            }
            groups.computeIfAbsent(key.toString(), k -> new ArrayList<>()).add(i);
        }
    }

    /**
     * 获取分组映射表。
     *
     * @return 分组键到行索引列表的映射
     */
    public Map<String, List<Integer>> getGroups() { return groups; }

    /**
     * 对指定列应用自定义聚合函数。
     * <p>
     * 结果DataFrame包含分组键列和聚合结果列（列名为 "原列名_聚合名"）。
     *
     * @param column 要聚合的列名
     * @param fn     自定义聚合函数
     * @return 聚合结果DataFrame
     */
    public DataFrame agg(String column, AggregationFunction fn) {
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();

        // 构建分组键列（取复合键的第一部分作为键值）
        String[] keys = groups.keySet().toArray(new String[0]);
        double[] keyValues = new double[keys.length];
        for (int i = 0; i < keys.length; i++) {
            try { keyValues[i] = Double.parseDouble(keys[i].split("\\|")[0]); }
            catch (NumberFormatException e) { keyValues[i] = Double.NaN; }
        }
        for (String gc : groupColumns)
            result.put(gc, new Series(keyValues, gc));

        // 对每个分组执行聚合操作
        double[] aggValues = new double[keys.length];
        Series s = df.col(column);
        for (int g = 0; g < keys.length; g++) {
            List<Integer> rows = groups.get(keys[g]);
            double[] groupData = new double[rows.size()];
            for (int i = 0; i < rows.size(); i++) groupData[i] = s.get(rows.get(i));
            aggValues[g] = fn.apply(groupData);
        }
        result.put(column + "_" + fn.name(), new Series(aggValues, column + "_" + fn.name()));

        return new DataFrame(result);
    }

    /**
     * 对所有数值列执行求和聚合。
     * <p>
     * 结果列名格式为 "原列名_sum"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame sum() {
        return multiAgg("sum", data -> {
            double s = 0; for (double v : data) s += v; return s;
        });
    }

    /**
     * 对所有数值列执行求均值聚合。
     * <p>
     * 结果列名格式为 "原列名_mean"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame mean() {
        return multiAgg("mean", data -> {
            double s = 0; for (double v : data) s += v; return s / data.length;
        });
    }

    /**
     * 对所有数值列执行计数聚合。
     * <p>
     * 结果列名格式为 "原列名_count"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame count() {
        return multiAgg("count", data -> data.length);
    }

    /**
     * 对所有数值列执行求最小值聚合。
     * <p>
     * 结果列名格式为 "原列名_min"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame min() {
        return multiAgg("min", data -> {
            double m = Double.MAX_VALUE; for (double v : data) if (v < m) m = v; return m;
        });
    }

    /**
     * 对所有数值列执行求最大值聚合。
     * <p>
     * 结果列名格式为 "原列名_max"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame max() {
        return multiAgg("max", data -> {
            double m = -Double.MAX_VALUE; for (double v : data) if (v > m) m = v; return m;
        });
    }

    /**
     * 对所有数值列执行求标准差聚合。
     * <p>
     * 结果列名格式为 "原列名_std"。
     *
     * @return 聚合结果DataFrame
     */
    public DataFrame std() {
        return multiAgg("std", data -> {
            double s = 0; for (double v : data) s += v;
            double mean = s / data.length;
            double var = 0; for (double v : data) var += (v - mean) * (v - mean);
            return Math.sqrt(var / data.length);
        });
    }

    /**
     * 对所有数值列执行多列聚合的通用方法（内部工具方法）。
     * <p>
     * 遍历DataFrame中所有非分组列，对每个列的每组数据执行给定的聚合函数。
     *
     * @param aggName 聚合名称（如"sum"、"mean"等），用于结果列名后缀
     * @param fn      聚合函数
     * @return 聚合结果DataFrame
     */
    private DataFrame multiAgg(String aggName, AggregationFunction fn) {
        LinkedHashMap<String, Series> result = new LinkedHashMap<>();
        String[] keys = groups.keySet().toArray(new String[0]);

        // 写入分组键列
        for (String gc : groupColumns) {
            double[] keyValues = new double[keys.length];
            for (int i = 0; i < keys.length; i++) {
                String[] parts = keys[i].split("\\|");
                int colIdx = Arrays.asList(groupColumns).indexOf(gc);
                try { keyValues[i] = Double.parseDouble(parts[colIdx]); }
                catch (Exception e) { keyValues[i] = Double.NaN; }
            }
            result.put(gc, new Series(keyValues, gc));
        }

        // 对每个非分组列执行聚合操作
        for (String colName : df.columnNames()) {
            // 跳过分组列
            boolean isGroupCol = false;
            for (String gc : groupColumns) if (gc.equals(colName)) { isGroupCol = true; break; }
            if (isGroupCol) continue;

            Series s = df.col(colName);
            double[] aggValues = new double[keys.length];
            for (int g = 0; g < keys.length; g++) {
                List<Integer> rows = groups.get(keys[g]);
                double[] groupData = new double[rows.size()];
                for (int i = 0; i < rows.size(); i++) groupData[i] = s.get(rows.get(i));
                aggValues[g] = fn.apply(groupData);
            }
            result.put(colName + "_" + aggName, new Series(aggValues, colName + "_" + aggName));
        }

        return new DataFrame(result);
    }

    /**
     * 聚合函数接口。
     * <p>
     * 用户可以实现此接口来定义自定义聚合逻辑。
     * 接收一组double数据，返回一个聚合后的double值。
     */
    public interface AggregationFunction {
        /**
         * 对一组数据执行聚合计算。
         *
         * @param data 该组的double数据数组
         * @return 聚合结果值
         */
        double apply(double[] data);

        /**
         * 获取聚合函数的名称，用于结果列名后缀。
         * <p>
         * 默认返回"custom"。
         *
         * @return 聚合函数名称
         */
        default String name() { return "custom"; }
    }
}
