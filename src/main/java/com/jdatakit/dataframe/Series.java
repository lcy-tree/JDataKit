/**
 * 文件名：Series.java
 * 项目名：JDataKit
 * 描述：一维带标签序列（Series）实现，类似Python Pandas的Series，提供带索引标签的
 *       一维数据存储，支持算术运算、统计聚合、排序、缺失值处理等操作。
 * @author JDataKit
 */
package com.jdatakit.dataframe;

import com.jdatakit.ndarray.NDArray;
import java.util.Arrays;
import java.util.function.DoubleUnaryOperator;

/**
 * 一维带标签数据序列（Series），类似Python Pandas中的Series。
 * <p>
 * Series是DataFrame的基本组成单元，内部以double数组存储数据，
 * 以String数组存储索引标签。支持以下操作：
 * <ul>
 *   <li>按位置或标签访问元素（get/set）</li>
 *   <li>两个Series之间的逐元素算术运算（add、sub、mul、div）</li>
 *   <li>标量运算（add、sub、mul、div、pow）</li>
 *   <li>统计聚合（sum、mean、min、max、std、var、median、percentile等）</li>
 *   <li>排序（sortValues）</li>
 *   <li>缺失值处理（fillNa、dropNa）</li>
 *   <li>条件过滤（where）</li>
 *   <li>函数映射（apply）</li>
 *   <li>转换为NDArray（toNDArray）</li>
 * </ul>
 */
public class Series {
    /** 数据数组，存储double类型的值 */
    private double[] data;
    /** 索引标签数组，与data一一对应 */
    private String[] index;
    /** 序列名称 */
    private String name;
    /** 序列长度（元素个数） */
    private int length;

    /**
     * 使用数据数组和名称构造Series，自动生成从"0"开始的整数索引。
     *
     * @param data 数据数组（内部会进行克隆，不会修改原数组）
     * @param name 序列名称
     */
    public Series(double[] data, String name) {
        this.data = data.clone();
        this.name = name;
        this.length = data.length;
        // 自动生成从"0"开始的默认索引
        this.index = new String[length];
        for (int i = 0; i < length; i++) index[i] = String.valueOf(i);
    }

    /**
     * 使用数据数组、索引标签和名称构造Series。
     *
     * @param data  数据数组（内部会进行克隆）
     * @param index 索引标签数组，若为null则自动生成默认索引
     * @param name  序列名称
     */
    public Series(double[] data, String[] index, String name) {
        this.data = data.clone();
        this.name = name;
        this.length = data.length;
        this.index = (index != null) ? index.clone() : defaultIndex(length);
    }

    /**
     * 生成默认的整数索引数组。
     *
     * @param n 序列长度
     * @return 从"0"到"n-1"的字符串索引数组
     */
    private static String[] defaultIndex(int n) {
        String[] idx = new String[n];
        for (int i = 0; i < n; i++) idx[i] = String.valueOf(i);
        return idx;
    }

    /* ===== 访问器 ===== */

    /**
     * 获取数据数组的副本。
     *
     * @return 包含所有数据的double数组副本
     */
    public double[] values() { return data.clone(); }

    /**
     * 获取序列名称。
     *
     * @return 序列名称
     */
    public String name() { return name; }

    /**
     * 获取序列长度。
     *
     * @return 元素个数
     */
    public int length() { return length; }

    /**
     * 获取索引标签数组的副本。
     *
     * @return 包含所有索引标签的字符串数组副本
     */
    public String[] index() { return index.clone(); }

    /**
     * 按位置索引获取元素值。
     *
     * @param i 位置索引（从0开始）
     * @return 对应位置的double值
     */
    public double get(int i) { return data[i]; }

    /**
     * 按标签获取元素值。
     * <p>
     * 线性遍历索引数组查找匹配标签，时间复杂度O(n)。
     *
     * @param label 索引标签
     * @return 对应标签的double值
     * @throws IllegalArgumentException 如果标签不存在
     */
    public double get(String label) {
        for (int i = 0; i < length; i++) {
            if (index[i].equals(label)) return data[i];
        }
        throw new IllegalArgumentException("Label not found: " + label);
    }

    /**
     * 按位置索引设置元素值。
     *
     * @param i     位置索引（从0开始）
     * @param value 要设置的值
     */
    public void set(int i, double value) { data[i] = value; }

    /* ===== 算术运算（Series与Series） ===== */

    /**
     * 两个Series逐元素相加。
     *
     * @param other 另一个Series，长度必须与当前Series相同
     * @return 相加结果的新Series
     * @throws IllegalArgumentException 如果两个Series长度不匹配
     */
    public Series add(Series other) {
        checkLength(other);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = data[i] + other.data[i];
        return new Series(result, index, name + " + " + other.name);
    }

    /**
     * 两个Series逐元素相减。
     *
     * @param other 另一个Series，长度必须与当前Series相同
     * @return 相减结果的新Series
     * @throws IllegalArgumentException 如果两个Series长度不匹配
     */
    public Series sub(Series other) {
        checkLength(other);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = data[i] - other.data[i];
        return new Series(result, index, name + " - " + other.name);
    }

    /**
     * 两个Series逐元素相乘。
     *
     * @param other 另一个Series，长度必须与当前Series相同
     * @return 相乘结果的新Series
     * @throws IllegalArgumentException 如果两个Series长度不匹配
     */
    public Series mul(Series other) {
        checkLength(other);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = data[i] * other.data[i];
        return new Series(result, index, name + " * " + other.name);
    }

    /**
     * 两个Series逐元素除法。
     * <p>
     * 当除数为0时，结果为Double.NaN。
     *
     * @param other 另一个Series，长度必须与当前Series相同
     * @return 相除结果的新Series
     * @throws IllegalArgumentException 如果两个Series长度不匹配
     */
    public Series div(Series other) {
        checkLength(other);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = other.data[i] != 0 ? data[i] / other.data[i] : Double.NaN;
        return new Series(result, index, name + " / " + other.name);
    }

    /* ===== 算术运算（Series与标量） ===== */

    /**
     * 每个元素加上标量值。
     *
     * @param s 标量值
     * @return 运算结果的新Series
     */
    public Series add(double s) { return scalarOp(s, (a, b) -> a + b); }

    /**
     * 每个元素减去标量值。
     *
     * @param s 标量值
     * @return 运算结果的新Series
     */
    public Series sub(double s) { return scalarOp(s, (a, b) -> a - b); }

    /**
     * 每个元素乘以标量值。
     *
     * @param s 标量值
     * @return 运算结果的新Series
     */
    public Series mul(double s) { return scalarOp(s, (a, b) -> a * b); }

    /**
     * 每个元素除以标量值，除以0时结果为NaN。
     *
     * @param s 标量值
     * @return 运算结果的新Series
     */
    public Series div(double s) { return scalarOp(s, (a, b) -> b != 0 ? a / b : Double.NaN); }

    /**
     * 每个元素的幂运算。
     *
     * @param s 指数值
     * @return 运算结果的新Series
     */
    public Series pow(double s) { return scalarOp(s, Math::pow); }

    /** 标量二元运算函数接口 */
    private interface DoubleBiOp { double apply(double a, double b); }

    /**
     * 执行标量运算的通用方法（内部工具方法）。
     *
     * @param s  标量值
     * @param op 二元运算函数
     * @return 运算结果的新Series
     */
    private Series scalarOp(double s, DoubleBiOp op) {
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = op.apply(data[i], s);
        return new Series(result, index, name);
    }

    /* ===== 聚合统计 ===== */

    /**
     * 计算所有元素的总和。
     *
     * @return 元素总和
     */
    public double sum()   { double s = 0; for (double v : data) s += v; return s; }

    /**
     * 计算所有元素的算术平均值。
     *
     * @return 平均值
     */
    public double mean()  { return sum() / length; }

    /**
     * 获取最小值。
     *
     * @return 最小元素值
     */
    public double min()   { double m = Double.MAX_VALUE; for (double v : data) if (v < m) m = v; return m; }

    /**
     * 获取最大值。
     *
     * @return 最大元素值
     */
    public double max()   { double m = -Double.MAX_VALUE; for (double v : data) if (v > m) m = v; return m; }

    /**
     * 计算总体标准差。
     * <p>
     * 使用公式：std = sqrt(Σ(x - mean)² / n)
     *
     * @return 总体标准差
     */
    public double std()   { double m = mean(); double s = 0; for (double v : data) s += (v - m) * (v - m); return Math.sqrt(s / length); }

    /**
     * 计算总体方差。
     * <p>
     * 使用公式：var = Σ(x - mean)² / n
     *
     * @return 总体方差
     */
    public double var()   { double m = mean(); double s = 0; for (double v : data) s += (v - m) * (v - m); return s / length; }

    /**
     * 计算中位数。
     * <p>
     * 对数据排序后，偶数个元素取中间两个的平均值，奇数个取中间值。
     *
     * @return 中位数
     */
    public double median() {
        double[] sorted = data.clone();
        Arrays.sort(sorted);
        // 偶数长度：取中间两个值的平均；奇数长度：取中间值
        if (sorted.length % 2 == 0) return (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2.0;
        return sorted[sorted.length / 2];
    }

    /**
     * 计算指定百分位数。
     * <p>
     * 使用线性插值法：先计算目标位置的浮点索引，然后在相邻两个数据点之间进行线性插值。
     *
     * @param q 百分位数（0-100之间）
     * @return 对应的百分位数值
     */
    public double percentile(double q) {
        double[] sorted = data.clone();
        Arrays.sort(sorted);
        // 计算目标位置的浮点索引
        double idx_f = q / 100.0 * (sorted.length - 1);
        int lo = (int)Math.floor(idx_f);
        int hi = (int)Math.ceil(idx_f);
        if (lo < 0) lo = 0;
        if (hi >= sorted.length) hi = sorted.length - 1;
        // 线性插值
        double frac = idx_f - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }

    /**
     * 计算所有元素的乘积。
     *
     * @return 元素乘积
     */
    public double prod()  { double p = 1; for (double v : data) p *= v; return p; }

    /**
     * 统计非NaN元素的个数。
     *
     * @return 非NaN元素个数
     */
    public int count()    { int c = 0; for (double v : data) if (!Double.isNaN(v)) c++; return c; }

    /**
     * 获取最小值所在的位置索引。
     *
     * @return 最小值的索引位置
     */
    public int argmin()   { int idx = 0; for (int i = 1; i < length; i++) if (data[i] < data[idx]) idx = i; return idx; }

    /**
     * 获取最大值所在的位置索引。
     *
     * @return 最大值的索引位置
     */
    public int argmax()   { int idx = 0; for (int i = 1; i < length; i++) if (data[i] > data[idx]) idx = i; return idx; }

    /* ===== 变换操作 ===== */

    /**
     * 对每个元素应用函数变换。
     *
     * @param fn 变换函数，接收double值，返回double值
     * @return 变换后的新Series
     */
    public Series apply(DoubleUnaryOperator fn) {
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = fn.applyAsDouble(data[i]);
        return new Series(result, index, name);
    }

    /**
     * 按值升序排序。
     *
     * @return 排序后的新Series
     */
    public Series sortValues() { return sortValues(true); }

    /**
     * 按值排序。
     * <p>
     * 使用插入排序算法，通过索引重排实现间接排序，保持索引标签与数据的对应关系。
     *
     * @param ascending 为true时升序，为false时降序
     * @return 排序后的新Series
     */
    public Series sortValues(boolean ascending) {
        int[] idx = new int[length];
        for (int i = 0; i < length; i++) idx[i] = i;
        // 使用插入排序对索引数组进行排序（间接排序）
        for (int i = 1; i < length; i++) {
            int key = idx[i];
            int j = i - 1;
            while (j >= 0 && (ascending ? data[idx[j]] > data[key] : data[idx[j]] < data[key])) {
                idx[j + 1] = idx[j];
                j--;
            }
            idx[j + 1] = key;
        }
        // 根据排序后的索引重组数据和标签
        double[] sorted = new double[length];
        String[] newIdx = new String[length];
        for (int i = 0; i < length; i++) {
            sorted[i] = data[idx[i]];
            newIdx[i] = index[idx[i]];
        }
        return new Series(sorted, newIdx, name);
    }

    /* ===== 缺失值处理 ===== */

    /**
     * 将所有NaN缺失值替换为指定值。
     *
     * @param value 用于替换NaN的填充值
     * @return 填充后的新Series
     */
    public Series fillNa(double value) {
        double[] result = data.clone();
        for (int i = 0; i < length; i++) if (Double.isNaN(result[i])) result[i] = value;
        return new Series(result, index, name);
    }

    /**
     * 删除所有NaN缺失值元素。
     * <p>
     * 返回一个只包含非NaN元素的新Series，同时保留对应的索引标签。
     *
     * @return 删除NaN后的新Series
     */
    public Series dropNa() {
        int count = 0;
        for (double v : data) if (!Double.isNaN(v)) count++;
        double[] result = new double[count];
        String[] newIdx = new String[count];
        int j = 0;
        for (int i = 0; i < length; i++) {
            if (!Double.isNaN(data[i])) {
                result[j] = data[i];
                newIdx[j] = index[i];
                j++;
            }
        }
        return new Series(result, newIdx, name);
    }

    /* ===== 条件过滤 ===== */

    /**
     * 按阈值条件过滤元素。
     *
     * @param threshold 阈值
     * @param greater   为true时保留大于阈值的元素，为false时保留小于阈值的元素
     * @return 过滤后的新Series
     */
    public Series where(double threshold, boolean greater) {
        int count = 0;
        for (double v : data) {
            if (greater ? v > threshold : v < threshold) count++;
        }
        double[] result = new double[count];
        String[] newIdx = new String[count];
        int j = 0;
        for (int i = 0; i < length; i++) {
            if (greater ? data[i] > threshold : data[i] < threshold) {
                result[j] = data[i];
                newIdx[j] = index[i];
                j++;
            }
        }
        return new Series(result, newIdx, name);
    }

    /* ===== 类型转换 ===== */

    /**
     * 将Series转换为一维NDArray。
     *
     * @return 包含相同数据的NDArray对象
     */
    public NDArray toNDArray() {
        return NDArray.array(data);
    }

    /* ===== 显示 ===== */

    /**
     * 在控制台显示Series内容。
     */
    public void show() {
        System.out.println(formatTable());
    }

    /**
     * 将Series格式化为文本表格字符串。
     * <p>
     * 包含索引列、数据列、数据类型和长度信息。
     *
     * @return 格式化后的表格字符串
     */
    public String formatTable() {
        StringBuilder sb = new StringBuilder();
        // 计算索引列的最大宽度
        int maxIdxLen = 0;
        for (String idx : index) maxIdxLen = Math.max(maxIdxLen, idx.length());
        maxIdxLen = Math.max(maxIdxLen, 6); // "index"标题的最小宽度

        // 输出表头
        sb.append(String.format("%" + maxIdxLen + "s  %s%n", "index", name));
        sb.append("-".repeat(maxIdxLen + 2 + Math.max(name.length(), 12)));
        sb.append("\n");
        // 输出数据行
        for (int i = 0; i < length; i++) {
            sb.append(String.format("%" + maxIdxLen + "s  %s%n", index[i], formatVal(data[i])));
        }
        sb.append(String.format("dtype: float64, length: %d", length));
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
     * 返回Series的简要字符串描述。
     *
     * @return 包含名称和长度信息的字符串
     */
    @Override
    public String toString() {
        return "Series(name=" + name + ", length=" + length + ")";
    }

    /**
     * 校验当前Series与另一个Series的长度是否一致（内部工具方法）。
     *
     * @param other 另一个Series
     * @throws IllegalArgumentException 如果两个Series长度不匹配
     */
    private void checkLength(Series other) {
        if (length != other.length) throw new IllegalArgumentException(
            "Series lengths do not match: " + length + " vs " + other.length);
    }

    /* ===== 高级操作 ===== */

    /**
     * 计算累积和。
     * @return 累积和的新 Series
     */
    public Series cumsum() {
        double[] result = data.clone();
        for (int i = 1; i < length; i++) result[i] += result[i - 1];
        return new Series(result, index, name);
    }

    /**
     * 计算累积积。
     * @return 累积积的新 Series
     */
    public Series cumprod() {
        double[] result = data.clone();
        for (int i = 1; i < length; i++) result[i] *= result[i - 1];
        return new Series(result, index, name);
    }

    /**
     * 计算差分（相邻元素之差）。
     * @return 长度为 n-1 的新 Series
     */
    public Series diff() {
        double[] result = new double[length - 1];
        for (int i = 0; i < result.length; i++) result[i] = data[i + 1] - data[i];
        return new Series(result, name);
    }

    /**
     * Z-score 标准化：(x - mean) / std。
     * @return 标准化后的新 Series
     */
    public Series zscore() {
        double m = mean(), s = std();
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = s > 0 ? (data[i] - m) / s : 0;
        return new Series(result, index, name);
    }

    /**
     * Min-Max 归一化到 [0, 1]。
     * @return 归一化后的新 Series
     */
    public Series normalize() {
        double lo = min(), hi = max(), range = hi - lo;
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = range > 0 ? (data[i] - lo) / range : 0;
        return new Series(result, index, name);
    }

    /**
     * 将数据分成 n 个等宽的区间（bin），返回每个元素所属区间的标签。
     * @param bins 区间数量
     * @return 包含区间标签的新 Series
     */
    public Series cut(int bins) {
        double lo = min(), hi = max();
        if (lo == hi) hi = lo + 1;
        double binW = (hi - lo) / bins;
        double[] result = new double[length];
        for (int i = 0; i < length; i++) {
            int b = (int) Math.min((data[i] - lo) / binW, bins - 1);
            if (b < 0) b = 0;
            result[i] = lo + (b + 0.5) * binW; // 区间中点
        }
        return new Series(result, index, name);
    }

    /**
     * 分位数分箱：将数据分成 q 个等频区间。
     * @param q 分位数数量
     * @return 包含分位数标签的新 Series
     */
    public Series qcut(int q) {
        double[] sorted = data.clone();
        java.util.Arrays.sort(sorted);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) {
            // 计算 data[i] 在排序数组中的百分位
            int rank = 0;
            for (double v : sorted) if (v <= data[i]) rank++;
            int bucket = Math.min((int)((double) rank / length * q), q - 1);
            result[i] = bucket;
        }
        return new Series(result, index, name);
    }

    /**
     * 去重。
     * @return 去重后的新 Series
     */
    public Series unique() {
        java.util.LinkedHashSet<Double> set = new java.util.LinkedHashSet<>();
        for (double v : data) set.add(v);
        double[] result = new double[set.size()];
        int i = 0; for (double v : set) result[i++] = v;
        return new Series(result, name);
    }

    /**
     * 频率统计。
     * @return 返回值→频次的映射（按频次降序）
     */
    public java.util.Map<Double, Long> valueCounts() {
        java.util.Map<Double, Long> counts = new java.util.LinkedHashMap<>();
        for (double v : data) counts.merge(v, 1L, Long::sum);
        java.util.List<java.util.Map.Entry<Double, Long>> sorted = new java.util.ArrayList<>(counts.entrySet());
        sorted.sort((a, b2) -> Long.compare(b2.getValue(), a.getValue()));
        java.util.Map<Double, Long> result = new java.util.LinkedHashMap<>();
        for (java.util.Map.Entry<Double, Long> e : sorted) result.put(e.getKey(), e.getValue());
        return result;
    }

    /**
     * 移动窗口平均。
     * @param window 窗口大小
     * @return 滑动平均后的新 Series
     */
    public Series rollingMean(int window) {
        double[] result = new double[length];
        double sum = 0;
        for (int i = 0; i < length; i++) {
            sum += data[i];
            if (i >= window) sum -= data[i - window];
            if (i >= window - 1) result[i] = sum / window;
            else result[i] = Double.NaN; // 不足窗口的为 NaN
        }
        return new Series(result, index, name);
    }

    /**
     * 移动窗口求和。
     * @param window 窗口大小
     * @return 滑动求和后的新 Series
     */
    public Series rollingSum(int window) {
        double[] result = new double[length];
        double sum = 0;
        for (int i = 0; i < length; i++) {
            sum += data[i];
            if (i >= window) sum -= data[i - window];
            if (i >= window - 1) result[i] = sum;
            else result[i] = Double.NaN;
        }
        return new Series(result, index, name);
    }

    /**
     * 移动窗口标准差。
     * @param window 窗口大小
     * @return 滑动标准差后的新 Series
     */
    public Series rollingStd(int window) {
        double[] result = new double[length];
        for (int i = window - 1; i < length; i++) {
            double sum = 0, sqSum = 0;
            for (int j = i - window + 1; j <= i; j++) {
                sum += data[j];
                sqSum += data[j] * data[j];
            }
            double mean = sum / window;
            result[i] = Math.sqrt(sqSum / window - mean * mean);
        }
        for (int i = 0; i < window - 1; i++) result[i] = Double.NaN;
        return new Series(result, index, name);
    }

    /**
     * 判断每个元素是否为 NaN。
     * @return 布尔结果数组（1.0 = NaN, 0.0 = 非NaN）
     */
    public NDArray isNa() {
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = Double.isNaN(data[i]) ? 1.0 : 0.0;
        return NDArray.array(result);
    }

    /**
     * 将 Series 转为 Map（index → value）。
     * @return 索引到值的映射
     */
    public java.util.Map<String, Double> toMap() {
        java.util.Map<String, Double> map = new java.util.LinkedHashMap<>();
        for (int i = 0; i < length; i++) map.put(index[i], data[i]);
        return map;
    }

    /**
     * 将 Series 转为 CSV 格式的一行字符串。
     * @return CSV 格式字符串
     */
    public String toCsvString() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < length; i++) {
            if (i > 0) sb.append(",");
            if (Double.isNaN(data[i])) sb.append("");
            else sb.append(data[i]);
        }
        return sb.toString();
    }
}
