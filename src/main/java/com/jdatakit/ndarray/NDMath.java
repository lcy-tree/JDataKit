package com.jdatakit.ndarray;

/**
 * NDMath.java — 静态数学工具类
 * <p>
 * 所属项目：JDataKit
 * <p>
 * 描述：提供类似 NumPy 的静态数学函数入口，所有方法均为无状态的静态方法，
 * 内部委托给 {@link NDArray} 实例方法执行。使用方式与 NumPy 一致：
 * <pre>{@code
 *   NDArray a = NDArray.array(new double[]{1, 4, 9});
 *   double total = NDMath.sum(a);           // 14.0
 *   NDArray s = NDMath.sqrt(a);             // [1, 2, 3]
 *   NDArray c = NDMath.maximum(a, NDArray.array(new double[]{2, 3, 8})); // [2, 4, 9]
 * }</pre>
 * </p>
 *
 * @author JDataKit
 */
public class NDMath {

    /* ===== 线性代数运算 ===== */

    /**
     * 计算两个数组的点积（内积）。
     * <p>
     * 对于一维数组计算向量内积，对于二维数组计算矩阵乘法。
     * </p>
     *
     * @param a 左操作数
     * @param b 右操作数
     * @return 点积结果
     */
    public static NDArray dot(NDArray a, NDArray b) { return a.dot(b); }

    /**
     * 执行矩阵乘法（Matrix Multiplication）。
     *
     * @param a 左矩阵
     * @param b 右矩阵
     * @return 矩阵乘法结果
     */
    public static NDArray matmul(NDArray a, NDArray b) { return a.matmul(b); }

    /* ===== 聚合/归约运算 ===== */

    /**
     * 计算数组所有元素的总和。
     *
     * @param a 输入数组
     * @return 元素总和
     */
    public static double sum(NDArray a) { return a.sum(); }

    /**
     * 计算数组所有元素的算术平均值。
     *
     * @param a 输入数组
     * @return 算术平均值
     */
    public static double mean(NDArray a) { return a.mean(); }

    /**
     * 返回数组中的最小值。
     *
     * @param a 输入数组
     * @return 最小元素值
     */
    public static double min(NDArray a) { return a.min(); }

    /**
     * 返回数组中的最大值。
     *
     * @param a 输入数组
     * @return 最大元素值
     */
    public static double max(NDArray a) { return a.max(); }

    /**
     * 计算数组所有元素的总体标准差。
     *
     * @param a 输入数组
     * @return 总体标准差
     */
    public static double std(NDArray a) { return a.std(); }

    /**
     * 计算数组所有元素的总体方差。
     *
     * @param a 输入数组
     * @return 总体方差
     */
    public static double var(NDArray a) { return a.var(); }

    /**
     * 计算数组所有元素的中位数。
     *
     * @param a 输入数组
     * @return 中位数
     */
    public static double median(NDArray a) { return a.median(); }

    /**
     * 计算数组的第 q 百分位数。
     *
     * @param a 输入数组
     * @param q 百分位（0 到 100 之间）
     * @return 第 q 百分位数的值
     */
    public static double percentile(NDArray a, double q) { return a.percentile(q); }

    /* ===== 逐元素数学运算 ===== */

    /**
     * 计算数组各元素的绝对值。
     *
     * @param a 输入数组
     * @return 每个元素取绝对值后的新数组
     */
    public static NDArray abs(NDArray a) { return a.abs(); }

    /**
     * 计算数组各元素的平方根。
     *
     * @param a 输入数组
     * @return 每个元素取平方根后的新数组
     */
    public static NDArray sqrt(NDArray a) { return a.sqrt(); }

    /**
     * 计算数组各元素的自然指数（e^x）。
     *
     * @param a 输入数组
     * @return 每个元素取自然指数后的新数组
     */
    public static NDArray exp(NDArray a) { return a.exp(); }

    /**
     * 计算数组各元素的自然对数（ln x）。
     *
     * @param a 输入数组
     * @return 每个元素取自然对数后的新数组
     */
    public static NDArray log(NDArray a) { return a.log(); }

    /**
     * 计算数组各元素的以 2 为底的对数。
     *
     * @param a 输入数组
     * @return 每个元素取 log2 后的新数组
     */
    public static NDArray log2(NDArray a) { return a.log2(); }

    /**
     * 计算数组各元素的以 10 为底的对数。
     *
     * @param a 输入数组
     * @return 每个元素取 log10 后的新数组
     */
    public static NDArray log10(NDArray a) { return a.log10(); }

    /**
     * 计算数组各元素的正弦值。
     *
     * @param a 输入数组（单位：弧度）
     * @return 每个元素取正弦后的新数组
     */
    public static NDArray sin(NDArray a) { return a.sin(); }

    /**
     * 计算数组各元素的余弦值。
     *
     * @param a 输入数组（单位：弧度）
     * @return 每个元素取余弦后的新数组
     */
    public static NDArray cos(NDArray a) { return a.cos(); }

    /**
     * 计算数组各元素的正切值。
     *
     * @param a 输入数组（单位：弧度）
     * @return 每个元素取正切后的新数组
     */
    public static NDArray tan(NDArray a) { return a.tan(); }

    /**
     * 计算数组各元素的反正弦值（arcsin）。
     *
     * @param a 输入数组（值域 [-1, 1]）
     * @return 每个元素取反正弦后的新数组（单位：弧度）
     */
    public static NDArray arcsin(NDArray a) { return a.asin(); }

    /**
     * 计算数组各元素的反余弦值（arccos）。
     *
     * @param a 输入数组（值域 [-1, 1]）
     * @return 每个元素取反余弦后的新数组（单位：弧度）
     */
    public static NDArray arccos(NDArray a) { return a.acos(); }

    /**
     * 计算数组各元素的反正切值（arctan）。
     *
     * @param a 输入数组
     * @return 每个元素取反正切后的新数组（单位：弧度）
     */
    public static NDArray arctan(NDArray a) { return a.atan(); }

    /**
     * 将数组各元素裁剪到指定范围内。
     *
     * @param a  输入数组
     * @param lo 裁剪下限
     * @param hi 裁剪上限
     * @return 裁剪后的新数组，所有元素满足 lo <= x <= hi
     */
    public static NDArray clip(NDArray a, double lo, double hi) { return a.clip(lo, hi); }

    /* ===== 逐元素双目运算 ===== */

    /**
     * 逐元素取两个数组中的较大值。
     * <p>
     * 等价于 NumPy 的 {@code np.maximum(a, b)}，通过比较掩码实现：
     * 若 a[i] > b[i] 则取 a[i]，否则取 b[i]。
     * </p>
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 每个位置取较大值后的新数组
     */
    public static NDArray maximum(NDArray a, NDArray b) {
        NDArray mask = a.gt(b);               // 生成比较掩码：a > b 的位置为 1.0
        return NDArray.where(mask, a, b);     // 根据掩码选择 a 或 b
    }

    /**
     * 逐元素取两个数组中的较小值。
     * <p>
     * 等价于 NumPy 的 {@code np.minimum(a, b)}，通过比较掩码实现：
     * 若 a[i] < b[i] 则取 a[i]，否则取 b[i]。
     * </p>
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 每个位置取较小值后的新数组
     */
    public static NDArray minimum(NDArray a, NDArray b) {
        NDArray mask = a.lt(b);               // 生成比较掩码：a < b 的位置为 1.0
        return NDArray.where(mask, a, b);     // 根据掩码选择 a 或 b
    }

    /**
     * 将角度转换为弧度。
     *
     * @param a 输入数组（单位：度）
     * @return 弧度数组
     */
    public static NDArray deg2rad(NDArray a) { return a.mul(Math.PI / 180.0); }

    /**
     * 将弧度转换为角度。
     *
     * @param a 输入数组（单位：弧度）
     * @return 角度数组
     */
    public static NDArray rad2deg(NDArray a) { return a.mul(180.0 / Math.PI); }

    /**
     * 计算 sqrt(a^2 + b^2)，用于避免溢出。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 结果数组
     */
    public static NDArray hypot(NDArray a, NDArray b) {
        return a.mul(a).add(b.mul(b)).sqrt();
    }

    /**
     * 四舍五入到指定小数位。
     *
     * @param a 输入数组
     * @param decimals 小数位数
     * @return 四舍五入后的数组
     */
    public static NDArray around(NDArray a, int decimals) {
        double factor = Math.pow(10, decimals);
        double[] data = a.toDoubleArray();
        double[] result = new double[data.length];
        for (int i = 0; i < data.length; i++) result[i] = Math.round(data[i] * factor) / factor;
        return NDArray.array(result).reshape(a.shape());
    }

    /**
     * 三维向量叉积。
     *
     * @param a 第一个三维向量
     * @param b 第二个三维向量
     * @return 叉积结果（三维向量）
     */
    public static NDArray cross(NDArray a, NDArray b) {
        double[] va = a.toDoubleArray(), vb = b.toDoubleArray();
        return NDArray.array(new double[]{
            va[1] * vb[2] - va[2] * vb[1],
            va[2] * vb[0] - va[0] * vb[2],
            va[0] * vb[1] - va[1] * vb[0]
        });
    }

    /**
     * 两个一维数组的并集（去重、排序）。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 并集数组
     */
    public static NDArray union1d(NDArray a, NDArray b) {
        double[] da = a.toDoubleArray(), db = b.toDoubleArray();
        java.util.TreeSet<Double> set = new java.util.TreeSet<>();
        for (double v : da) set.add(v);
        for (double v : db) set.add(v);
        double[] result = new double[set.size()];
        int i = 0; for (double v : set) result[i++] = v;
        return NDArray.array(result);
    }

    /**
     * 两个一维数组的交集（去重、排序）。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 交集数组
     */
    public static NDArray intersect1d(NDArray a, NDArray b) {
        java.util.Set<Double> setA = new java.util.HashSet<>();
        java.util.Set<Double> setResult = new java.util.TreeSet<>();
        for (double v : a.toDoubleArray()) setA.add(v);
        for (double v : b.toDoubleArray()) if (setA.contains(v)) setResult.add(v);
        double[] result = new double[setResult.size()];
        int i = 0; for (double v : setResult) result[i++] = v;
        return NDArray.array(result);
    }

    /**
     * 集合差运算：在 a 中但不在 b 中的元素。
     *
     * @param a 第一个数组
     * @param b 第二个数组
     * @return 差集数组
     */
    public static NDArray setdiff1d(NDArray a, NDArray b) {
        java.util.Set<Double> setB = new java.util.HashSet<>();
        java.util.Set<Double> setResult = new java.util.LinkedHashSet<>();
        for (double v : b.toDoubleArray()) setB.add(v);
        for (double v : a.toDoubleArray()) if (!setB.contains(v)) setResult.add(v);
        double[] result = new double[setResult.size()];
        int i = 0; for (double v : setResult) result[i++] = v;
        return NDArray.array(result);
    }

    /* ===== 常量 ===== */

    /** 圆周率 pi，约等于 3.141592653589793 */
    public static final double PI = Math.PI;

    /** 自然常数 e（欧拉数），约等于 2.718281828459045 */
    public static final double E = Math.E;
}
