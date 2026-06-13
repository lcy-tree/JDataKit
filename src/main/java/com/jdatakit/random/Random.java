/**
 * 文件名：Random.java
 * 项目名：JDataKit
 * 描述：随机数生成模块，提供多种概率分布的随机数生成及随机数组操作。
 *       核心随机数引擎由底层 C/C++ 原生实现，保证统计质量和性能。
 * @author JDataKit
 */
package com.jdatakit.random;

import com.jdatakit.NativeLoader;
import com.jdatakit.ndarray.NDArray;

/**
 * 随机数生成工具类，提供类 NumPy 风格的随机数 API。
 * <p>
 * 支持以下概率分布：
 * <ul>
 *   <li>均匀分布 ({@link #uniform})</li>
 *   <li>正态（高斯）分布 ({@link #normal})</li>
 *   <li>二项分布 ({@link #binomial})</li>
 *   <li>泊松分布 ({@link #poisson})</li>
 *   <li>指数分布 ({@link #exponential})</li>
 *   <li>伽马分布 ({@link #gamma})</li>
 * </ul>
 * <p>
 * 此外还提供随机数组生成（{@link #uniform(int...)}、{@link #normal(int...)}）、
 * 离散均匀采样（{@link #randint}）、随机抽样（{@link #choice}）
 * 以及原地洗牌（{@link #shuffle}）等实用功能。
 * <p>
 * 通过 {@link #setSeed(long)} 可设定随机种子以保证结果可复现。
 */
public class Random {
    /** 静态初始化块：确保 JNI 原生库已加载 */
    static { NativeLoader.ensureLoaded(); }

    /* ========== 原生 JNI 方法声明（底层由 C/C++ 随机数引擎实现） ========== */

    /** 原生方法：设置全局随机数种子 */
    private static native void nativeSetSeed(long seed);
    /** 原生方法：从均匀分布 U(low, high) 生成一个随机双精度浮点数 */
    private static native double nativeUniform(double low, double high);
    /** 原生方法：从正态分布 N(mean, std^2) 生成一个随机双精度浮点数 */
    private static native double nativeNormal(double mean, double std);
    /** 原生方法：从二项分布 B(n, p) 生成一个随机整数 */
    private static native int nativeBinomial(int n, double p);
    /** 原生方法：从泊松分布 Poisson(lambda) 生成一个随机整数 */
    private static native int nativePoisson(double lambda);
    /** 原生方法：从指数分布 Exp(lambda) 生成一个随机双精度浮点数 */
    private static native double nativeExponential(double lambda);
    /** 原生方法：从伽马分布 Gamma(alpha, beta) 生成一个随机双精度浮点数 */
    private static native double nativeGamma(double alpha, double beta);
    /** 原生方法：生成指定形状的均匀分布随机数组，返回 NDArray 句柄 */
    private static native long nativeArrayUniform(int[] shape, double low, double high);
    /** 原生方法：生成指定形状的正态分布随机数组，返回 NDArray 句柄 */
    private static native long nativeArrayNormal(int[] shape, double mean, double std);

    /**
     * 设置全局随机数种子。
     * <p>
     * 设定种子后，后续所有随机数生成将产生可复现的序列，
     * 这对于调试和实验复现非常重要。
     *
     * @param seed 随机数种子（long 类型）
     */
    public static void setSeed(long seed) { nativeSetSeed(seed); }

    /**
     * 从均匀分布 U(low, high) 生成一个随机双精度浮点数。
     * <p>
     * 生成的数值落在区间 [low, high) 内，每个值被选中的概率相等。
     *
     * @param low  区间下界（包含）
     * @param high 区间上界（不包含）
     * @return [low, high) 范围内的随机浮点数
     */
    public static double uniform(double low, double high) { return nativeUniform(low, high); }

    /**
     * 从标准均匀分布 U(0, 1) 生成一个随机双精度浮点数。
     *
     * @return [0, 1) 范围内的随机浮点数
     */
    public static double uniform() { return uniform(0, 1); }

    /**
     * 从正态（高斯）分布 N(mean, std^2) 生成一个随机双精度浮点数。
     * <p>
     * 正态分布是最常用的连续概率分布，其概率密度曲线呈钟形对称。
     *
     * @param mean 分布的均值（期望值）
     * @param std  分布的标准差（必须为正数）
     * @return 符合正态分布的随机浮点数
     */
    public static double normal(double mean, double std) { return nativeNormal(mean, std); }

    /**
     * 从标准正态分布 N(0, 1) 生成一个随机双精度浮点数。
     *
     * @return 符合标准正态分布的随机浮点数
     */
    public static double normal() { return normal(0, 1); }

    /**
     * 从二项分布 B(n, p) 生成一个随机整数。
     * <p>
     * 二项分布描述了 n 次独立伯努利试验中成功次数的概率分布，
     * 其中每次试验的成功概率为 p。
     *
     * @param n 试验次数（正整数）
     * @param p 每次试验的成功概率（0 到 1 之间）
     * @return 随机整数，表示成功次数
     */
    public static int binomial(int n, double p) { return nativeBinomial(n, p); }

    /**
     * 从泊松分布 Poisson(lambda) 生成一个随机整数。
     * <p>
     * 泊松分布适用于描述单位时间/空间内随机事件发生次数的概率分布，
     * lambda 表示事件的平均发生率。
     *
     * @param lambda 事件的平均发生率（正数）
     * @return 随机整数，表示事件发生次数
     */
    public static int poisson(double lambda) { return nativePoisson(lambda); }

    /**
     * 从指数分布 Exp(lambda) 生成一个随机双精度浮点数。
     * <p>
     * 指数分布常用于描述独立随机事件之间的时间间隔，
     * lambda 为速率参数。
     *
     * @param lambda 速率参数（正数）
     * @return 符合指数分布的随机浮点数
     */
    public static double exponential(double lambda) { return nativeExponential(lambda); }

    /**
     * 从伽马分布 Gamma(alpha, beta) 生成一个随机双精度浮点数。
     * <p>
     * 伽马分布是指数分布和卡方分布的推广，alpha 为形状参数，beta 为尺度参数。
     *
     * @param alpha 形状参数（正数）
     * @param beta  尺度参数（正数）
     * @return 符合伽马分布的随机浮点数
     */
    public static double gamma(double alpha, double beta) { return nativeGamma(alpha, beta); }

    /**
     * 生成指定形状的均匀分布随机 NDArray（默认区间 [0, 1)）。
     *
     * @param shape 数组形状，可变参数，如 {@code uniform(3, 4)} 生成 3x4 数组
     * @return 指定形状的均匀分布随机 NDArray
     */
    public static NDArray uniform(int... shape) { return uniform(0, 1, shape); }

    /**
     * 生成指定形状和区间的均匀分布随机 NDArray。
     * <p>
     * 数组中每个元素独立地从 U(low, high) 中采样。
     *
     * @param low   区间下界（包含）
     * @param high  区间上界（不包含）
     * @param shape 数组形状，可变参数
     * @return 指定形状的均匀分布随机 NDArray
     */
    public static NDArray uniform(double low, double high, int... shape) {
        return NDArray.fromHandle(nativeArrayUniform(shape, low, high));
    }

    /**
     * 生成指定形状的标准正态分布随机 NDArray（默认 N(0, 1)）。
     *
     * @param shape 数组形状，可变参数，如 {@code normal(3, 4)} 生成 3x4 数组
     * @return 指定形状的标准正态分布随机 NDArray
     */
    public static NDArray normal(int... shape) { return normal(0, 1, shape); }

    /**
     * 生成指定形状和参数的正态分布随机 NDArray。
     * <p>
     * 数组中每个元素独立地从 N(mean, std^2) 中采样。
     *
     * @param mean  均值
     * @param std   标准差（必须为正数）
     * @param shape 数组形状，可变参数
     * @return 指定形状的正态分布随机 NDArray
     */
    public static NDArray normal(double mean, double std, int... shape) {
        return NDArray.fromHandle(nativeArrayNormal(shape, mean, std));
    }

    /**
     * 生成离散均匀分布随机整数 NDArray。
     * <p>
     * 生成的每个元素为 [low, high) 范围内的随机整数（通过均匀分布采样后向下取整实现）。
     *
     * @param low   下界（包含）
     * @param high  上界（不包含）
     * @param shape 数组形状，可变参数
     * @return 指定形状的随机整数 NDArray
     */
    public static NDArray randint(int low, int high, int... shape) {
        // 先生成均匀分布浮点数组，再取整得到离散整数值
        NDArray arr = uniform(low, high, shape);
        return arr.floor();
    }

    /**
     * 从给定数组中有放回地随机抽样。
     * <p>
     * 每次抽样独立地从 data 中随机选取一个元素（有放回抽样），
     * 共抽取 size 次。同一元素可能被多次选中。
     *
     * @param data 源数据数组
     * @param size 需要抽取的样本数量
     * @return 包含 size 个随机抽样结果的新数组
     */
    public static double[] choice(double[] data, int size) {
        double[] result = new double[size];
        for (int i = 0; i < size; i++) {
            // 生成 [0, data.length) 范围内的随机索引
            int idx = (int)(uniform() * data.length);
            // 防止浮点数精度问题导致的越界
            if (idx >= data.length) idx = data.length - 1;
            result[i] = data[idx];
        }
        return result;
    }

    /**
     * 使用 Fisher-Yates 洗牌算法原地打乱数组顺序。
     * <p>
     * 该算法保证每种排列出现的概率严格相等，时间复杂度为 O(n)。
     * 注意：此方法会直接修改传入的数组。
     *
     * @param arr 需要打乱的数组（将被原地修改）
     */
    public static void shuffle(double[] arr) {
        // Fisher-Yates 洗牌算法：从最后一个元素开始，依次与前面的随机位置交换
        for (int i = arr.length - 1; i > 0; i--) {
            int j = (int)(uniform() * (i + 1));
            double tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
        }
    }
}
