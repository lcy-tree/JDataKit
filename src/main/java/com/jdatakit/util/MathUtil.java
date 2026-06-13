/**
 * 文件名：MathUtil.java
 * 项目名：JDataKit
 * 描述：数学工具类，提供组合数学（阶乘、组合数、排列数）、特殊函数（误差函数、Gamma、Beta）、
 *       数值工具（clamp、lerp、smoothstep）等常用数学运算。
 * @author JDataKit
 */
package com.jdatakit.util;

/**
 * 数学工具类。
 * <p>
 * 所有方法均为纯静态函数，线程安全。
 * 特殊函数采用近似算法，精度适用于科学可视化和统计计算。
 *
 * <p>使用示例：
 * <pre>{@code
 * long c = MathUtil.combination(10, 3);  // 120
 * double erf = MathUtil.erf(1.0);        // ≈ 0.8427
 * double gamma = MathUtil.gamma(5.0);    // 24.0 (4!)
 * double v = MathUtil.smoothstep(0.5);   // 0.5
 * }</pre>
 */
public final class MathUtil {

    /** 不允许实例化 */
    private MathUtil() { }

    /** 最大可计算的阶乘参数（避免 long 溢出） */
    private static final int MAX_FACTORIAL = 20;

    /* ===== 组合数学 ===== */

    /**
     * 计算阶乘 n!。
     * <p>
     * 使用迭代实现，最大支持 n = 20（long 的精确范围）。
     *
     * @param n 非负整数
     * @return n 的阶乘
     * @throws IllegalArgumentException 如果 n < 0 或 n > 20
     */
    public static long factorial(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("阶乘参数不能为负数: " + n);
        }
        if (n > MAX_FACTORIAL) {
            throw new IllegalArgumentException("阶乘参数过大（>" + MAX_FACTORIAL + "），结果会溢出 long: " + n);
        }
        long result = 1;
        for (int i = 2; i <= n; i++) {
            result *= i;
        }
        return result;
    }

    /**
     * 计算组合数 C(n, k) = n! / (k! * (n-k)!)。
     * <p>
     * 使用乘法公式避免中间结果溢出（尽可能），支持较大的 n。
     *
     * @param n 总数（>= 0）
     * @param k 选取数（0 <= k <= n）
     * @return 组合数 C(n, k)
     * @throws IllegalArgumentException 如果参数越界
     */
    public static long combination(int n, int k) {
        if (n < 0 || k < 0 || k > n) {
            throw new IllegalArgumentException(
                "无效的组合数参数: C(" + n + ", " + k + ")");
        }
        // 对称性优化：C(n, k) = C(n, n-k)
        if (k > n - k) {
            k = n - k;
        }
        // 使用乘法公式 C(n,k) = n*(n-1)*...*(n-k+1) / (k*(k-1)*...*1)
        long result = 1;
        for (int i = 0; i < k; i++) {
            result = result * (n - i) / (i + 1);
        }
        return result;
    }

    /**
     * 计算排列数 P(n, k) = n! / (n-k)!。
     *
     * @param n 总数（>= 0）
     * @param k 选取数（0 <= k <= n）
     * @return 排列数 P(n, k)
     * @throws IllegalArgumentException 如果参数越界
     */
    public static long permutation(int n, int k) {
        if (n < 0 || k < 0 || k > n) {
            throw new IllegalArgumentException(
                "无效的排列数参数: P(" + n + ", " + k + ")");
        }
        long result = 1;
        for (int i = 0; i < k; i++) {
            result *= (n - i);
        }
        return result;
    }

    /* ===== 数论工具 ===== */

    /**
     * 计算最大公约数（Greatest Common Divisor）。
     * <p>
     * 使用欧几里得算法（辗转相除法）。
     *
     * @param a 第一个整数（非负）
     * @param b 第二个整数（非负）
     * @return a 和 b 的最大公约数
     */
    public static int gcd(int a, int b) {
        a = Math.abs(a);
        b = Math.abs(b);
        while (b != 0) {
            int temp = b;
            b = a % b;
            a = temp;
        }
        return a;
    }

    /**
     * 计算最小公倍数（Least Common Multiple）。
     * <p>
     * 使用公式 lcm(a, b) = |a * b| / gcd(a, b)。
     *
     * @param a 第一个整数
     * @param b 第二个整数
     * @return a 和 b 的最小公倍数
     */
    public static int lcm(int a, int b) {
        if (a == 0 || b == 0) return 0;
        return Math.abs(a / gcd(a, b) * b);
    }

    /* ===== 特殊函数 ===== */

    /**
     * 误差函数 erf(x) 的近似计算。
     * <p>
     * 使用 Abramowitz 和 Stegun 的有理逼近公式（7.1.26），
     * 绝对误差 < 1.5e-7。
     *
     * @param x 实数参数
     * @return erf(x) 的近似值，范围 [-1, 1]
     */
    public static double erf(double x) {
        // erf 是奇函数：erf(-x) = -erf(x)
        double sign = x >= 0 ? 1.0 : -1.0;
        x = Math.abs(x);

        // 逼近公式常数
        double a1 =  0.254829592;
        double a2 = -0.284496736;
        double a3 =  1.421413741;
        double a4 = -1.453152027;
        double a5 =  1.061405429;
        double p  =  0.3275911;

        double t = 1.0 / (1.0 + p * x);
        double t2 = t * t;
        double t3 = t2 * t;
        double t4 = t3 * t;
        double t5 = t4 * t;

        double result = 1.0 - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * Math.exp(-x * x);
        return sign * result;
    }

    /**
     * Gamma 函数 Gamma(x) 的近似计算。
     * <p>
     * 使用 Lanczos 近似（g=7, n=9），精度约为 15 位有效数字。
     * 对于正整数 n，Gamma(n) = (n-1)!。
     *
     * @param x 实数参数（必须 > 0）
     * @return Gamma(x) 的近似值
     * @throws IllegalArgumentException 如果 x <= 0 且为整数（极点）
     */
    public static double gamma(double x) {
        if (x <= 0 && x == Math.floor(x)) {
            throw new IllegalArgumentException("Gamma 函数在非正整数处无定义: " + x);
        }

        // 利用递推关系将 x 归约到 (0, 1] 区间
        boolean negate = false;
        if (x < 0.5) {
            // Gamma(x) * Gamma(1-x) = pi / sin(pi*x)
            negate = (Math.floor(x) % 2 != 0);
            x = 1.0 - x;
        }
        x -= 1.0;

        // Lanczos 系数
        double[] g = {
            0.99999999999980993,
            676.5203681218851,
           -1259.1392167224028,
            771.32342877765313,
           -176.61502916214059,
            12.507343278686905,
           -0.13857109526572012,
            9.9843695780195716e-6,
            1.5056327351493116e-7
        };

        double y = g[0];
        for (int i = 1; i < g.length; i++) {
            y += g[i] / (x + i);
        }

        double sqrt2pi = Math.sqrt(2.0 * Math.PI);
        double t = x + g.length - 1.5;
        double result = sqrt2pi * Math.pow(t, x + 0.5) * Math.exp(-t) * y;

        return negate ? -result : result;
    }

    /**
     * Beta 函数 B(a, b) = Gamma(a) * Gamma(b) / Gamma(a + b)。
     * <p>
     * 基于 {@link #gamma(double)} 实现。
     *
     * @param a 第一个参数（> 0）
     * @param b 第二个参数（> 0）
     * @return Beta(a, b) 的近似值
     */
    public static double beta(double a, double b) {
        return gamma(a) * gamma(b) / gamma(a + b);
    }

    /* ===== 数值工具 ===== */

    /**
     * 将值钳位（clamp）到 [min, max] 范围内。
     * <p>
     * 若 value < min 返回 min；若 value > max 返回 max；否则返回 value。
     *
     * @param value 待钳位的值
     * @param min   范围下界
     * @param max   范围上界
     * @return 钳位后的值
     */
    public static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    /**
     * 线性插值（Linear Interpolation）。
     * <p>
     * 计算 a 和 b 之间、比例为 t 的插值：result = a + t * (b - a)。
     * t = 0 返回 a，t = 1 返回 b。
     *
     * @param a 起始值
     * @param b 终止值
     * @param t 插值参数（通常在 [0, 1] 范围内）
     * @return 插值结果
     */
    public static double lerp(double a, double b, double t) {
        return a + t * (b - a);
    }

    /**
     * Hermite 平滑插值（smoothstep）。
     * <p>
     * 在 [0, 1] 范围内进行平滑插值，两端导数为 0。
     * 公式：3t^2 - 2t^3。
     * <p>
     * 适用于动画和渐变效果，比线性插值更加自然。
     *
     * @param t 输入值（会被钳位到 [0, 1]）
     * @return 平滑插值结果，范围 [0, 1]
     */
    public static double smoothstep(double t) {
        t = clamp(t, 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    }
}
