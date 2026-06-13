/**
 * 文件名：LinearColorMap.java
 * 项目名：JDataKit
 * 描述：基于关键色点线性插值的颜色映射实现。在相邻关键色之间进行RGB线性插值，
 *       生成平滑的颜色渐变。
 * @author JDataKit
 */
package com.jdatakit.plot.colormap;

import java.awt.Color;

/**
 * 线性插值颜色映射。
 * <p>
 * 接收一组关键色点（Color 数组），在相邻色点之间执行 RGB 空间线性插值。
 * 色点均匀分布在 [0, 1] 区间上：
 * <ul>
 *   <li>colors[0] 对应 value = 0.0</li>
 *   <li>colors[N-1] 对应 value = 1.0</li>
 *   <li>colors[i] 对应 value = i / (N-1)</li>
 * </ul>
 *
 * <p>使用示例：
 * <pre>{@code
 * ColorMap hot = new LinearColorMap("Hot", new Color[]{
 *     Color.BLACK, Color.RED, Color.YELLOW, Color.WHITE
 * });
 * Color c = hot.getColor(0.75); // 返回黄色与白色之间的插值色
 * }</pre>
 */
public class LinearColorMap implements ColorMap {

    /** 颜色映射名称 */
    private final String name;

    /** 关键色点数组（不可变副本） */
    private final Color[] colors;

    /**
     * 构造线性插值颜色映射。
     *
     * @param name   颜色映射名称，用于在 {@link ColorMaps} 中注册和查找
     * @param colors 关键色点数组，至少包含 2 个颜色；首尾颜色分别对应 0.0 和 1.0
     * @throws IllegalArgumentException 如果 colors 为 null 或长度小于 2
     */
    public LinearColorMap(String name, Color[] colors) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("颜色映射名称不能为空");
        }
        if (colors == null || colors.length < 2) {
            throw new IllegalArgumentException("至少需要 2 个关键色点");
        }
        this.name = name;
        this.colors = colors.clone();
    }

    /**
     * 将 [0, 1] 范围内的归一化值映射为颜色。
     * <p>
     * 在相邻关键色之间进行 RGB 线性插值。超出范围的值会被钳位。
     *
     * @param value 归一化数值
     * @return 插值后的颜色
     */
    @Override
    public Color getColor(double value) {
        // 钳位到 [0, 1]
        value = Math.max(0.0, Math.min(1.0, value));

        int n = colors.length;
        if (n == 2) {
            return lerp(colors[0], colors[1], value);
        }

        // 计算 value 落在哪个区间
        double scaled = value * (n - 1);
        int idx = (int) Math.floor(scaled);
        if (idx >= n - 1) idx = n - 2;
        double t = scaled - idx;

        return lerp(colors[idx], colors[idx + 1], t);
    }

    /**
     * 将指定范围内的原始值映射为颜色。
     *
     * @param value 原始数值
     * @param min   范围最小值
     * @param max   范围最大值
     * @return 插值后的颜色
     */
    @Override
    public Color getColor(double value, double min, double max) {
        if (min == max) {
            return getColor(0.5);
        }
        double normalized = (value - min) / (max - min);
        return getColor(normalized);
    }

    /**
     * 获取颜色映射名称。
     *
     * @return 映射名称
     */
    @Override
    public String getName() {
        return name;
    }

    /**
     * 获取关键色点数组的副本。
     *
     * @return 关键色点数组的防御性副本
     */
    public Color[] getColors() {
        return colors.clone();
    }

    /**
     * 在两个颜色之间进行 RGB 线性插值。
     *
     * @param c1 起始颜色
     * @param c2 终止颜色
     * @param t  插值参数，0.0 返回 c1，1.0 返回 c2
     * @return 插值后的颜色
     */
    private static Color lerp(Color c1, Color c2, double t) {
        int r = (int) (c1.getRed()   + t * (c2.getRed()   - c1.getRed()));
        int g = (int) (c1.getGreen() + t * (c2.getGreen() - c1.getGreen()));
        int b = (int) (c1.getBlue()  + t * (c2.getBlue()  - c1.getBlue()));
        int a = (int) (c1.getAlpha() + t * (c2.getAlpha() - c1.getAlpha()));
        return new Color(
            Math.max(0, Math.min(255, r)),
            Math.max(0, Math.min(255, g)),
            Math.max(0, Math.min(255, b)),
            Math.max(0, Math.min(255, a))
        );
    }

    /**
     * 返回颜色映射的字符串描述。
     *
     * @return 包含名称和色点数量的描述
     */
    @Override
    public String toString() {
        return "LinearColorMap{name='" + name + "', stops=" + colors.length + "}";
    }
}
