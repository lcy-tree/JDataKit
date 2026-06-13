/**
 * 文件名：ColorMap.java
 * 项目名：JDataKit
 * 描述：颜色映射接口，定义从数值到颜色的映射规则。
 *       用于热力图、等高线图、散点图等需要根据数据值着色的场景。
 * @author JDataKit
 */
package com.jdatakit.plot.colormap;

import java.awt.Color;

/**
 * 颜色映射接口。
 * <p>
 * 将归一化的数值（通常在 [0, 1] 范围内）映射为 {@link Color} 对象。
 * 实现类需保证线程安全性，所有方法均为只读操作。
 * <p>
 * 典型用法：
 * <pre>{@code
 * ColorMap cmap = ColorMaps.get("VIRIDIS");
 * Color c = cmap.getColor(0.5);                        // 使用 [0,1] 归一化值
 * Color c2 = cmap.getColor(75.0, 0.0, 100.0);         // 使用原始值范围
 * }</pre>
 *
 * @see ColorMaps 预定义颜色映射集合
 * @see LinearColorMap 基于关键色点线性插值的实现
 */
public interface ColorMap {

    /**
     * 将 [0, 1] 范围内的归一化值映射为颜色。
     * <p>
     * 若 value 超出 [0, 1]，实现类应将其钳位到边界值。
     *
     * @param value 归一化数值，0.0 表示最小值，1.0 表示最大值
     * @return 映射后的颜色对象
     */
    Color getColor(double value);

    /**
     * 将指定范围内的原始值映射为颜色。
     * <p>
     * 先将 value 归一化到 [0, 1]，再调用 {@link #getColor(double)}。
     * 若 min 等于 max，返回中点颜色。
     *
     * @param value 原始数值
     * @param min   范围最小值
     * @param max   范围最大值
     * @return 映射后的颜色对象
     */
    Color getColor(double value, double min, double max);

    /**
     * 获取颜色映射的名称。
     * <p>
     * 名称应全局唯一，用于在 {@link ColorMaps} 中查找。
     *
     * @return 颜色映射名称（如 "VIRIDIS"、"PLASMA"）
     */
    String getName();
}
