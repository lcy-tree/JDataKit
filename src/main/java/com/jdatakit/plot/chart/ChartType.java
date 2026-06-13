/**
 * 文件名：ChartType.java
 * 项目名：JDataKit
 * 描述：图表类型枚举，定义 JDataKit 支持的所有图表种类。
 *       每个枚举值携带显示名称，便于日志输出和用户界面展示。
 * @author JDataKit
 */
package com.jdatakit.plot.chart;

/**
 * 图表类型枚举。
 * <p>
 * 涵盖常见的科学可视化和统计图表类型。
 *
 * <p>使用示例：
 * <pre>{@code
 * ChartType type = ChartType.LINE;
 * System.out.println(type.getDisplayName()); // "折线图"
 * }</pre>
 */
public enum ChartType {

    /** 折线图：展示数据随时间或序列的变化趋势 */
    LINE("折线图"),

    /** 柱状图：比较不同类别的数值大小 */
    BAR("柱状图"),

    /** 散点图：展示两个变量之间的关系和分布 */
    SCATTER("散点图"),

    /** 直方图：展示数据的频率分布 */
    HIST("直方图"),

    /** 饼图：展示各部分占整体的比例关系 */
    PIE("饼图"),

    /** 热力图：用颜色深浅表示矩阵数据的值 */
    HEATMAP("热力图"),

    /** 箱线图：展示数据的五数概括和异常值 */
    BOX("箱线图"),

    /** 小提琴图：结合箱线图和核密度估计的分布可视化 */
    VIOLIN("小提琴图"),

    /** 等高线图：展示三维曲面在二维平面上的投影 */
    CONTOUR("等高线图"),

    /** 面积图：折线图下方填充颜色，强调累积效果 */
    AREA("面积图"),

    /** 误差线图：在数据点上添加误差范围标记 */
    ERRORBAR("误差线图"),

    /** 茎叶图：在每个数据点绘制垂直线段，类似火柴图 */
    STEM("茎叶图");

    /** 图表类型的中文显示名称 */
    private final String displayName;

    /**
     * 构造图表类型枚举值。
     *
     * @param displayName 中文显示名称
     */
    ChartType(String displayName) {
        this.displayName = displayName;
    }

    /**
     * 获取图表类型的中文显示名称。
     *
     * @return 显示名称
     */
    public String getDisplayName() {
        return displayName;
    }

    /**
     * 按名称查找图表类型（忽略大小写）。
     *
     * @param name 图表类型名称（如 "LINE"、"line"、"Line"）
     * @return 对应的 ChartType
     * @throws IllegalArgumentException 如果名称不匹配任何枚举值
     */
    public static ChartType fromName(String name) {
        for (ChartType type : values()) {
            if (type.name().equalsIgnoreCase(name)) {
                return type;
            }
        }
        throw new IllegalArgumentException(
            "未知的图表类型: '" + name + "'。可用: " +
            java.util.Arrays.toString(values()));
    }

    @Override
    public String toString() {
        return displayName + "(" + name() + ")";
    }
}
