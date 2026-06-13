/**
 * 文件名：ColorMaps.java
 * 项目名：JDataKit
 * 描述：预定义颜色映射集合，包含科学可视化中常用的颜色映射方案。
 *       提供 VIRIDIS、PLASMA、INFERNO、MAGMA 等感知均匀色图，
 *       以及 COOLWARM、RdBu 等双向色图和 Blues、Reds 等顺序色图。
 * @author JDataKit
 */
package com.jdatakit.plot.colormap;

import java.awt.Color;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * 预定义颜色映射集合。
 * <p>
 * 提供 10 种科学可视化常用的颜色映射，每种均由关键色点经 {@link LinearColorMap} 插值生成。
 * 所有色图均为不可变单例，线程安全。
 *
 * <p>可用的色图：
 * <ul>
 *   <li><b>VIRIDIS</b> — 感知均匀，从紫到黄绿，matplotlib 默认色图</li>
 *   <li><b>PLASMA</b> — 感知均匀，从紫到黄</li>
 *   <li><b>INFERNO</b> — 感知均匀，从黑到黄，经过红/橙</li>
 *   <li><b>MAGMA</b> — 感知均匀，从黑到白，经过紫/粉</li>
 *   <li><b>COOLWARM</b> — 双向色图，从蓝到红，中点为白</li>
 *   <li><b>RdBu</b> — 双向色图，从红到蓝</li>
 *   <li><b>Blues</b> — 顺序色图，从浅蓝到深蓝</li>
 *   <li><b>Reds</b> — 顺序色图，从浅红到深红</li>
 *   <li><b>Greens</b> — 顺序色图，从浅绿到深绿</li>
 *   <li><b>YlOrRd</b> — 顺序色图，从黄到橙到红</li>
 * </ul>
 *
 * <p>使用示例：
 * <pre>{@code
 * ColorMap viridis = ColorMaps.VIRIDIS;
 * ColorMap custom = ColorMaps.get("PLASMA");
 * Set<String> names = ColorMaps.names();
 * }</pre>
 */
public final class ColorMaps {

    /** 不允许实例化 */
    private ColorMaps() { }

    /* ===== 预定义色图实例 ===== */

    /** VIRIDIS：紫 → 蓝绿 → 黄绿（感知均匀，matplotlib 默认） */
    public static final ColorMap VIRIDIS = new LinearColorMap("VIRIDIS", new Color[]{
        new Color(68,   1, 84),
        new Color(72,  35, 116),
        new Color(64,  67, 135),
        new Color(52,  94, 141),
        new Color(33, 145, 140),
        new Color(94, 201,  98),
        new Color(253, 231,  37)
    });

    /** PLASMA：紫 → 红 → 黄（感知均匀） */
    public static final ColorMap PLASMA = new LinearColorMap("PLASMA", new Color[]{
        new Color(13,   8, 135),
        new Color(84,   2, 163),
        new Color(139,  10, 165),
        new Color(185,  50, 137),
        new Color(219,  92, 104),
        new Color(244, 136,  73),
        new Color(240, 249,  33)
    });

    /** INFERNO：黑 → 紫 → 红 → 橙 → 黄（感知均匀） */
    public static final ColorMap INFERNO = new LinearColorMap("INFERNO", new Color[]{
        new Color(  0,   0,   4),
        new Color( 40,  11,  84),
        new Color(101,  21, 110),
        new Color(159,  42,  99),
        new Color(212,  72,  66),
        new Color(245, 125,  21),
        new Color(252, 255, 164)
    });

    /** MAGMA：黑 → 紫 → 粉 → 白（感知均匀） */
    public static final ColorMap MAGMA = new LinearColorMap("MAGMA", new Color[]{
        new Color(  0,   0,   4),
        new Color( 28,  16,  68),
        new Color( 79,  18, 123),
        new Color(136,  34, 106),
        new Color(186,  54,  85),
        new Color(227,  89,  51),
        new Color(252, 253, 191)
    });

    /** COOLWARM：蓝 → 浅蓝 → 白 → 浅红 → 红（双向色图，适合发散数据） */
    public static final ColorMap COOLWARM = new LinearColorMap("COOLWARM", new Color[]{
        new Color( 59,  76, 192),
        new Color(109, 143, 226),
        new Color(180, 210, 242),
        new Color(245, 245, 245),
        new Color(241, 167, 142),
        new Color(214,  96,  77),
        new Color(180,   4,  38)
    });

    /** RdBu：红 → 浅红 → 白 → 浅蓝 → 蓝（双向色图） */
    public static final ColorMap RdBu = new LinearColorMap("RdBu", new Color[]{
        new Color(103,   0,  31),
        new Color(178,  24,  43),
        new Color(214,  96,  77),
        new Color(244, 165, 130),
        new Color(247, 247, 247),
        new Color(146, 197, 222),
        new Color( 67, 147, 195),
        new Color( 33, 102, 172),
        new Color(  5,  48,  97)
    });

    /** Blues：浅蓝 → 深蓝（顺序色图，适合单向数据） */
    public static final ColorMap Blues = new LinearColorMap("Blues", new Color[]{
        new Color(247, 251, 255),
        new Color(222, 235, 247),
        new Color(198, 219, 239),
        new Color(158, 202, 225),
        new Color(107, 174, 214),
        new Color( 66, 146, 198),
        new Color( 33, 113, 181),
        new Color(  8,  69, 148)
    });

    /** Reds：浅红 → 深红（顺序色图） */
    public static final ColorMap Reds = new LinearColorMap("Reds", new Color[]{
        new Color(255, 245, 240),
        new Color(254, 224, 210),
        new Color(252, 187, 161),
        new Color(252, 146, 114),
        new Color(251, 106,  74),
        new Color(239,  59,  44),
        new Color(203,  24,  29),
        new Color(165,  15,  21),
        new Color(103,   0,  13)
    });

    /** Greens：浅绿 → 深绿（顺序色图） */
    public static final ColorMap Greens = new LinearColorMap("Greens", new Color[]{
        new Color(247, 252, 245),
        new Color(229, 245, 224),
        new Color(199, 233, 192),
        new Color(161, 217, 155),
        new Color(116, 196, 118),
        new Color( 65, 171,  93),
        new Color( 35, 139,  69),
        new Color(  0,  90,  50)
    });

    /** YlOrRd：黄 → 橙 → 红（顺序色图，适合热力图） */
    public static final ColorMap YlOrRd = new LinearColorMap("YlOrRd", new Color[]{
        new Color(255, 255, 204),
        new Color(255, 237, 160),
        new Color(254, 217, 118),
        new Color(254, 178,  76),
        new Color(253, 141,  60),
        new Color(252,  78,  42),
        new Color(227,  26,  28),
        new Color(177,   0,  38),
        new Color(128,   0,  38)
    });

    /* ===== 色图注册表 ===== */

    /** 所有预定义色图的注册表（按注册顺序排列） */
    private static final Map<String, ColorMap> REGISTRY;

    static {
        Map<String, ColorMap> map = new LinkedHashMap<>();
        map.put("VIRIDIS",  VIRIDIS);
        map.put("PLASMA",   PLASMA);
        map.put("INFERNO",  INFERNO);
        map.put("MAGMA",    MAGMA);
        map.put("COOLWARM", COOLWARM);
        map.put("RdBu",     RdBu);
        map.put("Blues",    Blues);
        map.put("Reds",     Reds);
        map.put("Greens",   Greens);
        map.put("YlOrRd",   YlOrRd);
        REGISTRY = Collections.unmodifiableMap(map);
    }

    /* ===== 公共查询方法 ===== */

    /**
     * 按名称获取颜色映射。
     * <p>
     * 查找时忽略大小写。
     *
     * @param name 颜色映射名称（如 "VIRIDIS"、"viridis"）
     * @return 对应的 {@link ColorMap} 实例
     * @throws IllegalArgumentException 如果名称不存在
     */
    public static ColorMap get(String name) {
        // 精确匹配
        ColorMap cmap = REGISTRY.get(name);
        if (cmap != null) return cmap;

        // 忽略大小写匹配
        for (Map.Entry<String, ColorMap> entry : REGISTRY.entrySet()) {
            if (entry.getKey().equalsIgnoreCase(name)) {
                return entry.getValue();
            }
        }

        throw new IllegalArgumentException(
            "未知的颜色映射名称: '" + name + "'。可用: " + REGISTRY.keySet());
    }

    /**
     * 获取所有已注册的颜色映射名称。
     *
     * @return 不可变的名称集合
     */
    public static Set<String> names() {
        return REGISTRY.keySet();
    }

    /**
     * 检查指定名称的颜色映射是否已注册。
     *
     * @param name 颜色映射名称
     * @return 如果已注册返回 true
     */
    public static boolean contains(String name) {
        return REGISTRY.containsKey(name) || REGISTRY.keySet().stream()
            .anyMatch(k -> k.equalsIgnoreCase(name));
    }

    /**
     * 获取注册表的不可变视图。
     *
     * @return 名称到 ColorMap 的不可变映射
     */
    public static Map<String, ColorMap> all() {
        return REGISTRY;
    }
}
