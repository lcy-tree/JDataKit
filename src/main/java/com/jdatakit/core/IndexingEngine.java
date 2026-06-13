package com.jdatakit.core;

import java.util.ArrayList;
import java.util.List;

/**
 * 高级索引引擎。
 * <p>
 * 提供类似 NumPy 的多维数组索引能力，支持以下索引方式：
 * <ul>
 *   <li><b>基础切片</b>：使用 "start:stop:step" 语法解析切片规格</li>
 *   <li><b>整数数组索引</b>（Fancy Indexing）：使用整数数组指定要选取的元素位置</li>
 *   <li><b>布尔掩码索引</b>：使用布尔数组筛选对应位置为 {@code true} 的元素</li>
 *   <li><b>冒号语法</b>：支持 ":"（全部）、"::"（全部）、"::step"（带步长的全部）</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   Slice slice = IndexingEngine.resolveSlice("1:5:2", 10);
 *   // slice.start=1, slice.stop=5, slice.step=2 -> 选取索引 1, 3
 *
 *   int[] selected = IndexingEngine.fancyIndex(new int[]{0, 3, 7}, 10);
 *   // 返回 [0, 3, 7]
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class IndexingEngine {

    /**
     * 私有构造器，防止实例化工具类。
     */
    private IndexingEngine() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    /**
     * 表示一个解析后的切片规格。
     * <p>
     * 包含起始位置、结束位置（不含）和步长三个要素。
     * </p>
     */
    public static final class Slice {
        /** 切片起始索引（包含） */
        public final int start;

        /** 切片结束索引（不包含） */
        public final int stop;

        /** 步长（必须为正数） */
        public final int step;

        /**
         * 构造切片规格。
         *
         * @param start 起始索引（包含）
         * @param stop  结束索引（不包含）
         * @param step  步长（必须为正数）
         */
        public Slice(int start, int stop, int step) {
            if (step <= 0) {
                throw new IllegalArgumentException("步长必须为正数，但收到: " + step);
            }
            this.start = start;
            this.stop = stop;
            this.step = step;
        }

        /**
         * 计算该切片在给定维度大小下选取的元素数量。
         *
         * @return 选取的元素数量
         */
        public int length() {
            if (start >= stop) {
                return 0;
            }
            return (stop - start + step - 1) / step;
        }

        /**
         * 将切片展开为索引数组。
         *
         * @return 包含所有选取位置的整数数组
         */
        public int[] toIndices() {
            int len = length();
            int[] indices = new int[len];
            int idx = 0;
            for (int i = start; i < stop; i += step) {
                indices[idx++] = i;
            }
            return indices;
        }

        @Override
        public String toString() {
            return "Slice[" + start + ":" + stop + ":" + step + "]";
        }
    }

    /**
     * 解析切片规格字符串为 {@link Slice} 对象。
     * <p>
     * 支持的语法格式：
     * <ul>
     *   <li>{@code ":"} 或 {@code "::"} - 选取整个维度</li>
     *   <li>{@code "start:stop"} - 选取 [start, stop) 范围</li>
     *   <li>{@code "start:stop:step"} - 选取 [start, stop) 范围，步长为 step</li>
     *   <li>{@code "n"} - 选取单个索引（非切片语法）</li>
     *   <li>{@code "::step"} - 从头到尾，步长为 step</li>
     *   <li>{@code "start:"} - 从 start 到末尾</li>
     *   <li>{@code ":stop"} - 从开头到 stop</li>
     * </ul>
     * 支持负索引：-1 表示最后一个元素。
     * </p>
     *
     * @param spec    切片规格字符串
     * @param dimSize 该维度的大小
     * @return 解析后的 {@link Slice} 对象
     * @throws IllegalArgumentException 如果切片规格格式无效
     */
    public static Slice resolveSlice(String spec, int dimSize) {
        if (spec == null || spec.isEmpty()) {
            throw new IllegalArgumentException("切片规格不能为空");
        }
        // 移除首尾空格
        spec = spec.trim();

        // 处理纯冒号的情况
        if (":".equals(spec) || "::".equals(spec)) {
            return new Slice(0, dimSize, 1);
        }

        String[] parts = spec.split(":", -1); // -1保留尾部空串

        int start;
        int stop;
        int step;

        if (parts.length == 1) {
            // 单个整数索引，非切片
            int index = parseIndex(parts[0], dimSize, "索引");
            return new Slice(index, index + 1, 1);
        } else if (parts.length == 2) {
            // start:stop
            start = parts[0].isEmpty() ? 0 : parseIndex(parts[0], dimSize, "起始");
            stop = parts[1].isEmpty() ? dimSize : parseIndex(parts[1], dimSize, "结束");
            step = 1;
        } else if (parts.length == 3) {
            // start:stop:step
            start = parts[0].isEmpty() ? 0 : parseIndex(parts[0], dimSize, "起始");
            stop = parts[1].isEmpty() ? dimSize : parseIndex(parts[1], dimSize, "结束");
            step = parts[2].isEmpty() ? 1 : Integer.parseInt(parts[2].trim());
        } else {
            throw new IllegalArgumentException("无效的切片规格: " + spec);
        }

        // 处理负索引
        if (start < 0) {
            start += dimSize;
        }
        if (stop < 0) {
            stop += dimSize;
        }

        // 边界修正
        start = Math.max(0, Math.min(start, dimSize));
        stop = Math.max(0, Math.min(stop, dimSize));

        return new Slice(start, stop, step);
    }

    /**
     * 整数数组索引（Fancy Indexing）。
     * <p>
     * 根据给定的整数索引数组，从指定维度大小的范围内选取对应的索引。
     * 支持负索引（-1 表示最后一个元素）。
     * </p>
     *
     * @param indices 索引数组
     * @param dimSize 维度大小
     * @return 归一化后的索引数组（所有负索引已转换为正索引）
     * @throws IllegalArgumentException 如果索引为空
     * @throws IndexOutOfBoundsException 如果索引超出范围
     */
    public static int[] fancyIndex(int[] indices, int dimSize) {
        if (indices == null || indices.length == 0) {
            throw new IllegalArgumentException("索引数组不能为空");
        }
        int[] result = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            int idx = indices[i];
            // 处理负索引
            if (idx < 0) {
                idx += dimSize;
            }
            if (idx < 0 || idx >= dimSize) {
                throw new IndexOutOfBoundsException(
                    "索引 " + indices[i] + " 超出范围 [" + (-dimSize) + ", " + dimSize + ")");
            }
            result[i] = idx;
        }
        return result;
    }

    /**
     * 布尔掩码索引。
     * <p>
     * 根据布尔掩码数组选取对应位置为 {@code true} 的索引。
     * 掩码数组的长度必须与维度大小一致。
     * </p>
     *
     * @param mask    布尔掩码数组
     * @param dimSize 维度大小（必须与 mask 长度一致）
     * @return 所有 {@code true} 对应位置的索引数组
     * @throws IllegalArgumentException 如果掩码长度与维度大小不一致
     */
    public static int[] booleanIndex(boolean[] mask, int dimSize) {
        if (mask == null) {
            throw new IllegalArgumentException("掩码数组不能为null");
        }
        if (mask.length != dimSize) {
            throw new IllegalArgumentException(
                "掩码长度(" + mask.length + ")与维度大小(" + dimSize + ")不一致");
        }
        // 统计 true 的数量
        int count = 0;
        for (boolean b : mask) {
            if (b) {
                count++;
            }
        }
        int[] result = new int[count];
        int idx = 0;
        for (int i = 0; i < mask.length; i++) {
            if (mask[i]) {
                result[idx++] = i;
            }
        }
        return result;
    }

    /**
     * 根据多个切片规格解析多维索引。
     * <p>
     * 每个维度对应一个切片规格字符串，返回每个维度的切片数组。
     * </p>
     *
     * @param specs 切片规格数组（每个元素对应一个维度）
     * @param shape 张量形状
     * @return 每个维度解析后的切片数组
     * @throws IllegalArgumentException 如果切片规格数量与维度数不匹配
     */
    public static Slice[] resolveMultiSlice(String[] specs, int[] shape) {
        if (specs.length != shape.length) {
            throw new IllegalArgumentException(
                "切片规格数量(" + specs.length + ")与维度数(" + shape.length + ")不匹配");
        }
        Slice[] slices = new Slice[specs.length];
        for (int i = 0; i < specs.length; i++) {
            slices[i] = resolveSlice(specs[i], shape[i]);
        }
        return slices;
    }

    /**
     * 将多维切片展开为所有选取位置的线性索引列表。
     * <p>
     * 对于每个维度的切片，生成笛卡尔积中所有组合的多维索引，
     * 然后使用行优先步幅转换为线性偏移量。
     * </p>
     *
     * @param slices  每个维度的切片数组
     * @param strides 步幅数组（行优先）
     * @return 所有选取位置的线性索引数组
     */
    public static int[] flatIndices(Slice[] slices, int[] strides) {
        // 计算总元素数
        int totalLen = 1;
        for (Slice s : slices) {
            totalLen *= s.length();
        }

        if (totalLen == 0) {
            return new int[0];
        }

        // 使用多维计数器生成笛卡尔积
        int ndim = slices.length;
        int[] current = new int[ndim]; // 当前各维度的内部索引
        int[] starts = new int[ndim];  // 每个维度的起始值
        int[] lengths = new int[ndim]; // 每个维度的长度
        int[] steps = new int[ndim];   // 每个维度的步长

        for (int d = 0; d < ndim; d++) {
            starts[d] = slices[d].start;
            lengths[d] = slices[d].length();
            steps[d] = slices[d].step;
        }

        int[] result = new int[totalLen];
        int count = 0;
        while (count < totalLen) {
            // 计算当前多维索引的线性偏移量
            int offset = 0;
            for (int d = 0; d < ndim; d++) {
                offset += (starts[d] + current[d] * steps[d]) * strides[d];
            }
            result[count] = offset;
            count++;

            // 递增多维计数器（从最右维度开始）
            for (int d = ndim - 1; d >= 0; d--) {
                current[d]++;
                if (current[d] < lengths[d]) {
                    break;
                }
                current[d] = 0;
            }
        }
        return result;
    }

    /**
     * 解析单个索引值字符串。
     *
     * @param str     索引字符串
     * @param dimSize 维度大小
     * @param label   标签（用于错误消息）
     * @return 解析后的整数值
     */
    private static int parseIndex(String str, int dimSize, String label) {
        str = str.trim();
        if (str.isEmpty()) {
            throw new IllegalArgumentException(label + "索引不能为空");
        }
        try {
            return Integer.parseInt(str);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                label + "索引格式无效: " + str, e);
        }
    }
}
