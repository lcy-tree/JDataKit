package com.jdatakit.core.type;

/**
 * 数据类型枚举类。
 * <p>
 * 定义了 JDataKit 支持的所有基本数据类型，提供类型元信息查询能力，
 * 包括字节大小、数值类型判断以及从 Java 原生类型的自动映射。
 * </p>
 *
 * <pre>
 * 使用示例:
 *   DataType dt = DataType.FLOAT64;
 *   System.out.println(dt.bytes());          // 输出: 8
 *   System.out.println(dt.isNumeric());      // 输出: true
 *   System.out.println(dt.fromClass(int.class)); // 输出: INT32
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public enum DataType {

    /** 64位浮点数类型，对应 Java 的 {@code double} */
    FLOAT64(8, true, true, false),

    /** 32位浮点数类型，对应 Java 的 {@code float} */
    FLOAT32(4, true, true, false),

    /** 64位整数类型，对应 Java 的 {@code long} */
    INT64(8, true, false, true),

    /** 32位整数类型，对应 Java 的 {@code int} */
    INT32(4, true, false, true),

    /** 布尔类型，对应 Java 的 {@code boolean} */
    BOOLEAN(1, false, false, false),

    /** 字符串类型，对应 Java 的 {@link String} */
    STRING(0, false, false, false);

    /** 该数据类型占用的字节数（字符串类型为0，表示变长） */
    private final int byteSize;

    /** 是否为数值类型 */
    private final boolean numeric;

    /** 是否为浮点类型 */
    private final boolean floating;

    /** 是否为整数类型 */
    private final boolean integer;

    /**
     * 构造数据类型枚举值。
     *
     * @param byteSize 该类型占用的字节数
     * @param numeric  是否为数值类型
     * @param floating 是否为浮点类型
     * @param integer  是否为整数类型
     */
    DataType(int byteSize, boolean numeric, boolean floating, boolean integer) {
        this.byteSize = byteSize;
        this.numeric = numeric;
        this.floating = floating;
        this.integer = integer;
    }

    /**
     * 获取该数据类型占用的字节数。
     *
     * @return 字节数；对于 STRING 类型返回 0，表示变长
     */
    public int bytes() {
        return byteSize;
    }

    /**
     * 判断该类型是否为数值类型。
     * <p>
     * FLOAT64、FLOAT32、INT64、INT32 均为数值类型。
     * </p>
     *
     * @return 如果是数值类型返回 {@code true}，否则返回 {@code false}
     */
    public boolean isNumeric() {
        return numeric;
    }

    /**
     * 判断该类型是否为浮点类型。
     *
     * @return 如果是浮点类型（FLOAT64 或 FLOAT32）返回 {@code true}
     */
    public boolean isFloating() {
        return floating;
    }

    /**
     * 判断该类型是否为整数类型。
     *
     * @return 如果是整数类型（INT64 或 INT32）返回 {@code true}
     */
    public boolean isInteger() {
        return integer;
    }

    /**
     * 根据 Java 原生类型自动映射到对应的 {@link DataType}。
     * <p>
     * 支持的映射关系：
     * <ul>
     *   <li>{@code double.class / Double.class} -> FLOAT64</li>
     *   <li>{@code float.class / Float.class} -> FLOAT32</li>
     *   <li>{@code long.class / Long.class} -> INT64</li>
     *   <li>{@code int.class / Integer.class} -> INT32</li>
     *   <li>{@code boolean.class / Boolean.class} -> BOOLEAN</li>
     *   <li>{@code String.class} -> STRING</li>
     * </ul>
     *
     * @param clazz Java 原生类型
     * @return 对应的 {@link DataType}
     * @throws IllegalArgumentException 如果无法映射到已知类型
     */
    public static DataType fromClass(Class<?> clazz) {
        if (clazz == double.class || clazz == Double.class) {
            return FLOAT64;
        }
        if (clazz == float.class || clazz == Float.class) {
            return FLOAT32;
        }
        if (clazz == long.class || clazz == Long.class) {
            return INT64;
        }
        if (clazz == int.class || clazz == Integer.class) {
            return INT32;
        }
        if (clazz == boolean.class || clazz == Boolean.class) {
            return BOOLEAN;
        }
        if (clazz == String.class) {
            return STRING;
        }
        throw new IllegalArgumentException("不支持的Java类型: " + clazz.getName());
    }

    /**
     * 返回该数据类型的可读描述。
     *
     * @return 包含类型名称和字节大小的描述字符串
     */
    @Override
    public String toString() {
        if (byteSize > 0) {
            return name() + "(" + byteSize + "字节)";
        }
        return name() + "(变长)";
    }
}
