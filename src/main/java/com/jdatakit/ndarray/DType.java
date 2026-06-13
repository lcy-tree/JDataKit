package com.jdatakit.ndarray;

/**
 * DType.java — 数据类型枚举
 * <p>
 * 所属项目：JDataKit
 * <p>
 * 描述：定义 JDataKit 支持的基础数据类型，对应 C/C++ 原生层和 NumPy 的常见标量类型。
 * 每个枚举值可查询其占用的字节数，用于内存分配、序列化以及类型安全校验。
 * </p>
 *
 * @author JDataKit
 */
public enum DType {

    /** 64 位双精度浮点数（IEEE 754），等价于 C 的 {@code double}、NumPy 的 {@code float64} */
    FLOAT64,

    /** 32 位单精度浮点数（IEEE 754），等价于 C 的 {@code float}、NumPy 的 {@code float32} */
    FLOAT32,

    /** 64 位有符号整数，等价于 C 的 {@code long long}、NumPy 的 {@code int64} */
    INT64,

    /** 32 位有符号整数，等价于 C 的 {@code int}、NumPy 的 {@code int32} */
    INT32;

    /**
     * 返回该数据类型所占用的字节数。
     * <p>
     * 可用于计算数组总内存大小（字节数 = 元素个数 * 每个元素的字节数），
     * 以及在 JNI 层进行正确的内存拷贝。
     * </p>
     *
     * @return 该类型占用的字节数（如 FLOAT64 返回 8，INT32 返回 4）
     */
    public int bytes() {
        switch (this) {
            case FLOAT64: return 8;  // 64 位 = 8 字节
            case FLOAT32: return 4;  // 32 位 = 4 字节
            case INT64:   return 8;  // 64 位 = 8 字节
            case INT32:   return 4;  // 32 位 = 4 字节
            default:      return 8;  // 默认按双精度处理
        }
    }
}
