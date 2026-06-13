package com.jdatakit.core.shape;

import java.util.Arrays;

/**
 * 张量形状描述类（不可变）。
 * <p>
 * {@code Shape} 描述了多维张量在各个维度上的大小。该类是不可变的，
 * 创建后其维度信息不可修改，保证了线程安全性和值语义。
 * </p>
 *
 * <p>
 * 核心功能：
 * <ul>
 *   <li>维度查询：{@link #ndim()}、{@link #get(int)}、{@link #size()}</li>
 *   <li>步幅计算：{@link #strides()} 用于计算内存布局</li>
 *   <li>Broadcasting 支持：{@link #broadcast(Shape, Shape)}</li>
 *   <li>形状变换：{@link #squeeze()}、{@link #expandDims(int)}、{@link #reshape(int...)}</li>
 * </ul>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   Shape s = Shape.of(3, 4, 5);
 *   System.out.println(s.ndim());    // 输出: 3
 *   System.out.println(s.size());    // 输出: 60 (3*4*5)
 *   System.out.println(s.get(1));    // 输出: 4
 *   System.out.println(s.strides()); // 输出: [20, 5, 1]
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class Shape {

    /** 各维度的大小（不可变副本） */
    private final int[] dims;

    /** 元素总数（缓存值，避免重复计算） */
    private final int totalSize;

    /**
     * 私有构造器，通过静态工厂方法创建实例。
     *
     * @param dims 各维度的大小
     */
    private Shape(int[] dims) {
        this.dims = Arrays.copyOf(dims, dims.length);
        int size = 1;
        for (int dim : dims) {
            size *= dim;
        }
        this.totalSize = size;
    }

    /**
     * 通过静态工厂方法创建 Shape 实例。
     *
     * @param dims 各维度的大小
     * @return 新的 Shape 实例
     * @throws IllegalArgumentException 如果维度为空或包含非正数
     */
    public static Shape of(int... dims) {
        if (dims == null || dims.length == 0) {
            throw new IllegalArgumentException("维度数组不能为空");
        }
        for (int i = 0; i < dims.length; i++) {
            if (dims[i] <= 0) {
                throw new IllegalArgumentException(
                    "维度大小必须为正数，但 dims[" + i + "] = " + dims[i]);
            }
        }
        return new Shape(dims);
    }

    /**
     * 获取张量的维度数量（阶数）。
     *
     * @return 维度数量
     */
    public int ndim() {
        return dims.length;
    }

    /**
     * 获取指定维度的大小。
     *
     * @param index 维度索引，范围 [0, ndim())
     * @return 该维度的大小
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    public int get(int index) {
        return dims[index];
    }

    /**
     * 获取张量中所有元素的总数。
     * <p>
     * 即所有维度大小的乘积。
     * </p>
     *
     * @return 元素总数
     */
    public int size() {
        return totalSize;
    }

    /**
     * 计算该形状在行优先（C-order）存储模式下的步幅数组。
     * <p>
     * 步幅表示在每个维度上移动一个位置时，底层线性存储需要跳过的元素数。
     * 例如，形状 [3, 4, 5] 的步幅为 [20, 5, 1]。
     * </p>
     *
     * @return 步幅数组（新副本）
     */
    public int[] strides() {
        return StrideUtil.computeStrides(this);
    }

    /**
     * 两个形状之间的 Broadcasting 规则计算。
     * <p>
     * Broadcasting 规则（NumPy 兼容）：
     * <ol>
     *   <li>如果两个形状的维度数不同，较短的形状在左侧补 1</li>
     *   <li>在每个维度上，如果大小相等或其中一个为 1，则可以广播</li>
     *   <li>结果形状在每个维度上取两者的最大值</li>
     * </ol>
     * </p>
     *
     * @param a 第一个形状
     * @param b 第二个形状
     * @return 广播后的结果形状
     * @throws IllegalArgumentException 如果两个形状不兼容
     */
    public static Shape broadcast(Shape a, Shape b) {
        int maxNdim = Math.max(a.ndim(), b.ndim());
        int[] resultDims = new int[maxNdim];

        for (int i = 0; i < maxNdim; i++) {
            int dimA = i < maxNdim - a.ndim() ? 1 : a.get(i - (maxNdim - a.ndim()));
            int dimB = i < maxNdim - b.ndim() ? 1 : b.get(i - (maxNdim - b.ndim()));

            if (dimA != dimB && dimA != 1 && dimB != 1) {
                throw new IllegalArgumentException(
                    "形状不兼容，无法广播: " + a + " 与 " + b +
                    "（第 " + i + " 维: " + dimA + " vs " + dimB + "）");
            }
            resultDims[i] = Math.max(dimA, dimB);
        }
        return Shape.of(resultDims);
    }

    /**
     * 去除维度大小为 1 的轴（压缩维度）。
     * <p>
     * 例如：形状 [1, 3, 1, 4] 经过 squeeze 后变为 [3, 4]。
     * 如果所有维度均大于 1，则返回原形状。
     * </p>
     *
     * @return 去除大小为 1 的维度后的新形状
     */
    public Shape squeeze() {
        int nonSingletonCount = 0;
        for (int dim : dims) {
            if (dim != 1) {
                nonSingletonCount++;
            }
        }
        // 如果所有维度都不是1，则返回原形状的副本
        if (nonSingletonCount == dims.length) {
            return new Shape(dims);
        }
        // 如果所有维度都是1，保留一个维度
        if (nonSingletonCount == 0) {
            return new Shape(new int[]{1});
        }
        int[] newDims = new int[nonSingletonCount];
        int idx = 0;
        for (int dim : dims) {
            if (dim != 1) {
                newDims[idx++] = dim;
            }
        }
        return new Shape(newDims);
    }

    /**
     * 在指定位置插入一个大小为 1 的新维度（扩展维度）。
     * <p>
     * 例如：形状 [3, 4] 在索引 1 处 expandDims 后变为 [3, 1, 4]。
     * </p>
     *
     * @param axis 要插入新维度的位置，范围 [0, ndim()]
     * @return 插入新维度后的形状
     * @throws IndexOutOfBoundsException 如果 axis 超出范围
     */
    public Shape expandDims(int axis) {
        if (axis < 0 || axis > dims.length) {
            throw new IndexOutOfBoundsException(
                "维度索引 " + axis + " 超出范围 [0, " + dims.length + "]");
        }
        int[] newDims = new int[dims.length + 1];
        System.arraycopy(dims, 0, newDims, 0, axis);
        newDims[axis] = 1;
        System.arraycopy(dims, axis, newDims, axis + 1, dims.length - axis);
        return new Shape(newDims);
    }

    /**
     * 创建具有新维度大小的形状，要求元素总数保持不变。
     * <p>
     * 例如：形状 [2, 6] 可以 reshape 为 [3, 4] 或 [12]，但不能 reshape 为 [3, 5]。
     * </p>
     *
     * @param newDims 新的维度大小
     * @return 重塑后的新形状
     * @throws IllegalArgumentException 如果元素总数不匹配
     */
    public Shape reshape(int... newDims) {
        if (newDims == null || newDims.length == 0) {
            throw new IllegalArgumentException("新维度数组不能为空");
        }
        int newSize = 1;
        int negativeOneCount = 0;
        int negativeOneIndex = -1;
        for (int i = 0; i < newDims.length; i++) {
            if (newDims[i] == -1) {
                negativeOneCount++;
                negativeOneIndex = i;
            } else if (newDims[i] <= 0) {
                throw new IllegalArgumentException(
                    "维度大小必须为正数或-1（自动推断），但 newDims[" + i + "] = " + newDims[i]);
            } else {
                newSize *= newDims[i];
            }
        }
        int[] result;
        if (negativeOneCount > 1) {
            throw new IllegalArgumentException("最多只能有一个维度指定为-1（自动推断）");
        } else if (negativeOneCount == 1) {
            if (totalSize % newSize != 0) {
                throw new IllegalArgumentException(
                    "形状 " + this + " 无法重塑为指定形状（元素总数 " +
                    totalSize + " 不能被 " + newSize + " 整除）");
            }
            result = Arrays.copyOf(newDims, newDims.length);
            result[negativeOneIndex] = totalSize / newSize;
        } else {
            if (totalSize != newSize) {
                throw new IllegalArgumentException(
                    "形状 " + this + " 的元素总数为 " + totalSize +
                    "，但新形状的元素总数为 " + newSize + "，两者不匹配");
            }
            result = newDims;
        }
        return new Shape(result);
    }

    /**
     * 将维度信息转换为数组。
     *
     * @return 维度数组的副本
     */
    public int[] toArray() {
        return Arrays.copyOf(dims, dims.length);
    }

    /**
     * 判断两个 Shape 是否相等。
     *
     * @param obj 另一个对象
     * @return 如果维度完全一致则返回 {@code true}
     */
    @Override
    public boolean equals(Object obj) {
        if (this == obj) {
            return true;
        }
        if (!(obj instanceof Shape)) {
            return false;
        }
        Shape other = (Shape) obj;
        return Arrays.equals(dims, other.dims);
    }

    /**
     * 计算哈希码。
     *
     * @return 基于维度数组的哈希码
     */
    @Override
    public int hashCode() {
        return Arrays.hashCode(dims);
    }

    /**
     * 返回形状的可读字符串。
     *
     * @return 格式如 "[3, 4, 5]"
     */
    @Override
    public String toString() {
        return Arrays.toString(dims);
    }
}
