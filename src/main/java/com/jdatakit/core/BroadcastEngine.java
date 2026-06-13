package com.jdatakit.core;

import com.jdatakit.core.shape.Shape;

import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Broadcasting 引擎。
 * <p>
 * 实现 NumPy 风格的 Broadcasting 规则，允许不同形状的张量进行算术运算。
 * Broadcasting 遵循以下规则：
 * <ol>
 *   <li>如果两个张量的维度数不同，较短的形状在左侧补 1</li>
 *   <li>在每个维度上，如果大小相等或其中一个为 1，则可以广播</li>
 *   <li>结果形状在每个维度上取两者的最大值</li>
 *   <li>大小为 1 的维度在计算时被"虚拟扩展"到匹配的大小</li>
 * </ol>
 * </p>
 *
 * <pre>
 * 使用示例:
 *   Shape a = Shape.of(3, 1);
 *   Shape b = Shape.of(1, 4);
 *   Shape out = BroadcastEngine.broadcastShapes(a, b);
 *   // out = [3, 4]
 *
 *   Iterator<int[][]> it = BroadcastEngine.broadcastIterator(a, b, out);
 *   while (it.hasNext()) {
 *       int[][] pair = it.next();
 *       // pair[0] = a的索引, pair[1] = b的索引
 *   }
 * </pre>
 *
 * @author JDataKit Team
 * @since 1.0
 */
public final class BroadcastEngine {

    /**
     * 私有构造器，防止实例化工具类。
     */
    private BroadcastEngine() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    /**
     * 计算多个形状的广播结果形状。
     * <p>
     * 对所有给定的形状依次应用两两广播规则，得到最终的输出形状。
     * </p>
     *
     * @param shapes 待广播的形状数组（至少一个）
     * @return 广播后的结果形状
     * @throws IllegalArgumentException 如果形状之间不兼容或数组为空
     */
    public static Shape broadcastShapes(Shape... shapes) {
        if (shapes == null || shapes.length == 0) {
            throw new IllegalArgumentException("至少需要一个形状");
        }
        if (shapes.length == 1) {
            return shapes[0];
        }
        Shape result = shapes[0];
        for (int i = 1; i < shapes.length; i++) {
            result = Shape.broadcast(result, shapes[i]);
        }
        return result;
    }

    /**
     * 判断两个形状是否可以进行广播。
     * <p>
     * 两个形状可以广播的条件：对于每个维度，大小相等或其中一个为 1。
     * </p>
     *
     * @param a 第一个形状
     * @param b 第二个形状
     * @return 如果可以广播返回 {@code true}
     */
    public static boolean canBroadcast(Shape a, Shape b) {
        try {
            Shape.broadcast(a, b);
            return true;
        } catch (IllegalArgumentException e) {
            return false;
        }
    }

    /**
     * 创建广播迭代器。
     * <p>
     * 返回一个迭代器，按照输出形状的元素顺序依次产生每对输入索引。
     * 每次迭代返回一个 {@code int[2][]} 数组：
     * <ul>
     *   <li>{@code pair[0]} - 输入 A 的多维索引</li>
     *   <li>{@code pair[1]} - 输入 B 的多维索引</li>
     * </ul>
     * 其中大小为 1 的维度在迭代时自动映射到索引 0（Broadcasting 的核心机制）。
     * </p>
     *
     * @param shapeA 输入形状 A
     * @param shapeB 输入形状 B
     * @param output 输出形状（必须是 broadcast(shapeA, shapeB) 的结果）
     * @return 广播迭代器
     */
    public static Iterator<int[][]> broadcastIterator(Shape shapeA, Shape shapeB, Shape output) {
        return new BroadcastIterator(shapeA, shapeB, output);
    }

    /**
     * 计算给定输出索引在输入形状中的对应索引。
     * <p>
     * 对于输出形状中每个维度，如果输入形状在该维度的大小为 1，
     * 则将索引映射为 0（实现虚拟扩展）。
     * </p>
     *
     * @param outputIndices 输出形状的多维索引
     * @param inputShape    输入形状
     * @param outputShape   输出形状
     * @return 输入形状中的对应多维索引
     */
    public static int[] mapToInput(int[] outputIndices, Shape inputShape, Shape outputShape) {
        int ndim = outputShape.ndim();
        int inputNdim = inputShape.ndim();
        int[] inputIndices = new int[inputNdim];
        int offset = ndim - inputNdim;

        for (int i = 0; i < inputNdim; i++) {
            int outputIdx = outputIndices[i + offset];
            int inputDimSize = inputShape.get(i);
            // 如果输入维度为1，映射到0；否则使用输出索引
            inputIndices[i] = (inputDimSize == 1) ? 0 : outputIdx;
        }
        return inputIndices;
    }

    /**
     * 广播迭代器实现。
     * <p>
     * 按照行优先（C-order）顺序遍历输出形状中的所有元素，
     * 并计算每个元素在两个输入形状中的对应索引。
     * </p>
     */
    private static final class BroadcastIterator implements Iterator<int[][]> {

        /** 输入形状 A */
        private final Shape shapeA;

        /** 输入形状 B */
        private final Shape shapeB;

        /** 输出形状 */
        private final Shape outputShape;

        /** 输出形状的总元素数 */
        private final int totalElements;

        /** 输出形状的维度数组 */
        private final int[] outputDims;

        /** 当前输出的多维索引（行优先遍历） */
        private final int[] currentIndex;

        /** 已返回的元素计数 */
        private int count;

        /**
         * 构造广播迭代器。
         *
         * @param shapeA     输入形状 A
         * @param shapeB     输入形状 B
         * @param outputShape 输出形状
         */
        BroadcastIterator(Shape shapeA, Shape shapeB, Shape outputShape) {
            this.shapeA = shapeA;
            this.shapeB = shapeB;
            this.outputShape = outputShape;
            this.totalElements = outputShape.size();
            this.outputDims = outputShape.toArray();
            this.currentIndex = new int[outputShape.ndim()];
            this.count = 0;
        }

        /**
         * 判断是否还有更多元素。
         *
         * @return 如果还有未遍历的元素返回 {@code true}
         */
        @Override
        public boolean hasNext() {
            return count < totalElements;
        }

        /**
         * 返回下一对广播索引。
         *
         * @return int[2][] 数组，pair[0] 为 A 的索引，pair[1] 为 B 的索引
         * @throws NoSuchElementException 如果没有更多元素
         */
        @Override
        public int[][] next() {
            if (!hasNext()) {
                throw new NoSuchElementException("广播迭代器已耗尽");
            }
            // 计算当前索引在两个输入中的映射
            int[] indicesA = mapToInput(currentIndex, shapeA, outputShape);
            int[] indicesB = mapToInput(currentIndex, shapeB, outputShape);

            // 递增多维计数器（从最右维度开始，行优先）
            incrementCounter();
            count++;

            return new int[][]{indicesA, indicesB};
        }

        /**
         * 递增多维计数器。
         * <p>
         * 从最右维度开始进位，模拟行优先遍历。
         * </p>
         */
        private void incrementCounter() {
            for (int d = currentIndex.length - 1; d >= 0; d--) {
                currentIndex[d]++;
                if (currentIndex[d] < outputDims[d]) {
                    return; // 无需进位
                }
                currentIndex[d] = 0; // 进位到下一维度
            }
        }
    }

    /**
     * 计算广播索引的辅助方法。
     * <p>
     * 将输出索引映射回输入索引，考虑广播规则。
     * 辅助方法，用于批量计算时提升效率。
     * </p>
     *
     * @param outputOffset 线性输出偏移量
     * @param outputShape  输出形状
     * @param inputShape   输入形状
     * @return 输入中的线性偏移量
     */
    public static int computeInputOffset(int outputOffset, Shape outputShape, Shape inputShape) {
        int[] outputDims = outputShape.toArray();
        int[] inputDims = inputShape.toArray();
        int ndim = outputShape.ndim();
        int inputNdim = inputShape.ndim();

        // 将线性偏移量转换为多维索引
        int[] outputIndices = new int[ndim];
        int remaining = outputOffset;
        for (int d = ndim - 1; d >= 0; d--) {
            int stride = 1;
            for (int j = d + 1; j < ndim; j++) {
                stride *= outputDims[j];
            }
            outputIndices[d] = remaining / stride;
            remaining %= stride;
        }

        // 映射到输入索引
        int[] inputIndices = mapToInput(outputIndices, inputShape, outputShape);

        // 计算输入的线性偏移量
        int inputOffset = 0;
        int stride = 1;
        for (int d = inputNdim - 1; d >= 0; d--) {
            inputOffset += inputIndices[d] * stride;
            stride *= inputDims[d];
        }
        return inputOffset;
    }
}
