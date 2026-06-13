/**
 * 文件名：ChunkedArray.java
 * 项目名：JDataKit
 * 描述：分块数组，用于高效处理大规模数据集。将大数组分成固定大小的 chunk，
 *       支持按 chunk 迭代，减少内存峰值并提高缓存局部性。
 * @author JDataKit
 */
package com.jdatakit.compute;

import java.util.Arrays;
import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * 分块数组。
 * <p>
 * 将大型数组逻辑上分为多个固定大小的 chunk，支持按 chunk 逐块处理。
 * 适用于流式计算、大数据集的批量处理等场景，可有效控制内存使用峰值。
 *
 * <p>使用示例：
 * <pre>{@code
 * double[] bigData = ...;  // 100万个元素
 * ChunkedArray ca = ChunkedArray.of(bigData, 1024);
 *
 * // 按 chunk 迭代
 * for (double[] chunk : ca) {
 *     processChunk(chunk);
 * }
 *
 * // 直接访问特定 chunk
 * double[] first = ca.getChunk(0);
 * int total = ca.size();
 * }</pre>
 */
public class ChunkedArray implements Iterable<double[]> {

    /** 源数据（引用，不拷贝） */
    private final double[] data;

    /** 每个 chunk 的大小 */
    private final int chunkSize;

    /** chunk 数量 */
    private final int numChunks;

    /**
     * 私有构造方法。
     *
     * @param data      源数据数组
     * @param chunkSize 每个 chunk 的大小
     */
    private ChunkedArray(double[] data, int chunkSize) {
        if (chunkSize <= 0) {
            throw new IllegalArgumentException("chunk 大小必须大于 0: " + chunkSize);
        }
        this.data = data;
        this.chunkSize = chunkSize;
        this.numChunks = (data.length + chunkSize - 1) / chunkSize;  // 向上取整
    }

    /**
     * 工厂方法：从数据数组创建分块数组。
     *
     * @param data      源数据数组
     * @param chunkSize 每个 chunk 的大小（必须 > 0）
     * @return 新建的 ChunkedArray 实例
     * @throws IllegalArgumentException 如果 chunkSize <= 0
     */
    public static ChunkedArray of(double[] data, int chunkSize) {
        return new ChunkedArray(data, chunkSize);
    }

    /**
     * 获取指定索引的 chunk。
     * <p>
     * 返回的数组可能为源数组的视图（不拷贝），调用方不应修改其内容。
     * 最后一个 chunk 可能短于 chunkSize。
     *
     * @param index chunk 索引（从 0 开始）
     * @return 对应 chunk 的数组（最后一个可能较短）
     * @throws IndexOutOfBoundsException 如果索引越界
     */
    public double[] getChunk(int index) {
        if (index < 0 || index >= numChunks) {
            throw new IndexOutOfBoundsException(
                "chunk 索引越界: " + index + "，范围 [0, " + (numChunks - 1) + "]");
        }
        int start = index * chunkSize;
        int end = Math.min(start + chunkSize, data.length);
        return Arrays.copyOfRange(data, start, end);
    }

    /**
     * 获取 chunk 数量。
     *
     * @return chunk 总数
     */
    public int numChunks() {
        return numChunks;
    }

    /**
     * 获取数据总长度。
     *
     * @return 元素总数
     */
    public int size() {
        return data.length;
    }

    /**
     * 获取每个 chunk 的大小（最后一个 chunk 可能更短）。
     *
     * @return chunk 大小
     */
    public int getChunkSize() {
        return chunkSize;
    }

    /**
     * 获取底层数据数组的引用。
     * <p>
     * 注意：返回的是原始数组的引用，不进行拷贝。
     *
     * @return 底层数组
     */
    public double[] rawData() {
        return data;
    }

    /**
     * 创建按 chunk 迭代的迭代器。
     * <p>
     * 每次迭代返回一个 chunk 的数组副本。
     *
     * @return chunk 迭代器
     */
    @Override
    public Iterator<double[]> iterator() {
        return new ChunkIterator();
    }

    /**
     * 返回所有 chunk 的大小数组。
     * <p>
     * 除最后一个 chunk 外，所有 chunk 大小相同。
     *
     * @return 每个 chunk 的大小数组
     */
    public int[] chunkSizes() {
        int[] sizes = new int[numChunks];
        for (int i = 0; i < numChunks; i++) {
            int start = i * chunkSize;
            sizes[i] = Math.min(chunkSize, data.length - start);
        }
        return sizes;
    }

    @Override
    public String toString() {
        return "ChunkedArray{size=" + data.length +
               ", chunkSize=" + chunkSize +
               ", numChunks=" + numChunks + "}";
    }

    /* ===== 内部迭代器 ===== */

    /**
     * 按 chunk 迭代的迭代器实现。
     */
    private class ChunkIterator implements Iterator<double[]> {
        private int currentIndex = 0;

        @Override
        public boolean hasNext() {
            return currentIndex < numChunks;
        }

        @Override
        public double[] next() {
            if (!hasNext()) {
                throw new NoSuchElementException("没有更多的 chunk");
            }
            double[] chunk = getChunk(currentIndex);
            currentIndex++;
            return chunk;
        }
    }
}
