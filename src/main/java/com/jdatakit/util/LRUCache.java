/**
 * 文件名：LRUCache.java
 * 项目名：JDataKit
 * 描述：基于 LinkedHashMap 的 LRU（最近最少使用）缓存实现。
 *       当缓存满时自动淘汰最久未访问的条目。
 * @author JDataKit
 */
package com.jdatakit.util;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * LRU（Least Recently Used）缓存。
 * <p>
 * 基于 {@link LinkedHashMap} 的访问顺序模式实现。
 * 当缓存大小达到上限时，自动淘汰最久未访问的条目。
 * <p>
 * 该类不是线程安全的。若需在多线程环境下使用，应通过外部同步机制保护。
 *
 * @param <K> 缓存键的类型
 * @param <V> 缓存值的类型
 *
 * <p>使用示例：
 * <pre>{@code
 * LRUCache<String, Double> cache = new LRUCache<>(100);
 * cache.put("pi", 3.14159);
 * cache.put("e", 2.71828);
 * double pi = cache.get("pi");   // 3.14159
 * cache.remove("e");
 * }</pre>
 */
public class LRUCache<K, V> {

    /** 内部存储，使用访问顺序 */
    private final LinkedHashMap<K, V> map;

    /** 缓存最大容量 */
    private final int maxSize;

    /**
     * 构造指定容量的 LRU 缓存。
     *
     * @param maxSize 缓存最大容量（必须 > 0）
     * @throws IllegalArgumentException 如果 maxSize <= 0
     */
    public LRUCache(int maxSize) {
        if (maxSize <= 0) {
            throw new IllegalArgumentException("缓存容量必须大于 0，当前: " + maxSize);
        }
        this.maxSize = maxSize;
        // accessOrder=true 表示按访问顺序排列，最近访问的排在最后
        // initialCapacity 和 loadFactor 使用默认值即可
        this.map = new LinkedHashMap<K, V>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<K, V> eldest) {
                return size() > LRUCache.this.maxSize;
            }
        };
    }

    /**
     * 获取缓存中指定键对应的值。
     * <p>
     * 如果键存在，该条目会被标记为最近访问。
     *
     * @param key 缓存键
     * @return 对应的值，若键不存在返回 null
     */
    public V get(K key) {
        return map.get(key);
    }

    /**
     * 存入键值对。
     * <p>
     * 如果键已存在，旧值将被替换。
     * 如果存入后超过容量限制，最久未访问的条目将被淘汰。
     *
     * @param key   缓存键
     * @param value 缓存值
     */
    public void put(K key, V value) {
        map.put(key, value);
    }

    /**
     * 删除指定键的条目。
     *
     * @param key 要删除的键
     * @return 被删除的值，若键不存在返回 null
     */
    public V remove(K key) {
        return map.remove(key);
    }

    /**
     * 清空缓存中的所有条目。
     */
    public void clear() {
        map.clear();
    }

    /**
     * 获取当前缓存中的条目数量。
     *
     * @return 当前大小
     */
    public int size() {
        return map.size();
    }

    /**
     * 获取缓存的最大容量。
     *
     * @return 最大容量
     */
    public int getMaxSize() {
        return maxSize;
    }

    /**
     * 检查缓存中是否包含指定键。
     *
     * @param key 缓存键
     * @return 如果包含返回 true
     */
    public boolean containsKey(K key) {
        return map.containsKey(key);
    }

    /**
     * 判断缓存是否为空。
     *
     * @return 如果缓存为空返回 true
     */
    public boolean isEmpty() {
        return map.isEmpty();
    }

    @Override
    public String toString() {
        return "LRUCache{size=" + size() + ", maxSize=" + maxSize + "}";
    }
}
