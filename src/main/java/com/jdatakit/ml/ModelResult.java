package com.jdatakit.ml;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * 不可变的模型训练结果封装类。
 * <p>
 * 使用泛型设计，可封装任意类型的机器学习模型及其训练结果。采用Builder模式构造，
 * 确保结果对象在创建后不可变，保证线程安全性。
 * </p>
 *
 * <p>设计说明：</p>
 * <ul>
 *   <li>采用Builder模式：{@link Builder} 提供流式API构建结果</li>
 *   <li>不可变性：所有字段在构造后不可修改</li>
 *   <li>泛型支持：可封装任意实现了 {@link Model} 接口的模型</li>
 *   <li>灵活的指标存储：通过Map存储任意键值对形式的评估指标</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * ModelResult<LogisticRegression> result = new ModelResult.Builder<LogisticRegression>()
 *     .model(trainedModel)
 *     .predictions(predictions)
 *     .score(0.95)
 *     .metric("precision", 0.93)
 *     .metric("recall", 0.91)
 *     .build();
 *
 * double score = result.getScore();
 * Map<String, Object> metrics = result.getMetrics();
 * }</pre>
 *
 * @param <T> 模型类型，通常为实现了 {@link Model} 接口的类
 * @author JDataKit Team
 * @since 1.0.0
 */
public final class ModelResult<T> {

    /** 训练后的模型实例 */
    private final T model;

    /** 模型在测试集上的预测结果数组 */
    private final double[] predictions;

    /** 模型的整体评估分数 */
    private final double score;

    /** 附加评估指标映射（不可变视图） */
    private final Map<String, Object> metrics;

    /**
     * 私有构造函数，通过Builder模式创建实例。
     *
     * @param builder 构建器实例
     */
    private ModelResult(Builder<T> builder) {
        this.model = builder.model;
        this.predictions = builder.predictions != null
                ? builder.predictions.clone()  // 防御性拷贝，保证不可变性
                : null;
        this.score = builder.score;
        // 创建不可变Map副本
        this.metrics = Collections.unmodifiableMap(new HashMap<>(builder.metrics));
    }

    /**
     * 获取训练后的模型实例。
     *
     * @return 模型实例，可能为null（如果构建时未设置）
     */
    public T getModel() {
        return model;
    }

    /**
     * 获取模型的预测结果数组。
     * <p>
     * 返回内部数组的防御性拷贝，防止外部修改。
     * </p>
     *
     * @return 预测结果数组的副本，可能为null（如果构建时未设置）
     */
    public double[] getPredictions() {
        return predictions != null ? predictions.clone() : null;
    }

    /**
     * 获取模型的整体评估分数。
     *
     * @return 评估分数，通常为准确率或R²值
     */
    public double getScore() {
        return score;
    }

    /**
     * 获取所有附加评估指标的不可变映射。
     * <p>
     * 返回的Map不可修改，尝试修改将抛出 {@link UnsupportedOperationException}。
     * </p>
     *
     * @return 评估指标映射，键为指标名称，值为指标值，不会为null
     */
    public Map<String, Object> getMetrics() {
        return metrics;
    }

    /**
     * 获取指定名称的评估指标值。
     *
     * @param name 指标名称，不能为null
     * @return 指标值，如果不存在则返回null
     */
    public Object getMetric(String name) {
        return metrics.get(name);
    }

    /**
     * 获取指定名称的评估指标值，并转换为double类型。
     *
     * @param name         指标名称，不能为null
     * @param defaultValue 如果指标不存在时返回的默认值
     * @return 指标值的double表示，如果不存在则返回默认值
     */
    public double getMetricAsDouble(String name, double defaultValue) {
        Object value = metrics.get(name);
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return defaultValue;
    }

    @Override
    public String toString() {
        return "ModelResult{" +
                "score=" + score +
                ", metrics=" + metrics +
                ", predictionsCount=" + (predictions != null ? predictions.length : 0) +
                '}';
    }

    /**
     * ModelResult的构建器类。
     * <p>
     * 采用Builder模式，提供流式API来构建不可变的 {@link ModelResult} 实例。
     * 所有setter方法返回this以支持链式调用。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * ModelResult<LogisticRegression> result = new ModelResult.Builder<LogisticRegression>()
     *     .model(model)
     *     .score(0.95)
     *     .metric("f1", 0.93)
     *     .build();
     * }</pre>
     *
     * @param <T> 模型类型
     */
    public static final class Builder<T> {

        /** 模型实例 */
        private T model;

        /** 预测结果数组 */
        private double[] predictions;

        /** 评估分数 */
        private double score;

        /** 附加评估指标 */
        private final Map<String, Object> metrics = new HashMap<>();

        /**
         * 设置模型实例。
         *
         * @param model 训练后的模型，不能为null
         * @return 当前构建器实例（支持链式调用）
         */
        public Builder<T> model(T model) {
            this.model = model;
            return this;
        }

        /**
         * 设置预测结果数组。
         *
         * @param predictions 预测结果数组，不能为null
         * @return 当前构建器实例（支持链式调用）
         */
        public Builder<T> predictions(double[] predictions) {
            this.predictions = predictions;
            return this;
        }

        /**
         * 设置模型评估分数。
         *
         * @param score 评估分数
         * @return 当前构建器实例（支持链式调用）
         */
        public Builder<T> score(double score) {
            this.score = score;
            return this;
        }

        /**
         * 添加一个附加评估指标。
         *
         * @param name  指标名称，不能为null
         * @param value 指标值
         * @return 当前构建器实例（支持链式调用）
         */
        public Builder<T> metric(String name, Object value) {
            this.metrics.put(name, value);
            return this;
        }

        /**
         * 批量添加附加评估指标。
         *
         * @param metrics 指标映射，不能为null
         * @return 当前构建器实例（支持链式调用）
         */
        public Builder<T> metrics(Map<String, Object> metrics) {
            this.metrics.putAll(metrics);
            return this;
        }

        /**
         * 构建并返回不可变的 {@link ModelResult} 实例。
         *
         * @return 新构建的ModelResult实例
         */
        public ModelResult<T> build() {
            return new ModelResult<>(this);
        }
    }
}
