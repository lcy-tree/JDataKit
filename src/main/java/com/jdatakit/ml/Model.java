package com.jdatakit.ml;

/**
 * 机器学习模型统一接口。
 * <p>
 * 提供模型训练（fit）和预测（predict）的基本契约，所有JDataKit机器学习模型
 * （分类器、回归器等）均需实现此接口。
 * </p>
 *
 * <p>设计说明：</p>
 * <ul>
 *   <li>fit方法接受特征矩阵X和标签向量y，用于模型训练</li>
 *   <li>predict方法支持单样本和批量预测</li>
 *   <li>score方法计算模型在给定数据集上的评估分数</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * Model model = new LogisticRegression.Builder()
 *     .learningRate(0.01)
 *     .maxIterations(1000)
 *     .build();
 * model.fit(X_train, y_train);
 * double accuracy = model.score(X_test, y_test);
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public interface Model {

    /**
     * 训练模型。
     * <p>
     * 使用给定的特征矩阵和标签向量拟合模型参数。
     * </p>
     *
     * @param X 特征矩阵，每行是一个样本，每列是一个特征，不能为null或空
     * @param y 标签向量，长度必须与X的行数相同，不能为null
     * @throws IllegalArgumentException 如果X和y的维度不匹配或输入数据无效
     */
    void fit(double[][] X, double[] y);

    /**
     * 对单个样本进行预测。
     * <p>
     * 输入特征向量必须与训练时的特征维度一致。
     * </p>
     *
     * @param x 单个样本的特征向量，长度必须与训练特征数一致
     * @return 预测值（分类任务返回类别标签，回归任务返回连续值）
     * @throws IllegalStateException    如果模型尚未训练
     * @throws IllegalArgumentException 如果特征维度不匹配
     */
    double predict(double[] x);

    /**
     * 对多个样本进行批量预测。
     * <p>
     * 每行代表一个样本，返回长度与样本数相同的预测数组。
     * </p>
     *
     * @param X 特征矩阵，每行是一个样本，不能为null或空
     * @return 预测值数组，长度与X的行数相同
     * @throws IllegalStateException    如果模型尚未训练
     * @throws IllegalArgumentException 如果特征维度不匹配
     */
    double[] predict(double[][] X);

    /**
     * 评估模型在给定数据集上的性能。
     * <p>
     * 对于分类模型，默认返回准确率（accuracy）；对于回归模型，默认返回R²分数。
     * 子类可根据需要覆盖此方法以返回更合适的评估指标。
     * </p>
     *
     * @param X 特征矩阵，每行是一个样本
     * @param y 真实标签向量
     * @return 模型评估分数，取值范围取决于具体模型和评估指标
     * @throws IllegalStateException 如果模型尚未训练
     */
    double score(double[][] X, double[] y);
}
