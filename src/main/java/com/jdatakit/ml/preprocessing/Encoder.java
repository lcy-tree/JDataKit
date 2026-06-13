package com.jdatakit.ml.preprocessing;

import java.util.*;

/**
 * 特征编码器工具类。
 * <p>
 * 提供标签编码（LabelEncoder）和独热编码（OneHotEncoder）两种常用编码方式，
 * 用于将非数值型特征转换为机器学习算法可处理的数值形式。
 * </p>
 *
 * <h3>编码方式：</h3>
 * <ul>
 *   <li><b>LabelEncoder</b>：将字符串标签映射为整数（如"猫"→0, "狗"→1, "鸟"→2）</li>
 *   <li><b>OneHotEncoder</b>：将整数标签转换为独热向量（如1→[0,1,0]）</li>
 * </ul>
 *
 * <p>示例用法：</p>
 * <pre>{@code
 * // 标签编码
 * Encoder.LabelEncoder le = new Encoder.LabelEncoder();
 * int[] encoded = le.fitTransform(new String[]{"猫", "狗", "猫", "鸟"});
 * String[] decoded = le.inverseTransform(encoded);
 *
 * // 独热编码
 * Encoder.OneHotEncoder ohe = new Encoder.OneHotEncoder();
 * double[][] oneHot = ohe.fitTransform(new int[]{0, 1, 2, 1, 0});
 * }</pre>
 *
 * @author JDataKit Team
 * @since 1.0.0
 */
public final class Encoder {

    /**
     * 私有构造函数，防止实例化工具类。
     */
    private Encoder() {
        throw new UnsupportedOperationException("工具类不允许实例化");
    }

    // ========================= LabelEncoder =========================

    /**
     * 标签编码器。
     * <p>
     * 将字符串类型的标签映射为整数编码。支持正向编码（fitTransform）和
     * 逆向解码（inverseTransform）。
     * </p>
     *
     * <p>映射规则：按照首次出现的顺序分配整数编码，从0开始递增。</p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * LabelEncoder le = new LabelEncoder();
     * int[] encoded = le.fitTransform(new String[]{"red", "green", "blue", "red"});
     * // encoded = [0, 1, 2, 0]
     * String[] decoded = le.inverseTransform(encoded);
     * // decoded = ["red", "green", "blue", "red"]
     * }</pre>
     */
    public static class LabelEncoder {

        /** 标签→整数 映射表 */
        private Map<String, Integer> labelToInt;

        /** 整数→标签 映射表 */
        private String[] intToLabel;

        /** 标记是否已拟合 */
        private boolean fitted;

        /**
         * 默认构造函数。
         */
        public LabelEncoder() {
            this.fitted = false;
        }

        /**
         * 拟合编码器（建立映射关系）。
         *
         * @param labels 字符串标签数组，不能为null
         * @throws IllegalArgumentException 如果输入为null或空
         */
        public void fit(String[] labels) {
            if (labels == null || labels.length == 0) {
                throw new IllegalArgumentException("标签数组不能为null或空");
            }

            this.labelToInt = new LinkedHashMap<>();
            int index = 0;
            for (String label : labels) {
                if (!labelToInt.containsKey(label)) {
                    labelToInt.put(label, index++);
                }
            }

            this.intToLabel = new String[labelToInt.size()];
            for (Map.Entry<String, Integer> entry : labelToInt.entrySet()) {
                intToLabel[entry.getValue()] = entry.getKey();
            }

            this.fitted = true;
        }

        /**
         * 将字符串标签编码为整数。
         *
         * @param labels 字符串标签数组
         * @return 整数编码数组
         * @throws IllegalStateException    如果编码器尚未拟合
         * @throws IllegalArgumentException 如果遇到未知标签
         */
        public int[] transform(String[] labels) {
            checkFitted();
            int[] result = new int[labels.length];
            for (int i = 0; i < labels.length; i++) {
                Integer code = labelToInt.get(labels[i]);
                if (code == null) {
                    throw new IllegalArgumentException("遇到未知标签：'" + labels[i] + "'");
                }
                result[i] = code;
            }
            return result;
        }

        /**
         * 拟合并编码。
         *
         * @param labels 字符串标签数组
         * @return 整数编码数组
         */
        public int[] fitTransform(String[] labels) {
            fit(labels);
            return transform(labels);
        }

        /**
         * 将整数编码逆向解码为字符串标签。
         *
         * @param encoded 整数编码数组
         * @return 字符串标签数组
         * @throws IllegalStateException    如果编码器尚未拟合
         * @throws IllegalArgumentException 如果编码值超出范围
         */
        public String[] inverseTransform(int[] encoded) {
            checkFitted();
            String[] result = new String[encoded.length];
            for (int i = 0; i < encoded.length; i++) {
                if (encoded[i] < 0 || encoded[i] >= intToLabel.length) {
                    throw new IllegalArgumentException("编码值超出范围：" + encoded[i]);
                }
                result[i] = intToLabel[encoded[i]];
            }
            return result;
        }

        /**
         * 获取所有已知标签。
         *
         * @return 标签数组（按编码顺序排列）
         */
        public String[] getClasses() {
            checkFitted();
            return intToLabel.clone();
        }

        /**
         * 获取标签数量。
         *
         * @return 唯一标签的数量
         */
        public int getNClasses() {
            checkFitted();
            return intToLabel.length;
        }

        /**
         * 检查编码器是否已拟合。
         */
        private void checkFitted() {
            if (!fitted) {
                throw new IllegalStateException("编码器尚未拟合，请先调用fit()方法");
            }
        }
    }

    // ========================= OneHotEncoder =========================

    /**
     * 独热编码器。
     * <p>
     * 将整数类标签转换为独热编码（One-Hot Encoding）向量。
     * 每个类别被编码为一个长度等于类别数的二值向量，仅该类别对应位置为1，其余为0。
     * </p>
     *
     * <p>示例：</p>
     * <pre>{@code
     * OneHotEncoder ohe = new OneHotEncoder();
     * double[][] oneHot = ohe.fitTransform(new int[]{0, 1, 2, 1, 0});
     * // oneHot = [[1,0,0], [0,1,0], [0,0,1], [0,1,0], [1,0,0]]
     * }</pre>
     */
    public static class OneHotEncoder {

        /** 唯一类别数 */
        private int nClasses;

        /** 类别到索引的映射 */
        private Map<Integer, Integer> classToIndex;

        /** 索引到类别的映射 */
        private int[] indexToClass;

        /** 标记是否已拟合 */
        private boolean fitted;

        /**
         * 默认构造函数。
         */
        public OneHotEncoder() {
            this.fitted = false;
        }

        /**
         * 拟合编码器。
         * <p>
         * 从整数标签数组中识别所有唯一类别，建立映射关系。
         * </p>
         *
         * @param labels 整数标签数组，不能为null
         */
        public void fit(int[] labels) {
            if (labels == null || labels.length == 0) {
                throw new IllegalArgumentException("标签数组不能为null或空");
            }

            // 收集唯一类别并排序
            TreeSet<Integer> uniqueLabels = new TreeSet<>();
            for (int label : labels) {
                uniqueLabels.add(label);
            }

            this.nClasses = uniqueLabels.size();
            this.classToIndex = new HashMap<>();
            this.indexToClass = new int[nClasses];

            int idx = 0;
            for (int label : uniqueLabels) {
                classToIndex.put(label, idx);
                indexToClass[idx] = label;
                idx++;
            }

            this.fitted = true;
        }

        /**
         * 将整数标签转换为独热编码矩阵。
         *
         * @param labels 整数标签数组
         * @return 独热编码矩阵，每行对应一个样本的独热向量
         * @throws IllegalStateException    如果编码器尚未拟合
         * @throws IllegalArgumentException 如果遇到未知类别
         */
        public double[][] transform(int[] labels) {
            checkFitted();
            double[][] result = new double[labels.length][nClasses];
            for (int i = 0; i < labels.length; i++) {
                Integer index = classToIndex.get(labels[i]);
                if (index == null) {
                    throw new IllegalArgumentException("遇到未知类别：" + labels[i]);
                }
                result[i][index] = 1.0;
            }
            return result;
        }

        /**
         * 拟合并转换。
         *
         * @param labels 整数标签数组
         * @return 独热编码矩阵
         */
        public double[][] fitTransform(int[] labels) {
            fit(labels);
            return transform(labels);
        }

        /**
         * 将独热编码矩阵逆向转换为整数标签。
         * <p>
         * 对每行找到值为1.0（或最大值）的列索引，映射回原始类别。
         * </p>
         *
         * @param oneHot 独热编码矩阵
         * @return 整数标签数组
         * @throws IllegalStateException 如果编码器尚未拟合
         */
        public int[] inverseTransform(double[][] oneHot) {
            checkFitted();
            int[] result = new int[oneHot.length];
            for (int i = 0; i < oneHot.length; i++) {
                int maxIdx = 0;
                double maxVal = oneHot[i][0];
                for (int j = 1; j < oneHot[i].length; j++) {
                    if (oneHot[i][j] > maxVal) {
                        maxVal = oneHot[i][j];
                        maxIdx = j;
                    }
                }
                result[i] = indexToClass[maxIdx];
            }
            return result;
        }

        /**
         * 获取类别数量。
         *
         * @return 唯一类别数
         */
        public int getNClasses() {
            checkFitted();
            return nClasses;
        }

        /**
         * 获取类别数组（按编码顺序）。
         *
         * @return 类别数组
         */
        public int[] getClasses() {
            checkFitted();
            return indexToClass.clone();
        }

        /**
         * 检查编码器是否已拟合。
         */
        private void checkFitted() {
            if (!fitted) {
                throw new IllegalStateException("编码器尚未拟合，请先调用fit()方法");
            }
        }
    }
}
