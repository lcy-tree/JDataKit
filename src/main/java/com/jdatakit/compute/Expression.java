/**
 * 文件名：Expression.java
 * 项目名：JDataKit
 * 描述：表达式树节点，采用组合模式（Composite Pattern）构建可递归求值的表达式。
 *       支持字面量、列引用、二元运算、一元运算和聚合函数五种节点类型。
 * @author JDataKit
 */
package com.jdatakit.compute;

import com.jdatakit.dataframe.DataFrame;
import com.jdatakit.dataframe.Series;

/**
 * 表达式树的抽象基类。
 * <p>
 * 表达式树是算术表达式、逻辑表达式和过滤条件的内部表示形式。
 * 通过 {@link ExpressionParser} 将文本表达式解析为 Expression 树，
 * 再调用 {@link #evaluate(DataFrame)} 在 DataFrame 上下文中求值。
 *
 * <p>节点类型：
 * <ul>
 *   <li>{@link Literal} — 数字字面量</li>
 *   <li>{@link ColumnRef} — 列引用</li>
 *   <li>{@link BinaryOp} — 二元运算（+、-、*、/、==、!=、>、<、>=、<=、AND、OR）</li>
 *   <li>{@link UnaryOp} — 一元运算（NOT、负号）</li>
 *   <li>{@link AggFunc} — 聚合函数（SUM、AVG、COUNT、MIN、MAX）</li>
 * </ul>
 *
 * <p>使用示例：
 * <pre>{@code
 * Expression expr = ExpressionParser.parse("age > 30 AND salary > 50000");
 * // 对 DataFrame 的每一行求值，返回 0.0（false）或 1.0（true）
 * double result = expr.evaluate(df);
 * }</pre>
 *
 * @see ExpressionParser 表达式文本解析器
 */
public abstract class Expression {

    /**
     * 在 DataFrame 上下文中求值。
     * <p>
     * 对于行级表达式（Literal、ColumnRef、BinaryOp、UnaryOp），返回当前行的计算结果。
     * 对于聚合函数，返回整列的聚合结果。
     *
     * @param ctx DataFrame 上下文，提供列数据访问
     * @return 计算结果
     */
    public abstract double evaluate(DataFrame ctx);

    /**
     * 返回表达式的文本表示。
     *
     * @return 可读的表达式文本
     */
    @Override
    public abstract String toString();

    /* ===== 字面量节点 ===== */

    /**
     * 数字字面量。
     * <p>
     * 表示一个固定的 double 值，在求值时直接返回。
     */
    public static class Literal extends Expression {
        private final double value;

        /**
         * 构造字面量节点。
         *
         * @param value 数值常量
         */
        public Literal(double value) {
            this.value = value;
        }

        @Override
        public double evaluate(DataFrame ctx) {
            return value;
        }

        @Override
        public String toString() {
            if (value == Math.floor(value) && !Double.isInfinite(value)) {
                return String.valueOf((long) value);
            }
            return String.valueOf(value);
        }

        /** 获取字面量值 */
        public double getValue() { return value; }
    }

    /* ===== 列引用节点 ===== */

    /**
     * 列引用。
     * <p>
     * 引用 DataFrame 中的指定列，求值时返回该列的第一行值
     * （用于行级过滤时由外部循环控制行号）。
     */
    public static class ColumnRef extends Expression {
        private final String columnName;

        /**
         * 构造列引用节点。
         *
         * @param columnName 列名
         */
        public ColumnRef(String columnName) {
            this.columnName = columnName;
        }

        @Override
        public double evaluate(DataFrame ctx) {
            if (!ctx.contains(columnName)) {
                throw new IllegalArgumentException("列不存在: " + columnName);
            }
            return ctx.col(columnName).get(0);
        }

        /**
         * 在指定行上求值。
         *
         * @param ctx     DataFrame 上下文
         * @param rowIdx  行索引
         * @return 指定行的列值
         */
        public double evaluate(DataFrame ctx, int rowIdx) {
            if (!ctx.contains(columnName)) {
                throw new IllegalArgumentException("列不存在: " + columnName);
            }
            return ctx.col(columnName).get(rowIdx);
        }

        @Override
        public String toString() {
            return columnName;
        }

        /** 获取列名 */
        public String getColumnName() { return columnName; }
    }

    /* ===== 二元运算节点 ===== */

    /**
     * 二元运算。
     * <p>
     * 对左右两个子表达式的结果执行指定运算。
     * 支持算术运算（+、-、*、/）和比较/逻辑运算（==、!=、>、<、>=、<=、AND、OR）。
     */
    public static class BinaryOp extends Expression {
        private final Expression left;
        private final String op;
        private final Expression right;

        /**
         * 构造二元运算节点。
         *
         * @param left  左子表达式
         * @param op    运算符（如 "+"、"=="、"AND"）
         * @param right 右子表达式
         */
        public BinaryOp(Expression left, String op, Expression right) {
            this.left = left;
            this.op = op;
            this.right = right;
        }

        @Override
        public double evaluate(DataFrame ctx) {
            double l = left.evaluate(ctx);
            double r = right.evaluate(ctx);
            return applyOp(l, op, r);
        }

        @Override
        public String toString() {
            return "(" + left + " " + op + " " + right + ")";
        }

        /** 获取左子表达式 */
        public Expression getLeft()  { return left; }
        /** 获取运算符 */
        public String getOp()        { return op; }
        /** 获取右子表达式 */
        public Expression getRight() { return right; }
    }

    /* ===== 一元运算节点 ===== */

    /**
     * 一元运算。
     * <p>
     * 对单个子表达式执行运算。支持取反（"NEG"）和逻辑非（"NOT"）。
     */
    public static class UnaryOp extends Expression {
        private final String op;
        private final Expression expr;

        /**
         * 构造一元运算节点。
         *
         * @param op   运算符（"NEG" 或 "NOT"）
         * @param expr 子表达式
         */
        public UnaryOp(String op, Expression expr) {
            this.op = op;
            this.expr = expr;
        }

        @Override
        public double evaluate(DataFrame ctx) {
            double val = expr.evaluate(ctx);
            switch (op) {
                case "NEG": return -val;
                case "NOT": return val == 0.0 ? 1.0 : 0.0;
                default:
                    throw new UnsupportedOperationException("未知的一元运算符: " + op);
            }
        }

        @Override
        public String toString() {
            if ("NEG".equals(op)) {
                return "(-" + expr + ")";
            }
            return "(" + op + " " + expr + ")";
        }

        /** 获取运算符 */
        public String getOp()         { return op; }
        /** 获取子表达式 */
        public Expression getExpr()   { return expr; }
    }

    /* ===== 聚合函数节点 ===== */

    /**
     * 聚合函数。
     * <p>
     * 对 DataFrame 的整列数据执行聚合操作。
     * 支持 SUM、AVG（均值）、COUNT（非NaN计数）、MIN、MAX。
     */
    public static class AggFunc extends Expression {
        private final String name;
        private final Expression expr;

        /**
         * 构造聚合函数节点。
         *
         * @param name 聚合函数名称（"SUM"、"AVG"、"COUNT"、"MIN"、"MAX"）
         * @param expr 内部表达式（通常为 ColumnRef）
         */
        public AggFunc(String name, Expression expr) {
            this.name = name.toUpperCase();
            this.expr = expr;
        }

        @Override
        public double evaluate(DataFrame ctx) {
            // 聚合函数需要遍历所有行
            if (expr instanceof ColumnRef) {
                ColumnRef colRef = (ColumnRef) expr;
                Series series = ctx.col(colRef.getColumnName());
                switch (name) {
                    case "SUM":   return series.sum();
                    case "AVG":
                    case "MEAN":  return series.mean();
                    case "COUNT": return series.count();
                    case "MIN":   return series.min();
                    case "MAX":   return series.max();
                    default:
                        throw new UnsupportedOperationException("未知的聚合函数: " + name);
                }
            }
            // 非列引用的聚合：逐行计算后聚合
            double[] values = new double[ctx.nRows()];
            for (int i = 0; i < ctx.nRows(); i++) {
                if (expr instanceof ColumnRef) {
                    values[i] = ((ColumnRef) expr).evaluate(ctx, i);
                } else {
                    values[i] = expr.evaluate(ctx);
                }
            }
            switch (name) {
                case "SUM": {
                    double sum = 0;
                    for (double v : values) if (!Double.isNaN(v)) sum += v;
                    return sum;
                }
                case "AVG": case "MEAN": {
                    double sum = 0; int count = 0;
                    for (double v : values) if (!Double.isNaN(v)) { sum += v; count++; }
                    return count > 0 ? sum / count : Double.NaN;
                }
                case "COUNT": {
                    int count = 0;
                    for (double v : values) if (!Double.isNaN(v)) count++;
                    return count;
                }
                case "MIN": {
                    double min = Double.MAX_VALUE;
                    for (double v : values) if (!Double.isNaN(v) && v < min) min = v;
                    return min;
                }
                case "MAX": {
                    double max = -Double.MAX_VALUE;
                    for (double v : values) if (!Double.isNaN(v) && v > max) max = v;
                    return max;
                }
                default:
                    throw new UnsupportedOperationException("未知的聚合函数: " + name);
            }
        }

        @Override
        public String toString() {
            return name + "(" + expr + ")";
        }

        /** 获取函数名 */
        public String getName()       { return name; }
        /** 获取内部表达式 */
        public Expression getExpr()   { return expr; }
    }

    /* ===== 通用运算方法 ===== */

    /**
     * 对两个操作数执行指定运算。
     *
     * @param left  左操作数
     * @param op    运算符
     * @param right 右操作数
     * @return 运算结果（比较和逻辑运算返回 0.0 或 1.0）
     */
    static double applyOp(double left, String op, double right) {
        switch (op) {
            // 算术运算
            case "+":   return left + right;
            case "-":   return left - right;
            case "*":   return left * right;
            case "/":   return right == 0.0 ? Double.NaN : left / right;

            // 比较运算（返回 0.0 / 1.0）
            case "==":  return left == right ? 1.0 : 0.0;
            case "!=":  return left != right ? 1.0 : 0.0;
            case ">":   return left > right  ? 1.0 : 0.0;
            case "<":   return left < right  ? 1.0 : 0.0;
            case ">=":  return left >= right ? 1.0 : 0.0;
            case "<=":  return left <= right ? 1.0 : 0.0;

            // 逻辑运算（将 0.0 视为 false，非 0.0 视为 true）
            case "AND": return (left != 0.0 && right != 0.0) ? 1.0 : 0.0;
            case "OR":  return (left != 0.0 || right != 0.0) ? 1.0 : 0.0;

            default:
                throw new UnsupportedOperationException("未知的运算符: " + op);
        }
    }
}
