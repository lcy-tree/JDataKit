/**
 * 文件名：ExpressionParser.java
 * 项目名：JDataKit
 * 描述：简单表达式解析器，将文本表达式解析为 {@link Expression} 树。
 *       采用递归下降法，支持算术运算、比较运算、逻辑运算和括号。
 * @author JDataKit
 */
package com.jdatakit.compute;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 表达式文本解析器。
 * <p>
 * 使用递归下降法将文本表达式解析为 {@link Expression} 树。
 * 运算符优先级（从低到高）：
 * <ol>
 *   <li>OR</li>
 *   <li>AND</li>
 *   <li>NOT</li>
 *   <li>==, !=, &gt;, &lt;, &gt;=, &lt;=</li>
 *   <li>+, -</li>
 *   <li>*, /</li>
 *   <li>一元负号 (-)</li>
 *   <li>括号、字面量、列引用</li>
 * </ol>
 *
 * <p>使用示例：
 * <pre>{@code
 * // 解析条件表达式
 * Expression expr = ExpressionParser.parse("age > 30 AND salary > 50000");
 *
 * // 解析算术表达式
 * Expression calc = ExpressionParser.parse("price * quantity * (1 - discount)");
 *
 * // 带聚合函数
 * Expression agg = ExpressionParser.parse("SUM(revenue) > 100000");
 * }</pre>
 */
public final class ExpressionParser {

    /** 表达式文本 */
    private final String input;

    /** 词法分析得到的标记列表 */
    private final List<String> tokens;

    /** 标记类型（NUMBER、STRING） */
    private final List<String> tokenTypes;

    /** 当前解析位置 */
    private int pos;

    /** 标记正则表达式：数字（含负数和小数）、多字符运算符、单词标识符 */
    private static final Pattern TOKEN_PATTERN = Pattern.compile(
        "\\s+"                             +  // 空白（跳过）
        "|-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?" + // 数字：整数、小数、科学计数法
        "|==|!=|>=|<="                     +  // 双字符运算符
        "|[+\\-*/><()]"                    +  // 单字符运算符和括号
        "|[A-Za-z_][A-Za-z0-9_]*"           // 标识符（列名、关键字）
    );

    /** 不允许外部直接构造 */
    private ExpressionParser(String input) {
        this.input = input;
        this.tokens = new ArrayList<>();
        this.tokenTypes = new ArrayList<>();
        this.pos = 0;
        tokenize();
    }

    /**
     * 解析表达式文本，生成 Expression 树。
     *
     * @param expression 表达式文本（如 "age > 30 AND salary > 50000"）
     * @return 解析后的 Expression 树
     * @throws IllegalArgumentException 如果表达式语法错误
     */
    public static Expression parse(String expression) {
        ExpressionParser parser = new ExpressionParser(expression);
        Expression result = parser.parseOrExpr();

        if (parser.pos < parser.tokens.size()) {
            throw new IllegalArgumentException(
                "表达式末尾有多余的标记: '" + parser.currentToken() + "'，位置 " + parser.pos);
        }
        return result;
    }

    /* ===== 词法分析 ===== */

    /**
     * 将输入字符串拆分为标记序列。
     */
    private void tokenize() {
        Matcher matcher = TOKEN_PATTERN.matcher(input);
        while (matcher.find()) {
            String token = matcher.group();
            if (token.trim().isEmpty()) continue; // 跳过空白

            tokens.add(token);
            if (token.matches("-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?")) {
                tokenTypes.add("NUMBER");
            } else if (token.matches("[A-Za-z_][A-Za-z0-9_]*")) {
                String upper = token.toUpperCase();
                if ("AND".equals(upper) || "OR".equals(upper) || "NOT".equals(upper)) {
                    tokenTypes.add("KEYWORD");
                } else if ("SUM".equals(upper) || "AVG".equals(upper) || "MEAN".equals(upper) ||
                           "COUNT".equals(upper) || "MIN".equals(upper) || "MAX".equals(upper)) {
                    tokenTypes.add("AGG");
                } else {
                    tokenTypes.add("IDENTIFIER");
                }
            } else {
                tokenTypes.add("OPERATOR");
            }
        }
    }

    /* ===== 递归下降解析器 ===== */

    /**
     * 解析 OR 表达式（最低优先级）。
     */
    private Expression parseOrExpr() {
        Expression left = parseAndExpr();
        while (match("OR")) {
            pos++;
            Expression right = parseAndExpr();
            left = new Expression.BinaryOp(left, "OR", right);
        }
        return left;
    }

    /**
     * 解析 AND 表达式。
     */
    private Expression parseAndExpr() {
        Expression left = parseNotExpr();
        while (match("AND")) {
            pos++;
            Expression right = parseNotExpr();
            left = new Expression.BinaryOp(left, "AND", right);
        }
        return left;
    }

    /**
     * 解析 NOT 表达式。
     */
    private Expression parseNotExpr() {
        if (match("NOT")) {
            pos++;
            Expression expr = parseComparison();
            return new Expression.UnaryOp("NOT", expr);
        }
        return parseComparison();
    }

    /**
     * 解析比较表达式。
     */
    private Expression parseComparison() {
        Expression left = parseAddSub();
        while (pos < tokens.size() && isComparisonOp(currentToken())) {
            String op = currentToken();
            pos++;
            Expression right = parseAddSub();
            left = new Expression.BinaryOp(left, op, right);
        }
        return left;
    }

    /**
     * 解析加减表达式。
     */
    private Expression parseAddSub() {
        Expression left = parseMulDiv();
        while (pos < tokens.size() && (match("+") || match("-"))) {
            String op = currentToken();
            pos++;
            Expression right = parseMulDiv();
            left = new Expression.BinaryOp(left, op, right);
        }
        return left;
    }

    /**
     * 解析乘除表达式。
     */
    private Expression parseMulDiv() {
        Expression left = parseUnary();
        while (pos < tokens.size() && (match("*") || match("/"))) {
            String op = currentToken();
            pos++;
            Expression right = parseUnary();
            left = new Expression.BinaryOp(left, op, right);
        }
        return left;
    }

    /**
     * 解析一元运算（负号、NOT）。
     */
    private Expression parseUnary() {
        if (match("-")) {
            // 负号：检查是否为一元（在开头、运算符后、左括号后）
            if (pos == 0 || isOperatorOrOpenParen(prevToken())) {
                pos++;
                Expression expr = parsePrimary();
                return new Expression.UnaryOp("NEG", expr);
            }
        }
        return parsePrimary();
    }

    /**
     * 解析基本表达式（字面量、列引用、括号、聚合函数）。
     */
    private Expression parsePrimary() {
        if (pos >= tokens.size()) {
            throw new IllegalArgumentException("表达式意外结束");
        }

        String token = currentToken();
        String type = tokenTypes.get(pos);

        // 括号表达式
        if (match("(")) {
            pos++;
            Expression expr = parseOrExpr();
            expect(")");
            return expr;
        }

        // 数字字面量
        if ("NUMBER".equals(type)) {
            pos++;
            return new Expression.Literal(Double.parseDouble(token));
        }

        // 聚合函数
        if ("AGG".equals(type)) {
            String funcName = token.toUpperCase();
            pos++;
            expect("(");
            Expression arg = parseOrExpr();
            expect(")");
            return new Expression.AggFunc(funcName, arg);
        }

        // 标识符（列引用）
        if ("IDENTIFIER".equals(type)) {
            pos++;
            return new Expression.ColumnRef(token);
        }

        throw new IllegalArgumentException(
            "无法识别的标记: '" + token + "'，位置 " + pos);
    }

    /* ===== 辅助方法 ===== */

    /**
     * 获取当前标记。
     */
    private String currentToken() {
        return pos < tokens.size() ? tokens.get(pos) : null;
    }

    /**
     * 获取上一个标记。
     */
    private String prevToken() {
        return pos > 0 ? tokens.get(pos - 1) : null;
    }

    /**
     * 检查当前标记是否匹配指定值（忽略大小写）。
     */
    private boolean match(String expected) {
        return pos < tokens.size() && tokens.get(pos).equalsIgnoreCase(expected);
    }

    /**
     * 期望当前标记为指定值，否则抛出异常。
     */
    private void expect(String expected) {
        if (pos >= tokens.size() || !tokens.get(pos).equalsIgnoreCase(expected)) {
            throw new IllegalArgumentException(
                "期望 '" + expected + "'，但得到 " +
                (pos < tokens.size() ? "'" + tokens.get(pos) + "'" : "表达式结束") +
                "，位置 " + pos);
        }
        pos++;
    }

    /**
     * 检查是否为比较运算符。
     */
    private boolean isComparisonOp(String token) {
        return "==".equals(token) || "!=".equals(token) ||
               ">".equals(token)  || "<".equals(token)  ||
               ">=".equals(token) || "<=".equals(token);
    }

    /**
     * 检查上一个标记是否为运算符或左括号（用于判断负号是否为一元）。
     */
    private boolean isOperatorOrOpenParen(String token) {
        if (token == null) return true; // 表达式开头
        return "+".equals(token) || "-".equals(token) || "*".equals(token) || "/".equals(token) ||
               "(".equals(token) || "AND".equalsIgnoreCase(token) || "OR".equalsIgnoreCase(token) ||
               isComparisonOp(token);
    }
}
