<div align="center">

# JDataKit

**从零自研的 Java 数据科学计算库**

[![Java](https://img.shields.io/badge/Java-11+-orange.svg)](https://www.oracle.com/java/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Build](https://img.shields.io/badge/Build-Maven-green.svg)](pom.xml)
[![Tests](https://img.shields.io/badge/Tests-41%20passed-brightgreen.svg)]()
[![Lines](https://img.shields.io/badge/Lines-26%2C000+-lightgrey.svg)]()

一个完整的 Java 数据科学计算栈，将 **NumPy · Pandas · Matplotlib** 的核心能力带入 JVM 世界。

**零外部依赖** · **JNI C 加速** · **纯 Java2D 绘图** · **完整中文支持**

</div>

---

## 为什么选择 JDataKit？

| 特性 | JDataKit | 其他方案 |
|------|----------|----------|
| 零外部依赖 | ✅ 全部自研 | ❌ 需要 BLAS/LAPACK |
| 跨平台 | ✅ Java 11+ 即可运行 | ❌ 通常绑定特定平台 |
| C 加速核心 | ✅ JNI 调用 C 原生代码 | ⚠️ 纯 Java 较慢 |
| 中文友好 | ✅ 中文注释/Javadoc/绘图 | ❌ 英文为主 |
| 内存安全 | ✅ AutoCloseable + handle 机制 | ⚠️ 手动管理 |

---

## 快速开始

### 添加依赖

```xml
<!-- pom.xml -->
<repositories>
    <repository>
        <id>github</id>
        <url>https://maven.pkg.github.com/lcy-tree/JDataKit</url>
    </repository>
</repositories>

<dependency>
    <groupId>com.jdatakit</groupId>
    <artifactId>jdatakit</artifactId>
    <version>1.0.0</version>
</dependency>
```

### 最小示例

```java
import com.jdatakit.ndarray.*;
import com.jdatakit.dataframe.DataFrame;
import com.jdatakit.plot.*;

// 创建数组，执行广播运算
NDArray x = NDArray.linspace(0, 2 * Math.PI, 100);
NDArray y = x.sin();

// 绑制正弦曲线
Figure fig = new Figure();
Axes ax = fig.gca();
ax.plot(x, y, "r-", "sin(x)");
ax.setTitle("三角函数");
fig.savefig("sin.png");
```

---

## 模块总览

### 🔢 NDArray — 多维数组引擎

**对应 Python NumPy**，支持广播机制、C 加速计算。

```java
// 创建与运算
NDArray a = NDArray.array(new double[][]{{1, 2, 3}, {4, 5, 6}});
NDArray b = NDArray.array(new double[][]{{7, 8, 9}, {10, 11, 12}});

// 广播运算
NDArray c = a.add(b);           // [[8, 10, 12], [14, 16, 18]]
NDArray d = a.mul(2);           // [[2, 4, 6], [8, 10, 12]]
NDArray e = a.dot(b.transpose()); // 矩阵乘法

// 归约运算
double sum  = a.sum();          // 21.0
double mean = a.mean();         // 3.5
double max  = a.max();          // 6.0

// 形状操作
NDArray f = a.reshape(3, 2);    // 变形
NDArray g = a.flatten();        // 展平
NDArray h = a.transpose();      // 转置

// 数学函数
NDArray s = a.sin();            // 逐元素正弦
NDArray l = a.log();            // 逐元素对数
NDArray r = a.sqrt();           // 逐元素平方根

// 高级操作
NDArray k = a.diagonal();       // 对角线
NDArray t = a.trace();          // 矩阵迹
NDArray u = a.unique();         // 去重排序
NDArray diff = a.diff(1);       // 差分
NDArray roll = a.roll(1);       // 循环移位
```

**支持的运算：** `add` `sub` `mul` `div` `pow` `mod` · `sin` `cos` `tan` `asin` `acos` `atan` `sinh` `cosh` `tanh` · `exp` `log` `log2` `log10` `sqrt` `abs` `floor` `ceil` `sign` `clip` · `sum` `mean` `min` `max` `std` `var` `prod` `median` `percentile` `argmin` `argmax` `cumsum` `cumprod` · `eq` `neq` `gt` `lt` `gte` `lte` `where` · `dot` `matmul` `outer` `kron` · `reshape` `transpose` `flatten` `squeeze` `expandDims` `swapaxes` · `diagonal` `trace` `unique` `bincount` `diff` `roll` `tile` `repeat` `pad` `flip` `nonzero` · `concatenate` `vstack` `hstack` `split` · `histogram` `corrcoef` `zscore` `normalize` ...

---

### 📊 DataFrame — 数据处理框架

**对应 Python Pandas**，支持列式存储、分组聚合、透视表。

```java
// 创建 DataFrame
DataFrame df = DataFrame.readCsv("employees.csv");

// 数据探索
df.head(10).show();                    // 前10行
df.describe().show();                  // 统计摘要
df.info();                             // 列信息概览

// 筛选与排序
DataFrame filtered = df
    .filter("age", 30, true)           // age >= 30
    .sortValues("salary", false);      // 按薪资降序

// 分组聚合
DataFrame deptStats = df
    .groupBy("department")
    .agg("salary", "mean")             // 平均薪资
    .agg("age", "max");                // 最大年龄

// 多列分组
DataFrame grouped = df
    .groupBy("department", "gender")
    .mean();

// 合并
DataFrame merged = df.merge(df2, "id", "inner");

// 数据清洗
df.fillNa(0).show();                   // 填充缺失值
df.dropNa().show();                    // 删除缺失行

// 特征工程
df.getDummies("department");           // One-Hot编码
df.cut("age", 5);                      // 等宽分箱
df.qcut("salary", 4);                  // 等频分箱

// 转换
df.applyColumn("salary", v -> v * 1.1); // 加薪10%
df.rename(Map.of("old_col", "new_col")); // 重命名列

// 导出
df.toCsv("output.csv");
df.toHtmlFile("report.html");
String json = df.toJson();
NDArray arr = df.toNDArray();           // 转为NDArray
```

**支持的方法：** `readCsv` `select` `col` `head` `tail` `filter` `sortValues` `describe` `corr` `groupBy` `merge` `mergeOn` `fillNa` `dropNa` `addColumn` `drop` `rolling` `concat` `cut` `qcut` `getDummies` `applyColumn` `transform` `info` `resetIndex` `setIndex` `toJson` `toCsv` `transpose` `pivot` `valueCounts` `sample` `dropDuplicates` `rename` `show` `toNDArray` ...

---

### 📈 Plot — 可视化引擎

**对应 Python Matplotlib**，使用 Java2D 渲染，完整支持中文。

```java
// 折线图
Figure fig = new Figure(800, 600);
Axes ax = fig.gca();
ax.plot(x, sinX, "r-", "sin(x)");
ax.plot(x, cosX, "b--", "cos(x)");
ax.setTitle("三角函数对比");
ax.setXLabel("角度 (弧度)");
ax.setYLabel("函数值");
ax.legend();
ax.setGrid(true);
fig.savefig("trig.png");
```

```java
// 多子图布局
Figure fig = new Figure(1200, 800, 2, 2);

fig.subplot(0, 0).bar(labels, values);
fig.subplot(0, 0).setTitle("柱状图");

fig.subplot(0, 1).scatter(x, y);
fig.subplot(0, 1).setTitle("散点图");

fig.subplot(1, 0).hist(data, 30);
fig.subplot(1, 0).setTitle("直方图");

fig.subplot(1, 1).pie(sizes, labels);
fig.subplot(1, 1).setTitle("饼图");

fig.savefig("dashboard.png");
```

```java
// 高级图表
ax.heatmap(matrix, "Viridis");          // 热力图 + 色条
ax.fillBetween(x, y1, y2, "blue", 0.3); // 面积填充
ax.errorbar(x, y, yerr);                // 误差棒
ax.boxplot(groups);                      // 箱线图
ax.violin(groups);                       // 小提琴图
ax.contour(X, Y, Z);                    // 等高线图
ax.imshow(data);                         // 图像显示

// 参考线和标注
ax.axhline(0, "gray", "--");            // 水平参考线
ax.axvline(10, "red", "-");             // 垂直参考线
ax.axhspan(0, 1, "green", 0.1);        // 水平参考区域
ax.annotate("最大值", maxIdx, maxVal);   // 文字标注

// 样式预设
ax.setStyle("ggplot");                   // 类似 R 的 ggplot2
ax.setStyle("seaborn");                  // 类似 Python seaborn
ax.setStyle("dark_background");          // 暗色主题

// 双 Y 轴
Axes rightAx = ax.twinx();
rightAx.plot(x2, y2, "g-", "右轴数据");

// 对数刻度
ax.setXScale("log");
ax.setYScale("log");
```

**图表类型：** 折线图 · 柱状图 · 散点图 · 直方图 · 饼图 · 热力图 · 面积图 · 误差棒 · 箱线图 · 小提琴图 · 等高线图 · 图像显示

**色板：** Viridis · Plasma · Inferno · Magma · Coolwarm · RdBu · Blues · Reds · Greens · YlOrRd

---

### 📐 LinAlg — 线性代数

**自研 C 实现**，不依赖 BLAS/LAPACK。

```java
// 矩阵求逆
NDArray A = NDArray.array(new double[][]{{1, 2}, {3, 4}});
NDArray invA = LinAlg.inv(A);

// 行列式
double det = LinAlg.det(A);            // -2.0

// 线性方程组 Ax = b
NDArray b = NDArray.array(new double[]{5, 11});
NDArray x = LinAlg.solve(A, b);        // [1.0, 2.0]

// SVD 分解
NDArray[] svd = LinAlg.svd(A);          // {U, Sigma, Vt}
NDArray U = svd[0], Sigma = svd[1], Vt = svd[2];

// 特征值分解
NDArray[] eig = LinAlg.eig(A);          // {eigenvalues, eigenvectors}

// QR 分解
NDArray[] qr = LinAlg.qr(A);            // {Q, R}

// LU 分解
NDArray[] lu = LinAlg.lu(A);            // {L, U}

// Cholesky 分解（正定矩阵）
NDArray L = LinAlg.cholesky(posDefMatrix);

// 最小二乘解
NDArray lstsq = LinAlg.lstsq(A, b);

// FFT / IFFT
NDArray freq = LinAlg.fft(signal);
NDArray back = LinAlg.ifft(freq);

// 范数和迹
double norm  = LinAlg.norm(A);
double trace = LinAlg.trace(A);
```

---

### 🎲 Random — 随机数生成

**Mersenne Twister (MT19977)** 实现，支持多种分布。

```java
Random.setSeed(42);

// 连续分布
NDArray u  = Random.uniform(0, 1, 1000);      // 均匀分布
NDArray n  = Random.normal(0, 1, 1000);        // 正态分布
NDArray ex = Random.exponential(1.0, 1000);    // 指数分布
NDArray ga = Random.gamma(2.0, 1.0, 1000);    // Gamma 分布

// 离散分布
NDArray bi = Random.binomial(10, 0.5, 1000);  // 二项分布
NDArray po = Random.poisson(5.0, 1000);        // Poisson 分布

// 快捷创建
NDArray mat = Random.uniform(3, 4);            // 3×4 随机矩阵
NDArray vec = Random.normal(5, 1, 100);        // 均值5标准差1

// 整数与采样
NDArray ri = Random.randint(0, 100, 50);       // 50个0-100随机整数
NDArray ch = Random.choice(data, 10);           // 从data中随机选10个
int[] perm = Random.shuffle(100);              // 0-99 随机排列
```

---

### 📉 Stats — 统计分析

```java
// 描述统计
double skew = DescriptiveStats.skewness(data);
double kurt = DescriptiveStats.kurtosis(data);
StatsSummary summary = DescriptiveStats.summary(data);

// 概率分布
Distribution norm = new NormalDistribution(0, 1);
double pdf = norm.pdf(1.0);
double cdf = norm.cdf(1.0);            // 0.8413
double q   = norm.quantile(0.95);       // 1.6449

// 假设检验
TestResult ttest = TTest.twoSampleTTest(group1, group2);
System.out.println("p值: " + ttest.pValue);
System.out.println("显著: " + ttest.isSignificant(0.05));

TestResult chi2 = ChiSquaredTest.independence(observed);

// 相关性分析
double pearson  = Correlation.pearson(x, y);
double spearman = Correlation.spearman(x, y);   // 秩相关
double kendall  = Correlation.kendall(x, y);    // Kendall tau-b

// 回归分析
LinearRegression lr = new LinearRegression();
lr.fit(x, y);
double r2     = lr.rSquared();
double pred   = lr.predict(3.5);
double[] coef = lr.coefficients();
```

---

### 🤖 ML — 机器学习

**从零实现**，涵盖分类、回归、聚类、降维、预处理。

```java
// === 分类 ===
// 逻辑回归
LogisticRegression lr = new LogisticRegression(0.01, 1000, 0.01);
lr.fit(X_train, y_train);
NDArray preds = lr.predict(X_test);

// KNN
KNearestNeighbors knn = new KNearestNeighbors(5);
knn.fit(X_train, y_train);
NDArray preds = knn.predict(X_test);

// 决策树
DecisionTree tree = new DecisionTree(10, 2);
tree.fit(X_train, y_train);

// 随机森林
RandomForest forest = new RandomForest(100, 5, 10, 2);
forest.fit(X_train, y_train);

// === 回归 ===
RidgeRegression ridge = new RidgeRegression(1.0);
ridge.fit(X_train, y_train);
double[] predictions = ridge.predict(X_test);

LassoRegression lasso = new LassoRegression(0.1);
lasso.fit(X_train, y_train);

// === 聚类 ===
KMeans kmeans = KMeans.builder()
    .k(3)
    .maxIterations(100)
    .initStrategy("kmeans++")
    .build();
kmeans.fit(data);
int[] labels = kmeans.getLabels();
NDArray centroids = kmeans.getCentroids();

DBSCAN dbscan = new DBSCAN(0.5, 5);
dbscan.fit(data);
int[] clusterLabels = dbscan.getLabels(); // -1 = 噪声

// === 降维 ===
PCA pca = new PCA(2);
pca.fit(X);
NDArray X_reduced = pca.transform(X);    // 降到2维

// === 预处理 ===
NDArray scaled = Scaler.standardScale(X);  // Z-score 标准化
NDArray minmax = Scaler.minMaxScale(X);    // Min-Max 归一化
NDArray robust = Scaler.robustScale(X);    // 稳健标准化

int[] encoded = Encoder.labelEncode(categories);      // 标签编码
NDArray onehot = Encoder.oneHotEncode(categories, 5); // 独热编码

// === 评估 ===
double acc     = Metrics.accuracy(y_true, y_pred);
double f1      = Metrics.f1Score(y_true, y_pred);
double roc     = Metrics.rocAuc(y_true, y_scores);
double mse     = Metrics.mse(y_true, y_pred);
double r2      = Metrics.r2(y_true, y_pred);
int[][] matrix = Metrics.confusionMatrix(y_true, y_pred);
```

---

### 📁 IO — 数据读写

```java
// CSV 读写（JNI 加速 + Java 双模式自动切换）
DataFrame df = CsvReader.readCsv("data.csv", true);
CsvWriter.writeCsv(df, "output.csv", ',', true);
CsvWriter.toHtmlFile(df, "report.html");

// MatrixMarket 格式（稀疏矩阵）
NDArray sparse = MatrixMarketReader.readMtx("matrix.mtx");

// HTML 导出（内联 CSS，可直接浏览器打开）
String html = CsvWriter.toHtml(df);
```

---

## 编译与构建

### 前置条件

- **JDK 11+**
- **Maven 3.6+**
- **64 位 GCC**（编译 C 原生库，可选）

### 编译 C 原生库

```bash
# Windows（推荐 LLVM-MinGW）
build_native.bat

# 或手动编译
gcc -shared -O2 -fPIC -o lib/jdatakit.dll \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/win32" -I"src/main/native" \
  src/main/native/*.c -lm

# Linux
gcc -shared -O2 -fPIC -o lib/libjdatakit.so \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"src/main/native" \
  src/main/native/*.c -lm

# macOS
gcc -shared -O2 -fPIC -o lib/libjdatakit.dylib \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" -I"src/main/native" \
  src/main/native/*.c -lm
```

> **注意：** 如果没有编译 C 原生库，NDArray 会自动降级为纯 Java 模式（PureJavaNDArray），功能完整但性能较低。其他模块（DataFrame、Plot、Stats、ML）完全使用 Java 实现，不受影响。

### 构建与测试

```bash
mvn clean compile    # 编译
mvn test             # 运行全部 41 项测试
mvn package          # 打包 JAR
```

### 运行示例

```bash
mvn exec:java -Dexec.mainClass="com.jdatakit.Demo"
```

---

## 项目架构

```
JDataKit/
├── src/main/java/com/jdatakit/
│   │
│   ├── ndarray/          ──── 🔢 NDArray 引擎
│   │   ├── NDArray.java          核心 N 维数组（JNI 桥接）
│   │   ├── PureJavaNDArray.java  纯 Java 降级实现
│   │   ├── NDMath.java           静态数学函数门面
│   │   ├── Shape.java            形状描述
│   │   ├── DType.java            数据类型枚举
│   │   └── NDIndex.java          索引工具
│   │
│   ├── dataframe/        ──── 📊 数据处理
│   │   ├── DataFrame.java        数据框（列式存储）
│   │   ├── Series.java           一维带标签序列
│   │   ├── GroupBy.java          分组聚合引擎
│   │   └── DataReader.java       IO 门面
│   │
│   ├── plot/             ──── 📈 可视化
│   │   ├── Figure.java           图形容器 + subplot
│   │   ├── Axes.java             Java2D 渲染引擎
│   │   ├── PngRenderer.java      ImageIO 封装
│   │   ├── colormap/             预定义色板
│   │   ├── style/                样式系统
│   │   └── chart/                图表类型枚举
│   │
│   ├── linalg/           ──── 📐 线性代数
│   │   └── LinAlg.java           矩阵分解/求解门面
│   │
│   ├── random/           ──── 🎲 随机数
│   │   └── Random.java           分布采样门面
│   │
│   ├── stats/            ──── 📉 统计分析
│   │   ├── DescriptiveStats.java 描述统计
│   │   ├── Correlation.java      相关性分析
│   │   ├── distribution/         概率分布（6种）
│   │   ├── regression/           回归分析
│   │   └── test/                 假设检验
│   │
│   ├── ml/               ──── 🤖 机器学习
│   │   ├── classification/       分类（LR/KNN/DT/RF）
│   │   ├── regression/           回归（OLS/Ridge/Lasso）
│   │   ├── clustering/           聚类（KMeans/DBSCAN）
│   │   ├── decomposition/        降维（PCA/SVD）
│   │   ├── preprocessing/        预处理（Scaler/Encoder）
│   │   └── Metrics.java          评估指标
│   │
│   ├── compute/          ──── ⚙️ 表达式引擎
│   │   ├── Expression.java       AST 节点
│   │   ├── ExpressionParser.java 递归下降解析器
│   │   └── ChunkedArray.java     分块数组
│   │
│   ├── core/             ──── 🏗️ 基础设施
│   │   ├── ArrayMath.java        纯 Java 数学运算
│   │   ├── BroadcastEngine.java  广播机制
│   │   ├── IndexingEngine.java   索引引擎
│   │   ├── shape/                形状/步长工具
│   │   └── type/                 类型系统
│   │
│   ├── util/             ──── 🔧 工具类
│   │   ├── TablePrinter.java     表格打印器（中文支持）
│   │   ├── Formatting.java       数字/进度条格式化
│   │   ├── MathUtil.java         组合数学/特殊函数
│   │   ├── ArrayUtil.java        数组工具
│   │   ├── LRUCache.java         LRU 缓存
│   │   └── Pair/Tuple3.java      元组
│   │
│   ├── io/               ──── 📁 文件 IO
│   │   ├── CsvReader.java        CSV 读取
│   │   ├── CsvWriter.java        CSV/HTML 写入
│   │   └── MatrixMarketReader.java MTX 格式
│   │
│   ├── NativeLoader.java ──── 🔌 DLL 自动加载器
│   └── Demo.java         ──── 🎬 完整功能演示
│
├── src/main/native/      ──── 🦾 C 计算引擎
│   ├── jdatakit_core.h           头文件（NDArray 结构体）
│   ├── ndarray_core.c            数组创建/广播/运算
│   ├── math_ops.c                数学函数/统计/比较
│   ├── linalg_core.c             线性代数（LU/QR/SVD/特征值）
│   ├── fft_core.c                快速傅里叶变换
│   ├── random_core.c             Mersenne Twister 随机数
│   ├── sort_core.c               快速排序
│   ├── csv_parser.c              CSV 解析器
│   ├── png_encoder.c             PNG 编码器（纯 C）
│   └── jni_bridge.c              JNI 桥接层
│
├── src/test/java/        ──── ✅ 测试（41 项）
│   ├── ndarray/NDArrayTest.java
│   ├── dataframe/DataFrameTest.java
│   ├── linalg/LinAlgTest.java
│   └── plot/PlotTest.java
│
├── pom.xml               Maven 配置
├── build_native.bat      C 编译脚本
└── .gitignore
```

---

## 设计模式

| 模式 | 应用场景 |
|------|----------|
| **Builder** | `KMeans.builder()`, `PlotStyle.builder()` |
| **Strategy** | 分布接口 `Distribution`，聚类初始化策略 |
| **Factory** | `NDArray.zeros/ones/eye/full` 静态工厂 |
| **Immutable** | `Shape`, `Pair`, `Tuple3`, `PlotStyle` |
| **AutoCloseable** | `NDArray` 支持 try-with-resources 自动释放 |
| **Handle 机制** | JNI 侧通过 `long handle` 管理 C 内存，Java 不直接操作指针 |
| **降级策略** | 无原生库时自动切换到 `PureJavaNDArray` |
| **门面模式** | `NDMath`, `LinAlg`, `Random` 统一静态入口 |

---

## 代码规模

| 模块 | 文件数 | 代码行数 |
|------|--------|----------|
| NDArray 引擎 | 7 | ~2,400 |
| DataFrame / Series | 4 | ~2,700 |
| 绘图引擎 | 7 | ~1,500 |
| 线性代数 | 2 | ~700 |
| 机器学习 | 14 | ~2,800 |
| 统计分析 | 10 | ~1,800 |
| 随机数 | 2 | ~700 |
| 表达式引擎 | 3 | ~450 |
| 基础设施 | 8 | ~1,200 |
| 工具类 | 7 | ~900 |
| IO | 4 | ~500 |
| C 原生引擎 | 10 | ~2,900 |
| 测试 | 4 | ~900 |
| **合计** | **90** | **~26,300** |

---

## 许可证

[Apache License 2.0](LICENSE)

---

<div align="center">

**JDataKit** — 让 Java 也能做数据科学

</div>
