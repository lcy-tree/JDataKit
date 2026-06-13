# JDataKit - Java原生数据科学计算库

> 类似Python NumPy + Pandas + Matplotlib的纯Java数据科学计算库
> 核心计算引擎用C实现，通过JNI调用，完全不依赖外部库

## 项目结构

```
anotherNP/
├── pom.xml                           # Maven构建配置
├── build_native.bat                  # Windows编译脚本
├── lib/
│   └── jdatakit.dll                  # 编译后的本地库
├── src/
│   ├── main/
│   │   ├── java/com/jdatakit/
│   │   │   ├── NativeLoader.java     # DLL自动加载器
│   │   │   ├── Demo.java             # 完整功能演示
│   │   │   ├── ndarray/              # NumPy等价模块
│   │   │   │   ├── NDArray.java      # N维数组（核心类）
│   │   │   │   ├── Shape.java        # 形状描述
│   │   │   │   ├── DType.java        # 数据类型枚举
│   │   │   │   ├── NDIndex.java      # 索引工具
│   │   │   │   └── NDMath.java       # 数学函数库
│   │   │   ├── dataframe/            # Pandas等价模块
│   │   │   │   ├── DataFrame.java    # 数据框（核心类）
│   │   │   │   ├── Series.java       # 1D带标签序列
│   │   │   │   ├── GroupBy.java      # 分组聚合
│   │   │   │   └── DataReader.java   # 数据读写门面
│   │   │   ├── linalg/               # 线性代数模块
│   │   │   │   └── LinAlg.java       # inv/det/SVD/eigen/QR/LU/FFT
│   │   │   ├── random/               # 随机数模块
│   │   │   │   └── Random.java       # Mersenne Twister + 各种分布
│   │   │   ├── plot/                 # 绘图引擎
│   │   │   │   ├── Figure.java       # 图形容器（支持subplot）
│   │   │   │   ├── Axes.java         # 坐标轴+像素渲染
│   │   │   │   └── PngRenderer.java  # PNG编码
│   │   │   └── io/                   # 文件I/O
│   │   │       ├── CsvReader.java    # CSV读取（支持native加速）
│   │   │       ├── CsvWriter.java    # CSV/HTML写入
│   │   │       └── MatrixMarketReader.java
│   │   └── native/                   # C核心引擎（9个文件）
│   │       ├── jdatakit_core.h       # 核心头文件
│   │       ├── ndarray_core.c        # NDArray内存管理+运算
│   │       ├── math_ops.c            # 数学函数+reduction
│   │       ├── linalg_core.c         # 线性代数（SVD/eigen/QR/LU）
│   │       ├── fft_core.c            # FFT快速傅里叶变换
│   │       ├── random_core.c         # Mersenne Twister随机数
│   │       ├── sort_core.c           # 排序算法
│   │       ├── csv_parser.c          # CSV解析器
│   │       ├── png_encoder.c         # PNG图片编码（纯C）
│   │       └── jni_bridge.c          # JNI胶水层
│   └── test/java/com/jdatakit/
│       ├── ndarray/NDArrayTest.java
│       ├── dataframe/DataFrameTest.java
│       ├── linalg/LinAlgTest.java
│       └── plot/PlotTest.java
```

## 编译说明

### 1. 编译C本地库（需要64位GCC）

**Windows（MinGW-w64）：**
```bash
gcc -shared -O2 -fPIC \
  -o lib/jdatakit.dll \
  -I"$JAVA_HOME/include" \
  -I"$JAVA_HOME/include/win32" \
  -I"src/main/native" \
  src/main/native/ndarray_core.c \
  src/main/native/math_ops.c \
  src/main/native/linalg_core.c \
  src/main/native/fft_core.c \
  src/main/native/random_core.c \
  src/main/native/sort_core.c \
  src/main/native/csv_parser.c \
  src/main/native/png_encoder.c \
  src/main/native/jni_bridge.c \
  -lm
```

**Linux：**
```bash
gcc -shared -O2 -fPIC \
  -o lib/libjdatakit.so \
  -I"$JAVA_HOME/include" \
  -I"$JAVA_HOME/include/linux" \
  -I"src/main/native" \
  src/main/native/*.c -lm
```

**macOS：**
```bash
gcc -shared -O2 -fPIC \
  -o lib/libjdatakit.dylib \
  -I"$JAVA_HOME/include" \
  -I"$JAVA_HOME/include/darwin" \
  -I"src/main/native" \
  src/main/native/*.c -lm
```

### 2. 编译Java代码

```bash
mvn compile
```

### 3. 运行测试

```bash
mvn test
```

### 4. 运行Demo

```bash
mvn exec:java -Dexec.mainClass="com.jdatakit.Demo"
```

## 功能列表

### NDArray（类似NumPy ndarray）
- 创建：`array()`, `zeros()`, `ones()`, `arange()`, `linspace()`, `eye()`
- 运算：`add/sub/mul/div/pow/mod`（支持广播）
- 数学：`sin/cos/tan/exp/log/sqrt/abs/floor/ceil/sign/clip`
- 归约：`sum/mean/min/max/std/var/prod/argmin/argmax/median/percentile/cumsum/cumprod`
- 矩阵：`dot/matmul/transpose/reshape/flatten/sort/argsort`
- 比较：`eq/neq/gt/lt/gte/lte/where`

### DataFrame（类似Pandas DataFrame）
- 创建：`new DataFrame(names, data)`
- 访问：`col()`, `head()`, `tail()`, `select()`, `filter()`
- 统计：`describe()`, `corr()`, `groupBy().sum/mean/count/min/max/std()`
- 合并：`merge(on, how)`, `sortValues()`, `fillNa()`, `dropNa()`
- 导出：`toCsv()`, `toHtml()`, `show()`

### LinAlg（线性代数）
- `inv()`, `det()`, `solve()`, `norm()`, `trace()`
- `svd()`, `eig()`, `qr()`, `lu()`, `cholesky()`, `lstsq()`
- `fft()`, `ifft()`

### Random（随机数）
- 分布：`uniform()`, `normal()`, `binomial()`, `poisson()`, `exponential()`, `gamma()`
- 数组：`uniform(shape)`, `normal(shape)`, `randint()`, `choice()`, `shuffle()`

### Plot（类似Matplotlib）
- 图表：`plot()`, `bar()`, `scatter()`, `hist()`, `pie()`, `heatmap()`
- 设置：`setTitle()`, `setXLabel()`, `setYLabel()`, `setXlim()`, `setYlim()`, `legend()`
- 导出：`savefig("output.png")`
- 子图：`Figure(rows, cols)`, `subplot(row, col)`

### IO（文件读写）
- `CsvReader.readCsv(path)` - 快速CSV解析
- `CsvWriter.writeCsv(df, path)` - CSV导出
- `CsvWriter.toHtmlFile(df, path)` - HTML表格导出
- `MatrixMarketReader.readMtx(path)` - 矩阵市场格式

## 使用示例

```java
import com.jdatakit.ndarray.*;
import com.jdatakit.linalg.LinAlg;
import com.jdatakit.dataframe.*;
import com.jdatakit.random.Random;
import com.jdatakit.plot.*;

public class Example {
    public static void main(String[] args) {
        // NumPy风格
        NDArray a = NDArray.array(new double[][]{{1, 2}, {3, 4}});
        NDArray b = a.dot(a.transpose());
        System.out.println("Sum = " + b.sum());
        
        // Pandas风格
        DataFrame df = DataFrame.readCsv("data.csv");
        df.describe().show();
        df.filter("age", 30, true).sortValues("salary").show();
        
        // 线性代数
        NDArray[] svd = LinAlg.svd(a);
        NDArray x = LinAlg.solve(a, NDArray.array(new double[]{5, 11}));
        
        // 随机数
        Random.setSeed(42);
        NDArray rand = Random.normal(0, 1, 1000);
        
        // 绘图
        Figure fig = new Figure();
        Axes ax = fig.gca();
        ax.plot(xData, yData, "r", "sin(x)");
        ax.setTitle("My Plot");
        fig.savefig("plot.png");
    }
}
```

## 技术细节
- **C核心**：自研实现，不依赖BLAS/LAPACK等外部库
- **JNI桥接**：通过handle机制管理C内存，Java侧不直接操作指针
- **内存安全**：NDArray实现AutoCloseable，支持try-with-resources
- **PNG编码**：纯C实现的deflate压缩，不依赖libpng/zlib
- **Mersenne Twister**：高质量伪随机数生成器
- **FFT**：Cooley-Tukey radix-2算法
- **线性代数**：Gauss-Jordan求逆、Jacobi SVD、QR迭代特征值
