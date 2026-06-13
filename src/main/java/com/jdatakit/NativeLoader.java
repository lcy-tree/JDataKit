package com.jdatakit;

import java.io.File;
import java.io.InputStream;
import java.io.FileOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * NativeLoader.java — 本地库加载器
 * <p>
 * 所属项目：JDataKit
 * <p>
 * 描述：负责在运行时自动定位并加载 JDataKit 的本地原生库（JNI 库）。
 * 加载策略按优先级如下：
 * <ol>
 *   <li>从 {@code java.library.path} 系统属性指定的路径加载</li>
 *   <li>从 classpath 中的 {@code /native/} 资源目录加载（适用于 JAR 分发场景）</li>
 *   <li>从项目常见目录（lib/、target/classes/native/、项目根目录）加载</li>
 * </ol>
 * 该类使用双重检查锁定（Double-Checked Locking）模式确保线程安全且只加载一次。
 * </p>
 *
 * @author JDataKit
 */
public class NativeLoader {

    /** 原生库是否已成功加载的标志位 */
    private static boolean loaded = false;

    /** 用于同步加载的锁对象，确保多线程环境下只加载一次 */
    private static final Object lock = new Object();

    /**
     * 确保 JDataKit 原生库已加载。如果尚未加载则执行加载操作。
     * <p>
     * 该方法采用双重检查锁定模式（DCL），在首次调用时加载原生库，
     * 后续调用直接返回，无锁开销。NDArray 等核心类的静态初始化块中会调用此方法。
     * </p>
     *
     * @throws RuntimeException 如果原生库加载失败（找不到库文件或格式不兼容）
     */
    public static void ensureLoaded() {
        // 第一次检查（无锁），避免已加载时的同步开销
        if (loaded) return;
        synchronized (lock) {
            // 第二次检查（有锁），防止多线程重复加载
            if (loaded) return;
            try {
                loadNativeLibrary();
                loaded = true;
            } catch (Exception e) {
                throw new RuntimeException("Failed to load JDataKit native library. " +
                    "Please ensure the native library (jdatakit.dll / libjdatakit.so) " +
                    "is in java.library.path or in the resources/native/ directory.", e);
            }
        }
    }

    /**
     * 尝试按多种策略加载本地原生库。
     * <p>
     * 加载顺序：
     * <ol>
     *   <li>尝试 {@link System#loadLibrary(String)} — 从 {@code java.library.path} 加载</li>
     *   <li>尝试从 classpath 资源 {@code /native/} 目录提取并加载</li>
     *   <li>尝试从项目文件系统的常见路径加载</li>
     * </ol>
     * </p>
     *
     * @throws Exception 如果所有加载策略均失败
     */
    private static void loadNativeLibrary() throws Exception {
        // 策略 1：尝试从 java.library.path 加载
        try {
            System.loadLibrary("jdatakit");
            return;
        } catch (UnsatisfiedLinkError ignored) {
            // 未在 java.library.path 中找到，继续尝试其他策略
        }

        // 策略 2：尝试从 classpath 资源目录加载（适用于 JAR 包内嵌原生库的场景）
        // 根据操作系统确定原生库文件名
        String os = System.getProperty("os.name").toLowerCase();
        String libName;
        if (os.contains("win")) {
            libName = "jdatakit.dll";           // Windows 平台
        } else if (os.contains("mac")) {
            libName = "libjdatakit.dylib";      // macOS 平台
        } else {
            libName = "libjdatakit.so";         // Linux/Unix 平台
        }

        // 尝试从 classpath 中的 /native/ 资源目录读取
        String resourcePath = "/native/" + libName;
        try (InputStream is = NativeLoader.class.getResourceAsStream(resourcePath)) {
            if (is != null) {
                // 创建临时目录，用于存放从 JAR 中提取的原生库文件
                Path tempDir = Files.createTempDirectory("jdatakit-");
                tempDir.toFile().deleteOnExit();    // JVM 退出时自动删除临时目录
                Path libPath = tempDir.resolve(libName);
                libPath.toFile().deleteOnExit();     // JVM 退出时自动删除临时文件

                // 将原生库从 classpath 资源流拷贝到临时文件
                try (FileOutputStream fos = new FileOutputStream(libPath.toFile())) {
                    byte[] buf = new byte[8192];    // 8KB 缓冲区
                    int n;
                    while ((n = is.read(buf)) != -1) fos.write(buf, 0, n);
                }

                // 从临时文件路径加载原生库
                System.load(libPath.toAbsolutePath().toString());
                return;
            }
        }

        // 策略 3：尝试从项目文件系统的常见路径加载
        String[] searchPaths = {
            System.getProperty("user.dir") + "/lib/" + libName,                         // lib/ 目录
            System.getProperty("user.dir") + "/target/classes/native/" + libName,        // Maven 编译输出
            System.getProperty("user.dir") + "/" + libName,                              // 项目根目录
        };
        for (String path : searchPaths) {
            File f = new File(path);
            if (f.exists()) {
                System.load(f.getAbsolutePath());
                return;
            }
        }

        // 所有策略均失败，抛出异常
        throw new UnsatisfiedLinkError("Cannot find native library: " + libName);
    }
}
