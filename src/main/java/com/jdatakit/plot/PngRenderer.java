/**
 * 文件名：PngRenderer.java
 * 项目名：JDataKit
 * 描述：图像文件渲染器，使用 javax.imageio.ImageIO 进行 PNG/JPEG/BMP 编码。
 *       纯 Java 实现，无需原生库，支持高质量压缩输出。
 *
 * @author JDataKit
 */
package com.jdatakit.plot;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;

/**
 * 图像文件渲染器，将 BufferedImage 导出为多种格式。
 * <p>
 * 使用 JDK 内置的 {@link ImageIO} 进行编码，完全不依赖原生库（JNI）。
 * 支持的格式：
 * <ul>
 *   <li><b>PNG</b> — 无损压缩，推荐用于图表</li>
 *   <li><b>JPEG</b> — 有损压缩，文件更小</li>
 *   <li><b>BMP</b> — 无压缩位图</li>
 * </ul>
 */
public class PngRenderer {

    /**
     * 将 BufferedImage 保存为图片文件。
     * <p>
     * 根据文件扩展名自动选择格式：
     * .png → PNG, .jpg/.jpeg → JPEG, .bmp → BMP。
     *
     * @param image  BufferedImage 对象
     * @param path   输出文件路径
     * @throws RuntimeException 如果保存失败
     */
    public static void save(BufferedImage image, String path) {
        String format = "png";
        if (path.endsWith(".jpg") || path.endsWith(".jpeg")) format = "jpg";
        else if (path.endsWith(".bmp")) format = "bmp";
        try {
            ImageIO.write(image, format, new File(path));
        } catch (IOException e) {
            throw new RuntimeException("保存图片失败: " + path, e);
        }
    }

    /**
     * 将 BufferedImage 保存为指定格式。
     *
     * @param image  BufferedImage 对象
     * @param path   输出文件路径
     * @param format 格式名称（"png", "jpg", "bmp"）
     * @throws RuntimeException 如果保存失败
     */
    public static void save(BufferedImage image, String path, String format) {
        try {
            ImageIO.write(image, format, new File(path));
        } catch (IOException e) {
            throw new RuntimeException("保存图片失败: " + path, e);
        }
    }
}
