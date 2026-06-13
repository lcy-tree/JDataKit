/** @file png_encoder.c @brief PNG图片编码器，零外部依赖实现PNG和BMP编码 @author JDataKit */
#include "jdatakit_core.h"
#include <stdio.h>

/* =============== Minimal PNG Encoder (no external dependencies) =============== */

/* CRC32 table */
static unsigned int crc_table[256];
static int crc_table_computed = 0;

/** @brief 生成CRC32查找表 */
static void make_crc_table(void) {
    for (unsigned int n = 0; n < 256; n++) {
        unsigned int c = n;
        for (int k = 0; k < 8; k++) {
            if (c & 1) c = 0xedb88320U ^ (c >> 1);
            else c = c >> 1;
        }
        crc_table[n] = c;
    }
    crc_table_computed = 1;
}

/** @brief 计算数据的CRC32校验和 */
static unsigned int crc32(const unsigned char* buf, int len) {
    if (!crc_table_computed) make_crc_table();
    unsigned int c = 0xffffffffU;
    for (int i = 0; i < len; i++) c = crc_table[(c ^ buf[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffU;
}

/* Adler-32 checksum for zlib */
/** @brief 计算Adler-32校验和，用于zlib数据完整性验证 */
static unsigned int adler32(const unsigned char* data, int len) {
    unsigned int a = 1, b = 0;
    for (int i = 0; i < len; i++) {
        a = (a + data[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

/* Write big-endian 32-bit */
/** @brief 向文件写入大端序32位整数 */
static void write_be32(FILE* f, unsigned int val) {
    unsigned char buf[4];
    buf[0] = (val >> 24) & 0xff;
    buf[1] = (val >> 16) & 0xff;
    buf[2] = (val >> 8) & 0xff;
    buf[3] = val & 0xff;
    fwrite(buf, 1, 4, f);
}

/* Write big-endian 16-bit */
/** @brief 向文件写入大端序16位整数 */
static void write_be16(FILE* f, unsigned short val) {
    unsigned char buf[2];
    buf[0] = (val >> 8) & 0xff;
    buf[1] = val & 0xff;
    fwrite(buf, 1, 2, f);
}

/* Write PNG chunk */
/** @brief 写入PNG数据块（类型+数据+CRC32校验） */
static void write_chunk(FILE* f, const char* type, const unsigned char* data, int len) {
    write_be32(f, (unsigned int)len);
    /* CRC includes type + data */
    unsigned char* buf = (unsigned char*)malloc(4 + len);
    memcpy(buf, type, 4);
    if (len > 0) memcpy(buf + 4, data, len);
    unsigned int crc = crc32(buf, 4 + len);
    free(buf);
    fwrite(type, 1, 4, f);
    if (len > 0) fwrite(data, 1, len, f);
    write_be32(f, crc);
}

/* Store-only deflate (no compression, simplest implementation) */
/** @brief 仅存储模式的deflate压缩（无压缩，最简实现） */
static int deflate_store(const unsigned char* data, int len, unsigned char* out, int out_size) {
    int pos = 0;
    /* zlib header: CMF=0x78 (deflate, window=32768), FLG=0x01 */
    out[pos++] = 0x78;
    out[pos++] = 0x01;

    /* Break into deflate blocks of max 65535 bytes */
    int remaining = len;
    int offset = 0;
    while (remaining > 0) {
        int block_size = remaining > 65535 ? 65535 : remaining;
        int is_final = (remaining <= 65535) ? 1 : 0;

        /* BFINAL + BTYPE=00 (no compression) */
        out[pos++] = is_final ? 0x01 : 0x00;
        /* LEN (little-endian) */
        out[pos++] = block_size & 0xff;
        out[pos++] = (block_size >> 8) & 0xff;
        /* NLEN (one's complement of LEN) */
        out[pos++] = (~block_size) & 0xff;
        out[pos++] = ((~block_size) >> 8) & 0xff;
        /* Literal data */
        memcpy(out + pos, data + offset, block_size);
        pos += block_size;
        offset += block_size;
        remaining -= block_size;
    }

    /* Adler-32 checksum (big-endian) */
    unsigned int adler = adler32(data, len);
    out[pos++] = (adler >> 24) & 0xff;
    out[pos++] = (adler >> 16) & 0xff;
    out[pos++] = (adler >> 8) & 0xff;
    out[pos++] = adler & 0xff;

    return pos;
}

/** @brief 将RGBA像素数据编码为PNG文件 */
int png_encode(const unsigned char* rgba, int width, int height, const char* filepath) {
    FILE* f = fopen(filepath, "wb");
    if (!f) return -1;

    /* PNG signature */
    unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);

    /* IHDR chunk */
    unsigned char ihdr[13];
    ihdr[0] = (width >> 24) & 0xff; ihdr[1] = (width >> 16) & 0xff;
    ihdr[2] = (width >> 8) & 0xff;  ihdr[3] = width & 0xff;
    ihdr[4] = (height >> 24) & 0xff; ihdr[5] = (height >> 16) & 0xff;
    ihdr[6] = (height >> 8) & 0xff;  ihdr[7] = height & 0xff;
    ihdr[8] = 8;    /* bit depth */
    ihdr[9] = 6;    /* color type: RGBA */
    ihdr[10] = 0;   /* compression: deflate */
    ihdr[11] = 0;   /* filter: adaptive */
    ihdr[12] = 0;   /* interlace: none */
    write_chunk(f, "IHDR", ihdr, 13);

    /* IDAT chunk: filter each row with "None" filter, then deflate */
    int raw_size = height * (1 + width * 4); /* 1 byte filter + RGBA per pixel per row */
    unsigned char* raw = (unsigned char*)malloc(raw_size);
    if (!raw) { fclose(f); return -1; }

    int pos = 0;
    for (int y = 0; y < height; y++) {
        raw[pos++] = 0; /* filter: None */
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * 4;
            raw[pos++] = rgba[idx];     /* R */
            raw[pos++] = rgba[idx + 1]; /* G */
            raw[pos++] = rgba[idx + 2]; /* B */
            raw[pos++] = rgba[idx + 3]; /* A */
        }
    }

    /* deflate (store mode) */
    int max_deflate = raw_size + raw_size / 65536 * 5 + 10;
    unsigned char* deflated = (unsigned char*)malloc(max_deflate);
    if (!deflated) { free(raw); fclose(f); return -1; }
    int deflated_len = deflate_store(raw, raw_size, deflated, max_deflate);
    free(raw);

    write_chunk(f, "IDAT", deflated, deflated_len);
    free(deflated);

    /* IEND chunk */
    write_chunk(f, "IEND", NULL, 0);

    fclose(f);
    return 0;
}

/* =============== BMP Encoder (fallback, simpler) =============== */

/** @brief 将RGBA像素数据编码为BMP文件（备用，更简单） */
int bmp_encode(const unsigned char* rgba, int width, int height, const char* filepath) {
    FILE* f = fopen(filepath, "wb");
    if (!f) return -1;

    int row_size = (width * 3 + 3) & ~3; /* align to 4 bytes */
    int pixel_data_size = row_size * height;
    int file_size = 54 + pixel_data_size;

    /* BMP file header */
    unsigned char header[54] = {0};
    header[0] = 'B'; header[1] = 'M';
    *(int*)(header + 2) = file_size;
    *(int*)(header + 10) = 54; /* offset to pixel data */
    *(int*)(header + 14) = 40; /* DIB header size */
    *(int*)(header + 18) = width;
    *(int*)(header + 22) = height;
    *(short*)(header + 26) = 1;  /* planes */
    *(short*)(header + 28) = 24; /* bits per pixel */
    fwrite(header, 1, 54, f);

    /* pixel data (bottom-up) */
    unsigned char* row = (unsigned char*)calloc(row_size, 1);
    for (int y = height - 1; y >= 0; y--) {
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * 4;
            row[x * 3]     = rgba[idx + 2]; /* B */
            row[x * 3 + 1] = rgba[idx + 1]; /* G */
            row[x * 3 + 2] = rgba[idx];     /* R */
        }
        fwrite(row, 1, row_size, f);
    }
    free(row);
    fclose(f);
    return 0;
}
