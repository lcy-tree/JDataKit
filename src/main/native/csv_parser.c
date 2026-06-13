/** @file csv_parser.c @brief CSV文件解析器，支持自定义分隔符、表头和缺失值处理 @author JDataKit */
#include "jdatakit_core.h"
#include <ctype.h>

/* =============== CSV Parser =============== */

/** @brief 解析CSV文件为列式存储的CsvData结构体 */
CsvData* csv_parse(const char* filepath, char delimiter, int has_header) {
    FILE* f = fopen(filepath, "r");
    if (!f) return NULL;

    /* Read entire file into memory */
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buffer = (char*)malloc(fsize + 1);
    if (!buffer) { fclose(f); return NULL; }
    fread(buffer, 1, fsize, f);
    buffer[fsize] = '\0';
    fclose(f);

    /* Count rows and columns */
    int n_rows = 0, n_cols = 1;
    int first_line = 1;
    for (long i = 0; i < fsize; i++) {
        if (buffer[i] == '\n') {
            n_rows++;
            first_line = 0;
        } else if (buffer[i] == delimiter && first_line) {
            n_cols++;
        }
    }
    if (fsize > 0 && buffer[fsize - 1] != '\n') n_rows++;

    int data_rows = has_header ? n_rows - 1 : n_rows;
    if (data_rows <= 0) { free(buffer); return NULL; }

    CsvData* csv = (CsvData*)malloc(sizeof(CsvData));
    if (!csv) { free(buffer); return NULL; }
    csv->n_rows = data_rows;
    csv->n_cols = n_cols;
    csv->has_header = has_header;
    csv->headers = NULL;
    csv->data = (double**)malloc(n_cols * sizeof(double*));
    if (!csv->data) { free(csv); free(buffer); return NULL; }
    for (int c = 0; c < n_cols; c++) {
        csv->data[c] = (double*)calloc(data_rows, sizeof(double));
    }

    /* Parse header if present */
    char* line = buffer;
    if (has_header) {
        csv->headers = (char**)malloc(n_cols * sizeof(char*));
        for (int c = 0; c < n_cols; c++) {
            char* start = line;
            while (*line && *line != delimiter && *line != '\n' && *line != '\r') line++;
            int len = (int)(line - start);
            csv->headers[c] = (char*)malloc(len + 1);
            memcpy(csv->headers[c], start, len);
            csv->headers[c][len] = '\0';
            if (*line == delimiter) line++;
        }
        while (*line == '\n' || *line == '\r') line++;
    }

    /* Parse data rows */
    int row = 0;
    while (row < data_rows && *line) {
        for (int c = 0; c < n_cols; c++) {
            char* start = line;
            while (*line && *line != delimiter && *line != '\n' && *line != '\r') line++;
            int len = (int)(line - start);
            if (len > 0) {
                char tmp = *line;
                *line = '\0';
                csv->data[c][row] = strtod(start, NULL);
                *line = tmp;
            } else {
                csv->data[c][row] = NAN; /* empty = NaN */
            }
            if (*line == delimiter) line++;
        }
        while (*line == '\n' || *line == '\r') line++;
        row++;
    }

    free(buffer);
    return csv;
}

/** @brief 释放CsvData及其所有分配的内存 */
void csv_free(CsvData* csv) {
    if (!csv) return;
    if (csv->data) {
        for (int c = 0; c < csv->n_cols; c++) free(csv->data[c]);
        free(csv->data);
    }
    if (csv->headers) {
        for (int c = 0; c < csv->n_cols; c++) free(csv->headers[c]);
        free(csv->headers);
    }
    free(csv);
}
