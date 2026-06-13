/**
 * @file sort_core.c
 * @brief 排序算法模块——快速排序和argsort
 * @author JDataKit
 */
#include "jdatakit_core.h"

/* =============== 快速排序 =============== */

/**
 * @brief 快速排序（支持同时重排索引数组）
 *
 * 使用中间元素作为基准值（pivot），通过双指针分区实现原地排序。
 * 若传入 indices 数组非NULL，则同步对索引做相同交换操作（用于argsort）。
 *
 * @param arr     待排序的数据数组
 * @param indices 索引数组（可为NULL），与 arr 同步交换
 * @param left    排序区间的左边界
 * @param right   排序区间的右边界
 */
static void quicksort(double* arr, int* indices, int left, int right) {
    if (left >= right) return;                   /* 递归终止：区间长度 <= 1 */
    double pivot = arr[(left + right) / 2];      /* 选择中间元素作为基准值 */
    int i = left, j = right;
    while (i <= j) {
        while (arr[i] < pivot) i++;
        while (arr[j] > pivot) j--;
        if (i <= j) {
            double tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            if (indices) { int ti = indices[i]; indices[i] = indices[j]; indices[j] = ti; }
            i++; j--;
        }
    }
    if (left < j) quicksort(arr, indices, left, j);
    if (i < right) quicksort(arr, indices, i, right);
}

NDArray* nd_sort(const NDArray* a) {
    if (!a) return NULL;
    NDArray* out = nd_copy(a);
    if (!out) return NULL;
    quicksort(out->data, NULL, 0, out->size - 1);
    return out;
}

NDArray* nd_argsort(const NDArray* a) {
    if (!a) return NULL;
    int shape1[1] = {a->size};
    NDArray* out = nd_create(1, shape1);
    if (!out) return NULL;
    /* copy data and create index array */
    double* tmp = (double*)malloc(a->size * sizeof(double));
    int* indices = (int*)malloc(a->size * sizeof(int));
    if (!tmp || !indices) { free(tmp); free(indices); nd_free(out); return NULL; }
    memcpy(tmp, a->data, a->size * sizeof(double));
    for (int i = 0; i < a->size; i++) indices[i] = i;
    quicksort(tmp, indices, 0, a->size - 1);
    for (int i = 0; i < a->size; i++) out->data[i] = (double)indices[i];
    free(tmp); free(indices);
    return out;
}

void nd_sort_inplace(NDArray* a) {
    if (!a) return;
    quicksort(a->data, NULL, 0, a->size - 1);
}
