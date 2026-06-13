/** @file random_core.c @brief Mersenne Twister随机数生成器，支持多种概率分布 @author JDataKit */
#include "jdatakit_core.h"

/* =============== Mersenne Twister PRNG =============== */

#define MT_N 624
#define MT_M 397
#define MT_MATRIX_A 0x9908b0dfUL
#define MT_UPPER_MASK 0x80000000UL
#define MT_LOWER_MASK 0x7fffffffUL

static unsigned long mt[MT_N];
static int mt_index = MT_N + 1;

/** @brief 用种子初始化Mersenne Twister状态数组 */
static void mt_init(unsigned long seed) {
    mt[0] = seed & 0xffffffffUL;
    for (mt_index = 1; mt_index < MT_N; mt_index++) {
        mt[mt_index] = (1812433253UL * (mt[mt_index - 1] ^ (mt[mt_index - 1] >> 30)) + mt_index);
        mt[mt_index] &= 0xffffffffUL;
    }
}

/** @brief 生成下一批624个随机数到状态数组 */
static void mt_generate(void) {
    static const unsigned long mag01[2] = {0x0UL, MT_MATRIX_A};
    int kk;
    for (kk = 0; kk < MT_N - MT_M; kk++) {
        unsigned long y = (mt[kk] & MT_UPPER_MASK) | (mt[kk + 1] & MT_LOWER_MASK);
        mt[kk] = mt[kk + MT_M] ^ (y >> 1) ^ mag01[y & 0x1UL];
    }
    for (; kk < MT_N - 1; kk++) {
        unsigned long y = (mt[kk] & MT_UPPER_MASK) | (mt[kk + 1] & MT_LOWER_MASK);
        mt[kk] = mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
    }
    unsigned long y = (mt[MT_N - 1] & MT_UPPER_MASK) | (mt[0] & MT_LOWER_MASK);
    mt[MT_N - 1] = mt[MT_M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
    mt_index = 0;
}

/** @brief 取出下一个随机数并进行tempering变换 */
static unsigned long mt_next(void) {
    if (mt_index >= MT_N) mt_generate();
    unsigned long y = mt[mt_index++];
    /* Tempering */
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

/* =============== Public API =============== */

/** @brief 设置随机数种子 */
void rand_set_seed(unsigned long seed) {
    mt_init(seed);
}

/** @brief 生成[0,1)区间的均匀分布双精度浮点数 */
static double mt_uniform_double(void) {
    return (double)(mt_next() >> 11) / 9007199254740992.0; /* 2^53 */
}

/** @brief 生成[low, high)区间的均匀分布随机数 */
double rand_uniform(double low, double high) {
    if (mt_index > MT_N) mt_init(5489UL); /* default seed */
    return low + (high - low) * mt_uniform_double();
}

/** @brief 使用Box-Muller变换生成正态分布随机数 */
double rand_normal(double mean, double std) {
    if (mt_index > MT_N) mt_init(5489UL);
    /* Box-Muller transform */
    double u1 = mt_uniform_double();
    double u2 = mt_uniform_double();
    if (u1 < 1e-15) u1 = 1e-15;
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return mean + std * z;
}

/** @brief 生成二项分布随机数 */
int rand_binomial(int n, double p) {
    if (mt_index > MT_N) mt_init(5489UL);
    int successes = 0;
    for (int i = 0; i < n; i++) {
        if (mt_uniform_double() < p) successes++;
    }
    return successes;
}

/** @brief 生成泊松分布随机数 */
int rand_poisson(double lambda) {
    if (mt_index > MT_N) mt_init(5489UL);
    double L = exp(-lambda);
    int k = 0;
    double prod = 1.0;
    do {
        k++;
        prod *= mt_uniform_double();
    } while (prod > L);
    return k - 1;
}

/** @brief 生成指数分布随机数 */
double rand_exponential(double lambda) {
    if (mt_index > MT_N) mt_init(5489UL);
    double u = mt_uniform_double();
    if (u < 1e-15) u = 1e-15;
    return -log(u) / lambda;
}

/** @brief 使用Marsaglia-Tsang方法生成伽马分布随机数 */
double rand_gamma(double alpha, double beta) {
    if (mt_index > MT_N) mt_init(5489UL);
    /* Marsaglia and Tsang's method for alpha >= 1 */
    if (alpha < 1.0) {
        return rand_gamma(alpha + 1.0, beta) * pow(mt_uniform_double(), 1.0 / alpha);
    }
    double d = alpha - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    while (1) {
        double x, v;
        do {
            x = rand_normal(0, 1);
            v = 1.0 + c * x;
        } while (v <= 0);
        v = v * v * v;
        double u = mt_uniform_double();
        if (u < 1.0 - 0.0331 * x * x * x * x) return d * v * beta;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v * beta;
    }
}

/** @brief 生成指定形状的均匀分布随机NDArray */
NDArray* rand_array_uniform(int ndim, const int* shape, double low, double high) {
    if (mt_index > MT_N) mt_init(5489UL);
    NDArray* arr = nd_create(ndim, shape);
    if (!arr) return NULL;
    for (int i = 0; i < arr->size; i++) arr->data[i] = rand_uniform(low, high);
    return arr;
}

/** @brief 生成指定形状的正态分布随机NDArray */
NDArray* rand_array_normal(int ndim, const int* shape, double mean, double std) {
    if (mt_index > MT_N) mt_init(5489UL);
    NDArray* arr = nd_create(ndim, shape);
    if (!arr) return NULL;
    for (int i = 0; i < arr->size; i++) arr->data[i] = rand_normal(mean, std);
    return arr;
}

/** @brief 从数组中随机有放回地抽取size个元素 */
NDArray* rand_choice(const NDArray* a, int size, int replace) {
    if (!a || a->size == 0 || size <= 0) return NULL;
    if (mt_index > MT_N) mt_init(5489UL);
    int shape1[1] = {size};
    NDArray* out = nd_create(1, shape1);
    if (!out) return NULL;
    for (int i = 0; i < size; i++) {
        int idx = (int)(mt_uniform_double() * a->size);
        if (idx >= a->size) idx = a->size - 1;
        out->data[i] = a->data[idx];
    }
    return out;
}
