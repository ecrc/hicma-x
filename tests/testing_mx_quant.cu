/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file testing_mx_quant.cu
 * @brief Test of MXFP8 (hicma_parsec_mx.h) on one GPU, against a CPU reference
 *        that enumerates the values of the format:
 *          1. the parameters of the format;
 *          2. rounding by value (hicma_mx_quantize_GPU), entry by entry;
 *          3. no entry saturates, and the error of each entry is within half
 *             the spacing of the format at its magnitude.
 *        Needs no block-scaled tensor cores: runs on any CUDA GPU. The encode
 *        of the GEMMs and NVFP4 are tested by testing_mx_native.
 *
 * Usage: testing_mx_quant [seed]
 */
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include "hicma_parsec_mx.h"

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

static int nb_failed = 0;

static void report(const char *test, const char *format, const char *what, bool ok, const char *detail)
{
    printf("%-4s %-10s %-11s %-34s %s\n", ok ? "PASS" : "FAIL", format, what, test, detail);
    if( !ok ) nb_failed++;
}

/* ---- CPU reference, from the definition of the formats ---- */

/** The non-negative values of a format, in increasing order: the index is the code */
static std::vector<double> ref_values(int format)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    std::vector<double> v;
    for( int e = 0; e < (1 << p->ebits); e++ ) {
        for( int m = 0; m < (1 << p->mbits); m++ ) {
            /* E4M3: the last code is NaN */
            if( HICMA_MX_FP8_E4M3 == format && e == 15 && m == 7 ) continue;
            double frac = (double)m / (double)(1 << p->mbits);
            v.push_back( 0 == e ? std::ldexp(frac, p->emin) : std::ldexp(1.0 + frac, e - 1 + p->emin) );
        }
    }
    return v;
}

/** Nearest value of the format to y >= 0, ties to the even code, saturating */
static double ref_round(const std::vector<double> &v, double y)
{
    if( y >= v.back() ) return v.back();
    size_t hi = std::upper_bound(v.begin(), v.end(), y) - v.begin();
    size_t lo = hi - 1;
    double dlo = y - v[lo], dhi = v[hi] - y;
    if( dlo < dhi ) return v[lo];
    if( dhi < dlo ) return v[hi];
    return (0 == lo % 2) ? v[lo] : v[hi];
}

/** Smallest exponent se for which amax <= fmax * 2^se */
static int ref_scale_exp(double amax, int emax, double fmax)
{
    if( !(amax > 0.0) ) return 0;
    int se = std::ilogb(amax) - emax;
    if( std::ldexp(amax, -se) > fmax ) se++;
    return std::max(-127, std::min(127, se));
}

/**
 * Reference rounding of a column-major tile B (nrows x ncols, ld). Returns
 * the number of entries above fmax times their scale (none, by the rule of
 * the scale) and, in *worst, the largest error of an entry over half the
 * spacing of the format at its magnitude (at most 1).
 */
static size_t ref_quantize(int format, int nrows, int ncols, const std::vector<double> &B, int ld,
        std::vector<float> &Q, double *worst)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    const std::vector<double> v = ref_values(format);
    size_t saturated = 0;
    *worst = 0.0;
    for( int i = 0; i < nrows; i++ ) {
        for( int c0 = 0; c0 < ncols; c0 += HICMA_MX_BLOCK ) {
            int c1 = std::min(c0 + HICMA_MX_BLOCK, ncols);
            double amax = 0.0;
            for( int j = c0; j < c1; j++ ) amax = std::max(amax, std::fabs(B[(size_t)j * ld + i]));
            double X = std::ldexp(1.0, ref_scale_exp(amax, p->emax, p->fmax));
            for( int j = c0; j < c1; j++ ) {
                double x = B[(size_t)j * ld + i], a = std::fabs(x), y = a / X;
                double q = ref_round(v, y);
                Q[(size_t)j * ld + i] = (float)(x < 0.0 ? -q * X : q * X);
                if( y > p->fmax ) saturated++;
                /* Half the spacing at y: u * 2^(max(floor(log2(y)), emin) + 1) / 2 */
                double half = p->u * std::ldexp(1.0, std::max(y > 0.0 ? std::ilogb(y) : p->emin, p->emin));
                *worst = std::max(*worst, std::fabs(q - y) / half);
            }
        }
    }
    return saturated;
}

/* ---- Data ---- */

static double urand(void) { return (double)rand() / ((double)RAND_MAX + 1.0); }

/**
 * kind 0: entries over 24 binades, some zeros, one block of zeros
 * kind 1: uniform in [-1, 1]
 * kind 2: smooth decay away from the diagonal, like a covariance tile
 * Entries of an FP32 source are rounded to FP32 here, so that the reference
 * sees what the GPU reads.
 */
static void fill(std::vector<double> &B, int nrows, int ncols, int ld, int kind, int elem_size)
{
    for( int j = 0; j < ncols; j++ ) {
        for( int i = 0; i < nrows; i++ ) {
            double x;
            if( 0 == kind ) {
                x = (2.0 * urand() - 1.0) * std::ldexp(1.0, (int)(24.0 * urand()) - 12);
                if( urand() < 0.02 ) x = 0.0;
                if( 3 == i && j < HICMA_MX_BLOCK ) x = 0.0;
            } else if( 1 == kind ) {
                x = 2.0 * urand() - 1.0;
            } else {
                double d = (double)(i - j) / (double)nrows;
                x = std::exp(-8.0 * d * d) * (1.0 + 0.05 * (2.0 * urand() - 1.0));
            }
            B[(size_t)j * ld + i] = (4 == elem_size) ? (double)(float)x : x;
        }
    }
}

/** Copy a tile to the device, as doubles or floats */
static void *to_device(const std::vector<double> &B, int elem_size)
{
    void *d = NULL;
    CUDA_OK(cudaMalloc(&d, B.size() * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(d, B.data(), B.size() * sizeof(double), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> Bf(B.begin(), B.end());
        CUDA_OK(cudaMemcpy(d, Bf.data(), Bf.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    return d;
}

/* ---- Tests 2 and 3 on one tile ---- */

static void test_tile(int format, int elem_size, int kind, int nrows, int ncols, int ld)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    char what[32], detail[160];
    snprintf(what, sizeof(what), "fp%d data%d", 8 * elem_size, kind);

    std::vector<double> B((size_t)ld * ncols, 0.0);
    fill(B, nrows, ncols, ld, kind, elem_size);
    std::vector<float> Qref((size_t)ld * ncols, 0.0f), Q((size_t)ld * ncols, 0.0f);
    double worst;
    const size_t saturated = ref_quantize(format, nrows, ncols, B, ld, Qref, &worst);

    void *dB = to_device(B, elem_size);
    float *dQ;
    CUDA_OK(cudaMalloc((void **)&dQ, Q.size() * sizeof(float)));
    CUDA_OK(cudaMemset(dQ, 0, Q.size() * sizeof(float)));
    hicma_mx_quantize_GPU(format, elem_size, nrows, ncols, dB, ld, dQ, ld, 0);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(Q.data(), dQ, Q.size() * sizeof(float), cudaMemcpyDeviceToHost));

    size_t nb_diff = 0;
    for( size_t i = 0; i < Q.size(); i++ ) nb_diff += (Q[i] != Qref[i]);
    snprintf(detail, sizeof(detail), "%zu of %d entries differ", nb_diff, nrows * ncols);
    report("round by value = reference", p->name, what, 0 == nb_diff, detail);

    snprintf(detail, sizeof(detail), "%zu entries above fmax, worst error %.3f of half a spacing", saturated, worst);
    report("no saturation, error <= half spacing", p->name, what, 0 == saturated && worst <= 1.0, detail);

    cudaFree(dB); cudaFree(dQ);
}

int main(int argc, char **argv)
{
    srand(argc > 1 ? (unsigned)atoi(argv[1]) : 2026u);

    const int f = HICMA_MX_FP8_E4M3;
    const hicma_mx_format_params_t *p = &hicma_mx_formats[f];
    std::vector<double> v = ref_values(f);
    bool ok = v.back() == p->fmax && p->fmin == std::ldexp(1.0, p->emin)
        && p->u == std::ldexp(1.0, -(p->mbits + 1)) && p->emax == std::ilogb(p->fmax)
        && f == hicma_mx_format_from_name(p->name);
    char detail[120];
    snprintf(detail, sizeof(detail), "u %.4g fmin %.6g fmax %g, %zu values", p->u, p->fmin, p->fmax, 2 * v.size() - 1);
    report("format parameters", p->name, "", ok, detail);

    /* 67 x 100 with a leading dimension of 71: a partial last block */
    for( int kind = 0; kind < 3; kind++ ) {
        test_tile(f, 8, kind, 67, 100, 71);
        test_tile(f, 4, kind, 67, 100, 71);
    }
    test_tile(f, 8, 0, 256, 256, 256);

    printf("\n%s: %d failed\n", 0 == nb_failed ? "ALL PASSED" : "FAILED", nb_failed);
    return 0 == nb_failed ? 0 : 1;
}
