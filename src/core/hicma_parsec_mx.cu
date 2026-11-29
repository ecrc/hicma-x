/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx.cu
 * @brief MXFP8 (OCP Microscaling) and NVFP4 on GPU: encoding of a tile for the
 *        block-scaled GEMMs, and its rounding by value (the reference of the
 *        tests). See hicma_parsec_mx.h.
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "hicma_parsec_mx.h"

#define HICMA_MX_THREADS 256
/* Threads per block of the native encode: rows of one block of 32 columns */
#define MX_ENCODE_THREADS 128

/** What the kernels need of hicma_mx_format_params_t */
struct mx_fmt {
    int ebits, mbits, emax, emin;
    double fmax, u;
};

static mx_fmt mx_fmt_of(int format)
{
    if( HICMA_MX_FP8_E4M3 != format ) {
        fprintf(stderr, "MX: format %d has no blocks of 32 with a power-of-two scale (nvfp4 has its own functions)\n", format);
        exit(1);
    }
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    mx_fmt f = { p->ebits, p->mbits, p->emax, p->emin, p->fmax, p->u };
    return f;
}


static void mx_check_elem_size(int src_elem_size)
{
    if( 8 != src_elem_size && 4 != src_elem_size && 2 != src_elem_size ) {
        fprintf(stderr, "MX: source entries of %d bytes are not supported\n", src_elem_size);
        exit(1);
    }
}

__device__ __forceinline__ double mx_load(const void *S, int elem_size, size_t idx)
{
    if( 8 == elem_size ) return ((const double *)S)[idx];
    if( 4 == elem_size ) return (double)((const float *)S)[idx];
    return (double)__half2float(((const __half *)S)[idx]);
}

/** floor(log2(x)) of a positive, finite x */
__device__ __forceinline__ int mx_ilog2(double x)
{
    int e;
    frexp(x, &e);
    return e - 1;
}

/**
 * Exponent se of the scale X = 2^se of a block whose largest magnitude is
 * amax, within what E8M0 stores (byte se + 127, 255 is NaN). A block of zeros
 * takes X = 1.
 *
 * se is the smallest exponent for which amax <= fmax * X: floor(log2(amax)) -
 * emax, and one more when amax / X would be above fmax. No entry saturates.
 */
__device__ __forceinline__ int mx_scale_exp(double amax, const mx_fmt &f)
{
    if( !(amax > 0.0) ) return 0;
    int se = mx_ilog2(amax) - f.emax;
    if( ldexp(amax, -se) > f.fmax ) se++;
    return se < -127 ? -127 : (se > 127 ? 127 : se);
}

/** Largest magnitude of block (row, blk) */
__device__ __forceinline__ double mx_block_amax(const void *S, int elem_size, int lds,
        int row, int col0, int col1)
{
    double amax = 0.0;
    for( int j = col0; j < col1; j++ ) {
        double a = fabs(mx_load(S, elem_size, (size_t)j * lds + row));
        if( a > amax ) amax = a;
    }
    return amax;
}

/**
 * Element-format rounding of y >= 0 (an entry over its scale): to nearest,
 * ties to even, to the subnormals below fmin, saturating at fmax.
 */
__device__ __forceinline__ double mx_round(double y, const mx_fmt &f)
{
    if( y >= f.fmax ) return f.fmax;
    if( !(y > 0.0) ) return 0.0;
    int e = mx_ilog2(y);
    if( e < f.emin ) e = f.emin;
    double q = ldexp(rint(ldexp(y, f.mbits - e)), e - f.mbits);
    return q > f.fmax ? f.fmax : q;
}


/* One thread per block: blocks are numbered row + blk * nrows */
#define MX_BLOCK_OF_THREAD                                              \
    const int nblk = (ncols + HICMA_MX_BLOCK - 1) / HICMA_MX_BLOCK;     \
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   \
    if( tid >= (size_t)nrows * nblk ) return;                           \
    const int row = (int)(tid % nrows);                                 \
    const int blk = (int)(tid / nrows);                                 \
    const int col0 = blk * HICMA_MX_BLOCK;                              \
    const int col1 = (col0 + HICMA_MX_BLOCK < ncols) ? col0 + HICMA_MX_BLOCK : ncols

static unsigned mx_grid(int nrows, int ncols)
{
    size_t nblk = (size_t)((ncols + HICMA_MX_BLOCK - 1) / HICMA_MX_BLOCK);
    return (unsigned)(((size_t)nrows * nblk + HICMA_MX_THREADS - 1) / HICMA_MX_THREADS);
}

__global__ void mx_quantize_kernel( mx_fmt f, int elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt )
{
    MX_BLOCK_OF_THREAD;
    const int se = mx_scale_exp(mx_block_amax(S, elem_size, lds, row, col0, col1), f);
    for( int j = col0; j < col1; j++ ) {
        double x = mx_load(S, elem_size, (size_t)j * lds + row);
        double q = ldexp(mx_round(ldexp(fabs(x), -se), f), se);
        T[(size_t)j * ldt + row] = (float)(x < 0.0 ? -q : q);
    }
}


/* ---- Native encoding ----
 *
 * The kernel below writes the codes of mx_round(), from the bits of the
 * numbers and in the arithmetic of the source: FP32 for FP32 and FP16 tiles,
 * FP64 for FP64 tiles. Every step is exact in either (a scaling by a power of
 * two, one rounding to an integer of at most mbits + 2 bits);
 * tests/testing_mx_native compares the values of the codes with
 * hicma_mx_quantize_GPU. */

/** floor(log2(x)) of a positive, finite x */
__device__ __forceinline__ int mx_ilog2_bits(float x)
{
    const int biased = (__float_as_int(x) >> 23) & 0xff;
    return 0 != biased ? biased - 127 : ilogbf(x);
}
__device__ __forceinline__ int mx_ilog2_bits(double x)
{
    const int biased = (int)((__double_as_longlong(x) >> 52) & 0x7ff);
    return 0 != biased ? biased - 1023 : ilogb(x);
}

/** 2^k in the type of the second argument */
__device__ __forceinline__ float mx_pow2(int k, float)
{
    return (k >= -126 && k <= 127) ? __int_as_float((k + 127) << 23) : scalbnf(1.0f, k);
}
__device__ __forceinline__ double mx_pow2(int k, double)
{
    return (k >= -1022 && k <= 1023) ? __longlong_as_double((long long)(k + 1023) << 52) : scalbn(1.0, k);
}

/** max(floor(log2(y)), emin) of a finite y >= 0, for emin above the exponents
 * of the subnormals of the type (0 and the subnormals give emin) */
__device__ __forceinline__ int mx_ilog2_clip(float y, int emin)
{
    const int e = ((__float_as_int(y) >> 23) & 0xff) - 127;
    return e < emin ? emin : e;
}
__device__ __forceinline__ int mx_ilog2_clip(double y, int emin)
{
    const int e = (int)((__double_as_longlong(y) >> 52) & 0x7ff) - 1023;
    return e < emin ? emin : e;
}

/** 2^k for a k in the range of the normal numbers of the type of the second argument */
__device__ __forceinline__ float mx_pow2_normal(int k, float)
{
    return __int_as_float((k + 127) << 23);
}
__device__ __forceinline__ double mx_pow2_normal(int k, double)
{
    return __longlong_as_double((long long)(k + 1023) << 52);
}

/* The entries of an operand, signed, in the arithmetic of its encode */
__device__ __forceinline__ float mx_value_of(const float *S, size_t idx)   { return S[idx]; }
__device__ __forceinline__ float mx_value_of(const __half *S, size_t idx)  { return __half2float(S[idx]); }
__device__ __forceinline__ double mx_value_of(const double *S, size_t idx) { return S[idx]; }
__device__ __forceinline__ float mx_fabs(float v)   { return fabsf(v); }
__device__ __forceinline__ double mx_fabs(double v) { return fabs(v); }

/* One block of 32 codes of one row: its first nvalid entries come from the
 * operand, the rest is padding (code 0). R is the arithmetic: float, or
 * double for FP64 sources. The format is known at compile time (EBITS ...
 * MAXCODE: its exponent and mantissa bits, emax, emin, twice fmax and the
 * code of fmax), and the kernel calls this with the literal 32 for full
 * blocks: with the format or the count as run-time values the encode took 1.4
 * to 2 times as long.
 * ldr = 0: codes packed along K, row after row (the tile transposed).
 * ldr > 0, formats of 8 bits: one byte per code in the layout of the tile,
 * leading dimension ldr; the 32 rows of a warp are then consecutive in the
 * stores as they are in the reads. */
template <typename T, typename R, int EBITS, int MBITS, int EMAX, int EMIN, int FMAX2, int MAXCODE>
__device__ __forceinline__ void mx_encode_block( const int nvalid, int row, int blk, int nblk,
        const T *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, int ldr )
{
    const int col0 = blk * HICMA_MX_BLOCK;
    const int bits = EBITS + MBITS + 1;
    const R fmax = (R)(0.5 * FMAX2);
    const unsigned maxcode = (unsigned)MAXCODE;

    /* The entries of the block, once */
    R a[HICMA_MX_BLOCK];
    R amax = (R)0;
    for( int j = 0; j < nvalid; j++ ) {
        const R v = mx_value_of(S, (size_t)(col0 + j) * lds + row);
        const R av = mx_fabs(v);
        a[j] = v;
        if( av > amax ) amax = av;
    }

    /* Scale: mx_scale_exp() */
    int se = 0;
    if( amax > (R)0 ) {
        se = mx_ilog2_bits(amax) - EMAX;
        if( amax * mx_pow2(-se, amax) > fmax ) se++;
        se = se < -127 ? -127 : (se > 127 ? 127 : se);
    }
    scales[ ((size_t)(blk / 4) + (size_t)(row / 128) * (nblk / 4)) * 512
            + (row % 32) * 16 + ((row % 128) / 32) * 4 + blk % 4 ] = (uint8_t)(se + 127);
    const R inv_scale = mx_pow2(-se, amax);

    /* Packed, the codes of the block are 4, 3 or 2 words of 64 bits (8, 6 or
     * 4-bit elements), at a multiple of 8 bytes: they are stored by words.
     * Threads of a warp are on different rows, so each store is a transaction
     * of its own, and storing byte by byte made eight times as many. */
    unsigned long long *p = (unsigned long long *)(codes + (size_t)row * (ldk / 8 * bits)
            + (size_t)blk * (HICMA_MX_BLOCK / 8 * bits));
    unsigned long long acc = 0ull;
    int nacc = 0;
    for( int j = 0; j < HICMA_MX_BLOCK; j++ ) {
        unsigned code = 0u;
        if( j < nvalid ) {
            const R y = mx_fabs(a[j]) * inv_scale;
            /* mx_round(): e is the exponent of the spacing of the format at
             * y, q the number of spacings. The code: with e - emin above
             * the mantissa, q carries into the exponent when it rounds up to
             * the next binade, and is the code itself below 2^emin. */
            const int e = mx_ilog2_clip(y, EMIN);
            const unsigned q = (unsigned)rint(y * mx_pow2_normal(MBITS - e, y));
            code = ((unsigned)(e - EMIN) << MBITS) + q;
            if( y >= fmax || code > maxcode ) code = maxcode;
            if( a[j] < (R)0 ) code |= 1u << (EBITS + MBITS);
        }
        if( ldr > 0 ) {
            codes[(size_t)(col0 + j) * ldr + row] = (uint8_t)code;
            continue;
        }
        acc |= (unsigned long long)code << nacc;
        nacc += bits;
        if( nacc >= 64 ) {
            *p++ = acc;
            nacc -= 64;
            /* The bits of the code that did not fit (6-bit elements) */
            acc = (0 != nacc) ? (unsigned long long)code >> (bits - nacc) : 0ull;
        }
    }
}

/* One thread per block of 32, padding included: x of the grid is the row, y
 * the block, blk < ldk / 32. The 32 codes of a block are a whole number of
 * bytes in every format, so no two threads write the same byte. */
template <typename T, typename R, int EBITS, int MBITS, int EMAX, int EMIN, int FMAX2, int MAXCODE>
__global__ void mx_encode_native_kernel( int nrows, int ncols,
        const T *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, int ldr )
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if( row >= nrows ) return;
    const int blk = blockIdx.y, nblk = ldk / HICMA_MX_BLOCK;
    const int left = ncols - blk * HICMA_MX_BLOCK;
    if( left >= HICMA_MX_BLOCK ) {
        mx_encode_block<T, R, EBITS, MBITS, EMAX, EMIN, FMAX2, MAXCODE>( HICMA_MX_BLOCK, row, blk, nblk,
                S, lds, codes, ldk, scales, ldr );
    } else {
        mx_encode_block<T, R, EBITS, MBITS, EMAX, EMIN, FMAX2, MAXCODE>( left > 0 ? left : 0, row, blk, nblk,
                S, lds, codes, ldk, scales, ldr );
    }
}


/* ---- NVFP4 ----
 *
 * E2M1 elements in blocks of 16 along a row, each block with an E4M3 scale,
 * and one power-of-two scale for the tile (hicma_nvfp4_encode_GPU). Three
 * kernels: the largest magnitude of the tile, its scale, then the blocks. */

__device__ __forceinline__ float nvfp4_absf(float v)  { return fabsf(v); }
__device__ __forceinline__ float nvfp4_absf(__half v) { return fabsf(__half2float(v)); }
__device__ __forceinline__ float nvfp4_absf(double v) { return (float)fabs(v); }

/* x of the grid is the row, y a chunk of 32 columns; one atomicMax per warp.
 * Non-negative floats order like their bit patterns. */
template <typename T>
__global__ void nvfp4_amax_kernel( int nrows, int ncols, const T *S, int lds, unsigned int *amax_bits )
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    float m = 0.0f;
    if( row < nrows ) {
        const int col0 = blockIdx.y * 32;
        const int col1 = (col0 + 32 < ncols) ? col0 + 32 : ncols;
        for( int j = col0; j < col1; j++ ) {
            m = fmaxf(m, nvfp4_absf(S[(size_t)j * lds + row]));
        }
    }
    for( int o = 16; o > 0; o >>= 1 ) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    }
    if( 0 == (threadIdx.x & 31) && m > 0.0f ) atomicMax(amax_bits, __float_as_uint(m));
}

/* tile[1] = X = 2^t, t = floor(log2(amax)) - 10, from the bits of amax in
 * tile[0]; tile[0] goes back to zero for the next tile. X and 1/X stay
 * normal floats. */
__global__ void nvfp4_tile_scale_kernel( float *tile )
{
    const float amax = __uint_as_float(*(const unsigned int *)tile);
    int t = 0;
    if( amax > 0.0f && isfinite(amax) ) {
        t = mx_ilog2_bits(amax) - 10;
        t = t < -100 ? -100 : (t > 100 ? 100 : t);
    }
    tile[1] = mx_pow2_normal(t, 1.0f);
    *(unsigned int *)tile = 0u;
}

/* One block of one row: its first nvalid entries come from the operand.
 * Returns the code of the E4M3 scale; codes[j] is the 4-bit code of entry j
 * (0 from nvalid on) and *scale_value the value of the scale. R is the
 * arithmetic: float, or double for FP64 sources. */
template <typename T, typename R>
__device__ __forceinline__ unsigned nvfp4_block( const int nvalid, const T *S, int lds, int row, int col0,
        R inv_tile, unsigned *codes, R *scale_value )
{
    R a[HICMA_NVFP4_BLOCK];
    R amax = (R)0;
    for( int j = 0; j < nvalid; j++ ) {
        const R v = mx_value_of(S, (size_t)(col0 + j) * lds + row);
        const R av = mx_fabs(v);
        a[j] = v;
        if( av > amax ) amax = av;
    }
    /* Scale: amax / (6 X) to the nearest E4M3 number, from the smallest (code
     * 1, 2^-9) to the largest (code 126, 448). A block of zeros takes 1. */
    unsigned sc = 0x38u;
    if( amax > (R)0 ) {
        R d = amax * inv_tile / (R)6;
        if( !(d < (R)448) ) d = (R)448;
        const int e = mx_ilog2_clip(d, -6);
        sc = ((unsigned)(e + 6) << 3) + (unsigned)rint(d * mx_pow2_normal(3 - e, d));
        sc = sc < 1u ? 1u : (sc > 126u ? 126u : sc);
    }
    const unsigned sm = sc & 7u, sx = sc >> 3;
    const R sval = (0u == sx) ? (R)sm * mx_pow2_normal(-9, amax)
                              : (R)(8u + sm) * mx_pow2_normal((int)sx - 10, amax);
    *scale_value = sval;
    const R r = inv_tile / sval;
    for( int j = 0; j < HICMA_NVFP4_BLOCK; j++ ) {
        unsigned code = 0u;
        if( j < nvalid ) {
            /* E2M1: spacing 2^(e-1) at y, for e = max(floor(log2(y)), 0) */
            const R y = mx_fabs(a[j]) * r;
            if( !(y < (R)6) ) {
                code = 7u;
            } else {
                const int e = mx_ilog2_clip(y, 0);
                code = ((unsigned)e << 1) + (unsigned)rint(y * mx_pow2_normal(1 - e, y));
            }
            if( a[j] < (R)0 ) code |= 8u;
        }
        codes[j] = code;
    }
    return sc;
}

/* Value of a 4-bit E2M1 code */
__device__ __forceinline__ float nvfp4_value( unsigned code )
{
    const unsigned m = code & 1u, x = (code >> 1) & 3u;
    const float q = (0u == x) ? 0.5f * (float)m : (float)(2u + m) * mx_pow2_normal((int)x - 2, 1.0f);
    return (code & 8u) ? -q : q;
}

/* One thread per 32 columns of a row, padding included: two blocks, each a
 * word of 64 bits of codes. x of the grid is the row, y the pair of blocks. */
template <typename T, typename R>
__global__ void nvfp4_encode_kernel( int nrows, int ncols, const T *S, int lds,
        uint8_t *codes, int ldk, uint8_t *scales, const float *tile )
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if( row >= nrows ) return;
    const R inv_tile = (R)1 / (R)tile[1];
    const int nblk = ldk / HICMA_NVFP4_BLOCK;
    unsigned long long *p = (unsigned long long *)codes + (size_t)row * nblk + 2 * blockIdx.y;
    for( int h = 0; h < 2; h++ ) {
        const int blk = 2 * blockIdx.y + h;
        const int left = ncols - blk * HICMA_NVFP4_BLOCK;
        unsigned c[HICMA_NVFP4_BLOCK], sc;
        R sval;
        if( left >= HICMA_NVFP4_BLOCK ) {
            sc = nvfp4_block<T, R>( HICMA_NVFP4_BLOCK, S, lds, row, blk * HICMA_NVFP4_BLOCK, inv_tile, c, &sval );
        } else {
            sc = nvfp4_block<T, R>( left > 0 ? left : 0, S, lds, row, blk * HICMA_NVFP4_BLOCK, inv_tile, c, &sval );
        }
        unsigned long long acc = 0ull;
        for( int j = 0; j < HICMA_NVFP4_BLOCK; j++ ) acc |= (unsigned long long)c[j] << (4 * j);
        p[h] = acc;
        scales[ ((size_t)(blk / 4) + (size_t)(row / 128) * (nblk / 4)) * 512
                + (row % 32) * 16 + ((row % 128) / 32) * 4 + blk % 4 ] = (uint8_t)sc;
    }
}

/* The values of the same codes and scales, in the layout of the source */
template <typename T, typename R>
__global__ void nvfp4_quantize_kernel( int nrows, int ncols, const T *S, int lds,
        float *V, int ldv, const float *tile )
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if( row >= nrows ) return;
    const R inv_tile = (R)1 / (R)tile[1];
    for( int h = 0; h < 2; h++ ) {
        const int col0 = (2 * blockIdx.y + h) * HICMA_NVFP4_BLOCK;
        const int left = ncols - col0;
        if( left <= 0 ) return;
        unsigned c[HICMA_NVFP4_BLOCK];
        R sval;
        if( left >= HICMA_NVFP4_BLOCK ) {
            nvfp4_block<T, R>( HICMA_NVFP4_BLOCK, S, lds, row, col0, inv_tile, c, &sval );
        } else {
            nvfp4_block<T, R>( left, S, lds, row, col0, inv_tile, c, &sval );
        }
        /* At most 6 significant bits and a power of two: exact in FP32 */
        const float sx = (float)sval * tile[1];
        const int n = left < HICMA_NVFP4_BLOCK ? left : HICMA_NVFP4_BLOCK;
        for( int j = 0; j < n; j++ ) V[(size_t)(col0 + j) * ldv + row] = nvfp4_value(c[j]) * sx;
    }
}

/* tile[1] = the scale of the tile, on the stream */
template <typename T>
static void nvfp4_tile_scale_launch( int nrows, int ncols, const T *S, int lds, float *tile, cudaStream_t stream )
{
    const dim3 grid((nrows + MX_ENCODE_THREADS - 1) / MX_ENCODE_THREADS, (ncols + 31) / 32);
    nvfp4_amax_kernel<T><<<grid, MX_ENCODE_THREADS, 0, stream>>>(nrows, ncols, S, lds, (unsigned int *)tile);
    nvfp4_tile_scale_kernel<<<1, 1, 0, stream>>>(tile);
}


extern "C" {


void hicma_mx_quantize_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( nrows <= 0 || ncols <= 0 ) return;
    mx_quantize_kernel<<<mx_grid(nrows, ncols), HICMA_MX_THREADS, 0, stream>>>(
            mx_fmt_of(format), src_elem_size, nrows, ncols, S, lds, T, ldt);
}



static void mx_encode_native_launch( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, int ldr,
        cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( ldk < ncols || 0 != ldk % 128 ) {
        fprintf(stderr, "MX: native ldk %d is not a multiple of 128 of at least %d\n", ldk, ncols);
        exit(1);
    }
    if( nrows <= 0 || ncols <= 0 ) return;
    const mx_fmt f = mx_fmt_of(format);
    /* Code of fmax: the largest finite code */
    const int efmax = (int)floor(log2(f.fmax));
    const unsigned maxcode = ((unsigned)(efmax - f.emin + 1) << f.mbits)
        | ((unsigned)ldexp(f.fmax, f.mbits - efmax) - (1u << f.mbits));
    const dim3 grid((nrows + MX_ENCODE_THREADS - 1) / MX_ENCODE_THREADS, ldk / HICMA_MX_BLOCK);
    /* One instance of the kernel per format and source type; the constants
     * are checked against the table of the formats */
#define MX_ENCODE(EB, MB, EMAX, EMIN, FMAX2, MAXCODE) do {                                              \
        if( EB != f.ebits || MB != f.mbits || EMAX != f.emax || EMIN != f.emin                         \
                || 0.5 * FMAX2 != f.fmax || (unsigned)MAXCODE != maxcode ) {                            \
            fprintf(stderr, "MX: the encode kernel of %s does not match its format\n", hicma_mx_formats[format].name); \
            exit(1);                                                                                    \
        }                                                                                               \
        if( 8 == src_elem_size ) {                                                                      \
            mx_encode_native_kernel<double, double, EB, MB, EMAX, EMIN, FMAX2, MAXCODE><<<grid, MX_ENCODE_THREADS, 0, stream>>>( \
                    nrows, ncols, (const double *)S, lds, codes, ldk, scales, ldr);                     \
        } else if( 4 == src_elem_size ) {                                                               \
            mx_encode_native_kernel<float, float, EB, MB, EMAX, EMIN, FMAX2, MAXCODE><<<grid, MX_ENCODE_THREADS, 0, stream>>>( \
                    nrows, ncols, (const float *)S, lds, codes, ldk, scales, ldr);                      \
        } else {                                                                                        \
            mx_encode_native_kernel<__half, float, EB, MB, EMAX, EMIN, FMAX2, MAXCODE><<<grid, MX_ENCODE_THREADS, 0, stream>>>( \
                    nrows, ncols, (const __half *)S, lds, codes, ldk, scales, ldr);                     \
        }                                                                                               \
    } while(0)
    switch( format ) {
        case HICMA_MX_FP8_E4M3: MX_ENCODE(4, 3, 8, -6, 896, 126); break;
        default:
            fprintf(stderr, "MX: no encode kernel for format %d\n", format);
            exit(1);
    }
#undef MX_ENCODE
}

void hicma_mx_encode_native_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream )
{
    mx_encode_native_launch(format, src_elem_size, nrows, ncols, S, lds, codes, ldk, scales, 0, stream);
}

void hicma_mx_encode_cols_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldr, int ldk, uint8_t *scales,
        cudaStream_t stream )
{
    if( HICMA_MX_FP8_E4M3 != format || ldr < nrows ) {
        fprintf(stderr, "MX: codes in the layout of the tile need mxfp8 and ldr %d >= %d rows\n", ldr, nrows);
        exit(1);
    }
    mx_encode_native_launch(format, src_elem_size, nrows, ncols, S, lds, codes, ldk, scales, ldr, stream);
}

void hicma_nvfp4_encode_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, float *tile,
        cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( ldk < ncols || 0 != ldk % 128 ) {
        fprintf(stderr, "NVFP4: ldk %d is not a multiple of 128 of at least %d\n", ldk, ncols);
        exit(1);
    }
    if( nrows <= 0 || ncols <= 0 ) return;
    const dim3 grid((nrows + MX_ENCODE_THREADS - 1) / MX_ENCODE_THREADS, ldk / 32);
    if( 8 == src_elem_size ) {
        nvfp4_tile_scale_launch<double>(nrows, ncols, (const double *)S, lds, tile, stream);
        nvfp4_encode_kernel<double, double><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const double *)S, lds, codes, ldk, scales, tile);
    } else if( 4 == src_elem_size ) {
        nvfp4_tile_scale_launch<float>(nrows, ncols, (const float *)S, lds, tile, stream);
        nvfp4_encode_kernel<float, float><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const float *)S, lds, codes, ldk, scales, tile);
    } else {
        nvfp4_tile_scale_launch<__half>(nrows, ncols, (const __half *)S, lds, tile, stream);
        nvfp4_encode_kernel<__half, float><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const __half *)S, lds, codes, ldk, scales, tile);
    }
}

void hicma_nvfp4_quantize_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, float *tile, cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( nrows <= 0 || ncols <= 0 ) return;
    const dim3 grid((nrows + MX_ENCODE_THREADS - 1) / MX_ENCODE_THREADS, (ncols + 31) / 32);
    if( 8 == src_elem_size ) {
        nvfp4_tile_scale_launch<double>(nrows, ncols, (const double *)S, lds, tile, stream);
        nvfp4_quantize_kernel<double, double><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const double *)S, lds, T, ldt, tile);
    } else if( 4 == src_elem_size ) {
        nvfp4_tile_scale_launch<float>(nrows, ncols, (const float *)S, lds, tile, stream);
        nvfp4_quantize_kernel<float, float><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const float *)S, lds, T, ldt, tile);
    } else {
        nvfp4_tile_scale_launch<__half>(nrows, ncols, (const __half *)S, lds, tile, stream);
        nvfp4_quantize_kernel<__half, float><<<grid, MX_ENCODE_THREADS, 0, stream>>>(
                nrows, ncols, (const __half *)S, lds, T, ldt, tile);
    }
}



} /* extern "C" */
