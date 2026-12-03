/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file testing_mx_native.cu
 * @brief Block-scaled GEMMs of MXFP8 and NVFP4 (hicma_mx_gemm) on one GPU of
 *        compute capability 10.0, against cublasSgemm on operands rounded by
 *        value (hicma_mx_quantize_GPU, hicma_nvfp4_quantize_GPU). The two
 *        multiply the same values and differ by the order of the FP32
 *        accumulation. Full tiles and the edge tiles of a Cholesky trailing
 *        update, from FP64, FP32 and FP16 sources. Then the same GEMMs on
 *        operands encoded once and kept (hicma_mx_operand_encode,
 *        hicma_mx_gemm_operands: the path of the GPU operand cache), which
 *        must give the same bits.
 *
 *        Before that, on any CUDA GPU: the codes and scales of the encoders
 *        against the values of the rounding by value (MXFP8) and against the
 *        same arithmetic on the host, bit for bit (NVFP4).
 *
 * Usage: testing_mx_native [--time [N]] [--seed S]
 *   --time        also time the GEMMs of an N x N x N tile (default 2048 and 4096)
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include "hicma_parsec_mx.h"

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

#define BLAS_OK(call) do {                                                  \
        cublasStatus_t st_ = (call);                                        \
        if( CUBLAS_STATUS_SUCCESS != st_ ) {                                \
            fprintf(stderr, "%s:%d: cublas status %d\n", __FILE__, __LINE__, (int)st_); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

static int nb_failed = 0;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static double urand(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

/**
 * An nrows x ncols operand, column major, whose magnitude changes with the
 * row and the block of 32 columns over 24 binades, and within a block over 4:
 * a GEMM that misplaces a scale or a code is wrong by orders of magnitude.
 */
static std::vector<double> operand(int nrows, int ncols)
{
    std::vector<double> X((size_t)nrows * ncols);
    for( int i = 0; i < nrows; i++ ) {
        for( int c0 = 0; c0 < ncols; c0 += HICMA_MX_BLOCK ) {
            const int e = (int)floor(urand() * 25.0) - 12;
            for( int j = c0; j < c0 + HICMA_MX_BLOCK && j < ncols; j++ ) {
                const double v = ldexp((0.5 + 0.5 * urand()) * ldexp(1.0, -(int)(urand() * 4.0)), e);
                X[(size_t)j * nrows + i] = (urand() < 0.5) ? -v : v;
            }
        }
    }
    return X;
}

/** Upload X with entries of elem_size bytes (8, 4 or 2) */
static void *upload(const std::vector<double> &X, int elem_size)
{
    void *d = NULL;
    CUDA_OK(cudaMalloc(&d, X.size() * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(d, X.data(), X.size() * 8, cudaMemcpyHostToDevice));
    } else if( 4 == elem_size ) {
        std::vector<float> f(X.begin(), X.end());
        CUDA_OK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> h(X.size());
        for( size_t i = 0; i < X.size(); i++ ) h[i] = __float2half((float)X[i]);
        CUDA_OK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
    return d;
}

/**
 * C(m x n, ldc) = C0 - A B^T block-scaled and by value; the rows of C past m
 * must stay as they were.
 */
static void check_gemm(cublasHandle_t cb, cudaStream_t stream, hicma_mx_gemm_t *plan,
        int format, int m, int n, int k, int ldc, int a_size, int b_size)
{
    const std::vector<double> A = operand(m, k), B = operand(n, k);
    std::vector<float> C0((size_t)ldc * n);
    for( float &c : C0 ) c = (float)(urand() - 0.5);

    void *dA = upload(A, a_size), *dB = upload(B, b_size);
    float *dAq, *dBq, *dCn, *dCe;
    CUDA_OK(cudaMalloc((void **)&dAq, A.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dBq, B.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dCn, C0.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dCe, C0.size() * 4));
    CUDA_OK(cudaMemcpy(dCn, C0.data(), C0.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dCe, C0.data(), C0.size() * 4, cudaMemcpyHostToDevice));

    /* By value */
    if( HICMA_MX_NVFP4 == format ) {
        float *tile;
        CUDA_OK(cudaMalloc((void **)&tile, 4 * sizeof(float)));
        CUDA_OK(cudaMemset(tile, 0, 4 * sizeof(float)));
        hicma_nvfp4_quantize_GPU(a_size, m, k, dA, m, dAq, m, tile, stream);
        hicma_nvfp4_quantize_GPU(b_size, n, k, dB, n, dBq, n, tile + 2, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        cudaFree(tile);
    } else {
        hicma_mx_quantize_GPU(format, a_size, m, k, dA, m, dAq, m, stream);
        hicma_mx_quantize_GPU(format, b_size, n, k, dB, n, dBq, n, stream);
    }
    const float alpha = -1.0f, beta = 1.0f;
    BLAS_OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, dAq, m, dBq, n, &beta, dCe, ldc));

    /* Native */
    const int rc = hicma_mx_gemm(plan, m, n, k, alpha, dA, a_size, m, dB, b_size, n, beta, dCn, ldc, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<float> Cn(C0.size()), Ce(C0.size());
    CUDA_OK(cudaMemcpy(Cn.data(), dCn, C0.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(Ce.data(), dCe, C0.size() * 4, cudaMemcpyDeviceToHost));
    double diff = 0.0, prod = 0.0;
    bool pad_ok = true;
    for( int j = 0; j < n; j++ ) {
        for( int i = 0; i < ldc; i++ ) {
            const size_t l = (size_t)j * ldc + i;
            if( i < m ) {
                const double d = (double)Cn[l] - Ce[l], p = (double)Ce[l] - C0[l];
                diff += d * d; prod += p * p;
            } else if( Cn[l] != C0[l] ) {
                pad_ok = false;
            }
        }
    }
    /* FP32 accumulation of k products in two orders */
    const double err = sqrt(diff / prod);

    /* The operands a factorization keeps: encoded once by
     * hicma_mx_operand_encode (a slot of the GPU operand cache) and multiplied
     * by hicma_mx_gemm_operands. Both kept, then one kept next to one encoded
     * for this GEMM (a cache without a free slot), then the GEMM that encodes
     * both again on the same state: each must give the bits of the GEMM
     * above. The slots start as 0xEE with a guard behind them. */
    const size_t guard = 256;
    const size_t bytes[2] = { hicma_mx_operand_bytes(format, m, k), hicma_mx_operand_bytes(format, n, k) };
    uint8_t *enc[2];
    for( int w = 0; w < 2; w++ ) {
        CUDA_OK(cudaMalloc((void **)&enc[w], bytes[w] + guard));
        CUDA_OK(cudaMemset(enc[w], 0xEE, bytes[w] + guard));
    }
    /* Rows that are no multiple of 4 have no encoded operand: refused */
    const int kept[2] = { 0 == hicma_mx_operand_encode(format, a_size, m, k, dA, m, enc[0], stream),
                          0 == hicma_mx_operand_encode(format, b_size, n, k, dB, n, enc[1], stream) };
    bool kept_ok = (kept[0] == (0 == m % 4)) && (kept[1] == (0 == n % 4));
    int kept_gemms = 0;
    size_t kept_diff = 0;
    std::vector<float> Ck(C0.size());
    for( int v = 0; v < 4; v++ ) {   /* 0: both kept, 1: A kept, 2: B kept, 3: none (hicma_mx_gemm again) */
        const int useA = (0 == v || 1 == v), useB = (0 == v || 2 == v);
        if( (useA && !kept[0]) || (useB && !kept[1]) ) continue;
        CUDA_OK(cudaMemcpy(dCe, C0.data(), C0.size() * 4, cudaMemcpyHostToDevice));
        int rk;
        if( 3 == v ) {
            rk = hicma_mx_gemm(plan, m, n, k, alpha, dA, a_size, m, dB, b_size, n, beta, dCe, ldc, stream);
        } else {
            rk = 0;
            if( !useA ) rk = hicma_mx_gemm_set_operand(plan, 0, a_size, m, k, dA, m, stream);
            if( !useB && 0 == rk ) rk = hicma_mx_gemm_set_operand(plan, 1, b_size, n, k, dB, n, stream);
            if( 0 == rk ) rk = hicma_mx_gemm_operands(plan, m, n, k, alpha, useA ? enc[0] : NULL, useB ? enc[1] : NULL,
                                                     beta, dCe, ldc, stream);
        }
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(Ck.data(), dCe, C0.size() * 4, cudaMemcpyDeviceToHost));
        if( 0 != rk ) kept_ok = false;
        for( size_t l = 0; l < Ck.size(); l++ ) kept_diff += (0 != memcmp(&Ck[l], &Cn[l], 4));
        kept_gemms++;
    }
    for( int w = 0; w < 2; w++ ) {
        std::vector<uint8_t> g(guard);
        CUDA_OK(cudaMemcpy(g.data(), enc[w] + bytes[w], guard, cudaMemcpyDeviceToHost));
        for( uint8_t b : g ) if( 0xEE != b ) kept_ok = false;
        cudaFree(enc[w]);
    }
    kept_ok = kept_ok && 0 == kept_diff;

    const bool ok = (0 == rc) && pad_ok && err <= 1.0e-5 && kept_ok;
    printf("%-4s %-10s m=%-5d n=%-5d k=%-5d ldc=%-5d A:%d B:%d bytes  ||native - by value||/||A B^T|| = %.3e%s%s; "
           "kept operands (A %s, B %s): %d GEMMs, %zu entries differ%s\n",
            ok ? "PASS" : "FAIL", hicma_mx_formats[format].name,
            m, n, k, ldc, a_size, b_size, err, 0 == rc ? "" : "  (GEMM failed)", pad_ok ? "" : "  (wrote past the rows of C)",
            kept[0] ? "yes" : "no", kept[1] ? "yes" : "no", kept_gemms, kept_diff,
            kept_ok ? "" : (0 == kept_diff ? "  (a kept GEMM failed, or an operand was written past its bytes)" : ""));
    if( !ok ) nb_failed++;

    cudaFree(dA); cudaFree(dB); cudaFree(dAq); cudaFree(dBq); cudaFree(dCn); cudaFree(dCe);
}

/** Value of an E4M3 code */
static double e4m3_value(unsigned code)
{
    const unsigned mant = code & 7u, expo = (code >> 3) & 15u;
    const double q = (0u == expo) ? ldexp((double)mant, -9) : ldexp((double)(8u + mant), (int)expo - 10);
    return (code & 0x80u) ? -q : q;
}

/**
 * The MXFP8 encoding of the GEMMs (codes packed by rows, SM100 layout of the
 * scales): the value of every code times its scale against the rounding by
 * value, hicma_mx_quantize_GPU, entry by entry; then the same codes in the
 * layout of the tile. Needs no block-scaled tensor cores.
 */
static void check_encode(cudaStream_t stream, int nrows, int ncols, int elem_size)
{
    const int format = HICMA_MX_FP8_E4M3;
    std::vector<double> X = operand(nrows, ncols);
    /* A block of zeros, zeros, and entries in the top binade of their block,
     * up to its largest mantissa: ties and the top of the format */
    for( int j = 0; j < HICMA_MX_BLOCK && j < ncols; j++ ) X[(size_t)j * nrows + 1 % nrows] = 0.0;
    for( int i = 0; i < nrows; i += 7 ) X[(size_t)(i % ncols) * nrows + i] = 0.0;
    for( int i = 2; i < nrows; i += 5 ) {
        const int j = (i * 13) % ncols;
        const double v[] = { 1.75, 1.875, 1.9375, 1.999, 1.5, 1.0, 1.0625, 1.8125 };
        X[(size_t)j * nrows + i] = ldexp(v[i % 8], 14) * ((i % 3) ? 1.0 : -1.0);
    }
    void *dX = upload(X, elem_size);
    const int ldk = hicma_mx_native_ld(ncols), nblk = ldk / HICMA_MX_BLOCK;
    const size_t nc_bytes = hicma_mx_native_code_bytes(format, nrows, ldk), ns_bytes = hicma_mx_native_scale_bytes(nrows, ldk);
    const size_t n = (size_t)nrows * ncols;
    uint8_t *c1, *s1;
    float *dQ;
    CUDA_OK(cudaMalloc((void **)&dQ, n * 4));
    CUDA_OK(cudaMalloc((void **)&c1, nc_bytes)); CUDA_OK(cudaMalloc((void **)&s1, ns_bytes));
    CUDA_OK(cudaMemset(c1, 0xAA, nc_bytes)); CUDA_OK(cudaMemset(s1, 0, ns_bytes));
    hicma_mx_quantize_GPU(format, elem_size, nrows, ncols, dX, nrows, dQ, nrows, stream);
    hicma_mx_encode_native_GPU(format, elem_size, nrows, ncols, dX, nrows, c1, ldk, s1, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> Q(n);
    std::vector<uint8_t> hc1(nc_bytes), hs1(ns_bytes);
    CUDA_OK(cudaMemcpy(Q.data(), dQ, n * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hc1.data(), c1, hc1.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hs1.data(), s1, hs1.size(), cudaMemcpyDeviceToHost));

    size_t bad_values = 0, bad_pad = 0, top = 0;
    for( int i = 0; i < nrows; i++ ) {
        for( int j = 0; j < ldk; j++ ) {
            const unsigned code = hc1[(size_t)i * ldk + j];
            if( j >= ncols ) { if( 0 != code ) bad_pad++; continue; }
            const int b = j / HICMA_MX_BLOCK;
            const size_t off = ((size_t)(b / 4) + (size_t)(i / 128) * (nblk / 4)) * 512
                + (i % 32) * 16 + ((i % 128) / 32) * 4 + b % 4;
            if( (float)ldexp(e4m3_value(code), (int)hs1[off] - 127) != Q[(size_t)j * nrows + i] ) bad_values++;
            if( 0x7Eu == (code & 0x7Fu) ) top++;
        }
    }
    const bool ok = 0 == bad_values && 0 == bad_pad;
    printf("%-4s %-10s encode   %d x %d, %d-byte entries: %zu values differ from the rounding by value, %zu padding codes are not zero (%zu codes at fmax)\n",
            ok ? "PASS" : "FAIL", hicma_mx_formats[format].name, nrows, ncols, elem_size, bad_values, bad_pad, top);
    if( !ok ) nb_failed++;

    /* The codes in the layout of the tile, with a leading dimension above the
     * rows: same codes, same scales, the rest untouched */
    const int ldr = nrows + 3;
    uint8_t *c2, *s2;
    CUDA_OK(cudaMalloc((void **)&c2, (size_t)ldr * ldk)); CUDA_OK(cudaMalloc((void **)&s2, ns_bytes));
    CUDA_OK(cudaMemset(c2, 0xAA, (size_t)ldr * ldk)); CUDA_OK(cudaMemset(s2, 0, ns_bytes));
    hicma_mx_encode_cols_GPU(format, elem_size, nrows, ncols, dX, nrows, c2, ldr, ldk, s2, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> hc2((size_t)ldr * ldk), hs2(ns_bytes);
    CUDA_OK(cudaMemcpy(hc2.data(), c2, hc2.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hs2.data(), s2, hs2.size(), cudaMemcpyDeviceToHost));
    size_t bad2 = 0, out2 = 0;
    for( int j = 0; j < ldk; j++ ) {
        for( int i = 0; i < ldr; i++ ) {
            const uint8_t v = hc2[(size_t)j * ldr + i];
            if( i < nrows ) { if( v != hc1[(size_t)i * ldk + j] ) bad2++; }
            else if( 0xAA != v ) out2++;
        }
    }
    const bool ok2 = 0 == bad2 && 0 == out2 && hs2 == hs1;
    printf("%-4s %-10s encode   %d x %d, %d-byte entries, codes in the layout of the tile: %zu codes differ, %zu written outside, scales %s\n",
            ok2 ? "PASS" : "FAIL", hicma_mx_formats[format].name, nrows, ncols, elem_size, bad2, out2, hs2 == hs1 ? "equal" : "differ");
    if( !ok2 ) nb_failed++;
    cudaFree(c2); cudaFree(s2);
    cudaFree(dX); cudaFree(dQ); cudaFree(c1); cudaFree(s1);
}

/* ---- Timing ---- */

/* ---- NVFP4: hicma_nvfp4_encode_GPU and hicma_nvfp4_quantize_GPU against the
 * same arithmetic on the host (hicma_parsec_mx.h), bit for bit ---- */

template <typename R>
static unsigned nvfp4_ref_block(const R *a, int nvalid, R inv_tile, unsigned *codes, R *scale_value)
{
    R amax = (R)0;
    for( int j = 0; j < nvalid; j++ ) if( std::fabs(a[j]) > amax ) amax = std::fabs(a[j]);
    unsigned sc = 0x38u;
    if( amax > (R)0 ) {
        R d = amax * inv_tile / (R)6;
        if( !(d < (R)448) ) d = (R)448;
        const int e = std::max((int)std::ilogb(d), -6);
        sc = ((unsigned)(e + 6) << 3) + (unsigned)std::rint(d * std::ldexp((R)1, 3 - e));
        sc = sc < 1u ? 1u : (sc > 126u ? 126u : sc);
    }
    const unsigned sm = sc & 7u, sx = sc >> 3;
    const R sval = (0u == sx) ? std::ldexp((R)sm, -9) : std::ldexp((R)(8u + sm), (int)sx - 10);
    *scale_value = sval;
    const R r = inv_tile / sval;
    for( int j = 0; j < HICMA_NVFP4_BLOCK; j++ ) {
        unsigned code = 0u;
        if( j < nvalid ) {
            const R y = std::fabs(a[j]) * r;
            if( !(y < (R)6) ) {
                code = 7u;
            } else {
                const int e = (y > (R)0) ? std::max((int)std::ilogb(y), 0) : 0;
                code = ((unsigned)e << 1) + (unsigned)std::rint(y * std::ldexp((R)1, 1 - e));
            }
            if( a[j] < (R)0 ) code |= 8u;
        }
        codes[j] = code;
    }
    return sc;
}

static float nvfp4_ref_value(unsigned code)
{
    static const float v[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return (code & 8u) ? -v[code & 7u] : v[code & 7u];
}

/* Reference of a tile whose entries, in the type of the source, are src (column major) */
template <typename R>
static void nvfp4_reference(const std::vector<R> &src, int nrows, int ncols, int ldk,
        std::vector<uint8_t> &codes, std::vector<uint8_t> &scales, float *tile_scale, std::vector<float> &values)
{
    float amax = 0.0f;
    for( const R &x : src ) amax = std::max(amax, (float)std::fabs(x));
    int t = 0;
    if( amax > 0.0f ) t = std::min(100, std::max(-100, (int)std::ilogb(amax) - 10));
    const float X = std::ldexp(1.0f, t);
    *tile_scale = X;
    const R inv_tile = (R)1 / (R)X;
    const int nblk = ldk / HICMA_NVFP4_BLOCK;
    for( int i = 0; i < nrows; i++ ) {
        for( int b = 0; b < nblk; b++ ) {
            R a[HICMA_NVFP4_BLOCK];
            const int col0 = b * HICMA_NVFP4_BLOCK;
            const int nvalid = std::max(0, std::min(HICMA_NVFP4_BLOCK, ncols - col0));
            for( int j = 0; j < nvalid; j++ ) a[j] = src[(size_t)(col0 + j) * nrows + i];
            unsigned c[HICMA_NVFP4_BLOCK];
            R sval;
            const unsigned sc = nvfp4_ref_block<R>(a, nvalid, inv_tile, c, &sval);
            scales[ ((size_t)(b / 4) + (size_t)(i / 128) * (nblk / 4)) * 512 + (i % 32) * 16 + ((i % 128) / 32) * 4 + b % 4 ] = (uint8_t)sc;
            for( int j = 0; j < HICMA_NVFP4_BLOCK; j++ ) {
                const size_t nib = (size_t)i * ldk + col0 + j;
                codes[nib / 2] = (uint8_t)((codes[nib / 2] & ~(0xFu << (4 * (nib & 1)))) | (c[j] << (4 * (nib & 1))));
                if( j < nvalid ) values[(size_t)(col0 + j) * nrows + i] = nvfp4_ref_value(c[j]) * ((float)sval * X);
            }
        }
    }
}

/* what: 0 the operand of the GEMM tests, 1 zeros, 2 one entry, 3 blocks far
 * below the largest entry (scales down to the smallest), 4 equal entries */
static void check_nvfp4(cudaStream_t stream, int nrows, int ncols, int elem_size, int what)
{
    std::vector<double> X = operand(nrows, ncols);
    if( 1 == what ) std::fill(X.begin(), X.end(), 0.0);
    if( 2 == what ) { std::fill(X.begin(), X.end(), 0.0); X[(size_t)(ncols / 2) * nrows + nrows / 3] = -3.7e-3; }
    if( 3 == what ) {
        for( int i = 0; i < nrows; i++ ) for( int j = 0; j < ncols; j++ ) {
            X[(size_t)j * nrows + i] = (urand() - 0.5) * ldexp(1.0, -((i + j / HICMA_NVFP4_BLOCK) % 24));
        }
    }
    if( 4 == what ) std::fill(X.begin(), X.end(), 0.3);
    const int ldk = hicma_mx_native_ld(ncols);
    const size_t cb = (size_t)nrows * ldk / 2, sb = hicma_nvfp4_scale_bytes(nrows, ldk), guard = 64;
    std::vector<uint8_t> rc(cb + guard, 0xEE), rs(sb, 0xEE);
    std::fill(rc.begin(), rc.begin() + cb, 0);
    std::vector<float> rv((size_t)nrows * ncols, 0.0f);
    float rX = 0.0f;
    if( 8 == elem_size ) {
        nvfp4_reference<double>(X, nrows, ncols, ldk, rc, rs, &rX, rv);
    } else {
        std::vector<float> f(X.size());
        for( size_t i = 0; i < X.size(); i++ ) f[i] = (4 == elem_size) ? (float)X[i] : __half2float(__float2half((float)X[i]));
        nvfp4_reference<float>(f, nrows, ncols, ldk, rc, rs, &rX, rv);
    }

    void *dS = upload(X, elem_size);
    uint8_t *dc, *ds;
    float *dv, *tile;
    CUDA_OK(cudaMalloc((void **)&dc, cb + guard));
    CUDA_OK(cudaMalloc((void **)&ds, sb));
    CUDA_OK(cudaMalloc((void **)&dv, rv.size() * 4));
    CUDA_OK(cudaMalloc((void **)&tile, 4 * sizeof(float)));
    CUDA_OK(cudaMemset(dc, 0xEE, cb + guard));
    CUDA_OK(cudaMemset(ds, 0xEE, sb));
    CUDA_OK(cudaMemset(tile, 0, 4 * sizeof(float)));
    hicma_nvfp4_encode_GPU(elem_size, nrows, ncols, dS, nrows, dc, ldk, ds, tile, stream);
    hicma_nvfp4_quantize_GPU(elem_size, nrows, ncols, dS, nrows, dv, nrows, tile + 2, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> gc(cb + guard), gs(sb);
    std::vector<float> gv(rv.size());
    float gt[4];
    CUDA_OK(cudaMemcpy(gc.data(), dc, cb + guard, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gs.data(), ds, sb, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gv.data(), dv, gv.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gt, tile, sizeof(gt), cudaMemcpyDeviceToHost));

    size_t bad_codes = 0, bad_scales = 0, bad_values = 0;
    for( size_t i = 0; i < gc.size(); i++ ) bad_codes += (gc[i] != rc[i]);
    for( size_t i = 0; i < gs.size(); i++ ) bad_scales += (gs[i] != rs[i]);
    for( size_t i = 0; i < gv.size(); i++ ) bad_values += (0 != memcmp(&gv[i], &rv[i], 4));
    /* How much of the E4M3 range the scales use, and the error of the format */
    int smin = 255, smax = 0;
    for( uint8_t c : rs ) if( 0xEE != c ) { smin = std::min<int>(smin, c); smax = std::max<int>(smax, c); }
    double num = 0.0, den = 0.0;
    for( size_t i = 0; i < rv.size(); i++ ) { num += (rv[i] - X[i]) * (rv[i] - X[i]); den += X[i] * X[i]; }
    const bool tile_ok = (gt[1] == rX && gt[3] == rX && 0.0f == gt[0] && 0.0f == gt[2]);
    const bool ok = (0 == bad_codes && 0 == bad_scales && 0 == bad_values && tile_ok);
    printf("%-4s nvfp4      encode and values against the host, %4d x %-4d FP%-2d data %d: %zu codes, %zu scales, %zu values differ; "
           "tile scale %g%s; scale codes %d..%d; ||fl(X)-X||/||X|| = %.3f\n",
            ok ? "PASS" : "FAIL", nrows, ncols, 8 * elem_size, what, bad_codes, bad_scales, bad_values,
            (double)rX, tile_ok ? "" : " (differs)", smin, smax, den > 0.0 ? sqrt(num / den) : 0.0);
    if( !ok ) nb_failed++;
    cudaFree(dS); cudaFree(dc); cudaFree(ds); cudaFree(dv); cudaFree(tile);
}

template <class F>
static double time_ms(cudaStream_t stream, F &&f)
{
    f();                                   /* Warm up */
    CUDA_OK(cudaStreamSynchronize(stream));
    const int reps = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for( int r = 0; r < reps; r++ ) f();
    CUDA_OK(cudaStreamSynchronize(stream));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static void report_time(const char *what, int n, double ms)
{
    printf("  %-44s %9.3f ms  %8.1f Tflop/s\n", what, ms, 2.0 * n * (double)n * n / (ms * 1.0e-3) / 1.0e12);
}

/** Times of the tiers of the dense GEMM on an n x n x n tile, FP32 operands in, FP32 C */
static void time_gemms(cublasHandle_t cb, cudaStream_t stream, int n)
{
    printf("\nTiming, C(%d x %d) -= A B^T, k = %d, FP32 operands and FP32 C, mean of 10:\n", n, n, n);
    const std::vector<double> A = operand(n, n), B = operand(n, n);
    float *dA = (float *)upload(A, 4), *dB = (float *)upload(B, 4), *dC;
    __half *hA = (__half *)upload(A, 2), *hB = (__half *)upload(B, 2);
    CUDA_OK(cudaMalloc((void **)&dC, (size_t)n * n * 4));
    CUDA_OK(cudaMemset(dC, 0, (size_t)n * n * 4));
    const float alpha = -1.0f, beta = 1.0f;

    report_time("FP64 cublasDgemm", n, [&] {
            double *gA = (double *)upload(A, 8), *gB = (double *)upload(B, 8), *gC;
            CUDA_OK(cudaMalloc((void **)&gC, (size_t)n * n * 8));
            CUDA_OK(cudaMemset(gC, 0, (size_t)n * n * 8));
            const double da = -1.0, db = 1.0;
            const double ms = time_ms(stream, [&] {
                    BLAS_OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &da, gA, n, gB, n, &db, gC, n)); });
            cudaFree(gA); cudaFree(gB); cudaFree(gC);
            return ms; }());
    report_time("FP32 cublasSgemm", n, time_ms(stream, [&] {
            BLAS_OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n)); }));
    report_time("FP16 cublasGemmEx (FP16 operands ready)", n, time_ms(stream, [&] {
            BLAS_OK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, hA, CUDA_R_16F, n, hB, CUDA_R_16F, n,
                        &beta, dC, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); }));

    /* The cast alone: one operand, by type of the source. The rate counts the
     * bytes read and written (entries, codes, scales). */
    {
        double *gA = (double *)upload(A, 8);
        const void *src[3] = { gA, dA, hA };
        const int size[3] = { 8, 4, 2 };
        for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
            hicma_mx_gemm_t *plan;
            if( 0 != hicma_mx_gemm_create(&plan, f, n, n) ) continue;
            for( int s = 0; s < 3; s++ ) {
                const double ms = time_ms(stream, [&] { hicma_mx_gemm_set_operand(plan, 0, size[s], n, n, src[s], n, stream); });
                const double bytes = (double)n * n * (size[s] + hicma_mx_elem_bits(f) / 8.0 + 1.0 / 32.0);
                char what[96];
                snprintf(what, sizeof(what), "%s, encode one FP%d operand", hicma_mx_formats[f].name, 8 * size[s]);
                printf("  %-44s %9.3f ms  %8.2f TB/s\n", what, ms, bytes / (ms * 1.0e-3) / 1.0e12);
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            hicma_mx_gemm_destroy(plan);
        }
        cudaFree(gA);
    }

    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        hicma_mx_gemm_t *plan;
        if( 0 != hicma_mx_gemm_create(&plan, f, n, n) ) { nb_failed++; continue; }
        char what[96];
        hicma_mx_gemm_set_operand(plan, 0, 4, n, n, dA, n, stream);
        hicma_mx_gemm_set_operand(plan, 1, 4, n, n, dB, n, stream);
        snprintf(what, sizeof(what), "%s, GEMM alone", hicma_mx_formats[f].name);
        report_time(what, n, time_ms(stream, [&] { hicma_mx_gemm_run(plan, alpha, beta, dC, n, stream); }));
        snprintf(what, sizeof(what), "%s, encode A and B + GEMM", hicma_mx_formats[f].name);
        report_time(what, n, time_ms(stream, [&] {
                hicma_mx_gemm(plan, n, n, n, alpha, dA, 4, n, dB, 4, n, beta, dC, n, stream); }));
        CUDA_OK(cudaStreamSynchronize(stream));
        hicma_mx_gemm_destroy(plan);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(hA); cudaFree(hB);
}

int main(int argc, char **argv)
{
    bool timing = false;
    int time_n = 0;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--time") ) {
            timing = true;
            if( i + 1 < argc && argv[i + 1][0] != '-' ) time_n = atoi(argv[++i]);
        } else if( 0 == strcmp(argv[i], "--seed") && i + 1 < argc ) {
            rng_state ^= (uint64_t)atoll(argv[++i]) * 0x2545F4914F6CDD1Dull;
        } else {
            fprintf(stderr, "Usage: %s [--time [N]] [--seed S]\n", argv[0]);
            return 2;
        }
    }

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU 0: %s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);

    /* The encoders, on any GPU */
    check_encode(stream, 1000, 1000, 8);
    check_encode(stream, 384, 1024, 4);
    check_encode(stream, 300, 200, 2);
    check_nvfp4(stream, 1000, 1000, 8, 0);
    check_nvfp4(stream, 384, 1024, 4, 0);
    check_nvfp4(stream, 300, 200, 2, 0);
    check_nvfp4(stream, 2048, 2048, 4, 3);
    check_nvfp4(stream, 129, 1000, 8, 3);
    check_nvfp4(stream, 256, 256, 4, 1);
    check_nvfp4(stream, 256, 250, 8, 2);
    check_nvfp4(stream, 100, 40, 4, 4);

    if( !hicma_mx_gemm_supported(HICMA_MX_FP8_E4M3, prop.major, prop.minor) ) {
        printf("\nSKIPPED the GEMMs: no block-scaled GEMM on this device (compute capability 10.0)\n");
        printf("%s: %d failed\n", 0 == nb_failed ? "ENCODERS PASSED" : "FAILED", nb_failed);
        return 0 == nb_failed ? 0 : 1;
    }

    cublasHandle_t cb;
    BLAS_OK(cublasCreate(&cb));
    BLAS_OK(cublasSetStream(cb, stream));

    /* Tiles of mb = 1024 (full, last row, last column, corner), a tile size
     * that is no multiple of 128, and a small one; {m, n, k, ldc} */
    const int cases[][4] = {
        { 1024, 1024, 1024, 1024 }, {  384, 1024, 1024, 1024 }, {  384,  384, 1024, 1024 },
        { 1024,  200, 1024, 1024 }, { 1000, 1000, 1000, 1000 }, {  520, 1000, 1000, 1000 },
        { 2048, 2048, 2048, 2048 }, {  100,   60,   40,  100 },
        /* B with rows that are no multiple of 4: cuBLASLt takes it packed, next
         * to an A in the layout of its tile (it has no algorithm when the
         * rows of A, those of C, are no multiple of 4) */
        { 1000,  999, 1000, 1000 }, {  384,  201, 1024, 1024 },
    };
    const int sizes[][2] = { {8, 8}, {4, 4}, {8, 4}, {2, 4} };   /* Bytes of the entries of A and B */
    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        hicma_mx_gemm_t *plan;
        /* One state for every shape, as a stream of the factorization has */
        if( 0 != hicma_mx_gemm_create(&plan, f, 2048, 2048) ) { nb_failed++; continue; }
        int ic = 0;
        for( const auto &c : cases ) {
            const int *sz = sizes[ic++ % 4];
            check_gemm(cb, stream, plan, f, c[0], c[1], c[2], c[3], sz[0], sz[1]);
        }
        hicma_mx_gemm_destroy(plan);
    }

    if( timing ) {
        if( time_n > 0 ) {
            time_gemms(cb, stream, time_n);
        } else {
            time_gemms(cb, stream, 2048);
            time_gemms(cb, stream, 4096);
        }
    }

    cublasDestroy(cb);
    cudaStreamDestroy(stream);
    printf("\n%s: %d failed\n", 0 == nb_failed ? "ALL PASSED" : "FAILED", nb_failed);
    return 0 == nb_failed ? 0 : 1;
}
