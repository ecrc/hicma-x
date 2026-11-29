/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 */

/**
 * @file testing_fp8_cast.cu
 * @brief The cast of a tile to FP8 E4M3 (hicma_fp8_scaled_convert_GPU), bit for bit.
 *
 * The cast has two kernels that must write the same bytes: one stores a code
 * per thread, the other 8 codes per store and is taken when the output is
 * aligned on 8 bytes. Both are compared with the codes computed on the host by
 * __nv_cvt_float_to_fp8 of the CUDA toolkit, for FP64, FP32 and FP16 tiles,
 * with and without the scale of the tile, full and edge tiles. Any CUDA GPU.
 *
 * Usage: testing_fp8_cast [--time]
 *   --time   also time both kernels on tiles of 2048 and 4096
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

extern "C" void hicma_fp8_scaled_convert_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, void *T, int ldt, int padded_rows, int padded_cols,
        float *scale, int scaling, cudaStream_t stream );

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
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

/** A tile whose entries spread over 12 binades, with zeros and ties of E4M3 */
static std::vector<double> tile(int lds, int ncols)
{
    std::vector<double> X((size_t)lds * ncols);
    for( size_t i = 0; i < X.size(); i++ ) {
        const double v = (0.5 + 0.5 * urand()) * ldexp(1.0, -(int)(urand() * 12.0));
        X[i] = (urand() < 0.5) ? -v : v;
        if( 0 == i % 37 ) X[i] = 0.0;
        if( 0 == i % 41 ) X[i] = ldexp(1.0625, -(int)(i % 9));   /* Halfway between two codes */
    }
    X[X.size() / 2] = 1.96875;   /* Largest: above 448 / 256 */
    return X;
}

/** Upload X with entries of elem_size bytes; H gets the values as the device holds them */
static void *upload(const std::vector<double> &X, int elem_size, std::vector<double> &H)
{
    void *d = NULL;
    H = X;
    CUDA_OK(cudaMalloc(&d, X.size() * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(d, X.data(), X.size() * 8, cudaMemcpyHostToDevice));
    } else if( 4 == elem_size ) {
        std::vector<float> f(X.begin(), X.end());
        for( size_t i = 0; i < X.size(); i++ ) H[i] = f[i];
        CUDA_OK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> h(X.size());
        for( size_t i = 0; i < X.size(); i++ ) { h[i] = __float2half((float)X[i]); H[i] = __half2float(h[i]); }
        CUDA_OK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
    return d;
}

/** The scale of hicma_fp8_scale_GPU_kernel: the largest power of two s with s * amax <= 448 */
static float host_scale(float amax)
{
    float s = 1.0f;
    if( amax > 0.0f && std::isfinite(amax) ) {
        const float r = 448.0f / amax;
        int e = 126;
        if( std::isfinite(r) ) { frexpf(r, &e); e -= 1; }
        e = e < -126 ? -126 : (e > 126 ? 126 : e);
        s = ldexpf(1.0f, e);
    }
    return s;
}

static void check(cudaStream_t stream, int elem_size, int nrows, int ncols, int lds, int ldt, int prows, int pcols, int scaling)
{
    std::vector<double> H;
    void *dS = upload(tile(lds, ncols), elem_size, H);
    /* T + 8 is aligned on 8 bytes, T + 1 is not: the two kernels */
    const size_t nbytes = (size_t)prows * ldt + 16;
    uint8_t *dT[2]; float *scale;
    CUDA_OK(cudaMalloc((void **)&scale, 8 * sizeof(float)));
    std::vector<uint8_t> out[2];
    for( int k = 0; k < 2; k++ ) {
        CUDA_OK(cudaMalloc((void **)&dT[k], nbytes));
        CUDA_OK(cudaMemset(dT[k], 0xAA, nbytes));
        hicma_fp8_scaled_convert_GPU(elem_size, nrows, ncols, dS, lds, dT[k] + (k ? 1 : 8), ldt, prows, pcols, scale, scaling, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        out[k].resize(nbytes);
        CUDA_OK(cudaMemcpy(out[k].data(), dT[k], nbytes, cudaMemcpyDeviceToHost));
    }
    float hscale[3];
    CUDA_OK(cudaMemcpy(hscale, scale, sizeof(hscale), cudaMemcpyDeviceToHost));

    /* Reference on the host */
    float amax = 0.0f;
    if( scaling ) for( int j = 0; j < ncols; j++ ) for( int i = 0; i < nrows; i++ ) amax = fmaxf(amax, (float)fabs(H[(size_t)j * lds + i]));
    const float s = host_scale(amax);
    size_t bad[2] = { 0, 0 }, bad_pad[2] = { 0, 0 }, bad_out[2] = { 0, 0 };
    for( int k = 0; k < 2; k++ ) {
        const uint8_t *T = out[k].data() + (k ? 1 : 8);
        std::vector<char> written(nbytes, 0);
        for( int i = 0; i < prows; i++ ) {
            for( int j = 0; j < pcols; j++ ) {
                written[(k ? 1 : 8) + (size_t)i * ldt + j] = 1;
                const uint8_t got = T[(size_t)i * ldt + j];
                if( i < nrows && j < ncols ) {
                    const double v = H[(size_t)j * lds + i];
                    const float y = (8 == elem_size) ? (float)(v * (double)s) : (float)v * s;
                    if( got != (uint8_t)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3) ) bad[k]++;
                } else if( 0 != got ) bad_pad[k]++;
            }
        }
        for( size_t b = 0; b < nbytes; b++ ) if( !written[b] && 0xAA != out[k][b] ) bad_out[k]++;
    }
    const bool scale_ok = hscale[1] == s && hscale[2] == 1.0f / s;
    const bool ok = scale_ok && 0 == bad[0] + bad[1] + bad_pad[0] + bad_pad[1] + bad_out[0] + bad_out[1];
    printf("%-4s FP%-2d %4d x %-4d (ld %d) to %d x %d (ld %d), %s: codes off the host reference %zu (words) %zu (bytes), "
           "padding not zero %zu %zu, bytes written outside %zu %zu, scale %g %s\n",
            ok ? "PASS" : "FAIL", 8 * elem_size, nrows, ncols, lds, prows, pcols, ldt, scaling ? "scaled  " : "unscaled",
            bad[0], bad[1], bad_pad[0], bad_pad[1], bad_out[0], bad_out[1], (double)hscale[1], scale_ok ? "same" : "DIFFERS");
    if( !ok ) nb_failed++;
    cudaFree(dS); cudaFree(dT[0]); cudaFree(dT[1]); cudaFree(scale);
}

static void time_cast(cudaStream_t stream, int n)
{
    printf("\nTiming, one %d x %d tile to FP8 E4M3, mean of 100:\n", n, n);
    for( int elem_size : { 8, 4, 2 } ) {
        std::vector<double> H;
        void *dS = upload(tile(n, n), elem_size, H);
        uint8_t *dT; float *scale;
        CUDA_OK(cudaMalloc((void **)&dT, (size_t)n * n + 16)); CUDA_OK(cudaMalloc((void **)&scale, 8 * sizeof(float)));
        for( int scaling = 0; scaling < 2; scaling++ ) {
            double us[2];
            for( int k = 0; k < 2; k++ ) {
                auto f = [&] { hicma_fp8_scaled_convert_GPU(elem_size, n, n, dS, n, dT + (k ? 1 : 8), n, n, n, scale, scaling, stream); };
                f(); CUDA_OK(cudaStreamSynchronize(stream));
                const int reps = 100;
                const auto t0 = std::chrono::steady_clock::now();
                for( int r = 0; r < reps; r++ ) f();
                CUDA_OK(cudaStreamSynchronize(stream));
                us[k] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            }
            printf("  FP%-2d source, %s   8 codes per store %7.1f us   1 code per store %7.1f us\n",
                    8 * elem_size, scaling ? "scale of the tile" : "unscaled         ", us[0], us[1]);
        }
        cudaFree(dS); cudaFree(dT); cudaFree(scale);
    }
}

int main(int argc, char **argv)
{
    const bool timing = argc > 1 && 0 == strcmp(argv[1], "--time");
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    for( int elem_size : { 8, 4, 2 } ) {
        for( int scaling = 0; scaling < 2; scaling++ ) {
            check(stream, elem_size, 256, 256, 256, 256, 256, 256, scaling);   /* Full tile */
            check(stream, elem_size, 70, 96, 100, 96, 96, 96, scaling);        /* Edge tile, padded, lds > nrows */
            check(stream, elem_size, 200, 200, 200, 208, 208, 208, scaling);   /* Padded to a multiple of 16, not of 32 */
            check(stream, elem_size, 33, 50, 33, 60, 40, 60, scaling);         /* ld no multiple of 8: one code per store both times */
        }
    }
    if( timing ) { time_cast(stream, 2048); time_cast(stream, 4096); }
    CUDA_OK(cudaStreamDestroy(stream));
    printf("\n%s: %d failed\n", nb_failed ? "FAILED" : "ALL PASSED", nb_failed);
    return nb_failed ? 1 : 0;
}
