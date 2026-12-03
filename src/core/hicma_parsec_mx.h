/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx.h
 * @brief Block-scaled formats of the low-precision GEMM tier: MXFP8 (OCP
 *        Microscaling) and NVFP4, with their native GEMMs on Blackwell.
 *
 * An MXFP8 tile is a set of blocks of HICMA_MX_BLOCK elements that share one
 * power-of-two scale X = 2^se (E8M0: byte se + 127). An element x of the block
 * is stored as the FP8 E4M3 rounding of x / X. se is the smallest exponent for
 * which no entry of the block is above fmax * X:
 *
 *     se = floor(log2(amax)) - emax, plus one if amax / 2^se > fmax,
 *
 * for amax the largest magnitude of the block. No entry saturates; entries
 * below fmin are rounded to the subnormals (gradual underflow). This is not
 * the scale the OCP specification suggests (floor(log2(amax)) - emax always,
 * with saturation above fmax), which gave 1.6 to 2.3 times the error in the
 * factorizations at loose accuracy.
 *
 * Blocks run along the rows of a tile: block b of row i holds the columns
 * [b * HICMA_MX_BLOCK, (b+1) * HICMA_MX_BLOCK). In the trailing update
 * C -= A * B^T, the columns of A and B are the dimension that is summed (K),
 * which is the dimension the block-scaled tensor-core GEMMs need the blocks on.
 */
#ifndef HICMA_PARSEC_MX_H
#define HICMA_PARSEC_MX_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Elements that share one scale */
#define HICMA_MX_BLOCK 32

/** Block-scaled formats; the values index hicma_mx_formats[] */
typedef enum hicma_mx_format_e {
    HICMA_MX_NONE = 0,       /**< None: the tier runs in FP8 E4M3 scaled per tile */
    HICMA_MX_FP8_E4M3 = 1,   /**< MXFP8, 4 exponent and 3 mantissa bits */
    HICMA_MX_NVFP4 = 2,      /**< NVFP4 (NVIDIA, not OCP): E2M1 elements in blocks of 16 with an FP8 E4M3 scale, and one scale per tile */
    HICMA_MX_NB_FORMATS = 3
} hicma_mx_format_t;

/** Parameters of an element format */
typedef struct hicma_mx_format_params_s {
    const char *name;
    int ebits;      /**< Exponent bits */
    int mbits;      /**< Mantissa bits, without the implicit one */
    int emax;       /**< Exponent of the largest normal: floor(log2(fmax)) */
    int emin;       /**< Exponent of the smallest normal: fmin = 2^emin */
    double fmax;    /**< Largest normal */
    double fmin;    /**< Smallest normal */
    double u;       /**< Unit roundoff, 2^-(mbits+1) */
    double bits;    /**< Storage bits per element, scale included */
} hicma_mx_format_params_t;

/* E4M3 keeps its largest mantissa in the top binade for NaN: fmax is 448, not
 * 480. NVFP4 has E2M1 elements, which have neither NaN nor infinity, and its
 * own scales: see hicma_nvfp4_encode_GPU. */
static const hicma_mx_format_params_t hicma_mx_formats[HICMA_MX_NB_FORMATS] = {
    { "none",       0, 0, 0,  0,   0.0, 0.0,      0.0,    0.0  },
    { "mxfp8",      4, 3, 8, -6, 448.0, 0.015625, 0.0625, 8.25 },
    { "nvfp4",      2, 1, 2,  0,   6.0, 1.0,      0.25,   4.5  },
};

/**
 * @brief Format of a name: "mxfp8", "nvfp4" or "none"
 * @return The format, or -1 if the name is not one of them
 */
static inline int hicma_mx_format_from_name(const char *name)
{
    for( int f = 0; f < HICMA_MX_NB_FORMATS; f++ ) {
        if( 0 == strcmp(name, hicma_mx_formats[f].name) ) return f;
    }
    return -1;
}

#if defined(__CUDACC__) || defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime_api.h>

/**
 * @brief Round a tile to MXFP8, by value: the reference of the tests
 *
 * T = fl(S), in FP32 and in the layout of S (column major). T holds exactly
 * the values the format represents: an FP32 GEMM on T is the block-scaled
 * GEMM up to the order of the accumulation, which is how
 * tests/testing_mx_native checks the native GEMM. No factorization calls it.
 *
 * @param[in] format         HICMA_MX_FP8_E4M3
 * @param[in] src_elem_size  8 (double), 4 (float) or 2 (half) entries in S
 * @param[in] nrows, ncols   Size of the tile; the blocks run along its rows
 * @param[in] S, lds         Source, column major
 * @param[out] T, ldt        Rounded values, column major
 */
void hicma_mx_quantize_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, cudaStream_t stream );

/* ---- Native block-scaled GEMMs (Blackwell, compute capability 10.0) ---- */

/** Bits of an element of a format, sign included */
static inline int hicma_mx_elem_bits(int format)
{
    return hicma_mx_formats[format].ebits + hicma_mx_formats[format].mbits + 1;
}

/**
 * Columns of a tile's native codes: whole MMA tiles of 128 along K, which
 * makes the number of blocks of 32 a multiple of 4, as the layout of the
 * scales needs.
 */
static inline int hicma_mx_native_ld(int ncols)
{
    return (ncols + 127) / 128 * 128;
}

/** Bytes of the native codes of a tile of nrows rows (rows of ldk elements, packed) */
static inline size_t hicma_mx_native_code_bytes(int format, int nrows, int ldk)
{
    return (size_t)nrows * ldk / 8 * hicma_mx_elem_bits(format);
}

/** Bytes of the native scales of a tile of nrows rows */
static inline size_t hicma_mx_native_scale_bytes(int nrows, int ldk)
{
    return (size_t)((nrows + 127) / 128 * 128) * (ldk / HICMA_MX_BLOCK);
}

/**
 * @brief Encode a tile in MXFP8, as the block-scaled GEMM takes it
 *
 * Same values as hicma_mx_quantize_GPU, in the layout of the SM100
 * block-scaled tensor cores (cuBLASLt VEC32_UE8M0):
 *
 * - codes: row i of the tile is the ldk bytes at i * ldk, zero for
 *   ncols <= j < ldk. Rows are contiguous along K, the summed dimension of
 *   C -= A * B^T for both A and B.
 * - scales: the E8M0 scale of block b of row i is at
 *       ((b / 4) + (i / 128) * (ldk / 128)) * 512
 *           + (i % 32) * 16 + ((i % 128) / 32) * 4 + b % 4,
 *   i.e. tiles of 128 rows by 4 blocks, K-tiles first.
 *
 * @param[in] ldk  Columns of codes: hicma_mx_native_ld(ncols)
 * @param[out] codes   hicma_mx_native_code_bytes(format, nrows, ldk) bytes, at
 *                     an address that is a multiple of 8 (16 for the GEMMs)
 * @param[out] scales  hicma_mx_native_scale_bytes(nrows, ldk) bytes; the rows
 *                     past nrows are not written
 */
void hicma_mx_encode_native_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream );

/**
 * @brief The same codes and scales, with the codes in the layout of the tile
 *
 * codes[i + j * ldr] is the code of entry (i, j), for j < ldk (zero from
 * ncols on). The scales are those of
 * hicma_mx_encode_native_GPU, in the same layout. cuBLASLt takes these
 * operands as they are (no transposition), and the encode costs less than
 * half of the packed one when several streams run.
 */
void hicma_mx_encode_cols_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldr, int ldk, uint8_t *scales,
        cudaStream_t stream );

/* ---- NVFP4: E2M1 elements, one FP8 scale per 16, one scale per tile ---- */

/** Elements of an NVFP4 block */
#define HICMA_NVFP4_BLOCK 16

/** Bytes of the scales of an NVFP4 tile of nrows rows */
static inline size_t hicma_nvfp4_scale_bytes(int nrows, int ldk)
{
    return (size_t)((nrows + 127) / 128 * 128) * (ldk / HICMA_NVFP4_BLOCK);
}

/**
 * @brief Encode a tile in NVFP4, as cuBLASLt takes it (CUDA_R_4F_E2M1 with
 *        CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
 *
 * An entry x of block b of row i (16 columns) is stored as
 *
 *     x ~ value(code) * value(scale of the block) * X,   X = 2^t the scale of the tile.
 *
 * - X: t = floor(log2(amax)) - 10 for amax the largest magnitude of the tile
 *   (as a float), so that the scales of the blocks stay below the largest E4M3
 *   number, 448. A power of two: the GEMM multiplies its alpha by the X of
 *   both operands, exactly.
 * - Scale of a block: (largest magnitude of the block) / (6 X), rounded to the
 *   nearest E4M3 number (ties to even), at least the smallest one, 2^-9. The
 *   largest entry of the block is then within 1/16 of 6, the largest E2M1
 *   number.
 * - Code: x over both scales, rounded to the nearest E2M1 number (ties to
 *   even, saturating at 6), with its sign: 4 bits.
 *
 * The arithmetic is that of the source, FP64 for FP64 tiles and FP32 for
 * FP32 and FP16 tiles: r = 2^-t / value(scale) and y = |x| * r, each rounded
 * once. tests/testing_mx_native repeats it on the host, bit for bit.
 *
 * Layout: the codes of row i are the ldk elements at byte i * ldk / 2, two
 * per byte from the low half; the scale of
 * block b of row i is at the index of hicma_mx_encode_native_GPU for blocks
 * of 16, with ldk / 64 in the place of ldk / 128.
 *
 * @param[in] ldk      Columns of codes: hicma_mx_native_ld(ncols)
 * @param[out] codes   nrows * ldk / 2 bytes, at a multiple of 16
 * @param[out] scales  hicma_nvfp4_scale_bytes(nrows, ldk) bytes
 * @param[in,out] tile 2 floats on the device, zero before the first call: [1]
 *                     is X on return ([0] collects the largest magnitude and
 *                     is zero again on return)
 */
void hicma_nvfp4_encode_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, float *tile,
        cudaStream_t stream );

/**
 * @brief Round a tile to NVFP4, by value (the reference of the tests): the
 *        values the codes and scales of hicma_nvfp4_encode_GPU stand for, in
 *        FP32 and in the layout of S
 *
 * @param[in,out] tile  2 floats on the device, as for hicma_nvfp4_encode_GPU
 */
void hicma_nvfp4_quantize_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, float *tile, cudaStream_t stream );

/**
 * @brief Whether a device runs a format natively: the block-scaled GEMMs of
 *        cuBLASLt (CUDA 12.9 or newer at build time), on compute capability
 *        10.0 (datacenter Blackwell)
 *
 * @param[in] cc_major, cc_minor  Compute capability of the device
 * @return 1 or 0
 */
int hicma_mx_gemm_supported( int format, int cc_major, int cc_minor );

/** State of the native GEMMs of one stream: operand buffers and kernel handles */
typedef struct hicma_mx_gemm_s hicma_mx_gemm_t;

/**
 * @brief Create the state of the native GEMMs of a stream, on the current device
 *
 * @param[in] max_rows  Largest number of rows of an operand (m and n of the GEMM)
 * @param[in] max_cols  Largest number of columns of an operand (k of the GEMM)
 * @return 0, or -1 with a message on stderr
 */
int hicma_mx_gemm_create( hicma_mx_gemm_t **plan, int format, int max_rows, int max_cols );

void hicma_mx_gemm_destroy( hicma_mx_gemm_t *plan );

/**
 * @brief Encode operand `which` (0: A, 1: B) of the next GEMM into the state
 *
 * @param[in] S  nrows x ncols, column major, entries of src_elem_size bytes
 */
int hicma_mx_gemm_set_operand( hicma_mx_gemm_t *plan, int which, int src_elem_size,
        int nrows, int ncols, const void *S, int lds, cudaStream_t stream );

/**
 * @brief C = alpha * A * B^T + beta * C on the operands of hicma_mx_gemm_set_operand
 *
 * @param[in,out] C  m x n, FP32, column major
 * @return 0, or -1 with a message on stderr
 */
int hicma_mx_gemm_run( hicma_mx_gemm_t *plan, float alpha, float beta, float *C, int ldc,
        cudaStream_t stream );

/**
 * @brief Native block-scaled GEMM: C = alpha * fl(A) * fl(B)^T + beta * C
 *
 * fl() rounds to the format of the state, in blocks along the columns of A
 * and B. Up to the order of the FP32 accumulation this is cublasSgemm on the
 * output of hicma_mx_quantize_GPU or hicma_nvfp4_quantize_GPU.
 *
 * @param[in] A  m x k, column major, entries of a_elem_size bytes (8, 4 or 2)
 * @param[in] B  n x k, column major, entries of b_elem_size bytes
 * @param[in,out] C  m x n, FP32, column major
 */
int hicma_mx_gemm( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A, int a_elem_size, int lda,
        const void *B, int b_elem_size, int ldb,
        float beta, float *C, int ldc, cudaStream_t stream );

/**
 * @brief Bytes of an operand of nrows x ncols encoded by hicma_mx_operand_encode
 *
 * Its codes, then its block scales, then (NVFP4) the two floats of the scale
 * of the tile, each part at a multiple of 256 bytes: the slot of the GPU
 * operand cache of HiCMA-X for --mx_format.
 */
size_t hicma_mx_operand_bytes( int format, int nrows, int ncols );

/**
 * @brief Encode an operand once, for every GEMM that reads it
 *
 * The codes and scales hicma_mx_gemm computes for an operand, written to buf
 * (hicma_mx_operand_bytes) instead of the buffers of a stream. -1 for rows
 * that are not a multiple of 4, which cuBLASLt does not take in this layout.
 *
 * @param[in] src_elem_size  8 (double), 4 (float) or 2 (half) entries in S
 */
int hicma_mx_operand_encode( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, void *buf, cudaStream_t stream );

/**
 * @brief C = alpha * fl(A) * fl(B)^T + beta * C on two encoded operands
 *
 * A_enc (m x k) and B_enc (n x k) come from hicma_mx_operand_encode with the
 * format of the plan; the result has the bits of hicma_mx_gemm on the tiles
 * they were encoded from. NULL for A_enc or B_enc takes that operand from the
 * state instead, where hicma_mx_gemm_set_operand encoded it (same sizes): a
 * GEMM with one operand kept by the caller and the other encoded for it.
 */
int hicma_mx_gemm_operands( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A_enc, const void *B_enc, float beta, float *C, int ldc, cudaStream_t stream );

#endif /* CUDA */

#ifdef __cplusplus
}
#endif

#endif /* HICMA_PARSEC_MX_H */
