/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx_gemm.cu
 * @brief Native block-scaled GEMMs of MXFP8 and NVFP4 on Blackwell (compute
 *        capability 10.0), through cuBLASLt: C = alpha * fl(A) * fl(B)^T + beta * C.
 *
 * - MXFP8: E4M3 operands with CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 scales,
 *   the same cublasLtMatmul the per-tile-scaled FP8 GEMMs call. The codes of
 *   an operand whose rows are a multiple of 4 are in the layout of its tile
 *   (hicma_mx_encode_cols_GPU: m x ldk for A, n x ldk for B), and
 *   C = alpha * A * B^T + beta * C is the "NT" GEMM: no transposition in the
 *   encode. Other operands are packed (hicma_mx_encode_native_GPU: the
 *   ldk x m matrix A^T) and enter transposed. The four combinations give the
 *   same bits.
 * - NVFP4: E2M1 operands with CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 scales
 *   (hicma_nvfp4_encode_GPU). cuBLASLt takes them packed and transposed only
 *   ("TN"). The scales of the two tiles, powers of two, go into alpha, which
 *   is read on the device.
 *
 * See hicma_parsec_mx.h.
 */
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hicma_parsec_mx.h"

/* cuBLASLt takes block-scaled operands (the scale modes, CUDA_R_4F_E2M1) since
 * CUDA 12.9. With an older toolkit the file still builds, without the GEMMs:
 * hicma_mx_gemm_supported() is 0 on every device. */
#if CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9)
#define MX_LT_BLOCK_SCALED 1
#else
#define MX_LT_BLOCK_SCALED 0
#endif

/* Shapes of C a stream sees: full tiles and the tiles of the last row */
#define MX_LT_PLANS 8
/* cuBLASLt takes block-scaled FP8 operands in the layout of the tile ("NT")
 * when their rows are a multiple of 4, with a leading dimension that is a
 * multiple of 16; 128 is the padding of the other dimension. Its manual
 * limits FP8 to transposed A and plain B ("TN") on compute capabilities 8.9,
 * 9.0 and 12.x only, from release 12.9 on; run here with cuBLAS 13.1 and
 * 13.2. HiCMA-X runs one GEMM per tile shape before the factorization and
 * refuses the option if cuBLASLt has no algorithm (hicma_gpu_mx_warmup). */
#define MX_LT_OWN(rows) (0 == (rows) % 4)
#define MX_LT_LDR(rows) (((rows) + 127) / 128 * 128)

struct mx_lt_plan {
    int m, n, ldk, ldc;
    int own[2];
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t A, B, C;
    cublasLtMatmulHeuristicResult_t heur;
};

struct hicma_mx_gemm_s {
    int format;
    int max_rows, max_ldk;
    /* Operands of the next GEMM: 0 is A, 1 is B */
    uint8_t *codes[2], *scales[2];
    int rows[2], cols[2];
    /* Codes in the layout of the tile (hicma_mx_encode_cols_GPU) */
    int own[2];
    cublasLtHandle_t lt;
    void *lt_ws;
    size_t lt_wsz;
    mx_lt_plan plans[MX_LT_PLANS];
    int nb_plans, next_plan;
    /* NVFP4, on the device: the scales of the tiles of A ([1]) and B ([3]),
     * then alpha times both ([4]) and beta ([5]), which cuBLASLt reads */
    float *tile;
};

/* alpha and beta of an NVFP4 GEMM, on the device */
__global__ void mx_nvfp4_alpha_kernel( float *tile, float alpha, float beta )
{
    tile[4] = alpha * tile[1] * tile[3];
    tile[5] = beta;
}

static void mx_lt_plan_destroy( mx_lt_plan *p )
{
    if( p->C ) cublasLtMatrixLayoutDestroy(p->C);
    if( p->B ) cublasLtMatrixLayoutDestroy(p->B);
    if( p->A ) cublasLtMatrixLayoutDestroy(p->A);
    if( p->op ) cublasLtMatmulDescDestroy(p->op);
    memset(p, 0, sizeof(*p));
}

/* cuBLASLt descriptors and algorithm of an m x n GEMM on the operands of the state */
static mx_lt_plan *mx_lt_plan_get( hicma_mx_gemm_t *plan, int m, int n, int ldk, int ldc )
{
    for( int i = 0; i < plan->nb_plans; i++ ) {
        mx_lt_plan *p = &plan->plans[i];
        if( p->m == m && p->n == n && p->ldk == ldk && p->ldc == ldc
                && p->own[0] == plan->own[0] && p->own[1] == plan->own[1] ) return p;
    }
    mx_lt_plan *p;
    /* A plan that fails to build gives its slot back only when the slot was
     * appended; a slot taken from another plan stays in the list, empty */
    const int appended = plan->nb_plans < MX_LT_PLANS;
    if( appended ) {
        p = &plan->plans[plan->nb_plans++];
    } else {
        p = &plan->plans[plan->next_plan];
        plan->next_plan = (plan->next_plan + 1) % MX_LT_PLANS;
        mx_lt_plan_destroy(p);
    }
    memset(p, 0, sizeof(*p));

#if !MX_LT_BLOCK_SCALED
    (void)m; (void)n; (void)ldk; (void)ldc;
    fprintf(stderr, "MX GEMM: this cuBLASLt (%d.%d) has no block-scaled GEMM; it needs CUDA 12.9 or newer\n",
            CUBLAS_VER_MAJOR, CUBLAS_VER_MINOR);
    if( appended ) plan->nb_plans--;
    return NULL;
#else
    /* C = A * B^T. An operand in the layout of its tile (rows x ldk) is taken
     * as it is; one with packed codes is the ldk x rows matrix of its
     * transpose. All four combinations give the same bits. */
    const cublasOperation_t transa = plan->own[0] ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasOperation_t transb = plan->own[1] ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = plan->own[0] ? MX_LT_LDR(m) : ldk, ldb = plan->own[1] ? MX_LT_LDR(n) : ldk;
    const bool nvfp4 = (HICMA_MX_NVFP4 == plan->format);
    const cublasLtMatmulMatrixScale_t mode = nvfp4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const cudaDataType_t elem = nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    const cublasLtPointerMode_t scalars = nvfp4 ? CUBLASLT_POINTER_MODE_DEVICE : CUBLASLT_POINTER_MODE_HOST;
    const void *sa = plan->scales[0], *sb = plan->scales[1];
    cublasLtMatmulPreference_t pref = NULL;
    int nb_algo = 0;
    bool ok = CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &scalars, sizeof(scalars))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->A, elem,
                                        plan->own[0] ? m : ldk, plan->own[0] ? ldk : m, lda)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->B, elem,
                                        plan->own[1] ? n : ldk, plan->own[1] ? ldk : n, ldb)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->C, CUDA_R_32F, m, n, ldc)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulPreferenceCreate(&pref)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                        &plan->lt_wsz, sizeof(plan->lt_wsz))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulAlgoGetHeuristic(plan->lt, p->op, p->A, p->B, p->C, p->C,
                                        pref, 1, &p->heur, &nb_algo)
        && nb_algo > 0;
    if( pref ) cublasLtMatmulPreferenceDestroy(pref);
    if( !ok ) {
        fprintf(stderr, "MX GEMM: cuBLASLt has no block-scaled %s algorithm for %d x %d x %d on this device\n",
                hicma_mx_formats[plan->format].name, m, n, ldk);
        mx_lt_plan_destroy(p);
        if( appended ) plan->nb_plans--;
        return NULL;
    }
    p->m = m; p->n = n; p->ldk = ldk; p->ldc = ldc;
    p->own[0] = plan->own[0]; p->own[1] = plan->own[1];
    return p;
#endif /* MX_LT_BLOCK_SCALED */
}

extern "C" {

int hicma_mx_gemm_supported( int format, int cc_major, int cc_minor )
{
    /* Block-scaled tensor cores: compute capability 10.0 (sm_100), the one
     * the kernels were built for and run on. Another 10.x device is refused
     * at start-up: the encode kernels have no image for it. */
    return MX_LT_BLOCK_SCALED && (HICMA_MX_FP8_E4M3 == format || HICMA_MX_NVFP4 == format)
        && 10 == cc_major && 0 == cc_minor;
}

void hicma_mx_gemm_destroy( hicma_mx_gemm_t *plan )
{
    if( NULL == plan ) return;
    for( int i = 0; i < plan->nb_plans; i++ ) mx_lt_plan_destroy(&plan->plans[i]);
    if( plan->lt ) cublasLtDestroy(plan->lt);
    cudaFree(plan->lt_ws);
    cudaFree(plan->tile);
    for( int w = 0; w < 2; w++ ) {
        cudaFree(plan->codes[w]);
        cudaFree(plan->scales[w]);
    }
    free(plan);
}

int hicma_mx_gemm_create( hicma_mx_gemm_t **out, int format, int max_rows, int max_cols )
{
    *out = NULL;
    if( (HICMA_MX_FP8_E4M3 != format && HICMA_MX_NVFP4 != format) || max_rows <= 0 || max_cols <= 0 ) {
        fprintf(stderr, "MX GEMM: format %d or sizes %d x %d are not valid\n", format, max_rows, max_cols);
        return -1;
    }

    hicma_mx_gemm_t *plan = (hicma_mx_gemm_t *)calloc(1, sizeof(*plan));
    if( NULL == plan ) return -1;
    plan->format = format;
    plan->max_rows = max_rows;
    plan->max_ldk = hicma_mx_native_ld(max_cols);

    /* The scales start at zero: the rows past those of an operand are read by
     * the kernels, as scales of codes that are zero or out of the tile */
    const size_t code_bytes = hicma_mx_native_code_bytes(format, MX_LT_LDR(max_rows), plan->max_ldk);
    const size_t scale_bytes = (HICMA_MX_NVFP4 == format) ? hicma_nvfp4_scale_bytes(max_rows, plan->max_ldk)
                                                          : hicma_mx_native_scale_bytes(max_rows, plan->max_ldk);
    bool ok = true;
    if( HICMA_MX_NVFP4 == format ) {
        ok = cudaSuccess == cudaMalloc((void **)&plan->tile, 8 * sizeof(float))
            && cudaSuccess == cudaMemset(plan->tile, 0, 8 * sizeof(float));
    }
    for( int w = 0; w < 2 && ok; w++ ) {
        ok = cudaSuccess == cudaMalloc((void **)&plan->codes[w], code_bytes)
            && cudaSuccess == cudaMalloc((void **)&plan->scales[w], scale_bytes)
            && cudaSuccess == cudaMemset(plan->codes[w], 0, code_bytes)
            && cudaSuccess == cudaMemset(plan->scales[w], 0, scale_bytes);
    }
    if( ok ) {
        plan->lt_wsz = 32 * 1024 * 1024;
        ok = CUBLAS_STATUS_SUCCESS == cublasLtCreate(&plan->lt)
            && cudaSuccess == cudaMalloc(&plan->lt_ws, plan->lt_wsz);
    }
    if( !ok ) {
        fprintf(stderr, "MX GEMM: cannot allocate the buffers of %s for tiles of %d x %d\n",
                hicma_mx_formats[format].name, max_rows, max_cols);
        hicma_mx_gemm_destroy(plan);
        return -1;
    }
    *out = plan;
    return 0;
}

int hicma_mx_gemm_set_operand( hicma_mx_gemm_t *plan, int which, int src_elem_size,
        int nrows, int ncols, const void *S, int lds, cudaStream_t stream )
{
    if( which < 0 || which > 1 || nrows <= 0 || ncols <= 0
            || nrows > plan->max_rows || hicma_mx_native_ld(ncols) > plan->max_ldk ) {
        fprintf(stderr, "MX GEMM: operand %d of %d x %d does not fit the state (%d rows, %d columns)\n",
                which, nrows, ncols, plan->max_rows, plan->max_ldk);
        return -1;
    }
    if( HICMA_MX_NVFP4 == plan->format ) {
        plan->own[which] = 0;
        hicma_nvfp4_encode_GPU( src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], hicma_mx_native_ld(ncols), plan->scales[which], plan->tile + 2 * which, stream );
    } else if( MX_LT_OWN(nrows) ) {
        hicma_mx_encode_cols_GPU( plan->format, src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], MX_LT_LDR(nrows), hicma_mx_native_ld(ncols), plan->scales[which], stream );
        plan->own[which] = 1;
    } else {
        plan->own[which] = 0;
        hicma_mx_encode_native_GPU( plan->format, src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], hicma_mx_native_ld(ncols), plan->scales[which], stream );
    }
    plan->rows[which] = nrows;
    plan->cols[which] = ncols;
    return 0;
}

int hicma_mx_gemm_run( hicma_mx_gemm_t *plan, float alpha, float beta, float *C, int ldc,
        cudaStream_t stream )
{
    const int m = plan->rows[0], n = plan->rows[1];
    if( plan->cols[0] != plan->cols[1] || m <= 0 || n <= 0 || ldc < m ) {
        fprintf(stderr, "MX GEMM: operands of %d x %d and %d x %d, leading dimension %d of C\n",
                m, plan->cols[0], n, plan->cols[1], ldc);
        return -1;
    }
    const int ldk = hicma_mx_native_ld(plan->cols[0]);

    mx_lt_plan *p = mx_lt_plan_get(plan, m, n, ldk, ldc);
    if( NULL == p ) return -1;
    const void *palpha = &alpha, *pbeta = &beta;
    if( HICMA_MX_NVFP4 == plan->format ) {
        mx_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(plan->tile, alpha, beta);
        palpha = plan->tile + 4;
        pbeta = plan->tile + 5;
    }
    cublasStatus_t status = cublasLtMatmul( plan->lt, p->op,
            palpha, plan->codes[0], p->A, plan->codes[1], p->B,
            pbeta, C, p->C, C, p->C,
            &p->heur.algo, plan->lt_ws, plan->lt_wsz, stream );
    if( CUBLAS_STATUS_SUCCESS != status ) {
        fprintf(stderr, "MX GEMM: cublasLtMatmul failed on %d x %d x %d: cublas status %d\n", m, n, ldk, (int)status);
        return -1;
    }
    return 0;
}

int hicma_mx_gemm( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A, int a_elem_size, int lda,
        const void *B, int b_elem_size, int ldb,
        float beta, float *C, int ldc, cudaStream_t stream )
{
    if( 0 != hicma_mx_gemm_set_operand(plan, 0, a_elem_size, m, k, A, lda, stream) ) return -1;
    if( 0 != hicma_mx_gemm_set_operand(plan, 1, b_elem_size, n, k, B, ldb, stream) ) return -1;
    return hicma_mx_gemm_run(plan, alpha, beta, C, ldc, stream);
}

/* ---- Operands encoded once and kept by the caller ----
 * Layout of an encoded operand: codes | block scales | (NVFP4) the two floats
 * of the scale of the tile, each part at a multiple of 256 bytes. */
static size_t mx_align256( size_t b ) { return (b + 255) / 256 * 256; }
static size_t mx_operand_code_bytes( int format, int nrows, int ldk )
{
    return (HICMA_MX_NVFP4 == format) ? mx_align256((size_t)nrows * ldk / 2) : mx_align256((size_t)MX_LT_LDR(nrows) * ldk);
}
static size_t mx_operand_scale_bytes( int format, int nrows, int ldk )
{
    return mx_align256((HICMA_MX_NVFP4 == format) ? hicma_nvfp4_scale_bytes(nrows, ldk) : hicma_mx_native_scale_bytes(nrows, ldk));
}

size_t hicma_mx_operand_bytes( int format, int nrows, int ncols )
{
    const int ldk = hicma_mx_native_ld(ncols);
    return mx_operand_code_bytes(format, nrows, ldk) + mx_operand_scale_bytes(format, nrows, ldk)
           + ((HICMA_MX_NVFP4 == format) ? 256 : 0);
}

int hicma_mx_operand_encode( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, void *buf, cudaStream_t stream )
{
    if( !MX_LT_OWN(nrows) || (HICMA_MX_FP8_E4M3 != format && HICMA_MX_NVFP4 != format) ) return -1;
    const int ldk = hicma_mx_native_ld(ncols);
    const size_t cb = mx_operand_code_bytes(format, nrows, ldk), sb = mx_operand_scale_bytes(format, nrows, ldk);
    uint8_t *codes = (uint8_t *)buf, *scales = codes + cb;
    if( HICMA_MX_NVFP4 == format ) {
        cudaMemsetAsync(codes, 0, cb + sb + 256, stream);
        hicma_nvfp4_encode_GPU(src_elem_size, nrows, ncols, S, lds, codes, ldk, scales, (float *)(scales + sb), stream);
    } else {
        cudaMemsetAsync(scales, 0, sb, stream);
        hicma_mx_encode_cols_GPU(format, src_elem_size, nrows, ncols, S, lds, codes, MX_LT_LDR(nrows), ldk, scales, stream);
    }
    return 0;
}

/* alpha and beta of an NVFP4 GEMM on two encoded operands, on the device */
__global__ void mx_nvfp4_alpha_operands_kernel( float *tile, const float *xa, const float *xb, float alpha, float beta )
{
    tile[4] = alpha * xa[1] * xb[1];
    tile[5] = beta;
}

int hicma_mx_gemm_operands( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A_enc, const void *B_enc, float beta, float *C, int ldc, cudaStream_t stream )
{
#if !MX_LT_BLOCK_SCALED
    (void)plan; (void)m; (void)n; (void)k; (void)alpha; (void)A_enc; (void)B_enc; (void)beta; (void)C; (void)ldc; (void)stream;
    return -1;
#else
    const int nv = (HICMA_MX_NVFP4 == plan->format);
    const int ldk = hicma_mx_native_ld(k);
    const void *enc[2] = { A_enc, B_enc };
    const int rows[2] = { m, n };
    const uint8_t *codes[2], *scales[2];
    const float *tile[2];
    for( int w = 0; w < 2; w++ ) {
        if( NULL != enc[w] ) {
            codes[w] = (const uint8_t *)enc[w];
            scales[w] = codes[w] + mx_operand_code_bytes(plan->format, rows[w], ldk);
            tile[w] = (const float *)(scales[w] + mx_operand_scale_bytes(plan->format, rows[w], ldk));
            plan->own[w] = nv ? 0 : 1;
            plan->rows[w] = rows[w];
            plan->cols[w] = k;
        } else {
            /* The operand hicma_mx_gemm_set_operand left in the state */
            if( plan->rows[w] != rows[w] || plan->cols[w] != k ) {
                fprintf(stderr, "MX GEMM on encoded operands: operand %d of the state is %d x %d, not %d x %d\n",
                        w, plan->rows[w], plan->cols[w], rows[w], k);
                return -1;
            }
            codes[w] = plan->codes[w];
            scales[w] = plan->scales[w];
            tile[w] = plan->tile + 2 * w;
        }
    }
    mx_lt_plan *p = mx_lt_plan_get(plan, m, n, ldk, ldc);
    if( NULL == p ) return -1;
    const void *psa = scales[0], *psb = scales[1];
    if( CUBLAS_STATUS_SUCCESS != cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psa, sizeof(psa))
            || CUBLAS_STATUS_SUCCESS != cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psb, sizeof(psb)) ) return -1;
    const void *palpha = &alpha, *pbeta = &beta;
    if( nv ) {
        mx_nvfp4_alpha_operands_kernel<<<1, 1, 0, stream>>>(plan->tile, tile[0], tile[1], alpha, beta);
        palpha = plan->tile + 4; pbeta = plan->tile + 5;
    }
    cublasStatus_t status = cublasLtMatmul(plan->lt, p->op, palpha, codes[0], p->A, codes[1], p->B, pbeta, C, p->C, C, p->C,
            &p->heur.algo, plan->lt_ws, plan->lt_wsz, stream);
    /* the descriptor goes back to the scales of the state, for the GEMMs that encode in the buffers of the stream */
    psa = plan->scales[0]; psb = plan->scales[1];
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psa, sizeof(psa));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psb, sizeof(psb));
    if( CUBLAS_STATUS_SUCCESS != status ) {
        fprintf(stderr, "MX GEMM on encoded operands: cublasLtMatmul failed on %d x %d x %d: cublas status %d\n", m, n, ldk, (int)status);
        return -1;
    }
    return 0;
#endif
}

} /* extern "C" */
