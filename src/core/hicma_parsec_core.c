/**
 * @copyright (c) 2023-2025     Saint Louis University (SLU)
 * @copyright (c) 2023-2025     Massachusetts Institute of Technology (MIT)
 * @copyright (c) 2023-2025     Nvidia Corporation
 * @copyright (c) 2018-2025     King Abdullah University of Science and Technology (KAUST)
 * @copyright (c) 2018-2023     The University of Tennessee and The University of Tennessee Research Foundation
 *                              All rights reserved.
 **/

#include "hicma_parsec.h"
#include <pthread.h>
#include "hicma_kernel_time.h"
#include "potrf_L_dense_mp_gpu_fp8_adaptive.h"

/* Compile-time alternatives (-DNAME=value):
 * CALL_HCORE_DSYRK  1: low-rank SYRK update T -= U (V^T V) U^T with HCORE_dsyrk;
 *                   0: with three GEMMs (needs the mbr and rr work pools).
 * ACC_DP            1: in runtime-decision mode an FP64 CPU GEMM leaves C in
 *                   FP64; 0: C's precision is decided again from its norm.
 * ACC_DP_PANEL      with ACC_DP, an FP32 CPU GEMM into an FP64 C runs in
 *                   panels of this many columns of C (see
 *                   hicma_parsec_sgemm_sub_dp); 0: one GEMM over the tile.
 *                   Default 256 with MKL, 0 with other BLAS. */
#ifndef CALL_HCORE_DSYRK
#define CALL_HCORE_DSYRK 1
#endif
#ifndef ACC_DP
#define ACC_DP 1
#endif
#ifndef ACC_DP_PANEL
#if defined(HICMA_PARSEC_BLAS_MKL)
#define ACC_DP_PANEL 256
#else
#define ACC_DP_PANEL 0
#endif
#endif

/* ACC_DP: C(FP64) -= (double)(A * B^T), the product computed by an FP32 GEMM
 * (beta = 0) into the work tile W, then subtracted from C element by element
 * (the conversion is exact, one rounding per element). The subtraction
 * streams the FP64 C tile through memory and is bound by the memory bandwidth
 * of the core. With ACC_DP_PANEL, the GEMM runs in panels of that many
 * columns and each panel is subtracted right after it is computed, while it
 * is still in cache: about 1 % faster at N = 16384 on a Broadwell node.
 * The panels must give the same FP32 sums as one GEMM. MKL 2024.2 does for
 * panels of 128 or 256 columns on Broadwell, Ice Lake, Zen 2 and Zen 4
 * (narrower ones differ on Broadwell); OpenBLAS 0.3.28 does not, nor BLIS
 * 5.0 for 128 columns, hence ACC_DP_PANEL 0 without MKL. As before, all ldc
 * rows of W are subtracted (m = ldc: runtime decisions need N to be a
 * multiple of NB). Chapter 11 of docs/hicma-x-0.2.0-report.pdf has the
 * measurements. */
static void hicma_parsec_sgemm_sub_dp(int m, int n, int k,
        const float *A, int lda, const float *B, int ldb,
        float *W, double *C, int ldc)
{
    int panel = (ACC_DP_PANEL > 0 && ACC_DP_PANEL < n) ? ACC_DP_PANEL : n;
    for( int j0 = 0; j0 < n; j0 += panel ) {
        int nj = n - j0 < panel ? n - j0 : panel;
        CORE_sgemm(PlasmaNoTrans, PlasmaTrans, m, nj, k,
                (float)1.0, A, lda, B + j0, ldb,
                (float)0.0, W + (size_t)j0 * ldc, ldc);
        for( int j = j0; j < j0 + nj; j++ ) {
            for( int i = 0; i < ldc; i++ ) {
                C[(size_t)j * ldc + i] -= W[(size_t)j * ldc + i];
            }
        }
    }
}

/* Count conversions per worker/stream; slot 0 is reduced after execution. */
void hicma_parsec_count_datatype_conversion(hicma_parsec_params_t *params_tlr,
                                            int counter_id)
{
    if( params_tlr->verbose > 1 ) {
        assert(counter_id >= 0 && counter_id < params_tlr->counter_stride);
        params_tlr->nb_datatype_conversions[counter_id] += 1;
    }
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
/* GPU stream slots live after the CPU-thread slots (see hicma_parsec_counters_allocate). */
int hicma_parsec_gpu_counter_id(hicma_parsec_params_t *params_tlr,
                                parsec_device_cuda_module_t *cuda_device,
                                parsec_cuda_exec_stream_t *cuda_stream)
{
    return params_tlr->counter_gpu_offset
         + cuda_device->cuda_index * PARSEC_GPU_MAX_STREAMS
         + lookup_gpu_workspace_j(cuda_device, cuda_stream);
}

/* Copy the {norm, precision} metadata that TRSM wrote on the device (A_norm
 * and/or B_norm, 2 doubles each) into A_meta/B_meta. The producing task has
 * completed before this task runs, so only the copy itself must be waited
 * for: use the workspace's private non-blocking stream instead of cudaMemcpy,
 * whose legacy default stream waits for every blocking stream of the device. */
static void hicma_gpu_read_norm_meta(parsec_potrf_stream_workspace_t *ws,
                                     const void *A_norm, hicma_tile_meta_t *A_meta,
                                     const void *B_norm, hicma_tile_meta_t *B_meta)
{
    if( NULL == ws || NULL == ws->norm_meta_stream || NULL == ws->norm_meta_host ) {
        if( NULL != A_norm ) cudaMemcpy(A_meta, A_norm, sizeof(hicma_tile_meta_t), cudaMemcpyDeviceToHost);
        if( NULL != B_norm ) cudaMemcpy(B_meta, B_norm, sizeof(hicma_tile_meta_t), cudaMemcpyDeviceToHost);
        return;
    }
    hicma_tile_meta_t *host = (hicma_tile_meta_t *)ws->norm_meta_host;  /* room for two records */
    if( NULL != A_norm ) {
        cudaMemcpyAsync(&host[0], A_norm, sizeof(hicma_tile_meta_t),
                        cudaMemcpyDeviceToHost, ws->norm_meta_stream);
    }
    if( NULL != B_norm ) {
        cudaMemcpyAsync(&host[1], B_norm, sizeof(hicma_tile_meta_t),
                        cudaMemcpyDeviceToHost, ws->norm_meta_stream);
    }
    cudaStreamSynchronize(ws->norm_meta_stream);
    if( NULL != A_norm ) *A_meta = host[0];
    if( NULL != B_norm ) *B_meta = host[1];
}

/* HICMA_NORM_META: "host" (default) reads the host copy when it holds the
 * record, else the device; "device" always reads the device (the behaviour of
 * 0.2.0); "verify" reads the device and also the host copy, and counts the
 * records where both are there and differ. Set to any value, the reads are
 * counted and printed at exit; unset, nothing is counted. Read once under
 * pthread_once: the GPU managers of a rank can reach their first GEMM at the
 * same time. */
enum { HICMA_NORM_META_HOST = 0, HICMA_NORM_META_DEVICE = 1, HICMA_NORM_META_VERIFY = 2 };
static pthread_once_t hicma_norm_meta_once = PTHREAD_ONCE_INIT;
static int hicma_norm_meta_mode_v, hicma_norm_meta_stats_v;
static uint64_t hicma_norm_meta_host_reads;    /* lookups served by the host copy */
static uint64_t hicma_norm_meta_unavailable;   /* lookups whose host copy could not be used */
static uint64_t hicma_norm_meta_device_reads;  /* records read from the device */
static uint64_t hicma_norm_meta_mismatches;    /* verify: host copy usable and different */
static void hicma_norm_meta_init(void)
{
    const char *e = getenv("HICMA_NORM_META");
    hicma_norm_meta_stats_v = (NULL != e);
    hicma_norm_meta_mode_v = (NULL != e && 0 == strcmp(e, "device")) ? HICMA_NORM_META_DEVICE
                           : (NULL != e && 0 == strcmp(e, "verify")) ? HICMA_NORM_META_VERIFY
                           : HICMA_NORM_META_HOST;
}
static inline void hicma_norm_meta_count(uint64_t *counter, uint64_t n)
{
    if( hicma_norm_meta_stats_v && 0 != n ) __atomic_fetch_add(counter, n, __ATOMIC_RELAXED);
}
__attribute__((destructor)) static void hicma_norm_meta_report(void)
{
    static const char *names[] = { "host", "device", "verify" };
    if( hicma_norm_meta_stats_v ) {
        fprintf(stderr, "NORM_META: mode= %s host_reads= %lu unavailable= %lu device_reads= %lu mismatches= %lu\n",
                names[hicma_norm_meta_mode_v], (unsigned long)hicma_norm_meta_host_reads,
                (unsigned long)hicma_norm_meta_unavailable, (unsigned long)hicma_norm_meta_device_reads,
                (unsigned long)hicma_norm_meta_mismatches);
    }
}

/* The {norm, precision} record a GEMM reads comes from TRSM, which pushes it
 * out to the host (its C_norm flow has pushout set), or from another rank, in
 * which case it arrives on the host. Reading it from the device costs a round
 * trip per GEMM (about 23,000 copies and 11,000 synchronizations, 0.4 s of
 * manager-thread time, for N = 40960 on an H100), during which the GPU runs
 * out of work. So the record is taken from the host copy when that copy can be
 * shown to hold it:
 * - Lifetime: the task holds a reference on the copy it reads (`used`), and
 *   the only path that reclaims a host copy, the release of a self-contained
 *   data in PaRSEC's data.c, gives up while a copy of the data has more than
 *   one reference.
 * - No writer during the read: the host copy is pinned as a reader with
 *   parsec_device_data_copy_try_pin_reader(), the variant for a GPU manager
 *   thread, which must not wait. Pushouts and write-backs take a host mirror
 *   only while it has no reader, so the pin fails while one holds it.
 * - The value: the pinned copy is valid (not INVALID, no transfer in flight)
 *   and has the version of the copy the task reads. A pushout gives the mirror
 *   its version and SHARED in its epilog, after the device-to-host copy ended.
 * Returns 0 when any of this does not hold; the caller then reads the device. */
static int hicma_norm_meta_host_copy(parsec_data_copy_t *used, hicma_tile_meta_t *meta)
{
    parsec_data_copy_t *host;
    int ok;

    if( NULL == used || NULL == used->original ) return 0;
    host = PARSEC_DATA_GET_COPY(used->original, 0);
    if( NULL == host ) return 0;
    if( !parsec_device_data_copy_try_pin_reader(host) ) return 0;
    parsec_atomic_rmb();
    ok = (NULL != host->device_private)
      && (PARSEC_DATA_COHERENCY_INVALID != host->coherency_state)
      && (PARSEC_DATA_STATUS_UNDER_TRANSFER != host->data_transfer_status)
      && (host->version == used->version);
    if( ok ) memcpy(meta, host->device_private, sizeof(*meta));
    parsec_device_data_copy_unpin_reader(host);
    return ok;
}

/* hicma_norm_meta_host_copy(), counted: every lookup, by a GEMM or by the
 * stage-in sizing of a remote operand (hicma_trim_remote_operand), adds to
 * host_reads or unavailable when HICMA_NORM_META is set. */
int hicma_norm_meta_from_host(parsec_data_copy_t *used, hicma_tile_meta_t *meta)
{
    pthread_once(&hicma_norm_meta_once, hicma_norm_meta_init);
    const int ok = hicma_norm_meta_host_copy(used, meta);
    hicma_norm_meta_count(ok ? &hicma_norm_meta_host_reads : &hicma_norm_meta_unavailable, 1);
    return ok;
}

/* A_copy/B_copy: the data copies the task reads for A_norm/B_norm. */
static void hicma_norm_meta_read(parsec_potrf_stream_workspace_t *ws,
                                 const void *A_norm, parsec_data_copy_t *A_copy, hicma_tile_meta_t *A_meta,
                                 const void *B_norm, parsec_data_copy_t *B_copy, hicma_tile_meta_t *B_meta)
{
    pthread_once(&hicma_norm_meta_once, hicma_norm_meta_init);
    const int mode = hicma_norm_meta_mode_v;
    const int nA = (NULL != A_norm), nB = (NULL != B_norm);
    hicma_tile_meta_t hA, hB, dA, dB;
    int okA = 0, okB = 0;

    if( HICMA_NORM_META_DEVICE != mode ) {
        okA = nA && hicma_norm_meta_from_host(A_copy, &hA);   /* counted there */
        okB = nB && hicma_norm_meta_from_host(B_copy, &hB);
    }
    /* From the device: every record in device and verify modes, in host mode
     * only those whose host copy could not be used. */
    const int devA = nA && (HICMA_NORM_META_HOST != mode || !okA);
    const int devB = nB && (HICMA_NORM_META_HOST != mode || !okB);
    if( devA || devB ) {
        hicma_gpu_read_norm_meta(ws, devA ? A_norm : NULL, &dA, devB ? B_norm : NULL, &dB);
        hicma_norm_meta_count(&hicma_norm_meta_device_reads, devA + devB);
    }
    if( HICMA_NORM_META_VERIFY == mode ) {
        hicma_norm_meta_count(&hicma_norm_meta_mismatches,
                              (okA && 0 != memcmp(&hA, &dA, sizeof(hA))) + (okB && 0 != memcmp(&hB, &dB, sizeof(hB))));
    }
    if( nA ) *A_meta = devA ? dA : hA;
    if( nB ) *B_meta = devB ? dB : hB;
}

/* The copy a GPU task reads for a flow: the staged device copy (data_out),
 * else the copy it received. */
#define HICMA_FLOW_COPY(task, flow) \
    ((NULL != (task)->data._f_##flow.data_out) ? (task)->data._f_##flow.data_out : (task)->data._f_##flow.data_in)

/* FP16 operands of the run-time-decision GEMM. The decision picks FP16 when
 * ||A||*||B|| is small, so most entries of A and B can be FP16 subnormals
 * (|x| < 6.1e-5). The FP16 matrix instructions of gfx90a flush them to zero,
 * which lost such updates entirely (kind 10 residual 1.3e-6 instead of 4e-9
 * on an MI210). NVIDIA tensor cores keep them, but a subnormal has fewer
 * significant bits the smaller it is (below 2^-25 none), which put D2 at N =
 * 40960, --fixedacc 1e-8 at 4.6 times the requested accuracy on an H100. So
 * scale each operand by the power of two that maps its Frobenius norm, a bound
 * on every entry, to 2^14: exact, no overflow, and entries down to about 2^-28
 * of the norm stay normal; the GEMM's alpha is divided by the two scales. */
static float hicma_fp16_operand_scale(double fnorm)
{
    if( !(fnorm > 0.0) || !isfinite(fnorm) ) {
        return 1.0f;
    }
    /* clamp in double: 16384/fnorm is +inf for fnorm below ~1e-304 */
    double e = floor(log2(16384.0 / fnorm));
    e = !(e < 60.0) ? 60.0 : (e < -60.0 ? -60.0 : e);
    return ldexpf(1.0f, (int)e);
}
#endif

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
/* Global variable from device_cuda_component.c in parsec runtime */
extern int parsec_device_cuda_enabled;
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
/* Global variable from device_hip_component.c in parsec runtime */
extern int parsec_device_hip_enabled;
#endif

static void *hicma_parsec_pinned_memory_allocate(size_t size)
{
    void *ptr = NULL;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( cudaSuccess != cudaMallocHost(&ptr, size) ) {
        return NULL;
    }
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( hipSuccess != hipHostMalloc(&ptr, size, hipHostMallocDefault) ) {
        return NULL;
    }
#else
    ptr = malloc(size);
#endif
    return ptr;
}

void hicma_parsec_host_tile_free(void *ptr, int gpus)
{
    if( NULL == ptr ) {
        return;
    }
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( gpus > 0 ) {
        struct cudaPointerAttributes attr;
        if( cudaSuccess == cudaPointerGetAttributes(&attr, ptr) ) {
            if( cudaMemoryTypeHost == attr.type ) {
                cudaFreeHost(ptr);
                return;
            }
        } else {
            (void)cudaGetLastError();  /* clear the sticky query error */
        }
    }
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( gpus > 0 ) {
        hipPointerAttribute_t attr;
        if( hipSuccess == hipPointerGetAttributes(&attr, ptr) ) {
            if( hipMemoryTypeHost == attr.type ) {
                hipHostFree(ptr);
                return;
            }
        } else {
            (void)hipGetLastError();
        }
    }
#else
    (void)gpus;
#endif
    free(ptr);
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
static void *hicma_parsec_data_allocate_pinned(size_t size)
{
    void *ptr = hicma_parsec_pinned_memory_allocate(size);
    return (NULL != ptr) ? ptr : malloc(size);  /* pageable rather than nothing */
}

static void hicma_parsec_data_free_pinned(void *ptr)
{
    hicma_parsec_host_tile_free(ptr, 1);  /* pinned or pageable, whichever it is */
}
#endif

void hicma_parsec_arenas_pin_all(void)
{
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    /* Arenas constructed before this keep the malloc/free pair they were
     * built with. The data collections are not concerned: see
     * hicma_parsec_register_host_memory. */
    parsec_arena_data_allocate = hicma_parsec_data_allocate_pinned;
    parsec_arena_data_free = hicma_parsec_data_free_pinned;
    /* PaRSEC built the arena of the AUTO receives (--shape_auto) in
     * parsec_init; nothing was allocated from it yet. */
    parsec_arena_auto.data_malloc = hicma_parsec_data_allocate_pinned;
    parsec_arena_auto.data_free = hicma_parsec_data_free_pinned;
#endif
}

void hicma_parsec_no_host_registration(parsec_data_collection_t *dc)
{
    dc->memory_base = NULL;
    dc->memory_range = NULL;
}

void hicma_parsec_register_host_memory(parsec_data_collection_t *dc)
{
    void *ptr = NULL;
    size_t length = 0;
    if( PARSEC_SUCCESS != parsec_data_collection_memory_range(dc, &ptr, &length) || 0 == length ) return;

    int rc = parsec_data_collection_register_memory(dc, length, PARSEC_DEVICES_ALL);
    if( PARSEC_SUCCESS != rc && PARSEC_ERR_EXISTS != rc ) {
        fprintf(stderr, YEL "Pinning the %zu bytes of matrix %s failed (%d): its GPU transfers use pageable memory\n" RESET,
                length, NULL != dc->key_base ? dc->key_base : "", rc);
        hicma_parsec_no_host_registration(dc);
    }
}

void hicma_parsec_unregister_host_memory(parsec_data_collection_t *dc)
{
    int rc = parsec_data_collection_unregister_memory(dc, PARSEC_DEVICES_ALL);
    if( PARSEC_ERR_BUSY == rc ) {
        fprintf(stderr, RED "The host memory of matrix %s is freed while a taskpool still uses it\n" RESET,
                NULL != dc->key_base ? dc->key_base : "");
    }
}

/* The CPU's FP16 GEMMs round to nearest: say so once, not on every GEMM */
static void hicma_parsec_warn_sr_hp_cpu(void)
{
    static int32_t warned = 0;
    if( 0 == __atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED) ) {
        fprintf(stderr, "stochastic_rounding is not supported in HP on CPU: rounding to nearest\n");
    }
}

/* Every early exit of the GPU GEMM kernels below is an error path (unsupported
 * precision, failed reallocation, failed cuBLASLt call). Returning would let the
 * task complete with C never updated, i.e. a silently wrong factorization that
 * can still pass the residual check when the skipped updates are small
 * (FP8 is only selected for small-norm tiles). Abort instead. */
#define HICMA_GPU_GEMM_FATAL() do {                                              \
        fprintf(stderr, "Fatal: GPU GEMM (%d, %d, %d) could not be executed; "   \
                "aborting instead of skipping the update\n", m, n, k);          \
        abort();                                                                 \
    } while(0)

/* The FP32 copy of an FP64 panel tile that a CPU GEMM of kind 10 reads (runs
 * without GPUs, runtime decisions). Either the host operand cache has it
 * (handle: its cache entry, which stays in the cache at least until
 * hicma_cpu_operand_done, so it cannot be evicted while the GEMM reads it), or,
 * with the cache off or full, it was converted for this GEMM alone into a work
 * buffer of `pool` (buf). */
typedef struct hicma_cpu_operand_s {
    void *buf;
    parsec_memory_pool_t *pool;
    void *handle;
} hicma_cpu_operand_t;

/* Panel tile (row, k), S, in FP32: from the host operand cache, which
 * converts a tile once for the GEMMs of the process that read it, or else
 * converted into a work buffer of pool. */
static void *hicma_cpu_operand_fp32(hicma_parsec_params_t *params_tlr, parsec_tiled_matrix_t *descA,
        int counter_id, int row, int k, void *S, parsec_memory_pool_t *pool, hicma_cpu_operand_t *op)
{
    int converted = 0;
    void *p = hicma_host_operand_cache_get(params_tlr->host_operand_cache, descA, params_tlr,
            row, k, S, &converted, &op->handle);
    if( NULL != p ) {
        if( converted ) hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        return p;
    }
    op->buf = parsec_private_memory_pop(pool);
    op->pool = pool;
    hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
    hicma_host_operand_convert(S, op->buf, descA->mb, descA->nb);
    return op->buf;
}

/* The GEMM is done with panel tile (row, k), whether or not it converted it:
 * hicma_host_operand_cache_release counts every GEMM that reads the tile */
static void hicma_cpu_operand_done(hicma_parsec_params_t *params_tlr, parsec_tiled_matrix_t *descA,
        int row, int k, hicma_cpu_operand_t *op)
{
    if( NULL != op->buf ) {
        parsec_private_memory_push(op->pool, op->buf);
        op->buf = NULL;
    }
    hicma_host_operand_cache_release(params_tlr->host_operand_cache, descA, params_tlr, row, k, op->handle);
    op->handle = NULL;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
/* A GEMM operand that lives in a slot of a GPU operand cache. From
 * hicma_operand_cache_get until hicma_operand_release the slot is held (its
 * `pins` count is up), so no other stream can overwrite it in between. The
 * release comes right after the GEMM that reads the slot is enqueued: it
 * records the slot's `done` event of this stream behind that GEMM, and a later
 * overwrite of the slot waits for that event. */
typedef struct hicma_operand_hold_s {
    hicma_operand_cache_t *c;
    void *buf;
} hicma_operand_hold_t;

/* The device's operand cache for tiles converted to dst_type; NULL for FP64 */
static hicma_operand_cache_t *hicma_operand_cache_for(parsec_potrf_stream_workspace_t *ws, omnicast_dtype_t dst_type)
{
    if( NULL == ws->operand_cache ) return NULL;
    switch( dst_type ) {
        case OMNICAST_FP8_E4M3: return ws->operand_cache[HICMA_OPERAND_CACHE_FP8];
        case OMNICAST_FP16:
        case OMNICAST_BF16:     return ws->operand_cache[HICMA_OPERAND_CACHE_16BIT];
        case OMNICAST_FP32:     return ws->operand_cache[HICMA_OPERAND_CACHE_32BIT];
        default:                return NULL;
    }
}

/* GEMM operand tile (row, k) of descA converted as cv says: from the device's
 * operand cache, which converts a tile once for every GEMM that reads it, or
 * else converted into buf (a full-tile stream buffer). */
static void *hicma_operand(hicma_parsec_params_t *params_tlr, parsec_tiled_matrix_t *descA,
        parsec_potrf_stream_workspace_t *ws, int sidx, cudaStream_t stream, int counter_id,
        int row, int k, const hicma_operand_conv_t *cv, void *buf, hicma_operand_hold_t *hold)
{
    int converted = 0;
    hicma_operand_cache_t *c = hicma_operand_cache_for(ws, cv->dst_type);
    void *p = hicma_operand_cache_get(c, sidx, stream, descA, params_tlr->operand_cache_epoch,
            hicma_tile_idx(params_tlr, row, k), cv, &converted);
    if( NULL != p ) {
        if( converted ) hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hold->c = c;
        hold->buf = p;
        return p;
    }
    hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
    hicma_operand_convert(cv, buf, descA->mb, stream);
    return buf;
}

static void hicma_operand_release(hicma_operand_hold_t *hold, int sidx, cudaStream_t stream)
{
    if( NULL != hold->buf ) {
        hicma_operand_cache_put(hold->c, hold->buf, sidx, stream);
        hold->buf = NULL;
    }
}

/* Conversion of a full operand tile S (mb x nb, leading dimension mb) */
#define HICMA_CONV(src_, dst_, S_, sr_, seed_) (&(hicma_operand_conv_t){ \
        .src_type = (src_), .dst_type = (dst_), .S = (S_), .lds = descA->mb, \
        .nrows = descA->mb, .ncols = descA->nb, .sr = (sr_), .seed = (seed_), \
        .scale = 1.0f, .fp8_scaling = params_tlr->fp8_scaling })
#define HICMA_CONV_SR(src_, dst_, S_, row_, col_) \
        HICMA_CONV(src_, dst_, S_, params_tlr->enable_stochastic_rounding, \
                   params_tlr->enable_stochastic_rounding ? hicma_parsec_sr_seed(row_, col_) : 0)

#if HAVE_FP8
/* The GEMM of --mx_format, C = alpha * fl(A) * fl(B)^T + beta * C in FP32, for
 * tiles (m, k) and (n, k): each operand from the device's cache, which holds
 * it encoded (a tile is encoded once for every GEMM that reads it), or else
 * encoded into the buffers of the stream when the cache has no slot for it
 * (cache off or full, every slot held). cvA and cvB describe the tiles
 * (mx_format set); the holds are released by the caller after the GEMM. */
static int hicma_mx_gemm_tiles(hicma_parsec_params_t *params_tlr, parsec_tiled_matrix_t *descA,
        parsec_potrf_stream_workspace_t *ws, int sidx, cudaStream_t stream, int counter_id,
        int m, int n, int k, float alpha, const hicma_operand_conv_t *cvA, const hicma_operand_conv_t *cvB,
        float beta, float *C, int ldc, hicma_operand_hold_t *A_hold, hicma_operand_hold_t *B_hold)
{
    hicma_operand_cache_t *c = (NULL != ws->operand_cache) ? ws->operand_cache[HICMA_OPERAND_CACHE_MX] : NULL;
    const hicma_operand_conv_t *cv[2] = { cvA, cvB };
    hicma_operand_hold_t *hold[2] = { A_hold, B_hold };
    const int row[2] = { m, n };
    void *enc[2];
    for( int w = 0; w < 2; w++ ) {
        int converted = 0;
        enc[w] = hicma_operand_cache_get(c, sidx, stream, descA, params_tlr->operand_cache_epoch,
                hicma_tile_idx(params_tlr, row[w], k), cv[w], &converted);
        if( NULL != enc[w] ) {
            hold[w]->c = c; hold[w]->buf = enc[w];
        } else {
            converted = 1;
            if( 0 != hicma_mx_gemm_set_operand(ws->mx_gemm, w,
                        (OMNICAST_FP64 == cv[w]->src_type) ? 8 : (OMNICAST_FP32 == cv[w]->src_type) ? 4 : 2,
                        cv[w]->nrows, cv[w]->ncols, cv[w]->S, cv[w]->lds, stream) ) return -1;
        }
        if( converted ) hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
    }
    return hicma_mx_gemm_operands(ws->mx_gemm, cvA->nrows, cvB->nrows, cvA->ncols, alpha, enc[0], enc[1], beta, C, ldc, stream);
}
#endif
#endif /* PARSEC_HAVE_DEV_CUDA_SUPPORT || PARSEC_HAVE_DEV_HIP_SUPPORT */

#if HAVE_FP8
/* Point matmulDesc_scaled at the inverse scales 1/s of this GEMM's operands:
 * each scale is {amax, s, 1/s, 0} (hicma_parsec_fp8_operand_GPU), behind the
 * entries of the FP8 tile (sent, cached or converted into a stream buffer).
 * cublasLtMatmul reads the attribute when it is called. */
static void hicma_fp8_set_scales(cublasLtMatmulDesc_t desc, const float *A_scale, const float *B_scale)
{
    const float *a = A_scale + 2, *b = B_scale + 2;
    HICMA_CUBLAS( cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a, sizeof(a)) );
    HICMA_CUBLAS( cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b, sizeof(b)) );
}

static int hicma_parsec_check_cublaslt_status(cublasStatus_t status,
                                              const char *op,
                                              int m, int n, int k)
{
    if( CUBLAS_STATUS_SUCCESS == status ) {
        return 0;
    }

    fprintf(stderr, "%s failed in FP8 GEMM (%d, %d, %d): cublas status %d\n",
            op, m, n, k, (int)status);
    return -1;
}
#endif

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
#define HICMA_GPU_COPY_ATOMIC_SENTINEL 1024

static int hicma_gpu_copy_used_by_task(parsec_gpu_task_t *gpu_task,
                                       parsec_data_copy_t *copy,
                                       parsec_data_copy_t *keep_copy)
{
    parsec_task_t *task = NULL;
    int nflows = 0;

    if( copy == keep_copy ) {
        return 1;
    }
    if( NULL == gpu_task || NULL == gpu_task->ec || NULL == copy ) {
        return 0;
    }

    task = gpu_task->ec;
    nflows = (NULL != task->task_class) ? task->task_class->nb_flows : 0;
    for( int i = 0; i < nflows; i++ ) {
        parsec_data_copy_t *in = task->data[i].data_in;
        parsec_data_copy_t *out = task->data[i].data_out;
        if( copy == in || copy == out ) {
            return 1;
        }
        if( NULL != copy->original ) {
            if( NULL != in && in->original == copy->original ) {
                return 1;
            }
            if( NULL != out && out->original == copy->original ) {
                return 1;
            }
        }
    }
    return 0;
}

static int hicma_gpu_evict_one_lru_copy(parsec_device_gpu_module_t *gpu_device,
                                        parsec_gpu_task_t *gpu_task,
                                        parsec_data_copy_t *keep_copy,
                                        parsec_data_copy_t **cycling)
{
    parsec_gpu_data_copy_t *lru_gpu_elem = NULL;
    parsec_data_t *oldmaster = NULL;

    lru_gpu_elem = (parsec_gpu_data_copy_t *)parsec_list_pop_front(&gpu_device->gpu_mem_lru);
    if( NULL == lru_gpu_elem ) {
        return 0;
    }
    PARSEC_LIST_ITEM_SINGLETON(lru_gpu_elem);

    if( *cycling == lru_gpu_elem ) {
        parsec_list_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t *)lru_gpu_elem);
        return 0;
    }

    if( hicma_gpu_copy_used_by_task(gpu_task, lru_gpu_elem, keep_copy) ) {
        parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
        if( NULL == *cycling ) {
            *cycling = lru_gpu_elem;
        }
        return -1;
    }

    /* Somebody who is not a reader has claimed the copy. A release of a
     * self-contained data claims its copies under the lock of the data, and
     * hands the claims back if one of them resists: nobody files the copy
     * again then, so it must stay listed. One handed over to the manager is
     * disposed of wherever it is. (As PaRSEC's own eviction does since
     * ICLDisco/parsec 49bd83a67.) */
    if( lru_gpu_elem->readers < 0 ) {
        parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
        if( NULL == *cycling ) {
            *cycling = lru_gpu_elem;
        }
        return -1;
    }

    /* In-use copies will be returned to the LRU by their owner. */
    if( 0 != lru_gpu_elem->readers ) {
        return -1;
    }

    /* A copy being filled is in use whatever its readers and references say
     * (UNDER_TRANSFER): it stays listed, as in PaRSEC's own eviction. */
    if( PARSEC_DATA_STATUS_UNDER_TRANSFER == lru_gpu_elem->data_transfer_status
            || lru_gpu_elem->super.super.obj_reference_count > 1
            || 0 == (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)
            || NULL == lru_gpu_elem->device_private ) {
        parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
        if( NULL == *cycling ) {
            *cycling = lru_gpu_elem;
        }
        return -1;
    }

    oldmaster = lru_gpu_elem->original;
    if( NULL != oldmaster ) {
        if( !parsec_atomic_trylock(&oldmaster->lock) ) {
            parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
            if( NULL == *cycling ) {
                *cycling = lru_gpu_elem;
            }
            return -1;
        }
        if( !parsec_atomic_cas_int32(&lru_gpu_elem->readers, 0, -HICMA_GPU_COPY_ATOMIC_SENTINEL) ) {
            parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
            if( NULL == *cycling ) {
                *cycling = lru_gpu_elem;
            }
            parsec_atomic_unlock(&oldmaster->lock);
            return -1;
        }
        /* The references were counted before the data was locked: look again. */
        if( lru_gpu_elem->super.super.obj_reference_count > 1 ) {
            parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, HICMA_GPU_COPY_ATOMIC_SENTINEL);
            parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
            if( NULL == *cycling ) {
                *cycling = lru_gpu_elem;
            }
            parsec_atomic_unlock(&oldmaster->lock);
            return -1;
        }
        /* The detach gives up this copy's reference on the data, and
         * parsec_data_destruct waits for the lock of the data, which we hold.
         * The copy may hold the last reference by then even if it did not
         * when we looked: somebody else gives up theirs without taking that
         * lock. So do not look: keep the data alive past the detach, let go
         * of the lock, and only then give up our reference (as PaRSEC's own
         * eviction does since ICLDisco/parsec 49bd83a67). */
        /* A data without a collection keeps the host mirror its GPU copy was
         * written back to until the data can go as a whole
         * (PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED). Without this GPU copy the
         * mirror may be all that is left of it: release the data then, as
         * PaRSEC's own eviction does, or nobody will. */
        int release_protected_cpu_mirror = (NULL == oldmaster->dc)
            && (NULL != oldmaster->device_copies[0])
            && (0 != (oldmaster->device_copies[0]->flags & PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED));
        PARSEC_OBJ_RETAIN(oldmaster);
        parsec_data_copy_detach(oldmaster, lru_gpu_elem, gpu_device->super.device_index);
        parsec_atomic_wmb();
        parsec_atomic_unlock(&oldmaster->lock);
        PARSEC_OBJ_RELEASE(oldmaster);
        if( release_protected_cpu_mirror ) {
            parsec_data_release_self_contained_data(oldmaster);
        }
    } else if( !parsec_atomic_cas_int32(&lru_gpu_elem->readers, 0, -HICMA_GPU_COPY_ATOMIC_SENTINEL) ) {
        /* A copy without data may have been claimed, after the test above, by
         * the thread that destroyed its data, and be waiting for the manager
         * to dispose of it: taking it here would free it twice (as PaRSEC's
         * own eviction since ICLDisco/parsec 331ea370e). */
        parsec_list_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
        if( NULL == *cycling ) {
            *cycling = lru_gpu_elem;
        }
        return -1;
    }

    zone_free(gpu_device->memory, lru_gpu_elem->device_private);
    lru_gpu_elem->device_private = NULL;
    gpu_device->super.nb_evictions++;
    gpu_device->data_avail_epoch++;
    PARSEC_DATA_COPY_RELEASE(lru_gpu_elem);
    return 1;
}

static void *hicma_gpu_zone_malloc_with_evict(parsec_device_gpu_module_t *gpu_device,
                                              parsec_gpu_task_t *gpu_task,
                                              parsec_data_copy_t *keep_copy,
                                              size_t target_bytes)
{
    parsec_data_copy_t *cycling = NULL;
    void *ptr = zone_malloc(gpu_device->memory, target_bytes);

    while( NULL == ptr ) {
        int evicted = hicma_gpu_evict_one_lru_copy(gpu_device, gpu_task, keep_copy, &cycling);
        if( 0 == evicted ) {
            break;
        }
        if( evicted < 0 ) {
            continue;
        }
        ptr = zone_malloc(gpu_device->memory, target_bytes);
    }
    return ptr;
}

static void hicma_update_tile_nb_elts(parsec_data_copy_t *active_copy,
                                      parsec_gpu_task_t *gpu_task,
                                      size_t target_bytes)
{
    parsec_task_t *task = NULL;
    int nflows = 0;

    if( NULL != active_copy && NULL != active_copy->original ) {
        active_copy->original->span = target_bytes;
    }
    if( NULL == gpu_task || NULL == gpu_task->ec || NULL == gpu_task->ec->task_class ) {
        return;
    }

    task = gpu_task->ec;
    nflows = (int)gpu_task->nb_flows;
    for( int i = 0; i < nflows; i++ ) {
        parsec_data_copy_t *in = task->data[i].data_in;
        parsec_data_copy_t *out = task->data[i].data_out;
        int match = (out == active_copy) || (in == active_copy);
        if( !match && NULL != active_copy && NULL != active_copy->original ) {
            match = (NULL != out && out->original == active_copy->original)
                 || (NULL != in && in->original == active_copy->original);
        }
        if( match ) {
            gpu_task->flow_info[i].flow_span = target_bytes;
        }
    }
}

static int hicma_reallocate_tile_on_gpu(parsec_device_cuda_module_t *cuda_device,
                                        parsec_gpu_task_t *gpu_task,
                                        parsec_data_copy_t *active_copy,
                                        void *expected_ptr,
                                        size_t target_bytes,
                                        cudaStream_t exec_stream,
                                        int m, int n, int k,
                                        void **new_ptr_out)
{
    parsec_device_gpu_module_t *gpu_device = &cuda_device->super;
    void *old_ptr = NULL;
    void *new_ptr = NULL;
    int freed_old = 0;

    if( NULL == active_copy ) {
        fprintf(stderr, "Missing device copy before FP64 promotion in GEMM runtime decision (%d, %d, %d)\n",
                m, n, k);
        return -1;
    }

    if( NULL != expected_ptr && expected_ptr != active_copy->device_private ) {
        fprintf(stderr, "Pointer mismatch before FP64 promotion in GEMM runtime decision (%d, %d, %d)\n",
                m, n, k);
        return -1;
    }

    if( NULL != active_copy->original
            && active_copy->original->span >= target_bytes
            && NULL != active_copy->device_private ) {
        hicma_update_tile_nb_elts(active_copy, gpu_task, target_bytes);
        *new_ptr_out = active_copy->device_private;
        return 0;
    }

    old_ptr = active_copy->device_private;

    /* Allocate the larger buffer first so a failed grow cannot drop C. */
    new_ptr = hicma_gpu_zone_malloc_with_evict(gpu_device, gpu_task, active_copy, target_bytes);

    /* Last resort: the DP GEMM result already lives in the C workspace, so the
     * old SP buffer can be released to create a contiguous FP64 slot. */
    if( NULL == new_ptr && NULL != old_ptr ) {
        /* zone_free() only updates host-side bookkeeping: kernels already
         * queued on exec_stream (e.g. the SP->DP conversion of C) may still
         * read old_ptr, and the range can be handed to the next task's
         * stage-in on another stream. Drain this stream first. */
        cudaStreamSynchronize(exec_stream);
        zone_free(gpu_device->memory, old_ptr);
        active_copy->device_private = NULL;
        old_ptr = NULL;
        freed_old = 1;
        new_ptr = hicma_gpu_zone_malloc_with_evict(gpu_device, gpu_task, active_copy, target_bytes);
    }

    if( NULL == new_ptr ) {
        fprintf(stderr, "Failed to allocate FP64 dense C tile in GEMM runtime decision (%d, %d, %d)\n",
                m, n, k);
        return -1;
    }

    if( !freed_old && NULL != old_ptr && old_ptr != new_ptr ) {
        cudaStreamSynchronize(exec_stream);  /* see above: old_ptr may still be read */
        zone_free(gpu_device->memory, old_ptr);
    }

    active_copy->device_private = new_ptr;
    hicma_update_tile_nb_elts(active_copy, gpu_task, target_bytes);
    *new_ptr_out = new_ptr;
    return 0;
}

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
/* Bytes of the zone allocation that starts at ptr; 0 if none does */
static size_t hicma_gpu_zone_bytes(const zone_malloc_t *zone, const void *ptr)
{
    if( NULL == zone || NULL == ptr ) {
        return 0;
    }
    ptrdiff_t off = (const char *)ptr - zone->base;
    if( off < 0 || 0 != off % (ptrdiff_t)zone->unit_size ) {
        return 0;
    }
    size_t tid = (size_t)off / zone->unit_size;
    if( tid >= (size_t)zone->max_segment ) {
        return 0;
    }
    const segment_t *s = &zone->segments[tid];
    return (SEGMENT_FULL == s->status) ? (size_t)s->nb_units * zone->unit_size : 0;
}
#endif

/* See hicma_parsec_core.h. It only acts after a CPU GEMM of kind 10 widened a
 * tile to FP64 in a process with GPUs, which needs a forced CPU placement (by
 * default every GEMM of a GPU run is on a GPU); otherwise every GPU copy is
 * large enough and this is parsec_default_gpu_stage_in. The copy's old content
 * is stale (the stage-in replaces it), so it is not kept. */
int hicma_gpu_stage_in(parsec_gpu_task_t *gtask, uint32_t flow_mask,
                       parsec_gpu_exec_stream_t *gpu_stream)
{
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    parsec_task_t *task = gtask->ec;
    for( uint32_t i = 0; i < gtask->nb_flows; i++ ) {
        if( !(flow_mask & (1U << i)) ) continue;
        parsec_data_copy_t *dst = task->data[i].data_out;
        if( NULL == dst || NULL == dst->original ) continue;
        parsec_device_module_t *dev = parsec_mca_device_get(dst->device_index);
        if( NULL == dev || !PARSEC_DEV_IS_GPU(dev->type) ) continue;
        parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t *)dev;
        size_t need = dst->original->span;
        size_t have = hicma_gpu_zone_bytes(gpu_device->memory, dst->device_private);
        if( 0 == have || have >= need ) continue;
        zone_free(gpu_device->memory, dst->device_private);
        dst->device_private = hicma_gpu_zone_malloc_with_evict(gpu_device, gtask, dst, need);
        if( NULL == dst->device_private ) {
            fprintf(stderr, "Failed to grow the GPU copy of a tile from %zu to %zu bytes before its stage-in\n",
                    have, need);
            return -1;
        }
    }
#endif
    return parsec_default_gpu_stage_in(gtask, flow_mask, gpu_stream);
}
#endif /* PARSEC_HAVE_DEV_CUDA_SUPPORT || PARSEC_HAVE_DEV_HIP_SUPPORT */

/* Host buffers replaced by an FP64 promotion. Freeing pinned memory
 * (cudaFreeHost) synchronizes the whole device, so they are released after
 * the factorization instead (hicma_parsec_host_deferred_free_flush). */
static pthread_mutex_t hicma_host_deferred_lock = PTHREAD_MUTEX_INITIALIZER;
static void **hicma_host_deferred = NULL;
static size_t hicma_host_deferred_count = 0, hicma_host_deferred_cap = 0;

static void hicma_host_deferred_push(void *ptr)
{
    pthread_mutex_lock(&hicma_host_deferred_lock);
    if( hicma_host_deferred_count == hicma_host_deferred_cap ) {
        size_t cap = hicma_host_deferred_cap ? 2 * hicma_host_deferred_cap : 64;
        void **grown = (void **)realloc(hicma_host_deferred, cap * sizeof(void *));
        if( NULL == grown ) {
            pthread_mutex_unlock(&hicma_host_deferred_lock);
            hicma_parsec_host_tile_free(ptr, 1);  /* fall back to an immediate free */
            return;
        }
        hicma_host_deferred = grown;
        hicma_host_deferred_cap = cap;
    }
    hicma_host_deferred[hicma_host_deferred_count++] = ptr;
    pthread_mutex_unlock(&hicma_host_deferred_lock);
}

void hicma_parsec_host_deferred_free_flush(void)
{
    pthread_mutex_lock(&hicma_host_deferred_lock);
    for( size_t i = 0; i < hicma_host_deferred_count; i++ ) {
        hicma_parsec_host_tile_free(hicma_host_deferred[i], 1);
    }
    free(hicma_host_deferred);
    hicma_host_deferred = NULL;
    hicma_host_deferred_count = hicma_host_deferred_cap = 0;
    pthread_mutex_unlock(&hicma_host_deferred_lock);
}

/* A host tile buffer of the given size: pinned when a GPU device is enabled,
 * like the tiles convert_d2s allocates; NULL on failure */
static void *hicma_host_tile_alloc(size_t bytes)
{
    void *ptr = NULL;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( parsec_device_cuda_enabled > 0 ) {
        return (cudaSuccess == cudaMallocHost(&ptr, bytes)) ? ptr : NULL;
    }
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( parsec_device_hip_enabled > 0 ) {
        return (hipSuccess == hipHostMalloc(&ptr, bytes, hipHostMallocDefault)) ? ptr : NULL;
    }
#endif
    return malloc(bytes);
}

/* Pool of FP64-sized host tile buffers for the FP64 promotions below
 * (--promotion_pool). A pinned allocation takes milliseconds (4.4 ms for
 * 8 MB on the H100 node) and the GPU promotion makes it on the thread that
 * manages the GPU, which submits no work meanwhile. convert_d2s gives the
 * pool the FP64 buffers it replaces by FP32 ones instead of freeing them,
 * which costs no allocation. The pool keeps one only while it holds less
 * than the host memory saved so far (every second buffer when the new ones
 * are FP32-sized), so the process holds no more than at the matrix
 * generation. An explicit size beyond what the saved memory covers keeps
 * every buffer once the offers still to come are just enough to reach it,
 * which raises the peak by one FP64 tile per buffer beyond the auto size. The
 * fill tops the pool up after convert_d2s, before the GPU warmup, if that was
 * still not enough, and the unused buffers are freed after the time print of
 * the factorization; a later factorization of the same pre-analysis
 * (--nruns in KRR, climate emulator) has no pool. A promotion that finds the
 * pool empty allocates as before. A buffer handed out is the tile's own from
 * then on, freed like the other tiles. */
static struct {
    pthread_mutex_t lock;
    void **bufs;
    size_t count;       /* buffers left */
    size_t cap;         /* room in bufs */
    size_t recycled;    /* buffers convert_d2s gave instead of freeing them */
    size_t filled;      /* buffers the fill allocated */
    size_t saved;       /* host bytes the FP32 buffers of convert_d2s saved */
    size_t offers_left; /* FP64 buffers convert_d2s has still to offer (explicit sizes) */
    size_t bytes;       /* size of each */
    size_t fp32_tiles;  /* local tiles in FP32-sized host buffers at the fill */
    size_t promotions;  /* host buffers the promotions needed */
    double fill_time;
} hicma_promotion_pool = { PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0 };

/* Room for n buffers; 0 on success */
static int hicma_promotion_pool_reserve(size_t n)
{
    size_t cap = hicma_promotion_pool.cap ? hicma_promotion_pool.cap : 64;
    void **grown;
    if( n <= hicma_promotion_pool.cap ) {
        return 0;
    }
    while( cap < n ) {
        cap *= 2;
    }
    grown = (void **)realloc(hicma_promotion_pool.bufs, cap * sizeof(void *));
    if( NULL == grown ) {
        return -1;
    }
    hicma_promotion_pool.bufs = grown;
    hicma_promotion_pool.cap = cap;
    return 0;
}

/* Buffers the pool should hold. Each tile is promoted at most once. Auto: the
 * host memory that the smaller host buffers saved (half of these tiles when
 * FP32-sized), so the pool does not raise the process peak above the matrix
 * generation, where every tile is FP64 */
static size_t hicma_promotion_pool_want(const hicma_parsec_params_t *params, size_t saved, size_t dp_bytes)
{
    return (params->promotion_pool < 0) ? saved / dp_bytes : (size_t)params->promotion_pool;
}

/* Only these runs give tiles FP32-sized host buffers (convert_d2s) and promote
 * them (the GPU runtime GEMM; a CPU GEMM in forced placement) */
static int hicma_promotion_pool_active(const hicma_parsec_params_t *params)
{
    return params->adaptive_decision_runtime && params->adaptive_memory && params->gpus > 0;
}

/* An FP64-sized host buffer for a promotion: from the pool if it has one */
static void *hicma_promotion_buffer(size_t bytes)
{
    void *ptr = NULL;
    pthread_mutex_lock(&hicma_promotion_pool.lock);
    hicma_promotion_pool.promotions++;
    if( hicma_promotion_pool.count > 0 && bytes <= hicma_promotion_pool.bytes ) {
        ptr = hicma_promotion_pool.bufs[--hicma_promotion_pool.count];
    }
    pthread_mutex_unlock(&hicma_promotion_pool.lock);
    return (NULL != ptr) ? ptr : hicma_host_tile_alloc(bytes);
}

void hicma_parsec_promotion_pool_expect(size_t offers)
{
    pthread_mutex_lock(&hicma_promotion_pool.lock);
    hicma_promotion_pool.offers_left = offers;
    pthread_mutex_unlock(&hicma_promotion_pool.lock);
}

int hicma_parsec_promotion_pool_offer(hicma_parsec_params_t *params, void *ptr,
                                      size_t bytes, size_t new_bytes)
{
    const size_t dp_bytes = (size_t)params->NB * params->NB * sizeof(double);
    size_t want;
    int kept = 0;

    if( NULL == ptr || 0 == params->promotion_pool || !hicma_promotion_pool_active(params)
            || bytes != dp_bytes || new_bytes >= bytes ) {
        return 0;
    }
    pthread_mutex_lock(&hicma_promotion_pool.lock);
    hicma_promotion_pool.saved += bytes - new_bytes;
    if( hicma_promotion_pool.offers_left > 0 ) {
        hicma_promotion_pool.offers_left--;
    }
    want = hicma_promotion_pool_want(params, hicma_promotion_pool.saved, dp_bytes);
    /* Paced: no more than the memory saved so far, unless the offers still
     * to come could no longer reach an explicit size */
    if( hicma_promotion_pool.count < want
            && (hicma_promotion_pool.count < hicma_promotion_pool.saved / dp_bytes
                || hicma_promotion_pool.count + hicma_promotion_pool.offers_left < want)
            && 0 == hicma_promotion_pool_reserve(hicma_promotion_pool.count + 1) ) {
        hicma_promotion_pool.bufs[hicma_promotion_pool.count++] = ptr;
        hicma_promotion_pool.recycled++;
        hicma_promotion_pool.bytes = dp_bytes;
        kept = 1;
    }
    pthread_mutex_unlock(&hicma_promotion_pool.lock);
    return kept;
}

void hicma_parsec_promotion_pool_fill(hicma_parsec_params_t *params)
{
    const size_t dp_bytes = (size_t)params->NB * params->NB * sizeof(double);
    size_t fp32_tiles = 0, saved = 0, want = 0;
    struct timeval t0, t1;

    hicma_promotion_pool.filled = 0;
    hicma_promotion_pool.fp32_tiles = hicma_promotion_pool.promotions = 0;
    hicma_promotion_pool.fill_time = 0.0;
    if( !hicma_promotion_pool_active(params) || NULL == params->tile_host_bytes ) {
        return;
    }
    for( size_t i = 0; i < (size_t)params->MT * params->NT; i++ ) {
        if( 0 != params->tile_host_bytes[i] && params->tile_host_bytes[i] < dp_bytes ) {
            fp32_tiles++;
            saved += dp_bytes - params->tile_host_bytes[i];
        }
    }
    hicma_promotion_pool.fp32_tiles = fp32_tiles;
    want = hicma_promotion_pool_want(params, saved, dp_bytes);
    if( want > fp32_tiles ) {
        want = fp32_tiles;
    }
    /* The buffers convert_d2s gave are usually all of them */
    if( want <= hicma_promotion_pool.count || 0 != hicma_promotion_pool_reserve(want) ) {
        return;
    }
    gettimeofday(&t0, NULL);
    while( hicma_promotion_pool.count < want ) {
        void *ptr = hicma_host_tile_alloc(dp_bytes);
        if( NULL == ptr ) {
            /* Host memory is short: the promotions allocate the rest. Clear
             * the failed allocation's error, which a later status check of
             * this thread would otherwise report as a device error. */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            if( cudaErrorMemoryAllocation == cudaPeekAtLastError() ) (void)cudaGetLastError();
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
            if( hipErrorOutOfMemory == hipPeekAtLastError() ) (void)hipGetLastError();
#endif
            break;
        }
        hicma_promotion_pool.bufs[hicma_promotion_pool.count++] = ptr;
        hicma_promotion_pool.filled++;
    }
    gettimeofday(&t1, NULL);
    hicma_promotion_pool.bytes = dp_bytes;
    hicma_promotion_pool.fill_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) / 1.0e6;
}

void hicma_parsec_promotion_pool_drain(hicma_parsec_params_t *params)
{
    struct timeval t0, t1;
    double free_time;

    gettimeofday(&t0, NULL);
    for( size_t i = 0; i < hicma_promotion_pool.count; i++ ) {
        hicma_parsec_host_tile_free(hicma_promotion_pool.bufs[i], 1);
    }
    gettimeofday(&t1, NULL);
    free(hicma_promotion_pool.bufs);
    hicma_promotion_pool.bufs = NULL;
    free_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) / 1.0e6;

    if( params->verbose && hicma_promotion_pool_active(params) ) {
        const size_t held = hicma_promotion_pool.recycled + hicma_promotion_pool.filled;
        /* sums over the processes; times: the slowest process */
        unsigned long long cnt[6] = { held, hicma_promotion_pool.fp32_tiles,
                                      hicma_promotion_pool.promotions, held - hicma_promotion_pool.count,
                                      hicma_promotion_pool.count, hicma_promotion_pool.recycled };
        unsigned long long sum[6];
        double tm[2] = { hicma_promotion_pool.fill_time, free_time }, tmax[2];
        MPI_Reduce(cnt, sum, 6, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(tm, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if( 0 == params->rank ) {
            printf("promotion_pool: buffers= %llu (%.1f MB) fp32_tiles= %llu promotions= %llu from_pool= %llu "
                   "allocated= %llu unused= %llu fill= %.3f s free= %.3f s recycled= %llu\n",
                   sum[0], sum[0] * (double)params->NB * params->NB * sizeof(double) / 1.0e6,
                   sum[1], sum[2], sum[3], sum[2] - sum[3], sum[4], tmax[0], tmax[1], sum[5]);
        }
    }
    hicma_promotion_pool.count = hicma_promotion_pool.cap = 0;
    hicma_promotion_pool.recycled = hicma_promotion_pool.filled = hicma_promotion_pool.saved = 0;
    hicma_promotion_pool.offers_left = 0;
    /* Counts of the next factorization, which may not fill */
    hicma_promotion_pool.fp32_tiles = hicma_promotion_pool.promotions = 0;
    hicma_promotion_pool.fill_time = 0.0;
}

/* Grow the host copy of tile (m, n) to target_bytes for an FP64 promotion.
 * Only tiles that convert_d2s gave an SP-sized buffer need it: tiles still
 * in their FP64 generation buffer (tile_host_bytes == 0) are only downcast
 * in place. The host data need not be preserved: the GPU copy is the newest
 * version and is written back over it. */
static int hicma_reallocate_tile_on_cpu(hicma_parsec_params_t *params_tlr,
                                        parsec_data_copy_t *cpu_copy,
                                        size_t target_bytes,
                                        int m, int n, int k)
{
    void *new_cpu_ptr = NULL;
    size_t *capacity = &params_tlr->tile_host_bytes[hicma_tile_idx(params_tlr, m, n)];

    if( NULL == cpu_copy ) {
        return 0;
    }
    if( 0 == *capacity || *capacity >= target_bytes ) {
        return 0;  /* already large enough */
    }

    new_cpu_ptr = hicma_promotion_buffer(target_bytes);
    if( NULL == new_cpu_ptr ) {
        fprintf(stderr, "Failed to reallocate host C tile to FP64 in GEMM runtime decision (%d, %d, %d)\n",
                m, n, k);
        return -1;
    }

    if( NULL != cpu_copy->device_private ) {
        hicma_host_deferred_push(cpu_copy->device_private);
    }
    cpu_copy->device_private = new_cpu_ptr;
    *capacity = 0;  /* FP64-sized again */
    return 0;
}

/* Widen the FP32 tile C(m, n) to FP64 on the host, for a CPU GEMM: the CPU
 * counterpart of the FP64 promotion of the GPU GEMM. Besides converting:
 * - with adaptive_memory, convert_d2s may have left C in an FP32-sized host
 *   buffer: C moves to an FP64-sized one;
 * - the tile's span, the byte count PaRSEC uses for every later copy of it
 *   (to a GPU, for one), may still be the FP32 size (convert_d2s, or a GPU
 *   GEMM or TRSM that stored C in FP32): it is restored, or the next GPU
 *   task on C would get half of the tile.
 * A GPU may still hold a copy of C allocated at the FP32 span (the warmup
 * stages every tile on its GPU after convert_d2s): PaRSEC would reuse it for
 * the larger span, so the GPU tasks that read these tiles grow it first
 * (hicma_gpu_stage_in).
 * Returns C's buffer, a new one if C moved. */
static void *hicma_cpu_promote_tile_fp64(hicma_parsec_params_t *params_tlr,
                                         parsec_tiled_matrix_t *descA,
                                         parsec_data_copy_t *C_copy, void *C,
                                         int m, int n, int k, int counter_id)
{
    const size_t count = (size_t)descA->mb * descA->nb;
    const size_t dp_bytes = count * sizeof(double);
    size_t *capacity = &params_tlr->tile_host_bytes[hicma_tile_idx(params_tlr, m, n)];

    hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
    if( 0 != *capacity && *capacity < dp_bytes ) {
        void *C_new = hicma_promotion_buffer(dp_bytes);
        if( NULL == C_new || NULL == C_copy || C_copy->device_private != C ) {
            fprintf(stderr, "Failed to move host C tile to an FP64 buffer in CPU GEMM runtime decision (%d, %d, %d)\n",
                    m, n, k);
            exit(1);
        }
        HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, C, OMNICAST_FP64, C_new, count, NULL) );
        hicma_host_deferred_push(C);
        C_copy->device_private = C_new;
        *capacity = 0;  /* FP64-sized again */
        C = C_new;
    } else {
        HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP32, OMNICAST_FP64, C, count, NULL) );
    }
    if( NULL != C_copy && NULL != C_copy->original && C_copy->original->span < dp_bytes ) {
        C_copy->original->span = dp_bytes;
    }
    return C;
}

/** Frees a buffer of hicma_parsec_core_memory_allocation */
void hicma_parsec_core_memory_free(void *A)
{
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( parsec_device_cuda_enabled > 0 ) {
        cudaFreeHost(A);
        return;
    }
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( parsec_device_hip_enabled > 0 ) {
        hipHostFree(A);
        return;
    }
#endif
    free(A);
}

/**
 * @brief Allocates host memory for matrix data, pinned when GPUs are enabled
 *
 * - GPUs enabled: pinned host memory (cudaMallocHost / hipHostMalloc), for
 *   faster transfers, and because HIP faults on some pageable pages
 * - otherwise: malloc
 *
 * Free with hicma_parsec_core_memory_free.
 *
 * @param[out] A Pointer to the allocated memory buffer, NULL when the
 *               allocation fails: callers check it
 * @param[in] nb_elements Number of elements to allocate
 * @param[in] allocate_type Data type string (e.g., "double", "float", "int")
 * @param[out] data_size Total size of allocated memory in bytes
 */
void hicma_parsec_core_memory_allocation(void **A, size_t nb_elements, char *allocate_type, size_t *data_size) {
    // Calculate total memory size based on data type and element count
    *data_size = nb_elements * get_datatype_size(allocate_type);  
    size_t data_size_ = *data_size;
    *A = NULL;
    
    // Check if GPU acceleration is available and enabled
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( parsec_device_cuda_enabled > 0 ) {
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( parsec_device_hip_enabled > 0 ) {
#endif
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        // Allocate pinned host memory for CUDA GPU acceleration
        // Pinned memory provides better transfer performance between host and GPU
        if( cudaSuccess != cudaMallocHost(A, data_size_) ) {
            /* Clear the error: it would stay pending, and the next GPU call
             * that checks for pending errors (OmniCast's) would fail on it */
            (void)cudaGetLastError();
            *A = NULL;
        }
#endif

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        // Allocate pinned host memory for HIP/ROCm GPU acceleration
        // hipHostMallocDefault provides optimal memory allocation for GPU transfers
        if( hipSuccess != hipHostMalloc(A, data_size_, hipHostMallocDefault) ) {
            (void)hipGetLastError();
            *A = NULL;
        }
        // Note: hipHostMallocNumaUser could be used for NUMA-aware allocation
        // References:
        // https://github.com/ROCm-Developer-Tools/HIP/issues/2475
        // https://rocm-developer-tools.github.io/HIP/group__GlobalDefs.html
#endif
    }
    else
#endif
    {
        // Standard CPU-only allocation using regular malloc
        *A = malloc(data_size_);
    }
}

/**
 * @brief Prints progress information for SYRK (Symmetric Rank-K update) operations
 * 
 * This function provides progress monitoring for SYRK operations during Cholesky factorization.
 * It calculates and displays completion percentage, elapsed time, and estimated total time.
 * Progress is printed at regular intervals to avoid excessive output.
 * 
 * @param[in] NT Total number of tiles in the matrix
 * @param[in] k Current tile index (0-based)
 * @param[in] start_time_syrk Starting time of the SYRK operation (in seconds)
 */
void hicma_parsec_print_process_syrk( int NT, int k, double start_time_syrk ) {
    // Print progress at most 100 times during the entire operation
    int total_time_print = 100;
    
    // Check if we should print progress (at start, end, or regular intervals)
    if( 0 == k || NT-1 == k || NT/total_time_print ) {
        struct timeval tstart;
        gettimeofday(&tstart, NULL);
        
        // Calculate elapsed time since the start of SYRK operation
        double start_time = tstart.tv_sec + tstart.tv_usec / 1.0e6 - start_time_syrk;
        
        // Estimate total time based on current progress
        // Formula: total_time = elapsed_time * total_tiles / completed_tiles
        double estimated_time = start_time * NT / (k+1);
        
        // Print progress information at key points
        if( 0 == k || NT-1 == k || 0 == k % (NT/total_time_print) ) {
            fprintf(stderr, "In potrf, k %d, %.2lf %% is finished; time: %lf of estimated total %lf\n",
                    k, 100.0*k/NT, start_time, estimated_time);
        }
    }
}

/**
 * @brief Prints progress information for POTRF (Cholesky factorization) operations
 * 
 * This function provides progress monitoring for the main Cholesky factorization process.
 * It uses a more sophisticated time estimation algorithm that accounts for the triangular
 * structure of the factorization, providing more accurate time estimates than simple
 * linear extrapolation.
 * 
 * @param[in] NT Total number of tiles in the matrix
 * @param[in] k Current tile index (0-based)
 * @param[in] start_time_potrf Starting time of the POTRF operation (in seconds)
 */
void hicma_parsec_print_process( int NT, int k, double start_time_potrf ) {
    // Print progress at most 100 times during the entire operation
    int total_time_print = 100;
    
    // Check if we should print progress (at start, end, or regular intervals)
    if( 0 == k || NT-1 == k || NT/total_time_print ) {
        struct timeval tstart;
        gettimeofday(&tstart, NULL);
        
        // Calculate elapsed time since the start of POTRF operation
        double start_time = tstart.tv_sec + tstart.tv_usec / 1.0e6 - start_time_potrf;
        
        // Initialize estimated time with current elapsed time
        double estimated_time = start_time;
        
        // Use triangular factorization time estimation for more accurate prediction
        // This accounts for the fact that Cholesky factorization has varying computational
        // complexity across different parts of the matrix due to its triangular structure
        if( k != 0 && 2*NT-2-k != 0 && k != NT-1 ) {
            // Triangular time estimation formula: accounts for decreasing work per column
            estimated_time = start_time * NT * (NT-1) / k / (2*NT-2-k);
        }

        // Print progress information at key points
        if( 0 == k || NT-1 == k || 0 == k % (NT/total_time_print) ) {
            fprintf(stderr, "In potrf, k %d, %.2lf %% is finished; time: %lf of estimated total %lf\n",
                    k, 100.0*k/NT, start_time, estimated_time);
        }
    }
}

/**
 * @brief Counts floating-point operations for TRSM (Triangular Solve) operations
 * 
 * TRSM performs triangular matrix solve: B = alpha * op(A)^(-1) * B
 * This function tracks both computational operations and communication costs
 * for performance analysis and load balancing in the PaRSEC runtime.
 * 
 * @param[in] descA Matrix descriptor for the triangular matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation counters
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 * @param[in] th_id Thread ID for per-thread operation counting
 * @param[in] tempmm Actual tile size in rows
 * @param[in] Arank Rank of matrix A (for low-rank tiles)
 */
void hicma_parsec_op_count_trsm( parsec_tiled_matrix_t *descA,
        hicma_parsec_params_t *params_tlr,
        int m, int k, int th_id, int tempmm, int Arank ) {

    /* Update critical path communication cost for TRSM operations
     * Critical path operations are those that cannot be parallelized
     * and directly affect the total execution time */
    if( m == k+1 ) {
        // Communication cost: 2 * rank * tile_size (send + receive)
        params_tlr->critical_path_trsm_message += Arank * tempmm * 2;
    }

    /* Count floating-point operations based on tile structure */
    if( IS_DENSE(m, k) ) {
        // Dense tile: standard TRSM operation count
        // Operation: B = A^(-1) * B where A is tempmm x tempmm triangular
        unsigned long int cnt = hicma_parsec_op_counts('t', tempmm, tempmm, 1 /*side*/, 0);
        params_tlr->op_band[th_id] += cnt;
        
        // Classify operations as critical path or off-path
        if( 1 == m-k )
            params_tlr->op_path[th_id] += cnt;      // Critical path operation
        else
            params_tlr->op_offpath[th_id] += cnt;   // Off-path operation
    } else {
        // Low-rank tile: reduced operation count due to rank structure
        // Operation: B = A^(-1) * B where A is tempmm x Arank low-rank
        unsigned long int cnt = hicma_parsec_op_counts('t', tempmm, Arank, 1 /*side*/, 0);
        params_tlr->op_offband[th_id] += cnt;
        
        // Classify operations as critical path or off-path
        if( 1 == m-k )
            params_tlr->op_path[th_id] += cnt;      // Critical path operation
        else
            params_tlr->op_offpath[th_id] += cnt;   // Off-path operation
    }
}


/**
 * @brief Counts floating-point operations for SYRK (Symmetric Rank-K update) operations
 * 
 * SYRK performs symmetric rank-k update: C = alpha * A * A^T + beta * C
 * This function tracks computational operations for both dense and low-rank tiles,
 * with special handling for the low-rank case that involves multiple matrix multiplications.
 * 
 * @param[in] descA Matrix descriptor for the input matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation counters
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 * @param[in] th_id Thread ID for per-thread operation counting
 * @param[in] tempmm Actual tile size in rows
 * @param[in] rank Rank of the low-rank matrix (for low-rank tiles)
 */
void hicma_parsec_op_count_syrk( parsec_tiled_matrix_t *descA,
        hicma_parsec_params_t *params_tlr,
        int m, int k, int th_id, int tempmm, int rank ) {

    /* Count floating-point operations based on tile structure */
    if( IS_DENSE(m, k) ) {
        // Dense tile: standard SYRK operation count
        // Operation: C = C + alpha * A * A^T where A is tempmm x tempmm
        unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, tempmm, 0);
        params_tlr->op_band[th_id] += cnt;
        
        // Classify operations as critical path or off-path
        if( 1 == m-k )
            params_tlr->op_path[th_id] += cnt;      // Critical path operation
        else
            params_tlr->op_offpath[th_id] += cnt;   // Off-path operation
    } else {
        // Low-rank tile: decomposed SYRK operation
        // Mathematical operation: C = C + alpha * A * A^T
        // Low-rank decomposition: A = A^u * A^v^T
        // Therefore: C = C + alpha * (A^u * A^v^T) * (A^u * A^v^T)^T
        //            C = C + alpha * A^u * (A^v * A^v^T) * A^u^T
        
        unsigned long int cnt = 0;
        
        // Step 1: A^v * A^v^T (rank x rank matrix multiplication)
        cnt += hicma_parsec_op_counts('m', rank, rank, tempmm, 0);
        
        // Step 2: A^u * (A^v * A^v^T) (tempmm x rank x rank matrix multiplication)
        cnt += hicma_parsec_op_counts('m', tempmm, rank, rank, 0);
        
        // Step 3: (A^u * (A^v * A^v^T)) * A^u^T (tempmm x tempmm x rank matrix multiplication)
        cnt += hicma_parsec_op_counts('m', tempmm, tempmm, rank, 0);
        
        params_tlr->op_band[th_id] += cnt;
        
        // Classify operations as critical path or off-path
        if( 1 == m-k )
            params_tlr->op_path[th_id] += cnt;      // Critical path operation
        else
            params_tlr->op_offpath[th_id] += cnt;   // Off-path operation
    }
}

/**
 * @brief Counts floating-point operations for GEMM (General Matrix Multiply) when result C is dense
 * 
 * GEMM performs general matrix multiplication: C = alpha * A * B + beta * C
 * This function handles various combinations of dense and low-rank input matrices A and B,
 * while the result matrix C is always dense. Different operation counts are computed
 * based on the structure of the input matrices.
 * 
 * @param[in] descA Matrix descriptor for the input matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation counters
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Inner dimension index
 * @param[in] th_id Thread ID for per-thread operation counting
 * @param[in] tempmm Actual tile size in rows
 * @param[in] Crank Rank of matrix C (unused for dense C)
 * @param[in] Arank Rank of matrix A (for low-rank tiles)
 * @param[in] Brank Rank of matrix B (for low-rank tiles)
 */
void hicma_parsec_op_count_gemm_dense( parsec_tiled_matrix_t *descA,
        hicma_parsec_params_t *params_tlr,
        int m, int n, int k, int th_id, int tempmm,
        int Crank, int Arank, int Brank ) {

    /* Count operations based on the structure of input matrices A and B */
    
    // Case 1: All matrices are dense (A, B, and C)
    if ( IS_DENSE(m, n) && IS_DENSE(m, k) && IS_DENSE(n, k) ) {
        // Standard dense GEMM: C = A * B where all matrices are tempmm x tempmm
        unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, tempmm, 0);
        params_tlr->op_band[th_id] += cnt; 
        params_tlr->op_offpath[th_id] += cnt; 
    } 
    // Case 2: A is low-rank, B is dense, C is dense
    else if( IS_DENSE(m, n) && !IS_DENSE(m, k) && IS_DENSE(n, k) ) {
        // Low-rank A times dense B: C = (A^u * A^v^T) * B
        // This requires two matrix multiplications: A^u * (A^v^T * B)
        unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, Arank, 0) * 2; 
        params_tlr->op_band[th_id] += cnt; 
        params_tlr->op_offpath[th_id] += cnt; 
    } 
    // Case 3: Both A and B are low-rank, C is dense
    else if( IS_DENSE(m, n) && !IS_DENSE(m, k) && !IS_DENSE(n, k) ) {
        // Low-rank A times low-rank B: C = (A^u * A^v^T) * (B^u * B^v^T)
        // This requires three matrix multiplications:
        // 1. A^v^T * B^u (Arank x Brank)
        // 2. A^u * (A^v^T * B^u) (tempmm x Arank x Brank)  
        // 3. (A^u * (A^v^T * B^u)) * B^v^T (tempmm x tempmm x Brank)
        unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, hicma_parsec_min(Arank, Brank), 0)
                                + hicma_parsec_op_counts('m', tempmm, Arank, Brank, 0) * 2; 
        params_tlr->op_band[th_id] += cnt; 
        params_tlr->op_offpath[th_id] += cnt; 
    } 
}


/**
 * @brief Initializes rank tracking for low-rank tiles in Cholesky factorization
 * 
 * This function sets up comprehensive rank tracking for low-rank tiles during
 * the initial phase of Cholesky factorization. It allocates memory and initializes
 * tracking fields to monitor rank evolution throughout the factorization process.
 * 
 * @param[in] descA Matrix descriptor for the main matrix A
 * @param[in] descRank Matrix descriptor for rank tracking data
 * @param[in] params_tlr HICMA parameters (unused in this function)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile (equals k for TRSM operations)
 * @param[in] k Current factorization step (0 for initialization)
 * @param[in] Crank Current rank of the tile
 */
void hicma_parsec_gather_rank_initial( 
        parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        int m, int n, int k, int Crank )
{
#if PRINT_RANK <= 1
    return;
#endif

    /* Only process low-rank tiles and only on the owning rank
     * This function is called at the beginning of factorization (k == 0) */
    if( 0 == k && !IS_DENSE(m, n) && descRank->super.myrank == descRank->super.rank_of(&descRank->super, m, n) ) {
        /* Create new data copy and allocate memory for rank tracking
         * The rank buffer stores multiple fields for comprehensive tracking */
        parsec_data_copy_t *my_data_copy = parsec_data_copy_new(descRank->super.data_of(&descRank->super, m, n), 0, parsec_datatype_int_t, PARSEC_DATA_FLAG_PARSEC_MANAGED);
        my_data_copy->device_private = calloc(RANK_MAP_BUFF, sizeof(int));

        /* Initialize all rank tracking fields with the current rank value
         * Field 0: Initial rank, Field 1: Minimum rank, Field 2: Maximum rank, Field 3: Final rank */
        ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[0] = Crank;
        ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[1] = Crank;
        ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[2] = Crank;
        ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[3] = Crank;
    }
}


/**
 * @brief Updates rank tracking statistics for low-rank tiles during Cholesky factorization
 * 
 * This function maintains comprehensive rank statistics throughout the factorization process.
 * It tracks the minimum, maximum, and final ranks for each low-rank tile to provide
 * insights into rank evolution and compression effectiveness.
 * 
 * @param[in] descA Matrix descriptor for the main matrix A
 * @param[in] descRank Matrix descriptor for rank tracking data
 * @param[in] params_tlr HICMA parameters (unused in this function)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Current factorization step
 * @param[in] Crank Current rank of the tile
 */
void hicma_parsec_gather_rank_final(
        parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        int m, int n, int k, int Crank )
{
#if PRINT_RANK <= 1
    return;
#endif

    /* Only process low-rank tiles and only on the owning rank */
    if( !IS_DENSE(m, n) && descRank->super.myrank == descRank->super.rank_of(&descRank->super, m, n) ) {
        /* Update minimum rank if current rank is smaller
         * This tracks the best compression achieved during factorization */
        if( Crank < ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[1] )
            ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[1] = Crank;

        /* Update maximum rank if current rank is larger
         * This tracks the worst case rank during factorization */
        if( Crank > ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[2] )
            ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[2] = Crank;

        /* Record final rank when tile processing is complete (n-1 == k)
         * This captures the final rank after all factorization steps */
        if( n-1 == k )
            ((int *)((descRank->super.data_of(&descRank->super, m, n))->device_copies[0]->device_private))[3] = Crank;
    }
}


/**
 * @brief CPU implementation of POTRF (Cholesky factorization) for a single tile
 * 
 * This function performs Cholesky factorization on a single diagonal tile of the matrix.
 * It handles both single and double precision arithmetic based on the tile's data type.
 * The function is part of the PaRSEC task graph and executes on CPU cores.
 * 
 * @param[in] descA Matrix descriptor for the input/output matrix A
 * @param[in,out] params_tlr HICMA parameters containing factorization settings
 * @param[in] es PaRSEC execution stream for this task
 * @param[in,out] T Pointer to the tile data to be factorized
 * @param[in] k Index of the diagonal tile being factorized
 */
void hicma_parsec_core_potrf_cpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        void *T, int k ) {

    // Calculate actual tile size (may be smaller for the last tile)
    int tempkm = k == descA->mt-1 ? descA->m - k*descA->mb : descA->mb;
    int iinfo = 0;  // Error code from LAPACK
    int ld_Ag_k = BLKLDD( descA, k );  // Leading dimension of the tile

    /* POTRF stores diagonal tiles in the precision used by the kernel. */
    params_tlr->decisions_storage_final[k*descA->lmt+k] =
        (DENSE_SP == params_tlr->decisions[k*descA->lmt+k]) ? DENSE_SP : DENSE_DP;

    if(DEBUG_INFO) printf("POTRF: %d\n", k);

    /* Print progress information for monitoring factorization progress */
    hicma_parsec_print_process( descA->mt, k, params_tlr->start_time_potrf );

    /* Count floating-point operations for performance analysis
     * Cholesky factorization of an n×n matrix requires O(n³/3) operations */
    unsigned long int cnt = hicma_parsec_op_counts('c', tempkm, 0, 0, 0);
    params_tlr->op_band[es->th_id] += cnt;    // Band operations
    params_tlr->op_path[es->th_id] += cnt;    // Critical path operations

    /* Perform Cholesky factorization based on data type */
    if( DENSE_SP == params_tlr->decisions[k*descA->lmt+k] ) {
        // Single precision Cholesky factorization
        CORE_spotrf( params_tlr->uplo, tempkm, T, ld_Ag_k, &iinfo );
    } else {
        // Double precision Cholesky factorization
        CORE_dpotrf( params_tlr->uplo, tempkm, T, ld_Ag_k, &iinfo );
    }

    /* Handle error reporting for debugging */
    if(params_tlr->verbose > 10 && iinfo != 0){
        printf("%s %d: dpotrf failed with a return value of %d. uplo:%d m:%d A:%p lda:%d\n", 
               __FILE__, __LINE__, iinfo, params_tlr->uplo, tempkm, T, ld_Ag_k);
        fflush(stdout);
    }

    /* Propagate error information up the call stack
     * Only set info if no previous error was recorded */
    if ( iinfo != 0 && params_tlr->info == 0 )
        params_tlr->info = k*descA->mb+iinfo; /* Should return here */
}

/**
 * @brief True if the POTRF of a diagonal tile j <= k failed (the matrix, as
 * compressed or rounded, is not positive definite there)
 *
 * The CPU POTRF records the first failure in params->info (k*NB+iinfo), the
 * GPU POTRF its info per tile in info_gpu (copied on the POTRF's stream, so
 * it is on the host once the POTRF task has completed). Both were read only
 * after the factorization, so the TRSMs went on with a failed factor, filled
 * the panel with NaN, and HCORE stopped on a NaN input (info=-4 in its QR).
 * The TRSMs skip their tile after a failure instead: the factor is wrong
 * anyway and the run ends with the failure reported in params->info.
 */
int hicma_parsec_potrf_failed( hicma_parsec_params_t *params_tlr, int k )
{
    static volatile int reported = 0;
    int j = -1;
    if( 0 != params_tlr->info && (params_tlr->info - 1) / params_tlr->NB <= k )
        j = (params_tlr->info - 1) / params_tlr->NB;
    if( j < 0 && NULL != params_tlr->info_gpu ) {
        for( int i = 0; i <= k; i++ ) {
            if( 0 != params_tlr->info_gpu[i] ) { j = i; break; }
        }
    }
    if( j < 0 )
        return 0;
    if( !reported && __sync_bool_compare_and_swap(&reported, 0, 1) ) {
        fprintf(stderr, "HiCMA-X: the POTRF of diagonal tile %d failed: the matrix is not positive definite "
                "at this tolerance/precision. The TRSMs of columns %d and later are skipped; the factorization "
                "reports the failure.\n", j, j);
    }
    return 1;
}


/**
 * @brief CPU implementation of TRSM (Triangular Solve) for a single tile
 * 
 * TRSM solves triangular matrix equations: C = alpha * op(A)^(-1) * C
 * This function handles various data types (double, single, half precision) and
 * both dense and low-rank matrix structures. It performs the triangular solve
 * operation as part of the Cholesky factorization process.
 * 
 * @param[in] descA Matrix descriptor for the input matrix A
 * @param[in] descRank Matrix descriptor for rank tracking (optional)
 * @param[in,out] params_tlr HICMA parameters containing factorization settings
 * @param[in] es PaRSEC execution stream for this task
 * @param[in] p_work_full_sp Memory pool for single precision temporary buffers
 * @param[in] T Pointer to the triangular matrix tile A(k,k)
 * @param[in,out] C Pointer to the matrix tile C(m,k) to be updated
 * @param[in] m Row index of the tile being updated
 * @param[in] k Column index (diagonal tile index)
 * @param[in] Crank Rank of the low-rank tile C (for low-rank case)
 */
void hicma_parsec_core_trsm_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work_full_sp,
        void *T, void *C, int m, int k, int Crank )
{
    if( hicma_parsec_potrf_failed(params_tlr, k) )
        return;
    int counter_id = es->th_id;
#if PRINT_RANK > 1
    /* Initialize rank tracking for low-rank tiles */
    hicma_parsec_gather_rank_initial( descA, descRank, params_tlr, m, k, k, Crank );
#endif

    // Calculate actual tile dimensions
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldak = BLKLDD( descA, k );  // Leading dimension of triangular matrix T
    int ldam = BLKLDD( descA, m );  // Leading dimension of matrix C
    uint16_t storage_precision = params_tlr->decisions[k*descA->lmt+m];
    if( DENSE_DP != storage_precision && LOW_RANK_DP != storage_precision &&
            LOW_RANK_SP != storage_precision ) {
        /* Dense HP/FP8 decisions are materialized as SP by TRSM. */
        storage_precision = DENSE_SP;
    }
    params_tlr->decisions_storage_final[k*descA->lmt+m] = storage_precision;
    if(DEBUG_INFO) printf("TRSM (%d, %d): %d\n", m, k, Crank);

    /* Handle different data types and matrix structures */
    
    // Case 1: Dense double precision TRSM
    if( DENSE_DP == params_tlr->decisions[k*descA->lmt+m] ) {
        // Standard dense double precision triangular solve
        // Operation: C = C * A^(-T) where A is lower triangular
        CORE_dtrsm(PlasmaRight, PlasmaLower, PlasmaTrans, PlasmaNonUnit,
                   tempmm, descA->mb,
                   (double)1.0, T /*A(k, k)*/, ldak,
                                C /*A(m, k)*/, ldam);

    } 
    // Case 2: Dense single, half or FP8 precision TRSM (all stored as FP32 on the CPU)
    else if( DENSE_SP == params_tlr->decisions[k*descA->lmt+m] || DENSE_HP == params_tlr->decisions[k*descA->lmt+m]
             || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+m] ) {

        /* Convert triangular matrix T to single precision if needed */
        void *T_s = parsec_private_memory_pop( p_work_full_sp );
        void *T_use = T;
        if( DENSE_DP == params_tlr->decisions_send[k*params_tlr->NT+k] ) {
            // Convert double precision T to single precision for computation
			hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
			HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, T, descA->mb, OMNICAST_FP32, T_s, descA->mb, descA->mb, descA->nb,
			        HICMA_OMNICAST_SR(params_tlr->enable_stochastic_rounding, hicma_parsec_sr_seed(k, k))) );
			T_use = T_s;
		}

		// Single precision triangular solve
		CORE_strsm(PlasmaRight, PlasmaLower, PlasmaTrans, PlasmaNonUnit,
				tempmm, descA->mb,
				(float)1.0, T_use /*A(k, k)*/, ldak,
                               C     /*A(m, k)*/, ldam);

        /* Return temporary buffer to memory pool */
        parsec_private_memory_push( p_work_full_sp, T_s );

    } 
    // Case 3: Low-rank double precision TRSM
    else if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {

        int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
        int ldak = BLKLDD( descA, k );
        int ldam = BLKLDD( descA, m );
        // Pointer to the V part of the low-rank matrix C = U * V^T
        void *Cv = (void *)C + descA->mb * Crank * sizeof(double);

        /* Validate rank constraints for memory allocation
         * The rank must not exceed half the tile size to ensure sufficient temporary buffers */
        if( Crank * 2 > descA->mb ) {
            fprintf(stderr, "in TRSM %d %d Crank %d is bigger than half of tile size %d\n", m, k, Crank, descA->mb);
            //exit(1);
        }

        /* Skip computational kernels on off-band tiles for performance optimization */
#if TLR_BOUND_WITHOUT_OFFBAND_GEMM_TRSM
        return;
#endif

        // Low-rank TRSM: V <- T^{-1} V, where V has as many rows as T (the
        // columns of the tile), independently of the tile's row count tempmm
        CORE_dtrsm(PlasmaLeft, PlasmaLower, PlasmaNoTrans, PlasmaNonUnit,
                descA->mb, Crank,
                (double)1.0, T, ldak,
                            Cv, ldam);

    } 
    // Case 4: Low-rank single precision TRSM
    else {
        int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
        int ldak = BLKLDD( descA, k );
        int ldam = BLKLDD( descA, m );
        // Pointer to the V part of the low-rank matrix C = U * V^T
        void *Cv = (void *)C + descA->mb * Crank * sizeof(float);

        /* Validate rank constraints for memory allocation */
        if( Crank * 2 > descA->mb ) {
            fprintf(stderr, "in TRSM %d %d Crank %d is bigger than half of tile size %d\n", m, k, Crank, descA->mb);
            //exit(1);
        }

        /* Skip computational kernels on off-band tiles for performance optimization */
#if TLR_BOUND_WITHOUT_OFFBAND_GEMM_TRSM
        return;
#endif

        /* Convert triangular matrix T to single precision */
        void *T_s = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, T, descA->mb, OMNICAST_FP32, T_s, descA->mb, descA->mb,
                descA->nb, NULL) );

        // Low-rank single precision TRSM: V <- T^{-1} V (see the DP case)
        CORE_strsm(PlasmaLeft, PlasmaLower, PlasmaNoTrans, PlasmaNonUnit,
                descA->mb, Crank,
                (float)1.0, T_s, ldak,
                             Cv, ldam);

        /* Return temporary buffer to memory pool */
        parsec_private_memory_push( p_work_full_sp, T_s );
    }

    /* Count floating-point operations for performance analysis */
    hicma_parsec_op_count_trsm( descA, params_tlr, m, k, es->th_id, tempmm, Crank );
}


/**
 * @brief Core SYRK (Symmetric Rank-K update) operation on CPU
 * 
 * This function performs the core SYRK operation for Cholesky factorization on CPU.
 * It handles both dense and low-rank matrix operations, with automatic precision
 * conversion based on the decision matrix. The function supports mixed-precision
 * computations and memory pool management for efficient memory usage.
 * 
 * @param[in] descA Pointer to the main matrix descriptor
 * @param[in] descRank Pointer to the rank matrix descriptor
 * @param[in] params_tlr HICMA PaRSEC parameters including decision matrix
 * @param[in] es Execution stream for task execution
 * @param[in] p_work General work memory pool
 * @param[in] p_work_full_dp Double precision work memory pool
 * @param[in] p_work_uv_dp Double precision UV work memory pool
 * @param[in] p_work_mbr Memory pool for matrix block rows
 * @param[in] p_work_rr Memory pool for rank reduction
 * @param[in] T Pointer to the target matrix tile (A(m,m))
 * @param[in] A Pointer to the source matrix tile (A(m,k))
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 * @param[in] rank Rank of the low-rank representation (if applicable)
 */
void hicma_parsec_core_syrk_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        void *T, void *A, int m, int k, int rank )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m*descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );

    /* No recursive, dense SYRK or low rank LR_SYRK */
    if( IS_DENSE(m, k) ) {
        if( DENSE_DP == params_tlr->decisions[m*descA->lmt+m] ) {
            double *A_d = A;

            if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] ) {
                A_d = parsec_private_memory_pop( p_work_full_dp );
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                        descA->mb, descA->nb, NULL) );
            }

            CORE_dsyrk(PlasmaLower, PlasmaNoTrans,
                    tempmm, descA->mb,
                    (double)-1.0, A_d /*A(m, k)*/, ldam,
                    (double) 1.0, T     /*A(m, m)*/, ldam);

            /* Push back to mempool */
            if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] ) {
                parsec_private_memory_push( p_work_full_dp, A_d );
            }
        } else {
            CORE_ssyrk(PlasmaLower, PlasmaNoTrans,
                    tempmm, descA->mb,
                    (float)-1.0, A /*A(m, k)*/, ldam,
                    (float) 1.0, T /*A(m, m)*/, ldam);
        }

    } else {
        /* If rank is 0, return */
        if( 0 == rank ) {
            return;
        }

        int ldau = BLKLDD( descA, m );
        int ldav = BLKLDD( descA, m );
        void *Au, *Av, *A_d;

        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            Au = (void *)A;
            Av = (void *)A + descA->mb * rank * sizeof(double);
        } else {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    rank * 2, NULL) );
            Au = (void *)A_d;
            Av = (void *)A_d + descA->mb * rank * sizeof(double);
        }


#if CALL_HCORE_DSYRK
        void *p_elem_work = parsec_private_memory_pop( p_work );
        flop_counter flops;
        HCORE_dsyrk(PlasmaLower, PlasmaNoTrans,
                tempmm, rank,
                (double)-1.0,
                Au /*A(m, k)*/, ldau,
                Av /*A(m, k)*/, ldav,
                (double) 1.0, T /*A(m, m)*/, ldam, p_elem_work, &flops);
        parsec_private_memory_push( p_work, p_elem_work );

        /* If want to call 3 gemms instead */
#else
        void *p_elem_work_mbr = parsec_private_memory_pop( p_work_mbr );
        void *p_elem_work_rr = parsec_private_memory_pop( p_work_rr );

        /* tmp_rr = trans(Av) * Av */
        CORE_dgemm(PlasmaTrans, PlasmaNoTrans,
                rank, rank, descA->mb,
                (double) 1.0, Av             /*A(k, m)*/, descA->mb,
                              Av             /*A(k, n)*/, descA->mb,
                (double) 0.0, p_elem_work_rr /*A(m, n)*/, rank);

        /* tmp_mbr = tmp_rr * trans(Au) */
        CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                rank, descA->mb, rank,
                (double) 1.0, p_elem_work_rr  /*A(m, k)*/, rank,
                              Au              /*A(n, k)*/, descA->mb,
                (double) 0.0, p_elem_work_mbr /*A(m, n)*/, rank);

        /* T = T - Au * tmp_mbr */
        CORE_dgemm(PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, rank,
                (double)-1.0, Au              /*A(m, k)*/, descA->mb,
                              p_elem_work_mbr /*A(k, n)*/, rank,
                (double) 1.0, T               /*A(m, n)*/, descA->mb);

        parsec_private_memory_push( p_work_mbr, p_elem_work_mbr );
        parsec_private_memory_push( p_work_rr, p_elem_work_rr );
#endif

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            parsec_private_memory_push( p_work_uv_dp, A_d );
        }
    }

    /* Operation count */
    hicma_parsec_op_count_syrk( descA, params_tlr, m, k, es->th_id, tempmm, IS_DENSE(m, k)? 0: rank );
}


/**
 * @brief Core SYRK (Symmetric Rank-K update) operation on CPU
 *        Adaptive decision during runtime
 * 
 * This function performs the core SYRK operation for Cholesky factorization on CPU.
 * It handles both dense and low-rank matrix operations, with automatic precision
 * conversion based on the decision matrix. The function supports mixed-precision
 * computations and memory pool management for efficient memory usage.
 * 
 * @param[in] descA Pointer to the main matrix descriptor
 * @param[in] descRank Pointer to the rank matrix descriptor
 * @param[in] params_tlr HICMA PaRSEC parameters including decision matrix
 * @param[in] es Execution stream for task execution
 * @param[in] p_work General work memory pool
 * @param[in] p_work_full_dp Double precision work memory pool
 * @param[in] p_work_uv_dp Double precision UV work memory pool
 * @param[in] p_work_mbr Memory pool for matrix block rows
 * @param[in] p_work_rr Memory pool for rank reduction
 * @param[in] T Pointer to the target matrix tile (A(m,m))
 * @param[in] A Pointer to the source matrix tile (A(m,k))
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 * @param[in] rank Rank of the low-rank representation (if applicable)
 */
void hicma_parsec_core_syrk_runtime_decision_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        void *T, void *A, int m, int k, int rank, void *A_norm )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m*descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    uint16_t Aprecision = (params_tlr->adaptive_decision_runtime)? hicma_tile_meta_precision(A_norm): (uint16_t)-1;

    /* No recursive, dense SYRK or low rank LR_SYRK */
    if( IS_DENSE(m, k) ) {
        if( DENSE_DP == params_tlr->decisions[m*descA->lmt+m] ) {
            double *A_d = A;

            //if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] ) {
            if( DENSE_DP != Aprecision ) {
                A_d = parsec_private_memory_pop( p_work_full_dp );
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                        descA->mb, descA->nb, NULL) );
            }

            CORE_dsyrk(PlasmaLower, PlasmaNoTrans,
                    tempmm, descA->mb,
                    (double)-1.0, A_d /*A(m, k)*/, ldam,
                    (double) 1.0, T     /*A(m, m)*/, ldam);

            /* Push back to mempool */
            if( DENSE_DP != Aprecision ) {
                parsec_private_memory_push( p_work_full_dp, A_d );
            }
        } else {
            fprintf(stderr, "CORE_ssyrk should not be reached!\n");
            CORE_ssyrk(PlasmaLower, PlasmaNoTrans,
                    tempmm, descA->mb,
                    (float)-1.0, A /*A(m, k)*/, ldam,
                    (float) 1.0, T /*A(m, m)*/, ldam);
        }

    } else {
        fprintf(stderr, "You should reach here in hicma_parsec_core_syrk_runtime_decision_cpu!\n");
        /* If rank is 0, return */
        if( 0 == rank ) {
            return;
        }

        int ldau = BLKLDD( descA, m );
        int ldav = BLKLDD( descA, m );
        void *Au, *Av, *A_d;

        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            Au = (void *)A;
            Av = (void *)A + descA->mb * rank * sizeof(double);
        } else {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    rank * 2, NULL) );
            Au = (void *)A_d;
            Av = (void *)A_d + descA->mb * rank * sizeof(double);
        }


#if CALL_HCORE_DSYRK
        void *p_elem_work = parsec_private_memory_pop( p_work );
        flop_counter flops;
        HCORE_dsyrk(PlasmaLower, PlasmaNoTrans,
                tempmm, rank,
                (double)-1.0,
                Au /*A(m, k)*/, ldau,
                Av /*A(m, k)*/, ldav,
                (double) 1.0, T /*A(m, m)*/, ldam, p_elem_work, &flops);
        parsec_private_memory_push( p_work, p_elem_work );

        /* If want to call 3 gemms instead */
#else
        void *p_elem_work_mbr = parsec_private_memory_pop( p_work_mbr );
        void *p_elem_work_rr = parsec_private_memory_pop( p_work_rr );

        /* tmp_rr = trans(Av) * Av */
        CORE_dgemm(PlasmaTrans, PlasmaNoTrans,
                rank, rank, descA->mb,
                (double) 1.0, Av             /*A(k, m)*/, descA->mb,
                              Av             /*A(k, n)*/, descA->mb,
                (double) 0.0, p_elem_work_rr /*A(m, n)*/, rank);

        /* tmp_mbr = tmp_rr * trans(Au) */
        CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                rank, descA->mb, rank,
                (double) 1.0, p_elem_work_rr  /*A(m, k)*/, rank,
                              Au              /*A(n, k)*/, descA->mb,
                (double) 0.0, p_elem_work_mbr /*A(m, n)*/, rank);

        /* T = T - Au * tmp_mbr */
        CORE_dgemm(PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, rank,
                (double)-1.0, Au              /*A(m, k)*/, descA->mb,
                              p_elem_work_mbr /*A(k, n)*/, rank,
                (double) 1.0, T               /*A(m, n)*/, descA->mb);

        parsec_private_memory_push( p_work_mbr, p_elem_work_mbr );
        parsec_private_memory_push( p_work_rr, p_elem_work_rr );
#endif

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            parsec_private_memory_push( p_work_uv_dp, A_d );
        }
    }

    /* Operation count */
    hicma_parsec_op_count_syrk( descA, params_tlr, m, k, es->th_id, tempmm, IS_DENSE(m, k)? 0: rank );
}
/**
 * @brief CPU implementation of GEMM (General Matrix Multiply) for dense matrices
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * all matrices (C, A, B) are dense. It handles different data types (double,
 * single precision, half precision) and supports various memory layouts.
 * The function is part of the HICMA Cholesky factorization kernel.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in] descRank Matrix descriptor for rank information
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] es Execution stream for the operation
 * @param[in] p_work Memory pool for general workspace
 * @param[in] p_work_full_dp Memory pool for double precision full matrices
 * @param[in] p_work_full_sp Memory pool for single precision full matrices
 * @param[in] p_work_full_hp Memory pool for half precision full matrices
 * @param[in] p_work_uv_dp Memory pool for double precision U/V matrices
 * @param[in] p_work_uv_sp Memory pool for single precision U/V matrices
 * @param[in] p_work_mbr Memory pool for matrix block rank operations
 * @param[in] p_work_rr Memory pool for rank-rank operations
 * @param[in,out] C Matrix C (result matrix)
 * @param[in] A Matrix A (first operand)
 * @param[in] B Matrix B (second operand)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (unused for dense matrices)
 * @param[in] Brank Rank of matrix B (unused for dense matrices)
 */
void hicma_parsec_core_gemm_denseC_denseA_denseB_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_full_hp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        void *C, void *A, void *B,
        int m, int n, int k,
        int Crank, int Arank, int Brank,
        double Anorm, double Bnorm )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int tempnn = n == descA->nt-1 ? descA->n - n * descA->nb : descA->nb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    int verbose = params_tlr->verbose;
    int counter_stride = params_tlr->counter_stride;
    int tid = es->th_id;
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *B_d, *B_s, *A_h, *B_h;

    // Get new decision during runtime
    uint16_t new_decision = params_tlr->decisions[n*descA->lmt+m];
    if(params_tlr->adaptive_decision_runtime) {
        hicma_parsec_get_precision_tile(params_tlr, &new_decision, Anorm*Bnorm, m, n);
        if(new_decision != params_tlr->decisions[n*descA->lmt+m] && params_tlr->verbose > 99) {
            printf("The decision in gemm(%d, %d, %d) has been changed from %u to %u: norm_old %lf norm_new %.16lf (Anorm %.16lf Bnorm %.16lf)\n", m, n, k, params_tlr->decisions[n*descA->lmt+m], new_decision, params_tlr->norm_tile[n*params_tlr->NT+m], Anorm * Bnorm, Anorm, Bnorm);
            //printf("GEMM Norm %d %d : %.10lf\n", m, k, Anorm);
            //printf("GEMM Norm %d %d : %.10lf\n", n, k, Bnorm);
        }
    }
    
    if(verbose > 1) {
        if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
            params_tlr->nb_gemms[DENSE_DP*counter_stride+tid] += 1;
        } else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] ) {
            params_tlr->nb_gemms[DENSE_SP*counter_stride+tid] += 1;
        } else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ) { 
            params_tlr->nb_gemms[DENSE_HP*counter_stride+tid] += 1;
        } else if(LOW_RANK_DP == params_tlr->decisions[n*descA->lmt+m] ) {
            params_tlr->nb_gemms[LOW_RANK_DP*counter_stride+tid] += 1;
        } else if(LOW_RANK_SP == params_tlr->decisions[n*descA->lmt+m] ) {
            params_tlr->nb_gemms[LOW_RANK_SP*counter_stride+tid] += 1;
        }
    }

    if(DEBUG_INFO) printf("GEMM_CPU (%d, %d, %d) : %d %d %d : C_DENSE, A_DENSE, B_DENSE\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    /* If dgemm */
    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] ) {
            A_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( DENSE_DP != params_tlr->decisions[k*descA->lmt+n] ) {
            B_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_d;
        }

        CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                tempmm, descA->mb, descA->mb,
                (double)-1.0, A_use /*A(m, k)*/, ldam,
                              B_use /*A(n, k)*/, ldan,
                (double) 1.0, C     /*A(m, n)*/, ldam);

        /* Push back to mempool */
        if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_full_dp, A_d );

        if( DENSE_DP != params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_dp, B_d );

        /* If sgemm */
    } else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_full_sp );
			hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
			HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb, descA->nb,
			        HICMA_OMNICAST_SR(params_tlr->enable_stochastic_rounding, hicma_parsec_sr_seed(m, k))) );
			A_use = A_s;
		}

		/* Convert datatype, B */
		if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
			B_s = parsec_private_memory_pop( p_work_full_sp );
			hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
			HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb, descA->nb,
			        HICMA_OMNICAST_SR(params_tlr->enable_stochastic_rounding, hicma_parsec_sr_seed(n, k))) );
			B_use = B_s;
		}

		CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
				tempmm, descA->mb, descA->mb,
				(float)-1.0, A_use /*A(m, k)*/, ldam,
				B_use /*A(n, k)*/, ldan,
                (float) 1.0, C     /*A(m, n)*/, ldam);

        /* Push back to mempool */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_full_sp, A_s );

        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_sp, B_s );
    }
#if !HAVE_HP_CPU
    /* Convert A and B in 16-bit and call sgemm */
    //else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ){
    else{
        if( params_tlr->enable_stochastic_rounding ) {
            hicma_parsec_warn_sr_hp_cpu();
        }

        /* Convert datatype, A */
        A_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(A, A_use, descA->mb, descA->nb, params_tlr->decisions[k*descA->lmt+m]);

        /* Convert datatype, B */
        B_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(B, B_use, descA->mb, descA->mb, params_tlr->decisions[k*descA->lmt+n] );

		CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                tempmm, descA->mb, descA->mb,
                (float)-1.0, A_use /*A(m, k)*/, ldam,
                             B_use /*A(n, k)*/, ldan,
                (float) 1.0, C     /*A(m, n)*/, ldam);

        parsec_private_memory_push(p_work_full_sp, A_use);
        parsec_private_memory_push(p_work_full_sp, B_use);
    }
#else
    /* If hgemm */
    //else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ){
    else{
        A_h = parsec_private_memory_pop( p_work_full_hp );
        B_h = parsec_private_memory_pop( p_work_full_hp );

        if( params_tlr->enable_stochastic_rounding ) {
            hicma_parsec_warn_sr_hp_cpu();
        }

        /* Convert datatype, A */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            //A_s = parsec_private_memory_pop( p_work_full_sp );
            //A_h = parsec_private_memory_pop( p_work_full_hp );
            //hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            //LAPACKE_dlag2s( LAPACK_COL_MAJOR, descA->mb, descA->nb, A, descA->mb, A_s, descA->mb );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP64, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            A_use = A_h;
        } else {
            //A_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            A_use = A_h;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            //B_s = parsec_private_memory_pop( p_work_full_sp );
            //B_h = parsec_private_memory_pop( p_work_full_hp );
            //hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            //LAPACKE_dlag2s( LAPACK_COL_MAJOR, descA->mb, descA->nb, B, descA->mb, B_s, descA->mb );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP64, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        } else {
            //B_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        }

        /* First local GEMM convert C from single to half */
        if( 0 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP32, OMNICAST_FP16, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        /* Call hgemm */
        fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaTrans,
                tempmm, descA->mb, descA->mb,
                (__fp16)-1.0, A_use /*A(m, k)*/, ldam,
                              B_use /*A(n, k)*/, ldan,
                (__fp16) 1.0, C /*A(m, n)*/, ldam);

        /* After last local GEMM convert C from half to single */
        if( n-1 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP16, OMNICAST_FP32, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        parsec_private_memory_push(p_work_full_hp, A_h);
        parsec_private_memory_push(p_work_full_hp, B_h);
    }
#endif

    /* Operation count */
    unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, tempmm, 0);
    params_tlr->op_band[es->th_id] += cnt;
    params_tlr->op_offpath[es->th_id] += cnt;
}


/**
 * @brief CPU implementation of GEMM (General Matrix Multiply) for dense matrices
 *        Adaptive decision during runtime
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * all matrices (C, A, B) are dense. It handles different data types (double,
 * single precision, half precision) and supports various memory layouts.
 * The function is part of the HICMA Cholesky factorization kernel.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in] descRank Matrix descriptor for rank information
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] es Execution stream for the operation
 * @param[in] p_work Memory pool for general workspace
 * @param[in] p_work_full_dp Memory pool for double precision full matrices
 * @param[in] p_work_full_sp Memory pool for single precision full matrices
 * @param[in] p_work_full_hp Memory pool for half precision full matrices
 * @param[in] p_work_uv_dp Memory pool for double precision U/V matrices
 * @param[in] p_work_uv_sp Memory pool for single precision U/V matrices
 * @param[in] p_work_mbr Memory pool for matrix block rank operations
 * @param[in] p_work_rr Memory pool for rank-rank operations
 * @param[in,out] C Matrix C (result matrix)
 * @param[in] A Matrix A (first operand)
 * @param[in] B Matrix B (second operand)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (unused for dense matrices)
 * @param[in] Brank Rank of matrix B (unused for dense matrices)
 */
void hicma_parsec_core_gemm_denseC_denseA_denseB_runtime_decision_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_full_hp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        parsec_data_copy_t *C_copy,
        void *C, void *A, void *B,
        int m, int n, int k,
        int Crank, int Arank, int Brank,
        void*A_norm, void* B_norm )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int tempnn = n == descA->nt-1 ? descA->n - n * descA->nb : descA->nb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    void *A_use = A;
    void *B_use = B;
    void *A_d, *B_d, *A_h, *B_h, *C_h;
    hicma_cpu_operand_t opA = {0}, opB = {0};   /* FP32 copies of A(m, k) and B(n, k) */
    double Anorm = (params_tlr->adaptive_decision_runtime)? hicma_tile_meta_norm(A_norm): 0;
    double Bnorm = (params_tlr->adaptive_decision_runtime)? hicma_tile_meta_norm(B_norm): 0;
    uint16_t Aprecision = (params_tlr->adaptive_decision_runtime)? hicma_tile_meta_precision(A_norm): (uint16_t)-1;
    uint16_t Bprecision = (params_tlr->adaptive_decision_runtime)? hicma_tile_meta_precision(B_norm): (uint16_t)-1;
    int verbose = params_tlr->verbose;
    int counter_stride = params_tlr->counter_stride;
    int tid = es->th_id;

    // Get new decision during runtime
    uint16_t Cprecision = params_tlr->decisions[n*descA->lmt+m];
    uint16_t new_decision = params_tlr->decisions[n*descA->lmt+m];
    if(params_tlr->adaptive_decision_runtime) {
        hicma_parsec_get_precision_tile(params_tlr, &new_decision, Anorm*Bnorm, m, n);
        if(new_decision != params_tlr->decisions[n*descA->lmt+m] && verbose > 99) {
            printf("The decision in gemm(%d, %d, %d) has been changed from %u to %u: norm_old %lf norm_new %.16lf (Anorm %.16lf Bnorm %.16lf) Aprecision %u Bprecision %u\n", m, n, k, params_tlr->decisions[n*descA->lmt+m], new_decision, params_tlr->norm_tile[n*params_tlr->NT+m], Anorm * Bnorm, Anorm, Bnorm, Aprecision, Bprecision);
            //printf("GEMM Norm %d %d : %.10lf\n", m, k, Anorm);
            //printf("GEMM Norm %d %d : %.10lf\n", n, k, Bnorm);
        }
    }

    if(params_tlr->verbose > 1) {
        if( DENSE_DP == new_decision ) {
            params_tlr->nb_gemms[DENSE_DP*counter_stride+tid] += 1;
        } else if( DENSE_SP == new_decision ) {
            params_tlr->nb_gemms[DENSE_SP*counter_stride+tid] += 1;
        } else if( DENSE_HP == new_decision ) {
            params_tlr->nb_gemms[DENSE_HP*counter_stride+tid] += 1;
        } else if( DENSE_FP8 == new_decision ) {
            params_tlr->nb_gemms[DENSE_FP8*counter_stride+tid] += 1;
        } else if(LOW_RANK_DP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_DP*counter_stride+tid] += 1;
        } else if(LOW_RANK_SP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_SP*counter_stride+tid] += 1;
        }
    }

    if(DEBUG_INFO) printf("GEMM_CPU (%d, %d, %d) : %d %d %d : C_DENSE, A_DENSE, B_DENSE\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);


    /* If dgemm */
    if( DENSE_DP == new_decision ) {
        /* Convert datatype, A */
        //if( DENSE_DP != params_tlr->decisions[k*descA->lmt+m] ) {
        if( DENSE_DP != Aprecision ) {
            A_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        //if( DENSE_DP != params_tlr->decisions[k*descA->lmt+n] ) {
        if( DENSE_DP != Bprecision ) {
            B_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_d;
        }

        /* Convert datatype, C: an FP32 C becomes FP64 */
        if( DENSE_DP != params_tlr->decisions[n*descA->lmt+m] ) {
            C = hicma_cpu_promote_tile_fp64(params_tlr, descA, C_copy, C, m, n, k, counter_id);
        }

        CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                tempmm, descA->mb, descA->mb,
                (double)-1.0, A_use /*A(m, k)*/, ldam,
                              B_use /*A(n, k)*/, ldan,
                (double) 1.0, C     /*A(m, n)*/, ldam);

        /* Push back to mempool */
        if( DENSE_DP != Aprecision )
            parsec_private_memory_push( p_work_full_dp, A_d );

        if( DENSE_DP != Bprecision )
            parsec_private_memory_push( p_work_full_dp, B_d );

#if ACC_DP
        params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
#else
        /* Re-calculate the decision for C */
        uint16_t updated_decision;
        double Cnorm = hicma_parsec_core_matrix_norm_get(C, descA->mb, descA->nb, descA->mb, "double", 0, 0, 0, 0);
        hicma_parsec_get_precision_tile(params_tlr, &updated_decision, Cnorm, m, n);
        if(DENSE_DP == updated_decision) {
            params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP64, OMNICAST_FP32, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
        }
#endif

        /* If sgemm */
    } else if( DENSE_SP == new_decision ) {
        /* Convert datatype, A and B: FP32 copies of the FP64 panel tiles */
        if( DENSE_DP == Aprecision ) {
            A_use = hicma_cpu_operand_fp32(params_tlr, descA, counter_id, m, k, A, p_work_full_sp, &opA);
        }
        if( DENSE_DP == Bprecision ) {
            B_use = hicma_cpu_operand_fp32(params_tlr, descA, counter_id, n, k, B, p_work_full_sp, &opB);
        }

#if ACC_DP
        void *C_use = parsec_private_memory_pop( p_work_full_dp );
        //CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
        //        tempmm, descA->mb, descA->nb,
        //        (float)1.0, A_use /*A(m, k)*/, ldam,
        //                     B_use /*A(n, k)*/, ldan,
        //        //(float)1.0,  C     /*A(m, n)*/, ldam);
        //        (float) 0.0, C_use     /*A(m, n)*/, ldam);

        /* For the first GEMM */
        //if( DENSE_DP != params_tlr->decisions[n*descA->lmt+m] ) {
        //    hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        //    HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP32, OMNICAST_FP64, C, (size_t)(descA->mb) * (descA->nb), NULL) );
        //}

        if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
            /* C(m, n) -= A(m, k) * A(n, k)^T, the product in FP32 */
            hicma_parsec_sgemm_sub_dp(tempmm, descA->mb, descA->nb,
                    A_use, ldam, B_use, ldan, C_use, C, ldam);
        } else {
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    tempmm, descA->mb, descA->nb,
                    (float)-1.0, A_use /*A(m, k)*/, ldam,
                                B_use /*A(n, k)*/, ldan,
                    (float)1.0,  C     /*A(m, n)*/, ldam);
                    //(float) 0.0, C_use     /*A(m, n)*/, ldam);
            params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
        }
        parsec_private_memory_push( p_work_full_dp, C_use);
        //params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
#else
        /* Convert datatype, C, in place */
        if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
            void *C_use = parsec_private_memory_pop( p_work_full_dp );
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    tempmm, descA->mb, descA->nb,
                    (float)1.0, A_use /*A(m, k)*/, ldam,
                    B_use /*A(n, k)*/, ldan,
                    //(float)1.0,  C     /*A(m, n)*/, ldam);
                (float) 0.0, C_use     /*A(m, n)*/, ldam);

            for(int j = 0; j < descA->nb; j++) {
                for(int i = 0; i < descA->mb; i++) {
                    ((double *)C)[j*descA->mb+i] -= ((float*)C_use)[j*descA->mb+i];
                }
            }

            parsec_private_memory_push( p_work_full_dp, C_use);

            /* Re-calculate the decision for C */
            uint16_t updated_decision;
            double Cnorm = hicma_parsec_core_matrix_norm_get(C, descA->mb, descA->nb, descA->mb, "double", 0, 0, 0, 0);
            hicma_parsec_get_precision_tile(params_tlr, &updated_decision, Cnorm, m, n);
            if(DENSE_DP == updated_decision) {
                params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
            } else {
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP64, OMNICAST_FP32, C,
                        (size_t)(descA->mb) * (descA->nb), NULL) );
                params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
            }

        } else {
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    tempmm, descA->mb, descA->nb,
                    (float)-1.0, A_use /*A(m, k)*/, ldam,
                    B_use /*A(n, k)*/, ldan,
                    (float)1.0,  C     /*A(m, n)*/, ldam);
            //(float) 0.0, C_use     /*A(m, n)*/, ldam);

            /* Re-calculate the decision for C */
            uint16_t updated_decision;
            double Cnorm = hicma_parsec_core_matrix_norm_get(C, descA->mb, descA->nb, descA->mb, "float", 0, 0, 0, 0);
            hicma_parsec_get_precision_tile(params_tlr, &updated_decision, Cnorm, m, n);
            if(DENSE_DP == updated_decision) {
                C = hicma_cpu_promote_tile_fp64(params_tlr, descA, C_copy, C, m, n, k, counter_id);
                params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
            } else {
                params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
            }
        }
#endif
    }
#if !HAVE_HP_CPU
    /* Convert A and B in 16-bit and call sgemm */
    //else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ){
    else{
            /* Convert datatype, A */
        A_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(A, A_use, descA->mb, descA->nb, Aprecision);

        /* Convert datatype, B */
        B_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(B, B_use, descA->mb, descA->mb, Bprecision);

#if ACC_DP
        void *C_use = parsec_private_memory_pop( p_work_full_dp );

        /* For the first GEMM: an FP32 C becomes FP64 */
        if( DENSE_DP != params_tlr->decisions[n*descA->lmt+m] ) {
            C = hicma_cpu_promote_tile_fp64(params_tlr, descA, C_copy, C, m, n, k, counter_id);
        }

        /* C(m, n) -= A(m, k) * A(n, k)^T, the product in FP32 */
        hicma_parsec_sgemm_sub_dp(tempmm, descA->mb, descA->nb,
                A_use, ldam, B_use, ldan, C_use, C, ldam);
        parsec_private_memory_push( p_work_full_dp, C_use);
        params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
#else
        /* Convert datatype, C, in place */
        if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
            void *C_use = parsec_private_memory_pop( p_work_full_dp );
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    tempmm, descA->mb, descA->nb,
                    (float)1.0, A_use /*A(m, k)*/, ldam,
                    B_use /*A(n, k)*/, ldan,
                    //(float)1.0,  C     /*A(m, n)*/, ldam);
                (float) 0.0, C_use     /*A(m, n)*/, ldam);

            for(int j = 0; j < descA->nb; j++) {
                for(int i = 0; i < descA->mb; i++) {
                    ((double *)C)[j*descA->mb+i] -= ((float*)C_use)[j*descA->mb+i];
                }
            }
            parsec_private_memory_push( p_work_full_dp, C_use);

            /* Re-calculate the decision for C */
            uint16_t updated_decision;
            double Cnorm = hicma_parsec_core_matrix_norm_get(C, descA->mb, descA->nb, descA->mb, "double", 0, 0, 0, 0);
            hicma_parsec_get_precision_tile(params_tlr, &updated_decision, Cnorm, m, n);
            if(DENSE_DP == updated_decision) {
                params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
            } else {
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP64, OMNICAST_FP32, C,
                        (size_t)(descA->mb) * (descA->nb), NULL) );
                params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
            }
        } else {
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    tempmm, descA->mb, descA->mb,
                    (float)-1.0, A_use /*A(m, k)*/, ldam,
                    B_use /*A(n, k)*/, ldan,
                    (float) 1.0, C     /*A(m, n)*/, ldam);

            /* Re-calculate the decision for C */
            uint16_t updated_decision;
            double Cnorm = hicma_parsec_core_matrix_norm_get(C, descA->mb, descA->nb, descA->mb, "float", 0, 0, 0, 0);
            hicma_parsec_get_precision_tile(params_tlr, &updated_decision, Cnorm, m, n);
            if(DENSE_DP == updated_decision) {
                C = hicma_cpu_promote_tile_fp64(params_tlr, descA, C_copy, C, m, n, k, counter_id);
                params_tlr->decisions[n*descA->lmt+m] = DENSE_DP;
            } else {
                params_tlr->decisions[n*descA->lmt+m] = DENSE_SP;
            }
        }
#endif

        parsec_private_memory_push(p_work_full_sp, A_use);
        parsec_private_memory_push(p_work_full_sp, B_use);
    }
#else
        /* If hgemm */
        //else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ){
    else {
        A_h = parsec_private_memory_pop( p_work_full_hp );
        B_h = parsec_private_memory_pop( p_work_full_hp );
        C_h = parsec_private_memory_pop( p_work_full_hp );

        /* Convert datatype, A */
        if( DENSE_DP == Aprecision ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP64, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            A_use = A_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            A_use = A_h;
        }

        /* Convert datatype, B */
        if( DENSE_DP == Bprecision ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP64, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        }

        /* Push back to mempool */
        parsec_private_memory_push(p_work_full_hp, A_h);
        parsec_private_memory_push(p_work_full_hp, B_h);
        parsec_private_memory_push(p_work_full_hp, C_h);

    }
#endif

    /* Done with the panel tiles: their cached copies are freed after the last GEMM reading them */
    hicma_cpu_operand_done(params_tlr, descA, m, k, &opA);
    hicma_cpu_operand_done(params_tlr, descA, n, k, &opB);

    if( 0 == k ) {
        params_tlr->decisions_gemm_first[n*descA->lmt+m] = new_decision;
    }
    if( k + 1 == n ) {
        params_tlr->decisions_gemm_last[n*descA->lmt+m] = new_decision;
    }

    /* Operation count */
    unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, tempmm, 0);
    params_tlr->op_band[es->th_id] += cnt;
    params_tlr->op_offpath[es->th_id] += cnt;
}


/**
 * @brief CPU implementation of GEMM for dense result matrix C with low-rank matrix A and dense matrix B
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * matrix A is low-rank (stored as U*V^T), matrix B is dense, and result matrix C is dense.
 * It handles the low-rank decomposition of A and performs efficient matrix operations
 * using the rank structure to reduce computational complexity.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in] descRank Matrix descriptor for rank information
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] es Execution stream for the operation
 * @param[in] p_work Memory pool for general workspace
 * @param[in] p_work_full_dp Memory pool for double precision full matrices
 * @param[in] p_work_full_sp Memory pool for single precision full matrices
 * @param[in] p_work_full_hp Memory pool for half precision full matrices
 * @param[in] p_work_uv_dp Memory pool for double precision U/V matrices
 * @param[in] p_work_uv_sp Memory pool for single precision U/V matrices
 * @param[in] p_work_mbr Memory pool for matrix block rank operations
 * @param[in] p_work_rr Memory pool for rank-rank operations
 * @param[in,out] C Matrix C (result matrix, dense)
 * @param[in] A Matrix A (low-rank, stored as U*V^T)
 * @param[in] B Matrix B (dense)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (low-rank)
 * @param[in] Brank Rank of matrix B (unused for dense matrices)
 */
void hicma_parsec_core_gemm_denseC_lrA_denseB_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_full_hp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        void *C, void *A, void *B,
        int m, int n, int k,
        int Crank, int Arank, int Brank )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *B_d, *B_s, *A_h, *B_h;

    /* If rank is 0, return */
    if( 0 == Arank ) {
        return;
    }

    if(DEBUG_INFO) printf("GEMM_CPU (%d, %d, %d) : %d %d %d : C_DENSE, A_LOW_RANK, B_DENSE\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    void *p_elem_work_mbr = parsec_private_memory_pop( p_work_mbr );
    void *Au, *Av;

    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( DENSE_SP == params_tlr->decisions[k*descA->lmt+n] || DENSE_HP == params_tlr->decisions[k*descA->lmt+n] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+n] ) {
            B_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);

        /* tmp_mbr = trans(Av) * trans(B) */
        CORE_dgemm(PlasmaTrans, PlasmaTrans,
                Arank, descA->mb, descA->mb,
                (double)1.0, Av /*A(m, k)*/, descA->mb,
                             B_use /*A(n, m)*/, descA->mb,
                (double)0.0, p_elem_work_mbr /*A(k, n)*/, Arank);

        /* C = C - Au * tmp_mbr */
        CORE_dgemm(PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, Arank,
                (double)-1.0, Au              /*A(m, k)*/, descA->mb,
                              p_elem_work_mbr /*A(k, n)*/, Arank,
                (double) 1.0, C               /*A(m, n)*/, descA->mb);

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_dp, A_d );

        if( DENSE_SP == params_tlr->decisions[k*descA->lmt+n] || DENSE_HP == params_tlr->decisions[k*descA->lmt+n] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_dp, B_d );

    } else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_full_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);

        /* tmp_mbr = trans(Av) * trans(B) */
        CORE_sgemm(PlasmaTrans, PlasmaTrans,
                Arank, descA->mb, descA->mb,
                (float)1.0, Av /*A(m, k)*/, descA->mb,
                            B_use /*A(n, m)*/, descA->mb,
                (float)0.0, p_elem_work_mbr /*A(k, n)*/, Arank);

        /* C = C - Au * tmp_mbr */
        CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, Arank,
                (float)-1.0, Au              /*A(m, k)*/, descA->mb,
                             p_elem_work_mbr /*A(k, n)*/, Arank,
                (float) 1.0, C               /*A(m, n)*/, descA->mb);

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_sp, A_s );

        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_sp, B_s );
    }

#if !HAVE_HP_CPU
    /* Convert A and B in 16-bit and call sgemm */
    else {
        /* Convert datatype, A */
        A_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(A, A_use, descA->mb, Arank * 2, params_tlr->decisions[k*descA->lmt+m]);

        /* Convert datatype, B */
        B_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(B, B_use, descA->mb, descA->mb, params_tlr->decisions[k*descA->lmt+n]);

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);

        /* tmp_mbr = trans(Av) * trans(B) */
        CORE_sgemm(PlasmaTrans, PlasmaTrans,
                Arank, descA->mb, descA->mb,
                (float)1.0, Av /*A(m, k)*/, descA->mb,
                            B_use /*A(n, m)*/, descA->mb,
                (float)0.0, p_elem_work_mbr /*A(k, n)*/, Arank);

        /* C = C - Au * tmp_mbr */
        CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, Arank,
                (float)-1.0, Au              /*A(m, k)*/, descA->mb,
                             p_elem_work_mbr /*A(k, n)*/, Arank,
                (float) 1.0, C               /*A(m, n)*/, descA->mb);

        /* Push back to mempool */
        parsec_private_memory_push( p_work_full_sp, A_use );
        parsec_private_memory_push( p_work_full_sp, B_use );
    }
#else
    else {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_full_sp );
            A_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A_s, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (Arank * 2),
                    NULL) );
            A_use = A_h;
        } else {
            A_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (Arank * 2),
                    NULL) );
            A_use = A_h;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_full_sp );
            B_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    descA->nb, NULL) );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B_s, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        } else {
            B_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
            B_use = B_h;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float) / 2;

        /* First local GEMM convert C from single to half */
        if( 0 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP32, OMNICAST_FP16, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        /* tmp_mbr = trans(Av) * trans(B) */
        fjcblas_gemm_r16(CblasColMajor, PlasmaTrans, PlasmaTrans,
                Arank, descA->mb, descA->mb,
                (__fp16)1.0, Av              /*A(m, k)*/, descA->mb,
                B_use           /*A(n, m)*/, descA->mb,
                (__fp16)0.0, p_elem_work_mbr /*A(k, n)*/, Arank);

        /* C = C - Au * tmp_mbr */
        fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaNoTrans,
                descA->mb, descA->mb, Arank,
                (__fp16)-1.0, Au              /*A(m, k)*/, descA->mb,
                p_elem_work_mbr /*A(k, n)*/, Arank,
                (__fp16) 1.0, C               /*A(m, n)*/, descA->mb);

        /* After last local GEMM convert C from half to single */
        if( n-1 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP16, OMNICAST_FP32, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
                parsec_private_memory_push(p_work_full_sp, A_s);
                parsec_private_memory_push(p_work_full_hp, A_h);
            } else {
                parsec_private_memory_push(p_work_full_hp, A_h);
            }

            if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
                parsec_private_memory_push(p_work_full_sp, B_s);
                parsec_private_memory_push(p_work_full_hp, B_h);
            } else {
                parsec_private_memory_push(p_work_full_hp, B_h);
            }

        }
#endif

        parsec_private_memory_push( p_work_mbr, p_elem_work_mbr );

        /* Operation count */
        unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, Arank, 0) * 2;
        params_tlr->op_band[es->th_id] += cnt;
        params_tlr->op_offpath[es->th_id] += cnt;
}


/**
 * @brief CPU implementation of GEMM for dense result matrix C with low-rank matrices A and B
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * both matrices A and B are low-rank (stored as U*V^T), and result matrix C is dense.
 * It efficiently handles the low-rank decomposition of both operands and performs
 * matrix operations using the rank structure to minimize computational complexity.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in] descRank Matrix descriptor for rank information
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] es Execution stream for the operation
 * @param[in] p_work Memory pool for general workspace
 * @param[in] p_work_full_dp Memory pool for double precision full matrices
 * @param[in] p_work_full_sp Memory pool for single precision full matrices
 * @param[in] p_work_full_hp Memory pool for half precision full matrices
 * @param[in] p_work_uv_dp Memory pool for double precision U/V matrices
 * @param[in] p_work_uv_sp Memory pool for single precision U/V matrices
 * @param[in] p_work_mbr Memory pool for matrix block rank operations
 * @param[in] p_work_rr Memory pool for rank-rank operations
 * @param[in,out] C Matrix C (result matrix, dense)
 * @param[in] A Matrix A (low-rank, stored as U*V^T)
 * @param[in] B Matrix B (low-rank, stored as U*V^T)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (low-rank)
 * @param[in] Brank Rank of matrix B (low-rank)
 */
void hicma_parsec_core_gemm_denseC_lrA_lrB_cpu( parsec_tiled_matrix_t* descA,
        parsec_tiled_matrix_t* descRank,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_full_hp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_memory_pool_t *p_work_mbr,
        parsec_memory_pool_t *p_work_rr,
        void *C, void *A, void *B,
        int m, int n, int k,
        int Crank, int Arank, int Brank )
{
    int counter_id = es->th_id;
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *B_d, *B_s, *A_h, *B_h;

    /* If rank is 0, return */
    if( 0 == Arank || 0 == Brank ) {
        return;
    }

    if(DEBUG_INFO) printf("GEMM_CPU (%d, %d, %d) : %d %d %d : C_DENSE, A_LOW_RANK, B_LOW_RANK\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    void *p_elem_work_mbr = parsec_private_memory_pop( p_work_mbr );
    void *p_elem_work_rr = parsec_private_memory_pop( p_work_rr );
    void *Au, *Av, *Bu, *Bv;

    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    Brank * 2, NULL) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(double);

        /* tmp_rr = trans(Av) * Bv */
        CORE_dgemm(PlasmaTrans, PlasmaNoTrans,
                Arank, Brank, descA->mb,
                (double) 1.0, Av             /*A(k, m)*/, descA->mb,
                              Bv             /*A(k, n)*/, descA->mb,
                (double) 0.0, p_elem_work_rr /*A(m, n)*/, Arank);

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            CORE_dgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, Brank, Arank,
                    (double) 1.0, Au              /*A(m, k)*/, descA->mb,
                                  p_elem_work_rr  /*A(k, n)*/, Arank,
                    (double) 0.0, p_elem_work_mbr /*A(m, n)*/, descA->mb);

            /* C = C - tmp_mbr * trans(Bu) */
            CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                    descA->mb, descA->mb, Brank,
                    (double)-1.0, p_elem_work_mbr /*A(m, k)*/, descA->mb,
                                  Bu              /*A(n, k)*/, descA->mb,
                    (double) 1.0, C               /*A(m, n)*/, descA->mb);
        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            CORE_dgemm(PlasmaNoTrans, PlasmaTrans,
                    Arank, descA->mb, Brank,
                    (double) 1.0, p_elem_work_rr  /*A(m, k)*/, Arank,
                                  Bu              /*A(n, k)*/, descA->mb,
                    (double) 0.0, p_elem_work_mbr /*A(m, n)*/, Arank);

            /* C = C - Au * tmp_mbr */
            CORE_dgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, descA->mb, Arank,
                    (double)-1.0, Au              /*A(m, k)*/, descA->mb,
                                  p_elem_work_mbr /*A(k, n)*/, Arank,
                    (double) 1.0, C               /*A(m, n)*/, descA->mb);
        }

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_dp, A_d );

        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_uv_dp, B_d );
    }
    else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    Brank * 2, NULL) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float);

        /* tmp_rr = trans(Av) * Bv */
        CORE_sgemm(PlasmaTrans, PlasmaNoTrans,
                Arank, Brank, descA->mb,
                (float) 1.0, Av             /*A(k, m)*/, descA->mb,
                             Bv             /*A(k, n)*/, descA->mb,
                (float) 0.0, p_elem_work_rr /*A(m, n)*/, Arank);

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, Brank, Arank,
                    (float) 1.0, Au              /*A(m, k)*/, descA->mb,
                    p_elem_work_rr  /*A(k, n)*/, Arank,
                    (float) 0.0, p_elem_work_mbr /*A(m, n)*/, descA->mb);

            /* C = C - tmp_mbr * trans(Bu) */
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    descA->mb, descA->mb, Brank,
                    (float)-1.0, p_elem_work_mbr /*A(m, k)*/, descA->mb,
                                 Bu              /*A(n, k)*/, descA->mb,
                    (float) 1.0, C               /*A(m, n)*/, descA->mb);
        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    Arank, descA->mb, Brank,
                    (float) 1.0, p_elem_work_rr  /*A(m, k)*/, Arank,
                                 Bu              /*A(n, k)*/, descA->mb,
                    (float) 0.0, p_elem_work_mbr /*A(m, n)*/, Arank);

            /* C = C - Au * tmp_mbr */
            CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, descA->mb, Arank,
                    (float)-1.0, Au              /*A(m, k)*/, descA->mb,
                                 p_elem_work_mbr /*A(k, n)*/, Arank,
                    (float) 1.0, C               /*A(m, n)*/, descA->mb);
        }

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_sp, A_s );

        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_uv_sp, B_s );
    }
#if !HAVE_HP_CPU
    /* Convert A and B in 16-bit and call sgemm */
    else {
        /* Convert datatype, A */
        A_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(A, A_use, descA->mb, Arank * 2, params_tlr->decisions[k*descA->lmt+m]);

        /* Convert datatype, B */
        B_use = parsec_private_memory_pop( p_work_full_sp );
        hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
        hicma_parsec_convert_2h_bit(B, B_use, descA->mb, Brank * 2, params_tlr->decisions[k*descA->lmt+n]);

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float);

        /* tmp_rr = trans(Av) * Bv */
        CORE_sgemm(PlasmaTrans, PlasmaNoTrans,
                Arank, Brank, descA->mb,
                (float) 1.0, Av             /*A(k, m)*/, descA->mb,
                             Bv             /*A(k, n)*/, descA->mb,
                (float) 0.0, p_elem_work_rr /*A(m, n)*/, Arank);

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, Brank, Arank,
                    (float) 1.0, Au              /*A(m, k)*/, descA->mb,
                                 p_elem_work_rr  /*A(k, n)*/, Arank,
                    (float) 0.0, p_elem_work_mbr /*A(m, n)*/, descA->mb);

            /* C = C - tmp_mbr * trans(Bu) */
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    descA->mb, descA->mb, Brank,
                    (float)-1.0, p_elem_work_mbr /*A(m, k)*/, descA->mb,
                                 Bu              /*A(n, k)*/, descA->mb,
                    (float) 1.0, C               /*A(m, n)*/, descA->mb);
        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            CORE_sgemm(PlasmaNoTrans, PlasmaTrans,
                    Arank, descA->mb, Brank,
                    (float) 1.0, p_elem_work_rr  /*A(m, k)*/, Arank,
                                 Bu              /*A(n, k)*/, descA->mb,
                    (float) 0.0, p_elem_work_mbr /*A(m, n)*/, Arank);

            /* C = C - Au * tmp_mbr */
            CORE_sgemm(PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, descA->mb, Arank,
                    (float)-1.0, Au              /*A(m, k)*/, descA->mb,
                                 p_elem_work_mbr /*A(k, n)*/, Arank,
                    (float) 1.0, C               /*A(m, n)*/, descA->mb);
        }

        /* Push back to mempool */
        parsec_private_memory_push( p_work_full_sp, A_use );
        parsec_private_memory_push( p_work_full_sp, B_use );
    }
#else
    else {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_full_sp );
            A_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A_s, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (Arank * 2),
                    NULL) );
            A_use = A_h;
        } else {
            A_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, A, OMNICAST_FP16, A_h, (size_t)(descA->mb) * (Arank * 2),
                    NULL) );
            A_use = A_h;
        }

        /* Convert datatype, B */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_full_sp );
            B_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    Brank * 2, NULL) );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B_s, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (Brank * 2),
                    NULL) );
            B_use = B_h;
        } else {
            B_h = parsec_private_memory_pop( p_work_full_hp );
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert(OMNICAST_FP32, B, OMNICAST_FP16, B_h, (size_t)(descA->mb) * (Brank * 2),
                    NULL) );
            B_use = B_h;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float) / 2;
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float) / 2;

        /* First local GEMM convert C from single to half */
        if( 0 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP32, OMNICAST_FP16, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        /* tmp_rr = trans(Av) * Bv */
        fjcblas_gemm_r16(CblasColMajor, PlasmaTrans, PlasmaNoTrans,
                Arank, Brank, descA->mb,
                (__fp16)1.0, Av             /*A(k, m)*/, descA->mb,
                              Bv             /*A(k, n)*/, descA->mb,
                (__fp16)0.0, p_elem_work_rr /*A(m, n)*/, Arank);

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, Brank, Arank,
                    (__fp16)1.0, Au              /*A(m, k)*/, descA->mb,
                                  p_elem_work_rr  /*A(k, n)*/, Arank,
                    (__fp16)0.0, p_elem_work_mbr /*A(m, n)*/, descA->mb);

            /* C = C - tmp_mbr * trans(Bu) */
            fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaTrans,
                    descA->mb, descA->mb, Brank,
                    (__fp16)-1.0, p_elem_work_mbr /*A(m, k)*/, descA->mb,
                    Bu              /*A(n, k)*/, descA->mb,
                    (__fp16)1.0, C               /*A(m, n)*/, descA->mb);
        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaTrans,
                    Arank, descA->mb, Brank,
                    (__fp16)1.0, p_elem_work_rr  /*A(m, k)*/, Arank,
                                  Bu              /*A(n, k)*/, descA->mb,
                    (__fp16)0.0, p_elem_work_mbr /*A(m, n)*/, Arank);

            /* C = C - Au * tmp_mbr */
            fjcblas_gemm_r16(CblasColMajor, PlasmaNoTrans, PlasmaNoTrans,
                    descA->mb, descA->mb, Arank,
                    (__fp16)-1.0, Au              /*A(m, k)*/, descA->mb,
                                  p_elem_work_mbr /*A(k, n)*/, Arank,
                    (__fp16)1.0, C               /*A(m, n)*/, descA->mb);
        }

        /* After last local GEMM convert C from half to single */
        if( n-1 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_convert_inplace(OMNICAST_FP16, OMNICAST_FP32, C, (size_t)(descA->mb) * (descA->nb),
                    NULL) );
        }

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            parsec_private_memory_push(p_work_full_sp, A_s);
            parsec_private_memory_push(p_work_full_hp, A_h);
        } else {
            parsec_private_memory_push(p_work_full_hp, A_h);
        }

        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            parsec_private_memory_push(p_work_full_sp, B_s);
            parsec_private_memory_push(p_work_full_hp, B_h);
        } else {
            parsec_private_memory_push(p_work_full_hp, B_h);
        }

    }
#endif

    parsec_private_memory_push( p_work_mbr, p_elem_work_mbr );
    parsec_private_memory_push( p_work_rr, p_elem_work_rr );

    /* Operation count */
    unsigned long int cnt = hicma_parsec_op_counts('m', tempmm, tempmm, hicma_parsec_min(Arank, Brank), 0)
        + hicma_parsec_op_counts('m', tempmm, Arank, Brank, 0) * 2;
    params_tlr->op_band[es->th_id] += cnt;
    params_tlr->op_offpath[es->th_id] += cnt;
}

/**
 * @brief CPU GEMM C = C - A * B^T for a low-rank C, a low-rank A and a dense B
 *
 * The update and its recompression (HCORE). C and A, and B when low-rank, are
 * stored as U then V; C is LOW_RANK_DP or LOW_RANK_SP and the operands are
 * converted to its precision. When the rank of C grows, its buffer is
 * reallocated through C_copy (unless --send_full_tile) and the new rank is
 * written to Cr. Shared by the kernels of kinds 1, 5, 8, 9 and 10, which each
 * carried a copy of it. The caller skips the update when a low-rank operand
 * has rank 0.
 *
 * @param[in,out] C_copy data copy of C (its device_private is C)
 * @param[in,out] Cr rank of C; @param[in] Ar, Br ranks of A and B (Br unused for a dense B)
 * @return the size of C in bytes, for the caller's send size
 */
int hicma_parsec_core_gemm_lrC_lrA_denseB_cpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_data_copy_t *C_copy,
        void *C, void *A, void *B,
        void *Cr, void *Ar, void *Br,
        int m, int n, int k,
        int Arank, int Brank )
{
    int size = 0;
    void *A_use = A, *B_use = B, *A_d, *A_s, *B_d, *B_s;
    (void)Br; (void)Brank;

    if(DEBUG_INFO) printf("GEMM (%d, %d, %d) : %d %d %d : C_LOW_RANK, A_LOW_RANK, B_DENSE\n",
        m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    int tempmmv = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldamu = BLKLDD( descA, m );
    int ldamv = BLKLDD( descA, m );

    int Crank_old = ((int*)Cr)[0];
    void *Au, *Av, *Cu, *Cv;

    void *p_elem_work = NULL;
    p_elem_work = parsec_private_memory_pop( p_work );
    int new_Crank = ((int*)Cr)[0];

    if( LOW_RANK_DP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( DENSE_SP == params_tlr->decisions[k*descA->lmt+n] || DENSE_HP == params_tlr->decisions[k*descA->lmt+n] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+n] ) {
            B_d = parsec_private_memory_pop( p_work_full_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);

        Cu = (void *)C;
        Cv = (void *)C + descA->mb * Crank_old * sizeof(double);

        /** Calls two-step hcore_gemm.
          First step reveals ACTUAL_RANK.
          Second step constructs new CU and CV.
          Provided CU and CV buffers must have at least ACTUAL_RANK number of columns.
         */
        double* work_new;
        double* _CU;
        double* _CV;
        int CU_ncols;
        int new_UVrk;
        double* newU;
        int ld_newU;
        double* qrtauA;
        int CV_ncols;
        double* newV;
        int ld_newV;
        double* qrtauB;
        int use_CUV_clone;
        double* CUclone;
        int ld_CUclone;
        double *_CU_save;
        double* CVclone;
        int ld_CVclone;
        double* _CV_save;
        flop_counter flops;
        HCORE_dgemm_qr_svd_b_dense( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (double)-1.0,
                Au, Av, Ar, ldamu,
                B_use, ldamv,
                (double)1.0,
                Cu, Cv, &new_Crank, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, p_elem_work,
                &flops,
                /** parameters that will be passed to HCORE_dgemm_ormqr */
                &work_new,
                &_CU,
                &_CV,
                &CU_ncols,
                &new_UVrk,
                &newU,
                &ld_newU,
                &qrtauA,
                &CV_ncols,
                &newV,
                &ld_newV,
                &qrtauB,
                &use_CUV_clone,
                &CUclone,
                &ld_CUclone,
                &_CU_save,
                &CVclone,
                &ld_CVclone,
                &_CV_save
                    );

        /* If new_UVrk > Crank_old, re-allocate */
        if( new_UVrk > Crank_old && !params_tlr->send_full_tile ) {
            if( DEBUG_INFO ) printf("Reallocate %d %d %d : C_LOW_RANK_DP, A_LOW_RANK, B_DENSE\n", m, n, k);
            if( NULL != C_copy->device_private )
                free( C_copy->device_private ); 
            C_copy->device_private = calloc( descA->mb * new_UVrk * 2, sizeof(double) );
            C_copy->original->span = descA->mb * new_UVrk * 2 * sizeof(double);
        }

        /* Address for Cu and Cv to be copied to */
        _CU_save = C_copy->device_private;
        _CV_save = C_copy->device_private + descA->mb * new_UVrk * sizeof(double);

        HCORE_dgemm_ormqr( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (double)-1.0,
                Au, Av, Ar, ldamu,
                (double)1.0,
                Cu, Cv, &new_Crank, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, work_new,
                &flops,
                /** parameters coming from HCORE_dgemm_qr_svd */
                _CU,
                _CV,
                CU_ncols,
                new_UVrk,
                newU,
                ld_newU,
                qrtauA,
                CV_ncols,
                newV,
                ld_newV,
                qrtauB,
                use_CUV_clone,
                CUclone,
                ld_CUclone,
                _CU_save,
                CVclone,
                ld_CVclone,
                _CV_save
                    );

        /* Update send size, how many bytes */
        size = descA->mb * ((int *)Cr)[0] * 2 * sizeof(double);

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_dp, A_d );

        if( DENSE_SP == params_tlr->decisions[k*descA->lmt+n] || DENSE_HP == params_tlr->decisions[k*descA->lmt+n] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_dp, B_d );
    }
    else
    {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_full_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    descA->nb, NULL) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);

        Cu = (void *)C;
        Cv = (void *)C + descA->mb * Crank_old * sizeof(float);

        /** Calls two-step hcore_gemm.
          First step reveals ACTUAL_RANK.
          Second step constructs new CU and CV.
          Provided CU and CV buffers must have at least ACTUAL_RANK number of columns.
         */

        float* work_new;
        float* _CU;
        float* _CV;
        int CU_ncols;
        int new_UVrk;
        float* newU;
        int ld_newU;
        float* qrtauA;
        int CV_ncols;
        float* newV;
        int ld_newV;
        float* qrtauB;
        int use_CUV_clone;
        float* CUclone;
        int ld_CUclone;
        float* _CU_save;
        float* CVclone;
        int ld_CVclone;
        float* _CV_save;
        flop_counter flops;
        HCORE_sgemm_qr_svd_b_dense( PlasmaNoTrans, PlasmaTrans,
                tempmmv,
                tempmmv,
                (float)-1.0, 
                Au, Av, Ar, ldamu,
                B_use, ldamv,
                (float)1.0,
                Cu, Cv, &new_Crank, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, p_elem_work,
                &flops,
                /** parameters that will be passed to HCORE_dgemm_ormqr */
                &work_new,
                &_CU,
                &_CV,
                &CU_ncols,
                &new_UVrk,
                &newU,
                &ld_newU,
                &qrtauA,
                &CV_ncols,
                &newV,
                &ld_newV,
                &qrtauB,
                &use_CUV_clone,
                &CUclone,
                &ld_CUclone,
                &_CU_save,
                &CVclone,
                &ld_CVclone,
                &_CV_save
                    );

        /* If new_UVrk > Crank_old, re-allocate */
        if( new_UVrk > Crank_old && !params_tlr->send_full_tile ) {
            if( DEBUG_INFO ) printf("Reallocate %d %d %d : C_LOW_RANK_SP, A_LOW_RANK, B_DENSE\n", m, n, k);
            if( NULL != C_copy->device_private )
                free( C_copy->device_private ); 
            C_copy->device_private = calloc( descA->mb * new_UVrk * 2, sizeof(float) );
            C_copy->original->span = descA->mb * new_UVrk * 2 * sizeof(float);
        }

        /* Address for Cu and Cv to be copied to */
        _CU_save = C_copy->device_private;
        _CV_save = C_copy->device_private + descA->mb * new_UVrk * sizeof(float);

        HCORE_sgemm_ormqr( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (float)-1.0,
                Au, Av, Ar, ldamu,
                (float)1.0,
                Cu, Cv, &new_Crank, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, work_new,
                &flops,
                /** parameters coming from HCORE_dgemm_qr_svd */
                _CU,
                _CV,
                CU_ncols,
                new_UVrk,
                newU,
                ld_newU,
                qrtauA,
                CV_ncols,
                newV,
                ld_newV,
                qrtauB,
                use_CUV_clone,
                CUclone,
                ld_CUclone,
                _CU_save,
                CVclone,
                ld_CVclone,
                _CV_save
                    );

        /* Update send size, how many bytes */
        size = descA->mb * ((int *)Cr)[0] * 2 * sizeof(float);

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_sp, A_s );

        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_full_sp, B_s );
    }

    ((int*)Cr)[0] = new_Crank;
    parsec_private_memory_push( p_work, p_elem_work );

    /* Operation count */
    int Crank_old__Arank = Crank_old + Arank;
    unsigned long int cnt = 0;

    /// QR([CU AU])
    unsigned long int qraflop = hicma_parsec_op_counts('q', tempmmv, Crank_old__Arank, 0, 0);///ASSUMPTION:tempmmv is not totally correct if nrowsC<ncolsC
    unsigned long int qrbflop = hicma_parsec_op_counts('q', tempmmv, Crank_old__Arank, 0, 0);
    /// Au * B
    qrbflop += hicma_parsec_op_counts('m', Arank, tempmmv, tempmmv, 0);
    unsigned long int svdflop = hicma_parsec_op_counts('r', Crank_old__Arank, Crank_old__Arank, 2, 0);// trmm is used
    svdflop += hicma_parsec_op_counts('s', Crank_old__Arank, 0, 0, 0);
    svdflop += Crank_old__Arank * new_Crank;
    unsigned long int newuflop = hicma_parsec_op_counts('o', tempmmv, new_Crank, Crank_old__Arank, 1);
    unsigned long int newvflop = hicma_parsec_op_counts('o', new_Crank, tempmmv, Crank_old__Arank, 2);

    cnt = qraflop + qrbflop + svdflop + newuflop + newvflop;
    params_tlr->op_offband[es->th_id] += cnt;
    params_tlr->op_offpath[es->th_id] += cnt;

    return size;
}

/**
 * @brief CPU GEMM C = C - A * B^T for a low-rank C, a low-rank A and a low-rank B
 *
 * The update and its recompression (HCORE). C and A, and B when low-rank, are
 * stored as U then V; C is LOW_RANK_DP or LOW_RANK_SP and the operands are
 * converted to its precision. When the rank of C grows, its buffer is
 * reallocated through C_copy (unless --send_full_tile) and the new rank is
 * written to Cr. Shared by the kernels of kinds 1, 5, 8, 9 and 10, which each
 * carried a copy of it. The caller skips the update when a low-rank operand
 * has rank 0.
 *
 * @param[in,out] C_copy data copy of C (its device_private is C)
 * @param[in,out] Cr rank of C; @param[in] Ar, Br ranks of A and B (Br unused for a dense B)
 * @return the size of C in bytes, for the caller's send size
 */
int hicma_parsec_core_gemm_lrC_lrA_lrB_cpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_execution_stream_t *es,
        parsec_memory_pool_t *p_work,
        parsec_memory_pool_t *p_work_full_dp,
        parsec_memory_pool_t *p_work_full_sp,
        parsec_memory_pool_t *p_work_uv_dp,
        parsec_memory_pool_t *p_work_uv_sp,
        parsec_data_copy_t *C_copy,
        void *C, void *A, void *B,
        void *Cr, void *Ar, void *Br,
        int m, int n, int k,
        int Arank, int Brank )
{
    int size = 0;
    void *A_use = A, *B_use = B, *A_d, *A_s, *B_d, *B_s;

    if(DEBUG_INFO) printf("GEMM (%d, %d, %d) : %d %d %d : C_LOW_RANK, A_LOW_RANK, B_LOW_RANK\n",
        m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    int tempmmv = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldamu = BLKLDD( descA, m );
    int ldamv = BLKLDD( descA, m );

    int Crank_old = ((int*)Cr)[0];
    void *Au, *Av, *Bu, *Bv, *Cu, *Cv;

    void *p_elem_work = NULL;
    p_elem_work = parsec_private_memory_pop( p_work );

    if( LOW_RANK_DP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_d = parsec_private_memory_pop( p_work_uv_dp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, descA->mb,
                    Brank * 2, NULL) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(double);
        Cu = (void *)C;
        Cv = (void *)C + descA->mb * Crank_old * sizeof(double);

        /** Calls two-step hcore_gemm.
          First step reveals ACTUAL_RANK.
          Second step constructs new CU and CV.
          Provided CU and CV buffers must have at least ACTUAL_RANK number of columns.
         */
        double* work_new;
        double* _CU;
        double* _CV;
        int CU_ncols;
        int new_UVrk;
        double* newU;
        int ld_newU;
        double* qrtauA;
        int CV_ncols;
        double* newV;
        int ld_newV;
        double* qrtauB;
        int use_CUV_clone;
        double* CUclone;
        int ld_CUclone;
        double *_CU_save;
        double* CVclone;
        int ld_CVclone;
        double* _CV_save;
        flop_counter flops;
        HCORE_dgemm_qr_svd( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (double)-1.0,
                Au, Av, Ar, ldamu,
                Bu, Bv, Br, ldamv,
                (double)1.0,
                Cu, Cv, Cr, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, p_elem_work,
                &flops,
                /** parameters that will be passed to HCORE_dgemm_ormqr */
                &work_new,
                &_CU,
                &_CV,
                &CU_ncols,
                &new_UVrk,
                &newU,
                &ld_newU,
                &qrtauA,
                &CV_ncols,
                &newV,
                &ld_newV,
                &qrtauB,
                &use_CUV_clone,
                &CUclone,
                &ld_CUclone,
                &_CU_save,
                &CVclone,
                &ld_CVclone,
                &_CV_save
                    );

        /* If new_UVrk > Crank_old, re-allocate */
        if( new_UVrk > Crank_old && !params_tlr->send_full_tile ) {
            if( DEBUG_INFO ) printf("\nReallocate %d %d %d : C_LOW_RANK_DP, A_LOW_RANK, B_LOW_RANK\n\n", m, n, k);
            if( NULL != C_copy->device_private )
                free( C_copy->device_private ); 
            C_copy->device_private = calloc( descA->mb * new_UVrk * 2, sizeof(double) );
            C_copy->original->span = descA->mb * new_UVrk * 2 * sizeof(double);
        }

        /* Address for Cu and Cv to be copied to */
        _CU_save = C_copy->device_private;
        _CV_save = C_copy->device_private + descA->mb * new_UVrk * sizeof(double);

        HCORE_dgemm_ormqr( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (double)-1.0,
                Au, Av, Ar, ldamu,
                (double)1.0,
                Cu, Cv, Cr, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, work_new,
                &flops,
                /** parameters coming from HCORE_dgemm_qr_svd */
                _CU,
                _CV,
                CU_ncols,
                new_UVrk,
                newU,
                ld_newU,
                qrtauA,
                CV_ncols,
                newV,
                ld_newV,
                qrtauB,
                use_CUV_clone,
                CUclone,
                ld_CUclone,
                _CU_save,
                CVclone,
                ld_CVclone,
                _CV_save
                    );

        Cu = _CU_save;
        Cv = _CV_save;

        /* Update send size, how many bytes */
        size = descA->mb * ((int *)Cr)[0] * 2 * sizeof(double);

        /* Push back to mempool */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_dp, A_d );

        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_uv_dp, B_d );
    }
    else
    {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            A_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb, descA->mb,
                    Arank * 2, NULL) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            B_s = parsec_private_memory_pop( p_work_uv_sp );
            hicma_parsec_count_datatype_conversion(params_tlr, es->th_id);
            HICMA_OMNICAST( omnicast_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb, descA->mb,
                    Brank * 2, NULL) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float);
        Cu = (void *)C;
        Cv = (void *)C + descA->mb * Crank_old * sizeof(float);

        /** Calls two-step hcore_gemm.
          First step reveals ACTUAL_RANK.
          Second step constructs new CU and CV.
          Provided CU and CV buffers must have at least ACTUAL_RANK number of columns.
         */
        float* work_new;
        float* _CU;
        float* _CV;
        int CU_ncols;
        int new_UVrk;
        float* newU;
        int ld_newU;
        float* qrtauA;
        int CV_ncols;
        float* newV;
        int ld_newV;
        float* qrtauB;
        int use_CUV_clone;
        float* CUclone;
        int ld_CUclone;
        float* _CU_save;
        float* CVclone;
        int ld_CVclone;
        float* _CV_save;
        flop_counter flops;
        HCORE_sgemm_qr_svd( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (float)-1.0,
                Au, Av, Ar, ldamu,
                Bu, Bv, Br, ldamv,
                (float)1.0,
                Cu, Cv, Cr, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, p_elem_work,
                &flops,
                /** parameters that will be passed to HCORE_dgemm_ormqr */
                &work_new,
                &_CU,
                &_CV,
                &CU_ncols,
                &new_UVrk,
                &newU,
                &ld_newU,
                &qrtauA,
                &CV_ncols,
                &newV,
                &ld_newV,
                &qrtauB,
                &use_CUV_clone,
                &CUclone,
                &ld_CUclone,
                &_CU_save,
                &CVclone,
                &ld_CVclone,
                &_CV_save
                    );

        /* If new_UVrk > Crank_old, re-allocate */
        if( new_UVrk > Crank_old && !params_tlr->send_full_tile ) {
            if( DEBUG_INFO ) printf("\nReallocate %d %d %d : C_LOW_RANK_SP, A_LOW_RANK, B_LOW_RANK\n\n", m, n, k);
            if( NULL != C_copy->device_private )
                free( C_copy->device_private ); 
            C_copy->device_private = calloc( descA->mb * new_UVrk * 2, sizeof(float) );
            C_copy->original->span = descA->mb * new_UVrk * 2 * sizeof(float);
        }

        /* Address for Cu and Cv to be copied to */
        _CU_save = C_copy->device_private;
        _CV_save = C_copy->device_private + descA->mb * new_UVrk * sizeof(float);

        HCORE_sgemm_ormqr( PlasmaNoTrans, PlasmaTrans,
                tempmmv, // ASSUMPTION: For a tile, if nrows<ncols, storage is ncols for both U and V
                tempmmv,
                (float)-1.0,
                Au, Av, Ar, ldamu,
                (float)1.0,
                Cu, Cv, Cr, ldamu,
                params_tlr->fixedrk, params_tlr->maxrank, params_tlr->compmaxrank, params_tlr->fixedacc, work_new,
                &flops,
                /** parameters coming from HCORE_dgemm_qr_svd */
                _CU,
                _CV,
                CU_ncols,
                new_UVrk,
                newU,
                ld_newU,
                qrtauA,
                CV_ncols,
                newV,
                ld_newV,
                qrtauB,
                use_CUV_clone,
                CUclone,
                ld_CUclone,
                _CU_save,
                CVclone,
                ld_CVclone,
                _CV_save
                    );

        Cu = _CU_save;
        Cv = _CV_save;

        /* Update send size, how many bytes */
        size = descA->mb * ((int *)Cr)[0] * 2 * sizeof(float);

        /* Push back to mempool */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] )
            parsec_private_memory_push( p_work_uv_sp, A_s );

        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] )
            parsec_private_memory_push( p_work_uv_sp, B_s );
    }

    /* Update new rank */
    parsec_private_memory_push( p_work, p_elem_work );
    int Crank_new = ((int*)Cr)[0];
    if(DEBUG_INFO) printf("Cr value in DGEMM (%d, %d, %d): %d\n", m, n, k, ((int *)Cr)[0]);

    /* Operation count */
    int Crank_old__Arank = Crank_old + Arank;
    unsigned long int cnt = 0;
    /// QR([CU AU])
    unsigned long int qraflop = hicma_parsec_op_counts('q', tempmmv, Crank_old__Arank, 0, 0);///ASSUMPTION:tempmmv is not totally correct if nrowsC<ncolsC
    /// AV*BV^T
    unsigned long int qrbflop = hicma_parsec_op_counts('m', Arank, Brank, tempmmv, 0);
    /// (AV*BV^T) * BU^T
    qrbflop += hicma_parsec_op_counts('m', Arank, tempmmv, Brank, 0);
    qrbflop += hicma_parsec_op_counts('q', tempmmv, Crank_old__Arank, 0, 0);  
    unsigned long int svdflop = hicma_parsec_op_counts('r', Crank_old__Arank, Crank_old__Arank, 2, 0);// trmm is used
    svdflop += hicma_parsec_op_counts('s', Crank_old__Arank, 0, 0, 0);
    svdflop += Crank_old__Arank * Crank_new; 
    unsigned long int newuflop = hicma_parsec_op_counts('o', tempmmv, Crank_new, Crank_old__Arank, 1);  
    unsigned long int newvflop = hicma_parsec_op_counts('o', Crank_new, tempmmv, Crank_old__Arank, 2); 

    cnt = qraflop + qrbflop + svdflop + newuflop + newvflop;

    params_tlr->op_offband[es->th_id] += cnt;
    params_tlr->op_offpath[es->th_id] += cnt;

    return size;
}



// TODO Rewrite low-rank kernels
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)

/**
 * @brief GPU wrapper for double precision GEMM using cuBLAS
 * 
 * This function provides a wrapper around cuBLAS double precision GEMM operations
 * for GPU-accelerated matrix multiplication. It uses cuBLAS's GemmEx function
 * with optimized compute types for double precision arithmetic.
 * 
 * @param[in] handle cuBLAS handle for GPU operations
 * @param[in] transa Operation type for matrix A (transpose, conjugate, etc.)
 * @param[in] transb Operation type for matrix B (transpose, conjugate, etc.)
 * @param[in] m Number of rows of matrix A and C
 * @param[in] n Number of columns of matrix B and C
 * @param[in] k Number of columns of matrix A and rows of matrix B
 * @param[in] alpha Scalar multiplier for matrix A
 * @param[in] A Pointer to matrix A data on GPU
 * @param[in] lda Leading dimension of matrix A
 * @param[in] B Pointer to matrix B data on GPU
 * @param[in] ldb Leading dimension of matrix B
 * @param[in] beta Scalar multiplier for matrix C
 * @param[in,out] C Pointer to matrix C data on GPU (result matrix)
 * @param[in] ldc Leading dimension of matrix C
 * 
 * @return cuBLAS status code indicating success or failure
 */
cublasStatus_t hicma_parsec_dgemm_gpu(cublasHandle_t handle,
                           cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const double          *alpha,
                           const double          *A, int lda,
                           const double          *B, int ldb,
                           const double          *beta,
                           double          *C, int ldc) {

    return cublasGemmEx(handle, transa, transb,
            m, n, k,
            alpha, A, CUDA_R_64F, lda,
                   B, CUDA_R_64F, ldb,
            beta,  C, CUDA_R_64F, ldc,
            CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

/**
 * @brief GPU wrapper for single precision GEMM using cuBLAS
 * 
 * This function provides a wrapper around cuBLAS single precision GEMM operations
 * for GPU-accelerated matrix multiplication. It supports both standard single precision
 * and Tensor Float-32 (TF32) compute types for improved performance on modern GPUs.
 * 
 * @param[in] handle cuBLAS handle for GPU operations
 * @param[in] transa Operation type for matrix A (transpose, conjugate, etc.)
 * @param[in] transb Operation type for matrix B (transpose, conjugate, etc.)
 * @param[in] m Number of rows of matrix A and C
 * @param[in] n Number of columns of matrix B and C
 * @param[in] k Number of columns of matrix A and rows of matrix B
 * @param[in] alpha Scalar multiplier for matrix A
 * @param[in] A Pointer to matrix A data on GPU
 * @param[in] lda Leading dimension of matrix A
 * @param[in] B Pointer to matrix B data on GPU
 * @param[in] ldb Leading dimension of matrix B
 * @param[in] beta Scalar multiplier for matrix C
 * @param[in,out] C Pointer to matrix C data on GPU (result matrix)
 * @param[in] ldc Leading dimension of matrix C
 * @param[in] sp --gemm_sp: FP32, TF32 on the tensor cores, or FP32 emulated by 3 x BF16 on them
 * 
 * @return cuBLAS status code indicating success or failure
 */
cublasStatus_t hicma_parsec_sgemm_gpu(cublasHandle_t handle,
                           cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const float           *alpha,
                           const float           *A, int lda,
                           const float           *B, int ldb,
                           const float           *beta,
                           float           *C, int ldc,
                           hicma_gemm_sp_t sp) {

    return cublasGemmEx(handle, transa, transb,
            m, n, k,
            alpha, A, CUDA_R_32F, lda,
                   B, CUDA_R_32F, ldb,
            beta,  C, CUDA_R_32F, ldc,
            hicma_gemm_sp_compute_type(sp),
            CUBLAS_GEMM_DEFAULT);
}

/**
 * @brief GPU implementation of POTRF (Cholesky factorization) for a single tile
 * 
 * This function performs Cholesky factorization on a single tile using GPU acceleration.
 * It handles both double and single precision arithmetic and uses cuSOLVER for the
 * actual factorization computation. The function manages GPU memory, workspace,
 * and error handling for the factorization process.
 * 
 * @param[in] descA Matrix descriptor for the input matrix
 * @param[in,out] params_tlr HICMA parameters containing operation settings and timing
 * @param[in] ws_gpu GPU workspace for POTRF operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in] T Workspace matrix for factorization
 * @param[in] k Diagonal index of the current tile
 */
void hicma_parsec_core_potrf_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *T, int k ) {

    if( DEBUG_INFO ) printf("GPU_potrf %d\n", k);
    int tempkn = k == descA->nt-1 ? descA->n - k*descA->nb : descA->nb;
    int ldak = BLKLDD( descA, k );

    /* POTRF stores diagonal tiles in the precision used by the kernel. */
    params_tlr->decisions_storage_final[k*descA->lmt+k] =
        (DENSE_SP == params_tlr->decisions[k*descA->lmt+k]) ? DENSE_SP : DENSE_DP;

    /* Print the progress */
    hicma_parsec_print_process( descA->mt, k, params_tlr->start_time_potrf );

    /* Lookup workspace */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);
    int buffer_size = stream_found->gpu_buffer_size;
    cusolverDnHandle_t handle = stream_found->handle_cusolver;
    int *dev_info;

    /* Set stream */
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    HICMA_CUBLAS( cusolverDnSetStream( handle, cuda_stream->cuda_stream ) );  /* hipblasSetStream */
#else
    HICMA_CUSOLVER( cusolverDnSetStream( handle, cuda_stream->cuda_stream ) );
#endif

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#endif

    /* GPU kernel */
    if( DENSE_SP == params_tlr->decisions[k*descA->lmt+k] ) { 
        dev_info = (int *)(stream_found->gpu_buffer + buffer_size * sizeof(float));
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        float *gpu_buffer = (float *)stream_found->gpu_buffer;
        assert(NULL != gpu_buffer);
        HICMA_CUSOLVER( cusolverDnSpotrf(handle, CUBLAS_FILL_MODE_LOWER, tempkn, T, ldak, gpu_buffer, buffer_size, dev_info) );
#endif

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        /* not rocsolver_spotrf: see hicma_potrf_lower_hip_d in hicma_parsec_hip.cu */
        HICMA_CUBLAS( hicma_potrf_lower_hip_s(handle, tempkn, T, ldak, dev_info) );
#endif


    } else {
        dev_info = (int *)(stream_found->gpu_buffer + buffer_size * sizeof(double));
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        double *gpu_buffer = (double *)stream_found->gpu_buffer;
        assert(NULL != gpu_buffer);
        HICMA_CUSOLVER( cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, tempkn, T, ldak, gpu_buffer, buffer_size, dev_info) );
#endif

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        /* not rocsolver_dpotrf, whose diagonal-block kernel has a race that gives
         * a wrong factor now and then (hicma_parsec_hip.cu) */
        HICMA_CUBLAS( hicma_potrf_lower_hip_d(handle, tempkn, T, ldak, dev_info) );
#endif

    }

    /* Update info */
    cudaMemcpyAsync(&params_tlr->info_gpu[k], dev_info, sizeof(int), cudaMemcpyDeviceToHost, cuda_stream->cuda_stream);

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif
}


/**
 * @brief GPU implementation of TRSM (Triangular Solve) for a single tile
 * 
 * This function performs triangular solve operations on a single tile using GPU acceleration.
 * It solves the equation T * X = C where T is a triangular matrix and C is the right-hand side.
 * The function handles both double and single precision arithmetic and uses cuBLAS for
 * the actual computation.
 * 
 * @param[in] descA Matrix descriptor for the input matrix
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] ws_gpu GPU workspace for TRSM operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in] T Triangular matrix (lower triangular from Cholesky factorization)
 * @param[in,out] C Right-hand side matrix (input) and solution matrix (output)
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 */
void hicma_parsec_core_trsm_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_stream_workspace_t *stream_found,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *T, void *C, int m, int k ) {

    if( hicma_parsec_potrf_failed(params_tlr, k) )
        return;
    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    if(DEBUG_INFO) printf("GPU_trsm %d %d\n", m, k);

    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldak = BLKLDD( descA, k );
    int ldam = BLKLDD( descA, m );
    params_tlr->decisions_storage_final[k*descA->lmt+m] =
        (DENSE_DP == params_tlr->decisions[k*descA->lmt+m]) ? DENSE_DP : DENSE_SP;
    const double alpha_double = (double)1.0;
    const float alpha_float = (float)1.0;

    /* Get handle_cublas */
    cublasHandle_t handle = stream_found->handle_cublas;

    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#endif

    if( DENSE_DP == params_tlr->decisions[k*descA->lmt+m] ) {
        HICMA_CUBLAS( cublasDtrsm( handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                tempmm, descA->mb,
                &alpha_double, (double *)T /*A(k, k)*/, ldak,
                               (double *)C /*A(m, k)*/, ldam) );
    } else {
        /* Get the temporary buffer on GPU */
        float *T_s = (float *)T;
        if( DENSE_DP == params_tlr->decisions_send[k*params_tlr->NT+k] ) {
            T_s = (float *)stream_found->gpu_buffer_A;
            assert(NULL != T_s);

            /* Convert datatype */
			hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
			HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, T, descA->mb, OMNICAST_FP32, T_s, descA->mb, descA->mb, descA->nb,
			        HICMA_OMNICAST_SR(params_tlr->enable_stochastic_rounding, hicma_parsec_sr_seed(k, k)), cuda_stream->cuda_stream) );
		}

		HICMA_CUBLAS( cublasStrsm( handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
				CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
				tempmm, descA->mb,
				&alpha_float, (float *)T_s /*A(k, k)*/, ldak,
				(float *)C   /*A(m, k)*/, ldam) );
    }

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif

}


/**
 * @brief GPU implementation of SYRK (Symmetric Rank-K update) for a single tile
 * 
 * This function performs symmetric rank-k update operations on a single tile using GPU acceleration.
 * It computes C = C - A * A^T where A is a matrix and C is symmetric. The function handles
 * both double and single precision arithmetic and uses cuBLAS for the actual computation.
 * This is a key operation in the Cholesky factorization process.
 * 
 * @param[in] descA Matrix descriptor for the input matrix
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] ws_gpu GPU workspace for SYRK operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in] T Triangular matrix from Cholesky factorization
 * @param[in,out] C Symmetric matrix to be updated
 * @param[in] m Row index of the current tile
 * @param[in] k Column index of the current tile
 */
void hicma_parsec_core_syrk_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *T, void *A, int m, int k, int Arank ) {

    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    int tempmm = m == descA->mt-1 ? descA->m - m*descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    if( DEBUG_INFO ) printf("GPU_syrk:  %d %d\n", m, k);

    /* A low-rank A of rank 0 (a zero tile) adds nothing; the CPU body skips
     * it too, and a GEMM with m = n = 0 has an invalid ldc for cuBLAS */
    if( !IS_DENSE(m, k) && 0 == Arank ) {
        return;
    }

    /* Get handle_cublas */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);
    cublasHandle_t handle = stream_found->handle_cublas;

    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#endif

    /* A is dense */
    if( IS_DENSE(m, k) ) {
        if( DENSE_DP == params_tlr->decisions[m*descA->lmt+m] ) {
            double alpha = (double)-1.0;
            double beta = (double)1.0;
            double *A_d = A;
            if( DENSE_SP == params_tlr->decisions[k*descA->lmt+m] || DENSE_HP == params_tlr->decisions[k*descA->lmt+m] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+m] ) {
                /* Get the temporary buffer on GPU */
                A_d = (double *)stream_found->gpu_buffer_A;
                assert(NULL != A_d);

                /* Convert datatype */
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                        descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            }

            HICMA_CUBLAS( cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                    tempmm, descA->mb,
                    &alpha, A_d /*A(m, k)*/, ldam,
                    &beta,  T /*A(m, m)*/, ldam) );
        } else {
            const float alpha = (float)-1.0;
            const float beta = (float)1.0;

            HICMA_CUBLAS( cublasSsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                    tempmm, descA->mb,
                    &alpha, A  /*A(m, k)*/, ldam,
                    &beta,  T  /*A(m, m)*/, ldam) );
        }
    }
    /* A is low-rank */
    else {
        /* Au, Av */
        void *Au, *Av, *A_d;
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            Au = (void *)A;
            Av = (void *)A + descA->mb * Arank * sizeof(double);
        } else {
            /* Get the temporary buffer on GPU */
            A_d = (double *)stream_found->gpu_buffer_A;
            assert(NULL != A_d);

            /* Convert datatype */
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );

            Au = (void *)A_d;
            Av = (void *)A_d + descA->mb * Arank * sizeof(double);
        }

        /* Get the temporary buffer */
        double *buffer_mbr = (double *)stream_found->gpu_buffer_mbr;
        assert(NULL != buffer_mbr);

        double *buffer_rr = (double *)stream_found->gpu_buffer_rr;
        assert(NULL != buffer_rr);

        double alpha = (double)1.0;
        double beta = (double)0.0;

        /* tmp_rr = trans(Av) * Av */
        HICMA_CUBLAS( hicma_parsec_dgemm_gpu(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                Arank, Arank, descA->mb,
                &alpha, Av          /*A(k, m)*/, descA->mb,
                        Av          /*A(k, n)*/, descA->mb,
                &beta,  buffer_rr   /*A(m, n)*/, Arank) );

        alpha = (double)1.0;
        beta = (double)0.0;

        /* tmp_mbr = tmp_rr * trans(Au) */
        HICMA_CUBLAS( hicma_parsec_dgemm_gpu(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                Arank, descA->mb, Arank,
                &alpha, buffer_rr    /*A(m, k)*/, Arank,
                        Au           /*A(n, k)*/, descA->mb,
                &beta,  buffer_mbr   /*A(m, n)*/, Arank) );

        alpha = (double)-1.0;
        beta = (double)1.0;

        /* T = T - Au * tmp_mbr */
        HICMA_CUBLAS( hicma_parsec_dgemm_gpu(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                descA->mb, descA->mb, Arank,
                &alpha, Au              /*A(m, k)*/, descA->mb,
                        buffer_mbr   /*A(k, n)*/, Arank,
                &beta,  T               /*A(m, n)*/, descA->mb) );

    }

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif

}


void hicma_parsec_core_syrk_runtime_decision_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *T, void *A, int m, int k, int Arank, void *A_norm )
{

    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    if(!params_tlr->adaptive_decision_runtime) {
        fprintf(stderr, "in SYRK, it needs to enable adaptive_decision_runtime\n");
        return;
    }

    int tempmm = m == descA->mt-1 ? descA->m - m*descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    if( DEBUG_INFO ) printf("GPU_syrk:  %d %d\n", m, k);

    /* Get handle_cublas */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);
    cublasHandle_t handle = stream_found->handle_cublas;

    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#endif

    hicma_tile_meta_t A_meta = { 0.0, (double)DENSE_DP };
    hicma_gpu_read_norm_meta(stream_found, A_norm, &A_meta, NULL, NULL);
    uint16_t Aprecision = hicma_tile_meta_precision(&A_meta);

    if( IS_DENSE(m, k) ) {
        if( DENSE_DP == params_tlr->decisions[m*descA->lmt+m] ) {
            double alpha = (double)-1.0;
            double beta = (double)1.0;
            double *A_d = A;
            if( DENSE_DP != Aprecision ) { 
                /* Get the temporary buffer on GPU */
                A_d = (double *)stream_found->gpu_buffer_A;
                assert(NULL != A_d);

                /* Convert datatype */
                hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
                HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                        descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            }

            HICMA_CUBLAS( cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                    tempmm, descA->mb,
                    &alpha, A_d /*A(m, k)*/, ldam,
                    &beta,  T /*A(m, m)*/, ldam) );
        } else {
            fprintf(stderr, "Should not reach here: SYRK SP %d\n", m);
            const float alpha = (float)-1.0;
            const float beta = (float)1.0;

            HICMA_CUBLAS( cublasSsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                    tempmm, descA->mb,
                    &alpha, A  /*A(m, k)*/, ldam,
                    &beta,  T  /*A(m, m)*/, ldam) );
        }
    } else {
            fprintf(stderr, "Should not reach here: SYRK LOW_RANK %d\n", m);
    }

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif
}


/**
 * @brief GPU implementation of GEMM (General Matrix Multiply) for dense matrices
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * all matrices (C, A, B) are dense, using GPU acceleration. It handles different
 * data types (double, single precision, half precision) and uses cuBLAS for
 * the actual computation. The function is part of the HICMA Cholesky factorization kernel.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] ws_gpu GPU workspace for GEMM operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in,out] C Matrix C (result matrix, dense)
 * @param[in] A Matrix A (first operand, dense)
 * @param[in] B Matrix B (second operand, dense)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (unused for dense matrices)
 * @param[in] Brank Rank of matrix B (unused for dense matrices)
 */
void hicma_parsec_core_gemm_denseC_denseA_denseB_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *C, void *A, void *B, int m, int n, int k,
        int Crank, int Arank, int Brank )
{
    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *A_h, *A_fp8, *B_d, *B_s, *B_h, *B_fp8, *C_s, *C_h, *buffer_mbr, *buffer_rr;
    cublasStatus_t status;

    /* Find workspace */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);

    /* Get handle_cublas */
    //cublasHandle_t handle = stream_found->handle_cublas_tensor;
    cublasHandle_t handle = stream_found->handle_cublas;
    if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ) {
        handle = stream_found->handle_cublas_tensor;
    }

    //if( DENSE_FP8 != params_tlr->decisions[n*descA->lmt+m] ) {
        HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );
    //}

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#define HICMA_GPU_TIME_RETURN do {                                      \
        if(gpu_time_active) {                                           \
            hicma_kernel_time_gpu_event_abort(gpu_time_start, gpu_time_stop); \
        }                                                               \
        HICMA_GPU_GEMM_FATAL();                                         \
    } while(0)
#else
#define HICMA_GPU_TIME_RETURN do { HICMA_GPU_GEMM_FATAL(); } while(0)
#endif

    /* Get the temporary buffer on GPU */
    A_d = (double *)stream_found->gpu_buffer_A;
    A_s = (float *)stream_found->gpu_buffer_A;
    A_h = (void *)stream_found->gpu_buffer_A;
    A_fp8 = (void *)stream_found->gpu_buffer_A;

    B_d = (double *)stream_found->gpu_buffer_B;
    B_s = (float *)stream_found->gpu_buffer_B;
    B_h = (void *)stream_found->gpu_buffer_B;
    B_fp8 = (void *)stream_found->gpu_buffer_B;

    C_s = (float *)stream_found->gpu_buffer_C;
    C_h = (void *)stream_found->gpu_buffer_C;

    buffer_mbr = (double *)stream_found->gpu_buffer_mbr;
    buffer_rr = (double *)stream_found->gpu_buffer_rr;

    /* Operands converted to the GEMM precision come from the device's operand
     * cache (hicma_operand), released after the GEMM */
    const int sidx = lookup_gpu_workspace_j(cuda_device, cuda_stream);
    hicma_operand_hold_t A_hold = {0}, B_hold = {0};

    if(DEBUG_INFO) printf("GPU GEMM (%d, %d, %d) : %d %d %d : C_DENSE, A_DENSE, B_DENSE\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    if(params_tlr->verbose > 1) {
        uint16_t new_decision = params_tlr->decisions[n*descA->lmt+m];
        int counter_stride = params_tlr->counter_stride;
        int tid = counter_id;
        if( DENSE_DP == new_decision ) {
            params_tlr->nb_gemms[DENSE_DP*counter_stride+tid] += 1;
        } else if( DENSE_SP == new_decision ) {
            params_tlr->nb_gemms[DENSE_SP*counter_stride+tid] += 1;
        } else if( DENSE_HP == new_decision ) {
            params_tlr->nb_gemms[DENSE_HP*counter_stride+tid] += 1;
        } else if( DENSE_FP8 == new_decision ) {
            params_tlr->nb_gemms[DENSE_FP8*counter_stride+tid] += 1;
        } else if(LOW_RANK_DP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_DP*counter_stride+tid] += 1;
        } else if(LOW_RANK_SP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_SP*counter_stride+tid] += 1;
        }
    }

    /* If dgemm */
    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {

        /* Convert datatype, A */
        if( DENSE_DP != params_tlr->decisions_send[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( DENSE_DP != params_tlr->decisions_send[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            B_use = B_d;
        }

        double alpha = -1.0, beta = 1.0;

        HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
        //status = cublasDgemm( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                tempmm, descA->mb, descA->mb,
                &alpha, A_use, ldam,
                        B_use, ldan,
                &beta,  C,     ldam ) );

    }
    /* If sgemm */
    else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] ) {

        /* Convert datatype, A */
        if( DENSE_DP == params_tlr->decisions_send[k*descA->lmt+m] ) {
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    HICMA_CONV_SR(OMNICAST_FP64, OMNICAST_FP32, A, m, k), A_s, &A_hold);
        } else if( DENSE_HP == params_tlr->decisions_send[k*descA->lmt+m] ) {
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    HICMA_CONV(OMNICAST_FP16, OMNICAST_FP32, A, 0, 0), A_s, &A_hold);
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions_send[k*descA->lmt+n] ) {
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    HICMA_CONV_SR(OMNICAST_FP64, OMNICAST_FP32, B, n, k), B_s, &B_hold);
        } else if( DENSE_HP == params_tlr->decisions_send[k*descA->lmt+n] ) {
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    HICMA_CONV(OMNICAST_FP16, OMNICAST_FP32, B, 0, 0), B_s, &B_hold);
        }

        float alpha = -1.0f, beta = 1.0f;

        HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                tempmm, descA->mb, descA->mb,
                &alpha, A_use, ldam,
                        B_use, ldan,
                &beta,  C,     ldam,
                params_tlr->gemm_sp) );
    }
    /* If 16-bit GEMM: FP16 or BF16 operands, C in FP32 or 16 bits (--gemm_hp) */
    else if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ) {
        const hicma_gemm_hp_t type = params_tlr->gemm_hp;
        const int bf16 = hicma_gemm_hp_is_bf16(type);
        const omnicast_dtype_t t16 = bf16 ? OMNICAST_BF16 : OMNICAST_FP16;
        const cudaDataType_t ab_type = bf16 ? CUDA_R_16BF : CUDA_R_16F;
        const int c16 = hicma_gemm_hp_c16(type);
        /* Stochastic rounding of A, B and C: FP16 only */
        const int sr = !bf16 && params_tlr->enable_stochastic_rounding;
        const uint16_t A_send = params_tlr->decisions_send[k*descA->lmt+m];
        const uint16_t B_send = params_tlr->decisions_send[k*descA->lmt+n];
        float alpha = -1.0f, beta = 1.0f;

        if( HICMA_GEMM_HP_FP16_C16 == type ) {
            /* FP16 C with FP32 accumulation is the TRMM's; hicma_parsec_potrf
             * refuses it, and C would otherwise be left untouched */
            fprintf(stderr, "Fatal: --gemm_hp fp16_c16 is not supported by the dense Cholesky GEMM\n");
            HICMA_GPU_GEMM_FATAL();
        }

        /* A and B in the 16-bit type, from the operand cache, unless they were
         * sent in it (--datatype_convert 2 sends FP16, which BF16 refuses) */
        if( DENSE_HP != A_send ) {
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    HICMA_CONV(hicma_parsec_omnicast_dtype(A_send), t16, A, sr, sr ? hicma_parsec_sr_seed(m, k) : 0),
                    A_h, &A_hold);
        }
        if( DENSE_HP != B_send ) {
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    HICMA_CONV(hicma_parsec_omnicast_dtype(B_send), t16, B, sr, sr ? hicma_parsec_sr_seed(n, k) : 0),
                    B_h, &B_hold);
        }

        /* A 16-bit C goes to the 16-bit type before its first update */
        if( c16 && 0 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_inplace_2d(OMNICAST_FP32, t16, C, descA->mb, descA->mb, descA->nb,
                    HICMA_OMNICAST_SR(sr, hicma_parsec_sr_seed(m, n)), cuda_stream->cuda_stream) );
        }

        if( HICMA_GEMM_HP_FP16_C16_ACC16 == type ) {
            /* FP16 accumulation: alpha and beta in FP16 too */
            char alphah[16], betah[16];
            hicma_parsec_fp32_to_fp16_host(alpha, &alphah[0]);
            hicma_parsec_fp32_to_fp16_host(beta, &betah[0]);
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, descA->mb, descA->mb,
                    &alphah[0], A_use, CUDA_R_16F, ldam,
                                B_use, CUDA_R_16F, ldan,
                    &betah[0],  C,     CUDA_R_16F, ldam,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) );
        } else {
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, descA->mb, descA->mb,
                    &alpha, A_use, ab_type, ldam,
                            B_use, ab_type, ldan,
                    &beta,  C,     c16 ? ab_type : CUDA_R_32F, ldam,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );
        }

        /* ... and back to FP32 after its last */
        if( c16 && n-1 == k ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(t16, OMNICAST_FP32, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
        }

    } else if( DENSE_FP8 == params_tlr->decisions[n*descA->lmt+m] ) {
#if HAVE_FP8
        if( params_tlr->enable_stochastic_rounding ) {
            fprintf(stderr, "stochastic rounding is not support for FP8\n");
            exit(1);
        }
        int fp8_ld = stream_found->fp8_ld;
        int use_padded_fp8 = (fp8_ld != descA->mb) || (tempmm != descA->mb);
        uint16_t A_send = params_tlr->decisions_send[k*descA->lmt+m];
        uint16_t B_send = params_tlr->decisions_send[k*descA->lmt+n];
        const float *A_scale = NULL, *B_scale = NULL;

        if( params_tlr->mx_native ) {
            /* --mx_format: A and B are encoded (codes and scales of the blocks
             * along their columns), once per tile in the device's operand
             * cache, then C -= fl(A) * fl(B)^T accumulates in FP32. Tiles are
             * never sent in FP8 (decision_make_send). */
            if( (DENSE_DP != A_send && DENSE_SP != A_send && DENSE_HP != A_send)
                    || (DENSE_DP != B_send && DENSE_SP != B_send && DENSE_HP != B_send) ) {
                fprintf(stderr, "Precision of A or B is not correct in the block-scaled GEMM: %d %d %d: %u %u!\n",
                        m, n, k, (unsigned)A_send, (unsigned)B_send);
                HICMA_GPU_TIME_RETURN;
            }
            hicma_operand_conv_t cvA = *HICMA_CONV((DENSE_DP == A_send) ? OMNICAST_FP64 : (DENSE_SP == A_send) ? OMNICAST_FP32 : OMNICAST_FP16,
                    OMNICAST_FP8_E4M3, A, 0, 0);
            hicma_operand_conv_t cvB = *HICMA_CONV((DENSE_DP == B_send) ? OMNICAST_FP64 : (DENSE_SP == B_send) ? OMNICAST_FP32 : OMNICAST_FP16,
                    OMNICAST_FP8_E4M3, B, 0, 0);
            cvA.nrows = tempmm;
            cvA.mx_format = cvB.mx_format = params_tlr->mx_format;
            if( 0 != hicma_mx_gemm_tiles( params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id,
                        m, n, k, -1.0f, &cvA, &cvB, 1.0f, (float *)C, ldam, &A_hold, &B_hold ) ) {
                fprintf(stderr, "Block-scaled GEMM failed: %d %d %d\n", m, n, k);
                HICMA_GPU_TIME_RETURN;
            }
        } else {

        /* Operands are FP8 scaled per tile by a power of two (unless
         * --fp8_scaling 0), in the layout cuBLASLt takes (transposed, padded
         * to fp8_ld); matmulDesc_scaled multiplies the product by 1/s_A and
         * 1/s_B. A tile potrf_dtrsm_send sent in FP8 carries its scale after
         * its entries. The others were sent in the precision of another
         * consumer: take their FP8 operand from the device's cache, which
         * converts each tile once for every GEMM reading it. */
        if( DENSE_DP == A_send || DENSE_SP == A_send || DENSE_HP == A_send ) {
            hicma_operand_conv_t cv = *HICMA_CONV((DENSE_DP == A_send) ? OMNICAST_FP64 : (DENSE_SP == A_send) ? OMNICAST_FP32 : OMNICAST_FP16,
                    OMNICAST_FP8_E4M3, A, 0, 0);
            cv.nrows = tempmm;
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    &cv, A_fp8, &A_hold);
        } else if( DENSE_FP8 != A_send ) {
            fprintf(stderr, "Precision A is not correct FP8: %d %d %d: %u!\n", m, n, k, (unsigned)A_send);
            HICMA_GPU_TIME_RETURN;
        }

        if( DENSE_DP == B_send || DENSE_SP == B_send || DENSE_HP == B_send ) {
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    HICMA_CONV((DENSE_DP == B_send) ? OMNICAST_FP64 : (DENSE_SP == B_send) ? OMNICAST_FP32 : OMNICAST_FP16,
                               OMNICAST_FP8_E4M3, B, 0, 0), B_fp8, &B_hold);
        } else if( DENSE_FP8 != B_send ) {
            fprintf(stderr, "Precision B is not correct FP8: %d %d %d: %u!\n", m, n, k, (unsigned)B_send);
            HICMA_GPU_TIME_RETURN;
        }
        A_scale = hicma_fp8_tile_scale(A_use, descA->mb);
        B_scale = hicma_fp8_tile_scale(B_use, descA->mb);

        cublasLtHandle_t lightHandle = stream_found->lightHandle; 
        cublasLtMatmulDesc_t matmulDesc = stream_found->matmulDesc_scaled;
        cublasLtMatrixLayout_t Adesc = stream_found->Adesc;
        cublasLtMatrixLayout_t Bdesc = stream_found->Bdesc;
        cublasLtMatrixLayout_t Cdesc = stream_found->Cdesc;
        float alpha = use_padded_fp8 ? 1.0f : -1.0f;
        float beta = use_padded_fp8 ? 0.0f : 1.0f;
        size_t workspaceSize = stream_found->workspaceSize; 
        void *workspace = stream_found->workspace;
        cublasLtMatmulHeuristicResult_t heuristicResultsArray = stream_found->heuristic_scaled;
        hicma_fp8_set_scales(matmulDesc, A_scale, B_scale);

        // FP8
        status = cublasLtMatmul(lightHandle, matmulDesc,
                &alpha, A_use, Adesc, B_use, Bdesc,
                &beta,
                use_padded_fp8 ? C_s : C, Cdesc,
                use_padded_fp8 ? C_s : C, Cdesc,
                &heuristicResultsArray.algo, workspace, workspaceSize, cuda_stream->cuda_stream);
        if( 0 != hicma_parsec_check_cublaslt_status(status, "cublasLtMatmul", m, n, k) ) {
            HICMA_GPU_TIME_RETURN;
        }
        if( use_padded_fp8 ) {
            sub_float_from_float_ld_GPU(tempmm, descA->mb, C_s, fp8_ld, C, ldam, cuda_stream->cuda_stream);
        }
        } /* !mx_native */

        //printf("FP8_GEMM %d %d %d\n", m, n, k);

#endif // HAVE_FP8
    }

    hicma_operand_release(&A_hold, sidx, cuda_stream->cuda_stream);
    hicma_operand_release(&B_hold, sidx, cuda_stream->cuda_stream);

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif
#undef HICMA_GPU_TIME_RETURN
}


void hicma_parsec_core_gemm_denseC_denseA_denseB_runtime_decision_gpu( void *this_task_,
        parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *C, void *A, void *B, int m, int n, int k,
        int Crank, int Arank, int Brank,
        void *A_norm, void *B_norm )
{
    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    __parsec_potrf_L_dense_mp_gpu_fp8_adaptive_potrf_dgemm_task_t *this_task =
        (__parsec_potrf_L_dense_mp_gpu_fp8_adaptive_potrf_dgemm_task_t *)this_task_;
    if(!params_tlr->adaptive_decision_runtime) {
        fprintf(stderr, "in GEMM, it needs to enable adaptive_decision_runtime\n");
        return;
    }

    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int tempnn = n == descA->nt-1 ? descA->n - n * descA->nb : descA->nb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    void *A_use = A;
    void *B_use = B;
    void *C_use = C;
    const int sidx = lookup_gpu_workspace_j(cuda_device, cuda_stream);
    hicma_operand_hold_t A_hold = {0}, B_hold = {0};

    const int idx_send_A = k * descA->lmt + m;
    const int idx_send_B = k * descA->lmt + n;
    const int idx_C = n * descA->lmt + m;
    double Anorm = 0.0;
    double Bnorm = 0.0;
    uint16_t Aprecision = params_tlr->decisions_send[idx_send_A];
    uint16_t Bprecision = params_tlr->decisions_send[idx_send_B];
    uint16_t Cprecision = params_tlr->decisions[idx_C];
    uint16_t new_decision = (uint16_t)Cprecision;

    cublasStatus_t status;
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);
    cublasHandle_t handle = stream_found->handle_cublas;

    /* Get the temporary buffer on GPU */
    void *A_d, *A_s, *A_h, *A_fp8, *B_d, *B_s, *B_h, *B_fp8, *C_d, *C_s, *C_h;
    A_d = (double *)stream_found->gpu_buffer_A;
    A_s = (float *)stream_found->gpu_buffer_A;
    A_h = (void *)stream_found->gpu_buffer_A;
    A_fp8 = (void *)stream_found->gpu_buffer_A;

    B_d = (double *)stream_found->gpu_buffer_B;
    B_s = (float *)stream_found->gpu_buffer_B;
    B_h = (void *)stream_found->gpu_buffer_B;
    B_fp8 = (void *)stream_found->gpu_buffer_B;

    /* Keep DP temporary storage on a double-capable buffer. */
    C_d = (double *)stream_found->gpu_buffer_C;
    C_s = (float *)stream_found->gpu_buffer_C;
    C_h = (void *)stream_found->gpu_buffer_C;

    /* Fetch runtime {norm, precision} metadata from TRSM outputs. */
    if( NULL != A_norm || NULL != B_norm ) {
        hicma_tile_meta_t A_meta, B_meta;
        hicma_norm_meta_read(stream_found, A_norm, HICMA_FLOW_COPY(this_task, A_norm), &A_meta,
                             B_norm, HICMA_FLOW_COPY(this_task, B_norm), &B_meta);
        if( NULL != A_norm ) {
            Anorm = A_meta.norm;
            Aprecision = hicma_tile_meta_precision(&A_meta);
        }
        if( NULL != B_norm ) {
            Bnorm = B_meta.norm;
            Bprecision = hicma_tile_meta_precision(&B_meta);
        }
    }
    hicma_parsec_get_precision_tile(params_tlr, &new_decision, Anorm * Bnorm, m, n);
    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );


    /* The first local GEMM: decide the *storage* precision of C from ||C||.
     * This is kept separate from new_decision, the *compute* precision of this
     * GEMM, which must come from ||A||*||B|| (the size of the update) and is
     * also what decisions_gemm_first records. When this GEMM runs in DP, the DP
     * path below stores C back in DP, so a downcast here would only add two
     * conversions and leave span at the SP size; skip it in that case. */
    if( 0 == k && 0 == params_tlr->adaptive_decision
            && DENSE_DP == params_tlr->decisions[idx_C]
            && DENSE_DP != new_decision ) {
        uint16_t storage_decision = (uint16_t)Cprecision;
        /* C is untouched before its first GEMM: reuse the norm from
         * matrix_compress instead of a synchronous nrm2 on the GPU. */
        double C_norm = params_tlr->norm_tile[hicma_tile_idx(params_tlr, m, n)];
        hicma_parsec_get_precision_tile(params_tlr, &storage_decision, C_norm, m, n);
        if( params_tlr->verbose > 100 ) {
            printf("k 0 m %d n %d C_norm %lf storage_decision %d gemm_decision %d old_decision %d\n",
                   m, n, C_norm, storage_decision, new_decision, params_tlr->decisions[idx_C]);
        }
        if( DENSE_DP != storage_decision ) {
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP64, OMNICAST_FP32, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
            this_task->data._f_C.data_out->original->span =
                (size_t)descA->mb * (size_t)descA->nb * sizeof(float);
            params_tlr->decisions[idx_C] = DENSE_SP;
            Cprecision = DENSE_SP;
        }
    }

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    cudaEvent_t gpu_time_start = NULL;
    cudaEvent_t gpu_time_stop = NULL;
    int gpu_time_active = hicma_kernel_time_gpu_event_begin((NULL != gpu_task) ? gpu_task->ec : NULL,
                                                            cuda_stream->cuda_stream,
                                                            &gpu_time_start, &gpu_time_stop);
#define HICMA_GPU_TIME_RETURN do {                                      \
        if(gpu_time_active) {                                           \
            hicma_kernel_time_gpu_event_abort(gpu_time_start, gpu_time_stop); \
        }                                                               \
        HICMA_GPU_GEMM_FATAL();                                         \
    } while(0)
#else
#define HICMA_GPU_TIME_RETURN do { HICMA_GPU_GEMM_FATAL(); } while(0)
#endif

    if( new_decision != params_tlr->decisions[idx_C] && params_tlr->verbose > 99 ) {
        printf("The decision in gemm_gpu(%d, %d, %d) would change from %u to %u: norm_old %lf norm_new %.16lf (Anorm %.16lf Bnorm %.16lf) Aprecision %u Bprecision %u\n",
                m, n, k,
                params_tlr->decisions[idx_C], new_decision,
                params_tlr->norm_tile[n*params_tlr->NT+m], Anorm * Bnorm,
                Anorm, Bnorm, Aprecision, Bprecision);
    }

    if(params_tlr->verbose > 1) {
        int counter_stride = params_tlr->counter_stride;
        int tid = counter_id;
        if( DENSE_DP == new_decision ) {
            params_tlr->nb_gemms[DENSE_DP*counter_stride+tid] += 1;
        } else if( DENSE_SP == new_decision ) {
            params_tlr->nb_gemms[DENSE_SP*counter_stride+tid] += 1;
        } else if( DENSE_HP == new_decision ) {
            params_tlr->nb_gemms[DENSE_HP*counter_stride+tid] += 1;
        } else if( DENSE_FP8 == new_decision ) {
            params_tlr->nb_gemms[DENSE_FP8*counter_stride+tid] += 1;
        } else if(LOW_RANK_DP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_DP*counter_stride+tid] += 1;
        } else if(LOW_RANK_SP == new_decision ) {
            params_tlr->nb_gemms[LOW_RANK_SP*counter_stride+tid] += 1;
        }
    }

    /* If dgemm */
    if( DENSE_DP == new_decision ) {

        if( DENSE_SP == Aprecision ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb, tempmm,
                    tempnn, NULL, cuda_stream->cuda_stream) );
            A_use = A_d;
        } else if( DENSE_DP != Aprecision ) {
            fprintf(stderr, "Unsupported A precision in DP GEMM: %u (%d,%d,%d)\n", (unsigned)Aprecision, m, n, k);
            HICMA_GPU_TIME_RETURN;
        }

        /* Convert datatype, B */
        //if( DENSE_DP != params_tlr->decisions[k*descA->lmt+n] ) {
        if( DENSE_SP == Bprecision ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb, tempmm,
                    tempnn, NULL, cuda_stream->cuda_stream) );
            B_use = B_d;
        } else if( DENSE_DP != Bprecision ) {
            fprintf(stderr, "Unsupported B precision in DP GEMM: %u (%d,%d,%d)\n", (unsigned)Bprecision, m, n, k);
            HICMA_GPU_TIME_RETURN;
        }

        /* Convert datatype, C */
        if( DENSE_DP != Cprecision ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, C, descA->mb, OMNICAST_FP64, C_d, descA->mb, tempmm,
                    tempnn, NULL, cuda_stream->cuda_stream) );
            C_use = C_d;
        }

        double alpha = -1.0, beta = 1.0;

        status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                tempmm, tempnn, descA->mb,
                &alpha, A_use, CUDA_R_64F, ldam,
                        B_use, CUDA_R_64F, ldan,
                &beta,  C_use, CUDA_R_64F, ldam,
                CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
        if( CUBLAS_STATUS_SUCCESS != status ) {
            fprintf(stderr, "cublasGemmEx failed in runtime-decision GEMM: cublas status %d\n", (int)status);
            HICMA_GPU_TIME_RETURN;
        }

        // Reallocate memory on GPU if memory grows
        // Reallocate memory on CPU if adaptive_memory is enabled
        // Copy back data from C_use to C
        if( DENSE_DP != Cprecision ) {
            /* Always go through the device-side resize: after the k == 0
             * downcast above the tile's span is the FP32 size whatever the
             * adaptive_* flags are, and PaRSEC sizes every later copy and
             * device allocation from span. hicma_reallocate_tile_on_gpu is a
             * no-op when span already covers the FP64 tile. */
            {
                size_t target_bytes = (size_t)descA->mb * (size_t)descA->nb * sizeof(double);
                parsec_data_copy_t *c_copy = this_task->data._f_C.data_out;
                parsec_data_copy_t *c_dev_copy = NULL;
                parsec_data_copy_t *active_copy = NULL;
                parsec_data_copy_t *cpu_copy = NULL;
                void *new_C = NULL;

                if( NULL != c_copy && NULL != c_copy->original ) {
                    c_dev_copy = PARSEC_DATA_GET_COPY(c_copy->original, c_copy->device_index);
                    cpu_copy = PARSEC_DATA_GET_COPY(c_copy->original, 0);
                }
                active_copy = (NULL != c_dev_copy) ? c_dev_copy : c_copy;
                if( 0 != hicma_reallocate_tile_on_gpu(cuda_device, gpu_task, active_copy, C, target_bytes,
                                                         cuda_stream->cuda_stream, m, n, k, &new_C) ) {
                    HICMA_GPU_TIME_RETURN;
                }
                C = new_C;

                /* Host tiles are a contiguous cudaHostRegister region unless
                 * adaptive_memory allocated them one-by-one with cudaMallocHost. */
                if( params_tlr->adaptive_memory ) {
                    if( NULL != cpu_copy && cpu_copy != active_copy ) {
                        if( 0 != hicma_reallocate_tile_on_cpu(params_tlr, cpu_copy, target_bytes, m, n, k) ) {
                            HICMA_GPU_TIME_RETURN;
                        }
                    }
                }
            }

            HICMA_OMNICAST( omnicast_gpu_convert(OMNICAST_FP64, C_use, OMNICAST_FP64, C, (size_t)tempmm * tempnn, NULL,
                    cuda_stream->cuda_stream) );
        }
        params_tlr->decisions[idx_C] = DENSE_DP;

        /* If sgemm */
    } else if( DENSE_SP == new_decision ) {
        /* Convert datatype, A */
        if( DENSE_DP == Aprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP64, OMNICAST_FP32, A, 0, 0);
            cv.nrows = tempmm;
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    &cv, A_s, &A_hold);
        } else if( DENSE_SP != Aprecision ) {
            fprintf(stderr, "Unsupported A precision in SP GEMM: %u (%d,%d,%d)\n", (unsigned)Aprecision, m, n, k);
            HICMA_GPU_TIME_RETURN;
        }

        /* Convert datatype, B */
        if( DENSE_DP == Bprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP64, OMNICAST_FP32, B, 0, 0);
            cv.nrows = tempnn;
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    &cv, B_s, &B_hold);
        } else if( DENSE_SP != Bprecision ) {
            fprintf(stderr, "Unsupported B precision in SP GEMM: %u (%d,%d,%d)\n", (unsigned)Bprecision, m, n, k);
            HICMA_GPU_TIME_RETURN;
        }

        /* SGEMM */
        if( DENSE_DP == params_tlr->decisions[idx_C] ) {
            float alpha = 1.0f, beta = 0.0f;
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, tempnn, descA->mb,
                    &alpha, A_use, CUDA_R_32F, ldam,
                    B_use, CUDA_R_32F, ldan,
                    &beta,  C_s,   CUDA_R_32F, ldam,
                    /* --gemm_sp bf16x9 also here; tf32 is not applied in this GEMM */
                    HICMA_GEMM_SP_BF16X9 == params_tlr->gemm_sp ? hicma_gemm_sp_compute_type(params_tlr->gemm_sp) : CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
            if( CUBLAS_STATUS_SUCCESS != status ) {
                fprintf(stderr, "cublasGemmEx failed in runtime-decision GEMM: cublas status %d\n", (int)status);
                HICMA_GPU_TIME_RETURN;
            }
            sub_float_from_double_GPU(tempmm, tempnn, C_s, C, cuda_stream->cuda_stream);
        } else {
            float alpha = -1.0f, beta = 1.0f;
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, tempnn, descA->mb,
                    &alpha, A_use, CUDA_R_32F, ldam,
                    B_use, CUDA_R_32F, ldan,
                    &beta,  C,     CUDA_R_32F, ldam,
                    /* --gemm_sp bf16x9 also here; tf32 is not applied in this GEMM */
                    HICMA_GEMM_SP_BF16X9 == params_tlr->gemm_sp ? hicma_gemm_sp_compute_type(params_tlr->gemm_sp) : CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
            if( CUBLAS_STATUS_SUCCESS != status ) {
                fprintf(stderr, "cublasGemmEx failed in runtime-decision GEMM: cublas status %d\n", (int)status);
                HICMA_GPU_TIME_RETURN;
            }
            params_tlr->decisions[idx_C] = DENSE_SP;
        }

    } else if( DENSE_HP == new_decision ){
        /* powers of two, see hicma_fp16_operand_scale */
        const float scale_A = hicma_fp16_operand_scale(Anorm);
        const float scale_B = hicma_fp16_operand_scale(Bnorm);
        const float unscale = 1.0f / (scale_A * scale_B);

        /* Convert datatype, A */
        if( DENSE_DP == Aprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP64, OMNICAST_FP16, A, 0, 0);
            cv.nrows = tempmm;
            cv.scale = scale_A;
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    &cv, A_h, &A_hold);
        } else if( DENSE_SP == Aprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP32, OMNICAST_FP16, A, 0, 0);
            cv.nrows = tempmm;
            cv.scale = scale_A;
            A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                    &cv, A_h, &A_hold);
        } else {
            fprintf(stderr, "Precision A is not correct: %d %d %d (%u)!\n", m, n, k, (unsigned)Aprecision);
            HICMA_GPU_TIME_RETURN;
        }

        /* Convert datatype, B */
        if( DENSE_DP == Bprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP64, OMNICAST_FP16, B, 0, 0);
            cv.nrows = tempnn;
            cv.scale = scale_B;
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    &cv, B_h, &B_hold);
        } else if( DENSE_SP == Bprecision ) {
            hicma_operand_conv_t cv = *HICMA_CONV(OMNICAST_FP32, OMNICAST_FP16, B, 0, 0);
            cv.nrows = tempnn;
            cv.scale = scale_B;
            B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                    &cv, B_h, &B_hold);
        } else {
            fprintf(stderr, "Precision B is not correct: %d %d %d (%u)!\n", m, n, k, (unsigned)Bprecision);
            HICMA_GPU_TIME_RETURN;
        }

        /* HGEMM */
        if( DENSE_DP == params_tlr->decisions[idx_C] ) {
            float alpha = unscale, beta = 0.0f;
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, tempnn, descA->mb,
                    &alpha, A_use, CUDA_R_16F, ldam,
                    B_use, CUDA_R_16F, ldan,
                    &beta,  C_s,   CUDA_R_32F, ldam,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if( CUBLAS_STATUS_SUCCESS != status ) {
                fprintf(stderr, "cublasGemmEx failed in runtime-decision GEMM: cublas status %d\n", (int)status);
                HICMA_GPU_TIME_RETURN;
            }

            sub_float_from_double_GPU(tempmm, tempnn, C_s, C, cuda_stream->cuda_stream);
        } else {
            float alpha = -unscale, beta = 1.0f;
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    tempmm, tempnn, descA->mb,
                    &alpha, A_use, CUDA_R_16F, ldam,
                    B_use, CUDA_R_16F, ldan,
                    &beta,  C,     CUDA_R_32F, ldam,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if( CUBLAS_STATUS_SUCCESS != status ) {
                fprintf(stderr, "cublasGemmEx failed in runtime-decision GEMM: cublas status %d\n", (int)status);
                HICMA_GPU_TIME_RETURN;
            }
            params_tlr->decisions[idx_C] = DENSE_SP;
        }

#if HAVE_FP8
    } else if( DENSE_FP8 == new_decision ){
        int fp8_ld = stream_found->fp8_ld;
        int use_padded_fp8 = (fp8_ld != descA->mb) || (tempmm != descA->mb) || (tempnn != descA->mb);

        if( DENSE_DP != Aprecision && DENSE_SP != Aprecision ) {
            fprintf(stderr, "Precision A is not correct PF8: %d %d %d: %u!\n", m, n, k, (unsigned)Aprecision);
            HICMA_GPU_TIME_RETURN;
        }
        if( DENSE_DP != Bprecision && DENSE_SP != Bprecision ) {
            fprintf(stderr, "Precision B is not correct FP8: %d %d %d: %u!\n", m, n, k, (unsigned)Bprecision);
            HICMA_GPU_TIME_RETURN;
        }

        if( params_tlr->mx_native ) {
            /* --mx_format: block-scaled GEMM on A and B, encoded once per
             * tile in the device's operand cache; FP32 accumulation */
            hicma_operand_conv_t cvA = *HICMA_CONV((DENSE_DP == Aprecision) ? OMNICAST_FP64 : OMNICAST_FP32, OMNICAST_FP8_E4M3, A, 0, 0);
            hicma_operand_conv_t cvB = *HICMA_CONV((DENSE_DP == Bprecision) ? OMNICAST_FP64 : OMNICAST_FP32, OMNICAST_FP8_E4M3, B, 0, 0);
            cvA.nrows = tempmm;
            cvB.nrows = tempnn;
            cvA.mx_format = cvB.mx_format = params_tlr->mx_format;
            /* An FP64 C takes the product through C_s; an FP32 C is updated in place */
            const int C_is_dp = (DENSE_DP == params_tlr->decisions[idx_C]);
            const float alpha_lp = C_is_dp ? 1.0f : -1.0f, beta_lp = C_is_dp ? 0.0f : 1.0f;
            float *C_lp = C_is_dp ? (float *)C_s : (float *)C;
            if( 0 != hicma_mx_gemm_tiles( params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id,
                        m, n, k, alpha_lp, &cvA, &cvB, beta_lp, C_lp, ldam, &A_hold, &B_hold ) ) {
                fprintf(stderr, "Block-scaled GEMM failed: %d %d %d\n", m, n, k);
                HICMA_GPU_TIME_RETURN;
            }
            if( C_is_dp ) {
                sub_float_from_double_GPU(tempmm, tempnn, C_s, C, cuda_stream->cuda_stream);
            } else {
                params_tlr->decisions[idx_C] = DENSE_SP;
            }
        } else {

        /* A and B in FP8 (transposed, padded to fp8_ld), each scaled by a
         * power of two from its largest entry unless --fp8_scaling 0;
         * matmulDesc_scaled multiplies the product by the inverse scales.
         * Converted once per tile in the device's FP8 operand cache. */
        const float *A_scale = NULL, *B_scale = NULL;
        hicma_operand_conv_t cvA = *HICMA_CONV((DENSE_DP == Aprecision) ? OMNICAST_FP64 : OMNICAST_FP32, OMNICAST_FP8_E4M3, A, 0, 0);
        hicma_operand_conv_t cvB = *HICMA_CONV((DENSE_DP == Bprecision) ? OMNICAST_FP64 : OMNICAST_FP32, OMNICAST_FP8_E4M3, B, 0, 0);
        cvA.nrows = tempmm;
        cvB.nrows = tempnn;
        A_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, m, k,
                &cvA, A_fp8, &A_hold);
        B_use = hicma_operand(params_tlr, descA, stream_found, sidx, cuda_stream->cuda_stream, counter_id, n, k,
                &cvB, B_fp8, &B_hold);
        A_scale = hicma_fp8_tile_scale(A_use, descA->mb);
        B_scale = hicma_fp8_tile_scale(B_use, descA->mb);

        /* FP8 */
        cublasLtHandle_t lightHandle = stream_found->lightHandle;
        cublasLtMatmulDesc_t matmulDesc = stream_found->matmulDesc_scaled;
        cublasLtMatrixLayout_t Adesc = stream_found->Adesc;
        cublasLtMatrixLayout_t Bdesc = stream_found->Bdesc;
        cublasLtMatrixLayout_t Cdesc = stream_found->Cdesc;
        size_t workspaceSize = stream_found->workspaceSize;
        void *workspace = stream_found->workspace;
        cublasLtMatmulHeuristicResult_t heuristicResultsArray = stream_found->heuristic_scaled;
        hicma_fp8_set_scales(matmulDesc, A_scale, B_scale);

        if( DENSE_DP == params_tlr->decisions[idx_C] || use_padded_fp8 ) {
            float alpha = 1.0f, beta = 0.0f;
            status = cublasLtMatmul(lightHandle, matmulDesc,
                    &alpha, A_use, Adesc, B_use, Bdesc,
                    &beta, C_s, Cdesc, C_s, Cdesc,
                    &heuristicResultsArray.algo, workspace, workspaceSize, cuda_stream->cuda_stream);
            if( 0 != hicma_parsec_check_cublaslt_status(status, "cublasLtMatmul", m, n, k) ) {
                HICMA_GPU_TIME_RETURN;
            }
            if( DENSE_DP == params_tlr->decisions[idx_C] ) {
                sub_float_from_double_ld_GPU(tempmm, tempnn, C_s, fp8_ld, C, ldam, cuda_stream->cuda_stream);
            } else {
                sub_float_from_float_ld_GPU(tempmm, tempnn, C_s, fp8_ld, C, ldam, cuda_stream->cuda_stream);
                params_tlr->decisions[idx_C] = DENSE_SP;
            }
        } else {
            float alpha = -1.0f, beta = 1.0f;
            status = cublasLtMatmul(lightHandle, matmulDesc,
                    &alpha, A_use, Adesc, B_use, Bdesc,
                    &beta, C, Cdesc, C, Cdesc,
                    &heuristicResultsArray.algo, workspace, workspaceSize, cuda_stream->cuda_stream);
            if( 0 != hicma_parsec_check_cublaslt_status(status, "cublasLtMatmul", m, n, k) ) {
                HICMA_GPU_TIME_RETURN;
            }
            params_tlr->decisions[idx_C] = DENSE_SP;
        }
        } /* !mx_native */
#endif

    //} else if( DENSE_FP4 == new_decision ){
    } else {
            fprintf(stderr, "New decision is not supported: %d %d %d!\n", m, n, k);
    }

    hicma_operand_release(&A_hold, sidx, cuda_stream->cuda_stream);
    hicma_operand_release(&B_hold, sidx, cuda_stream->cuda_stream);

#if PRINT_KERNEL_TIME && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if(gpu_time_active) {
        parsec_task_t *parsec_task = (NULL != gpu_task) ? gpu_task->ec : NULL;
        int gpu_time_id = (NULL != parsec_task && NULL != parsec_task->selected_device) ?
                          parsec_task->selected_device->device_index : cuda_device->super.super.device_index;
        hicma_kernel_time_gpu_event_record(parsec_task, gpu_time_id,
                                           cuda_stream->cuda_stream,
                                           gpu_time_start, gpu_time_stop);
    }
#endif
#undef HICMA_GPU_TIME_RETURN

    if( 0 == k && (DENSE_DP == new_decision || DENSE_SP == new_decision ||
                   DENSE_HP == new_decision || DENSE_FP8 == new_decision) ) {
        params_tlr->decisions_gemm_first[idx_C] = new_decision;
    }

// trsm handles the first column
    if( k + 1 == n && (DENSE_DP == new_decision || DENSE_SP == new_decision ||
                      DENSE_HP == new_decision || DENSE_FP8 == new_decision) ) {
        params_tlr->decisions_gemm_last[idx_C] = new_decision;
    }

    /* After the last GEMM that writes C, optionally store C in SP.
     * handle_cublas is HOST pointer mode (synchronous nrm2 result).
     * handle_cublas_deviceptr cannot write into a host stack address. */
    if( k+1 == n && 0 != params_tlr->adaptive_decision_runtime
            && DENSE_DP == params_tlr->decisions[idx_C] ) {
        double C_norm = 0.0;
        const size_t tile_elems = descA->mb * descA->nb;
        HICMA_CUBLAS( cublasDnrm2(stream_found->handle_cublas, tile_elems, C, 1, &C_norm) );
        hicma_parsec_get_precision_tile(params_tlr, &new_decision, C_norm, m, n);
        if( params_tlr->verbose > 100 ) {
            printf("m %d n %d C_norm %lf new_decision %d old_decision %d\n",
                   m, n, C_norm, new_decision, params_tlr->decisions[idx_C]);
        }
        if( DENSE_DP != new_decision ) {
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP64, OMNICAST_FP32, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
            this_task->data._f_C.data_out->original->span =
                (size_t)tempmm * (size_t)tempnn * sizeof(float);
            params_tlr->decisions[idx_C] = DENSE_SP;
        }
    }

}



/**
 * @brief GPU implementation of GEMM for dense result matrix C with low-rank matrix A and dense matrix B
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * matrix A is low-rank (stored as U*V^T), matrix B is dense, and result matrix C is dense,
 * using GPU acceleration. It handles the low-rank decomposition of A and performs
 * efficient matrix operations using the rank structure to reduce computational complexity.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] ws_gpu GPU workspace for GEMM operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in,out] C Matrix C (result matrix, dense)
 * @param[in] A Matrix A (low-rank, stored as U*V^T)
 * @param[in] B Matrix B (dense)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (low-rank)
 * @param[in] Brank Rank of matrix B (unused for dense matrices)
 */
void hicma_parsec_core_gemm_denseC_lrA_denseB_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *C, void *A, void *B, int m, int n, int k,
        int Crank, int Arank, int Brank )
{
    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *A_h, *B_d, *B_s, *B_h, *C_s, *C_h, *buffer_mbr, *buffer_rr, *Au, *Av;

    /* If rank is 0, return */
    if( 0 == Arank ) {
        return;
    }

    /* Find workspace */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);

    /* Get handle_cublas */
    cublasHandle_t handle = stream_found->handle_cublas;
    if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ) {
        handle = stream_found->handle_cublas_tensor;
    }
    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );

    /* Get the temporary buffer on GPU */
    A_d = (double *)stream_found->gpu_buffer_A;
    A_s = (float *)stream_found->gpu_buffer_A;
    A_h = (float *)stream_found->gpu_buffer_A;

    B_d = (double *)stream_found->gpu_buffer_B;
    B_s = (float *)stream_found->gpu_buffer_B;
    B_h = (float *)stream_found->gpu_buffer_B;

    C_s = (float *)stream_found->gpu_buffer_C;
    C_h = (float *)stream_found->gpu_buffer_C;

    buffer_mbr = (double *)stream_found->gpu_buffer_mbr;
    buffer_rr = (double *)stream_found->gpu_buffer_rr;

    if(DEBUG_INFO) printf("GPU GEMM (%d, %d, %d) : %d %d %d : C_DENSE, A_LOW_RANK, B_DENSE\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( DENSE_SP == params_tlr->decisions[k*descA->lmt+n] || DENSE_HP == params_tlr->decisions[k*descA->lmt+n] || DENSE_FP8 == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);

        /* tmp_mbr = trans(Av) * trans(B) */
        double alpha = 1.0;
        double beta = 0.0;

        HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_T, CUBLAS_OP_T,
                Arank, descA->mb, descA->mb,
                &alpha, Av         /*A(m, k)*/, descA->mb,
                        B_use      /*A(n, m)*/, descA->mb,
                &beta,  buffer_mbr /*A(k, n)*/, Arank) );

        /* C = C - Au * tmp_mbr */
        alpha = -1.0;
        beta = 1.0;

        HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                descA->mb, descA->mb, Arank,
                &alpha, Au         /*A(m, k)*/, descA->mb,
                        buffer_mbr /*A(k, n)*/, Arank,
                &beta,  C          /*A(m, n)*/, descA->mb) );

    } else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] ) {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);

        /* tmp_mbr = trans(Av) * trans(B) */
        float alpha = 1.0f;
        float beta = 0.0f;
        HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_T, CUBLAS_OP_T,
                Arank, descA->mb, descA->mb,
                &alpha, Av         /*A(m, k)*/, descA->mb,
                B_use      /*A(n, m)*/, descA->mb,
                &beta,  buffer_mbr /*A(k, n)*/, Arank,
                params_tlr->gemm_sp) );

        /* C = C - Au * tmp_mbr */
        alpha = -1.0f;
        beta = 1.0f;

        HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                descA->mb, descA->mb, Arank,
                &alpha, Au         /*A(m, k)*/, descA->mb,
                        buffer_mbr /*A(k, n)*/, Arank,
                &beta,  C          /*A(m, n)*/, descA->mb,
                params_tlr->gemm_sp) );

    } else {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP16, A_h, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP16, A_h, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_h;
        }

        /* Convert datatype, B */
        if( DENSE_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP16, B_h, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            B_use = B_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP16, B_h, descA->mb,
                    descA->mb, descA->nb, NULL, cuda_stream->cuda_stream) );
            B_use = B_h;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float) / 2;

        /* --gemm_hp, fp16 or fp16_c16_acc16 here (hicma_parsec_params_check):
         * fp16_c16_acc16 keeps an FP16 C in FP16 from the first to the last
         * update and accumulates in FP16; an FP8 C stays in FP32, as its FP8
         * GEMMs expect */
        const int hp_C = DENSE_HP == params_tlr->decisions[n*descA->lmt+m];
        const int c16 = hp_C && hicma_gemm_hp_c16(params_tlr->gemm_hp);
        const int compute16 = hp_C && HICMA_GEMM_HP_FP16_C16_ACC16 == params_tlr->gemm_hp;

        /* First local GEMM convert C from single to half */
        if( 0 == k && c16 ) {
            /* Convert datatype */
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP32, OMNICAST_FP16, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
        }

        /* tmp_mbr = trans(Av) * trans(B) */
        float alpha = 1.0f;
        float beta = 0.0f;
        char alphah[16], betah[16];
        HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_T,
                (int64_t)Arank, (int64_t)descA->mb, (int64_t)descA->mb,
                HICMA_GEMM_SCALAR(compute16, alpha, alphah), Av, CUDA_R_16F, (int64_t)descA->mb,
                        B_use,       CUDA_R_16F, (int64_t)descA->mb,
                HICMA_GEMM_SCALAR(compute16, beta, betah), buffer_mbr,  CUDA_R_16F, (int64_t)Arank,
                compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

        /* C = C - Au * tmp_mbr */
        alpha = -1.0f;
        beta = 1.0f;
        HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                (int64_t)descA->mb, (int64_t)descA->mb, (int64_t)Arank,
                HICMA_GEMM_SCALAR(compute16, alpha, alphah), Au, CUDA_R_16F, (int64_t)descA->mb,
                        buffer_mbr,  CUDA_R_16F, (int64_t)Arank,
                HICMA_GEMM_SCALAR(compute16, beta, betah), C,           c16? CUDA_R_16F: CUDA_R_32F, (int64_t)descA->mb,
                compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

        /* After last local GEMM convert C from half to single */
        if( n-1 == k && c16 ) {
            /* Convert datatype */
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP16, OMNICAST_FP32, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
        }
    }

}


/**
 * @brief GPU implementation of GEMM for dense result matrix C with low-rank matrices A and B
 * 
 * This function performs the general matrix multiplication C = C + A * B where
 * both matrices A and B are low-rank (stored as U*V^T), and result matrix C is dense,
 * using GPU acceleration. It efficiently handles the low-rank decomposition of both
 * operands and performs matrix operations using the rank structure to minimize
 * computational complexity.
 * 
 * @param[in] descA Matrix descriptor for matrix A
 * @param[in,out] params_tlr HICMA parameters containing operation settings
 * @param[in] ws_gpu GPU workspace for GEMM operations
 * @param[in] cuda_device CUDA device module for GPU operations
 * @param[in] gpu_task GPU task descriptor
 * @param[in] cuda_stream CUDA execution stream
 * @param[in,out] C Matrix C (result matrix, dense)
 * @param[in] A Matrix A (low-rank, stored as U*V^T)
 * @param[in] B Matrix B (low-rank, stored as U*V^T)
 * @param[in] m Row index of the current tile
 * @param[in] n Column index of the current tile
 * @param[in] k Diagonal index of the current tile
 * @param[in] Crank Rank of matrix C (unused for dense matrices)
 * @param[in] Arank Rank of matrix A (low-rank)
 * @param[in] Brank Rank of matrix B (low-rank)
 */
void hicma_parsec_core_gemm_denseC_lrA_lrB_gpu( parsec_tiled_matrix_t* descA,
        hicma_parsec_params_t *params_tlr,
        parsec_potrf_workspace_t *ws_gpu,
        parsec_device_cuda_module_t *cuda_device,
        parsec_gpu_task_t *gpu_task,
        parsec_cuda_exec_stream_t *cuda_stream,
        void *C, void *A, void *B, int m, int n, int k,
        int Crank, int Arank, int Brank )
{
    int counter_id = hicma_parsec_gpu_counter_id(params_tlr, cuda_device, cuda_stream);
    int tempmm = m == descA->mt-1 ? descA->m - m * descA->mb : descA->mb;
    int ldam = BLKLDD( descA, m );
    int ldan = BLKLDD( descA, n );
    void *A_use = A;
    void *B_use = B;
    void *A_d, *A_s, *A_h, *B_d, *B_s, *B_h, *C_s, *C_h, *buffer_mbr, *buffer_rr, *Au, *Av, *Bu, *Bv;

    /* If rank is 0, return */
    if( 0 == Arank || 0 == Brank ) {
        return;
    }

    /* Find workspace */
    parsec_potrf_workspace_t *_ws_gpu = (parsec_potrf_workspace_t *)ws_gpu;
    parsec_potrf_stream_workspace_t *stream_found = lookup_gpu_workspace(cuda_device, cuda_stream, _ws_gpu);

    /* Get handle_cublas */
    cublasHandle_t handle = stream_found->handle_cublas;
    if( DENSE_HP == params_tlr->decisions[n*descA->lmt+m] ) {
        handle = stream_found->handle_cublas_tensor;
    }
    HICMA_CUBLAS( cublasSetStream( handle, cuda_stream->cuda_stream ) );

    /* Get the temporary buffer on GPU */
    A_d = (double *)stream_found->gpu_buffer_A;
    A_s = (float *)stream_found->gpu_buffer_A;
    A_h = (float *)stream_found->gpu_buffer_A;

    B_d = (double *)stream_found->gpu_buffer_B;
    B_s = (float *)stream_found->gpu_buffer_B;
    B_h = (float *)stream_found->gpu_buffer_B;

    C_s = (float *)stream_found->gpu_buffer_C;
    C_h = (float *)stream_found->gpu_buffer_C;

    buffer_mbr = (double *)stream_found->gpu_buffer_mbr;
    buffer_rr = (double *)stream_found->gpu_buffer_rr;

    if(DEBUG_INFO) printf("GPU GEMM (%d, %d, %d) : %d %d %d : C_DENSE, A_LOW_RANK, B_LOW_RANK\n",
            m, n, k, params_tlr->decisions[n*descA->lmt+m], params_tlr->decisions[k*descA->lmt+m], params_tlr->decisions[k*descA->lmt+n]);

    if( DENSE_DP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP64, A_d, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_d;
        }

        /* Convert datatype, B */
        if( LOW_RANK_SP == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP64, B_d, descA->mb,
                    descA->mb, Brank * 2, NULL, cuda_stream->cuda_stream) );
            B_use = B_d;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(double);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(double);

        /* tmp_rr = trans(Av) * Bv */
        double alpha = 1.0;
        double beta = 0.0;
        HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_T, CUBLAS_OP_N,
                Arank, Brank, descA->mb,
                &alpha, Av        /*A(k, m)*/, descA->mb,
                        Bv        /*A(k, n)*/, descA->mb,
                &beta, buffer_rr  /*A(m, n)*/, Arank) );

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            alpha = 1.0;
            beta = 0.0;
            HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    descA->mb, Brank, Arank,
                    &alpha, Au         /*A(m, k)*/, descA->mb,
                            buffer_rr  /*A(k, n)*/, Arank,
                    &beta,  buffer_mbr /*A(m, n)*/, descA->mb) );

            /* C = C - tmp_mbr * trans(Bu) */
            alpha = -1.0;
            beta = 1.0;
            HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    descA->mb, descA->mb, Brank,
                    &alpha, buffer_mbr /*A(m, k)*/, descA->mb,
                            Bu         /*A(n, k)*/, descA->mb,
                    &beta,  C          /*A(m, n)*/, descA->mb) );
        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            alpha = 1.0;
            beta = 0.0;
            HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    Arank, descA->mb, Brank,
                    &alpha, buffer_rr  /*A(m, k)*/, Arank,
                            Bu         /*A(n, k)*/, descA->mb,
                    &beta,  buffer_mbr /*A(m, n)*/, Arank) );

            /* C = C - Au * tmp_mbr */
            alpha = -1.0;
            beta = 1.0;
            HICMA_CUBLAS( hicma_parsec_dgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    descA->mb, descA->mb, Arank,
                    &alpha, Au         /*A(m, k)*/, descA->mb,
                            buffer_mbr /*A(k, n)*/, Arank,
                    &beta,  C          /*A(m, n)*/, descA->mb) );
        }

    }
    else if( DENSE_SP == params_tlr->decisions[n*descA->lmt+m] )
    {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP32, A_s, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_s;
        }

        /* Convert datatype, B */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP32, B_s, descA->mb,
                    descA->mb, Brank * 2, NULL, cuda_stream->cuda_stream) );
            B_use = B_s;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float);
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float);

        /* tmp_rr = trans(Av) * Bv */
        float alpha = 1.0f;
        float beta = 0.0f;
        HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_T, CUBLAS_OP_N,
                Arank, Brank, descA->mb,
                &alpha, Av        /*A(k, m)*/, descA->mb,
                        Bv        /*A(k, n)*/, descA->mb,
                &beta, buffer_rr  /*A(m, n)*/, Arank,
                params_tlr->gemm_sp) );

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            alpha = 1.0f;
            beta = 0.0f;
            HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    descA->mb, Brank, Arank,
                    &alpha, Au         /*A(m, k)*/, descA->mb,
                            buffer_rr  /*A(k, n)*/, Arank,
                    &beta,  buffer_mbr /*A(m, n)*/, descA->mb,
                    params_tlr->gemm_sp) );

            /* C = C - tmp_mbr * trans(Bu) */
            alpha = -1.0f;
            beta = 1.0f;
            HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    descA->mb, descA->mb, Brank,
                    &alpha, buffer_mbr /*A(m, k)*/, descA->mb,
                            Bu         /*A(n, k)*/, descA->mb,
                    &beta,  C          /*A(m, n)*/, descA->mb,
                    params_tlr->gemm_sp) );

        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            alpha = 1.0f;
            beta = 0.0f;
            HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    Arank, descA->mb, Brank,
                    &alpha, buffer_rr  /*A(m, k)*/, Arank,
                            Bu         /*A(n, k)*/, descA->mb,
                    &beta,  buffer_mbr /*A(m, n)*/, Arank,
                    params_tlr->gemm_sp) );

            /* C = C - Au * tmp_mbr */
            alpha = -1.0;
            beta = 1.0;
            HICMA_CUBLAS( hicma_parsec_sgemm_gpu( handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    descA->mb, descA->mb, Arank,
                    &alpha, Au         /*A(m, k)*/, descA->mb,
                            buffer_mbr /*A(k, n)*/, Arank,
                    &beta,  C          /*A(m, n)*/, descA->mb,
                    params_tlr->gemm_sp) );
        }

    }
    else {
        /* Convert datatype, A */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+m] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, A, descA->mb, OMNICAST_FP16, A_h, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, A, descA->mb, OMNICAST_FP16, A_h, descA->mb,
                    descA->mb, Arank * 2, NULL, cuda_stream->cuda_stream) );
            A_use = A_h;
        }

        /* Convert datatype, B: low-rank, U and V of rank Brank (this was the
         * dense conversion of a full tile, which read the FP64 U and V of a
         * LOW_RANK_DP B as FP32: wrong results or a crash in every GPU run
         * where an FP16 tile gets a low-rank x low-rank update) */
        if( LOW_RANK_DP == params_tlr->decisions[k*descA->lmt+n] ) {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP64, B, descA->mb, OMNICAST_FP16, B_h, descA->mb,
                    descA->mb, Brank * 2, NULL, cuda_stream->cuda_stream) );
            B_use = B_h;
        } else {
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            HICMA_OMNICAST( omnicast_gpu_convert_2d(OMNICAST_FP32, B, descA->mb, OMNICAST_FP16, B_h, descA->mb,
                    descA->mb, Brank * 2, NULL, cuda_stream->cuda_stream) );
            B_use = B_h;
        }

        /* U and V pointer */
        Au = (void *)A_use;
        Av = (void *)A_use + descA->mb * Arank * sizeof(float) / 2;
        Bu = (void *)B_use;
        Bv = (void *)B_use + descA->mb * Brank * sizeof(float) / 2;

        /* --gemm_hp, fp16 or fp16_c16_acc16 here (hicma_parsec_params_check):
         * fp16_c16_acc16 keeps an FP16 C in FP16 from the first to the last
         * update and accumulates in FP16; an FP8 C stays in FP32, as its FP8
         * GEMMs expect */
        const int hp_C = DENSE_HP == params_tlr->decisions[n*descA->lmt+m];
        const int c16 = hp_C && hicma_gemm_hp_c16(params_tlr->gemm_hp);
        const int compute16 = hp_C && HICMA_GEMM_HP_FP16_C16_ACC16 == params_tlr->gemm_hp;

        /* First local GEMM convert C from single to half */
        if( 0 == k && c16 ) {
            /* Convert datatype */
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP32, OMNICAST_FP16, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
        }

        /* tmp_rr = trans(Av) * Bv */
        float alpha = 1.0f;
        float beta = 0.0f;
        char alphah[16], betah[16];
        HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                (int64_t)Arank, (int64_t)Brank, (int64_t)descA->mb,
                HICMA_GEMM_SCALAR(compute16, alpha, alphah), Av,          CUDA_R_16F, (int64_t)descA->mb,
                        Bv,          CUDA_R_16F, (int64_t)descA->mb,
                HICMA_GEMM_SCALAR(compute16, beta, betah),  buffer_rr,   CUDA_R_16F, (int64_t)Arank,
                compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

        if( Arank > Brank ) {
            /* tmp_mbr = Au * tmp_rr */
            alpha = 1.0f;
            beta = 0.0f;
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int64_t)descA->mb, (int64_t)Brank, (int64_t)Arank,
                    HICMA_GEMM_SCALAR(compute16, alpha, alphah), Au,          CUDA_R_16F, (int64_t)descA->mb,
                            buffer_rr,   CUDA_R_16F, (int64_t)Arank,
                    HICMA_GEMM_SCALAR(compute16, beta, betah),  buffer_mbr,  CUDA_R_16F, (int64_t)descA->mb,
                    compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

            /* C = C - tmp_mbr * trans(Bu) */
            alpha = -1.0f;
            beta = 1.0f;
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    (int64_t)descA->mb, (int64_t)descA->mb, (int64_t)Brank,
                    HICMA_GEMM_SCALAR(compute16, alpha, alphah), buffer_mbr,  CUDA_R_16F, (int64_t)descA->mb,
                            Bu,          CUDA_R_16F, (int64_t)descA->mb,
                    HICMA_GEMM_SCALAR(compute16, beta, betah),  C,           c16? CUDA_R_16F: CUDA_R_32F, (int64_t)descA->mb,
                    compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

        } else {
            /* tmp_mbr = tmp_rr * trans(Bu) */
            alpha = 1.0f;
            beta = 0.0f;
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    (int64_t)Arank, (int64_t)descA->mb, (int64_t)Brank,
                    HICMA_GEMM_SCALAR(compute16, alpha, alphah), buffer_rr,   CUDA_R_16F, (int64_t)Arank,
                            Bu,          CUDA_R_16F, (int64_t)descA->mb,
                    HICMA_GEMM_SCALAR(compute16, beta, betah),  buffer_mbr,  CUDA_R_16F, (int64_t)Arank,
                    compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );

            /* C = C - Au * tmp_mbr */
            alpha = -1.0f;
            beta = 1.0f;
            HICMA_CUBLAS( cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int64_t)descA->mb, (int64_t)descA->mb, (int64_t)Arank,
                    HICMA_GEMM_SCALAR(compute16, alpha, alphah), Au,          CUDA_R_16F, (int64_t)descA->mb,
                            buffer_mbr,  CUDA_R_16F, (int64_t)Arank,
                    HICMA_GEMM_SCALAR(compute16, beta, betah),  C,           c16? CUDA_R_16F: CUDA_R_32F, (int64_t)descA->mb,
                    compute16? CUBLAS_COMPUTE_16F: CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) );
        }

        /* After last local GEMM convert C from half to single */
        if( n-1 == k && c16 ) {
            /* Convert datatype */
            hicma_parsec_count_datatype_conversion(params_tlr, counter_id);
            /* in place, single pass */
            HICMA_OMNICAST( omnicast_gpu_convert_inplace(OMNICAST_FP16, OMNICAST_FP32, C,
                    (size_t)(descA->mb) * (descA->nb), NULL, cuda_stream->cuda_stream) );
        }
    }

}


#endif

/**
 * @brief Calculate matrix norm for a tile based on datatype
 * 
 * This function calculates the norm of a matrix tile based on the specified datatype.
 * It supports both row-major and column-major memory layouts.
 * 
 * @param[in] data Pointer to the matrix tile data
 * @param[in] tempmm Number of rows in the tile
 * @param[in] tempnn Number of columns in the tile
 * @param[in] lda Leading dimension
 * @param[in] datatype_str String representation of the datatype
 * @param[in] is_row_major true for row-major layout, false for column-major layout
 * @param[in] is_lower true if lower triangular, false otherwise
 * @param[in] is_upper true if upper triangular, false otherwise
 * @param[in] is_diagonal true if diagonal tile (m == n), false otherwise
 * 
 * @return The calculated norm value
 */
double hicma_parsec_core_matrix_norm_get(const void *data, int tempmm, int tempnn, int lda, 
                                        const char *datatype_str, bool is_row_major,
                                        bool is_lower, bool is_upper, bool is_diagonal) {
    if (data == NULL || datatype_str == NULL) {
        fprintf(stderr, "Error: NULL pointer passed to hicma_parsec_core_matrix_norm_get\n");
        return 0.0;
    }
    
    if (tempmm <= 0 || tempnn <= 0 || lda <= 0) {
        fprintf(stderr, "Error: Invalid dimensions in hicma_parsec_core_matrix_norm_get: tempmm=%d, tempnn=%d, lda=%d\n", tempmm, tempnn, lda);
        return 0.0;
    }
    
    double norm_squared = 0.0;
    
    // Floating point types
    if (strcmp(datatype_str, "double") == 0 || strcmp(datatype_str, "d") == 0) {
        const double *matrix_data = (const double *)data;
        if (is_diagonal && is_lower) {
            // Lower triangular diagonal tile
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    double current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += current_value * current_value;
                }
            }
        } else if (is_diagonal && is_upper) {
            // Upper triangular diagonal tile
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    double current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += current_value * current_value;
                }
            }
        } else {
            // Full tile
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    double current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += current_value * current_value;
                }
            }
        }
    }
    else if (strcmp(datatype_str, "float") == 0 || strcmp(datatype_str, "single") == 0 || strcmp(datatype_str, "s") == 0) {
        const float *matrix_data = (const float *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    float current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    float current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    float current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    // Signed integer types
    else if (strcmp(datatype_str, "int8") == 0 || strcmp(datatype_str, "i8") == 0) {
        const int8_t *matrix_data = (const int8_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    int8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    int8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    int8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "int16") == 0 || strcmp(datatype_str, "i16") == 0) {
        const int16_t *matrix_data = (const int16_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    int16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    int16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    int16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "int32") == 0 || strcmp(datatype_str, "int") == 0 || 
             strcmp(datatype_str, "i32") == 0 || strcmp(datatype_str, "i") == 0) {
        const int *matrix_data = (const int *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "int64") == 0 || strcmp(datatype_str, "i64") == 0) {
        const int64_t *matrix_data = (const int64_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    int64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    int64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    int64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    // Unsigned integer types
    else if (strcmp(datatype_str, "uint8") == 0 || strcmp(datatype_str, "u8") == 0) {
        const uint8_t *matrix_data = (const uint8_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "uint16") == 0 || strcmp(datatype_str, "u16") == 0) {
        const uint16_t *matrix_data = (const uint16_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "uint32") == 0 || strcmp(datatype_str, "uint") == 0 || 
             strcmp(datatype_str, "u32") == 0 || strcmp(datatype_str, "u") == 0) {
        const unsigned int *matrix_data = (const unsigned int *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    unsigned int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    unsigned int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    unsigned int current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else if (strcmp(datatype_str, "uint64") == 0 || strcmp(datatype_str, "u64") == 0) {
        const uint64_t *matrix_data = (const uint64_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    uint64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    uint64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    uint64_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    // Half precision
    else if (strcmp(datatype_str, "half") == 0 || strcmp(datatype_str, "fp16") == 0 || strcmp(datatype_str, "h") == 0) {
        const uint16_t *matrix_data = (const uint16_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    uint16_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    // FP8, FP4, INT4, 1bit representations
    else if (strcmp(datatype_str, "fp8") == 0 || strcmp(datatype_str, "fp4") == 0 || 
             strcmp(datatype_str, "int4") == 0 || strcmp(datatype_str, "1bit") == 0) {
        const uint8_t *matrix_data = (const uint8_t *)data;
        if (is_diagonal && is_lower) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = j; i < tempmm; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else if (is_diagonal && is_upper) {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i <= j; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        } else {
            for (int j = 0; j < tempnn; j++) {
                for (int i = 0; i < tempmm; i++) {
                    uint8_t current_value = is_row_major ? matrix_data[i * lda + j] : matrix_data[j * lda + i];
                    norm_squared += (double)(current_value * current_value);
                }
            }
        }
    }
    else {
        fprintf(stderr, "Error: Unknown datatype '%s' in hicma_parsec_core_matrix_norm_get\n", datatype_str);
        return 0.0;
    }
    
    return norm_squared;
}
