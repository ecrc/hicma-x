/**
 * @copyright (c) 2023-2025     Saint Louis University (SLU)
 * @copyright (c) 2023-2025     Massachusetts Institute of Technology (MIT)
 * @copyright (c) 2023-2025     Nvidia Corporation
 * @copyright (c) 2018-2025     King Abdullah University of Science and Technology (KAUST)
 * @copyright (c) 2018-2023     The University of Tennessee and The University of Tennessee Research Foundation
 *                              All rights reserved.
 **/

#include "hicma_parsec.h"
#include "hicma_parsec_sparse_analysis.h"

#ifdef PARSEC_HAVE_UNISTD_H
#include <unistd.h>
#endif
#ifdef PARSEC_HAVE_LIMITS_H
#include <limits.h>
#endif
#if defined(PARSEC_HAVE_GETOPT_H)
#include <getopt.h>
#endif  /* defined(PARSEC_HAVE_GETOPT_H) */

#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <ctype.h>
/* after hicma_parsec.h, which defines _GNU_SOURCE: xmmintrin.h includes
 * stdlib.h, and included first it hid strdup and asprintf */
#if defined(__SSE2__)
#include <xmmintrin.h>   /* _mm_getcsr, _mm_setcsr: --flush_subnormals */
#endif

#ifdef GSL
#include <gsl/gsl_errno.h>
#endif
#if defined(PARSEC_HAVE_HWLOC)
#include <hwloc.h>
#endif
#if defined(PARSEC_HAVE_MPI) && defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>  /* MPIX_Query_rocm_support, MPIX_Query_cuda_support */
#endif

#if defined(PARSEC_MPI_IS_GPU_AWARE)
/* Whether the MPI library reads GPU memory of this build's kind: 1 or 0 when
 * it says (Open MPI's extensions, MPICH 4), -1 when it cannot be asked. */
static int hicma_parsec_mpi_reads_gpu_memory(void)
{
#if defined(OPEN_MPI) && OPEN_MPI
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(OMPI_HAVE_MPI_EXT_ROCM) && OMPI_HAVE_MPI_EXT_ROCM
    return MPIX_Query_rocm_support();
#elif defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    return MPIX_Query_cuda_support();
#endif
#elif defined(MPIX_GPU_SUPPORT_HIP) || defined(MPIX_GPU_SUPPORT_CUDA)
    int supported = 0;
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(MPIX_GPU_SUPPORT_HIP)
    if( MPI_SUCCESS == MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &supported) ) return supported;
#elif defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(MPIX_GPU_SUPPORT_CUDA)
    if( MPI_SUCCESS == MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &supported) ) return supported;
#endif
#endif
    return -1;
}
#endif

/*******************************
 * Global Variables and Constants *
 *******************************/

/**
 * @brief Global timing variables for performance measurement
 * 
 * These variables track execution time for different phases of the computation:
 * - time_elapsed: Total computation time including all phases (generation, factorization, etc.)
 * - sync_time_elapsed: Time spent in synchronization operations and communication overhead
 * 
 * These are used for performance analysis and benchmarking of the HICMA algorithms.
 * The timing is typically measured using high-resolution timers and accumulated
 * across multiple runs for statistical accuracy.
 */
double time_elapsed = 0.0;
double sync_time_elapsed = 0.0;

/**
 * @brief Array of problem type identifiers for HICMA test matrices
 * 
 * This array maps problem type indices to their string representations.
 * Each string corresponds to a specific kernel or problem type that can be
 * used in HICMA computations. These problem types represent different
 * mathematical kernels commonly used in scientific computing applications.
 * 
 * The array is indexed by the kind_of_problem parameter and used for:
 * - Matrix generation with specific mathematical properties
 * - Benchmarking different kernel types
 * - Validation of algorithms across various problem domains
 */
char* str_problem[NB_PROBLEM]={
"randtlr",                           /* Random TLR (Tile Low-Rank) matrix for general testing */
"ed-2d-sin",                         /* 2D exponential decay with sine function */
"st-2d-sqexp",                       /* 2D space-time squared exponential kernel */
"st-3d-sqexp",                       /* 3D space-time squared exponential kernel */
"st-3d-exp",                         /* 3D space-time exponential kernel */
"ed-3d-sin",                         /* 3D exponential decay with sine function */
"md-3d-virus",                       /* 3D molecular dynamics virus simulation */
"md-3d-cube",                        /* 3D molecular dynamics cube simulation */
"matern-2d",                         /* 2D Matern covariance kernel */
"space-time-matern-2d",              /* 2D space-time Matern kernel */
"space-time-matern-real-2d",         /* 2D space-time Matern real-valued kernel */
"space-time-matern-real-exageo-2d",  /* 2D space-time Matern real exageo kernel */
"matern-2d-real",                    /* 2D Matern real-valued kernel */
"matern-2d-real-exageo",             /* 2D Matern real exageo kernel */
"krr_random_gene",                   /* Kernel Ridge Regression random gene data */
"krr_gene"                           /* Kernel Ridge Regression gene data */
};

/**
 * @brief Global array for distributed analysis data
 * 
 * This array stores analysis data for each tile in the distributed computation.
 * It is used to track process IDs and other tile-specific information during
 * the sparse analysis phase of HICMA computations.
 * 
 * The array is allocated during the sparse analysis initialization and contains
 * metadata about each tile's distribution, including:
 * - Process ID assignments
 * - Tile ownership information
 * - Communication patterns
 * - Memory layout details
 */
DATATYPE_ANALYSIS *dist_array;

/**
 * @brief Configuration option structure for improved argument management
 * 
 * This structure defines a configuration option with its name, description,
 * data type, and target memory location for storing the parsed value.
 * It is used by the improved argument parsing system to provide a more
 * maintainable and extensible way to handle command-line options.
 * 
 * The structure supports different data types and provides a centralized
 * way to define all available options with their descriptions and targets.
 */
typedef struct {
    const char *name;        /**< Option name (e.g., "-N", "--matrix-size") */
    const char *description; /**< Human-readable description of the option */
    int type;                /**< Data type: 0=int, 1=double, 2=string, 3=flag */
    void *target;            /**< Pointer to variable where value will be stored */
} config_option_t;

/**
 * @brief Helper function to parse argument values
 * 
 * Parses a string argument and converts it to the appropriate data type,
 * storing the result in the target memory location. This function handles
 * type conversion with proper error checking and memory management.
 * 
 * @param arg String argument to parse (must not be NULL)
 * @param type Data type to convert to (0=int, 1=double, 2=string, 3=flag)
 * @param target Pointer to memory location where parsed value will be stored
 * @return 0 on success, -1 on parsing error or invalid type
 * 
 * @note For string types, the function handles memory allocation and deallocation
 * @note For flag types, the value is always set to 1 (true)
 * @note The function validates that the entire string was consumed during parsing
 */
static int parse_arg_value(const char *arg, int type, void *target) {
    char *endptr;
    
    switch(type) {
        case 0: // int - base 10, or base 16 with a 0x prefix (--tensor_gemm is documented in hex)
            *(int*)target = strtol(arg, &endptr,
                                   ('0' == arg[0] && ('x' == arg[1] || 'X' == arg[1])) ? 16 : 10);
            return (*endptr == '\0' && endptr != arg) ? 0 : -1;
        case 1: // double - parse as floating-point number
            *(double*)target = strtod(arg, &endptr);
            return (*endptr == '\0') ? 0 : -1;
        case 2: // string - duplicate the string
            if (*(char**)target) free(*(char**)target);
            *(char**)target = strdup(arg);
            return 0;
        case 3: // flag - set to 1 (true)
            *(int*)target = 1;
            return 0;
        default:
            return -1; // Invalid type
    }
}

/**
 * @brief Helper function to find option by name
 * 
 * Searches through an array of configuration options to find the one
 * with the specified name. This is used by the argument parser to
 * locate the appropriate option structure for a given command-line argument.
 * 
 * @param options Array of configuration options (must be NULL-terminated)
 * @param name Name of the option to find (case-sensitive)
 * @return Pointer to the matching option structure, or NULL if not found
 * 
 * @note The options array must be terminated with a NULL name entry
 * @note String comparison is case-sensitive
 */
/* --gemm_hp names, in hicma_gemm_hp_t order */
static const char *const hicma_gemm_hp_names[HICMA_GEMM_HP_COUNT] = {
    "fp16", "fp16_c16_acc16", "fp16_c16", "bf16", "bf16_c16"
};
/* --gemm_sp names, in hicma_gemm_sp_t order */
static const char *const hicma_gemm_sp_names[HICMA_GEMM_SP_COUNT] = { "fp32", "tf32", "bf16x9" };

const char *hicma_gemm_hp_name(hicma_gemm_hp_t t)
{
    return (t >= 0 && t < HICMA_GEMM_HP_COUNT) ? hicma_gemm_hp_names[t] : "?";
}

/* 0.1.0's --tensor_gemm bit of each type, the 0x1 (FP64) and 0x2 (FP32)
 * bits it also carried, and its TF32 bit */
static const int hicma_tensor_gemm_bits[HICMA_GEMM_HP_COUNT] = { 0x8, 0x10, 0x80, 0x20, 0x40 };
#define HICMA_TENSOR_GEMM_FP64_FP32 0x3
#define HICMA_TENSOR_GEMM_TF32      0x4

/* params->gemm_hp and gemm_sp from --tensor_gemm, then --gemm_hp and
 * --gemm_sp, which override its parts. NULL, or what is wrong with option
 * *opt, whose value is then in value (size n). */
static const char *hicma_gemm_types_set(hicma_parsec_params_t *params, const char **opt, char *value, size_t n)
{
    params->gemm_hp = HICMA_GEMM_HP_FP16;
    params->gemm_sp = HICMA_GEMM_SP_FP32;
    if( params->tensor_gemm >= 0 ) {
        const int hp_bits = params->tensor_gemm & ~(HICMA_TENSOR_GEMM_FP64_FP32 | HICMA_TENSOR_GEMM_TF32);
        int t = 0;
        while( t < HICMA_GEMM_HP_COUNT && hicma_tensor_gemm_bits[t] != hp_bits ) t++;
        *opt = "--tensor_gemm";
        snprintf(value, n, "0x%x", params->tensor_gemm);
        if( HICMA_GEMM_HP_COUNT == t )
            return "give exactly one FP16 GEMM variant (0x8, 0x10, 0x20, 0x40 or 0x80), optionally with 0x4 (TF32); "
                   "or use --gemm_hp and --gemm_sp";
        params->gemm_hp = (hicma_gemm_hp_t)t;
        params->gemm_sp = (params->tensor_gemm & HICMA_TENSOR_GEMM_TF32) ? HICMA_GEMM_SP_TF32 : HICMA_GEMM_SP_FP32;
    }
    if( NULL != params->gemm_hp_arg ) {
        int t = 0;
        while( t < HICMA_GEMM_HP_COUNT && strcmp(params->gemm_hp_arg, hicma_gemm_hp_names[t]) ) t++;
        *opt = "--gemm_hp";
        snprintf(value, n, "%s", params->gemm_hp_arg);
        if( HICMA_GEMM_HP_COUNT == t )
            return "one of fp16, fp16_c16_acc16, fp16_c16, bf16 and bf16_c16";
        params->gemm_hp = (hicma_gemm_hp_t)t;
    }
    if( NULL != params->gemm_sp_arg ) {
        *opt = "--gemm_sp";
        snprintf(value, n, "%s", params->gemm_sp_arg);
        int t = 0;
        while( t < HICMA_GEMM_SP_COUNT && strcmp(params->gemm_sp_arg, hicma_gemm_sp_names[t]) ) t++;
        if( HICMA_GEMM_SP_COUNT == t )
            return "fp32, tf32 or bf16x9";
#if !(defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 13)
        if( HICMA_GEMM_SP_BF16X9 == t )
            return "the FP32 emulation needs a CUDA build with cuBLAS 13 or newer";
#endif
        params->gemm_sp = (hicma_gemm_sp_t)t;
    }
    return NULL;
}

/* 0.1.0's --tensor_gemm value of the GEMM types in use, for the summary line */
static int hicma_tensor_gemm_mask(const hicma_parsec_params_t *params)
{
    return HICMA_TENSOR_GEMM_FP64_FP32 | (HICMA_GEMM_SP_TF32 == params->gemm_sp ? HICMA_TENSOR_GEMM_TF32 : 0)
           | hicma_tensor_gemm_bits[params->gemm_hp];
}

static config_option_t* find_option(config_option_t *options, const char *name) {
    for (int i = 0; options[i].name != NULL; i++) {
        if (strcmp(options[i].name, name) == 0) {
            return &options[i];
        }
    }
    return NULL;
}

/**
 * @brief Check if a string represents a valid negative number
 * 
 * This function determines if a string starting with '-' is a negative number
 * rather than an option flag. It checks if the string can be parsed as a valid
 * integer or floating-point number.
 * 
 * @param str String to check
 * @return 1 if the string is a valid negative number, 0 otherwise
 */
static int is_negative_number(const char *str) {
    if (str[0] != '-') {
        return 0;
    }
    
    // Check if it's a valid integer or floating-point number
    char *endptr;
    strtol(str, &endptr, 10);
    if (*endptr == '\0') {
        return 1; // Valid integer
    }
    
    strtod(str, &endptr);
    if (*endptr == '\0') {
        return 1; // Valid floating-point number
    }
    
    return 0; // Not a valid number
}

/**
 * @brief Improved command line argument parsing function
 * 
 * This function provides a more maintainable and extensible way to parse
 * command line arguments for HICMA. It uses a table-driven approach with
 * the config_option_t structure to define all available options.
 * 
 * The function handles:
 * - Long options with -- prefix
 * - Option-value pairs (--option=value or --option value)
 * - Flag options (--option without value)
 * - Help message generation
 * - Error handling and validation
 * 
 * @param argc Number of command line arguments
 * @param argv Array of command line argument strings
 * @param params Pointer to HICMA parameters structure to populate
 * @return 0 on success, -1 on parsing error
 * 
 * @note This function skips PaRSEC/MPI specific arguments
 * @note Help is displayed and program exits if --help is requested
 */
static int parse_arguments_parsing(int argc, char **argv, hicma_parsec_params_t *params) {
    config_option_t options[] = {
        // PaRSEC specific options
        {"cores", "Number of compute threads per process (default: number of physical cores)", 0, &params->cores},
        {"gpus", "Number of GPUs per process (default: 0, CPU only)", 0, &params->gpus},
        {"P", "Rows (P) in the PxQ process grid (default: the squarest grid, P >= Q)", 0, &params->P},
        {"Q", "Columns (Q) in the PxQ process grid (default: NP/P)", 0, &params->Q},
        {"grid_rows", "Same as --P", 0, &params->P},
        {"grid_cols", "Same as --Q", 0, &params->Q},
        {"KP", "Block rows (KP) in the PxQ process grid (default: 1)", 0, &params->KP},
        {"KQ", "Block columns (KQ) in the PxQ process grid (default: 1)", 0, &params->KQ},
        {"M", "Row dimension (M) of the matrices; must equal N (default: N)", 0, &params->M},
        {"N", "Column dimension (N) of the matrices (default: 2048)", 0, &params->N},
        {"K", "Columns (K) of B in the TRMM (default: N)", 0, &params->K},
        {"MB", "Row tile size; must equal NB (default: NB)", 0, &params->MB},
        {"NB", "Tile size (default: 2048)", 0, &params->NB},
        {"KB", "Tile size along K; must equal NB (default: NB)", 0, &params->KB},
        {"check", "Verify the results (--check, or --check 0|1)", 3, &params->check},
        {"check_tol", "Residual bound ||LL^T-A||_F/||A||_F accepted by --check (default: fixedacc)", 1, &params->check_tol},
        {"verbose", "Extra verbose output: 1=normal, >1=more verbose about decisions", 0, &params->verbose},
        {"help", "Show this help message", 3, NULL},
        
        // HiCMA options
        {"fixedrank", "Fixed rank threshold used in recompression stage of HCORE_GEMM", 0, &params->fixedrk},
        {"fixedacc", "Fixed accuracy threshold used in recompression stage of HCORE_GEMM", 1, &params->fixedacc},
        {"maxrank", "Maxrank limit used in creation of descriptors", 0, &params->maxrank},
        {"genmaxrank", "Maxrank limit used in generation", 0, &params->genmaxrank},
        {"compmaxrank", "Maxrank limit used in allocation of buffers for HiCMA_dpotrf operation", 0, &params->compmaxrank},
        {"adddiag", "Add this number to diagonal elements to make the matrix positive definite", 1, &params->add_diag},
        {"lookahead", "Set lookahead, from -1 to NT-1; default -1, will set to auto_tuned band_size_dense", 0, &params->lookahead},
        {"trmm_window", "TRMM soft A-panel lookahead: -1=auto (default: unbounded on one process, 4*max(P,Q) distributed), 0=unbounded, positive=explicit lookahead", 0, &params->trmm_window},
        {"kind_of_problem", "Problem type", 0, &params->kind_of_problem},
        {"send_full_tile", "Send full tile instead of compressed", 0, &params->send_full_tile},
        {"auto_band", "Auto select the most suitable band size", 0, &params->auto_band},
        {"sparse", "Sparse mode: 0=no sparse, 1=band distribution, 2=diamond-shaped distribution", 0, &params->sparse},
        {"band_dense_dp", "Dense band double precision", 0, &params->band_size_dense_dp},
        {"band_dense_sp", "Dense band single precision", 0, &params->band_size_dense_sp},
        {"band_dense_hp", "Dense band half precision", 0, &params->band_size_dense_hp},
        {"band_dense", "Dense band size in tiles (default: NT, every tile dense; 1: only the diagonal dense, the other tiles low-rank)", 0, &params->band_size_dense},
        {"band_low_rank_dp", "Low rank band double precision", 0, &params->band_size_low_rank_dp},
        {"band_dist", "If 0: normal two_dim_block_cyclic; if >0: with band distribution", 0, &params->band_size_dist},
        {"band_p", "Row process grid on band, default 1", 0, &params->band_p},
        {"adaptive_decision", "0: disabled; ~0: adaptive_decision of each tile's format using norm approach", 0, &params->adaptive_decision},
        {"adaptive_decision_runtime", "0: disabled; ~0: adaptive_decision of each tile's format using norm approach during runtime", 0, &params->adaptive_decision_runtime},
        {"decision_fill", "Static adaptive decisions (kinds 8, 9): 1 raise each tile to the precision of its strongest update, so tiles that receive fill-in are not left in the lowest precision; 0 (default): norm rule only", 0, &params->decision_fill},
        {"adaptive_memory", "0: memory allocated once; 1: memory reallocated per tile after precision decision", 0, &params->adaptive_memory},
        {"promotion_pool", "With --adaptive_decision_runtime 1, --adaptive_memory 1 and GPUs: FP64-sized pinned host buffers ready before the factorization for the tiles stored in FP32 that a GEMM promotes to FP64, instead of one allocation per promotion during it (milliseconds each, on the thread that drives the GPU): the FP64 buffers that the conversion to FP32 would free, topped up by allocations if they are not enough; the unused ones are freed after the factorization. -1 (default): as many as the host memory saved by the process's tiles stored in FP32 (half of these tiles), so the process peak, at the matrix generation, does not grow; 0: off; > 0: that many per process (at most one per tile stored in FP32); each one beyond the auto size raises the peak by one FP64 tile", 0, &params->promotion_pool},
        {"fp8", "FP8 GEMMs in kinds 8, 9 and 10: 1 (default) use them when every GPU has compute capability >= 8.9; 0: never (those tiles use HP)", 0, &params->fp8},
        {"fp8_scaling", "FP8 GEMMs: 1 (default) scale each operand tile by a power of two from its max entry; 0: unscaled", 0, &params->fp8_scaling},
        {"mx_format", "Format of the GEMMs of the FP8 tier in kinds 8, 9 and 10: none (default, FP8 E4M3 scaled per tile), mxfp8 (OCP MX: blocks of 32 with a power-of-two scale) or nvfp4 (E2M1 in blocks of 16 with an FP8 scale, and a scale per tile). Needs compute capability 10.0 and CUDA 12.9 or newer", 2, &params->mx_format_name},
        {"operand_cache", "GEMM operand tiles kept converted to the GEMM precision for reuse. GPU GEMMs: FP8, FP16/BF16, FP32 per GPU; -1 (default): up to 2*NT tiles per precision, each at most 5% of the GPU memory PaRSEC manages, taken when needed. CPU GEMMs of kind 10 with runtime decisions (processes without GPUs): FP32 copies of the FP64 panel tiles in host memory, each freed after the last GEMM of the process that reads it; -1 (default): up to a quarter of the process's panel tiles (at least 2*NT), taken when needed. 0: off (convert per GEMM); > 0: up to that many tiles per precision (GPU) or in all (host)", 0, &params->operand_cache},
        {"flush_subnormals", "CPU threads: 1 (default) flush subnormal results to zero and read subnormal inputs as zero (FTZ/DAZ on x86-64, FZ on AArch64) while HiCMA-X runs: low-precision BLAS on tiles with tiny entries no longer pays for subnormal arithmetic (2.0-2.5x for the mixed-precision kinds on a Broadwell CPU); 0: IEEE subnormals. GPU kernels and OmniCast conversions are not affected", 0, &params->flush_subnormals},
        {"arena_pinned_memory", "PaRSEC's arena buffers (received and temporary tiles) in pinned host memory: 1 on, 0 off; default: on in HIP processes with two or more GPUs (needed there), off otherwise (on CUDA it made two processes sharing a GPU 6% slower)", 3, &params->arena_pinned_memory},
        {"shape_auto", "Buffers of the tiles that GEMM, SYRK and TRMM tasks receive from other processes and only read: 1 (default) the size of the message ([shape = AUTO] in the JDFs), 0 the size of the declared tile type (maxrank for a low-rank tile). Results do not depend on it", 0, &params->shape_auto},
        {"adaptive_maxrank", "In -D 6, adaptively set the maxrank used in Cholesky based on the generation", 0, &params->adaptive_maxrank},
        {"kind_of_cholesky", "Cholesky type", 0, &params->kind_of_cholesky},
        {"mesh_file", "Path to mesh file", 2, &params->mesh_file},
        {"rbf_kernel", "Type of RBF basis function (0:Gaussian, 1:Expon, 2:InvQUAD, 3:InvMQUAD, 4:Maternc1, 5:Maternc2, 6:TPS, 7:CTPS, 8:Wendland)", 0, &params->rbf_kernel},
        {"radius", "Radius of influential nodes", 1, &params->radius},
        {"order", "No, Morton, or Hilbert ordering (0, 1, or 2, respectively)", 0, &params->order},
        {"density", "Density of sphere packing for rbf application. Use -1 for random distribution", 1, &params->density},
        {"gemm_hp", "GPU GEMMs of the 16-bit tiles: fp16 (FP16 A and B, FP32 C and accumulation; default), fp16_c16_acc16 (FP16 A, B and C, FP16 accumulation), bf16 (BF16 A and B, FP32 C and accumulation), bf16_c16 (BF16 A, B and C, FP32 accumulation), fp16_c16 (FP16 A, B and C, FP32 accumulation; TRMM only)", 2, &params->gemm_hp_arg},
        {"gemm_sp", "GPU GEMMs of the FP32 tiles: fp32 (default), tf32 (NVIDIA tensor cores, operands rounded to TF32) or bf16x9 (FP32 emulated on NVIDIA tensor cores with three BF16 values per operand: an FP32 result, faster; cuBLAS 13 or newer)", 2, &params->gemm_sp_arg},
        {"tensor_gemm", "0.1.0's bitmask for both: one of 0x8 (fp16), 0x10 (fp16_c16_acc16), 0x20 (bf16), 0x40 (bf16_c16) and 0x80 (fp16_c16), plus 0x4 for tf32; 0x1 and 0x2 are accepted and ignored. --gemm_hp and --gemm_sp override its parts", 0, &params->tensor_gemm},
        {"datatype_convert", "Convert datatype: 0=receiver convert always, 1=sender convert always (only in DENSE_MP_BAND), 2=adaptive", 0, &params->datatype_convert},
        {"band_size_termination", "--auto_band on CPUs: widen the dense band while the TLR operations of the next band times this factor exceed the dense ones (default 0.67); with GPUs the factor comes from the GPU/CPU performance model and this value is ignored", 1, &params->band_size_auto_tuning_termination},
        {"left_looking", "Modified left-looking Cholesky (row)", 0, &params->left_looking},
        {"enable_stochastic_rounding", "Stochastic rounding for the down-conversions (0 or 1); not in kinds 8, 9 and 10", 0, &params->enable_stochastic_rounding},
        {"nruns", "Number of Cholesky runs (default: 1); more than one needs the dense layout without --check, --auto_band, --adaptive_memory or --sparse", 0, &params->nruns},
        {"accumulation_fp32", "TRMM: store the FP16 tiles of B in FP32 and accumulate their GEMMs in FP32 (0 or 1)", 0, &params->accumulation_fp32},
        {"energy", "Read the GPU, CPU package and DRAM energy counters around every Cholesky and print the ENERGY(J) line: 1 on, 0 off (the R-LO energy columns are then -1); default: off, or on with HICMA_ENERGY=1 in the environment. Rank 0's value is used everywhere", 3, &params->energy_enabled},
        
        // Kernel parameters
        {"time_slots", "Time slots in kernels", 0, &params->time_slots},
        {"sigma", "Sigma in kernels", 1, &params->sigma},
        {"beta", "Beta in kernels", 1, &params->beta},
        {"nu", "Nu in kernels", 1, &params->nu},
        {"beta_time", "Beta time in kernels", 1, &params->beta_time},
        {"nu_time", "Nu time in kernels", 1, &params->nu_time},
        {"nonsep_param", "Nonsep param in kernels", 1, &params->nonsep_param},
        {"noise", "Noise in kernels", 1, &params->noise},
        
        // Special cases
        {"HNB", "Inner NB used for recursive algorithms (default: 300)", 0, &params->HNB},
        {"nsnp", "Number of SNPs (number of snps for each individual)", 0, &params->nsnp},
        
        {"numobj", "Number of objects (number of viruses within a population)", 0, &params->numobj},
        {"latitude", "Latitude parameter for climate modeling", 0, &params->latitude},
        {"wavek", "Wave number for electrodynamics problem", 1, &params->wave_k},
        {"pheno_file", "Phenotype file path", 2, &params->pheno_file},
        {"rhs", "Right-hand side vector", 0, &params->RHS},
        
        {NULL, NULL, 0, NULL} // End marker
    };
    
    int help_requested = 0;
    
    // First pass: handle help and special cases
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            help_requested = 1;
            break;
        }
    }
    
    if (help_requested) {
        printf("HiCMA PaRSEC Options:\n");
        printf("Usage: %s [options]\n\n", argv[0]);
        printf("Options:\n");
        for (int i = 0; options[i].name != NULL; i++) {
            printf("  --%-20s %s\n", options[i].name, options[i].description);
        }
        
        printf("\nProblem Types (--kind_of_problem):\n");
        for (int i = 0; i < NB_PROBLEM; i++) {
            printf("  %-2d %s\n", i, str_problem[i]);
        }
        
        printf("\nCholesky Variants (--kind_of_cholesky):\n");
        printf("  %-2d DENSE_TLR_MP          - Dense TLR mixed precision (dense band + low-rank off-band)\n", DENSE_TLR_MP);
        printf("  %-2d DENSE_TLR_DP          - Dense TLR double precision (full double precision)\n", DENSE_TLR_DP);
        printf("  %-2d DENSE_MP_BAND         - Dense mixed precision band (mixed precision in band)\n", DENSE_MP_BAND);
        printf("  %-2d DENSE_SP_HP_BAND      - Dense single/half precision band (SP/HP in band)\n", DENSE_SP_HP_BAND);
        printf("  %-2d DENSE_MP_GPU          - Dense mixed precision GPU (GPU-accelerated mixed precision)\n", DENSE_MP_GPU);
        printf("  %-2d SPARSE_TLR_DP_GENERAL - Sparse TLR double precision general (sparse + low-rank)\n", SPARSE_TLR_DP_GENERAL);
        printf("  %-2d SPARSE_TLR_DP_BALANCE - Sparse TLR double precision balanced (workload-balanced sparse)\n", SPARSE_TLR_DP_BALANCE);
        printf("  %-2d DENSE_MP_GPU_FP8      - Dense mixed precision GPU FP8 (FP8 precision on GPU)\n", DENSE_MP_GPU_FP8);
        printf("  %-2d DENSE_MP_GPU_FP8_ADAPTIVE      - Dense mixed precision GPU FP8 adaptively during runtime (FP8 precision on GPU)\n", DENSE_MP_GPU_FP8_ADAPTIVE);
        printf("  %-2d DENSE_MP_GPU_FP8_SP   - Dense mixed precision GPU FP8 single (FP8 + SP on GPU)\n", DENSE_MP_GPU_FP8_SP);
        
        printf("\nSpecial options:\n");
        printf("  --help               Show this help message\n");
        printf("  --check [0|1]        Enable correctness check (--check alone means 1)\n");
        printf("  --verbose            Set verbosity level\n");
        fflush(stdout);
        /* Leave MPI cleanly: exit() before MPI_Finalize makes Open MPI report an abort and can drop the output */
        if( params->mpi_initialized_by_hicma ) MPI_Finalize();
        exit(0);
    }
    
    // Second pass: parse all arguments
    for (int i = 1; i < argc; i++) {
        char *arg = argv[i];
        const char *value = NULL;
        
        // Skip if it's a PaRSEC/MPI argument
        // TODO
        if (strncmp(arg, "--parsec", 8) == 0 || 
            strncmp(arg, "--mca", 5) == 0 ||
            strncmp(arg, "--bind-to", 9) == 0 ||
            strncmp(arg, "--map-by", 8) == 0 ||
            strncmp(arg, "--rank-by", 9) == 0 ||
            strncmp(arg, "--report-bindings", 17) == 0 ||
            strncmp(arg, "--display-map", 13) == 0 ||
            strncmp(arg, "--display-allocation", 20) == 0 ||
            strncmp(arg, "--display-devel-map", 19) == 0 ||
            strncmp(arg, "--display-devel-allocation", 26) == 0 ||
            strncmp(arg, "--display-topo", 14) == 0 ||
            strncmp(arg, "--display-cache", 15) == 0 ||
            strncmp(arg, "--display-partition", 19) == 0 ||
            strncmp(arg, "--display-reorder", 17) == 0 ||
            strncmp(arg, "--display-map", 13) == 0 ||
            strncmp(arg, "--display-allocation", 20) == 0 ||
            strncmp(arg, "--display-devel-map", 19) == 0 ||
            strncmp(arg, "--display-devel-allocation", 26) == 0 ||
            strncmp(arg, "--display-topo", 14) == 0 ||
            strncmp(arg, "--display-cache", 15) == 0 ||
            strncmp(arg, "--display-partition", 19) == 0 ||
            strncmp(arg, "--display-reorder", 17) == 0) {
            continue;
        }
        
        // Handle long options (--option=value or --option value)
        if (strncmp(arg, "--", 2) == 0) {
            // Special case: handle the "--" delimiter
            if (strcmp(arg, "--") == 0) {
                // Stop parsing HICMA arguments, let PaRSEC handle the rest
                break;
            }
            
            /* Copy the name instead of cutting "--opt=value" in place: argv
             * belongs to the caller (it may be read-only string literals of
             * an embedding application) and is printed and parsed again later */
            char option_name[128];
            const char *name_start = arg + 2;
            const char *equals = strchr(name_start, '=');
            size_t name_len = equals ? (size_t)(equals - name_start) : strlen(name_start);
            if( name_len >= sizeof(option_name) ) name_len = sizeof(option_name) - 1;
            memcpy(option_name, name_start, name_len);
            option_name[name_len] = '\0';
            
            if (equals) {
                value = equals + 1;
            } else if (i + 1 < argc && (argv[i + 1][0] != '-' || is_negative_number(argv[i + 1]))) {
                value = argv[i + 1];
                i++; // Skip next argument
            }
            
            config_option_t *opt = find_option(options, option_name);
            if (opt) {
                if (opt->type == 3) { // Flag: --opt sets 1, --opt 0|1 (or --opt=0|1) sets the value
                    if (parse_arg_value(value ? value : "1", 0, opt->target) != 0) {
                        fprintf(stderr, "Error: Invalid value '%s' for flag '--%s' (expected 0 or 1)\n",
                                value, option_name);
                        return -1;
                    }
                } else if (value) {
                    if (parse_arg_value(value, opt->type, opt->target) != 0) {
                        fprintf(stderr, "Error: Invalid value '%s' for option '--%s'\n", 
                                value, option_name);
                        return -1;
                    }
                } else {
                    fprintf(stderr, "Error: Option '--%s' requires a value\n", option_name);
                    return -1;
                }
            } else {
                fprintf(stderr, "Error: Unknown option '--%s'\n", option_name);
                return -1;
            }
        }
        // Handle short options (-o=value or -o value)
        else if (arg[0] == '-' && arg[1] != '-') {
            fprintf(stderr, "Error: Short options (like -%c) are no longer supported. Use --%s instead.\n", arg[1], arg + 1);
            return -1;
        }
    }
    
    return 0;
}

/*
 * Per-worker statistics counters (nb_gemms, nb_datatype_conversions).
 * Layout of one row: [0, cores) for CPU threads indexed by es->th_id, then
 * [cores, cores + gpus*PARSEC_GPU_MAX_STREAMS) for GPU execution streams
 * (see hicma_parsec_gpu_counter_id). CPU bodies can run in GPU builds too,
 * so both ranges must exist; giving each worker its own slot keeps the
 * increments race free without atomics.
 */
static void hicma_parsec_counters_allocate(hicma_parsec_params_t *params)
{
    params->counter_gpu_offset = params->cores;
    params->counter_stride = params->cores;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if(params->gpus > 0) {
        params->counter_stride += params->gpus * PARSEC_GPU_MAX_STREAMS;
    }
#endif

    params->nb_gemms = (uint64_t *)calloc((NB_DECISIONS+1)*params->counter_stride, sizeof(uint64_t));
    params->nb_datatype_conversions = (uint64_t *)calloc(params->counter_stride, sizeof(uint64_t));
}

/*
 * Allocate every per-core / per-GPU statistics array once, after
 * hicma_parsec_setup_parsec knows the real core count and the number of GPUs
 * PaRSEC actually enabled. hicma_parsec_free_memory frees them unconditionally
 * (free(NULL) is fine), so this must run exactly once per init.
 */
static void hicma_parsec_stats_allocate(hicma_parsec_params_t *params)
{
    int cores = params->cores;

    params->op_band = (unsigned long *)calloc(cores, sizeof(unsigned long));
    params->op_offband = (unsigned long *)calloc(cores, sizeof(unsigned long));
    params->op_path = (unsigned long *)calloc(cores, sizeof(unsigned long));
    params->op_offpath = (unsigned long *)calloc(cores, sizeof(unsigned long));

    params->gather_time = (double *)calloc(cores, sizeof(double));
    params->gather_time_tmp = (double *)calloc(cores, sizeof(double));
    params->kernel_time_cpu_count = cores;
    params->kernel_time_cpu = (double *)calloc(cores, sizeof(double));
    params->kernel_time_cpu_intervals = (hicma_kernel_time_interval_t **)calloc(cores, sizeof(hicma_kernel_time_interval_t *));
    /* Indexed by PaRSEC device_index: 0 = CPU, 1 = recursive, GPUs start at 2. */
    params->kernel_time_gpu_count = (params->gpus > 0) ? params->gpus + 2 : 0;
    params->kernel_time_gpu_event_count = params->kernel_time_gpu_count;
    if( params->kernel_time_gpu_count > 0 ) {
        params->kernel_time_gpu = (double *)calloc(params->kernel_time_gpu_count, sizeof(double));
        params->kernel_time_gpu_event = (double *)calloc(params->kernel_time_gpu_event_count, sizeof(double));
        params->kernel_time_gpu_intervals = (hicma_kernel_time_interval_t **)calloc(params->kernel_time_gpu_count, sizeof(hicma_kernel_time_interval_t *));
    }

    hicma_parsec_counters_allocate(params);

    /* POTRF info of every diagonal tile, written by the GPU kernels with an
     * asynchronous copy, so pinned when GPUs are used */
    params->info_gpu_pinned = 0;
    if( params->gpus > 0 ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        if( cudaSuccess == cudaMallocHost((void**)&params->info_gpu, params->NT * sizeof(int)) ) {
            params->info_gpu_pinned = 1;
            memset(params->info_gpu, 0, params->NT * sizeof(int));
        }
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        if( hipSuccess == hipHostMalloc((void **)&params->info_gpu, params->NT * sizeof(int), hipHostMallocDefault) ) {
            params->info_gpu_pinned = 1;
            memset(params->info_gpu, 0, params->NT * sizeof(int));
        }
#endif
    }
    if( !params->info_gpu_pinned ) {
        params->info_gpu = (int *)calloc( params->NT, sizeof(int) );
    }
}

static void hicma_parsec_free_kernel_time_intervals(hicma_kernel_time_interval_t **intervals, int count)
{
    int i;
    hicma_kernel_time_interval_t *interval, *next_interval;

    if(NULL == intervals) {
        return;
    }

    for(i = 0; i < count; i++) {
        interval = intervals[i];
        while(NULL != interval) {
            next_interval = interval->next;
            free(interval);
            interval = next_interval;
        }
    }
    free(intervals);
}

/**
 * @brief Parse command line arguments and initialize MPI
 * 
 * This function initializes MPI (if available), parses command line arguments,
 * and sets up the HICMA parameters structure with default values and parsed options.
 * It serves as the main entry point for argument processing and system initialization.
 * 
 * The function performs the following operations:
 * 1. Initialize MPI with thread support (if available)
 * 2. Set default parameter values for all HICMA options
 * 3. Parse command line arguments using the improved parser
 * 4. Validate and adjust parameters based on system capabilities
 * 5. Configure GPU settings and process grid
 * 
 * @param _argc Pointer to argument count (modified by MPI_Init_thread)
 * @param _argv Pointer to argument vector (modified by MPI_Init_thread)
 * @param params Pointer to HICMA parameters structure to initialize
 * 
 * @note This function may exit the program if critical parameters are missing
 * @note MPI initialization requires MPI_THREAD_MULTIPLE support
 */
void parse_arguments(int *_argc, char*** _argv, hicma_parsec_params_t *params)
{
    /* Every driver declares the parameter struct on the stack. Start from all
     * zeros so that fields without an explicit default below (file names,
     * statistics, timers) are not read or freed uninitialized. Callers must not
     * set fields before hicma_parsec_init(); climate_emulator_init sets its
     * overrides after it. */
    memset(params, 0, sizeof(*params));

    /* An application that embeds HiCMA-X may have no command line to pass
     * (argc 0, argv NULL): give MPI, PaRSEC and the executable-path logic a
     * program name instead of dereferencing argv[0]. */
    {
        static char hicma_program_name[] = "hicma_parsec";
        static char *hicma_default_argv[] = { hicma_program_name, NULL };
        if( *_argc < 1 || NULL == *_argv ) {
            *_argc = 1;
            *_argv = hicma_default_argv;
        }
    }

    // Default: assume we did not initialize MPI
    params->mpi_initialized_by_hicma = 0;
    // Initialize MPI with thread support if available
    // This enables multiple threads per process for better performance
#ifdef PARSEC_HAVE_MPI
    {
        int already_initialized = 0;
        MPI_Initialized(&already_initialized);
        if (!already_initialized) {
            int provided;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
            /* GPU runs allocate host tiles with hipHostMalloc or
             * cudaMallocHost, mappings of the GPU driver that Cray MPICH's
             * intra-node single copy (process_vm_readv) cannot read without
             * its GPU support: the first transfer of a multi-rank GPU run on
             * Frontier (HIP) aborted ("Bad address"). Use its copy through
             * shared memory then, unless the user chose a mode. No Cray system
             * with NVIDIA GPUs was tested. */
            {
                const char *mpich_gpu = getenv("MPICH_GPU_SUPPORT_ENABLED");
                char mpi_lib[MPI_MAX_LIBRARY_VERSION_STRING];
                int mpi_lib_len = 0;
                if( NULL == getenv("MPICH_SMP_SINGLE_COPY_MODE") && (NULL == mpich_gpu || 0 != strcmp(mpich_gpu, "1"))
                    && MPI_SUCCESS == MPI_Get_library_version(mpi_lib, &mpi_lib_len) && NULL != strstr(mpi_lib, "CRAY MPICH") ) {
                    setenv("MPICH_SMP_SINGLE_COPY_MODE", "NONE", 0);
                }
            }
#endif
            MPI_Init_thread(_argc, _argv, MPI_THREAD_MULTIPLE, &provided);
            params->mpi_initialized_by_hicma = 1;
        } else {
            params->mpi_initialized_by_hicma = 0;
        }
    }
    // Get MPI communicator information for process grid setup
    MPI_Comm_size(MPI_COMM_WORLD, &params->nodes);
    MPI_Comm_rank(MPI_COMM_WORLD, &params->rank);
#if defined(OMPI_MAJOR_VERSION) && OMPI_MAJOR_VERSION == 5
    /* Open MPI 5 / UCX can defer PMIx worker-address lookups until the
     * first send to a peer. On Vista these lookups intermittently fail
     * with PMIX_ERR_BAD_PARAM when first triggered by PaRSEC workers.
     * Connect every peer here, before starting those workers. A private
     * communicator keeps startup messages separate from caller traffic;
     * one byte ensures the transport actually establishes the endpoint.
     * This is P-1 rounds and builds all-to-all endpoints, which gets costly
     * at large scale where the workaround is not needed: set
     * HICMA_MPI_PRECONNECT=0 to skip it (rank 0's setting is used everywhere
     * so ranks cannot disagree and deadlock).
     */
    int mpi_preconnect = 1;
    if (params->nodes > 1) {
        const char *preconnect_env = getenv("HICMA_MPI_PRECONNECT");
        if (NULL != preconnect_env && 0 == strcmp(preconnect_env, "0")) {
            mpi_preconnect = 0;
        }
        MPI_Bcast(&mpi_preconnect, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    if (params->nodes > 1 && mpi_preconnect) {
        MPI_Comm startup_comm;
        unsigned char send_byte = 0, recv_byte;
        MPI_Comm_dup(MPI_COMM_WORLD, &startup_comm);
        for (int step = 1; step < params->nodes; ++step) {
            int destination = (params->rank + step) % params->nodes;
            int source = (params->rank - step + params->nodes) % params->nodes;
            MPI_Sendrecv(&send_byte, 1, MPI_BYTE, destination, 0,
                         &recv_byte, 1, MPI_BYTE, source, 0,
                         startup_comm, MPI_STATUS_IGNORE);
        }
        MPI_Barrier(startup_comm);
        MPI_Comm_free(&startup_comm);
    }
#endif
#else
    // Single process execution - no MPI available
    params->nodes = 1;
    params->rank = 0;
    params->mpi_initialized_by_hicma = 0;
#endif

    // Local variables for argument processing
    extern char **environ;
    int rc;
    int argc = *_argc;
    char **argv = *_argv;
    char *value;

    /* ===========================================
     * Set default parameter values
     * =========================================== */
    
    // Hardware configuration - these control resource utilization
    params->cores = -1;         // Number of cores per node (-1 = auto-detect from system)
    params->gpus  = 0;          // Number of GPUs to use (0 = CPU only, >0 enables GPU acceleration)
    params->fp8 = 1;                 // Use FP8 GEMMs where the GPUs support them (0=never)
    params->check_tol = -1.0;        // --check accepts residuals up to fixedacc unless set
    params->fp8_enabled = 0;         // Set in setup_parsec() from --fp8, the kind and the GPUs' compute capability
    params->kernel_time_cpu = NULL;
    params->kernel_time_gpu = NULL;
    params->kernel_time_gpu_event = NULL;
    params->kernel_time_cpu_intervals = NULL;
    params->kernel_time_gpu_intervals = NULL;
    params->kernel_time_cpu_count = 0;
    params->kernel_time_gpu_count = 0;
    params->kernel_time_gpu_event_count = 0;
    
    // Band size configuration for different precision types
    // Band size controls the width of the dense diagonal band in the matrix
    params->band_size_dense = INT_MAX;      // Band size for dense computation (INT_MAX = full matrix)
    params->band_size_dist = -1;            // Band size for distributed computation (defaults to band_size_dense)
    params->band_p = 1;                     // Row process grid size for band computation
    params->band_size_dense_dp = -1;        // Double precision band size (defaults to band_size_dense)
    params->band_size_dense_sp = -1;        // Single precision band size (defaults to band_size_dense)
    params->band_size_dense_hp = -1;        // Half precision band size (defaults to band_size_dense)
    params->band_size_low_rank_dp = -1;     // Low-rank double precision band size (defaults to NT)
    
    // Adaptive computation settings - control dynamic behavior
    params->adaptive_decision = 0;          // Disable adaptive tile format decision (0=disabled, >0=enabled)
    params->adaptive_decision_runtime = 0;  // Disable adaptive tile format decision during runtime (0=disabled, >0=enabled)
    params->decision_fill = 0;              // Static decisions: 1 raises tiles that receive fill-in (hicma_parsec_decision_fill_in)
    params->fp8_scaling = 1;                // Scale FP8 GEMM operands per tile (0=unscaled)
    params->mx_format_name = NULL;          // --mx_format (NULL = none)
    params->mx_format = HICMA_MX_NONE;      // Format of the FP8 tier: FP8 E4M3 scaled per tile
    params->lp_eps = EPS_FP8;               // Unit roundoff of the FP8 tier in the decisions
    params->mx_native = 0;                  // Set in setup_parsec(): block-scaled GEMMs
    params->fp8_send = 0;                   // Set in setup_parsec(): FP8-tier tiles sent as per-tile-scaled FP8
    params->operand_cache = -1;             // GPU and host operand caches: -1 auto, 0 off, > 0 tiles per cache
    params->operand_cache_epoch = 0;
    params->host_operand_cache = NULL;      // created by the first kind 10 runtime factorization without GPUs
    params->flush_subnormals = 1;           // CPU threads flush subnormals (FTZ/DAZ) while HiCMA-X runs
    params->fp_env_changed = 0;
    params->fp_env_saved = 0;
    // TODO: Need to test the overhead and restructure memory allocation strategy
    params->adaptive_memory = 0;            // Enable adaptive memory allocation per tile (1=enabled, 0=disabled)
    params->promotion_pool = -1;            // FP64 promotion buffers allocated before the factorization: -1 auto, 0 off
    params->shape_auto = 1;                  // Received operand tiles: buffers of the size sent
    params->arena_pinned_memory = -1;        // Pinned arena buffers: -1 automatic (hicma_parsec_setup_parsec)
    params->lookahead = -1;                 // Lookahead depth (auto-tuned based on band_size_dense)
    params->trmm_window = -1;               // TRMM soft A-panel lookahead (-1 = topology-aware automatic value)
    
    // Problem configuration - define the computational problem
    params->kind_of_problem = 2;            // Default: statistics-2d-sqexp problem (see str_problem array)
    params->send_full_tile  = 0;            // Disable full tile sending (0=compressed, 1=full tiles)
    params->HNB = 300;                      // Subtile size for recursive algorithms (inner block size)
    params->auto_band = 0;                  // Disable automatic band size tuning (0=manual, 1=auto)
    params->dense_contiguous = 0;           // Set by hicma_parsec_data_init (hicma_parsec_matrix_A)
    params->reorder_gemm = 0;               // Disable GEMM reordering (0=disabled, 1=enabled)
    params->kind_of_cholesky = DENSE_MP_GPU; // Default Cholesky type: Dense Mixed Precision
    
    // Matrix dimensions (must be set by user via command line)
    params->P = 0;                          // Row process grid (auto-set to number of nodes if 0)
    params->Q = 0;                          // Column process grid (nodes / P if 0)
    params->KP = 1;                         // Row block cyclic 1
    params->KQ = 1;                         // Column block cyclic 1
    params->M = 0;                          // Matrix size M (must be specified, defaults to N if not set)
    params->N = 0;                          // Matrix size N (must be specified, typically square matrices)
    params->K = 0;                          // Matrix size K (must be specified, defaults to N if not set)
    params->MB = 0;                         // Tile size (must be specified, affects memory usage and performance)
    params->NB = 0;                         // Tile size (must be specified, affects memory usage and performance)
    params->KB = 0;                         // Tile size (must be specified, affects memory usage and performance)
    params->RHS = 1;                        // Number of right-hand side vectors (for linear systems)
    
    // Algorithm parameters - control numerical behavior and accuracy
    params->verbose = 0;                    // Disable verbose output (0=quiet, >0=increasing verbosity)
    params->add_diag = 0.0;                 // Diagonal regularization term (adds to diagonal for numerical stability)
    params->wave_k = 50;                    // Wave number for synthetic 2D applications (electrodynamics)
    params->fixedacc = 1.0e-8;              // Fixed accuracy threshold (yields ~1.0e-9 accuracy in practice)
    params->maxrank = 0;                    // Maximum rank (auto-set to tile_size/2 if 0)
    params->genmaxrank = 0;                 // Maximum rank for generation (defaults to IPARAM_MAX_RANK)
    params->compmaxrank = 0;                // Maximum rank for computation (defaults to IPARAM_MAX_RANK)
    params->density = 0.0;                  // Matrix density (0.0 = dense, >0 = sparse with given density)
    params->sparse = NOT_SPARSE;            // NOT_SPARSE, SPARSE_NORMAL or SPARSE_BALANCE
    params->adaptive_maxrank = 0;           // Disable adaptive maximum rank (0=disabled, >0=enabled)
    
    // GPU and tensor computation settings - control GPU acceleration
    params->gemm_hp = HICMA_GEMM_HP_FP16;   // GPU GEMMs of the 16-bit tiles (--gemm_hp)
    params->gemm_sp = HICMA_GEMM_SP_FP32;   // GPU GEMMs of the FP32 tiles in FP32 (--gemm_sp)
    params->gemm_hp_arg = NULL;
    params->gemm_sp_arg = NULL;
    params->tensor_gemm = -1;               // --tensor_gemm (0.1.0), unset
    params->datatype_convert = 0;           // Disable datatype conversion on sender side (0=receiver, 1=sender, 2=adaptive)
    params->fixedrk = 0;                    // Disable fixed rank computation (0=adaptive, >0=fixed rank)
    params->band_size_auto_tuning_termination = FLUCTUATION; // Auto-tuning termination criterion
    
    // Validation and execution settings - control testing and execution
    params->check = 0;                      // Disable correctness checking (0=disabled, 1=enabled)
    params->left_looking = 0;               // Disable left-looking Cholesky (0=right-looking, 1=left-looking)
    params->enable_stochastic_rounding = 0; // Disable stochastic rounding by default
    params->nruns = 1;                      // Number of execution runs (for performance measurement) 
    params->accumulation_fp32 = 0;          // False
    {   /* Energy counters (hicma_parsec_energy.c): off unless HICMA_ENERGY=1; --energy overrides */
        const char *energy_env = getenv("HICMA_ENERGY");
        params->energy_enabled = (NULL != energy_env && 0 == strcmp(energy_env, "1"));
    }

    /* ===========================================
     * Kernel-specific parameters
     * =========================================== */
    
    // 2D Matern space-time kernel parameters - control kernel function behavior
    params->time_slots = 1;                 // Number of time slots (for space-time kernels)
    params->sigma = 1.0;                    // Standard deviation parameter (controls kernel width)
    params->beta = 0.03;                    // Spatial correlation parameter (controls spatial decay)
    params->nu = 1.0;                       // Smoothness parameter (controls kernel smoothness)
    params->beta_time = 1.0;                // Temporal correlation parameter (controls temporal decay)
    params->nu_time = 0.5;                  // Temporal smoothness parameter (controls temporal smoothness)
    params->nonsep_param = 0.5;             // Non-separability parameter (controls space-time coupling)
    
    // Object and location parameters - for specific problem types
    params->numobj = 0;                     // Number of objects (IPARAM_NUMOBJ, for molecular dynamics)
    params->latitude = 0;                   // Latitude coordinate (for climate modeling applications)
    
    // Noise and regularization - control numerical stability
    params->noise = 0.1;                    // Noise level in kernel computation (adds numerical noise)
    
    // File I/O - external data sources
    params->mesh_file = NULL;               // Mesh file path (initialized to NULL, used for mesh-based problems)

    /* Parse arguments using improved parser */
    if (parse_arguments_parsing(argc, argv, params) != 0) {
        if (params->rank == 0) {
            fprintf(stderr, "Error parsing arguments\n");
        }
        exit(1);
    }

    /* GPU GEMM types (hicma_parsec_internal.h), for every driver;
     * hicma_parsec_params_check refuses what the chosen Cholesky lacks */
    {
        const char *opt = NULL;
        char value[64];
        const char *error = hicma_gemm_types_set(params, &opt, value, sizeof(value));
        if( NULL != error ) {
            if( 0 == params->rank )
                fprintf(stderr, RED "%s %s: %s\n" RESET, opt, value, error);
            exit(1);
        }
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        /* AMD GPUs have no TF32: the FP32 GEMMs stay in FP32 (bf16x9 is
         * refused above: it needs cuBLAS 13) */
        if( HICMA_GEMM_SP_TF32 == params->gemm_sp ) {
            if( params->gpus > 0 && 0 == params->rank )
                fprintf(stderr, YEL "TF32 is not available on HIP: FP32 tiles use FP32 GEMMs\n" RESET);
            params->gemm_sp = HICMA_GEMM_SP_FP32;
        }
#endif
    }

    // Set verbose flag for rank 0 only (avoid duplicate output in parallel execution)
    int verbose = params->rank ? 0 : params->verbose;

    /* GPU Configuration - setup GPU acceleration if requested */
    if(params->gpus < 0) params->gpus = 0;  // Ensure non-negative GPU count

    // Configure PaRSEC GPU environment variables
    rc = asprintf(&value, "%d", params->gpus);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    parsec_setenv_mca_param( "device_cuda_enabled", value, &environ );
#endif

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    parsec_setenv_mca_param( "device_hip_enabled", value, &environ );
#endif
    free(value);

    // Enable GPU debugging output if verbose mode is enabled
    if(params->gpus > 0 && params->verbose > 5) {
        parsec_setenv_mca_param( "device_show_capabilities", "1", &environ );
        parsec_setenv_mca_param( "device_show_statistics", "1", &environ );
    }

    /* Process Grid Validation and Setup */
    // --P alone: Q = NP/P, as documented
    if( params->P > 0 && 0 == params->Q && 0 == params->nodes % params->P ) {
        params->Q = params->nodes / params->P;
    }
    // Ensure process grid dimensions are valid and consistent with number of nodes
    if( 0 == params->P
            || params->Q * params->P != params->nodes ) {
        if( 0 == params->rank && (params->P > 0 || params->Q > 0) )
            fprintf(stderr, YEL "The requested process grid (--P %d --Q %d) does not cover the %d processes; "
                    "choosing one\n" RESET, params->P, params->Q, params->nodes);
        params->Q = hicma_parsec_process_grid_calculation( params->nodes );
        params->P = params->nodes / params->Q;
    }
    if( 0 == params->rank ) {
        fprintf(stderr, BLU "Process grid set to %d X %d\n" RESET, params->P, params->Q);
    }

    /* Matrix Dimension Validation and Default Assignment */
    // Matrix size N is required for most computations
    if( params->N < 0 || params->NB < 0 || params->M < 0 ) {
        if( 0 == params->rank )
            fprintf(stderr, RED "Error: negative matrix or tile size (N= %d, M= %d, NB= %d)\n" RESET,
                    params->N, params->M, params->NB);
        exit(1);
    }
    if( params->N <= 0 ) {
        if( 0 == params->rank )
            fprintf(stderr, "Matrix size (N) is not set; set to 2048!\n");
        params->N = 2048;  // Set minimal default for testing
    }

    // Tile size NB is required for tiled algorithms
    if( params->NB <= 0 ) {
        if( 0 == params->rank )
            fprintf(stderr, "Tile size (NB) is not set; set to 2048!\n");
        params->NB = 2048;  // Set minimal default for testing
    }

    // Matrix size M defaults to N if not specified
    if( params->M <= 0 ) {
        if( 0 == params->rank && params->verbose )
            fprintf(stderr, "Matrix size (M) is not set; Automatically set to N!\n");
        params->M = params->N;
    }

    // Matrix size K defaults to N if not specified
    if( params->K <= 0 ) {
        if( 0 == params->rank && params->verbose )
            fprintf(stderr, "Matrix size (K) is not set; Automatically set to N!\n");
        params->K = params->N;
    }

    // Matrix size M defaults to N if not specified
    if( params->MB <= 0 ) {
        if( 0 == params->rank && params->verbose )
            fprintf(stderr, "Tile size (MB) is not set; Automatically set to NB!\n");
        params->MB = params->NB;
    }

    // Matrix size M defaults to N if not specified
    if( params->KB <= 0 ) {
        if( 0 == params->rank && params->verbose )
            fprintf(stderr, "Tile size (KB) is not set; Automatically set to NB!\n");
        params->KB = params->NB;
    }

    /* One tile size, and M == N: the decision arrays are MT x NT, and every
     * driver (TRMM included) assumes MT == NT */
    if( params->MB != params->NB || params->KB != params->NB || params->M != params->N ) {
        if( 0 == params->rank ) {
            fprintf(stderr, "--MB and --KB must equal --NB, and --M must equal --N "
                    "(M= %d N= %d MB= %d NB= %d KB= %d)\n",
                    params->M, params->N, params->MB, params->NB, params->KB);
        }
        exit(1);
    }

    /* Diagonal Regularization Setup */
    // Set diagonal regularization to matrix size if not specified (for numerical stability)
    if( params->add_diag < 0.0 )
        params->add_diag = (double)params->N;

    /* Rank Parameter Validation and Default Assignment */
    // Set maximum rank to half of tile size if not specified (common heuristic)
    if( params->maxrank <= 0 ) {
        params->maxrank = params->NB / 2;
        if( 0 == params->rank )
            fprintf(stderr, YEL "Max rank has not been specified. Forced to half of the size of a tile %d\n" RESET,
                    params->maxrank);
    }

    // Set generation maxrank to maxrank by default (for matrix generation phase)
    if( params->genmaxrank <= 0 )
        params->genmaxrank = params->maxrank;

    // Set computation maxrank to maxrank by default (for factorization phase)
    if( params->compmaxrank <= 0 )
        params->compmaxrank = params->maxrank;

    /* Band Size Configuration for Different Precision Types */
    // Set double precision band size based on Cholesky type
    if( params->band_size_dense_dp < 0 ) { 
        if( DENSE_SP_HP_BAND == params->kind_of_cholesky
                || DENSE_MP_GPU_FP8_SP == params->kind_of_cholesky )
            params->band_size_dense_dp = 0;  // No double precision band for these types
        else
            params->band_size_dense_dp = params->band_size_dense;  // Use general band size
    }

    // Set single precision band size (defaults to general band size)
    if( params->band_size_dense_sp < 0 ) {
        params->band_size_dense_sp = params->band_size_dense;
        if( 0 == params->rank && params->verbose ) {
            fprintf( stderr, MAG "Set band_size_dense_sp = band_size_dense\n" RESET );
        }
    }

    // Set half precision band size (defaults to general band size)
    if( params->band_size_dense_hp < 0 ) {
        params->band_size_dense_hp = params->band_size_dense;
        if( 0 == params->rank && params->verbose ) {
            fprintf( stderr, MAG "Set band_size_dense_hp = band_size_dense\n" RESET );
        }
    }

    // Set low-rank double precision band size (defaults to number of tiles)
    if( params->band_size_low_rank_dp < 1 )
        params->band_size_low_rank_dp = ceil( (double)params->N / params->NB );
    
    /* Adaptive Decision Validation */
    // Ensure adaptive decision is only enabled for compatible Cholesky types
    if( params->adaptive_decision != 0
            && !(params->kind_of_cholesky == DENSE_TLR_MP
                || params->kind_of_cholesky == DENSE_MP_GPU
                || params->kind_of_cholesky == DENSE_MP_GPU_FP8
                || params->kind_of_cholesky == DENSE_MP_GPU_FP8_ADAPTIVE
                || params->kind_of_cholesky == DENSE_MP_GPU_FP8_SP
                || params->kind_of_cholesky == DENSE_SP_HP_BAND)
        ) {
        if( 0 == params->rank ) {
            fprintf( stderr, RED "Wrong Cholesky version is selected!\n" RESET );
        }
        exit(1);
    }

    /* Kernel Parameter Default Adjustment */
    // Adjust default kernel parameters for certain problem types (0-7)
    if( params->kind_of_problem <= 7
            && params->sigma == 1.0  
            && params->beta == 0.03
            && params->nu == 1.0 ) {
        params->sigma = 1.0;    // Standard deviation
        params->beta = 0.1;     // Spatial correlation (increased from 0.03)
        params->nu = 0.5;       // Smoothness parameter (decreased from 1.0)
    }

    (void)rc;
}

/**
 * @brief Print parameter summary at the beginning of execution
 * 
 * This function displays a summary of the key parameters that will be used
 * for the HICMA computation. It only prints on rank 0 to avoid duplicate
 * output in parallel execution.
 * 
 * @param params Pointer to HICMA parameters structure
 * 
 * @note Only rank 0 prints to avoid duplicate output in parallel execution
 * @note Output includes hardware configuration, matrix dimensions, and algorithm settings
 */
static void print_arguments(hicma_parsec_params_t *params)
{
    // Only print on rank 0 to avoid duplicate output in parallel execution
    int verbose = params->rank ? 0 : params->verbose;

	if( verbose ) {
		fprintf(stderr, "#+++++ cores detected       : %d\n", params->cores);

		fprintf(stderr, "#+++++ nodes x cores + gpu  : %d x %d + %d (%d+%d)\n"
				"#+++++ P x Q                : %d x %d (%d/%d)\n",
				params->nodes,
				params->cores,
				params->gpus,
				params->nodes * params->cores,
				params->nodes * params->gpus,
				params->P, params->Q,
				params->Q * params->P, params->nodes);

#if GENOMICS
		fprintf(stderr, "#+++++ M x N                : %d x %d\n",
				params->N, params->nsnp);

		fprintf(stderr, "#+++++ M x RHS              : %d x %d\n",
				params->N, params->RHS);
#else
        fprintf(stderr, "#+++++ M x N                : %d x %d\n",
                params->N, params->N);
#endif

		fprintf(stderr, "#+++++ MB x NB              : %d x %d\n",
				params->MB, params->NB);
		fprintf(stderr, "#+++++ HNB                  : %d\n", params->HNB);
	}
}

/**
 * @brief Set up PaRSEC runtime environment
 * 
 * This function initializes the PaRSEC runtime system, which provides the
 * task-based parallel execution environment for HICMA computations. It handles
 * argument processing, core detection, GPU setup, and performance monitoring.
 * 
 * @param argc Number of command line arguments
 * @param argv Array of command line argument strings
 * @param params Pointer to HICMA parameters structure
 * @return Pointer to initialized PaRSEC context, or NULL on failure
 * 
 * @note This function may exit the program if initialization fails
 * @note GPU support is automatically detected and configured if available
 */
/**
 * @brief --flush_subnormals: FTZ/DAZ (x86-64) or FZ (AArch64) for the CPU threads
 *
 * FP32 tiles of matrices with rapidly decaying entries (the covariance
 * problems) hold many subnormal numbers. On x86 CPUs every SIMD operation on
 * a subnormal input or result takes a microcode assist of about a hundred
 * cycles: on a Broadwell node the FP32 GEMMs of kind 5 ran at 0.74x the speed
 * of FP64 ones instead of about 2x (568 million assists in one factorization,
 * none in FP64). Flushing them costs nothing in accuracy: a subnormal FP32
 * value is below 1.2e-38, far under FP32's precision relative to any tile the
 * precision decisions keep (the residuals of kinds 3, 5 and 10 agreed to five
 * digits with and without). Set in the main thread before parsec_init, so the
 * worker threads PaRSEC creates inherit it, and restored in the main thread
 * by hicma_parsec_cleanup_parsec. OmniCast's conversions run in the default
 * environment whatever the caller sets, and the GPUs are not affected.
 */
static void hicma_parsec_fp_env_flush(hicma_parsec_params_t *params)
{
    params->fp_env_changed = 0;
    if( !params->flush_subnormals ) return;
#if defined(__SSE2__)
    const unsigned int csr = _mm_getcsr();
    params->fp_env_saved = csr;
    _mm_setcsr(csr | 0x8040u);                  /* FTZ (bit 15), DAZ (bit 6) */
    params->fp_env_changed = 1;
#elif defined(__aarch64__)
    unsigned long fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    params->fp_env_saved = fpcr;
    fpcr |= 1ul << 24;                          /* FZ: inputs and results, single and double */
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
    params->fp_env_changed = 1;
#endif
}

/** @brief Restore the main thread's floating-point environment changed by hicma_parsec_fp_env_flush */
static void hicma_parsec_fp_env_restore(hicma_parsec_params_t *params)
{
    if( NULL == params || !params->fp_env_changed ) return;
#if defined(__SSE2__)
    _mm_setcsr((unsigned int)params->fp_env_saved);
#elif defined(__aarch64__)
    const unsigned long fpcr = params->fp_env_saved;
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#endif
    params->fp_env_changed = 0;
}

#if defined(PARSEC_MPI_IS_GPU_AWARE)
/* Which memory PaRSEC may hand to MPI (runtime_comm_use_device_types, read by
 * parsec_init). It is one choice for sending and receiving: unset, MPI sends
 * from and receives into GPU memory when the library can; ^gpu keeps every
 * transfer in host memory.
 *
 * GPU memory is used only when every tile is dense, so that every task runs on
 * a GPU. A tile outside the dense band is low rank: the GPU chores decline it
 * and the CPU body runs, and a remote operand received into GPU memory is then
 * on a GPU only. PaRSEC writes such a copy back to the host before the CPU body
 * runs, but on two ranks with --band_dense 2 that write-back never happened and
 * the factorization stopped at k = 0, so those runs keep transfers in host
 * memory. The dense band is final only after hicma_parsec_params_check, and
 * --auto_band chooses it after parsec_init, hence the call from here.
 *
 * A user setting of runtime_comm_use_device_types or of the older
 * mpi_gpu_aware=0 (which still means ^gpu) is kept, unless it asks for GPU
 * memory from an MPI library that does not read it. PaRSEC ignores every other
 * value of mpi_gpu_aware, so such a value is no choice and the rule applies:
 * taken as one, the old default mpi_gpu_aware=2 left low-rank runs with
 * receives in GPU memory, and they stopped at k = 0. */
static void hicma_parsec_comm_device_types(const hicma_parsec_params_t *params)
{
    const char *user_types = getenv("PARSEC_MCA_runtime_comm_use_device_types");
    const char *user_legacy = getenv("PARSEC_MCA_mpi_gpu_aware");
    /* PaRSEC reads the old parameter with strtol and honors only 0 */
    if( NULL != user_legacy && 0 != strtol(user_legacy, NULL, 0) )
        user_legacy = NULL;
    const int user_host_only = (NULL != user_types && 0 == strcmp(user_types, "^gpu"))
                               || (NULL == user_types && NULL != user_legacy);
    const int all_dense = params->band_size_dense >= params->NT && !params->auto_band;

    /* Cray MPICH moves GPU memory only with MPICH_GPU_SUPPORT_ENABLED=1 and its
     * GTL library linked; otherwise its intra-node copy of a GPU buffer aborts
     * (process_vm_readv: Bad address) at the first transfer of a multi-rank GPU
     * run on Frontier. Elsewhere, ask the library: an Open MPI without ROCm
     * support over a UCX without it (histamine) treats a HIP pointer as host
     * memory, and the InfiniBand registration of the first tile sent from a GPU
     * fails (ibv_reg_mr: Bad address) and aborts the rank. */
    int reads_gpu = 1;
    char mpi_lib[MPI_MAX_LIBRARY_VERSION_STRING];
    int mpi_lib_len = 0;
    if( MPI_SUCCESS == MPI_Get_library_version(mpi_lib, &mpi_lib_len) && NULL != strstr(mpi_lib, "CRAY MPICH") ) {
        const char *mpich_gpu = getenv("MPICH_GPU_SUPPORT_ENABLED");
        reads_gpu = (NULL != mpich_gpu && 0 == strcmp(mpich_gpu, "1"));
    } else if( 0 == hicma_parsec_mpi_reads_gpu_memory() ) {
        reads_gpu = 0;
    }

    if( NULL != user_types || NULL != user_legacy ) {
        if( !reads_gpu && !user_host_only ) {
            /* The CTest case gpu_runtime_np2_gpurecv is skipped on this message */
            if( 0 == params->rank )
                fprintf(stderr, YEL "PARSEC_MCA_runtime_comm_use_device_types=%s asks for transfers in GPU memory, but the MPI library does not read GPU memory: using ^gpu\n" RESET,
                        user_types);
            parsec_setenv_mca_param( "runtime_comm_use_device_types", "^gpu", &environ );
        }
        return;
    }
    if( !reads_gpu ) {
        if( 0 == params->rank && params->gpus > 0 && params->nodes > 1 )
            fprintf(stderr, YEL "The MPI library does not read GPU memory: remote transfers go through host memory\n" RESET);
        parsec_setenv_mca_param( "runtime_comm_use_device_types", "^gpu", &environ );
    } else if( !all_dense ) {
        if( 0 == params->rank && params->gpus > 0 && params->nodes > 1 && params->verbose )
            fprintf(stderr, YEL "Low-rank tiles run on the CPU: remote transfers go through host memory\n" RESET);
        parsec_setenv_mca_param( "runtime_comm_use_device_types", "^gpu", &environ );
    }
}
#endif

parsec_context_t* hicma_parsec_setup_parsec(int argc, char **argv, hicma_parsec_params_t * params)
{
	// Set verbose flag for rank 0 only (avoid duplicate output in parallel execution)
	int verbose = params->verbose;
	if(params->rank > 0) verbose = 0;
   
	/* Start performance timing */
	TIME_START();

	/* Process command line arguments for PaRSEC */
	// Extract PaRSEC-specific arguments (after "--" delimiter)
	int parsec_argc, idx;
	char** parsec_argv = (char**)calloc(argc, sizeof(char*));
	parsec_argv[0] = argv[0];  /* the application name */
	for( idx = parsec_argc = 1;
			(idx < argc) && (0 != strcmp(argv[idx], "--")); idx++);
	if( idx != argc ) {
		for( parsec_argc = 1, idx++; idx < argc;
				parsec_argv[parsec_argc] = argv[idx], parsec_argc++, idx++);
	}

	// CPU threads flush subnormals (--flush_subnormals): the workers inherit it from this thread
	hicma_parsec_fp_env_flush(params);

#if defined(PARSEC_MPI_IS_GPU_AWARE)
	// Memory PaRSEC may hand to MPI, now that the dense band is final
	hicma_parsec_comm_device_types(params);
#endif

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
	/* PaRSEC completes GPU tasks on worker threads by default since
	 * ICLDisco/parsec aaead885e. With that, two ranks that send from GPU memory
	 * while the GPU evicts gave wrong factors in 7 of 22 runs (N = 24576, every
	 * tile dense, 400 memory blocks), and in none with the completion on the
	 * device's manager thread (see ICLDisco/parsec#937). Keep the latter
	 * unless the user chose. */
	if( NULL == getenv("PARSEC_MCA_device_shift_completion") )
		parsec_setenv_mca_param( "device_shift_completion", "0", &environ );
#endif

	// Initialize PaRSEC runtime with specified number of cores
	parsec_context_t* ctx = parsec_init(params->cores,
			&parsec_argc, &parsec_argv);

	free(parsec_argv);
	if( NULL == ctx ) {
		/* Failed to correctly initialize PaRSEC runtime.
		 * In a production scenario, this should be reported upstream,
		 * but in this case we bail out immediately.
		 */
		exit(-1);
	}

	/* Core Detection and Performance Monitoring Setup */
	// If the number of cores was not specified, detect from PaRSEC context
	int cores_auto = (params->cores <= 0);
	if(params->cores <= 0)
	{
		int p, nb_total_comp_threads = 0;
		// Count total computational threads across all virtual processes
		for(p = 0; p < ctx->nb_vp; p++) {
			nb_total_comp_threads += ctx->virtual_processes[p]->nb_cores;
		}
		params->cores = nb_total_comp_threads;
    }

#if defined(PARSEC_HAVE_HWLOC)
    /* PaRSEC runs its threads on the cores the launcher bound the process to,
     * and Open MPI binds each process to a single core by default (5.0; 4.x
     * binds to a socket beyond two processes). Say so when the processes of
     * rank 0's node use at most half of its cores. */
    {
        MPI_Comm node_comm;
        int local_ranks = 1;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
        MPI_Comm_size(node_comm, &local_ranks);
        MPI_Comm_free(&node_comm);
        if( 0 == params->rank && cores_auto ) {
            hwloc_topology_t topo;
            int node_cores = 0;
            if( 0 == hwloc_topology_init(&topo) ) {
                if( 0 == hwloc_topology_load(topo) )
                    node_cores = hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_CORE);
                hwloc_topology_destroy(topo);
            }
            if( params->cores * local_ranks <= node_cores / 2 )
                fprintf(stderr, YEL "The %d process(es) on this node use %d of its %d cores: the launcher's binding limits "
                        "the worker threads (Open MPI: --bind-to none for one process per node, else --map-by "
                        "ppr:<processes per socket>:package:pe=<cores per process>; Slurm: --cpus-per-task)\n" RESET,
                        local_ranks, params->cores * local_ranks, node_cores);
            else if( node_cores > 0 && params->cores * local_ranks > node_cores )
                fprintf(stderr, YEL "The %d processes on this node start %d worker threads for its %d cores: give each process "
                        "its share (Open MPI: --map-by ppr:<processes per socket>:package:pe=<cores per process>; "
                        "Slurm: --cpus-per-task)\n" RESET, local_ranks, params->cores * local_ranks, node_cores);
        }
    }
#endif

    // Print parameter summary for verification
    print_arguments(params);

    /* Parameter Validation */
    // Ensure critical parameters are set (matrix size and tile size)
    if( 0 == params->N || 0 == params->NB )
        exit(1);

    /* GPU Detection and Configuration */
    int nb_gpus_check = 0;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    int *dev_index;
    // Detect available GPU devices
    hicma_parsec_find_cuda_devices( &dev_index, &nb_gpus_check);
    free( dev_index );

    /* GPU Memory Information and Setup */
    if( nb_gpus_check > 0 ) {
        size_t free, total;
        // Query GPU memory information
        cudaMemGetInfo( &free, &total );
        params->gpu_total_memory = (double)total/1.0e9;  // Convert to GB
        params->gpu_free_memory = (double)free/1.0e9;    // Convert to GB
        VERBOSE_PRINT(params->rank, params->verbose, (BLU "GPU MEMORY: FREE %lf GB ; TOTAL %lf GB\n" RESET, params->gpu_free_memory, params->gpu_total_memory));

        /* CUDA Library Initialization */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        /* cublasInit() is deprecated in newer cuBLAS versions, 
           cuBLAS is now initialized automatically when creating handles */
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        // Register CUDA handles for proper cleanup
        parsec_info_register(&parsec_per_stream_infos, "DPLASMA::CUDA::HANDLES",
                             dplasma_destroy_cuda_handles, NULL,
                             dplasma_create_cuda_handles, NULL,
                             NULL);
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(DPLASMA_HAVE_HIP)
        /* The DPLASMA routines called with GPUs enabled (dplasma_dtrmm in
         * --check, for one) take their hipBLAS handle from this key; without
         * it parsec_info_get returns NULL in their HIP bodies. */
        parsec_info_register(&parsec_per_stream_infos, "DPLASMA::HIP::HANDLES",
                             dplasma_destroy_hip_handles, NULL,
                             dplasma_create_hip_handles, NULL,
                             NULL);
#endif

        // Check GPU architecture compatibility
        hicma_parsec_check_gpu_arch( params );
    }

#endif
    /* Fewer usable GPUs than --gpus asks for: say so (the run continues with them) */
    if( nb_gpus_check < params->gpus && (0 == params->rank || params->verbose > 1) ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        fprintf(stderr, YEL "Rank %d: --gpus %d, but %d GPU(s) are usable: using %d\n" RESET,
                params->rank, params->gpus, nb_gpus_check, nb_gpus_check);
#else
        fprintf(stderr, YEL "--gpus %d, but this build has no GPU support: running on the CPU\n" RESET, params->gpus);
#endif
    }
    params->gpus = hicma_parsec_min(nb_gpus_check, params->gpus);
    /* The precision decisions and the collectives in hicma_parsec_potrf depend
     * on gpus > 0, and every rank must take the same branches, so every rank
     * must use the same count. Lowering params->gpus here is not enough:
     * PaRSEC enabled this rank's devices in parsec_init, and the wrappers and
     * GPU bodies keep using them (load balancing modulo params->gpus, the
     * per-device statistics). Refuse a mismatch on every rank instead. */
    {
        int gpus_range[2] = { params->gpus, -params->gpus };   /* min, -max */
        MPI_Allreduce(MPI_IN_PLACE, gpus_range, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if( gpus_range[0] != -gpus_range[1] ) {
            if( 0 == params->rank ) {
                fprintf(stderr, RED "The processes see between %d and %d usable GPUs; every process must use the same number: "
                        "run with --gpus %d or make the same devices visible to every process\n" RESET,
                        gpus_range[0], -gpus_range[1], gpus_range[0]);
            }
            exit(1);
        }
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    /* PaRSEC's arena buffers (received tiles, new and temporary tiles, host
     * copies) in pinned memory, like the matrix tiles (--arena_pinned_memory).
     * HIP pins the pages of a pageable source for each copy
     * (KernelBlitManager::writeBuffer, addPinnedMem), and with two GPUs in a
     * process such copies made a GPU fault on the host pages ("Memory access
     * fault ... Page not present"; ROCm 6.3.2, two Radeon VIIs, at nearly
     * every run of the runtime decisions on two nodes): there they are pinned
     * by default. Not on CUDA: on an A100 at N = 32768 pinned arenas changed
     * nothing with one process and made two processes sharing the GPU 6 %
     * slower (FP64 and kind 5). */
    if( params->arena_pinned_memory < 0 ) {
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        params->arena_pinned_memory = params->gpus > 1;
#else
        params->arena_pinned_memory = 0;
#endif
    }
    if( params->gpus > 0 && params->arena_pinned_memory )
        hicma_parsec_arenas_pin_all();
#endif

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    /* A GPU build runs on the CPU unless --gpus is given: say so when devices are visible */
    if( 0 == params->gpus && 0 == params->rank ) {
        int nb_visible = 0;
        if( cudaSuccess == cudaGetDeviceCount(&nb_visible) && nb_visible > 0 )
            fprintf(stderr, YEL "%d GPU(s) visible but --gpus is 0: running on the CPU only\n" RESET, nb_visible);
    }
    /* When some of the GPUs cannot read each other's memory directly, PaRSEC
     * copies every GPU task's output back to host memory, since it cannot
     * tell which GPU will read it next: 90 GB instead of 6 GB for a dense
     * N=40960 on four V100s, and four times the run time. Typical of 8-GPU
     * servers whose cross-socket pairs have no NVLink. */
    if( params->gpus > 1 && parsec_device_peer_mesh_incomplete && 0 == params->rank ) {
        fprintf(stderr, YEL "The %d GPUs cannot all read each other directly, so every GPU task's output is copied back to "
                "host memory: a set of directly linked GPUs is faster (nvidia-smi topo -m, CUDA_VISIBLE_DEVICES)\n" RESET,
                params->gpus);
    }
#endif

    /* cores and gpus are final: allocate the per-worker statistics once */
    hicma_parsec_stats_allocate(params);

    /* FP8 GEMMs go through cuBLASLt E4M3, which needs compute capability
     * >= 8.9 (Ada/Hopper and newer). On V100/A100 the matmul fails with
     * CUBLAS_STATUS_ARCH_MISMATCH, so tiles that would be FP8 use HP instead,
     * as they do with --fp8 0, without GPUs, and in kinds other than 8-10.
     * Agree across ranks: every rank computes the same decision arrays. */
    int fp8_gpus_ok = HAVE_FP8 && params->gpus > 0;
#if HAVE_FP8 && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    for( int d = 0; d < params->gpus && fp8_gpus_ok; d++ ) {
        struct cudaDeviceProp prop;
        if( cudaSuccess != cudaGetDeviceProperties(&prop, d)
            || prop.major * 10 + prop.minor < 89 ) {
            fp8_gpus_ok = 0;
        }
    }
#endif
    MPI_Allreduce(MPI_IN_PLACE, &fp8_gpus_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    /* Only kinds 8, 9 and 10 run FP8 tiles; the precision decisions
     * (hicma_parsec_get_precision_tile, hicma_parsec_decision_make_send)
     * are shared by every kind, so keep FP8 off for the others */
    int fp8_kind = DENSE_MP_GPU_FP8 == params->kind_of_cholesky
                   || DENSE_MP_GPU_FP8_SP == params->kind_of_cholesky
                   || DENSE_MP_GPU_FP8_ADAPTIVE == params->kind_of_cholesky;
    /* --mx_format: the format of the FP8 tier and the unit roundoff its
     * decisions use */
    if( NULL != params->mx_format_name ) {
        params->mx_format = hicma_mx_format_from_name(params->mx_format_name);
        if( params->mx_format < 0 ) {
            if( 0 == params->rank ) {
                fprintf(stderr, RED "--mx_format %s is not none, mxfp8 or nvfp4\n" RESET, params->mx_format_name);
            }
            exit(1);
        }
    }
    /* It is the format of the FP8 tier: a run without that tier would ignore it */
    if( HICMA_MX_NONE != params->mx_format && !(fp8_kind && params->fp8) ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--mx_format %s needs the FP8 tier: --kind_of_cholesky 8, 9 or 10 "
                    "(or --adaptive_decision_runtime 1), without --fp8 0\n" RESET,
                    hicma_mx_formats[params->mx_format].name);
        }
        exit(1);
    }
    params->lp_eps = (HICMA_MX_NONE != params->mx_format) ? hicma_mx_formats[params->mx_format].u : EPS_FP8;

    /* The block-scaled GEMMs need compute capability 10.0 on every GPU of
     * every rank (hicma_mx_gemm_supported) */
    int mx_gpus_ok = 0;
#if HAVE_FP8 && defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( HICMA_MX_NONE != params->mx_format ) {
        mx_gpus_ok = (params->gpus > 0);
        for( int d = 0; d < params->gpus; d++ ) {
            struct cudaDeviceProp prop;
            if( cudaSuccess != cudaGetDeviceProperties(&prop, d)
                    || !hicma_mx_gemm_supported(params->mx_format, prop.major, prop.minor) ) {
                mx_gpus_ok = 0;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &mx_gpus_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
#endif
    if( HICMA_MX_NONE != params->mx_format && !mx_gpus_ok ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--mx_format %s needs compute capability 10.0 on every GPU and a build with CUDA 12.9 or newer\n" RESET,
                    hicma_mx_formats[params->mx_format].name);
        }
        exit(1);
    }
    params->fp8_enabled = ((HICMA_MX_NONE != params->mx_format) ? mx_gpus_ok : fp8_gpus_ok) && params->fp8 && fp8_kind;
    params->mx_native = params->fp8_enabled && HICMA_MX_NONE != params->mx_format;
    /* cuBLASLt has a block-scaled GEMM only for a C whose rows are a multiple
     * of 4. The last row of tiles has N % NB rows: refuse here rather than in
     * the middle of the factorization */
    if( params->mx_native && (0 != params->NB % 4 || 0 != (params->N % params->NB) % 4) ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--mx_format %s needs tiles whose rows are a multiple of 4: --NB %d, and N %% NB = %d in the last row of tiles\n" RESET,
                    hicma_mx_formats[params->mx_format].name, params->NB, params->N % params->NB);
        }
        exit(1);
    }
    /* --mx_format has no send format: its operands are encoded in each GEMM
     * and the tiles travel in FP16, FP32 or FP64 */
    params->fp8_send = params->fp8_enabled && !params->mx_native;
    /* Every CUDA build has FP8 GEMMs: on V100/A100 warn only for kinds 8 and
     * 9, which exist to use FP8 (hicma_parsec_params_print_initial prints
     * fp8_enabled for every kind) */
    if( 0 == params->rank && HAVE_FP8 && params->fp8 && params->gpus > 0 && !fp8_gpus_ok
        && (DENSE_MP_GPU_FP8 == params->kind_of_cholesky
            || DENSE_MP_GPU_FP8_SP == params->kind_of_cholesky) ) {
        fprintf(stderr, RED "FP8 GEMM requires compute capability >= 8.9 on every GPU: "
                "tiles that would use FP8 use HP instead\n" RESET);
    }
    /* Without FP8 GEMMs the static dense band has no FP8 part: those tiles
     * are HP (hicma_parsec_decision_init) */
    if( !params->fp8_enabled ) {
        params->band_size_dense_hp = params->band_size_dense;
    }

    /* Kinds 8, 9 and 10 convert with round-to-nearest in their own bodies
     * and FP8 GEMMs, while the shared kernels would honor stochastic
     * rounding: refuse the mix instead of silently rounding two different
     * ways (FP8 GEMMs run only in these kinds). */
    if( params->enable_stochastic_rounding
        && (DENSE_MP_GPU_FP8 == params->kind_of_cholesky
            || DENSE_MP_GPU_FP8_SP == params->kind_of_cholesky
            || DENSE_MP_GPU_FP8_ADAPTIVE == params->kind_of_cholesky) ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--enable_stochastic_rounding is not implemented for kind_of_cholesky %d "
                    "(kinds 8, 9 and 10); use kind 5 or --enable_stochastic_rounding 0\n" RESET,
                    params->kind_of_cholesky);
        }
        exit(1);
    }

    /* The sender-side conversion of --datatype_convert 2 exists only in the
     * GPU bodies; the CPU body of potrf_dtrsm_send would forward an unwritten
     * buffer. */
    if( ADAPTIVE_CONVERT == params->datatype_convert && 0 == params->gpus ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--datatype_convert 2 needs GPUs: setting datatype_convert= 0\n" RESET);
        }
        params->datatype_convert = RECEIVER_CONVERT;
    }

    /* Kind 3 does not implement the sender-side conversion of mode 2: its JDF
     * treats any mode but 1 as the receiver mode and always sends the FP64
     * diagonal factor, while the adaptive send decisions can mark that factor
     * FP32 (no FP64 tile below it, e.g. --band_dense_dp 1), and the GPU TRSM
     * would then read FP64 data as FP32. Run it in the receiver mode. */
    if( ADAPTIVE_CONVERT == params->datatype_convert && DENSE_MP_BAND == params->kind_of_cholesky ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--datatype_convert 2 is not implemented for kind_of_cholesky %d: setting datatype_convert= 0\n" RESET,
                    params->kind_of_cholesky);
        }
        params->datatype_convert = RECEIVER_CONVERT;
    }

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    /* Kinds 1-4 have CUDA bodies only (no type=HIP body in their JDFs): a CUDA
     * build runs them on its GPUs, but on HIP every task would run on the CPU
     * although --gpus asks for GPUs. */
    if( params->gpus > 0
        && (DENSE_TLR_MP == params->kind_of_cholesky || DENSE_TLR_DP == params->kind_of_cholesky
            || DENSE_MP_BAND == params->kind_of_cholesky || DENSE_SP_HP_BAND == params->kind_of_cholesky) ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "kind_of_cholesky %d has no HIP bodies: run it with --gpus 0 "
                    "or use kind 5 (DENSE_MP_GPU)\n" RESET, params->kind_of_cholesky);
        }
        exit(1);
    }
#endif

    /* With adaptive_memory, convert_d2s gives SP tiles an SP-sized host buffer.
     * Only the GPU runtime GEMM reallocates before promoting C to DP; the CPU
     * runtime GEMM converts in place and would write past the buffer. */
    if( params->adaptive_decision_runtime && params->adaptive_memory && 0 == params->gpus ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "adaptive_decision_runtime on CPU does not support adaptive_memory: "
                    "setting adaptive_memory= 0\n" RESET);
        }
        params->adaptive_memory = 0;
    }

    params->gpu_cols = hicma_parsec_process_grid_calculation( params->gpus );
    params->gpu_rows = params->gpus / params->gpu_cols;

    /* Set default lookahead */
    // TODO: this is for dense
#if !GENOMICS
    if(-1 == params->lookahead && params->band_size_dense >= params->NT && 0 == params->auto_band) {
        params->lookahead = params->gpu_rows * params->P;
        if( params->rank == 0 && params->verbose ) {
            fprintf(stderr, "Set lookahead to %d = %d X %d\n", params->lookahead, params->gpu_rows, params->P);
        }
    }
#endif

    /* Update CPU performance per node */
    params->cpu_perf *= params->cores;

    /* Calculate the max band_size that could fit in GPU memory */
    hicma_parsec_find_band_size_dense_gpu_memory_max( params );

    /* Check if exceed GPU memory */
    //if( params->band_size_dense_gpu_memory_max < params->band_size_dense && params->gpus > 0 ) {
    //    if( 0 == params->rank )
    //        fprintf(stderr, RED "The current band_size_dense= %d is too big to fit in GPU memory: limit %d\n" RESET, params->band_size_dense, params->band_size_dense_gpu_memory_max);
    //    //exit(0);
    //}

    /* If mixed-precision of DP/SP/HP, disable HP on CPU */
    if( DENSE_MP_BAND == params->kind_of_cholesky ) {
        if( 0 == params->gpus ) {
            params->band_size_dense_sp = params->NT;
            params->band_size_dense_hp = params->NT;
            if( params->rank == 0 && params->verbose) {
                printf(YEL "%d: mixed DP/SP/HP: disable HP on CPU at the beginning\n" RESET, __LINE__);
                fflush(stdout);
            }
        }
    }

    if( verbose ) TIME_PRINT(params->rank, ("PaRSEC initialized\n"));
    return ctx;
}

/**
 * @brief Cleanup PaRSEC context and finalize MPI
 * 
 * This function performs cleanup operations for the PaRSEC runtime system,
 * including CUDA handle cleanup (if available) and MPI finalization.
 * 
 * @param parsec Pointer to PaRSEC context to finalize
 * @param params Pointer to HICMA parameters (unused, for compatibility)
 * 
 * @note This function should be called before program termination
 * @note CUDA handles are automatically cleaned up by the CUDA runtime
 */
void hicma_parsec_cleanup_parsec(parsec_context_t* parsec, hicma_parsec_params_t *params)
{
    // Cleanup CUDA handles if CUDA support is available
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    parsec_info_id_t CuHI = parsec_info_lookup(&parsec_per_stream_infos, "DPLASMA::CUDA::HANDLES", NULL);
    parsec_info_unregister(&parsec_per_stream_infos, CuHI, NULL);
    /* Note: cublasShutdown() is deprecated in newer cuBLAS versions.
       cuBLAS is now cleaned up automatically by the CUDA runtime. */
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(DPLASMA_HAVE_HIP)
    parsec_info_id_t HipHI = parsec_info_lookup(&parsec_per_stream_infos, "DPLASMA::HIP::HANDLES", NULL);
    parsec_info_unregister(&parsec_per_stream_infos, HipHI, NULL);
#endif

    // Finalize PaRSEC runtime system - releases all PaRSEC resources
    parsec_fini(&parsec);
    hicma_parsec_fp_env_restore(params);

    // Finalize MPI only if we initialized it
#ifdef PARSEC_HAVE_MPI
    if (params != NULL && params->mpi_initialized_by_hicma) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            // Ensure all processes are synchronized before finalizing MPI
            MPI_Barrier(MPI_COMM_WORLD);
            MPI_Finalize();
        }
    }
#endif

    // Suppress unused parameter warning
    (void)params;
}


/**
 * @brief Initialize HICMA parameters after argument parsing
 * 
 * This function performs post-parsing initialization of HICMA parameters,
 * including tile count calculations, executable path extraction, and
 * memory allocation for decision arrays and performance tracking.
 * 
 * @param params Pointer to HICMA parameters structure to initialize
 * @param argv Command line arguments (used to extract executable path)
 * @return 0 on success, non-zero on error
 */
int hicma_parsec_params_init(hicma_parsec_params_t *params, char **argv)
{
    /* ===========================================
     * Calculate tile dimensions
     * =========================================== */
    
    // Calculate number of tiles in each dimension (round up if not evenly divisible)
    params->MT = (params->M % params->MB == 0) ? (params->M/params->MB) : (params->M/params->MB + 1);
    params->NT = (params->N % params->NB == 0) ? (params->N/params->NB) : (params->N/params->NB + 1);
    params->KT = (params->K % params->KB == 0) ? (params->K/params->KB) : (params->K/params->KB + 1);

    /* There is no inter-process panel traffic in shared memory, so retain the
     * fully concurrent DAG.  For distributed runs, keep four process-grid
     * ownership cycles ready to overlap communication with computation. */
    if (params->trmm_window == -1) {
        if (params->nodes == 1) {
            params->trmm_window = 0;
            if (params->rank == 0 && params->verbose) {
                fprintf(stderr,
                        RED "Set TRMM window to 0 (unbounded shared-memory default)\n" RESET);
            }
        } else {
            const int grid_span = hicma_parsec_max(params->P, params->Q);
            params->trmm_window = hicma_parsec_min(params->MT, 4 * grid_span);
            if (params->rank == 0 && params->verbose) {
                fprintf(stderr,
                        RED "Set TRMM window to %d = min(MT=%d, 4 * max(P=%d, Q=%d))\n" RESET,
                        params->trmm_window, params->MT, params->P, params->Q);
            }
        }
    } else if (params->trmm_window > params->MT) {
        params->trmm_window = params->MT;
    }

    /* ===========================================
     * Extract executable path
     * =========================================== */
    
    // Copy full executable path
    // Find the executable name within the path and truncate to get directory
    snprintf(params->exe_file_path, sizeof(params->exe_file_path), "%s", argv[0]);

    char *slash = strrchr(params->exe_file_path, '/');
    if (NULL != slash) {
        slash[1] = '\0';                          // keep the directory part
    } else {
        params->exe_file_path[0] = '\0';          // no '/', nothing before it
    }
    
    /* ===========================================
     * Initialize decision counters
     * =========================================== */
    
    // Counters for different precision decisions
    params->nb_dense_dp = 0.0;        // Number of double precision dense tiles
    params->nb_dense_sp = 0.0;        // Number of single precision dense tiles
    params->nb_dense_hp = 0.0;        // Number of half precision dense tiles
    params->nb_dense_fp8 = 0.0;       // Number of FP8 precision dense tiles
    params->nb_low_rank_dp = 0.0;     // Number of double precision low-rank tiles
    params->nb_low_rank_sp = 0.0;     // Number of single precision low-rank tiles

    /* Per-core and per-GPU statistics arrays are allocated once in
     * hicma_parsec_setup_parsec, after the core count and the number of
     * usable GPUs are known (hicma_parsec_stats_allocate). */

    /* ===========================================
     * Initialize performance tracking
     * =========================================== */
    
    // CPU performance metrics (per core)
    params->cpu_perf = 0.0;                    // CPU performance baseline
    
    // GPU performance metrics (per GPU)
    params->gpu_perf_nb_nb_nb = 0.0;           // GPU GEMM performance: NB × NB × NB
    params->gpu_perf_nb_nb_r = 0.0;            // GPU GEMM performance: NB × NB × rank
    params->gpu_perf_nb_r_r = 0.0;             // GPU GEMM performance: NB × rank × rank

    // GPU memory information
    params->gpu_free_memory = 0.0;             // Available GPU memory per GPU
    params->gpu_total_memory = 0.0;            // Total GPU memory per GPU

    // GPU band size limitations
    params->band_size_dense_gpu_memory_max = params->NT;    // Memory-limited band size
    params->band_size_dense_gpu_balance_max = params->NT;   // Load balance-limited band size
    params->band_size_dense_gpu_time_max = params->NT;      // Time-limited band size

    /* ===========================================
     * Allocate decision arrays
     * =========================================== */
    
    // Precision decision arrays for different matrices
    params->decisions = (uint16_t *)calloc(params->MT * params->NT, sizeof(uint16_t));      // Main matrix decisions
    params->decisions_gemm_last = (uint16_t *)calloc(params->MT * params->NT, sizeof(uint16_t));
    params->decisions_gemm_first = (uint16_t *)calloc(params->MT * params->NT, sizeof(uint16_t));
    params->tile_host_bytes = (size_t *)calloc((size_t)params->MT * params->NT, sizeof(size_t));
    params->decisions_storage_final = (uint16_t *)calloc(params->MT * params->NT, sizeof(uint16_t));
    params->decisionsB = (uint16_t *)calloc(params->NT * params->KT, sizeof(uint16_t));      // Main matrix decisions
    // Set to DENSE_DP by default
    for(size_t i = 0; i < (size_t)params->MT * params->NT; i++) {
        params->decisions[i] = DENSE_DP;
    }
    for(size_t i = 0; i < (size_t)params->NT * params->KT; i++) {
        params->decisionsB[i] = DENSE_DP;
    }

    // Data type conversion decisions
    params->decisions_send = (uint16_t *)calloc(params->NT * params->NT, sizeof(uint16_t));

    /* ===========================================
     * Allocate norm tracking arrays
     * =========================================== */
    
    // Norm tracking for each tile
    params->norm_tile = (double *)calloc( params->MT * params->NT, sizeof(double) );        // Main matrix norms
    params->norm_tileB = (double *)calloc( params->NT * params->KT, sizeof(double) );        // Main matrix norms

    /* ===========================================
     * Initialize timing variables
     * =========================================== */
    
    // Performance timing for different phases
    params->time_starsh = 0.0;              // STARSH kernel generation time
    params->time_hicma = 0.0;               // HICMA computation time
    params->time_opt_band = 0.0;            // Band size optimization time
    params->time_regenerate = 0.0;          // Matrix regeneration time
    params->time_reorder = 0.0;             // Matrix reordering time
    params->time_analysis = 0.0;            // Sparse analysis time
    params->time_decision_kernel = 0.0;     // Kernel decision time
    params->time_decision_sender = 0.0;     // Sender decision time

    /* ===========================================
     * Initialize norm tracking
     * =========================================== */
    
    // Global norm tracking
    params->band_size_norm = 1;             // Band size for norm computation
    params->norm_global = 0.0;              // Global matrix norm
    params->norm_global_diff = 0.0;         // Global norm difference

    /* ===========================================
     * Initialize log-likelihood calculation
     * =========================================== */
    
    // Note: log_det_dp is not initialized here (commented out)
    params->log_det_mp = 0.0;               // Log determinant for mixed precision

    /* ===========================================
     * Initialize rank statistics
     * =========================================== */
    
    // Allocate and initialize rank tracking arrays
    params->rank_array = (int *)malloc(params->NT * params->NT * sizeof(int));
    params->imaxrk = 0;                     // Maximum rank encountered
    params->iminrk = 0;                     // Minimum rank encountered
    params->iavgrk = 0.0;                   // Average rank
    params->imaxrk_auto_band = 0;           // Maximum rank during auto-band tuning
    params->iminrk_auto_band = 0;
    params->iavgrk_auto_band = 0.0;
    params->fmaxrk = 0;
    params->fminrk = 0;
    params->favgrk = 0.0;

    /* flops */
    HICMA_PASTE_CODE_FLOPS(FLOPS_DPOTRF, ((double)params->N), params->flops);

    /* check results accuracy */
    params->result_accuracy = 0.0;

    params->critical_path_time = 0.0;
    params->potrf_time = 0.0;
    params->trsm_time = 0.0;
    params->syrk_time = 0.0;
    params->potrf_time_temp = 0.0;
    params->trsm_time_temp = 0.0;
    params->syrk_time_temp = 0.0;
    params->wrap_potrf = NULL;
    params->wrap_trsm = NULL;
    params->wrap_syrk = NULL;
    params->wrap_gemm = NULL;
    params->wrap_potrf_complete = NULL;
    params->wrap_trsm_complete = NULL;
    params->wrap_syrk_complete = NULL;
    params->wrap_gemm_complete = NULL;

    /* Others */
    params->uplo = PlasmaLower;            /* Only support lower right now */ 
    params->band_size_dist_provided = 1;   /* band_size_dist is provided */
    params->info = 0;
    /* info_gpu is allocated in hicma_parsec_stats_allocate once the number of
     * usable GPUs is known */
    params->info_gpu = NULL;
    params->info_gpu_pinned = 0;

#if PREDICTION 
    params->NP= (params->N * 0.8);
    while(params->NP%params->NB!=0) params->NP++;
#endif    

    return 0;
}


/**
 * @brief Print initial parameter configuration
 * 
 * This function displays the complete parameter configuration at the beginning
 * of execution. It provides a comprehensive overview of all HICMA settings
 * including matrix dimensions, hardware configuration, algorithm parameters,
 * and kernel-specific settings.
 * 
 * @param params Pointer to HICMA parameters structure
 * 
 * @note Only rank 0 prints to avoid duplicate output in parallel execution
 * @note Output includes all major configuration parameters for debugging and verification
 */
void hicma_parsec_params_print_initial( hicma_parsec_params_t *params )
{
    // Only print on rank 0 to avoid duplicate output in parallel execution
    if( 0 == params->rank ) {
        printf("\nHiCMA-X %s, revision %s\n", HICMA_PARSEC_VERSION_STRING, HICMA_PARSEC_REVISION);
        printf("M=%d N=%d K=%d MB=%d NB=%d KB= %d HNB=%d\n", params->M, params->N, params->K, params->MB, params->NB, params->KB, params->HNB);
        printf("nodes=%d P=%d Q=%d cores=%d nb_gpus= %d gpu_type= %d verbose= %d\n", params->nodes, params->P, params->Q, params->cores, params->gpus, params->gpu_type, params->verbose);
        printf("kind_of_problem=%d %s\n", params->kind_of_problem, str_problem[params->kind_of_problem]);
        printf("fixedacc=%.1e add_diag=%g fixed_rk=%d wave_k=%g\n", params->fixedacc, params->add_diag, params->fixedrk, params->wave_k);
        printf("send_full_tile=%d lookahead= %d trmm_window= %d adaptive_decision= %d adaptive_decision_runtime= %d adaptive_memory= %d promotion_pool= %d arena_pinned_memory= %d shape_auto= %d\n", params->send_full_tile, params->lookahead, params->trmm_window, params->adaptive_decision, params->adaptive_decision_runtime, params->adaptive_memory, params->promotion_pool, params->arena_pinned_memory, params->shape_auto);
        printf("band_size_dist= %d band_size_dense_dp:%d band_size_dense_sp:%d band_size_dense_hp: %d band_size_dense: %d band_size_low_rank_dp:%d NT= %d band_p= %d\n", params->band_size_dist, params->band_size_dense_dp, params->band_size_dense_sp, params->band_size_dense_hp, params->band_size_dense, params->band_size_low_rank_dp, params->NT, params->band_p);
        printf("band_size_auto_tuning_termination= %lf band_size_dense_gpu_memory_max= %d exe_file_path= %s\n", params->band_size_auto_tuning_termination, params->band_size_dense_gpu_memory_max, params->exe_file_path);
        printf("max_rank=%d gen=%d comp=%d\n", params->maxrank, params->genmaxrank, params->compmaxrank);
        printf("auto_band=%d sparse=%d kind_of_cholesky=%d gemm_hp=%s gemm_sp=%s datatype_convert=%d left_looking=%d stochastic_rounding=%d\n",
               params->auto_band, params->sparse, params->kind_of_cholesky, hicma_gemm_hp_name(params->gemm_hp),
               hicma_gemm_sp_names[params->gemm_sp],
               params->datatype_convert, params->left_looking, params->enable_stochastic_rounding);
        printf("fp8= %d fp8_enabled= %d fp8_scaling= %d operand_cache= %d flush_subnormals= %d\n", params->fp8, params->fp8_enabled, params->fp8_scaling, params->operand_cache, params->flush_subnormals);
        printf("mx_format= %s mx_native= %d lp_eps= %g\n", hicma_mx_formats[params->mx_format].name, params->mx_native, params->lp_eps);
        if( 6 == params->kind_of_problem) printf("mesh_file=%s, rbf_kernel=%d, numobj=%d, order=%d, radius=%f, density=%f\n", params->mesh_file, params->rbf_kernel, params->numobj, params->order, params->radius, params->density);
        printf("time_slots=%d sigma=%lf beta=%lf nu=%lf beta_time=%lf nu_time=%lf nonsep_param=%lf noise= %lf\n", params->time_slots, params->sigma, params->beta, params->nu, params->beta_time, params->nu_time, params->nonsep_param, params->noise);
        printf("numobj/L= %d gpu_rows= %d gpu_cols= %d accumulation_fp32= %d\n\n", params->numobj, params->gpu_rows, params->gpu_cols, params->accumulation_fp32);
        fflush(stdout);
    }
}

/**
 * @brief Print final execution results and performance statistics
 * 
 * This function displays comprehensive execution results including performance
 * metrics, memory usage, timing information, and analysis results. The output
 * is formatted for easy parsing and analysis of HICMA execution results.
 * 
 * @param argc Number of command line arguments (unused)
 * @param argv Command line arguments (unused)
 * @param params Pointer to HICMA parameters structure
 * @param analysis Pointer to matrix analysis results structure
 * 
 * @note Only rank 0 prints to avoid duplicate output in parallel execution
 * @note Output format is designed for automated result analysis and benchmarking
 */
void hicma_parsec_params_print_final( int argc, char **argv,
        hicma_parsec_params_t *params,
        hicma_parsec_matrix_analysis_t *analysis )
{
    // Only print on rank 0 to avoid duplicate output in parallel execution
    if( 0 == params->rank ) {
        printf("\nR-LO ");
        printf("%d %d %d %d   ", params->N, params->N, params->NB, params->NB);
        printf("%d %d   ", params->HNB, params->HNB);
        printf("%d %d %d %d %d %d   ", params->nodes, params->P, params->Q, params->cores, params->NT, params->adaptive_decision);
        printf("%d %s %.1e %g %d %g   ", params->kind_of_problem, str_problem[params->kind_of_problem], params->fixedacc, params->add_diag, params->fixedrk, params->wave_k);
        printf("%d %d %d %d %d %d  ", params->send_full_tile, params->band_size_dense, params->band_size_dist, params->lookahead, params->reorder_gemm, params->auto_band);
        printf("%d %d %d   ", params->maxrank, params->genmaxrank, params->compmaxrank);
        printf("%lf %lu %lu %llu   ",  params->norm_global, analysis->total_trsm_num, analysis->total_syrk_num, analysis->total_gemm_num);
        printf("%d %lf %lf %lf  ", params->sparse, analysis->initial_density, analysis->density_trsm, analysis->density_gemm);
        printf("%lf %lld   ", (double)analysis->total_memory / 1.0e9, params->total_critical_path_trsm_message);
        printf("%g %d %d   ", params->iavgrk/analysis->initial_density, params->iminrk, params->imaxrk);
        printf("%g %d %d   ", params->iavgrk_auto_band/analysis->initial_density, params->iminrk_auto_band, params->imaxrk_auto_band);
        printf("%g %d %d   ", params->favgrk/analysis->density_trsm, params->fminrk, params->fmaxrk);
        printf("%g %d %d   ", params->iavgrk, params->iminrk, params->imaxrk);
        printf("%g %d %d   ", params->iavgrk_auto_band, params->iminrk_auto_band, params->imaxrk_auto_band);
        printf("%g %d %d   ", params->favgrk, params->fminrk, params->fmaxrk);
        printf("%lf %lf   ", params->memory_per_node, params->memory_per_node_maxrank);
        printf("%lf %lf %lf %lf    ", params->critical_path_time, params->potrf_time, params->trsm_time, params->syrk_time); 
        printf("%lf %lf %lf %lf %lf %lf    ", params->time_starsh, params->time_hicma, params->time_analysis, params->time_opt_band, params->time_regenerate, params->time_reorder);
        printf("%le %le %le %le %le ", (double)params->total_flops, (double)params->total_band, (double)params->total_offband, (double)params->total_path, (double)params->total_offpath);
        printf("%lf %lf %d  ", (double)params->total_band/params->total_offband, (double)params->total_path/params->total_offpath, params->kind_of_cholesky);
        printf("%d %d %d %d %d %d %lf    ", params->gpus, params->band_size_dense_dp, params->band_size_dense_sp, params->band_size_low_rank_dp, hicma_tensor_gemm_mask(params), params->datatype_convert, params->band_size_auto_tuning_termination ); 
        printf("%d %d %d    ", params->band_size_dense_gpu_memory_max, params->band_size_dense_gpu_balance_max, params->band_size_dense_gpu_time_max ); 
        printf("%.0lf %.0lf %.0lf %.0lf %.0lf %.0lf   ", params->nb_dense_dp, params->nb_dense_sp, params->nb_dense_hp, params->nb_dense_fp8, params->nb_low_rank_dp, params->nb_low_rank_sp ); 
        printf("%d %d %d %d    ", params->kind_of_cholesky, params->adaptive_decision, params->adaptive_memory, params->adaptive_maxrank ); 
        printf("%d %lf %lf %lf %lf %lf %lf %lf    ", params->time_slots, params->sigma, params->beta, params->nu, params->beta_time, params->nu_time, params->nonsep_param, params->noise);
        printf("%e %d %d %e %e %e %e ", params->result_accuracy, params->left_looking, params->gpu_type, params->norm_global_diff, params->fixedacc * params->norm_global, params->log_det_dp, params->log_det_mp);
        printf("%lf %lf %lf %d  ", params->time_decision_kernel, params->time_decision_sender, params->time_syrk_app, params->numobj);
        printf("%d %d %d %g %g %d ", params->order, params->nsnp, params->rbf_kernel, params->radius, params->density, params->adaptive_decision_runtime);
        printf("%lu %lu %lu %lu %lu %lu %lu ", params->nb_gemms[DENSE_DP*params->counter_stride], params->nb_gemms[DENSE_SP*params->counter_stride], params->nb_gemms[DENSE_HP*params->counter_stride], params->nb_gemms[LOW_RANK_DP*params->counter_stride], params->nb_gemms[LOW_RANK_SP*params->counter_stride], params->nb_gemms[DENSE_FP8*params->counter_stride], params->nb_datatype_conversions[0]);
        printf("%d ", params->arena_pinned_memory);
        printf("%d ", params->accumulation_fp32);
        printf("%.1f %.1f %.1f ", params->energy_joules[HICMA_ENERGY_GPU], params->energy_joules[HICMA_ENERGY_PKG],
               params->energy_joules[HICMA_ENERGY_DRAM]);
        printf("%s %s ", hicma_gemm_sp_names[params->gemm_sp], hicma_mx_formats[params->mx_format].name);
        printf("GITHASH:%s ", HICMA_PARSEC_REVISION);
        printf("\"");
        for(int i = 0; i < argc; i++){
            printf("%s ",  argv[i]);
        }
        printf("\"");
        printf("\n");
        fflush(stdout);
        fflush(stderr);
    }
}


/**
 * @brief Initialize STARSH kernel parameters for matrix generation
 * 
 * This function initializes the STARSH (Structured Tensor Approximation for 
 * Rapid Scientific Computing) kernel parameters based on the HICMA configuration.
 * It sets up the appropriate kernel function and parameters for the specified
 * problem type, which will be used for generating the test matrices.
 * 
 * @param params_kernel Pointer to STARSH parameters structure to initialize
 * @param params Pointer to HICMA parameters structure
 * @return 0 on success, non-zero on error
 * 
 * @note This function configures different kernel types based on kind_of_problem
 * @note Kernel parameters are extracted from HICMA parameters and validated
 */
int hicma_parsec_kernel_init( starsh_params_t *params_kernel, hicma_parsec_params_t *params )
{
    /* Extract kernel parameters from HICMA configuration */
    int time_slots = params->time_slots;
    double sigma = params->sigma; 
    double beta = params->beta;
    double nu = params->nu;
    double beta_time = params->beta_time;
    double nu_time = params->nu_time;
    double nonsep_param = params->nonsep_param;
    double noise = params->noise;
    double aux_param = 0;
    int ndim;

    int N = params->N;
    int NB = params->NB;
    int kind_of_problem = params->kind_of_problem;
    double add_diag = params->add_diag;
    double wave_k = params->wave_k;
    char *mesh_file = params->mesh_file;
    char *pheno_file = params->pheno_file;
    int rbf_kernel = params->rbf_kernel;
    int numobj = params->numobj;
    int nsnp = params->nsnp;
    int order = params->order;
    double radius = params->radius;
    double density = params->density;
    location* locations;
    double *xycoord;
    double *points;
    int j =0, k=0;

    /* Placement template for particles */
    enum STARSH_PARTICLES_PLACEMENT place = STARSH_PARTICLES_UNIFORM;
    

    /* Set seed */
    srand(0);

    /* Allocate memory */ 
    params_kernel->index = malloc( N * sizeof(STARSH_int) );
    
    /* Index */
    for(STARSH_int i = 0; i < N; ++i)
        params_kernel->index[i] = i;
    

     /* Choose the right problem */
    switch( kind_of_problem ) {
        case 0:
            /* Synthetic matrix with equal ranks */
            params_kernel->kernel = starsh_randtlr_block_kernel;
            double decay = 0.5;
            params->info = starsh_randtlr_generate((STARSH_randtlr **)&params_kernel->data, N, NB, decay,
                    add_diag);
            break;
        case 1:
            /* Semi-synthetic matrix with non-equal ranks
             * electrodynamics application from STARS-H
             */
            ndim = 2;
            params_kernel->kernel = starsh_eddata_block_sin_kernel_2d;
            params->info = starsh_eddata_generate((STARSH_eddata **)&params_kernel->data, N, ndim, wave_k,
                    add_diag, place);
            break;

        case 2:
            /* statistics-2d-sqexp */
            ndim = 2;
            params_kernel->kernel = starsh_ssdata_block_sqrexp_kernel_2d;
            params->info = starsh_ssdata_generate((STARSH_ssdata **)&params_kernel->data, N, ndim,
                    beta, nu, noise,
                    place, sigma);
            break;

        case 3:
            /* statistics-3d-sqexp */
            ndim = 3;
            params_kernel->kernel = starsh_ssdata_block_sqrexp_kernel_3d;
            params->info = starsh_ssdata_generate((STARSH_ssdata **)&params_kernel->data, N, ndim,
                    beta, nu, noise,
                    place, sigma);
            break;

        case 4:
            /* statistics-3d-exp */
            ndim = 3;
            params_kernel->kernel = starsh_ssdata_block_exp_kernel_3d;
            params->info = starsh_ssdata_generate((STARSH_ssdata **)&params_kernel->data, N, ndim,
                    beta, nu, noise,
                    place, sigma);
            break;

        case 5:
            /* electrodynamics-3d-sin */
            ndim = 3;
            params_kernel->kernel = starsh_eddata_block_sin_kernel_3d;
            params->info = starsh_eddata_generate((STARSH_eddata **)&params_kernel->data, N, ndim, wave_k,
                    add_diag, place);
            break;

        case 6:
            /* rbf for covid virus */
            ndim = 3;
            params_kernel->kernel = starsh_generate_3d_virus;
            params->info = starsh_generate_3d_rbf_mesh_coordinates_virus((STARSH_mddata **)&params_kernel->data,
                    mesh_file, N, ndim, rbf_kernel, numobj, 1, add_diag,
                    radius, density, order);
            break;

        case 7:
            /* 3D cube */
            ndim = 3;
            params_kernel->kernel = starsh_generate_3d_cube;
            params->info = starsh_generate_3d_rbf_mesh_coordinates_cube((STARSH_mddata **)&params_kernel->data,
                    N, ndim, rbf_kernel, 1, add_diag, radius, order);
            break;

#ifdef GSL
        case 8:
            /* statistics-2d-space-matern */
            place = STARSH_PARTICLES_OBSOLETE1;
            ndim = 2;
            params_kernel->kernel = starsh_ssdata_block_matern_kernel_2d_simd;
            params->info = starsh_ssdata_generate((STARSH_ssdata **)&params_kernel->data, N, ndim,
                    beta, nu, noise,
                    place, sigma);

            /* stop gsl error handler */
            gsl_set_error_handler_off();

            break;

        case 9:
            /* statistics-2d-spacetime-matern */
            place = STARSH_PARTICLES_OBSOLETE5;
            ndim = 2;
            params_kernel->kernel = starsh_ssdata_block_space_time_kernel_2d_simd;
            //Matrix size: N but number of locs is N/time_slots
            params->info = starsh_ssdata_generate_space_time((STARSH_ssdata **)&params_kernel->data, N, ndim, 
                    beta, nu, noise, place, sigma, beta_time, nu_time, nonsep_param, aux_param, time_slots);

            /* stop gsl error handler */
            gsl_set_error_handler_off();

            break;

        case 10:
            // statistics-2d-spacetime-matern-real
            place = STARSH_PARTICLES_OBSOLETE5;
            ndim = 2;
            N = countlines(mesh_file);
            locations = (location *)readLocsFile3d(mesh_file, N);
            //Allocate memory
            xycoord = (double *) malloc( 3 * N * sizeof(double));

            for (int i = 0; i < N; i++){
                xycoord[i] = locations->x[j];
                xycoord[N+i] = locations->y[j];
                xycoord[2*N+i] = locations->z[j];
                k++;
                j++;
            }

            params_kernel->kernel = starsh_ssdata_block_space_time_kernel_2d_simd;
            params->info = starsh_ssdata_generate_space_time_real((STARSH_ssdata **)&params_kernel->data, N, ndim, xycoord,
                    beta, nu, noise, place, sigma, beta_time, nu_time, nonsep_param, aux_param, time_slots);

            // stop gsl error handler
            gsl_set_error_handler_off();

            break;

        case 11:
            // statistics-2d-spacetime-matern-real-exageo
            place = STARSH_PARTICLES_OBSOLETE5;
            points = params->points;
            ndim = 2;

            params_kernel->kernel = starsh_ssdata_block_space_time_kernel_2d_simd;
            params->info = starsh_ssdata_generate_space_time_real_exageo((STARSH_ssdata **)&params_kernel->data, N, ndim, points,
                    beta, nu, noise, place, sigma, beta_time, nu_time, nonsep_param, aux_param, time_slots);

            // stop gsl error handler
            gsl_set_error_handler_off();

            break;

        case 12:
            /* statistics-2d-space-matern-real */
            ndim = 2;
            N = countlines(mesh_file);
            locations = (location *)readLocsFile(mesh_file, N);

            //Allocate memory
            xycoord = (double *) malloc( ndim * N * sizeof(double));

            for (int i = 0; i < N; i++){
                xycoord[i] = locations->x[j];
                xycoord[N+i] = locations->y[j];
                //fprintf(stderr, " %f, %f, %f",xycoord[i] , xycoord[N+i] );
                k++;
                j++;
            }
            params_kernel->kernel = starsh_ssdata_block_matern_kernel_2d_simd;
            params->info = starsh_ssdata_generate_real((STARSH_ssdata **)&params_kernel->data, N, ndim, xycoord,
                    beta, nu, noise,
                    place, sigma);

            /* stop gsl error handler */
            gsl_set_error_handler_off();

            break;

        case 13:
            /* statistics-2d-space-matern-real-exageo */
            ndim = 2;
            points = params->points;

            params_kernel->kernel = starsh_ssdata_block_matern_kernel_2d_simd;
            params->info = starsh_ssdata_generate_real_exageo((STARSH_ssdata **)&params_kernel->data, N, ndim, points,
                    beta, nu, noise,
                    place, sigma);

            /* stop gsl error handler */
            gsl_set_error_handler_off();

            break;
#else
        case 8: case 9: case 10: case 11: case 12: case 13:
            fprintf(stderr,
                    "Problem type %d (%s) requires GSL support, but this build was configured without GSL.\n"
                    "Load GSL (for example, 'module load gsl'), reconfigure, and rebuild.\n",
                    params->kind_of_problem, str_problem[params->kind_of_problem]);
            return -1;
#endif

        case 14:
            /* gene random */
            //ndim = nsnp;
            //params_kernel->kernel = starsh_generate_gene_matrix;
            //params->info = starsh_generate_random_krr_gene((STARSH_genedata **)&params_kernel->data,
            //       N, nsnp, rbf_kernel, 1, add_diag, radius, order);
            //printf("N:%d, nsnap:%d, rbf_kernel:%d, add_diag:%f, radius:%f", N, nsnp, rbf_kernel, add_diag, radius);
            if(params->rank == 0) printf("\nGenerate random Genotype data in inside parsec!!\n");
            break;

        case 15:
            /* gene file */
            //ndim = nsnp;
            //params_kernel->kernel = starsh_generate_gene_matrix;
            //params->info = starsh_generate_krr_gene((STARSH_genedata **)&params_kernel->data, mesh_file,
            //        N, nsnp, rbf_kernel, 1, add_diag, radius, order);
            if(params->rank == 0) printf("\nRead Genotype data in inside parsec using method in the paper!!\n");
            break;

        default:
            fprintf(stderr, "Wrong value of \"kind_of_problem\" parameter\n");
            return -1;
    }

    if( params->info != 0 )
    {
        fprintf(stderr, "Problem was NOT generated (wrong parameters)\n");
        exit(1);
    }

    return 0;
}


/**
 * @brief Validate and adjust HICMA parameters based on configuration
 * 
 * This function performs comprehensive parameter validation and adjustment
 * based on the selected computation mode, hardware capabilities, and
 * problem characteristics. It ensures parameter consistency and sets
 * appropriate defaults for different computation scenarios.
 * 
 * @param params Pointer to HICMA parameters structure to validate
 * @return 0 on success, non-zero on error
 */
int hicma_parsec_params_check( hicma_parsec_params_t *params )
{
    /* ===========================================
     * Basic parameter validation
     * =========================================== */

    if( params->promotion_pool < -1 ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "--promotion_pool %d: -1 (auto), 0 (off) or a number of buffers\n" RESET,
                    params->promotion_pool);
        }
        exit(1);
    }

    // If adaptive decision during runtime
    if( params->adaptive_decision_runtime != 0 ) {
        /* The runtime-decision GPU GEMM converts/copies operands with C's edge
         * sizes and assumes ld == rows, which is only right for full tiles. */
        if( params->N % params->NB != 0 ) {
            if( 0 == params->rank ) {
                fprintf(stderr, RED "adaptive_decision_runtime requires N (%d) to be a multiple of NB (%d)\n" RESET,
                        params->N, params->NB);
            }
            exit(1);
        }
        params->kind_of_cholesky = DENSE_MP_GPU_FP8_ADAPTIVE;
        //params->adaptive_decision = 1; 
        params->datatype_convert = 0;
        //params->adaptive_memory = 0;
        params->band_size_dense = params->NT;
        if( 0 == params->rank ) {
            fprintf( stderr, RED "kind_of_cholesky=DENSE_MP_GPU_FP8_ADAPTIVE, adaptive_decision=%d, datatype_convert=%d, adaptive_memory=%d, band_size_dense=%d\n" RESET, params->adaptive_decision, params->datatype_convert, params->adaptive_memory, params->band_size_dense);
        }
    }

    //if(GENOMICS || DEBUG_INFO || params->check) {
    if(GENOMICS || DEBUG_INFO) {
        params->adaptive_memory = 0;
    }

    // Get the right kind_of_cholesky
    if(params->auto_band) {
        params->kind_of_cholesky = DENSE_TLR_MP;
        if( params->rank == 0 ) {
            fprintf(stderr, RED "Auto_band enabled, so kind_of_cholesky = DENSE_TLR_MP\n" RESET);
        }
    }

    // Validate lookahead parameter (must be >= -1, where -1 means auto-tune)
    assert(params->lookahead >= -1);
    assert(params->trmm_window >= -1);

    /* ===========================================
     * Compile-time configuration adjustments
     * =========================================== */

#if GENOMICS
    // Gene-specific configuration: disable double precision dense computation
    params->band_size_dense_dp = 0;
#endif

#if defined(ENABLE_SANITIZER)
    // Sanitizer mode: notify user about debugging mode
    if( params->rank == 0 ) {
        fprintf(stderr, RED "ENABLE_SANITIZER enabled\n" RESET);
    }
#endif

#if GENERATE_RANDOM_DATA
    // Random data generation: disable correctness checking
    if( params->rank == 0 && params->check ) {
        fprintf(stderr, RED "Disable check if GENERATE_RANDOM_DATA\n" RESET);
    }
    params->check = 0;
#endif

    /* ===========================================
     * Performance warnings and recommendations
     * =========================================== */
    
    // Warn about tile size importance for performance
    if( params->rank == 0 && params->verbose ) {
        fprintf(stderr, "Tile size is very important to performance, especially for Low-rank. Make sure to tune the tile size for performance\n");
    }

    /* ===========================================
     * Sparse computation configuration
     * =========================================== */
    
    // Configure Cholesky type based on sparsity level
    if( SPARSE_NORMAL == params->sparse ) {
        // General sparse TLR double precision
        params->kind_of_cholesky = SPARSE_TLR_DP_GENERAL;
        if( params->rank == 0 ) {
            fprintf(stderr, RED "params->kind_of_cholesky is set to SPARSE_TLR_DP_GENERAL\n" RESET);
        }
    } else if( params->sparse >= SPARSE_BALANCE ) {
        // Balanced sparse TLR double precision
        params->kind_of_cholesky = SPARSE_TLR_DP_BALANCE;
        if( params->rank == 0 ) {
            fprintf(stderr, RED "params->kind_of_cholesky is set to SPARSE_TLR_DP_BALANCE\n" RESET);
        }
    } 
   
    /* ===========================================
     * Hardware capability validation
     * =========================================== */
    
    // Check half-precision support on CPU
    if( HAVE_HP && !HAVE_HP_CPU && params->gpus < 1 ) {
        if( params->rank == 0 && params->verbose ) {
            fprintf(stderr, "No native FP16 on this CPU: half-precision tiles are emulated (accuracy only, no speed-up)\n");
        }
    }

    /* If ADAPTIVE_CONVERT */
    if( ADAPTIVE_CONVERT == params->datatype_convert ) {
        //params->kind_of_cholesky = DENSE_MP_GPU;
        params->band_size_dense = params->NT;
        if( params->rank == 0 ) {
            fprintf(stderr, RED "ADAPTIVE_CONVERT is selected, so the right one (-w 5 / DENSE_MP_GPU) needs to choose !\n" RESET);
        }
    }

    /* Disable datatype_convert */
    if( params->kind_of_cholesky != DENSE_MP_BAND && params->datatype_convert == SENDER_CONVERT ) { 
        if( params->rank == 0 ) {
            fprintf(stderr, YEL "Warning: datatype_convert is only supported in DENSE_MP_BAND\n" RESET);
        }
        exit(1);
    }

    /* Workspaces (pools, GPU scratch) are sized by compmaxrank while HCORE
     * caps the ranks at maxrank: keep compmaxrank >= maxrank */
    if( params->compmaxrank < params->maxrank ) {
        if( params->rank == 0 ) {
            fprintf(stderr, RED "compmaxrank= %d is smaller than maxrank= %d: setting compmaxrank= %d\n" RESET,
                    params->compmaxrank, params->maxrank, params->maxrank);
        }
        params->compmaxrank = params->maxrank;
    }

    /* If maxrank > NB / 2, it's better to enable band_size_dense auto tuning */ 
    if( params->maxrank > params->NB / 2 ) {
        if( params->rank == 0 )
            fprintf(stderr, RED "maxrank= %d is bigger than NB/2, it's better to enable band_size auto tuning by -E 1. Also, maxrank could be reset after band_size_dense auto-tuning by -A 1\n" RESET, params->maxrank);
    }

    /* If sparse, disabled auto_band tuning and set band_size_dense to 1 */ 
    if( params->sparse ) {
        /* --sparse selects the double-precision kinds 6/7 (above), which have
         * no single-precision workspaces or FP64->FP32 conversion: the
         * adaptive decisions would mark tiles LOW_RANK_SP that they cannot run */
        if( params->adaptive_decision || params->adaptive_decision_runtime ) {
            if( 0 == params->rank ) {
                fprintf(stderr, RED "ERROR: --sparse %d runs the double-precision Cholesky kind %d: "
                        "--adaptive_decision and --adaptive_decision_runtime are not supported with it\n" RESET,
                        params->sparse, params->kind_of_cholesky);
            }
            exit(1);
        }
        params->auto_band = 0;
        params->band_size_dense_dp = 1;
        params->band_size_dense_sp = 1;
        params->band_size_dense = 1;
        params->band_size_low_rank_dp = params->NT;
        if( params->rank == 0 && params->verbose) {
            printf(YEL "%d: Disable auto-tuning band_size_dense and set band_size_dense = 1 at the beginning\n" RESET, __LINE__);
            fflush(stdout);
        }
    }

    /* If mixed-precision of DP/SP/HP */
    if( DENSE_MP_BAND == params->kind_of_cholesky ) {
        params->auto_band = 0;
        params->band_size_dense = params->NT;
        params->band_size_low_rank_dp = params->NT;
        if( params->rank == 0 && params->verbose) {
            printf(YEL "%d: mixed DP/SP/HP: disable auto-tuning band_size_dense and set band_size_dense = NT at the beginning\n" RESET, __LINE__);
            fflush(stdout);
        }
    }

    /* If mixed-precision of SP/HP */ 
    if( DENSE_SP_HP_BAND == params->kind_of_cholesky || DENSE_MP_GPU_FP8_SP == params->kind_of_cholesky ) {
        params->auto_band = 0;
        params->band_size_dense_dp = 0;
        params->band_size_dense = params->NT;
        params->band_size_low_rank_dp = params->NT;
        if( params->rank == 0 && params->verbose) {
            printf(YEL "%d: mixed SP/HP: disable auto-tuning band_size_dense and set band_size_dense_dp = 0, band_size_dense = params->band_size_low_rank_dp = NT at the beginning\n" RESET, __LINE__);
            fflush(stdout);
        }
        if( params->band_size_dense_sp > params->band_size_dense )
            params->band_size_dense_sp = params->band_size_dense;
    }

    /* If auto select band_size_dense, band_size_dense set to 1 at the beginning */
    if( params->auto_band ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        if( params->gpus > 0 ) {
            if( params->rank == 0 && params->verbose ) {
                printf(YEL "%d: on GPU auto_band set to 1\n" RESET, __LINE__);
                fflush(stdout);
            }

            params->auto_band = 1;

            /* Update the termination factor if on GPU */
            hicma_parsec_performance_testing_cpu_gpu( params );
        }
#endif

        if( params->rank == 0 && params->verbose) {
            printf(YEL "%d: Auto-tuning band_size_dense, set band_size_dense_dp = band_size_dense_sp = band_size_dense = %d and band_size_low_rank_dp = NT at the beginning\n" RESET, __LINE__, params->auto_band);
            fflush(stdout);
        }

        params->band_size_dense_dp = params->auto_band;
        params->band_size_dense_sp = params->auto_band;
        params->band_size_dense = params->auto_band;
        params->band_size_low_rank_dp = params->NT;
    }

    /* If allocate memory for band continually, set band_size_dist = band_size_dense */
#if BAND_MEMORY_CONTIGUOUS
    if( params->rank == 0) {
        printf(YEL "%d: Allocate memory on band contiguous on each process, and set band_size_dist = band_size_dense\n" RESET, __LINE__);
        fflush(stdout);
    }
    params->band_size_dist_provided = 0;
    params->band_size_dist = params->band_size_dense;
#endif

    if( 0 == params->rank && params->verbose && params->band_size_dense != params->band_size_dist )
        printf("Band distribution (%d) is different from band dense (%d)\n", params->band_size_dist, params->band_size_dense);

    /* Re-order GEMM is not support now */
    assert( 0 == params->reorder_gemm );
    if( params->reorder_gemm ) {
        if( params->rank == 0 && params->verbose ) {
            printf(YEL "%d: Re-order gemm, set band_size_dense = 1 at the beginning\n" RESET, __LINE__);
            fflush(stdout);
        }
        params->band_size_dense = 1;
    }

    /* reset params of band_size */
    if( params->band_size_dense_dp >= params->NT ) {
        if( params->rank == 0 && params->verbose ) {
            printf(YEL "%d: Set band_size_dense_dp, band_size_dense_sp, band_size_dense, and band_size_low_rank_dp to NT\n" RESET, __LINE__);
            fflush(stdout);
        }
        params->band_size_dense_dp = params->NT;
        params->band_size_dense_sp = params->NT;
        params->band_size_dense = params->NT;
        params->band_size_low_rank_dp = params->NT;
    } else if( params->band_size_dense_sp >= params->NT ) {
        if( params->rank == 0 && params->verbose ) {
            printf(YEL "%d: Set band_size_dense_sp, band_size_dense, and band_size_low_rank_dp to NT\n" RESET, __LINE__);
            fflush(stdout);
        }
        params->band_size_dense_sp = params->NT;
        params->band_size_dense = params->NT;
        params->band_size_low_rank_dp = params->NT;
    } else if( params->band_size_dense >= params->NT ) {
        if( params->rank == 0 && params->verbose ) {
            printf(YEL "%d: Set band_size_dense, and band_size_low_rank_dp to NT\n" RESET, __LINE__);
            fflush(stdout);
        }
        params->band_size_dense = params->NT;
        params->band_size_low_rank_dp = params->NT;
    } else if( params->band_size_low_rank_dp >= params->NT ) {
        if( params->rank == 0 && params->verbose ) {
            printf(YEL "%d: Set band_size_low_rank_dp to NT\n" RESET, __LINE__);
            fflush(stdout);
        }
        params->band_size_low_rank_dp = params->NT;
    }

    /* Kinds 1 and 2 are the tile low-rank Cholesky, but the default dense band
     * is the whole matrix */
    if( 0 == params->rank && params->NT > 1 && params->band_size_dense >= params->NT && !params->auto_band
        && (DENSE_TLR_MP == params->kind_of_cholesky || DENSE_TLR_DP == params->kind_of_cholesky) ) {
        fprintf(stderr, YEL "Every tile is dense (dense band of %d tiles): pass --band_dense 1 or --auto_band 1 "
                "for low-rank tiles\n" RESET, params->NT);
    }

#if !GENOMICS
    /* Kinds 5, 8 and 10 factorize an FP32 diagonal tile in FP32, but their
     * potrf_dpotrf_send converts the factor from FP64 to FP32 for the TRSMs
     * whenever decisions_send[k,k] != DENSE_DP, reading the FP32 factor as
     * FP64: the factorization broke down (info = NB+1). Kind 9 has FP32
     * diagonal tiles. (GENOMICS sets band_size_dense_dp = 0 itself.) */
    if( params->band_size_dense_dp < 1
        && (DENSE_MP_GPU == params->kind_of_cholesky
            || DENSE_MP_GPU_FP8 == params->kind_of_cholesky
            || DENSE_MP_GPU_FP8_ADAPTIVE == params->kind_of_cholesky) ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "ERROR: --band_dense_dp %d is not supported with --kind_of_cholesky %d, "
                    "whose diagonal tiles must be FP64: use --kind_of_cholesky 9 for FP32 diagonal tiles\n" RESET,
                    params->band_size_dense_dp, params->kind_of_cholesky);
        }
        exit(1);
    }
#endif

    /* Check band_size_* */
    assert( params->band_size_dense >= 1 );
    assert( params->band_size_dense_dp <= params->band_size_dense_sp );
    assert( params->band_size_dense_sp <= params->band_size_dense );
    assert( params->band_size_dense <= params->band_size_low_rank_dp ); 

    /* Warning of gather flops */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( params->rank == 0 && params->verbose && params->gpus > 0 ) {
        printf(YEL "%d: flops in not gathered on GPU\n" RESET, __LINE__);
        fflush(stdout);
    }
#endif

#if !BAND_MEMORY_CONTIGUOUS
    /* Make sure if band_size_dense is bigger enough, set 2DBCDD instead of band distribution */
    if( (params->band_size_dense > params->P || params->band_size_dist > params->P) && params->band_size_dist < 1 ) {
        int tmp_band_size_dist = params->band_size_dist;
        if( params->sparse ) {
            params->band_size_dist = 1;
        } else {
            params->band_size_dist = 0;
        }
        VERBOSE_PRINT(params->rank, params->verbose,
                (RED "band_size_dense= %d or band_size_dist= %d is bigger than P= %d so set distribution to 2DBCDD instead of band distribution by -d %d\n" RESET, 
                 params->band_size_dense, tmp_band_size_dist, params->P, params->band_size_dist));
    }
#endif

    /* Check if set the distribution seperately
     * if auto band tuning, then set band_size_dist = band_size_dense,
     * because of process of regenerating matrix */
    if( -1 == params->band_size_dist ) {
        params->band_size_dist_provided = 0;
        params->band_size_dist = params->band_size_dense;
    }

    /* ed-3d-sin and md-3d-cube are not tested so disable them */
    /*if( 5 == params->kind_of_problem || 7 == params->kind_of_problem ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "-D 5 (ed-3d-sin) and -D 7 (md-3d-cube) are not tested so they are disabled\n" RESET);
        }
        exit(0);
    }*/

    /* left_looking */
    if( params->left_looking < 0 ) {
        if( 0 == params->rank ) {
            fprintf(stderr, RED "left_looking should be non-negative\n" RESET);
        }
        exit(1);
    }

    /* GPU GEMM types (parse_arguments checks the names): refuse what the
     * chosen path does not implement. BF16 is in the dense 16-bit GEMM only,
     * not in the low-rank GEMMs or the kind-3 band kernel, and it cannot read
     * the FP16 tiles that --datatype_convert 2 sends; the run-time decision
     * GEMM keeps C in FP32 (fp16); fp16_c16 is the TRMM's (hicma_parsec_potrf
     * refuses it). */
    {
        const hicma_gemm_hp_t t = params->gemm_hp;
        const char *error = NULL;
        if( hicma_gemm_hp_is_bf16(t)
            && (params->auto_band || params->band_size_dense < params->NT || params->sparse
                || DENSE_MP_BAND == params->kind_of_cholesky || ADAPTIVE_CONVERT == params->datatype_convert) ) {
            error = "BF16 needs every tile dense (--band_dense >= NT, no --auto_band or --sparse), "
                    "a kind other than 3, and no --datatype_convert 2";
        } else if( params->adaptive_decision_runtime && DENSE_MP_GPU_FP8_ADAPTIVE == params->kind_of_cholesky
                   && HICMA_GEMM_HP_FP16 != t ) {
            error = "the run-time decisions (--adaptive_decision_runtime) keep C in FP32: fp16 only";
        }
        if( NULL != error ) {
            if( 0 == params->rank )
                fprintf(stderr, RED "--gemm_hp %s: %s\n" RESET, hicma_gemm_hp_name(t), error);
            exit(1);
        }
    }

#if defined(PARSEC_HAVE_DEV_RECURSIVE_SUPPORT)
    // TODO https://github.com/ICLDisco/parsec/issues/541
    params->HNB = params->NB;
    if( params->rank == 0 ) {
        fprintf(stderr, RED "Disable recursive now !!!\n" RESET);
    }
#endif

    return 0; 
}


/**
 * @brief Initialize data descriptors and GPU workspace
 * 
 * This function initializes all data descriptors required for HICMA computation,
 * including matrix descriptors for different precision types, band structures,
 * and GPU workspace allocation. It sets up the distributed data layout
 * and allocates memory based on the computation mode.
 * 
 * @param data Pointer to HICMA data structure to initialize
 * @param params Pointer to HICMA parameters structure
 * @return 0 on success, non-zero on error
 */
int hicma_parsec_data_init( hicma_parsec_data_t *data, hicma_parsec_params_t *params )
{
    /* ===========================================
     * Extract commonly used parameters
     * =========================================== */
    
    int rank = params->rank; 
    int N = params->N;
    int NB = params->NB;
    int NT = params->NT;
    int RHS = params->RHS;
    int SNP = params->nsnp;
    int P = params->P;
    int nodes = params->nodes;
    int uplo = params->uplo;
    int band_size_dist = params->band_size_dist;
    int band_p = params->band_p;
    int auto_band = params->auto_band;
    int band_size_dense = params->band_size_dense;
    int sparse = params->sparse;
    int verbose = params->verbose;

    /* ===========================================
     * Initialize dense matrix descriptor (dcAd)
     * =========================================== */
    
    // Initialize symmetric block-cyclic matrix descriptor for dense computation
#if GENOMICS
    // Gene computation: use single precision
    parsec_matrix_sym_block_cyclic_init(&data->dcAd, PARSEC_MATRIX_FLOAT,
            rank, NB, NB, N, N, 0, 0,
            N, N, P, nodes/P, uplo);
#else
    // General computation: use double precision
    parsec_matrix_sym_block_cyclic_init(&data->dcAd, PARSEC_MATRIX_DOUBLE,
            rank, NB, NB, N, N, 0, 0,
            N, N, P, nodes/P, uplo);
#endif

    /* ===========================================
     * Initialize matrix copy for prediction/checking
     * =========================================== */
    
#if PREDICTION || CHECKSOLVE && GENOMICS
    // Initialize block-cyclic matrix copy for gene prediction/checking
    parsec_matrix_block_cyclic_init(&data->dcAcpy, PARSEC_MATRIX_FLOAT, PARSEC_MATRIX_TILE,
            rank, NB, NB, N, N, 0, 0,
            N, N, P, nodes/P, 1, 1, 0, 0);
#endif

    /* ===========================================
     * Conditional memory allocation for dense matrices
     * =========================================== */
    
    // Allocate memory for dense computation when band size covers entire matrix:
    // from here on the matrix is dcAd (hicma_parsec_matrix_A)
    params->dense_contiguous = (band_size_dense >= NT && 0 == auto_band && !params->adaptive_memory);
    if( params->dense_contiguous ) {
        
        // Allocate memory for dense matrix descriptor
#if !GENOMICS
        size_t allocate_size = (size_t)data->dcAd.super.nb_local_tiles *
                (size_t)data->dcAd.super.bsiz *
                (size_t)parsec_datadist_getsizeoftype(data->dcAd.super.mtype);
        data->dcAd.mat = parsec_data_allocate(allocate_size);
        // Register memory in advance
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        /* Pin the whole matrix once for the GPU transfers; if that fails they
         * use pageable memory */
        params->dcAd_host_registered = 0;
        if( params->gpus > 0 && cudaSuccess == cudaHostRegister(data->dcAd.mat, allocate_size, cudaHostRegisterDefault) ) {
            params->dcAd_host_registered = 1;
        }
        hicma_parsec_no_host_registration(&data->dcAd.super.super);
#endif
        
#endif

        // Allocate memory for matrix copy if needed for prediction/checking
#if PREDICTION || CHECKSOLVE
        data->dcAcpy.mat = parsec_data_allocate((size_t)data->dcAcpy.super.nb_local_tiles *
                (size_t)data->dcAcpy.super.bsiz *
                (size_t)parsec_datadist_getsizeoftype(data->dcAcpy.super.mtype));
        parsec_data_collection_set_key(&data->dcAcpy.super.super, "dcAcpy");
        hicma_parsec_register_host_memory(&data->dcAcpy.super.super);
#endif

        // Notify user about dense memory allocation strategy
        if( params->rank == 0 && params->verbose ) {
            printf("Matrix is dense (band_size_dense >= NT) and auto_band is disabled, so memory is allocated continuously using dcAd instead\n");
            fflush(stdout);
        }
    }

    parsec_data_collection_set_key(&data->dcAd.super.super, "dcAd");

    /* dcA data descriptor */
    parsec_matrix_sym_block_cyclic_init(&data->dcA.off_band, PARSEC_MATRIX_DOUBLE,
            rank, NB, NB, N, N, 0, 0,
            N, N, P, nodes/P, uplo);

    /* Init band */
    parsec_matrix_block_cyclic_init(&data->dcA.band, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
            rank, NB, NB, NB*band_size_dist, N, 0, 0,
            NB*band_size_dist, N, band_p, nodes/band_p,
            1, 1, 0, 0);

#if BAND_MEMORY_CONTIGUOUS
    /* Allocate memory on band */
    if( band_size_dense < NT || auto_band != 0 || params->adaptive_memory ) {
        data->dcA.band.mat = parsec_data_allocate((size_t)data->dcA.band.super.nb_local_tiles *
                (size_t)data->dcA.band.super.bsiz *
                (size_t)parsec_datadist_getsizeoftype(data->dcA.band.super.mtype));
    }
#endif

    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcA, "dcA_off_band");
    parsec_data_collection_set_key(&data->dcA.band.super.super, "dcA_band");

    /* dcAr data descriptor */
    parsec_matrix_sym_block_cyclic_init(&data->dcAr.off_band, PARSEC_MATRIX_INTEGER,
            rank, 1, 1, NT, NT, 0, 0,
            NT, NT, P, nodes/P, uplo);

    /* Init band */
    parsec_matrix_block_cyclic_init(&data->dcAr.band, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
            rank, 1, 1, band_size_dist, NT, 0, 0,
            band_size_dist, NT, band_p, nodes/band_p,
            1, 1, 0, 0);

    /* Allocate memory on band */
    data->dcAr.band.mat = parsec_data_allocate((size_t)data->dcAr.band.super.nb_local_tiles *
            (size_t)data->dcAr.band.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcAr.band.super.mtype));

    /* Allocate memory off band */
    data->dcAr.off_band.mat = parsec_data_allocate((size_t)data->dcAr.off_band.super.nb_local_tiles *
            (size_t)data->dcAr.off_band.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcAr.off_band.super.mtype));

    /* Init two_dim_block_cyclic_band_t structure */
    if( (auto_band || band_size_dense > 1) && NOT_SPARSE == sparse && band_size_dist )
        hicma_parsec_parsec_matrix_sym_block_cyclic_band_init( &data->dcAr, nodes, rank, band_size_dist );
    else
        parsec_matrix_sym_block_cyclic_band_init( &data->dcAr, nodes, rank, band_size_dist );
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcAr, "dcAr_off_band");
    parsec_data_collection_set_key(&data->dcAr.band.super.super, "dcAr_band");

    /* Initialize dcAr to negtive, used to gather rank using MPI_Gather / MPI_Gatherv */
    for(int i = 0; i < data->dcAr.band.super.nb_local_tiles; i++)
        ((int *)data->dcAr.band.mat)[i] = -1;
    for(int i = 0; i < data->dcAr.off_band.super.nb_local_tiles; i++)
        ((int *)data->dcAr.off_band.mat)[i] = -1;

    /* Gather rank info during Cholesky if PRINT_RANK*/
    /* dcRank data descriptor : init_rank, min_rank, max_rank, final_rank */
    parsec_matrix_sym_block_cyclic_init(&data->dcRank.off_band, PARSEC_MATRIX_INTEGER,
                                  rank, 1, RANK_MAP_BUFF, NT, RANK_MAP_BUFF*NT, 0, 0,
                                  NT, RANK_MAP_BUFF*NT, P, nodes/P, uplo);

    /* Init band */
    parsec_matrix_block_cyclic_init(&data->dcRank.band, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
                              rank, 1, RANK_MAP_BUFF, band_size_dist, RANK_MAP_BUFF*NT, 0, 0,
                              band_size_dist, RANK_MAP_BUFF*NT, band_p, nodes/band_p,
                              1, 1, 0, 0);

    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcRank, "dcRank_super");
    parsec_data_collection_set_key(&data->dcRank.band.super.super, "dcRank_band");

    if( 0 == rank && verbose ) { printf("%d: Dense diagonal, U, V, rank Matrices are allocated\n", __LINE__); fflush(stdout); }

    /* Allocate memory for GPU workspace */
#if (defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT))
    gpu_temporay_buffer_init( data, params, NB, NB, params->compmaxrank, params->kind_of_cholesky );
#endif

    /* dcFake to control process rank working on*/
    parsec_matrix_block_cyclic_init(&data->dcFake, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
            rank, 1, 1, 1, nodes, 0, 0,
            1, nodes, 1, nodes, 1, 1, 0, 0);
    data->dcFake.mat = parsec_data_allocate((size_t)data->dcFake.super.nb_local_tiles *
            (size_t)data->dcFake.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcFake.super.mtype));
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcFake, "dcFake");
    /* It only places tasks on ranks: no GPU task moves it */
    hicma_parsec_no_host_registration((parsec_data_collection_t*)&data->dcFake);

    /* Init two_dim_block_cyclic_band_t structure */
    if( (auto_band || band_size_dense > 1) && NOT_SPARSE == sparse && band_size_dist ) {
        hicma_parsec_parsec_matrix_sym_block_cyclic_band_init( &data->dcA, nodes, rank, band_size_dist );
        hicma_parsec_parsec_matrix_sym_block_cyclic_band_init( &data->dcRank, nodes, rank, band_size_dist );
    } else {
        parsec_matrix_sym_block_cyclic_band_init( &data->dcA, nodes, rank, band_size_dist );
        parsec_matrix_sym_block_cyclic_band_init( &data->dcRank, nodes, rank, band_size_dist );
    }

#if GENOMICS
    /* desc for pheno, X, and prediction*/

    parsec_matrix_block_cyclic_init(&data->dcB, PARSEC_MATRIX_FLOAT, PARSEC_MATRIX_TILE,
            rank, NB, RHS, N, RHS, 0, 0,
            N, RHS, P, nodes/P, 1, 1, 0, 0);
    data->dcB.mat = parsec_data_allocate((size_t)data->dcB.super.nb_local_tiles *
            (size_t)data->dcB.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcB.super.mtype));   
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcB, "dcB");
    hicma_parsec_register_host_memory((parsec_data_collection_t*)&data->dcB);

    parsec_matrix_block_cyclic_init(&data->dcX, PARSEC_MATRIX_FLOAT, PARSEC_MATRIX_TILE,
            rank, NB, RHS, N, RHS, 0, 0,
            N, RHS, P, nodes/P, 1, 1, 0, 0);
    data->dcX.mat = parsec_data_allocate((size_t)data->dcX.super.nb_local_tiles *
            (size_t)data->dcX.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcX.super.mtype));   
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcX, "dcX");
    hicma_parsec_register_host_memory((parsec_data_collection_t*)&data->dcX);

    parsec_matrix_block_cyclic_init(&data->dcP, PARSEC_MATRIX_FLOAT, PARSEC_MATRIX_TILE,
            rank, NB, RHS, N, RHS, 0, 0,
            N, RHS, P, nodes/P, 1, 1, 0, 0);
    data->dcP.mat = parsec_data_allocate((size_t)data->dcP.super.nb_local_tiles *
            (size_t)data->dcP.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(data->dcP.super.mtype));   
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcP, "dcP");
    hicma_parsec_register_host_memory((parsec_data_collection_t*)&data->dcP);

#endif

    return 0;
}

/**
 * @brief Automatic tuning of dense band size for optimal performance
 * 
 * This function automatically determines the optimal dense band size for the
 * Cholesky factorization algorithm. It performs a search over different band
 * sizes to find the configuration that provides the best performance for the
 * given problem size and system configuration.
 * 
 * The auto-tuning process:
 * - Temporarily disables GPU acceleration for accurate CPU-only benchmarking
 * - Tests different band sizes using binary search or linear search
 * - Selects the band size that minimizes execution time
 * - Re-enables GPU acceleration after tuning is complete
 * 
 * @param parsec PaRSEC context for distributed computation
 * @param data Pointer to HICMA data structures containing matrix descriptors
 * @param params Pointer to HICMA parameters (modified during tuning)
 * @param params_kernel Pointer to STARSH kernel parameters
 * @return 0 on success, non-zero on error
 * 
 * @note This function modifies params->band_size_dense if a better size is found
 * @note GPU acceleration is temporarily disabled during the tuning process
 * @note Memory allocation may be adjusted based on the new band size
 */
int hicma_parsec_band_size_dense_auto_tuning( parsec_context_t *parsec,
        hicma_parsec_data_t *data,
        hicma_parsec_params_t *params,
        starsh_params_t *params_kernel )
{
    /* If disabled, just return */
    if( 0 == params->auto_band ) return 0;

    int rank = params->rank;
    int nodes = params->nodes;
    int N = params->N;
    int NT = params->NT;
    int NB = params->NB;
    int *rank_array = params->rank_array;
    int band_p = params->band_p;
    int band_size_dense = params->band_size_dense;
    int uplo = params->uplo;
    int nb_gpus = params->gpus;

    /* Set number of GPUs to 0 to disable GPU in band_size_auto_tuning */
    // TODO
    params->gpus = 0;

    /* Find the best band_size_dense */
    int band_size_dense_opt;
    if( params->gpus > 0 ) { 
        band_size_dense_opt = parsec_band_size_dense_auto_tuning_binary_search(parsec,
                (parsec_tiled_matrix_t*)&data->dcAr,
                (parsec_tiled_matrix_t*)&data->dcFake,
                rank_array, params );
    } else {
        band_size_dense_opt = parsec_band_size_dense_auto_tuning(parsec,
                (parsec_tiled_matrix_t*)&data->dcAr,
                (parsec_tiled_matrix_t*)&data->dcFake,
                rank_array, params );
    }

    /* Set back */
    params->gpus = nb_gpus;

    /* If band_size_dense changed */
    if( band_size_dense_opt > params->band_size_dense ) {
        /* Free band memory for A */
#if BAND_MEMORY_CONTIGUOUS
        parsec_data_free(data->dcA.band.mat);
#else
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcA, params, FREE_BAND_MEMORY);
#endif

        /* Set band_size_dense */
        params->band_size_dense = band_size_dense_opt;

#if BAND_MEMORY_CONTIGUOUS
        params->band_size_dist = params->band_size_dense; 
#else

        /* Make sure if band_size_dense is bigger enough, set 2DBCDD instead of band distribution */
        if( params->band_size_dense > params->P || params->band_size_dist > params->P ) {
            VERBOSE_PRINT(params->rank, params->verbose,
                    ("band_size_dense= %d is bigger than P= %d so that it's better to set distribution to 2DBCDD instead of band distribution by -d 0\n" RESET,
                     params->band_size_dense, params->P));
            params->band_size_dist = 0;
        } else if ( 0 == params->band_size_dist_provided ) {
            /* If not set distribution, re-init to the same as band_size_dense */
            params->band_size_dist = params->band_size_dense;
        }
#endif

        parsec_tiled_matrix_destroy( &data->dcA.band.super );

        /* Re-init band */
        parsec_matrix_block_cyclic_init(&data->dcA.band, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                rank, NB, NB, NB*params->band_size_dist, N, 0, 0,
                NB*params->band_size_dist, N, band_p, nodes/band_p,
                1, 1, 0, 0);

        /* Set band size */
        data->dcA.band_size = (unsigned int)params->band_size_dist;
        data->dcAr.band_size = (unsigned int)params->band_size_dist;

#if BAND_MEMORY_CONTIGUOUS
        assert( params->band_size_dense == params->band_size_dist );

        /* Re-allocate memory on band */
        data->dcA.band.mat = parsec_data_allocate((size_t)data->dcA.band.super.nb_local_tiles *
                (size_t)data->dcA.band.super.bsiz *
                (size_t)parsec_datadist_getsizeoftype(data->dcA.band.super.mtype));
#endif

        /* band generation */
        VERBOSE_PRINT(params->rank, params->verbose, ("Re-generating matrix of dense tiles:\n"));
        parsec_band_regenerate(parsec, uplo, (parsec_tiled_matrix_t *)&data->dcA,
                params, params_kernel, params->band_size_dense);

        /* Update decision if TLR + mixed-precision */
        /* Update decsions */
        VERBOSE_PRINT(params->rank, params->verbose, ("Update decisions after auto-tuning band_size_dense\n"));
        for(int i = 0; i < NT; i++) {
            for(int j = 0; j <= i; j++) {
                if( i-j < params->band_size_dense )
                    params->decisions[j*NT+i] = DENSE_DP;
                else
                    params->decisions[j*NT+i] = LOW_RANK_DP;
            }
        }

        if( params->verbose > 9 ) {
            print_decisions( params, params->decisions, params->uplo, params->NT, params->NT );
        }
    }

    return 0;
}


/**
 * @brief Order the GEMM updates of each off-band tile by operand ranks
 *
 * Kept for future use, not called (see reorder_gemm.jdf). Sets up
 * data->dcReorder (one int tile of 2*n entries per tile (m, n), allocated by
 * the taskpool) and runs reorder_gemm.jdf on the gathered params->rank_array.
 */
int hicma_parsec_reorder_gemm( parsec_context_t *parsec,
        hicma_parsec_data_t *data,
        hicma_parsec_params_t *params )
{
    int rank = params->rank;
    int nodes = params->nodes;
    int NT = params->NT;
    int band_p = params->band_p;
    int band_size_dense = params->band_size_dense;
    int band_size_dist = params->band_size_dist;
    int uplo = params->uplo;
    int P = params->P;
    int reorder_gemm = params->reorder_gemm;

    if( 0 == reorder_gemm ) return 0;

    parsec_matrix_sym_block_cyclic_init(&data->dcReorder.off_band, PARSEC_MATRIX_INTEGER,
            rank, 1, NT, NT, NT*NT, 0, 0,
            NT, NT*NT, P, nodes/P, uplo);
    parsec_matrix_block_cyclic_init(&data->dcReorder.band, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
            rank, 1, NT, band_size_dense, NT*NT, 0, 0,
            band_size_dist, NT*NT, band_p, nodes/band_p,
            1, 1, 0, 0);
    if( (params->auto_band || band_size_dense > 1) && NOT_SPARSE == params->sparse )
        hicma_parsec_parsec_matrix_sym_block_cyclic_band_init( &data->dcReorder, nodes, rank, band_size_dense );
    else
        parsec_matrix_sym_block_cyclic_band_init( &data->dcReorder, nodes, rank, band_size_dense );
    parsec_data_collection_set_key((parsec_data_collection_t*)&data->dcReorder, "dcReorder_super");
    parsec_data_collection_set_key(&data->dcReorder.band.super.super, "dcReorder_band");

    SYNC_TIME_START();
    parsec_reorder_gemm(parsec, (parsec_tiled_matrix_t*)&data->dcAr,
                        (parsec_tiled_matrix_t*)&data->dcReorder,
                        params->rank_array, band_size_dense, reorder_gemm);
    SYNC_TIME_STOP();
    params->time_reorder = sync_time_elapsed;

    return 0;
}

/**
 * @brief Calculate memory requirements for Cholesky factorization
 * 
 * This function computes the memory requirements for the Cholesky factorization
 * algorithm based on the matrix dimensions, rank parameters, and system
 * configuration. It calculates both average and maximum memory usage scenarios.
 * 
 * Memory calculation considers:
 * - Dense band region: band_size_dense * NT * NB * NB elements
 * - Low-rank region: (NT - band_size_dense) * (NT - band_size_dense + 1) * NB * rank
 * - Average rank scenario: uses iavgrk for typical memory usage
 * - Maximum rank scenario: uses maxrank for worst-case memory usage
 * 
 * The function validates that memory requirements do not exceed system limits
 * and provides early warning if memory usage approaches the threshold.
 * 
 * @param parsec PaRSEC context for distributed computation
 * @param params Pointer to HICMA parameters (memory fields are updated)
 * @return 0 on success, non-zero on error (exits if memory limit exceeded)
 * 
 * @note Memory is calculated per node for distributed systems
 * @note Results are stored in params->memory_per_node and params->memory_per_node_maxrank
 */
int hicma_parsec_memory_calculation( parsec_context_t *parsec,
        hicma_parsec_params_t *params ) 
{
    int nodes = params->nodes;
    int NT = params->NT;
    int NB = params->NB;
    int band_size_dense = params->band_size_dense;
    int maxrank =  params->maxrank;
    int iavgrk = params->iavgrk;

    long long int size_allocate, size_allocate_maxrank;

    /* Calculate memory needed before factorization
     * memory_per_node: based on actual rank 
     * memory_per_node_max: based on maxrank
     */
    size_allocate = (long long int)(NT - band_size_dense) * (NT - band_size_dense + 1) * NB * iavgrk + (long long int)band_size_dense * NT * NB * NB;
    size_allocate_maxrank = (long long int)(NT - band_size_dense) * (NT - band_size_dense + 1) * NB * maxrank + (long long int)band_size_dense * NT * NB * NB;

    params->memory_per_node = size_allocate / (double)1024 / 1024 / 1024 * 8 / nodes; 
    params->memory_per_node_maxrank = size_allocate_maxrank / (double)1024 / 1024 / 1024 * 8 / nodes; 

    return 0;
}



/**
 * @brief Calculate computational statistics for Cholesky factorization
 * 
 * This function calculates the number of floating-point operations (FLOPs)
 * and critical path timing for the Cholesky factorization algorithm.
 * It analyzes the computational complexity and performance characteristics
 * of the algorithm based on the matrix dimensions and algorithm parameters.
 * 
 * @param params Pointer to HICMA parameters structure
 * @return 0 on success, non-zero on error
 * 
 * @note This function calculates both total FLOPs and critical path FLOPs
 * @note Results are used for performance analysis and optimization
 */
int hicma_parsec_cholesky_stat( hicma_parsec_params_t *params )
{
    int cores = params->cores;
    int rank = params->rank;
    unsigned long *op_band = params->op_band;
    unsigned long *op_offband = params->op_offband;
    unsigned long *op_path = params->op_path;
    unsigned long *op_offpath = params->op_offpath;

    /* Sum ops in a process */
    for( int i = 1; i < cores; i++) {
        op_band[0] += op_band[i];
        op_offband[0] += op_offband[i];
        op_path[0] += op_path[i];
        op_offpath[0] += op_offpath[i];
    }

    /* Reduce to process 0 */
    MPI_Reduce(&op_band[0], &params->total_band, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&op_offband[0], &params->total_offband, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&op_path[0], &params->total_path, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&op_offpath[0], &params->total_offpath, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if( 0 == rank ) {
        assert(params->total_path + params->total_offpath == params->total_band + params->total_offband);
    }

    /* Only process 0 is the right one */
    params->total_flops = params->total_path + params->total_offpath;

    /* Time for critical path */
    MPI_Allreduce(MPI_IN_PLACE, &params->potrf_time, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &params->trsm_time, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &params->syrk_time, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    params->critical_path_time = params->potrf_time + params->trsm_time + params->syrk_time;

    /* Message size for the trsm in the critical path */ 
    MPI_Reduce(&params->critical_path_trsm_message, &params->total_critical_path_trsm_message, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    return 0;
}


/**
 * @brief Free all allocated memory and cleanup data structures
 * 
 * This function performs comprehensive cleanup of all allocated memory,
 * including matrix descriptors, analysis data, kernel parameters, and
 * PaRSEC data collections. It ensures proper memory deallocation
 * and prevents memory leaks.
 * 
 * @param parsec Pointer to PaRSEC context
 * @param data Pointer to HICMA data structure to cleanup
 * @param params Pointer to HICMA parameters structure
 * @param params_kernel Pointer to STARSH kernel parameters
 * @param analysis Pointer to matrix analysis structure
 */
void hicma_parsec_free_memory( parsec_context_t *parsec,
        hicma_parsec_data_t *data,
        hicma_parsec_params_t *params,
        starsh_params_t *params_kernel,
        hicma_parsec_matrix_analysis_t *analysis )
{
    /* ===========================================
     * Free analysis data structures
     * =========================================== */
    
    // Free sparse analysis data
    hicma_parsec_sparse_analysis_free( (parsec_tiled_matrix_t *)&data->dcA, analysis, params->NT, params->rank, params->sparse, params->check );

    /* ===========================================
     * Flush Cholesky memory
     * =========================================== */
    
    // Flush memory in Cholesky computation of data->dcA or data->dcAd
    // This API is needed separately when calling Cholesky multiple times
    hicma_parsec_memory_flush_choleksy( parsec, data, params );

    /* ===========================================
     * Destroy main matrix descriptors
     * =========================================== */
    
    // Destroy dcA matrix descriptor and its components
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcA );
    parsec_tiled_matrix_destroy( &data->dcA.band.super );
    parsec_tiled_matrix_destroy( &data->dcA.off_band.super );

    // Destroy dcAd: hicma_parsec_data_init always initializes it, and its tile
    // memory was freed by hicma_parsec_memory_flush_choleksy above. When a GPU
    // evicts a tile that a task still references, PaRSEC keeps the emptied
    // device copy attached to the tile's parsec_data_t, outside the LRU lists it
    // flushes at shutdown. Only destroying the collection releases those copies;
    // otherwise parsec_fini aborts with "data copies ... still in use".
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcAd );

    /* ===========================================
     * Destroy rank matrix descriptor (dcAr)
     * =========================================== */
    
    // Free rank matrix data and destroy descriptor
    parsec_data_free(data->dcAr.band.mat);
    parsec_data_free(data->dcAr.off_band.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcAr );
    parsec_tiled_matrix_destroy( &data->dcAr.band.super );
    parsec_tiled_matrix_destroy( &data->dcAr.off_band.super );

    /* dcReorder, set up by hicma_parsec_reorder_gemm */
    if( params->reorder_gemm ) {
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcReorder, params, FREE_BAND_MEMORY);
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcReorder, params, FREE_OFFBAND_MEMORY);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcReorder );
        parsec_tiled_matrix_destroy( &data->dcReorder.band.super );
        parsec_tiled_matrix_destroy( &data->dcReorder.off_band.super );
    }

    /* dcDist */
    if( params->sparse ) {
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcDist );
        parsec_tiled_matrix_destroy( &data->dcDist.band.super );
        parsec_tiled_matrix_destroy( &data->dcDist.off_band.super );
        /* The balanced distribution's rank_of reads dist_array, so it goes
         * only after every descriptor that may call rank_of is destroyed */
        free( dist_array );
        dist_array = NULL;
    }

    /* dcRank */
#if PRINT_RANK
    if( NOT_SPARSE == params->sparse ) parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcRank, params, FREE_OFFBAND_MEMORY);
#endif
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcRank );
    parsec_tiled_matrix_destroy( &data->dcRank.band.super );
    parsec_tiled_matrix_destroy( &data->dcRank.off_band.super );

    /* dcFake */
    parsec_data_free(data->dcFake.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcFake);

#if GENOMICS
    /* phenotype, X, prediction */
    hicma_parsec_unregister_host_memory((parsec_data_collection_t*)&data->dcB);
    parsec_data_free(data->dcB.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcB);

    hicma_parsec_unregister_host_memory((parsec_data_collection_t*)&data->dcX);
    parsec_data_free(data->dcX.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcX);

    hicma_parsec_unregister_host_memory((parsec_data_collection_t*)&data->dcP);
    parsec_data_free(data->dcP.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcP);

#endif

    if( params->check ) {
#if !BAND_MEMORY_CONTIGUOUS
        /* When check matrices are generated tile-by-tile (band_regenerate path),
         * release tile allocations before destroying descriptors.
         */
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcA1, params, FREE_BAND_MEMORY);
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcA1, params, FREE_OFFBAND_MEMORY);
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcA0, params, FREE_BAND_MEMORY);
        parsec_band_free_memory(parsec, (parsec_tiled_matrix_t *)&data->dcA0, params, FREE_OFFBAND_MEMORY);
#endif
        /* dcA1 */
        parsec_data_free(data->dcA1.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcA1);

        /* dcA0 */
        hicma_parsec_unregister_host_memory((parsec_data_collection_t*)&data->dcA0);
        parsec_data_free(data->dcA0.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcA0);
    }

    /* Free params_kernel */
    free( params_kernel->index );
    switch( params->kind_of_problem ) {
        case 0:
            starsh_randtlr_free(params_kernel->data);
            break;
        case 1: case 5:
            starsh_eddata_free(params_kernel->data);
            break;
	    case 2: case 3: case 4: case 9: case 10: case 11:
            starsh_ssdata_free(params_kernel->data);
            break;
        case 6: case 7:
            starsh_mddata_free(params_kernel->data);
            break;
        default:
            break;
    }

    free( params->rank_array );
    free( params->nb_gemms ); 
    free( params->nb_datatype_conversions );
    hicma_host_operand_cache_destroy( params->host_operand_cache );
    params->host_operand_cache = NULL;
    free( params->op_band );
    free( params->op_offband );
    free( params->op_path );
    free( params->op_offpath );
    free( params->gather_time );
    free( params->gather_time_tmp );
    free( params->kernel_time_cpu );
    free( params->kernel_time_gpu );
    free( params->kernel_time_gpu_event );
    hicma_parsec_free_kernel_time_intervals(params->kernel_time_cpu_intervals, params->kernel_time_cpu_count);
    hicma_parsec_free_kernel_time_intervals(params->kernel_time_gpu_intervals, params->kernel_time_gpu_count);
    free( params->decisions );
    free( params->decisions_gemm_last );
    free( params->decisions_gemm_first );
    free( params->tile_host_bytes );
    free( params->decisions_storage_final );
    free( params->decisions_send);
    free( params->gemm_hp_arg );
    free( params->gemm_sp_arg );
    free( params->decisionsB );
    free( params->norm_tile );
    free( params->norm_tileB );

    /* Others */
    if( params->info_gpu_pinned ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        cudaFreeHost( params->info_gpu );
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        hipHostFree( params->info_gpu );
#endif
    } else {
        free( params->info_gpu );
    }
    params->info_gpu = NULL;

    /* GPU workspace */
#if (defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT))
    gpu_temporay_buffer_fini( data, params->kind_of_cholesky );
#endif
}

/* Flash memory in Cholesky of data->dcA, this API is needed when calling Cholesky multiple times */
void hicma_parsec_memory_flush_choleksy( parsec_context_t *parsec, 
        hicma_parsec_data_t *data, 
        hicma_parsec_params_t *params ) {
    /* If matrix is dense */
    if( params->dense_contiguous ) {
#if GENOMICS
        parsec_memory_free_tile(parsec, (parsec_tiled_matrix_t*)&data->dcAd, params, 1);
#else
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        if( params->dcAd_host_registered ) cudaHostUnregister(data->dcAd.mat);
        params->dcAd_host_registered = 0;
#endif
        /*
         * This branch allocated one contiguous dcAd.mat slab. Tile pointers are
         * offsets into that slab, so they must not be freed individually.
         * Per-tile buffers exist only when band_size_dense < NT.
         */
        parsec_data_free(data->dcAd.mat);
        data->dcAd.mat = NULL;
#endif
#if PREDICTION || CHECKSOLVE
        hicma_parsec_unregister_host_memory(&data->dcAcpy.super.super);
        parsec_data_free(data->dcAcpy.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&data->dcAcpy);
#endif
        return;
    }

#if BAND_MEMORY_CONTIGUOUS
    parsec_data_free(data->dcA.band.mat);
#else
    /*
     * Free all tile allocations directly instead of band/off-band ranges.
     * The active band size may be retuned after matrix generation, so range-
     * based frees can miss tiles allocated under an earlier band window.
     */
    parsec_memory_free_tile(parsec, (parsec_tiled_matrix_t *)&data->dcA, params, 1);
#endif
}
/**
 * @brief Calculate memory address offset for a specific tile in a tiled matrix
 * 
 * This function calculates the memory address offset for accessing a specific
 * tile (m,n) in a distributed tiled matrix, taking into account the process
 * grid dimensions (p,q) and the matrix layout.
 * 
 * @param dcA Pointer to the tiled matrix descriptor
 * @param m Row index of the tile
 * @param n Column index of the tile
 * @param p Number of process rows in the grid
 * @param q Number of process columns in the grid
 * @return Memory offset in bytes for the specified tile
 * 
 * @note This function is used for direct memory access to matrix tiles
 * @note The offset calculation accounts for the distributed layout
 */
size_t parsec_getaddr_cm(parsec_tiled_matrix_t *dcA, int m, int n, int p, int q)
{
    size_t mm = m + dcA->i / dcA->mb;
    size_t nn = n + dcA->j / dcA->nb;
    size_t eltsize =  (size_t)parsec_datadist_getsizeoftype(dcA->mtype);
    size_t offset = 0;

    //assert( dcA->>myrank == dcA->>get_rankof( dcA-> mm, nn) );
    mm = mm / p;
    nn = nn / q;

    offset = (size_t)(dcA->llm * dcA->nb) * nn + (size_t)(dcA->mb) * mm;
    return  (offset*eltsize);
}

/**
 * @brief Calculate floating-point operation counts for different linear algebra kernels
 * 
 * This function calculates the number of floating-point operations (FLOPs)
 * for various linear algebra kernels based on their input dimensions.
 * The operation counts are used for performance analysis and theoretical
 * performance calculations.
 * 
 * @param op Operation type ('q' for GEQRF, 'c' for POTRF, etc.)
 * @param a First dimension parameter
 * @param b Second dimension parameter (unused for some operations)
 * @param c Third dimension parameter (unused for some operations)
 * @param d Fourth dimension parameter (unused for some operations)
 * @return Number of floating-point operations
 * 
 * @note Operation counts are based on standard LAPACK/BLAS complexity analysis
 * @note Results are used for performance modeling and optimization
 */
unsigned long int hicma_parsec_op_counts(char op, unsigned long int a, unsigned long int b, unsigned long int c, unsigned long int d)
{
  unsigned long int res = 0;
  if(op == 'q') {//geqrf  if m >= n
    unsigned long int m = a;
    unsigned long int n = b;
    res = 2*m*n*n - (unsigned long int)(2*n*n*n/3.0f) + 2*m*n + (unsigned long int)(17*n/3.0f);
  } 
  else if(op == 'c') {//potrf  
    unsigned long int n = a;
    res = n*n*n/3 - n*n/2.0 + n/6 ;
  }
  else if(op == 't') {//trsm  
    unsigned long int m = a;
    unsigned long int n = b;
    int side = c; //1:left 2:right
    if(side == 1)
        res = n*m*m;
    else if(side == 2)
        res = m*n*n;
    else
        fprintf(stderr, "%s %d: invalid side:%d\n", __FILE__, __LINE__, side);
  }
  else if(op == 'm') {//gemm  
    unsigned long int m = a;
    unsigned long int n = b;
    unsigned long int k = c;
    res = m*n*k*2;
  }
  else if(op == 's') {//svd  
    unsigned long int n = a;
    res = 22*n*n*n;
  }
  else if(op == 'o') {//ormqr  
    unsigned long int m = a;
    unsigned long int n = b;
    unsigned long int k = c;
    int side = d; //1:left 2:right
    if(side == 1)
        res = 4*n*m*k-2*n*k*k+3*n*k;
    else if(side == 2)
        res = 4*n*m*k-2*m*k*k+2*m*k+n*k-k*k/2+k/2;
    else
        fprintf(stderr, "%s %d: invalid side:%d\n", __FILE__, __LINE__, side);
  }
  else if (op == 'r') {//trmm
    unsigned long int m = a;
    unsigned long int n = b;
    int side = c; //1:left 2:right
    if(side == 1) //left
        res = m*m*n;
    else if(side == 2) //right
        res = m*n*n;
    else
        fprintf(stderr, "%s %d: invalid side:%d\n", __FILE__, __LINE__, side);
  }
  return res;
}



/**
 * @brief Print symmetric matrix tile in human-readable format
 * 
 * This function extracts and prints a specific tile from a symmetric distributed
 * matrix in a formatted, human-readable way. It is primarily used for debugging
 * and verification purposes to inspect matrix contents during computation.
 * 
 * The function:
 * - Allocates temporary memory to store the tile data
 * - Converts the tile from PaRSEC format to LAPACK format
 * - Prints the matrix in MATLAB-style format with proper indexing
 * - Only prints the upper triangular part for symmetric matrices
 * 
 * @param parsec PaRSEC context for distributed computation
 * @param dcA Pointer to the distributed symmetric matrix descriptor
 * @param node Node identifier for the tile location
 * @param p Row index of the tile in the tile grid
 * @param q Column index of the tile in the tile grid
 * 
 * @note This function allocates temporary memory that is freed before return
 * @note Output format is compatible with MATLAB matrix notation
 * @note Only the upper triangular part is printed for symmetric matrices
 */
void parsec_print_cm_sym(parsec_context_t* parsec, parsec_tiled_matrix_t *dcA,  int node, int p, int q){
    
    float *tempaa=(float *)malloc((size_t)dcA->llm*(size_t)dcA->lln*
                                        (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    if( 0 != hicma_parsec_Tile_to_Lapack_sym_single( parsec, (parsec_tiled_matrix_t *)dcA, tempaa, p, q) ) exit(1);  /* message printed by the conversion */

    
    printf("\nM:%d, Node(%d): \n", dcA->llm, node);
    printf("[");
    for(int i=0;i<dcA->llm;i++){
       for(int j=0;j<=i;j++){
       //printf("[%d,%d]:(%f), ", i, j, tempaa[i*dcA->.super.llm+j]);
          //printf("%f ", tempaa[i*dcA->llm+j]);
          printf("%f ", tempaa[j*dcA->lm+i]);
          //printf("%f, ", A[j*(dcA.super.llm)+i]);
       }
       printf(";\n");
    }
    printf("]");
    free(tempaa);
}
/**
 * @brief CPU implementation of Hamming distance binary conversion
 * 
 * Converts input matrix to binary representation for Hamming distance computation.
 * For each element in the input matrix:
 * - If element equals target value: output = 0
 * - If element differs from target value: output = 1
 * 
 * @param nrows Number of rows in the matrix
 * @param ncols Number of columns in the matrix
 * @param aout Output matrix (int8_t) - binary representation
 * @param ain Input matrix (int8_t) - original values
 * @param lda Leading dimension of input matrix
 * @param value Target value for binary conversion
 */
void hicma_parsec_hamming_subtract_ones_CPU(int nrows, int ncols, int8_t *aout, int8_t *ain, int lda, int value)
{
    for (int i = 0; i < nrows; i++) {
        for (int j = 0; j < ncols; j++) {
            // Convert to binary: 0 if matches target, 1 if different
            if (ain[j * lda + i] == value) {
                aout[j * lda + i] = 0;  // Element matches target value
            } else {
                aout[j * lda + i] = 1;  // Element differs from target value
            }
        }
    }
}
/**
 * @brief CPU implementation of Hamming distance identity matrix generation
 * 
 * Creates a binary identity matrix for Hamming distance computation.
 * For each element in the input matrix:
 * - If element equals target value: output = 1
 * - If element differs from target value: output = 0
 * 
 * This is the inverse operation of hamming_subtract_ones_CPU.
 * 
 * @param nrows Number of rows in the matrix
 * @param ncols Number of columns in the matrix
 * @param aout Output matrix (uint8_t) - binary identity matrix
 * @param ain Input matrix (int8_t) - original values
 * @param lda Leading dimension of input matrix
 * @param value Target value for identity matching
 */
void hicma_parsec_hamming_get_id_matrix_CPU(int nrows, int ncols, uint8_t *aout, int8_t *ain, int lda, int value)
{
    for (int i = 0; i < nrows; i++) {
        for (int j = 0; j < ncols; j++) {
            // Create identity matrix: 1 if matches target, 0 if different
            if (ain[j * lda + i] == value) {
                aout[j * lda + i] = 1;  // Element matches target value
            } else {
                aout[j * lda + i] = 0;  // Element differs from target value
            }
        }
    }
}