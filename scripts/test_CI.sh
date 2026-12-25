#!/bin/bash
#
# HiCMA-X regression script: runs the drivers with their correctness check on
# and fails on the first wrong result. Run it from a build directory:
#
#     cd build && ../scripts/test_CI.sh
#
# Every Cholesky run passes --check 1, which compares the factor against a dense
# reference and L*L^T against the generated matrix and exits non-zero when the
# residual exceeds the bound. The bound is --fixedacc (the compression
# tolerance) unless --check_tol is given; mixed-precision runs that compute
# whole bands in single or half precision cannot reach an FP64-level fixedacc
# and state the bound they are expected to meet instead.
#
# Environment:
#   HICMA_CLIMATE_DATA   directory with the climate emulator input (the test is
#                        skipped when unset or missing)
#   HICMA_MESH_FILE      SARS-CoV-2 mesh (default: the copy in stars-h)
#   HICMA_GPUS           number of GPUs for the GPU cases (default 0: skipped)
#   HICMA_MPIRUN         launcher for the 2-rank cases, called as
#                        "$HICMA_MPIRUN -n <ranks> ..." (default: "mpirun
#                        --oversubscribe" with Open MPI, plain mpirun with
#                        other MPIs, else srun inside
#                        a Slurm allocation, as on Frontier, else "skip");
#                        "skip" runs single rank only
#
# The same cases are registered with CTest (tests/CMakeLists.txt); this script
# is the stand-alone variant for machines where ctest is inconvenient.

set -u

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
print_status()  { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[PASS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[SKIP]${NC} $1"; }
print_error()   { echo -e "${RED}[FAIL]${NC} $1"; }

if [ ! -x tests/testing_potrf_tlr ]; then
    print_error "tests/testing_potrf_tlr not found: run this script from the build directory"
    exit 1
fi

GPUS=${HICMA_GPUS:-0}
if [ -n "${HICMA_MPIRUN:-}" ]; then
    MPIRUN=$HICMA_MPIRUN
elif command -v mpirun > /dev/null 2>&1; then
    # --oversubscribe is an Open MPI option (MPICH's mpirun refuses it)
    if mpirun --version 2>&1 | grep -qi "open mpi\|open-mpi\|openrte"; then
        MPIRUN="mpirun --oversubscribe"
    else
        MPIRUN=mpirun
    fi
elif [ -n "${SLURM_JOB_ID:-}" ] && command -v srun > /dev/null 2>&1; then
    MPIRUN=srun   # inside an allocation; outside one srun would request a new job
else
    MPIRUN=skip
fi
# kinds 1-4 have CUDA bodies only: a HIP build refuses them with --gpus > 0
HIP_BUILD=0
grep -q '^HICMA_PARSEC_HAVE_HIP:BOOL=ON' CMakeCache.txt 2> /dev/null && HIP_BUILD=1
MPI_GPU_AWARE_BUILD=0
grep -q '^PARSEC_MPI_IS_GPU_AWARE:BOOL=ON' CMakeCache.txt 2> /dev/null && MPI_GPU_AWARE_BUILD=1
MESH=${HICMA_MESH_FILE:-$(dirname "$0")/../stars-h/SARS-CoV-2-meshes/singleviursdata/SortVirus10370.txt}
failed=0
passed=0
skipped=0

# run <name> <ranks> <command...>
run() {
    local name=$1 ranks=$2; shift 2
    if [ "$ranks" -gt 1 ]; then
        if [ "$MPIRUN" = "skip" ]; then print_warning "$name (needs $ranks ranks)"; skipped=$((skipped+1)); return; fi
        set -- $MPIRUN -n "$ranks" "$@"   # -n: understood by mpirun, mpiexec and srun
    fi
    print_status "$name: $*"
    if "$@"; then
        print_success "$name"; passed=$((passed+1))
    else
        print_error "$name (exit code $?)"; failed=$((failed+1))
    fi
}

# A kind 10 case with HICMA_NORM_META=verify: the GEMMs read every norm record
# from the device as well as from the host copy, and the case fails on any that
# differs. Several ranks share the first GPU, so each may use 40 % of its memory.
run_norm_verify() {
    local name=$1 ranks=$2 log rc; shift 2
    if [ "$ranks" -gt 1 ]; then
        if [ "$MPIRUN" = "skip" ]; then print_warning "$name (needs $ranks ranks)"; skipped=$((skipped+1)); return; fi
        set -- $MPIRUN -n "$ranks" "$@"
    fi
    print_status "$name (HICMA_NORM_META=verify): $*"
    log=$(HICMA_NORM_META=verify PARSEC_MCA_device_cuda_memory_use=40 PARSEC_MCA_device_hip_memory_use=40 "$@" 2>&1)
    rc=$?
    printf '%s\n' "$log"
    if printf '%s\n' "$log" | grep -q "does not read GPU memory: using"; then
        print_warning "$name (the MPI library does not read GPU memory)"; skipped=$((skipped+1))
    elif [ "$rc" -eq 0 ] && ! printf '%s\n' "$log" | grep -q "mismatches= [1-9]"; then
        print_success "$name"; passed=$((passed+1))
    else
        print_error "$name (exit code $rc, or norm records that differ)"; failed=$((failed+1))
    fi
}

# A case that must exit 0 and print a line matching an extended regular expression
run_match() {
    local name=$1 ranks=$2 pattern=$3 log rc; shift 3
    if [ "$ranks" -gt 1 ]; then
        if [ "$MPIRUN" = "skip" ]; then print_warning "$name (needs $ranks ranks)"; skipped=$((skipped+1)); return; fi
        set -- $MPIRUN -n "$ranks" "$@"
    fi
    print_status "$name: $*"
    log=$("$@" 2>&1)
    rc=$?
    printf '%s\n' "$log"
    if [ "$rc" -eq 0 ] && printf '%s\n' "$log" | grep -Eq "$pattern"; then
        print_success "$name"; passed=$((passed+1))
    else
        print_error "$name (exit code $rc, or no line matching $pattern)"; failed=$((failed+1))
    fi
}

# A case that must be refused: passes when the output contains the message
run_refused() {
    local name=$1 message=$2; shift 2
    print_status "$name (refused): $*"
    if "$@" 2>&1 | grep -q "$message"; then
        print_success "$name"; passed=$((passed+1))
    else
        print_error "$name (not refused)"; failed=$((failed+1))
    fi
}

P=./tests/testing_potrf_tlr
T=./tests/testing_trmm_mp
COMMON="--kind_of_problem 2 --N 2700 --NB 270 --fixedacc 1e-8 --maxrank 130 --check 1"

# Cholesky, every kind that runs on CPUs (kind_of_problem 2: 2-D square exponential)
run potrf_dense_fp64        1 $P $COMMON
run potrf_tlr_dp_band1      1 $P $COMMON --kind_of_cholesky 2 --band_dense 1
run potrf_tlr_dp_band2      1 $P $COMMON --kind_of_cholesky 2 --band_dense 2
run potrf_tlr_mp_band1      1 $P $COMMON --kind_of_cholesky 1 --band_dense 1 --adaptive_decision 0
run potrf_tlr_mp_adaptive   1 $P $COMMON --kind_of_cholesky 1 --band_dense 1 --adaptive_decision 1 --check_tol 1e-7
run potrf_mp_dense_adaptive 1 $P $COMMON --kind_of_cholesky 1 --band_dense 1000 --adaptive_decision 1 --check_tol 1e-7
run potrf_mp_dense_admem    1 $P $COMMON --kind_of_cholesky 1 --band_dense 1000 --adaptive_decision 1 --adaptive_memory 1 --check_tol 1e-7
run potrf_band_dp_sp        1 $P $COMMON --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --check_tol 1e-6
run potrf_band_dp_sp_sender 1 $P $COMMON --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --datatype_convert 1 --check_tol 1e-6
run potrf_runtime_decision  1 $P $COMMON --adaptive_decision_runtime 1 --check_tol 1e-7
run potrf_sparse_general    1 $P $COMMON --sparse 1
run potrf_sparse_balance    1 $P $COMMON --sparse 2
run potrf_autoband_3d       1 $P --N 5400 --NB 540 --fixedacc 1e-8 --maxrank 540 --kind_of_problem 4 --auto_band 1 --check 1 -- -mca runtime_comm_coll_bcast 0

# Two ranks
run potrf_dense_fp64_np2    2 $P $COMMON
# The energy columns of the R-LO line: three numbers before the --gemm_sp and --mx_format names;
# -1 each by default (readout off); HICMA_ENERGY=1 turns the readout on (start-up message)
run_match energy_rlo_np2    2 'R-LO .* -?[0-9]+\.[0-9] -?[0-9]+\.[0-9] -?[0-9]+\.[0-9] [^ ]+ [^ ]+ GITHASH:' $P $COMMON --energy 1
run_match energy_off_np2    2 'R-LO .* -1\.0 -1\.0 -1\.0 [^ ]+ [^ ]+ GITHASH:' $P $COMMON
run_match energy_env_on_np2 2 'Energy CPU package \(RAPL\): ' env HICMA_ENERGY=1 $P $COMMON --verbose 1
run potrf_tlr_dp_band2_np2  2 $P $COMMON --kind_of_cholesky 2 --band_dense 2
run potrf_runtime_np2       2 $P $COMMON --adaptive_decision_runtime 1 --check_tol 1e-7
run potrf_sparse_np2        2 $P $COMMON --sparse 1
run potrf_tlr_shape_off_np2 2 $P $COMMON --kind_of_cholesky 2 --band_dense 2 --shape_auto 0
run potrf_runtime_shape_off_np2 2 $P $COMMON --adaptive_decision_runtime 1 --check_tol 1e-7 --shape_auto 0

# Mixed-precision TRMM against DPLASMA's FP64 TRMM, with partial tiles
run trmm_fp64               1 $T --N 2000 --K 1500 --NB 256 --check 1 --adaptive_decision 0
run trmm_adaptive           1 $T --N 2000 --K 1500 --NB 256 --check 1 --adaptive_decision 1 --fixedacc 1e-4
run trmm_adaptive_sr        1 $T --N 2000 --K 1500 --NB 256 --check 1 --adaptive_decision 1 --fixedacc 1e-4 --enable_stochastic_rounding 1
run trmm_adaptive_np2       2 $T --N 2000 --K 1500 --NB 256 --check 1 --adaptive_decision 1 --fixedacc 1e-4
run lapack_tile_convert     1 ./tests/testing_lapack_tile
run lapack_tile_convert_np2 2 ./tests/testing_lapack_tile
run matrix_sum              1 ./tests/testing_matrix_sum
run matrix_sum_np2          2 ./tests/testing_matrix_sum
run_refused tensor_gemm_invalid "give exactly one FP16 GEMM variant" $P $COMMON --tensor_gemm 0x18

# 3-D RBF mesh (needs the SARS-CoV-2 mesh shipped with stars-h)
if [ -f "$MESH" ]; then
    run potrf_mesh_sparse   1 $P --N 10370 --NB 1037 --fixedacc 1e-4 --maxrank 50 --adddiag 0.1 --kind_of_problem 6 --band_dense 1 --send_full_tile 0 --lookahead 1 --auto_band 0 --mesh_file "$MESH" --numobj 1 --rbf_kernel 0 --radius 4.63e-04 --order 2 --density -1 --sparse 1 --check 1
    run potrf_mesh_rank0_np2 2 $P --N 10370 --NB 305 --fixedacc 1e-4 --maxrank 100 --adddiag 0.1 --kind_of_problem 6 --band_dense 1 --mesh_file "$MESH" --numobj 1 --rbf_kernel 0 --radius 4.63e-04 --order 2 --density -1 --kind_of_cholesky 2 --check 1
    run potrf_mesh_rank0_k5_np2 2 $P --N 10370 --NB 305 --fixedacc 1e-4 --maxrank 100 --adddiag 0.1 --kind_of_problem 6 --band_dense 1 --mesh_file "$MESH" --numobj 1 --rbf_kernel 0 --radius 4.63e-04 --order 2 --density -1 --kind_of_cholesky 5 --check 1
else
    print_warning "mesh file $MESH not found"; skipped=$((skipped+1))
fi

# GPU cases
if [ "$GPUS" -gt 0 ]; then
    G="--kind_of_problem 2 --N 8192 --NB 1024 --gpus $GPUS --check 1"
    L="--kind_of_problem 2 --N 8192 --NB 512 --gpus $GPUS --check 1 --fixedacc 1e-4 --maxrank 256"
    run gpu_dense_fp64          1 $P $G
    # on AMD GPUs the adaptive FP16 tiles run in BF16 (FP16 subnormals are flushed)
    HPV=""; [ "$HIP_BUILD" -eq 1 ] && HPV="--gemm_hp bf16"
    run gpu_dense_adaptive      1 $P $G --adaptive_decision 1 $HPV
    run gpu_dense_band2         1 $P $G --band_dense 2 --maxrank 512
    run gpu_fp8_static          1 $P $G --kind_of_cholesky 8 --adaptive_decision 1 $HPV
    run gpu_fp8_sp              1 $P $G --kind_of_cholesky 9 --adaptive_decision 1 --check_tol 1e-6 $HPV
    # FP32 diagonal tiles at NB = 512: cusolverDnSpotrf's larger workspace on a V100
    run gpu_fp8_sp_nb512        1 $P --kind_of_problem 2 --N 4096 --NB 512 --gpus $GPUS --check 1 --kind_of_cholesky 9 --adaptive_decision 1 --check_tol 1e-6 $HPV
    run gpu_runtime_decision    1 $P $G --adaptive_decision_runtime 1 --check_tol 1e-7
    run gpu_runtime_admem       1 $P $G --adaptive_decision_runtime 1 --adaptive_memory 1 --check_tol 1e-7
    # kind 10, GEMM operands from another GPU of the rank and from another rank
    run_norm_verify gpu_runtime_2gpu 1 $P --kind_of_problem 2 --N 8192 --NB 512 --gpus 2 --check 1 --adaptive_decision_runtime 1 --check_tol 1e-7
    run_norm_verify gpu_runtime_np2  2 $P $G --adaptive_decision_runtime 1 --check_tol 1e-7
    run_norm_verify gpu_runtime_shape_off_np2 2 $P $G --adaptive_decision_runtime 1 --check_tol 1e-7 --shape_auto 0
    # the same with receives in GPU memory and the norm records in GPU memory
    # only (the stage-in sizing of a remote operand crashed on them)
    if [ "$MPI_GPU_AWARE_BUILD" -eq 1 ]; then
    PARSEC_MCA_runtime_comm_use_device_types=gpu PARSEC_MCA_runtime_comm_short_limit=0 \
    run_norm_verify gpu_runtime_np2_gpurecv 2 $P $G --adaptive_decision_runtime 1 --check_tol 1e-7
    fi
    if [ "$HIP_BUILD" -eq 0 ]; then
    run gpu_tlr_mp              1 $P $COMMON --gpus $GPUS --kind_of_cholesky 1 --band_dense 1000 --adaptive_decision 1 --check_tol 1e-7
    run gpu_tlr_dp_band2        1 $P $COMMON --gpus $GPUS --kind_of_cholesky 2 --band_dense 2
    # two ranks with low-rank tiles: remote transfers stay in host memory
    PARSEC_MCA_device_cuda_memory_use=40 \
    run gpu_tlr_dp_band2_np2    2 $P $G --kind_of_cholesky 2 --band_dense 2 --maxrank 512
    # the same with the old mpi_gpu_aware=2, which PaRSEC ignores: the rule still applies
    PARSEC_MCA_device_cuda_memory_use=40 PARSEC_MCA_mpi_gpu_aware=2 \
    run gpu_tlr_dp_band2_np2_legacy 2 $P $G --kind_of_cholesky 2 --band_dense 2 --maxrank 512
    run gpu_band_dp_sp_hp       1 $P $G --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --check_tol 1e-5
    run gpu_band_dp_sp_hp_sender 1 $P $G --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --datatype_convert 1 --check_tol 1e-5
    run gpu_band_sp_hp          1 $P $G --kind_of_cholesky 4 --band_dense_sp 4 --check_tol 1e-5
    run gpu_band_hp_fp16acc     1 $P $G --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --gemm_hp fp16_c16_acc16 --check_tol 1e-4
    run gpu_tlr_mp_hp_band      1 $P $L --kind_of_cholesky 1 --band_dense 4 --band_dense_dp 1 --band_dense_sp 2 --check_tol 3e-4
    run gpu_dense_adaptive_sr   1 $P $G --adaptive_decision 1 --enable_stochastic_rounding 1
    # block-scaled formats of --mx_format (the GEMMs need compute capability 10.0)
    run gpu_mx_quant            1 ./tests/testing_mx_quant
    run gpu_mx_native           1 ./tests/testing_mx_native
    else
    print_warning "GPU cases of kinds 1-4 (CUDA bodies only, refused on HIP)"; skipped=$((skipped+1))
    fi
    # kinds 5 and 8 (CUDA and HIP; TF32 runs in FP32 on HIP)
    run gpu_dense_bf16          1 $P $G --band_dense_dp 2 --band_dense_sp 4 --band_dense_hp 8 --gemm_hp bf16 --check_tol 1e-4
    run gpu_dense_bf16_c16      1 $P $G --band_dense_dp 2 --band_dense_sp 4 --band_dense_hp 8 --tensor_gemm 0x40 --check_tol 1e-3
    run gpu_dense_tf32          1 $P $G --band_dense_dp 2 --band_dense_sp 8 --gemm_sp tf32 --check_tol 1e-4
    run gpu_tlr_adaptive_fp16acc 1 $P $L --band_dense 4 --adaptive_decision 1 --gemm_hp fp16_c16_acc16 --check_tol 1e-4
    run gpu_tlr_hp_band         1 $P $L --band_dense 4 --band_dense_dp 1 --band_dense_sp 2 --check_tol 3e-4
    run gpu_tlr_fp8_band        1 $P $L --kind_of_cholesky 8 --band_dense 6 --band_dense_dp 1 --band_dense_sp 2 --band_dense_hp 3 --adddiag 100 --check_tol 3e-4
    run gpu_trmm_adaptive       1 $T --N 2000 --K 1500 --NB 256 --gpus $GPUS --check 1 --adaptive_decision 1 --fixedacc 1e-4
else
    print_warning "GPU cases (set HICMA_GPUS=1)"; skipped=$((skipped+1))
fi

# Climate emulator (needs the external data set)
if [ -n "${HICMA_CLIMATE_DATA:-}" ] && [ -d "$HICMA_CLIMATE_DATA" ]; then
    run climate_emulator        1 ./tests/testing_climate_emulator --latitude 120 --NB 1440 --N 14400 --gpus "$GPUS" --adaptive_decision 1 --mesh_file "$HICMA_CLIMATE_DATA"
else
    print_warning "climate emulator (set HICMA_CLIMATE_DATA to the data directory)"; skipped=$((skipped+1))
fi

echo "----------------------------------------"
echo "passed: $passed  failed: $failed  skipped: $skipped"
[ "$failed" -eq 0 ]
