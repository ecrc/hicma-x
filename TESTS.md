# Testing HiCMA-X

## Correctness checks

Every Cholesky driver accepts `--check 1`. It factorizes the matrix, then

1. compares the computed factor with a dense FP64 Cholesky of the same
   (compressed) matrix, and
2. forms L·Lᵀ and compares it with the generated matrix.

The residual of step 2, ||LL^T-A||_F/||A||_F, must stay below the bound,
otherwise the driver prints it and exits with a non-zero status. Step 1, the
forward error ||L-L0||_F/||L||_F, is printed with `--verbose` but does not
decide: for a mixed-precision run it exceeds the residual by up to the
condition number of the matrix (10 to 30 times on the test problems). The
bound is `--fixedacc`, the compression tolerance, unless `--check_tol` is
given.
Configurations that compute whole bands in single or half precision (kinds 3,
4, 9, and `--adaptive_decision` runs at a tolerance of 1e-8 or tighter) reach
the accuracy of that precision, not an FP64-level `fixedacc`; pass the bound
you expect them to meet, for example `--check_tol 1e-6` for a single-precision
band. The registered CPU cases use 1e-7 for the `--adaptive_decision` runs
(their residual is 6e-9 to 1.1e-8 depending on the BLAS library) and 1e-6 for
the single-precision band; the GPU cases with FP16, BF16 or TF32 GEMMs use
1e-5 to 1e-3, about ten times their measured residuals (`tests/CMakeLists.txt`). `--check 1` roughly doubles the run time (dense reference factorization)
and uses two extra copies of the matrix.

The mixed-precision TRMM driver `testing_trmm_mp --check 1` compares against
DPLASMA's FP64 TRMM and also exits non-zero on failure.

A failed factorization (`info > 0`, a leading minor that is not positive
definite) makes every driver exit non-zero, with or without `--check`.

## Running the tests

With CTest, from the build directory (the GPU cases carry the label `gpu` and
the MPI cases need `MPIEXEC_EXECUTABLE`):

```bash
ctest --output-on-failure -L hicma
```

```bash
ctest --output-on-failure -L hicma -LE gpu
```

Every case requires DPLASMA's `dplasma_blas_threadsafety`, a CTest fixture
that ctest runs first, also under `-L hicma`. PaRSEC calls the BLAS from
every worker thread at once, and the fixture checks that concurrent calls
return identical results. A sequential OpenBLAS built without `USE_LOCKING`
fails it: the cases then show as "Not Run" instead of failing with wrong
residuals. Use MKL sequential, or a threaded OpenBLAS (which locks) with
`OPENBLAS_NUM_THREADS=1`.

Besides the factorization and TRMM cases, `lapack_tile_convert` and
`lapack_tile_convert_np2` run `testing_lapack_tile`, the round-trip check of
the tile/LAPACK-layout conversion (`hicma_parsec_lapack_tile_convert`) over
every element type, both directions and every process grid of the run.
`matrix_sum` and `matrix_sum_np2` run `testing_matrix_sum`, which checks
`hicma_parsec_matrix_sum` exactly over FP64, FP32 and mixed tiles (dense and
low-rank) and a NaN, on every process grid of the run.
`gpu_runtime_2gpu` (one rank, `--gpus 2`: one GPU where there is only one) and
`gpu_runtime_np2` (two ranks sharing the first GPU) run kind 10 with
`HICMA_NORM_META=verify` and fail on any norm record whose host copy differs
from the device copy.
`gpu_runtime_np2_gpurecv` runs `gpu_runtime_np2` with receives in GPU memory
asked for (`PARSEC_MCA_runtime_comm_use_device_types=gpu`) and the norm
records kept out of PaRSEC's
activation messages (`PARSEC_MCA_runtime_comm_short_limit=0`), so that the
records of remote operands arrive in GPU memory only. It needs PaRSEC built
with `PARSEC_MPI_IS_GPU_AWARE` and is skipped when the MPI library says it
does not read GPU memory (HiCMA-X then moves the transfers through host
memory).
`gpu_tlr_dp_band2_np2` (CUDA) runs kind 2 with `--band_dense 2` on two ranks:
low-rank tiles run on the CPU, so the transfers stay in host memory. With
receives in GPU memory it stopped at k = 0, when the threads of a rank were
not bound to one core (`MPIEXEC_PREFLAGS=--bind-to;none`, or `test_CI.sh`).
`gpu_tlr_dp_band2_np2_legacy` runs it with `PARSEC_MCA_mpi_gpu_aware=2`, the
default of HiCMA-X before PaRSEC removed the parameter: PaRSEC ignores the
value, and HiCMA-X must not take it as a user choice that keeps receives in
GPU memory.

By default the tiles that GEMM, SYRK and TRMM tasks receive and only read go to
buffers of the size of the message (`--shape_auto 1`).
`potrf_tlr_shape_off_np2`, `potrf_runtime_shape_off_np2` and
`gpu_runtime_shape_off_np2` run the previous receives (`--shape_auto 0`); the
residual is the same. `potrf_mesh_rank0_np2` factorizes a matrix whose
off-diagonal tiles mostly have rank 0, which are sent as empty messages.
`potrf_mesh_rank0_k5_np2` is the same matrix with kind 5, whose
`potrf_dtrsm_send` task forwards each TRSM tile in a message of its own; there
a tile of rank 0 travels as one byte, because PaRSEC does not unpack an empty
payload at the end of a message.

HiCMA-X keeps PaRSEC's completion of GPU tasks on the device's manager thread;
`PARSEC_MCA_device_shift_completion=1` moves it to the worker threads, which gave
wrong factors on two ranks when the GPU memory was too small for the matrix.
In the output of a GPU run, a PaRSEC warning that the memory of a data
collection "is not registered with device" means that a taskpool did not use
that GPU: the matrix needs `hicma_parsec_register_host_memory`.

The stand-alone script runs the same cases plus the data-dependent ones:

```bash
cd build && HICMA_GPUS=1 ../scripts/test_CI.sh
```

`HICMA_CLIMATE_DATA` points the climate emulator case at its input directory
(skipped when unset), `HICMA_MESH_FILE` at the SARS-CoV-2 mesh (default: the
copy in `stars-h/`). The two-rank cases use `HICMA_MPIRUN -n 2` (default:
`mpirun --oversubscribe` with Open MPI or plain `mpirun` with another MPI,
else `srun` inside a Slurm allocation as on Frontier,
else they are skipped); `HICMA_MPIRUN=skip` runs the single-rank cases only.
On a HIP build the GPU cases of kinds 1 to 4 are skipped (CUDA bodies only).

### The validation matrix

`scripts/validation_matrix.sh <build_dir> <label> [cpu|gpu] [out_dir]` runs
the release validation matrix (31 CPU cases, 50 with `gpu`): every Cholesky
kind, the TRMM, the sparse paths, single- and two-rank runs, all with
`--check 1`. It writes `results_<label>.tsv` (exit code, residual,
factorization time, GEMM precision counts) and one log per case. The results
recorded for 0.2.0 are in chapter 3 of `docs/hicma-x-0.2.0-report.pdf`.

## Examples

Dense FP64 Cholesky, checked:

```bash
./tests/testing_potrf_tlr --N 4096 --NB 512 --kind_of_problem 2 --check 1
```

Tile low-rank Cholesky in FP64 (statistics 2-D square exponential):

```bash
./tests/testing_potrf_tlr --N 2700 --NB 270 --fixedacc 1e-8 --maxrank 130 --kind_of_problem 2 --kind_of_cholesky 2 --band_dense 1 --check 1
```

Mixed-precision TLR Cholesky with adaptive tile precisions:

```bash
./tests/testing_potrf_tlr --N 2700 --NB 270 --fixedacc 1e-8 --maxrank 130 --kind_of_problem 2 --kind_of_cholesky 1 --band_dense 1 --adaptive_decision 1 --check 1 --check_tol 1e-7
```

Automatic dense band size (statistics 3-D exponential):

```bash
./tests/testing_potrf_tlr --N 27000 --NB 540 --fixedacc 1e-8 --maxrank 540 --kind_of_problem 4 --auto_band 1 --check 1 -- -mca runtime_comm_coll_bcast 0
```

Runtime precision decision on one GPU (kind 10, needs `N % NB == 0`):

```bash
./tests/testing_potrf_tlr --N 16384 --NB 1024 --kind_of_problem 2 --gpus 1 --adaptive_decision_runtime 1 --check 1 --check_tol 1e-7
```

3-D RBF mesh (SARS-CoV-2 virus), sparse TLR Cholesky:

```bash
./tests/testing_potrf_tlr --N 10370 --NB 1037 --fixedacc 1e-4 --maxrank 50 --adddiag 0.1 --kind_of_problem 6 --band_dense 1 --send_full_tile 0 --lookahead 1 --auto_band 0 --mesh_file ../stars-h/SARS-CoV-2-meshes/singleviursdata/SortVirus10370.txt --numobj 1 --rbf_kernel 0 --radius 4.63e-04 --order 2 --density -1 --sparse 1 --check 1
```

The matrix size is determined by the mesh file (`--N` must match it).

Mixed-precision TRMM against DPLASMA:

```bash
./tests/testing_trmm_mp --N 2000 --K 1500 --NB 256 --check 1 --adaptive_decision 1 --fixedacc 1e-4
```

Climate emulator (needs the external data set):

```bash
./tests/testing_climate_emulator --latitude 120 --NB 1440 --N 14400 --gpus 1 --adaptive_decision 1 --mesh_file /path/to/climate/data
```

Genomics (kernel ridge regression) needs `-DHICMA_PARSEC_GENOMICS=ON` and a
CUDA build; see `BUILD.md`.

Mixed-precision dense Cholesky on a GB200 node (Grace + Blackwell, build with
`scripts/install_gb200.sh`), 2D Matern covariance, with the block-scaled FP8
tier and the emulated FP32 GEMMs; precisions decided before the factorization
(kind 8), then per GEMM at run time (kind 10):

```bash
./tests/testing_potrf_tlr --N 143360 --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1e-4 \
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --kind_of_cholesky 8 --gpus 1 \
    --mx_format mxfp8 --gemm_sp bf16x9
./tests/testing_potrf_tlr --N 143360 --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1e-4 \
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --adaptive_decision_runtime 1 --gpus 1 \
    --mx_format mxfp8 --gemm_sp bf16x9
```

## Requirements and limitations

- The Cholesky drivers need `N` to be a multiple of `NB`; other values are
  rejected at start-up. The TRMM supports partial tiles.
- `--kind_of_cholesky 10` (runtime decisions) is selected by
  `--adaptive_decision_runtime 1` and forces a dense band.
- The GPU GEMMs of kind 10 read the `{norm, precision}` record of each
  operand from its host copy (TRSM pushes it out; from another rank it arrives
  there) when that copy is pinned, valid and of the version the task reads,
  else from the GPU. `HICMA_NORM_META=device` always reads the GPU (the 0.2.0
  behaviour, one device-to-host copy and stream synchronization per GEMM),
  `verify` reads both and counts the records that differ; set to any value,
  including `host` (the default), it prints the counts at exit. The stage-in
  sizing of an operand from another rank reads its record the same way and
  keeps the FP64 size when the record is only in GPU memory, which happens
  when MPI receives in GPU memory (every tile dense, or
  `PARSEC_MCA_runtime_comm_use_device_types=gpu`) and
  `PARSEC_MCA_runtime_comm_short_limit=0` keeps the records out of PaRSEC's
  activation messages; with the default limit they arrive on the host. The
  counts cover every lookup, by the GEMMs and by the stage-in sizing.
- Kinds 1 to 4 have CUDA bodies only; on HIP they run on the CPU (`--gpus 0`).
- AMD GPUs (gfx90a) flush FP16 subnormals (|x| < 6.1e-5) to zero in their
  FP16 GEMMs. Adaptive decisions put small entries in FP16, so on AMD GPUs
  pass `--gemm_hp bf16` when every tile is dense: at N=30720 an
  adaptive kind-5 run gives 1.0e-5 in FP16 and 1.2e-8 in BF16 for
  `--fixedacc 1e-8`. A HIP run that uses FP16 tiles prints how many. Kind 10
  scales its FP16 operands on HIP and is not affected; the HIP builds' CTest
  cases of adaptive kinds 5, 8 and 9 use 0x20. gfx906 (Radeon VII) keeps FP16
  subnormals and has no BF16 hardware, so keep FP16 there (BF16 GEMMs made an
  adaptive kind-5 run 6x slower); its CTest cases still pass with 0x20.
  rocBLAS has no gfx906 kernels from ROCm 6.4 on: build against ROCm 6.3.
- `--enable_stochastic_rounding` is implemented for kinds 1 to 5 and the
  TRMM, not for kinds 8, 9 and 10.
- The GPU GEMM types other than the default are not implemented
  everywhere ("GPU GEMM types" below); the drivers refuse the others
  before the factorization.
- A static FP8 band (kind 8, `--band_dense_hp` < `--band_dense`) close to
  the diagonal can make the matrix indefinite: FP8 keeps 3 mantissa bits. On
  an H100 (problem kind 2, N=8192, NB=512), FP8 from tile distance 3 to 6
  fails with `info` > 0, from distance 8 on the residual is 1e-4 to 1e-5,
  and `--adddiag 100` makes distance 3 work (3.3e-5). With low-rank tiles
  the breakdown reaches HCORE as NaNs and aborts the run. `--adaptive_decision`
  places FP8 from the tile norms instead.
- `--datatype_convert 2` needs GPUs.
- On CPUs other than the A64FX (Fugaku), FP16 tiles are emulated: they model
  the accuracy of half precision, without a speed-up.
- One process per node is the fastest layout; several ranks per GPU work but
  need `-- --mca device_cuda_memory_use <percent>` (`device_hip_memory_use`
  on AMD GPUs) so that each rank reserves only a share of the device memory.
- Multi-rank GPU runs send from and receive into GPU memory when every tile
  is dense (the dense band covers the matrix and `--auto_band` is off) and
  the MPI library says it reads GPU memory (Open MPI's
  `MPIX_Query_rocm_support` or `MPIX_Query_cuda_support`, MPICH's
  `MPIX_GPU_query_support`). Otherwise every transfer goes through host
  memory (`PARSEC_MCA_runtime_comm_use_device_types=^gpu`): low-rank tiles
  run on the CPU, and an MPI library that does not read GPU memory gets a
  start-up note. An Open MPI or a UCX built without ROCm cannot read HIP
  memory. A user setting of `PARSEC_MCA_runtime_comm_use_device_types`, or
  of `PARSEC_MCA_mpi_gpu_aware=0`, overrides the choice; PaRSEC ignores the
  other `mpi_gpu_aware` values.

## Cholesky kinds (`--kind_of_cholesky`)

| Kind | Name | What it does | Devices |
|---|---|---|---|
| 1 | `DENSE_TLR_MP` | dense band in mixed precision, low-rank off-band tiles in FP64 or FP32 (`--adaptive_decision`) | CPU, CUDA |
| 2 | `DENSE_TLR_DP` | tile low-rank Cholesky in FP64 | CPU, CUDA |
| 3 | `DENSE_MP_BAND` | dense, FP64/FP32/FP16 bands (`--band_dense_dp`, `--band_dense_sp`) | CPU (no FP16 band), CUDA |
| 4 | `DENSE_SP_HP_BAND` | dense, FP32/FP16 bands | CPU (no FP16 band), CUDA |
| 5 | `DENSE_MP_GPU` | default: dense or banded, static or adaptive precisions, low-rank off-band | CPU, CUDA, HIP |
| 6 | `SPARSE_TLR_DP_GENERAL` | TLR Cholesky over the sparsity pattern (`--sparse 1`) | CPU |
| 7 | `SPARSE_TLR_DP_BALANCE` | kind 6 with load-balanced GEMM distribution (`--sparse 2`) | CPU |
| 8 | `DENSE_MP_GPU_FP8` | kind 5 with a static FP8 band (compute capability ≥ 8.9) | CPU, CUDA, HIP (FP8 only on CUDA with compute capability ≥ 8.9; FP16 elsewhere) |
| 9 | `DENSE_MP_GPU_FP8_SP` | kind 8 with every tile at FP32 or lower | CPU, CUDA, HIP (as kind 8) |
| 10 | `DENSE_MP_GPU_FP8_ADAPTIVE` | GEMM precisions decided at run time from the operand norms (`--adaptive_decision_runtime 1`) | CPU, CUDA, HIP |

Kinds 8 and 9 have their own kernels, `src/kernels/potrf_L_dense_mp_gpu_fp8.jdf`
and `potrf_L_dense_mp_gpu_fp8_sp.jdf`: kind 5's (`potrf_L_dense_mp_gpu.jdf`)
with FP8 branches, and for kind 9 FP32 diagonal tiles, since kind 9 has no
FP64 tile.
Kinds 5, 8 and 10 need FP64 diagonal tiles and refuse `--band_dense_dp 0`:
for FP32 diagonal tiles, use kind 9.

## Problem kinds (`--kind_of_problem`)

| Kind | Name | Notes |
|---|---|---|
| 0 | randtlr | synthetic matrix with equal ranks |
| 1 | ed-2d-sin | electrodynamics, 2-D |
| 2 | st-2d-sqexp | spatial statistics, 2-D squared exponential (the CI problem) |
| 3 | st-3d-sqexp | spatial statistics, 3-D squared exponential |
| 4 | st-3d-exp | spatial statistics, 3-D exponential |
| 5 | ed-3d-sin | electrodynamics, 3-D |
| 6 | md-3d-virus | RBF mesh deformation, virus mesh (`--mesh_file`) |
| 7 | md-3d-cube | RBF mesh deformation, cube |
| 8 | matern-2d | Matérn (kinds 8 to 13 need GSL) |
| 9 | space-time-matern-2d | space-time Matérn |
| 10 | space-time-matern-real-2d | space-time Matérn on real locations |
| 11 | space-time-matern-real-exageo-2d | ExaGeoStat variant |
| 12 | matern-2d-real | Matérn on real locations (`--mesh_file` with 2-D coordinates) |
| 13 | matern-2d-real-exageo | ExaGeoStat variant |
| 14 | krr_random_gene | kernel ridge regression, random genotypes |
| 15 | krr_gene | kernel ridge regression from files |

For kinds 0, 1, 5, 6 and 7 the STARS-H kernel places `--adddiag` on the
diagonal itself; for the others HiCMA-X adds it after generation. Either way
the shift is applied once and the reference matrix of `--check` carries it too.

## GPU GEMM types (`--gemm_hp`, `--gemm_sp`)

In a GPU run, a GEMM that updates an FP64 tile runs in FP64. For tiles stored
in FP32 or in a 16-bit type (set by the precision bands or the adaptive
decisions), two options choose the GEMM:

- `--gemm_hp NAME` for the 16-bit tiles;
- `--gemm_sp NAME` for the FP32 tiles.

Give the value after a space, as in `--gemm_hp bf16`. Both options can be
used in one run.

**Defaults:** `--gemm_hp fp16` (FP16 A and B, FP32 C and accumulation) and
`--gemm_sp fp32`, on CUDA and on HIP alike. A HIP run with FP16 tiles prints
a start-up note that suggests `bf16`, except on gfx906.

### `--gemm_hp`

| `--gemm_hp` | `--tensor_gemm` | A, B | C during the updates | Accumulation | Implemented in |
|---|---|---|---|---|---|
| `fp16` (default) | 0x8 | FP16 | FP32 | FP32 | everywhere |
| `fp16_c16_acc16` | 0x10 | FP16 | FP16 | FP16 | every Cholesky kind, not with `--adaptive_decision_runtime`, and on GPUs not when a low-rank tile has rank 0; the TRMM (same as `fp16` there) |
| `bf16` | 0x20 | BF16 | FP32 | FP32 | dense layout (`--band_dense` ≥ NT), kinds other than 3, not with `--datatype_convert 2` or `--adaptive_decision_runtime`; recommended on AMD GPUs; adaptive decisions then use BF16's epsilon |
| `bf16_c16` | 0x40 | BF16 | BF16 | FP32 | as `bf16` |
| `fp16_c16` | 0x80 | FP16 | FP16 | FP32 | the TRMM only; the Cholesky refuses it |

The TRMM keeps C in FP32 with `--accumulation_fp32` and in FP16 otherwise,
and accumulates in FP16 except with `fp16_c16`.

### `--gemm_sp`

- `fp32` (default).
- `tf32` uses the TF32 tensor cores of NVIDIA GPUs. It applies in kinds 1, 2,
  4, 5, 8, 9 and 10, and has no effect in kind 3, with
  `--adaptive_decision_runtime`, or in the TRMM. On AMD GPUs it warns and runs
  in FP32.
- `bf16x9` emulates FP32 on the tensor cores of NVIDIA GPUs: the operands and
  the result stay in FP32, cuBLAS splits each operand in three BF16 values
  and adds up the nine products (`CUBLAS_COMPUTE_32F_EMULATED_16BFX9`, per
  GEMM call). It applies where `tf32` does and also with
  `--adaptive_decision_runtime`. It needs a CUDA build with cuBLAS 13 or
  newer and is refused at start-up otherwise, on HIP too. Only the GEMMs are
  emulated, not the FP32 TRSM and SYRK.

Measured on one GB200 at tile size 2048, `bf16x9` takes 108 microseconds
against 294 for `cublasSgemm`, with an error against the exact product of
1.6e-7 against 6.0e-7 (`cublasSgemm` adds the 2048 products of an entry in
one pass). The table of the `--mx_format` section below has the
factorization with and without it: from 1e-4 on, up to 1.8 times the
throughput and a lower residual. `tf32` is faster still but rounds the
operands: a residual of 8.4e-6 at 1e-4 and at 1e-6 on the same matrix.

### Choosing a type

On an A100 (kind 5, N = 8192, NB = 1024, FP64/FP32/FP16 bands of 2/2/4
tiles), the residual ||LL^T-A||/||A|| depends on the 16-bit type:

| `--gemm_hp` | Residual |
|---|---|
| `fp16` | 8.5e-7 |
| `bf16` | 6.7e-6 |
| `fp16_c16_acc16` | 2.3e-5 |
| `bf16_c16` | 1.0e-4 |

The 16-bit types change the time by a few percent only: at N = 30720 on the
A100, with FP64/FP32 bands of 2/2 tiles and the rest in 16 bits, the
factorization takes 0.70 s with `fp16`, 0.66 s with `fp16_c16_acc16`, 0.66 to
0.69 s with `bf16` and 0.77 s with `bf16_c16`. For the FP32 tiles, an
FP64/FP32 band of 2/6 tiles (N = 8192) gives 5.1e-8 in FP32 and 5.1e-6 with
`tf32`; at N = 30720 with an FP32 band instead of the 16-bit tiles, `tf32`
cuts the time from 0.90 s to 0.56 s (FP64 throughout: 1.05 s).

- `fp16`, the default, is the most accurate.
- On AMD gfx90a GPUs (MI210, MI250X), use `bf16`: their FP16 GEMMs flush small
  values to zero ("Requirements and limitations" above).
- On gfx906 (Radeon VII), keep `fp16`: it has no BF16 hardware, and BF16 runs
  about 6x slower there.

### Examples

From the build directory. Kind 5 (the default kind) with FP64 tiles near the
diagonal, then FP32, then BF16:

```bash
./tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --band_dense_dp 2 --band_dense_sp 4 --band_dense_hp 8 --gemm_hp bf16 --check_tol 1e-4
```

The FP32 tiles in TF32:

```bash
./tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --band_dense_dp 2 --band_dense_sp 8 --gemm_sp tf32 --check_tol 1e-4
```

Kind 3 with FP16 accumulation:

```bash
./tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --gemm_hp fp16_c16_acc16 --check_tol 1e-4
```

### Command lines from 0.1.0

The 0.1.0 bitmask `--tensor_gemm` still works: the `--tensor_gemm` column of
the table above gives the value of each 16-bit type, and adding `0x4` selects
`--gemm_sp tf32`. `0x1` and `0x2` change nothing. If both forms are given,
`--gemm_hp` and `--gemm_sp` override the matching part of `--tensor_gemm`.

An unknown name, a bitmask with no 16-bit type or with several (`0x3`,
`0x18`), and a type that the chosen kind does not support are refused before
the factorization (most at start-up), with a message that says why.

## Block-scaled formats of the FP8 tier (`--mx_format`)

In kinds 8, 9 and 10 the tiles below FP16 run their GEMMs in FP8 E4M3 scaled
per tile. `--mx_format mxfp8` or `nvfp4` runs them in a block-scaled format
through cuBLASLt instead, on NVIDIA GPUs of compute capability 10.0
(Blackwell) and in a build with CUDA 12.9 or newer (tested with cuBLAS 13.1
and 13.2, those of CUDA 13.0.2 and 13.1). It is CUDA only. The option is refused at start-up on other NVIDIA
GPUs, on HIP (AMD GPUs), in a run without the FP8 tier (another kind, or
`--fp8 0`), and when cuBLASLt has no block-scaled GEMM for the tiles of the
run: each stream runs one such GEMM per tile shape before the factorization,
which also keeps the choice of the cuBLASLt algorithm and the loading of the
encode kernels out of the timed part.

- `mxfp8`: FP8 E4M3 in blocks of 32 entries with a power-of-two scale per
  block, the smallest for which no entry of the block saturates (OCP MX).
- `nvfp4`: FP4 E2M1 in blocks of 16 with an FP8 scale per block and one
  scale per tile.

The codes and scales of an operand are a slot type of the GPU operand cache
(`--operand_cache`): a tile is encoded once for every GEMM that reads it, with
the same bits as an encoding in every GEMM. Tiles are not sent in these
formats (a tile only GEMMs of this tier read is sent in FP32), the decisions
use the unit roundoff of the format, and the tile rows must be a multiple of
4 (`--NB`, and N % NB). The run prints `mx_format= ... mx_native= ...` at
start-up and `DENSE_FP8 GEMMs: format= ...` after the factorization; the
`R-LO` line has the `--gemm_sp` name and the `--mx_format` name in its last
two columns before `GITHASH`.

`tests/testing_mx_quant` (any CUDA GPU) checks the rounding to both formats
against the same arithmetic on the host, and `tests/testing_mx_native` the
encoders (any CUDA GPU) and the block-scaled GEMMs against FP32 GEMMs on
operands rounded by value (compute capability 10.0), then the same GEMMs on
operands kept encoded as in the operand cache, which must give the same
bits. CTest runs them as `gpu_mx_quant` and `gpu_mx_native`.

Measured on one GB200 (2D Matern with sigma 1, beta 0.1, nu 0.5, tile 2048;
Tflop/s at N=143360, ||LL^T-A||/||A|| at N=40960; precisions decided before
the factorization / per GEMM at run time):

| `--fixedacc` | `--mx_format mxfp8` | `mxfp8` with `--gemm_sp bf16x9` |
|---|---|---|
| 1e-2 | 419 / 365, 6.3e-5 / 1.8e-4 | 417 / 369, 6.3e-5 / 1.8e-4 |
| 1e-4 | 101 / 295, 7.0e-7 / 3.2e-6 | 177 / 336, 5.2e-7 / 3.2e-6 |
| 1e-6 | 60 / 130, 4.8e-7 / 4.9e-7 | 110 / 213, 1.4e-7 / 1.5e-7 |
| 1e-8 | 44 / 68, 2.3e-8 / 7.5e-8 | 53 / 117, 7.6e-9 / 1.3e-8 |

One run each, except 1e-4 with the decisions at run time: means of eight
runs, of which about one in eight is up to 13% slower than the others in
every configuration. With `--fp8_scaling 0` the factorization of this matrix
loses positive definiteness at 1e-2.

`docs/gb200-configurations.md` lists six configurations for applications on
GB200 and how to run them, with their residuals and throughput.

## Energy of the factorization

With `--energy`, every Cholesky reports the energy it used, from the
hardware counters read at its start and at its end:

```
[****] ENERGY(J)       1614.5 : hicma_parsec_cholesky	gpu= 1036.2 cpu_pkg= 476.2 dram= 102.1 average_power= 439.6 W (-1: not measured)
```

(FP64, N = 40960, one V100.) On that node the three
values agreed within 0.5 % with an external sampler that read the same
counters every 20 ms, for FP64, kind 10 and two processes sharing a GPU.

- `gpu`: the NVML energy counter of the NVIDIA GPUs the processes use
  (Volta and later). NVML comes with the driver and is opened at run time:
  a build needs no NVML, and where it is missing the GPU energy is not
  measured.
- `cpu_pkg`, `dram`: the RAPL counters of every CPU package (Intel, AMD)
  through the perf `power` PMU. They need
  `kernel.perf_event_paranoid` at 0 or below (no root otherwise). Some CPUs
  have no DRAM counter.
- One process per node reads the node's counters, so a GPU that two
  processes share counts once; rank 0 prints the sums over the nodes.
  The CPU package and DRAM values are given only when every node read
  them, so a sum never leaves a node out. `--verbose 1` says at start-up
  which counters are read and, if not, why.
- The total and `average_power` need the CPU packages and, in a GPU run,
  the GPUs (-1 otherwise); DRAM is added where it has a counter.
- The counters cover whole devices and packages: their idle power and any
  other process on them count too.
- The `R-LO` line has the three values (J) in the three columns before the
  `--gemm_sp` name, for the run whose time it reports (the fastest one with
  `--nruns`). -1 means not measured.
- The reading is off by default: no counter is opened, no
  `ENERGY(J)` line is printed, and the three `R-LO` columns are -1.
  `--energy` (or `--energy 1`) turns it on. `HICMA_ENERGY=1` in the
  environment does the same where the command line cannot be changed;
  `--energy 0` overrides it. Rank 0's setting is used on every rank.
  HIP builds do not measure the GPU energy yet, and the CPU counters are
  read on Linux only.

## Options

Generated from the option table in `src/core/hicma_parsec_internal.c`.
`--help` prints the same list. Options after a bare `--` go to PaRSEC
(`-- --parsec-help`).

| Option | Type | Description |
|---|---|---|
| `--cores` | int | Number of compute threads per process (default: number of physical cores) |
| `--gpus` | int | Number of GPUs per process (default: 0, CPU only) |
| `--P` | int | Rows (P) in the PxQ process grid (default: the squarest grid, P >= Q) |
| `--Q` | int | Columns (Q) in the PxQ process grid (default: NP/P) |
| `--grid_rows` | int | Same as --P |
| `--grid_cols` | int | Same as --Q |
| `--KP` | int | Block rows (KP) in the PxQ process grid (default: 1) |
| `--KQ` | int | Block columns (KQ) in the PxQ process grid (default: 1) |
| `--M` | int | Row dimension (M) of the matrices; must equal N (default: N) |
| `--N` | int | Column dimension (N) of the matrices (default: 2048) |
| `--K` | int | Columns (K) of B in the TRMM (default: N) |
| `--MB` | int | Row tile size; must equal NB (default: NB) |
| `--NB` | int | Tile size (default: 2048) |
| `--KB` | int | Tile size along K; must equal NB (default: NB) |
| `--check` | flag | Verify the results (--check, or --check 0\|1) |
| `--check_tol` | double | Residual bound \|\|LL^T-A\|\|_F/\|\|A\|\|_F accepted by --check (default: fixedacc) |
| `--verbose` | int | Extra verbose output: 1=normal, >1=more verbose about decisions |
| `--help` | flag | Show this help message |
| `--fixedrank` | int | Fixed rank threshold used in recompression stage of HCORE_GEMM |
| `--fixedacc` | double | Fixed accuracy threshold used in recompression stage of HCORE_GEMM |
| `--maxrank` | int | Maxrank limit used in creation of descriptors |
| `--genmaxrank` | int | Maxrank limit used in generation |
| `--compmaxrank` | int | Maxrank limit used in allocation of buffers for HiCMA_dpotrf operation |
| `--adddiag` | double | Add this number to diagonal elements to make the matrix positive definite |
| `--lookahead` | int | Set lookahead, from -1 to NT-1; default -1, will set to auto_tuned band_size_dense |
| `--trmm_window` | int | TRMM soft A-panel lookahead: -1=auto (default: unbounded on one process, 4*max(P,Q) distributed), 0=unbounded, positive=explicit lookahead |
| `--kind_of_problem` | int | Problem type |
| `--send_full_tile` | int | Send full tile instead of compressed |
| `--auto_band` | int | Auto select the most suitable band size |
| `--sparse` | int | Sparse mode: 0=no sparse, 1=band distribution, 2=diamond-shaped distribution |
| `--band_dense_dp` | int | Dense band double precision |
| `--band_dense_sp` | int | Dense band single precision |
| `--band_dense_hp` | int | Dense band half precision |
| `--band_dense` | int | Dense band size in tiles (default: NT, every tile dense; 1: only the diagonal dense, the other tiles low-rank) |
| `--band_low_rank_dp` | int | Low rank band double precision |
| `--band_dist` | int | If 0: normal two_dim_block_cyclic; if >0: with band distribution |
| `--band_p` | int | Row process grid on band, default 1 |
| `--adaptive_decision` | int | 0: disabled; ~0: adaptive_decision of each tile's format using norm approach |
| `--adaptive_decision_runtime` | int | 0: disabled; ~0: adaptive_decision of each tile's format using norm approach during runtime |
| `--adaptive_memory` | int | 0: memory allocated once; 1: memory reallocated per tile after precision decision |
| `--promotion_pool` | int | With --adaptive_decision_runtime 1, --adaptive_memory 1 and GPUs: FP64-sized pinned host buffers ready before the factorization for the tiles stored in FP32 that a GEMM promotes to FP64, instead of one allocation per promotion during it. -1 (default): as many as the host memory saved by the tiles stored in FP32; 0: off; > 0: that many per process |
| `--fp8` | int | FP8 GEMMs in kinds 8, 9 and 10: 1 (default) use them when every GPU has compute capability >= 8.9; 0: never (those tiles use HP) |
| `--fp8_scaling` | int | FP8 GEMMs: 1 (default) scale each operand tile by a power of two from its max entry; 0: unscaled |
| `--mx_format` | string | Format of the GEMMs of the FP8 tier in kinds 8, 9 and 10: `none` (default, FP8 E4M3 scaled per tile), `mxfp8` or `nvfp4`; compute capability 10.0 and CUDA 12.9 or newer |
| `--operand_cache` | int | GEMM operand tiles kept converted to the GEMM precision for reuse. GPU GEMMs: FP8, FP16/BF16, FP32 per GPU; -1 (default): up to 2*NT tiles per precision, each at most 5% of the GPU memory PaRSEC manages, taken when needed. CPU GEMMs of kind 10 with runtime decisions (processes without GPUs): FP32 copies of the FP64 panel tiles in host memory, each freed after the last GEMM of the process that reads it; -1 (default): up to a quarter of the process's panel tiles (at least 2*NT), taken when needed. 0: off (convert per GEMM); > 0: up to that many tiles per precision (GPU) or in all (host) |
| `--flush_subnormals` | int | CPU threads: 1 (default) flush subnormal results to zero and read subnormal inputs as zero (FTZ/DAZ on x86-64, FZ on AArch64) while HiCMA-X runs: low-precision BLAS on tiles with tiny entries no longer pays for subnormal arithmetic (2.0-2.5x for the mixed-precision kinds on a Broadwell CPU); 0: IEEE subnormals. GPU kernels and OmniCast conversions are not affected |
| `--arena_pinned_memory` | flag | PaRSEC's arena buffers (received and temporary tiles) in pinned host memory: 1 on, 0 off. Default: on in HIP processes with two or more GPUs (needed there), off otherwise (on CUDA it made two processes sharing an A100 6 % slower) |
| `--shape_auto` | int | Buffers of the tiles that GEMM, SYRK and TRMM tasks receive from other processes and only read: 1 (default) the size of the message (`[shape = AUTO]` in the JDFs), 0 the size of the declared tile type (maxrank for a low-rank tile). Results do not depend on it |
| `--adaptive_maxrank` | int | In -D 6, adaptively set the maxrank used in Cholesky based on the generation |
| `--kind_of_cholesky` | int | Cholesky type |
| `--mesh_file` | string | Path to mesh file |
| `--rbf_kernel` | int | Type of RBF basis function (0:Gaussian, 1:Expon, 2:InvQUAD, 3:InvMQUAD, 4:Maternc1, 5:Maternc2, 6:TPS, 7:CTPS, 8:Wendland) |
| `--radius` | double | Radius of influential nodes |
| `--order` | int | No, Morton, or Hilbert ordering (0, 1, or 2, respectively) |
| `--density` | double | Density of sphere packing for rbf application. Use -1 for random distribution |
| `--gemm_hp` | string | GPU GEMMs of the 16-bit tiles: `fp16` (FP16 A and B, FP32 C and accumulation; default), `fp16_c16_acc16`, `bf16`, `bf16_c16`, `fp16_c16` (TRMM only); see "GPU GEMM types" |
| `--gemm_sp` | string | GPU GEMMs of the FP32 tiles: `fp32` (default), `tf32` or `bf16x9` (FP32 emulated on NVIDIA tensor cores; cuBLAS 13 or newer) |
| `--tensor_gemm` | int | 0.1.0's bitmask for both: 0x8, 0x10, 0x20, 0x40 or 0x80 (the `--gemm_hp` types in table order), plus 0x4 for `tf32`; 0x1 and 0x2 are accepted and ignored. `--gemm_hp` and `--gemm_sp` override its parts |
| `--datatype_convert` | int | Convert datatype: 0=receiver convert always, 1=sender convert always (only in DENSE_MP_BAND), 2=adaptive |
| `--band_size_termination` | double | --auto_band on CPUs: widen the dense band while the TLR operations of the next band times this factor exceed the dense ones (default 0.67); with GPUs the factor comes from the GPU/CPU performance model and this value is ignored |
| `--left_looking` | int | Modified left-looking Cholesky (row) |
| `--enable_stochastic_rounding` | int | Stochastic rounding for the down-conversions (0 or 1); not in kinds 8, 9 and 10 |
| `--nruns` | int | Number of Cholesky runs (default: 1); more than one needs the dense layout without --check, --auto_band, --adaptive_memory or --sparse |
| `--accumulation_fp32` | int | TRMM: store the FP16 tiles of B in FP32 and accumulate their GEMMs in FP32 (0 or 1) |
| `--energy` | flag | Read the GPU, CPU package and DRAM energy counters around every Cholesky and print the ENERGY(J) line: 1 on, 0 off (the R-LO energy columns are then -1). Default: off, or on with HICMA_ENERGY=1 in the environment. Rank 0's value is used everywhere |
| `--time_slots` | int | Time slots in kernels |
| `--sigma` | double | Sigma in kernels |
| `--beta` | double | Beta in kernels |
| `--nu` | double | Nu in kernels |
| `--beta_time` | double | Beta time in kernels |
| `--nu_time` | double | Nu time in kernels |
| `--nonsep_param` | double | Nonsep param in kernels |
| `--noise` | double | Noise in kernels |
| `--HNB` | int | Inner NB used for recursive algorithms (default: 300) |
| `--nsnp` | int | Number of SNPs (number of snps for each individual) |
| `--numobj` | int | Number of objects (number of viruses within a population) |
| `--latitude` | int | Latitude parameter for climate modeling |
| `--wavek` | double | Wave number for electrodynamics problem |
| `--pheno_file` | string | Phenotype file path |
| `--rhs` | int | Right-hand side vector |

## Tuning notes

1. With a dense band wider than one tile, `-- -mca runtime_comm_coll_bcast 0`
   is faster.
2. Set `--cores` to the number of cores minus one when a core is needed for
   communication.
3. Choose a process grid as square as possible (`--P`), with P ≤ Q; without
   `--P` the drivers take the squarest grid with P ≥ Q.
4. The tile size has to be tuned per problem and machine; for dense problems a
   quick scan of a few sizes is enough.
5. Suggested `--maxrank`: 150 for `--kind_of_problem 2`, 500 for 3, NB/2 for 4,
   200 for 6 with `--radius 3.7e-03`.
6. One process per node; with one process per NUMA domain or GPU, bind the
   processes explicitly (for example with Slurm's `--cpu_bind` and
   `--gpu-bind`). PaRSEC starts its threads only on the cores a process is
   bound to, and Open MPI binds each process to one core by default (`cores=1`
   in the parameter printout, and rank 0 warns when the processes of its node
   use half of its cores or fewer). With Open MPI, run one process per node
   with `--map-by ppr:1:node --bind-to none`, or one per socket with
   `--map-by ppr:1:package:pe=<cores per socket>` (Open MPI 5 refuses a
   binding that spans sockets). With two processes on a two-socket, 36-core
   node, a TLR factorization at N=16384 takes 11.5 s with the default binding
   and 1.04 s with `--map-by ppr:1:package:pe=18`. Rank 0 also warns when the
   processes of its node start more worker threads than it has cores
   (`--bind-to none` with several processes per node: 1.28 s in that case).
7. A GPU build runs on the CPU unless `--gpus` is given (rank 0 says so when
   GPUs are visible). The dense FP64 Cholesky at N=30720 runs at 9.2 Tflop/s
   on one A100 (`--gpus 1 --NB 1024`) and at 1.3 Tflop/s on the node's 36 CPU
   cores (`--NB 512`).
   On one MI250X GCD (Frontier) the dense FP64 Cholesky at N=30720 runs at
   13.1 Tflop/s (DPLASMA: 9.9), an FP64/FP32 band of 2/2 tiles with the rest in
   BF16 (`--band_dense_dp 2 --band_dense_sp 4 --gemm_hp bf16`) at 18.3;
   one process drives several GCDs with `--gpus n` (0.74 s on 1, 0.26 s on 8).
   With Cray MPICH, remote data goes through host memory unless
   `MPICH_GPU_SUPPORT_ENABLED=1` is set and the GTL library is linked
   (`scripts/machines/install_frontier.sh`); bind one rank per GCD with
   `srun -c 7 --gpus-per-task=1 --gpu-bind=closest`.
8. `--nruns n` factorizes the same matrix n times only in the dense layout
   (`--band_dense` ≥ NT) without `--check`, `--auto_band`, `--adaptive_memory`
   or `--sparse`, where A is regenerated between runs. Elsewhere a later run
   would factorize the previous factor, so one run is done and a warning says
   so: launch the driver once per measurement. `--verbose 1` prints the
   decisions taken at set-up (band sizes, lookahead, memory layout).
9. The Tflops of the `hicma_parsec_cholesky` line is the dense FP64 count
   (N³/3) divided by the factorization time. For TLR and mixed-precision runs
   it is an equivalent rate that can exceed the machine's peak;
   `Operation_counts` reports the operations performed.
10. GPUs of different generations in one run go at the pace of the slowest:
   the tiles are split evenly. On a node with an H100 and a V100, the dense
   FP64 Cholesky at N=30720 took 0.53 s on the H100 alone, 2.3 s on both with
   one process per GPU, and 4.7 s on both in one process; keep the fastest
   GPU with `CUDA_VISIBLE_DEVICES`. On the H100, NB=2048 was 5 % faster than
   1024 at that size (18.5 to 19.4 Tflop/s against 17.5 to 18.2).
11. DPLASMA's `testing_dpotrf`, a natural reference, uses every visible GPU
   unless given `-g 0`.
12. Several GPUs in one process (`--gpus n`) scale when the GPUs can read
   each other's memory directly. On a node with eight V100s (NVLink within
   each socket's four GPUs, some pairs across the sockets), the dense FP64
   Cholesky at N=40960, NB=1024 takes 3.7 s on one GPU, 1.95 s on two and
   1.06 s on four linked ones (DPLASMA: 4.1, 2.4 and 1.3 s). When some pair
   of the GPUs in use is not linked, PaRSEC copies the output of every GPU
   task back to host memory (90 GB instead of 6 GB in this run): two GPUs of
   each socket take 4.3 s, all eight 2.4 s. Rank 0 says so at start-up;
   `nvidia-smi topo -m` shows the links, and `CUDA_VISIBLE_DEVICES` selects
   a linked set.
13. On one node, one process with all the GPUs is faster than one rank per
   GPU or per socket: the same factorization takes 4.7 s with two ranks of
   four GPUs and 3.9 s with eight ranks of one, because tiles that move
   between ranks go from the GPU to host memory, through MPI, and back.
   Use several ranks to span nodes, not the GPUs of a node.
14. The operand caches (`--operand_cache`, on by default) keep converted
   GEMM operands for reuse. In the mixed-precision Cholesky a panel tile is
   sent once, in the highest precision any of its consumers needs (usually
   FP64), and each lower-precision GEMM reads it in its own precision. Before
   0.2.0 every such GEMM converted both of its operands again, so a tile was
   converted up to NT-1 times. Each GPU now keeps the converted copies, one
   cache per element size (FP8, 16-bit, 32-bit): a tile is converted once per
   GPU and precision, and the other GEMMs on that GPU reuse it. A panel tile
   no longer changes after its TRSM and its conversion depends only on the
   tile, so results are bit-identical. The caches take GPU memory only when a
   conversion happens (by default up to 2*NT tiles and 5 % of the memory
   PaRSEC manages, per cache); when one is full, the least recently used tile
   is converted again. On an H100 at N = 45056, FP8-heavy factorizations run
   1.07-1.08x faster. The CPU GEMMs of kind 10 (runtime precision decisions,
   processes without GPUs) keep the FP32 copy of each FP64 panel tile until
   the last GEMM of the process that reads it, instead of converting it per
   GEMM: 1.13-1.16x, identical factors. `--operand_cache 0` turns both off
   (one conversion per GEMM, as before); `--operand_cache N` caps them at N
   tiles. Chapters 7 and 10 of `docs/hicma-x-0.2.0-report.pdf` have the design
   and the measurements.
