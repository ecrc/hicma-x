# HiCMA-X

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Quick start](#quick-start)
- [GPU GEMM types](#gpu-gemm-types)
- [Building](#building)
- [Testing](#testing)
- [Release notes](#release-notes)
- [Literature](#literature)

## Overview

HiCMA-X, formerly HiCMA-PaRSEC, i.e., Hierarchical Computations on Manycore Architectures (HiCMA) powered by Parallel Runtime Scheduler and Execution Controller (PaRSEC), combines the linear algebraic contributions of mixed-precision and low-rank computations. The framework features adaptive memory management and precision selection capabilities to optimize performance and accuracy for extreme-scale scientific computing applications.

<p align="center">
  <a href="docs/HiCMA-PaRSEC_flyer_SC25.pdf">
    <img src="docs/HiCMA-PaRSEC_flyer_SC25.png" alt="HiCMA-PaRSEC poster" width="860">
  </a><br>
</p>

## Features

### Core Computational Capabilities
- **Matrix Operations**: Matrix multiplication, Cholesky factorization, rank-k updates, etc.
- **Tile Low-Rank (TLR) Computations**: Hierarchical matrix representations for sparse problems
- **Mixed Precision Support**: Double, single, half, and FP8 precision arithmetic
- **Adaptive Memory Management**: Dynamic memory allocation and precision selection
- **GPU Acceleration**: CUDA and HIP support for heterogeneous computing

### Runtime and Parallelism
- **PaRSEC Dynamic Runtime**: Task-based parallel execution with automatic load balancing
- **Multi-Platform Support**: Shared and distributed-memory environments
- **Multi-GPU Systems**: Scalable GPU acceleration across multiple devices
- **Extreme Scale**: Optimized for exascale computing applications

### Data-type conversions and operand caches
- **OmniCast**: every conversion between FP64, FP32, FP16, BF16, FP8 and
  integers, on the CPU and on CUDA and HIP GPUs, goes through the OmniCast
  library (submodule `omnicast/`, names `omnicast_*` / `OMNICAST_*`). HiCMA-X
  checks each call with `HICMA_OMNICAST()`, which stops the run with the
  failed call and its error.
- **GPU operand cache** (`--operand_cache`, on by default). In the
  mixed-precision Cholesky a panel tile is sent once, in the highest precision
  any of its consumers needs (usually FP64), and each lower-precision GEMM
  reads it in its own precision. Before 0.2.0 every such GEMM converted both
  of its operands again, so a tile was converted up to NT-1 times. Each GPU
  now keeps the converted copies, one cache per element size (FP8, 16-bit,
  32-bit): a tile is converted once per GPU and precision, and the other GEMMs
  on that GPU reuse it. A panel tile no longer changes after its TRSM and its
  conversion depends only on the tile, so results are bit-identical. The
  caches take GPU memory only when a conversion happens (by default up to
  2*NT tiles and 5 % of the memory PaRSEC manages, per cache); when full, the
  least recently used tile is converted again. H100, N = 45056: 1.07-1.08x
  for FP8-heavy factorizations.
- **Host operand cache** (same option). The CPU GEMMs of kind 10 (runtime
  precision decisions, processes without GPUs) keep the FP32 copy of each
  FP64 panel tile until the last GEMM of the process that reads it, instead
  of converting it per GEMM: 1.13-1.16x, identical factors.
- `--operand_cache 0` turns both off (one conversion per GEMM, as before);
  `--operand_cache N` caps them at N tiles. Chapters 7 and 10 of
  `docs/hicma-x-0.2.0-report.pdf` have the design and the measurements.

### Application Domains
- **Climate Emulator**: Exascale climate emulator with spherical harmonic transforms
- **Geospatial Modeling**: Spatial statistics and environmental applications
- **Genomics**: Genetic analysis
- **Hamming Distance**: Hamming distance computations
- **Scientific Computing**: 3D unstructured mesh deformation (e.g., SARS-CoV-2 modeling)

## Quick start

MPI and a BLAS/LAPACKE that is safe to call from several threads (MKL
sequential, or a threaded OpenBLAS with `OPENBLAS_NUM_THREADS=1`; a sequential
OpenBLAS needs `USE_LOCKING=1`) come from the system;
PaRSEC, DPLASMA, STARS-H, HCORE and OmniCast (data-type conversions) are
built from the submodules.

```bash
git clone --recursive https://github.com/ecrc/hicma-x.git
cd hicma-x
cmake -S . -B build -G Ninja        # add -DHICMA_PARSEC_HAVE_CUDA=ON for NVIDIA GPUs
cmake --build build
ctest --test-dir build -L hicma -LE gpu
```

A tile low-rank Cholesky in FP64, checked; add `--gpus 1` on a CUDA build,
which otherwise runs on the CPU (kinds 1 to 4 have no HIP GPU bodies):

```bash
build/tests/testing_potrf_tlr --N 8192 --NB 512 --kind_of_problem 2 --kind_of_cholesky 2 --band_dense 1 --fixedacc 1e-8 --maxrank 150 --check 1
```

`--band_dense 1` keeps only the diagonal tiles dense; without it every tile is
dense. With several processes, give each one the cores it should use: PaRSEC runs
its threads only on the cores the launcher binds the process to, and Open MPI
binds each process to a single core by default. With Open MPI, one process per
node:

```bash
mpirun -n <nodes> --map-by ppr:1:node --bind-to none build/tests/testing_potrf_tlr ...
```

or one process per socket of 18 cores: `--map-by ppr:1:package:pe=18`.

`--help` lists the options; [TESTS.md](TESTS.md) explains them and gives
tuning notes.

## GPU GEMM types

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

| Value | A, B | C during the updates | Accumulation | Where it works |
|---|---|---|---|---|
| `fp16` (default) | FP16 | FP32 | FP32 | everywhere |
| `fp16_c16_acc16` | FP16 | FP16 | FP16 | every Cholesky kind, not with `--adaptive_decision_runtime`, and on GPUs not when a low-rank tile has rank 0; in the TRMM the same as `fp16` |
| `bf16` | BF16 | FP32 | FP32 | dense layout only (`--band_dense` ≥ NT), not kind 3, not with `--datatype_convert 2` or `--adaptive_decision_runtime` |
| `bf16_c16` | BF16 | BF16 | FP32 | as `bf16` |
| `fp16_c16` | FP16 | FP16 | FP32 | the TRMM only; the Cholesky refuses it |

With `bf16` or `bf16_c16`, the adaptive decisions use BF16's epsilon.

### `--gemm_sp`

- `fp32` (default).
- `tf32` uses the TF32 tensor cores of NVIDIA GPUs. It applies in kinds 1, 2,
  4, 5, 8, 9 and 10, and has no effect in kind 3, with
  `--adaptive_decision_runtime`, or in the TRMM. On AMD GPUs it warns and runs
  in FP32.

### Examples

Kind 5 (the default kind) with FP64 tiles near the diagonal, then FP32, then
BF16:

```bash
build/tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --band_dense_dp 2 --band_dense_sp 4 --band_dense_hp 8 --gemm_hp bf16 --check_tol 1e-4
```

The FP32 tiles in TF32:

```bash
build/tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --band_dense_dp 2 --band_dense_sp 8 --gemm_sp tf32 --check_tol 1e-4
```

Kind 3 with FP16 accumulation:

```bash
build/tests/testing_potrf_tlr --kind_of_problem 2 --N 8192 --NB 1024 --gpus 1 --check 1 --kind_of_cholesky 3 --band_dense_dp 2 --band_dense_sp 4 --gemm_hp fp16_c16_acc16 --check_tol 1e-4
```

### Choosing a type

On an A100 (kind 5, N = 8192, NB = 1024, FP64/FP32/FP16 bands of 2/2/4
tiles), the residual ||LL^T-A||/||A|| depends on the 16-bit type:

| `--gemm_hp` | Residual |
|---|---|
| `fp16` | 8.5e-7 |
| `bf16` | 6.7e-6 |
| `fp16_c16_acc16` | 2.3e-5 |
| `bf16_c16` | 1.0e-4 |

The 16-bit types change the time by a few percent only. For an FP32 band,
`tf32` cut the time from 0.90 s to 0.56 s, and the residual went from 5.1e-8
to 5.1e-6.

- `fp16`, the default, is the most accurate.
- On AMD gfx90a GPUs (MI210, MI250X), use `bf16`: their FP16 GEMMs flush small
  values to zero.
- On gfx906 (Radeon VII), keep `fp16`: it has no BF16 hardware, and BF16 runs
  about 6x slower there.

### Command lines from 0.1.0

The 0.1.0 bitmask `--tensor_gemm` still works:

| `--tensor_gemm` | Same as |
|---|---|
| `0x8` | `--gemm_hp fp16` |
| `0x10` | `--gemm_hp fp16_c16_acc16` |
| `0x20` | `--gemm_hp bf16` |
| `0x40` | `--gemm_hp bf16_c16` |
| `0x80` | `--gemm_hp fp16_c16` |
| plus `0x4` | `--gemm_sp tf32` |

`0x1` and `0x2` change nothing. If both forms are given, `--gemm_hp` and
`--gemm_sp` override the matching part of `--tensor_gemm`.

An unknown name, a bitmask with no 16-bit type or with several (`0x3`,
`0x18`), and a type that the chosen kind does not support are refused before
the factorization, with a message that says why. "GPU GEMM types" in
[TESTS.md](TESTS.md) has the full details and the timings.

## Building

For detailed instructions, please refer to [BUILD.md](BUILD.md).

## Testing

See [TESTS.md](TESTS.md) for the test suite (`ctest -L hicma`), the drivers,
their options and the correctness checks.

## Release notes

[RELEASE.md](RELEASE.md) describes the current release, its supported
configurations and known limitations; [CHANGELOG.md](CHANGELOG.md) lists the
changes. The code review behind the 0.2.0 release is in
[docs/code-review.md](docs/code-review.md), and how 0.2.0 was tested and what
it measured, with figures and tables, is in
[docs/hicma-x-0.2.0-report.pdf](docs/hicma-x-0.2.0-report.pdf).


## Literature

### 2025
- R. Alomairy, S. Abdulah, Q. Cao, D. Keyes, and H. Ltaief. "Sustainably Modeling a Sustainable Future Climate." *IEEE High Performance Extreme Computing Conference*, 2025.

- R. Alomairy, Q. Cao, H. Ltaief, and D. Keyes. "Scalable Low-Rank Solvers for Large-Scale 3D Mesh Deformation Using Global and Compact Support RBF Kernels." *IEEE International Symposium on Cluster, Cloud, and Internet Computing (CCGRID, TCSC SCALE Challenge Award, Finalist)*, 2025.

- R. Alomairy, Q. Cao, H. Ltaief, D. E. Keyes, and A. Edelman. "Scalable Hamming Distance Computation Using Accelerated Matrix Transformations." *ISC High Performance*, 2025.

### 2024
- S. Abdulah, A. H. Baker, G. Bosilca, Q. Cao, S. Castruccio, M. G. Genton, D. E. Keyes, Z. Khalid, H. Ltaief, Y. Song, G. L. Stenchikov, and Y. Sun. "Boosting Earth System Model Outputs And Saving PetaBytes in their Storage Using Exascale Climate Emulators." *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, **ACM Gordon Bell Prize for Climate Modelling**, 2024.

- H. Ltaief, R. Alomairy, Q. Cao, J. Ren, L. Slim, T. Kurth, B. Dorschner, S. Bougouffa, R. Abdelkhalek, and D. E. Keyes. "Toward Capturing Genetic Epistasis From Multivariate Genome-Wide Association Studies Using Mixed-Precision Kernel Ridge Regression." *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, **ACM Gordon Bell Prize Finalist**, 2024.

### 2023
- Q. Cao, S. Abdulah, H. Ltaief, M. G. Genton, D. E. Keyes, and G. Bosilca. "Reducing Data Motion and Energy Consumption of Geospatial Modeling Applications Using Automated Precision Conversion." *IEEE International Conference on Cluster Computing (CLUSTER)*, 2023.

### 2022
- Q. Cao, S. Abdulah, R. Alomairy, Y. Pei, P. Nag, G. Bosilca, J. Dongarra, M. G. Genton, D. E. Keyes, H. Ltaief, and Y. Sun. "Reshaping geostatistical modeling and prediction for extreme-scale environmental applications." *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, **ACM Gordon Bell Prize Finalist**, 2022.

- S. Abdulah, Q. Cao, Y. Pei, G. Bosilca, J. Dongarra, M. G. Genton, D. E. Keyes, H. Ltaief, and Y. Sun. "Accelerating geostatistical modeling and prediction with mixed-precision computations: A high-productivity approach with parsec." *IEEE Transactions on Parallel and Distributed Systems (TPDS)*, 2022.

- Q. Cao, R. Alomairy, Y. Pei, G. Bosilca, H. Ltaief, D. Keyes, and J. Dongarra. "A framework to exploit data sparsity in tile low-rank Cholesky factorization." *IEEE International Parallel & Distributed Processing Symposium (IPDPS)*, 2022.

### 2021
- Q. Cao, Y. Pei, K. Akbudak, G. Bosilca, H. Ltaief, D. Keyes, and J. Dongarra. "Leveraging parsec runtime support to tackle challenging 3d data-sparse matrix problems." *IEEE International Parallel and Distributed Processing Symposium (IPDPS)*, 2021.

### 2020
- Q. Cao, Y. Pei, K. Akbudak, A. Mikhalev, G. Bosilca, H. Ltaief, D. Keyes, and J. Dongarra. "Extreme-scale task-based Cholesky factorization toward climate and weather prediction applications." *ACM Platform for Advanced Scientific Computing Conference (PASC)*, 2020.

### 2019
- Q. Cao, Y. Pei, T. Herault, K. Akbudak, A. Mikhalev, G. Bosilca, H. Ltaief, D. Keyes, and J. Dongarra. "Performance analysis of tile low-rank Cholesky factorization using parsec instrumentation tools." *IEEE/ACM International Workshop on Programming and Performance Visualization Tools (ProTools at SC)*, 2019.
