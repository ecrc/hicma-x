# HiCMA-X

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Quick start](#quick-start)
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
