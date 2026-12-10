# HiCMA-X

HiCMA-X, formerly HiCMA-PaRSEC (Hierarchical Computations on Manycore
Architectures, powered by the PaRSEC runtime), combines mixed-precision and
tile low-rank linear algebra for extreme-scale scientific applications. It
chooses the precision of each tile (FP64, FP32, FP16, BF16 or FP8) and whether
the tile is stored dense or low-rank, so that a factorization runs faster and
in less memory at the accuracy the application needs, on CPUs and on NVIDIA
and AMD GPUs, from one node to many.

<p align="center">
  <a href="docs/HiCMA-PaRSEC_flyer_SC25.pdf">
    <img src="docs/HiCMA-PaRSEC_flyer_SC25.png" alt="HiCMA-PaRSEC poster" width="860">
  </a><br>
</p>

## Contents

- [Where to read what](#where-to-read-what)
- [Features](#features)
- [Quick start](#quick-start)
- [Publications](#publications)
- [License](#license)

## Where to read what

| To | Read |
|---|---|
| install the dependencies and build | [BUILD.md](BUILD.md) |
| build on Frontier, Alps, Leonardo, Polaris or another machine with an install script | [BUILD.md: machine install scripts](BUILD.md#6-system-specific-issues) |
| run the test suite and the validation matrix | [TESTS.md: Running the tests](TESTS.md#running-the-tests) |
| find example command lines | [TESTS.md: Examples](TESTS.md#examples) |
| look up an option, a Cholesky kind or a problem kind | [TESTS.md: Options](TESTS.md#options), [Cholesky kinds](TESTS.md#cholesky-kinds---kind_of_cholesky), [Problem kinds](TESTS.md#problem-kinds---kind_of_problem) |
| choose the GPU GEMM types (`--gemm_hp`, `--gemm_sp`) | [TESTS.md: GPU GEMM types](TESTS.md#gpu-gemm-types---gemm_hp---gemm_sp) |
| make runs fast (process binding, grid, tile size, GPUs, operand caches) | [TESTS.md: Tuning notes](TESTS.md#tuning-notes) |
| measure the energy of a factorization | [TESTS.md: Energy of the factorization](TESTS.md#energy-of-the-factorization) |
| check what is supported and the known limitations | [RELEASE.md](RELEASE.md) |
| upgrade from 0.1.0 | [RELEASE.md: Upgrading from 0.1.0](RELEASE.md#upgrading-from-010) |
| see every change | [CHANGELOG.md](CHANGELOG.md) |
| read how 0.2.0 was designed, tested and measured, with figures and tables | [docs/hicma-x-0.2.0-report.pdf](docs/hicma-x-0.2.0-report.pdf) |
| read the code review behind 0.2.0 | [docs/code-review.md](docs/code-review.md) and [docs/release-improvement-plan.md](docs/release-improvement-plan.md) |
| cite HiCMA-X | [Publications](#publications) |

## Features

- **Cholesky factorizations** of dense, banded and tile low-rank (TLR)
  matrices, in ten variants (`--kind_of_cholesky`) from FP64 TLR to FP8 with
  precisions decided at run time; also matrix multiplication, rank-k updates
  and a mixed-precision TRMM.
- **Mixed precision**: FP64, FP32, FP16, BF16 and FP8 tiles, set in bands
  around the diagonal, chosen per tile from the tile norms
  (`--adaptive_decision`), or chosen per GEMM at run time
  (`--adaptive_decision_runtime`).
- **Adaptive memory management** (`--adaptive_memory`): tile memory follows
  the precision decisions.
- **CPUs and GPUs**: CUDA and HIP, several GPUs per process, shared and
  distributed memory, scheduled by the PaRSEC task runtime.
- **Data-type conversions** through the OmniCast library (submodule
  `omnicast/`); each GPU keeps the converted GEMM operands for reuse
  (`--operand_cache`).
- **Applications**: an exascale climate emulator (spherical harmonic
  transforms), geospatial statistics, genomics (kernel ridge regression),
  Hamming distance, and 3-D unstructured mesh deformation (SARS-CoV-2).

## Quick start

You need CMake 3.21, C/C++ and Fortran compilers, MPI with
`MPI_THREAD_MULTIPLE`, and a BLAS/LAPACKE that is safe to call from several
threads (MKL sequential, or a threaded OpenBLAS with `OPENBLAS_NUM_THREADS=1`;
a sequential OpenBLAS needs `USE_LOCKING=1`). PaRSEC, DPLASMA, STARS-H, HCORE
and OmniCast come as submodules and are built with HiCMA-X.
[BUILD.md](BUILD.md) has the build options and the GPU builds.

**1. Build and run the tests**

```bash
git clone --recursive https://github.com/ecrc/hicma-x.git
cd hicma-x
cmake -S . -B build -G Ninja        # add -DHICMA_PARSEC_HAVE_CUDA=ON for NVIDIA GPUs
cmake --build build
ctest --test-dir build -L hicma -LE gpu
```

For AMD GPUs, configure with `-DHICMA_PARSEC_HAVE_HIP=ON
-DCMAKE_HIP_ARCHITECTURES=gfx90a` (or your GPU's architecture).

**2. Run a factorization**

A tile low-rank Cholesky in FP64, checked against a dense FP64 factorization:

```bash
build/tests/testing_potrf_tlr --N 8192 --NB 512 --kind_of_problem 2 --kind_of_cholesky 2 --band_dense 1 --fixedacc 1e-8 --maxrank 150 --check 1
```

- `--band_dense 1` keeps only the diagonal tiles dense; without it every tile
  is dense.
- A GPU build runs on the CPU unless you add `--gpus 1`. Kinds 1 to 4 have no
  HIP GPU bodies, so on AMD GPUs they run on the CPU.
- `--help` lists the options; [TESTS.md](TESTS.md) explains them and has more
  examples.

**3. Run with several processes**

Give each process the cores it should use: PaRSEC runs its threads only on
the cores the launcher binds the process to, and Open MPI binds each process
to a single core by default. With Open MPI, one process per node:

```bash
mpirun -n <nodes> --map-by ppr:1:node --bind-to none build/tests/testing_potrf_tlr ...
```

or one process per socket of 18 cores: `--map-by ppr:1:package:pe=18`.
[TESTS.md: Tuning notes](TESTS.md#tuning-notes) has more on binding and GPUs.

## Publications

### 2026
- Q. Cao, T. Mary, R. Alomairy, H. Ltaief, and D. E. Keyes. "Right Precision, Right Place: Runtime Adaptations for Mixed-Precision Cholesky Factorization." Preprint, HAL hal-05793453, 2026.

- X. Zhang, S. Abdulah, Q. Cao, J. French, R. Alomairy, M. G. Genton, and D. E. Keyes. "Mixed-Precision GPU Acceleration for Confidence Regions of Spatial Excursion Sets." Preprint, arXiv:2610.25039, 2026.

### 2025
- R. Alomairy, S. Abdulah, Q. Cao, D. Keyes, and H. Ltaief. "Sustainably Modeling a Sustainable Future Climate." *IEEE High Performance Extreme Computing Conference*, 2025.

- R. Alomairy, Q. Cao, H. Ltaief, and D. Keyes. "Scalable Low-Rank Solvers for Large-Scale 3D Mesh Deformation Using Global and Compact Support RBF Kernels." *IEEE International Symposium on Cluster, Cloud, and Internet Computing (CCGRID, TCSC SCALE Challenge Award, Finalist)*, 2025.

- R. Alomairy, Q. Cao, H. Ltaief, D. E. Keyes, and A. Edelman. "Scalable Hamming Distance Computation Using Accelerated Matrix Transformations." *ISC High Performance*, 2025.

- R. Alomairy, Q. Cao, H. Ltaief, and D. E. Keyes. "Analyzing Data Sparsity in Global and Compact Support Radial Basis Functions for 3D Unstructured Mesh Deformation." *Workshop on Asynchronous Many-Task Systems and Applications (WAMTA)*, 2025.

### 2024
- S. Abdulah, A. H. Baker, G. Bosilca, Q. Cao, S. Castruccio, M. G. Genton, D. E. Keyes, Z. Khalid, H. Ltaief, Y. Song, G. L. Stenchikov, and Y. Sun. "Boosting Earth System Model Outputs And Saving PetaBytes in their Storage Using Exascale Climate Emulators." *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, **ACM Gordon Bell Prize for Climate Modelling**, 2024.

- H. Ltaief, R. Alomairy, Q. Cao, J. Ren, L. Slim, T. Kurth, B. Dorschner, S. Bougouffa, R. Abdelkhalek, and D. E. Keyes. "Toward Capturing Genetic Epistasis From Multivariate Genome-Wide Association Studies Using Mixed-Precision Kernel Ridge Regression." *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, **ACM Gordon Bell Prize Finalist**, 2024.

- Q. Cao, T. Herault, A. Bouteiller, J. Schuchart, and G. Bosilca. "Evaluating PaRSEC Through Matrix Computations in Scientific Applications." *Workshop on Asynchronous Many-Task Systems and Applications (WAMTA)*, 2024.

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

## License

BSD 3-Clause; see [LICENSE](LICENSE).
