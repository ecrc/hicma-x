# HiCMA-X on GB200: six configurations for applications

For the application side (ExaGeoStat): which flags, how to run them, what to expect. Measured on 2 and 3 December 2026 on `main` at `6b181e8` with the two options of section 1 added.
Accuracy comes first in every choice; throughput is given after it.

## 1. What the configurations use

- The casts (OmniCast) that `main` has since pull request 14: all six configurations.
- The operand cache of `main` (`--operand_cache`, on by default): Tuned and Tuned-MX. The base runs without it (`--operand_cache 0`).
- `--gemm_sp bf16x9`: the FP32 GEMMs emulated on tensor cores (Tuned and Tuned-MX).
- `--mx_format mxfp8`: MXFP8 in place of the FP8 tier (Tuned-MX).
- `--check --check_tol 1` in the accuracy runs: `--check` ends with an error when the residual is above `--check_tol` (default: the request), and some configurations end above the request (section 4).
- The code before pull request 14, commit `6e987e3`, is the code of the paper "Right Precision, Right Place". It is a reference column in section 5: same residuals, and the base is 1.01 to 1.15 times as fast where both factorize.

## 2. The six configurations

| Name | Code | Tier below FP16 | Decisions |
|---|---|---|---|
| Offline-base | this tree, without the two options and without the operand cache | FP8, unscaled (the FP8 of the paper) | before the factorization |
| Online-base | the same | FP8, unscaled | per GEMM at run time |
| Offline-Tuned | this tree | FP8, unscaled | before the factorization |
| Online-Tuned | this tree | FP8, unscaled | per GEMM at run time |
| Offline-Tuned-MX | this tree | MXFP8 | before the factorization |
| Online-Tuned-MX | this tree | MXFP8 | per GEMM at run time |

- All six run from one tree. The base is the tree without `--mx_format` and `--gemm_sp`, run with `--operand_cache 0`. Its numbers were measured on `main` at `6b181e8`, before the two options were added; with the default tier the two give the same residual to all digits in 8 of 8 cases.
- Base is the precision tiers of the paper (FP64, FP32, FP16, unscaled FP8) with the casts of `main` and without its operand cache (`--operand_cache 0`).
- Tuned is the base plus the operand cache and the FP32 GEMMs emulated on tensor cores.
- Tuned-MX is Tuned with MXFP8 in place of the unscaled FP8.
- Reference, not a seventh configuration: the base flags on commit `6e987e3`, the code before pull request 14 (section 5).
- Left out: FP8 scaled per tile (the default tier of the code), and NVFP4.

## 3. How to run them

### 3.1 Code and build

One tree for all six configurations, built on a GB200 node from its root:

```
CUDA_HOME=/usr/local/cuda-13.1 BUILD_DIR=build bash scripts/install_gb200.sh
```

- The script updates the submodules, builds a sequential OpenBLAS into `$HOME/hicma-deps` the first time, and compiles for `-DCMAKE_CUDA_ARCHITECTURES=100a`.
- The matrix of this note (problem 8, 2D Matern) needs GSL, which the script does not add. In its `cmake` line replace `-DCMAKE_PREFIX_PATH=$OB` by `-DCMAKE_PREFIX_PATH="$OB;<gsl>" -DGSL_ROOT_DIR=<gsl> -DGSL_CBLAS_LIBRARY=$OB/lib/libopenblas.so`. Every build of this note was made with that change.
- `--mx_format` needs compute capability 10.0 and CUDA 12.9 or newer; `--gemm_sp bf16x9` needs cuBLAS 13. Both are CUDA only.

Before a run:

```
export LD_LIBRARY_PATH=$HOME/hicma-deps/openblas/lib:/usr/local/cuda-13.1/lib64:$LD_LIBRARY_PATH
```

Only for the reference column, the code before pull request 14: `git clone https://github.com/ecrc/hicma-x.git hicma-x-paper`, then `git checkout 6e987e3` and the same build. That commit has no `scripts/install_gb200.sh` (copy it there, it builds both) and no `--check_tol`.

### 3.2 One node: 1, 2 or 4 GPUs

From the build directory, without `mpirun`:

```
./tests/testing_potrf_tlr --N <N> --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc <accuracy> \
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --gpus <n> \
    <flags of the configuration>
```

| Name | Flags of the configuration |
|---|---|
| Offline-base | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8_scaling 0 --operand_cache 0` |
| Online-base | `--adaptive_decision_runtime 1 --fp8_scaling 0 --operand_cache 0` |
| Offline-Tuned | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8_scaling 0 --gemm_sp bf16x9` |
| Online-Tuned | `--adaptive_decision_runtime 1 --fp8_scaling 0 --gemm_sp bf16x9` |
| Offline-Tuned-MX | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8 --gemm_sp bf16x9` |
| Online-Tuned-MX | `--adaptive_decision_runtime 1 --mx_format mxfp8 --gemm_sp bf16x9` |

- The matrix is the 2D Matern covariance with medium correlation (sigma 1, beta 0.1, nu 0.5). Every number of this note is for that matrix, with tile size 2048.
- Throughput: `--N 143360` on one GPU; 204,800 / 286,720 on 2 / 4 GPUs keeps the same share per GPU. No `--check` at these sizes: it is O(N^3) on the CPU.
- Accuracy: `--N 40960 --check --check_tol 1` (section 1).
- When several one-GPU runs share a node, give each its GPU and its cores: `CUDA_VISIBLE_DEVICES=<g> taskset -c <36 cores> ./tests/testing_potrf_tlr ... --cores 36`. The one-GPU numbers of this note were measured that way, four runs at once.
- Inside a Slurm job the run may have to be detached from the job step first, or it can die with it: `for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done`.

### 3.3 Two nodes: 8 GPUs

One MPI rank per node, four GPUs each, in a Slurm allocation of two nodes:

```
export PARSEC_MCA_runtime_comm_use_device_types=^gpu   # for an MPI without CUDA support: PaRSEC sends from host memory
mpirun -np 2 --map-by ppr:1:node --bind-to none -x PARSEC_MCA_runtime_comm_use_device_types -x LD_LIBRARY_PATH -x PATH \
    --mca pml ucx -x UCX_NET_DEVICES=mlx5_2:1 \
    ./tests/testing_potrf_tlr --N 405504 <rest of the common part> --gpus 4 <flags of the configuration>
```

This was run with Tuned-MX only (section 6). The UCX device is that of the cluster of these runs.

### 3.4 From the application

The flags are read by `hicma_parsec_init(argc, argv, ...)`: pass them in `argv`. `--mx_format` and `--gemm_sp` are kept as strings (`mx_format_name`, `gemm_sp_arg` of `hicma_parsec_params_t`) and are converted and checked inside that call, so pass them in `argv` rather than setting fields afterwards. The other flags are plain fields: `adaptive_decision_runtime`, `kind_of_cholesky`, `fp8_scaling`, `fixedacc`.

### 3.5 What the flags do

| Flag | Meaning | Value | Why |
|---|---|---|---|
| `--adaptive_decision_runtime` | 0: OFFLINE (with `--kind_of_cholesky 8`), 1: ONLINE (needs `N % NB == 0`) | both are kept | OFFLINE is the more accurate, ONLINE the faster |
| `--NB` | tile size | 2048 | before pull request 14, 1024 was 21 to 78 % slower, 4096 was 4 to 16 % slower and less accurate at 1e-6 and tighter; not measured again |
| `--fp8_scaling 0` | the FP8 tier without a scale per tile, as in the paper | base and Tuned | it is the tier of the baseline; it loses positive definiteness at loose accuracy (tables below) |
| `--mx_format mxfp8` | the tier below FP16 in MXFP8 (blocks of 32 entries, a power-of-two scale per block) | Tuned-MX | factorizes at every accuracy |
| `--gemm_sp bf16x9` | the FP32 GEMMs emulated on tensor cores, three BF16 values per operand | Tuned and Tuned-MX | section 7 |
| `--operand_cache 0` | switches off the cache of converted GEMM operands, which is kept per GPU and on by default | base only; Tuned and Tuned-MX keep the default | the base stays without it. Same residual with and without, to all digits in 6 of the 6 cases that factorize at N = 40,960; the cache alone is worth 0.1 to 3.8 % where the base factorizes |

## 4. Accuracy: relative error ||A - L L^T|| / ||A|| at N = 40,960

Lower is better. Measured on GB200, one GPU; the residual does not depend on the number of GPUs.

| Requested | Offline-base | Online-base | Offline-Tuned | Online-Tuned | Offline-Tuned-MX | Online-Tuned-MX |
|---|---|---|---|---|---|---|
| 1e-2 | fails | fails | fails | fails | 6.34e-05 | 1.84e-04 |
| 1e-4 | 1.88e-05 | 6.16e-04 | 1.88e-05 | 6.16e-04 | 5.19e-07 | 3.17e-06 |
| 1e-6 | 4.84e-07 | 4.14e-06 | 1.40e-07 | 4.05e-06 | 1.40e-07 | 1.46e-07 |
| 1e-8 | 2.29e-08 | 7.49e-08 | 7.59e-09 | 1.28e-08 | 7.59e-09 | 1.28e-08 |

- "fails": the factorization loses positive definiteness. With the unscaled FP8, base and Tuned fail at 1e-2 in both modes, and their ONLINE error at 1e-4 and at 1e-6 is above the request.
- The code of the paper (`6e987e3`) gives the error of the base to all digits in 8 of 8 cases: pull request 14 changed the speed, not the result.
- Tuned-MX factorizes at every accuracy and is never less accurate than the two others. Against Tuned its error is lower by a factor of 36 (1e-4 OFFLINE), 194 (1e-4 ONLINE), 28 (1e-6 ONLINE); in the other cases the two agree, because almost no GEMM runs below FP16 there.
- Tuned against the base: the same error where the FP8 GEMMs carry it; where they do not, the emulated FP32 GEMM lowers it by a factor of 3.4 (1e-6 OFFLINE), 3.0 (1e-8 OFFLINE), 5.8 (1e-8 ONLINE).

## 5. Throughput: Tflop/s at N = 143,360 on one GPU

One batch on one node, four runs at once, one run each. GPU clock set to 1965 MHz; 39 of 377 samples under load were below it (1,042 to 1,905 MHz, median 1,320), with a power peak of 1.18 kW of the 1.2 kW limit. The base columns are from a second batch on the same node on 3 December, with `--operand_cache 0`: median of four runs. In that batch the base flags with the cache give the values of the first batch within 0.4 %. Higher is better.

| Requested | Offline-base | Online-base | Offline-Tuned | Online-Tuned | Offline-Tuned-MX | Online-Tuned-MX |
|---|---|---|---|---|---|---|
| 1e-2 | fails | fails | fails | fails | 418.2 | 340.8 |
| 1e-4 | 99.4 | fails | 182.7 | fails | 179.9 | 330.6 |
| 1e-6 | 60.3 | 124.3 | 113.3 | 227.9 | 108.7 | 219.9 |
| 1e-8 | 44.0 | 67.1 | 53.4 | 112.1 | 53.4 | 110.7 |

With the code of the paper as a reference (OFFLINE / ONLINE):

| Requested | base flags on `6e987e3`, the code of the paper | base | Tuned | Tuned-MX |
|---|---|---|---|---|
| 1e-2 | fails / fails | fails / fails | fails / fails | 418.2 / 340.8 |
| 1e-4 | 93.4 / fails | 99.4 / fails | 182.7 / fails | 179.9 / 330.6 |
| 1e-6 | 59.8 / 108.1 | 60.3 / 124.3 | 113.3 / 227.9 | 108.7 / 219.9 |
| 1e-8 | 43.2 / 64.6 | 44.0 / 67.1 | 53.4 / 112.1 | 53.4 / 110.7 |

- "fails": not positive definite at this size. Base, Tuned and the code of the paper fail in the same cases: 1e-2 OFFLINE, 1e-2 ONLINE, 1e-4 ONLINE.
- Tuned over base: 1.21 to 1.88 times. Nearly all of it is `--gemm_sp bf16x9`: the operand cache alone is worth 0.1 to 3.8 % in these cases (base flags with and without it, same batch).
- Base over the code of the paper where both factorize: 1.01 to 1.15 times. This is the casts of pull request 14; the base runs without its operand cache. It is small here because the cases where casts dominate, 1e-2 and 1e-4 ONLINE, fail with the unscaled FP8 on either code.
- Tuned over the code of the paper: 1.24 to 2.11 times.
- Tuned-MX over Tuned where both factorize: 0.96 to 1.00 times. Single runs differ by several percent (about one run in eight was up to 13 % slow in repeats), so read the two as level; Tuned-MX is the one that also runs at 1e-2 and at 1e-4 ONLINE.
- With the emulated FP32 GEMMs a GPU draws close to its 1.2 kW limit and can lower its clock by itself for seconds at a time; the numbers include that.

## 6. More GPUs

Tuned-MX at 1e-4, Tflop/s, OFFLINE / ONLINE (no residual check at these sizes):

| GPUs | N | Tuned-MX | the same without `--gemm_sp bf16x9` |
|---|---|---|---|
| 4, one node | 286,720 | 753 / 737 | 425 / 730 |
| 8, two nodes | 405,504 | 1,517 / 1,298 | 879 / 1,319 |

- Two nodes run with one MPI rank each; launch line in section 3.3.
- With two ranks the residual at N = 40,960 is the one of a single rank (5.19e-07 / 3.17e-06 at 1e-4).
- Tuned (unscaled FP8) was not run on 4 and 8 GPUs with this tree, and the other accuracies were not run there either.

## 7. The FP32 emulation

`--gemm_sp bf16x9` is for accuracy and for speed. `cublasSgemm` does not use tensor cores, and on a GB200 it adds the 2,048 products of an entry in one pass: every addition rounds the running sum to 24 bits, so the error grows with the tile size. The emulation converts each operand into three BF16 values of 8 significant bits each, multiplies the nine combinations as BF16 GEMMs on tensor cores and combines the nine results. Measured at 2048 x 2048: 108 us against 294 us, and an error against the exact product of 1.57e-07 against 5.99e-07.

Only the GEMMs are emulated: cuBLAS has a per-call type for GEMM and none for TRSM. With the FP32 TRSM emulated as well, through the math mode of a cuBLAS handle of its own, the error at 1e-6 and 1e-8 is lower still at the same throughput. Relative error at N = 40,960 without a tier below FP16, OFFLINE / ONLINE:

| Requested | FP32 GEMMs not emulated | `--gemm_sp bf16x9` | and the FP32 TRSM emulated |
|---|---|---|---|
| 1e-6 | 4.84e-07 / 4.86e-07 | 1.40e-07 / 1.45e-07 | 8.67e-08 / 9.49e-08 |
| 1e-8 | 2.29e-08 / 7.49e-08 | 7.59e-09 / 1.28e-08 | 4.86e-09 / 1.02e-08 |

The third column needs an option that is not in this tree (`--trsm_sp bf16x9`, proposed as a separate pull request).

The FP64 emulation of cuBLAS (Ozaki scheme) is not used: at a tile size of 2048 it gave no clear gain.

## 8. Checks of a configuration

At start-up the code refuses what cannot run, with a message: `--mx_format` without compute capability 10.0, CUDA 12.9, the FP8 tier (kinds 8, 9, 10 without `--fp8 0`), tile rows that are a multiple of 4, or the block-scaled GEMMs in cuBLASLt; `--gemm_sp bf16x9` without cuBLAS 13; ONLINE with `N % NB != 0`.

To confirm what a run did, read in its output:

- the line `... gemm_hp=... gemm_sp=...`;
- the line `fp8= ... fp8_enabled= ... fp8_scaling= ... operand_cache= ...`;
- the line `mx_format= ... mx_native= ...`;
- in the `R-LO` line, the two columns before `GITHASH`: the `--gemm_sp` name and the `--mx_format` name;
- after the factorization, `Number_of_GEMMs` per precision and `DENSE_FP8 GEMMs: format= ...`;
- with `--check`, the line `Check passed` or `Check FAILED` with `||LL^T-A||_F/||A||_F`.

A factorization that lost positive definiteness reports `info` different from 0 and ends with exit code 1.

## 9. Where to test

- GB200 nodes with 4 GPUs and 144 cores each. Reported throughput comes from nodes whose GPU clock is set to 1965 MHz and logged.
- 1, 2 and 4 GPUs: one node, `--gpus <n>`. 8 GPUs: two nodes, section 3.3.
- Accuracy runs (`--check`, N up to 65,536) can use any free GB200 node.

## 10. Tests to run after the integration

For the six configurations: accuracy at N = 40,960 and throughput at N = 143,360 on one GPU for 1e-2, 1e-4, 1e-6, 1e-8, then tighter requests (1e-9 and below) until the error stops following the request; then 2, 4 and 8 GPUs with the matrix grown so that each GPU holds the same share (N = 204,800 / 286,720 / 405,504).
