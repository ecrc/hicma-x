# Changelog

## Unreleased

### PaRSEC past ICLDisco/parsec#892

- PaRSEC is ICLDisco master 1dac47eea (after 5.0.2612) with the
  `hicma_parsec` patches, and DPLASMA is ICLDisco master afccd9d6 with the
  fork's own commits (its stage-in fix is upstream now, ICLDisco/dplasma#170).
- PaRSEC now completes GPU tasks on worker threads by default
  (`device_shift_completion`). HiCMA-X turns that off, unless
  `PARSEC_MCA_device_shift_completion` is set: with it, two ranks that send from
  GPU memory while the GPU evicts tiles gave wrong factors in about a third of
  the runs of one test (kind 5, every tile dense, N = 24576). Kind 1 and
  DPLASMA's `dpotrf` gave exact factors in the same setting. The cause is not
  known; ICLDisco/parsec#937 reports wrong results with this completion in
  another test.
- PaRSEC no longer pins the memory of a matrix when a taskpool starts, and a
  taskpool does not use a GPU at all if one of its matrices is in memory not
  registered with it (ICLDisco/parsec#950). HiCMA-X pins its pageable
  matrices itself (`hicma_parsec_register_host_memory`), and tells PaRSEC not
  to ask for those it pinned already or that no GPU task moves.
- Data copies are released with `PARSEC_DATA_COPY_RELEASE`. The GPU eviction
  of HiCMA-X follows PaRSEC's: it holds a reference on a data across the
  detach of its copy and drops it only after letting go of the lock of the
  data, which `parsec_data_destruct` now waits for; it keeps listed a copy
  claimed by a non-reader, one being filled, and one that gained a reference
  before its data was locked; it claims a copy that lost its data before
  freeing it, as the thread that destroyed the data may have handed it over;
  and it releases a data without a collection when only its protected host
  mirror is left.
- PaRSEC replaced `mpi_gpu_aware` with `runtime_comm_use_device_types`, one
  choice for sending and receiving; HiCMA-X's default of sending from GPU
  memory and receiving in host memory no longer exists. Multi-rank GPU runs
  now send from and receive into GPU memory when every tile is dense, and
  keep every transfer in host memory otherwise: low-rank tiles run on the
  CPU, and with receives in GPU memory two ranks with `--band_dense 2`
  stopped at k = 0. New CTest and `test_CI.sh` case `gpu_tlr_dp_band2_np2`.
  A `PARSEC_MCA_mpi_gpu_aware` other than 0, which PaRSEC now ignores, does
  not switch this rule off (case `gpu_tlr_dp_band2_np2_legacy`).

### Received tiles in buffers of the size sent (`--shape_auto`)

- The tiles that GEMM, SYRK and TRMM tasks receive from other processes and
  only read use PaRSEC's `[shape = AUTO]`: the buffer has the size of the
  message, instead of maxrank for a low-rank tile, or FP64 for every tile of
  kind 10. Tiles that a task updates keep their full-size buffers, as PaRSEC
  allows AUTO on read-only flows only. Results do not change.
- `--shape_auto 0` gives the previous buffers, for comparisons. The initial
  parameter print has a `shape_auto=` field. New CTest and `test_CI.sh` cases
  `potrf_tlr_shape_off_np2`, `potrf_runtime_shape_off_np2`,
  `gpu_runtime_shape_off_np2` and `potrf_mesh_rank0_np2` (tiles of rank 0).

### JDF dependencies declared with `[shape = ...]`

- PaRSEC deprecated the dependency keywords `type`, `type_remote`,
  `layout_remote` and `count_remote`. The 491 dependency lines of 26 JDFs that
  still used them now use `[shape = %{ ... %}]`, through four macros of
  `hicma_parsec_internal.h` that say what each keyword said:
  `HICMA_RECV_FIXED_SHAPE`, `HICMA_SEND_SHAPE`, `HICMA_SEND_COUNT_SHAPE` and
  `HICMA_TASK_SHAPE`. The build no longer warns about them (58 warnings
  before). Buffers, message types and the number of messages are the same, and
  results do not change. The numbers PaRSEC gives to the outputs and arena
  datatypes of a task class changed; they are internal to one build.
- The unused `layout_remote` and `count_remote` of the write of a TRSM tile to
  the matrix in `potrf_L_sparse_tlr_dp_general.jdf` are removed.

### Tiles of rank 0 on several processes

- A low-rank tile of rank 0 was sent as an empty message, which PaRSEC does
  not carry. No kind sends one any more: such a tile travels as one element
  of its buffer (one byte, or one double in kind 2 and the sparse kinds), and
  its buffer is never empty (`HICMA_SEND_COUNT_SHAPE`).
- Kinds 5, 8, 9 and 10 forward each TRSM tile to the GEMMs of other processes
  in a message of its own (`potrf_dtrsm_send`). PaRSEC does not unpack an
  empty payload at the end of a message: the receiver asked for data the
  sender had not kept, and the run ended with `MPI_ERR_TRUNCATE`, a
  segmentation fault or a hang (kind 5, two and four processes). New CTest
  and `test_CI.sh` case `potrf_mesh_rank0_k5_np2`.
- Elsewhere the rank follows the tile in the same message, which a Release
  build of PaRSEC delivered. A Debug build of the current PaRSEC stopped on
  an assertion instead: kinds 1 and 2 on two and four processes
  (`potrf_mesh_rank0_np2`), kinds 5, 8 and 10 on four.

### `testing_KRR`: no abort in the GPU warm-up

- The genotype generator replaces the copy of each tile with one it creates,
  and PaRSEC recorded the write on the replaced copy, so the tile had no valid
  copy. The GPU warm-up, the first GPU task to read the tiles, aborted
  ("no source for v0"). The generator now marks its copy as the valid one
  (`parsec_data_mark_modified`).
- A genomics build makes every diagonal tile FP32, which kind 5, the default,
  cannot factorize (see below): run `testing_KRR` with `--kind_of_cholesky 9`.
  With kind 9 the test completes on a V100. On an H100 its factorization
  reports a breakdown at the second diagonal tile; the cause is not known.

### Hang of multi-rank runs over Open MPI's `uct` BTL

- On InfiniBand nodes where Open MPI 5 does not use UCX (for example because
  `UCX_NET_DEVICES` names a device the node does not have), it falls back to
  its `uct` BTL, which can hang when several threads send at once, as PaRSEC's
  worker threads do. Two-rank runs then stopped for good in about one of four
  starts, both ranks in `MPI_Send`. An MPI program without PaRSEC hangs the
  same way with Open MPI 5.0.5. HiCMA-X now sets `OMPI_MCA_btl=^uct` when it
  initializes MPI; `OMPI_MCA_btl` or `mpirun --mca btl` still win.

### Kinds 5, 8 and 10 refuse `--band_dense_dp 0`

- With `--band_dense_dp 0` every diagonal tile is FP32. Kinds 5, 8 and 10
  factorized it in FP32, then converted the factor from FP64 to FP32 for the
  TRSMs of its column (`potrf_dpotrf_send`), so the TRSMs read garbage and the
  factorization broke down at the second diagonal tile (`info` = NB + 1), on
  CPUs and GPUs. These kinds now stop at start-up with an error that points
  to kind 9, the kind with FP32 diagonal tiles. Runs with
  `--band_dense_dp` ≥ 1 are unchanged. CTest cases
  `potrf_fp32_diag_refused_kind{5,8,10}`.

### Run-time precision decisions (kind 10) with `--adaptive_memory 1`

- The tiles stored in FP32 have FP32-sized pinned host buffers. A GPU GEMM
  that needed one of them in FP64 allocated an FP64-sized one at once,
  milliseconds each on the thread that drives the GPU, although most of these
  tiles are FP32 again before they are copied back. The FP64-sized buffer is
  now allocated only when PaRSEC copies the tile back in FP64; otherwise the
  tile takes its FP32-sized buffer back. The Cholesky is then as fast as with
  `--adaptive_memory 0`, the default. CTest case `gpu_runtime_admem_realloc`.
- `--check` no longer changes the host buffers of `--adaptive_memory 1`: it
  kept every tile FP64-sized, so it did not test the above.

### Pinned host tiles on NVIDIA GPUs

- Dense tiles that are allocated one by one (all tiles with
  `--adaptive_memory 1`, the band tiles of low-rank runs on GPUs) came from
  `cudaMallocHost`, which takes milliseconds per tile and blocks kernel
  launches meanwhile. Tiles of 2 MiB or more are now ordinary memory pinned
  with `cudaHostRegister`, which is cheaper and lets the launches go on. HIP
  runs still use `hipHostMalloc`, which is already cheap, now through the same
  function.

### Energy of the factorization

- With `--energy`, every Cholesky prints the energy it used: GPUs (NVML,
  opened at run time) and CPU packages and DRAM (RAPL through the perf
  `power` PMU), read at its start and end by one process per node and summed
  over the nodes, in a `[****] ENERGY(J)` line next to its time.
- The `R-LO` line has three more columns before the `--gemm_sp` name: the
  GPU, CPU package and DRAM energy in joules, -1 when not measured.
- The CPU package and DRAM values are given only when every node read them;
  the total needs the CPU packages and, in a GPU run, the GPUs.
- The reading is off by default (no counter opened, no communication
  added); `--energy` turns it on, `HICMA_ENERGY=1` in the environment sets
  the same default, and `--energy 0` overrides it. See TESTS.md, "Energy of
  the factorization".
- New CTest and `test_CI.sh` cases `energy_rlo_np2` (`--energy 1`),
  `energy_off_np2` (default) and `energy_env_on_np2` (`HICMA_ENERGY=1`)
  check the layout of the energy columns, that they are -1 by default, and
  that `HICMA_ENERGY=1` turns the reading on.

### Run-time precision decisions (kind 10): norm records from the host copy

- The GPU GEMMs of kind 10 take the `{norm, precision}` records of their
  operands from the host copy that TRSM pushes out, instead of a
  device-to-host copy and a stream synchronization per GEMM, which left the
  GPU without work (about 23,000 copies and 11,000 synchronizations at
  N = 40960 on an H100). The host copy is pinned as a reader for the read and
  used only when it is valid and has the version the task reads; otherwise
  the GEMM reads the GPU as before. Results are unchanged; kind 10 ran 10 to
  20 % faster in most cases on an H100.
- `HICMA_NORM_META=host|device|verify` chooses the path (`device`: the 0.2.0
  behaviour) and, when set, prints the counts of the reads at exit.
- Fix: the stage-in sizing of an operand from another rank
  (`hicma_trim_remote_operand`) read the operand's norm record through its
  pointer on the host. With receives in GPU memory
  (`PARSEC_MCA_mpi_gpu_aware` 1 or 3) and records kept out of PaRSEC's
  activation messages (`PARSEC_MCA_runtime_comm_short_limit=0`), the record
  is in GPU memory and the read crashed (segmentation fault in
  `evaluate_gpu_syrk`). It now reads the record like the GEMMs do and keeps
  the FP64 size when the record is not on the host.
  The CTest and `test_CI.sh` case `gpu_runtime_np2_gpurecv` runs these
  settings on two ranks.
- `PARSEC_MCA_mpi_gpu_aware` set to a non-zero value when the MPI library
  says it does not read GPU memory: HiCMA-X warns and uses 0 instead of
  letting MPI abort at the first transfer from GPU memory.
- New CTest and `test_CI.sh` cases `gpu_runtime_2gpu` (one rank, two GPUs)
  and `gpu_runtime_np2` (two ranks), in verify mode.

### Run-time precision decisions (kind 10): FP16 operands scaled on CUDA

- The FP16 GEMMs of the run-time decision scale their operands on CUDA as
  they already did on HIP: each operand is multiplied by the power of two
  that maps its Frobenius norm into (2^13, 2^14] before the conversion to
  FP16, and the GEMM's alpha divides the two factors out (exact). The
  decision gives FP16 to GEMMs whose operands are small, and many of their
  entries were FP16 subnormals. NVIDIA tensor cores keep subnormals, but with
  fewer significant bits, so for an operand with a Frobenius norm below
  NB/16384 the conversion error could exceed what the rule charges. At
  N = 40960, NB = 1024, `--fixedacc 1e-8` on an H100,
  `||LL^T-A||_F/||A||_F` went from 4.6e-8 to 8.1e-9 for D2
  (`--kind_of_problem 2`) and from 9.4e-8 to 2.6e-9 for D8. Results of
  kind 10 on CUDA change; a few GEMMs take another precision (D2: 12 of
  1689 FP16 GEMMs became FP8). No change in factorization time was
  measured on the H100. There is no option to turn it off.

### Block-scaled formats and FP32 emulation on Blackwell (`--mx_format`, `--gemm_sp bf16x9`)

- `--mx_format mxfp8|nvfp4` (kinds 8, 9 and 10; CUDA, compute capability
  10.0): the GEMMs of the tier below FP16 run in a block-scaled format
  through cuBLASLt instead of FP8 E4M3 scaled per tile. `mxfp8` is FP8 E4M3
  in blocks of 32 with a power-of-two scale per block, `nvfp4` FP4 E2M1 in
  blocks of 16 with an FP8 scale per block and a scale per tile. The codes
  and scales of an operand are a slot type of the GPU operand cache; a tile
  the cache has no slot for is encoded for its GEMM alone, next to a cached
  one. Refused at start-up without the FP8 tier, on other GPUs, on HIP, for
  tile rows that are no multiple of 4, and when cuBLASLt has no block-scaled
  GEMM for the tiles (one GEMM per tile shape runs on every stream before
  the factorization).
- `--gemm_sp bf16x9` (CUDA, cuBLAS 13): the GEMMs of the FP32 tiles emulated
  on the tensor cores, three BF16 values per operand, FP32 operands and
  result (`CUBLAS_COMPUTE_32F_EMULATED_16BFX9`, per GEMM call). Refused at
  start-up on HIP and in a CUDA build without cuBLAS 13. The FP32 TRSM and
  SYRK are not emulated.
- The `R-LO` line has two more columns before `GITHASH`: the `--gemm_sp`
  name and the `--mx_format` name.
- New CTest cases `gpu_mx_quant` and `gpu_mx_native` (the encoders on any
  CUDA GPU; the block-scaled GEMMs, also on operands kept encoded as in the
  operand cache, on compute capability 10.0). `scripts/install_gb200.sh`
  builds on a GB200 node; measurements in `TESTS.md` and
  `docs/gb200-configurations.md`.

### Upgrading from 0.2.0

- `hicma_parsec_params_t` changed, so applications must be recompiled
  against the new headers. The flag `gemm_sp_tf32` is replaced by the enum
  `gemm_sp` (`hicma_gemm_sp_t`: `HICMA_GEMM_SP_FP32`, `HICMA_GEMM_SP_TF32`,
  `HICMA_GEMM_SP_BF16X9`): `params->gemm_sp_tf32` becomes
  `params->gemm_sp == HICMA_GEMM_SP_TF32`, and setting it,
  `params->gemm_sp = HICMA_GEMM_SP_TF32`. New fields in the middle of the
  struct: `mx_format_name`, `mx_format`, `lp_eps`, `mx_native`, `fp8_send`.
- The installed headers include the new `hicma_parsec_mx.h`.
- `--mx_format` with a kind other than 8, 9 and 10, or with `--fp8 0`, is an
  error.

## 0.2.0 (2026-11-26)

Release engineering of the 0.1.0 code base plus the features merged on `main`
since November 2025. `docs/code-review.md` records the review this release is
based on, `docs/release-improvement-plan.md` the task list and its status,
`docs/hicma-x-0.2.0-report.pdf` the validation and performance results ("the report" below).

### Features (merged before this release cycle)

- Runtime precision decision for the dense mixed-precision Cholesky
  (`--adaptive_decision_runtime 1`, kind 10): every GEMM picks its compute
  precision from the norms of its operands while the factorization runs.
- FP8 (E4M3) GEMMs in every CUDA build, with per-tile power-of-two scaling
  (`--fp8`, `--fp8_scaling`); used by kinds 8, 9 and 10 on GPUs with compute
  capability 8.9 or higher.
- Mixed-precision TRMM (`testing_trmm_mp`), with stochastic rounding
  (`--enable_stochastic_rounding`) and FP32 accumulation (`--accumulation_fp32`).
- DPLASMA and PaRSEC moved to the ICLDisco master branches (PaRSEC `2c16c652e`,
  which includes ICLDisco/parsec#814, plus the fork's commits).

### Data-type conversions: OmniCast

- Every element conversion now goes through OmniCast (new submodule
  `omnicast/`, https://github.com/QingleiCao/OmniCast, branch `main`): one C API
  for FP64, FP32, FP16, BF16, FP8 (E4M3, E5M2) and integers on the CPU (SIMD
  chosen at run time: AVX-512, AVX2+F16C, NEON) and on CUDA and HIP GPUs.
  HiCMA-X's own conversion kernels and loops are removed: the GPU converters
  of `hicma_parsec.cu`/`hicma_parsec_hip.cu` (`double2half_GPU`,
  `float2fp8_padded_GPU`, `hicma_fp8_scaled_convert_GPU`, `memcpy_*_GPU`, ...),
  the stochastic-rounding sources, the `convert_*_unary/binary_CPU` loops and
  the `LAPACKE_dlag2s`/`slag2d` tile conversions. Call sites use `omnicast_*`
  through `HICMA_OMNICAST()`/`HICMA_OMNICAST_SR()` (`hicma_parsec_datatype_convert.h`);
  `hicma_parsec_fp8_operand_GPU` builds the scaled, transposed FP8 operand of
  the cuBLASLt matmul.
- Same results: the accuracy of every CTest case is identical to all printed
  digits on an A100, a V100 and an H100 (including the FP8 cases).
  Stochastic rounding keeps its random numbers and probabilities bit for bit.
  FP64 -> FP8 (and FP16 on HIP) is now rounded once, directly, where HiCMA-X
  went through FP32 (double rounding, which can differ in rare ties).
- Faster: converting a tile in place is one kernel instead of a conversion into
  a scratch tile plus a copy back (1.6-3.3x); the transposed FP8 operands are
  3-6x faster (coalesced stores); FP32 -> FP16 and the other 2- and 4-byte
  sources up to 2x; GPU stochastic rounding 1.2-1.45x; CPU stochastic rounding
  3-9x; CPU FP64 <-> FP32 tiles 1.1-8x faster than MKL's `dlag2s`/`slag2d`.
  Conversion kernels take 26 % less GPU time in a mixed-precision Cholesky
  (the factorization is 0-1.6 % faster); CPU factorizations with stochastic
  rounding are 18-19 % faster, the other CPU kinds unchanged. Details in
  the report, chapter 6.
- OmniCast update (2026-11-22): every conversion with every option in place
  and out of place on the host, CUDA and HIP; faster FP8 operands (1.04-1.13x),
  in-place tile conversions (1.04-1.18x) and stochastic rounding from FP32
  sources; a fix for scaled FP32 -> FP16 conversions on AMD GPUs (HiCMA-X
  scales by powers of two and is not affected). OmniCast's report:
  `omnicast/docs/omnicast-2.1-report.pdf`.
- FP16 conversions are available on every CPU (they were Fugaku-only), and
  float -> integer conversions saturate (NaN -> 0) instead of being undefined
  out of range.
- GPU operand cache (`--operand_cache`, default on). A tile sent in a higher
  precision than a GEMM's was converted again by every GEMM reading it, up to
  NT - 1 times. Each GPU now keeps the converted FP8, FP16/BF16 and FP32
  operands of a factorization and reuses them, with bit-identical results.
  The memory comes from PaRSEC's device zone when first needed: up to 2*NT
  tiles per precision, at most 5 % of the zone each. FP8 GEMMs read their
  scales through cuBLASLt pointer attributes instead of two device copies.
  On an H100 (N = 45056): 1.07-1.08x for kinds 8, 9 and 10, 1.02-1.04x for
  the FP32/FP16 kinds; conversions take 4.9 % instead of 19 % of the GPU time
  when most tiles are FP8. The report, chapter 7.
- OmniCast round 3: hardware FP8 converts on sm_89+, 4 loads in flight in the
  amax pass of dynamic scaling, an opt-in fused dynamic-scaling kernel, and,
  for its other users, faster host FP8 encoding (F16C) and streaming stores
  for large in-place widening on the host.
- Subnormals on the CPU (`--flush_subnormals`, default on). The FP32 tiles of
  the covariance problems hold many subnormal numbers, and on Intel CPUs every
  SIMD operation on one takes a microcode assist: MKL's FP32 GEMMs ran at
  0.74x the speed of the FP64 ones, so the mixed-precision kinds were
  1.2-1.4x *slower* than FP64 on CPUs. HiCMA-X now sets flush-to-zero and
  denormals-are-zero on its CPU threads while it runs (the main thread's
  setting is restored at the end). On a Broadwell and a Skylake-SP node
  (N = 16384, NB = 512) the mixed-precision kinds are 1.6-2.6x faster and
  about 2x faster than FP64; FP64 runs are unchanged, and residuals agree
  to 4-5 digits. An AMD Zen 2 CPU has no such penalty and is unchanged.
  `--flush_subnormals 0` keeps IEEE subnormals. OmniCast's host conversions
  now give the same bits whatever the caller's FTZ/DAZ or rounding mode
  (some had changed under FTZ/DAZ; QingleiCao/OmniCast#2). The report,
  chapter 9.
- OmniCast 2.1.1 (QingleiCao/OmniCast#3, #4): a failed OmniCast call on the
  GPU names the CUDA or HIP call and its error, and `HICMA_OMNICAST()` prints it,
  for instance "OmniCast: device runtime error: launch of k_cvt:
  cudaErrorInvalidConfiguration (invalid configuration argument)", where it
  printed only "device runtime error". OmniCast's launch check used to
  report an error left pending by earlier code as its own launch failure,
  and clear it. Such an error is now reported as pending, nothing is
  launched, and the error stays for the code that caused it. "Not ready",
  which HIP records after PaRSEC polls an unfinished event, is not an error
  (2.1.0 stopped 11 Radeon VII tests on it; the report, chapter 12).
- OmniCast 2.2.0 (QingleiCao/OmniCast#6, tag `v2.2.0`): OmniCast's names
  are spelled out (`omnicast_convert`, `omnicast_gpu_convert_2d`,
  `OMNICAST_FP64`, ...; they were `omc_` / `OMC_`), with the old names kept
  as deprecated aliases until OmniCast 3.0.
  HiCMA-X uses the new names only (it builds with `OMNICAST_NO_COMPAT`), and
  its check wrapper is `HICMA_OMNICAST()` (was `HICMA_OMC()`), like
  `HICMA_CUBLAS()`. An install adds `include/omnicast/omnicast_compat.h`. No
  change in results.
- Host operand cache for kind 10 on CPUs (`--operand_cache`, default on).
  With runtime decisions, every CPU GEMM that picks FP32 converted both of
  its FP64 panel tiles again: 9342 conversions of 496 tiles at N = 16384. A
  process without GPUs now keeps one FP32 copy per panel tile, converted
  once and freed after the last GEMM of the process that reads it. The
  copies are bounded, by default to a quarter of the process's panel tiles;
  at the bound the copy whose tile has the fewest readers left is evicted.
  Results are bit-identical. On a Broadwell node: 1.13-1.15x at N = 16384
  (2454 conversions left instead of 9342, 130 MB) and 1.16x at N = 32768. The
  report, chapter 10.
- Kind 10 runtime CPU GEMMs, `ACC_DP`: with MKL, the FP32 GEMM whose
  product is subtracted from an FP64 tile runs in 256-column panels, each
  subtracted right after it is computed (`ACC_DP_PANEL`; CMake passes
  `HICMA_PARSEC_BLAS_MKL` when the BLAS is MKL). Bit-identical; about 1 %
  faster at N = 16384 on a Broadwell node, no measurable change at
  N = 32768. The loop is bound by the memory bandwidth of the core; AVX,
  prefetching and non-temporal stores did not help enough to keep. The report,
  chapter 11.

### Correctness

- The correctness check is binding: `check_dpotrf2` and `check_diff` returned
  0 whatever they measured, so `--check 1` could not fail. They now return their
  verdict, the reference dense Cholesky's `info` is inspected, and every driver
  exits non-zero on a failed check or a failed factorization. The verdict is
  the residual ||LL^T-A||_F/||A||_F; the forward error against the dense
  reference factor, ||L-L0||_F/||L||_F, is printed but does not decide (an
  overwrite of `params->info` had always discarded it, and for mixed-precision
  runs it exceeds the residual 10 to 30 times, so one bound cannot serve both).
- `--check_tol` sets the residual bound of `--check` (default: `--fixedacc`);
  a failed check prints the measured residual and the accepted bound.
- `--adddiag` was applied twice for problem kinds 0, 1, 5, 6 and 7 (by the
  STARS-H kernel and again by the generation task) while the reference matrix
  of the check had it once. The shift is now applied exactly once and the
  reference matrix carries it too. Results of these kinds change when
  `--adddiag` is non-zero (the virus-mesh example now reports a residual of
  3e-6 instead of 9e-2).
- `N % NB != 0` is rejected by the Cholesky drivers: the band generation, the
  check and the low-rank kernels assume square tiles and produced wrong results
  (dense FP64 residual of 3e+3) or aborted in HCORE. The TRMM keeps supporting
  partial tiles.
- Runtime-decision GEMM (kind 10): a tile promoted from FP32 to FP64 keeps a
  correctly sized device buffer whatever `--adaptive_decision`/`--adaptive_memory`
  are, instead of only when one of them is set.
- HCORE's storage maxrank was passed as `2*maxrank` in kinds 2, 6 and 7,
  disabling the rank cap that every buffer is sized for; `compmaxrank` is kept
  at least `maxrank`; the per-stream GPU buffers and the CPU full-tile pools
  hold an `mb x 2*maxrank` operand.
- The dense FP16 GPU GEMM aborts on an unsupported `--tensor_gemm` mask (0x80)
  instead of skipping the update; the Cholesky path rejects 0x80 up front
  (it is a TRMM-only mode).
- CPU low-rank TRSM solves with the size of the diagonal block, not the row
  count of the C tile; CPU TRSM treats FP8-decided tiles like SP/HP ones.
- Memory leak: `parsec_private_memory_fini` destructs pooled items without
  freeing their storage, so every workspace a taskpool's pools handed out was
  lost when the taskpool was destroyed: 167 MB per kind-2 factorization at
  N=2700 with 36 threads, about 100 MB per kind-10 factorization at N=8192,
  again at every call (`--nruns`, applications that factorize repeatedly).
  `hicma_parsec_memory_pool_fini` frees the storage first and replaces the 22
  calls in HiCMA-X; peak memory of eight kind-10 runs went from 1238 MB to
  605 MB. Found with AddressSanitizer's leak checker.
- Kind 3 (DENSE_MP_BAND) on GPUs: every run with a half-precision band died
  with `MPI_ERR_TRUNCATE` (a `[type = HALF]` dependency made PaRSEC reshape the
  FP32 tile into a buffer half its size), and `--datatype_convert 1`, a
  kind-3-only mode, crashed on CPU and GPU (the send-decision step rewrote it
  to 2, which the kind-3 graph does not implement consistently). Both work;
  kinds 3 and 4 with a half band and the sender mode have GPU tests now.
- `--tensor_gemm 0x10` (FP16 accumulation) computed garbage on GPUs in kind 3
  and in the low-rank GEMMs of kinds 1, 2, 5, 8, 9 and 10: cuBLAS reads alpha
  and beta in the compute precision, and the float values read as half are 0,
  so every update vanished (kind 3 residual 5e+1, now 2.3e-5). The dense GEMM
  and the TRMM already converted them.
- The sparse kinds (6, 7) crashed when the dense band covers the matrix (for
  example a single tile row): the data is then stored in the contiguous
  descriptor, which they did not use. They select it as kind 2 does.
- An invalid `--kind_of_cholesky` printed an error and exited 0; it exits 1.
  Negative sizes are refused; a `--P`/`--Q` that does not cover the
  processes is reported before the grid is chosen.
- Refused instead of silently miscomputed: `--enable_stochastic_rounding` with
  kinds 8, 9 and 10; kinds 1 to 4 with GPUs on HIP. Changed with a
  message instead: `--datatype_convert 2` without GPUs runs in mode 0, and a
  half-precision band in CPU-only runs of kind 3 is widened to FP32. Kind 3 with
  `--datatype_convert 2` runs in the receiver mode: it does not implement the
  sender conversion, and with a one-tile FP64 band its GPU TRSM read the FP64
  diagonal factor as FP32.
- HIP builds register DPLASMA's hipBLAS handles (`DPLASMA::HIP::HANDLES`); the
  DPLASMA routines that run on the GPU with `--gpus > 0`, such as the TRMM in
  `--check`, dereferenced a NULL handle.
- Memory safety: write through `NULL+1` in `hicma_parsec_params_init` when
  `argv[0]` has no `/`; 8-byte allocation for a 24-byte struct in
  `readLocsFile`; `info_gpu` allocated with the requested and freed with the
  detected GPU count; `pheno_file` and other parameter fields read or freed
  uninitialized (the parameter struct is now zeroed first); processes that
  see different numbers of GPUs are refused (they took different branches
  around collectives, and PaRSEC keeps the devices it enabled at start-up);
  the Hamming GPU kernel prototypes match their definitions.
- Resource leaks: memory-pool structs of every Cholesky taskpool, GPU device
  index arrays, the cuBLASLt/cuSOLVER setup failures now reported.
- Kind 10 on AMD GPUs: the FP16 matrix instructions of gfx90a (MI200) flush
  FP16 subnormal inputs (|x| < 6.1e-5) to zero, and the run-time decision picks
  FP16 for a GEMM exactly when its operands are small, so those updates were
  lost: residual 1.3e-6 on an MI210 where the A100 gives 1.0e-8, and 2.5e-7
  against 1.9e-13 on the CPU with `--sigma 1e-4` (`gpu_runtime_decision`
  and `gpu_runtime_admem` failed). On HIP the FP16 operands of the run-time
  GEMM are scaled by powers of two from their Frobenius norms and the GEMM's
  alpha divides the scales out (exact): 1.5e-8 and 9.1e-11. CUDA builds are
  unchanged.
- Kind 10 with GPUs, a runtime CPU GEMM on an FP32 tile: widening the tile
  to FP64 left its span (the bytes PaRSEC copies) at the FP32 size, so the
  next GPU task on it got half the tile; restoring the span alone would make
  PaRSEC copy the FP64 tile into a GPU copy the warmup allocated at the FP32
  size, over the neighbouring tile; and with `--adaptive_memory` the
  widening overflowed the FP32-sized host buffer. The CPU GEMM now restores
  the span and moves C to an FP64-sized host buffer when needed, and the GPU
  GEMM, TRSM and SYRK grow a GPU copy smaller than the span before PaRSEC's
  stage-in (`hicma_gpu_stage_in`). PaRSEC's own placement puts no kind-10
  GEMM on the CPU in a process with GPUs (also with
  `device_load_balance_allow_cpu=1` in the runs made); with GEMMs forced onto
  the CPU and `--adaptive_decision 1` the factor was wrong or the run
  crashed, and is now right (residuals as with every GEMM on the GPU). Other
  runs give the same bits as before. The report,
  chapter 11.
- Cholesky with GPUs (kinds 1, 2, 5, 8, 9, 10): a GEMM that a GPU accepts
  now always runs on a GPU. The CPU and recursive chores of `potrf_dgemm`
  get an evaluate, `hicma_potrf_gemm_cpu_evaluate`, installed by
  `hicma_potrf_install_hooks` in a process with GPUs, that declines such a
  GEMM; a GEMM every GPU evaluate declines (outside the dense band) still
  runs on the CPU. Before, the GPU placement rested on the preferred GPU the
  warmup and `potrf_bind_A` give each tile: without it and with
  `device_load_balance_allow_cpu=1`, PaRSEC put every kind-10 GEMM on the
  CPU (3 to 6 times slower in one process on a V100 node). Default runs give
  the same bits. The report, chapter 11.
- The GPU kernels of the Cholesky check the status of their cuBLAS,
  cuBLASLt and cuSOLVER calls (hipBLAS and rocSOLVER on HIP). Most stored it
  unchecked, and the GPU POTRF checked it only in an `assert`, which Release
  builds drop: a failed call left a tile without its update and the run went
  on, to a wrong factor ("not positive definite", residual 7.6e+01 with one
  TRSM failed on purpose) or a later, unrelated error. A failed call now stops
  the run with the file, the line and the status name (`HICMA_CUBLAS()`,
  `HICMA_CUSOLVER()` in `hicma_parsec_internal.h`, as `HICMA_OMNICAST()` for
  OmniCast). The cuBLAS handle setup checked `cublasCreate`'s status again
  after `cublasSetStream` instead of `cublasSetStream`'s own; the cuBLASLt
  descriptor attributes are checked too. Results do not change
  (the report, chapter 12).
- `hicma_parsec_core_memory_allocation` (the LL^T of `--check`, and the tiles
  of the climate emulator and the TRMM performance test) ignored the result
  of `cudaMallocHost`/`hipHostMalloc`: a failure crashed later with no word
  about memory. It now returns NULL and clears the runtime's error, which
  would otherwise stop the next OmniCast call on the GPU. The check
  falls back to pageable memory as before, and every caller stops with the
  size when no memory is left.

### Architecture and maintenance

- The eight tile/LAPACK conversion JDFs (`Lapack_to_Tile{,_Single}`,
  `Tile_to_Lapack{,_single,_sym,_sym_single,_int,_int8}`), which differed
  only in element type, direction and lower-triangle-only, are one JDF with
  one entry point, `hicma_parsec_lapack_tile_convert(parsec, dcA, buffer, P,
  Q, type, lower, into_tiles)`. The named functions remain as one-line
  wrappers; `hicma_parsec_Lapack_to_Tile_sym`, declared in 0.1.0 without a
  definition, now exists. The buffer offset uses the buffer's element size
  (it used the descriptor's), and a P x Q that does not match the
  descriptor's distribution (P and Q swapped, a band distribution) is refused
  on every rank instead of overwriting memory. `tests/testing_lapack_tile.c`
  covers every type, both directions, partial tiles and every grid of the
  run (CTest `lapack_tile_convert`, `lapack_tile_convert_np2`).
- The ten Cholesky wrappers share `src/kernels/potrf_common.{c,h}` (timing
  hooks, chore selection by device type, memory pools, GPU discovery, driver);
  7250 lines of wrapper code became 2500. The JDF bodies are untouched.
- The CPU GEMM into a low-rank tile, 665 lines pasted in the kernels of kinds
  1, 5, 8, 9 and 10, is two functions:
  `hicma_parsec_core_gemm_lrC_lrA_{denseB,lrB}_cpu`. Kind 1's copy did not
  count its datatype conversions; `Number_of_Datatype_Conversions` of kind-1
  runs is now complete (larger than before).
- One rule places the tiles on the GPUs for every Cholesky kind and for the
  warm-up, `hicma_parsec_gpu_of_tile`, replacing four per-kind rules and a
  fifth in the warm-up: the `gpu_rows x gpu_cols` grid for a dense matrix
  (1 to 10 % faster than by row or by column on four V100s), by column when
  only a band is dense, both on the tile's position among the tiles of its
  rank. The rules of kinds 1 to 4 used global tile indices: with two ranks
  of four GPUs, two GPUs of each rank ran 61 % of its GPU tasks and the
  other two 10 % (kind 3; 16 to 20 % each now).
- These three changes take 6,076 lines out of `src/` (888 added, 6,964
  removed); its code lines that sit in duplicated runs of 25 lines or more
  went from 8,013 of 30,775 to 4,177 of 26,879 (`docs/code-review.md`,
  section 13). Timings are unchanged (old against new, interleaved, on CPUs,
  an H100 and four V100s: the report, chapter 4).
- Per-core and per-GPU statistics arrays are allocated once, after device
  discovery.
- Dead code removed: 14 unreferenced JDFs and sources (`copy2double`,
  `isyrkmp_LT`, `gemm_TN_batched`, `gemm_TN_summa`, `gemm_f16_wrapper`,
  `matrix_dsum/ssum`, `cast_double_diag`, `check_read_data`, `sqrt_kernel`,
  `Lapack_to_Tile_sym`, `convert_i2s`, `diagonal_correction_calculation`,
  `climate_emulator_print_double`), two unbuilt test sources,
  `hamming.jl`, ~40 uncalled functions, 14 declared-but-undefined prototypes,
  and the `#if 0` blocks around them.
- Macros and data structures reviewed (`docs/code-review.md`, section 9).
  Unused names removed from the installed headers: 16 datatype identifiers,
  three tile formats, `DATATYPE_USE`, `THRESHOLD_MEMORY_PER_NODE` (its check could not fire), `str`/`xstr`, 29
  HIP aliases, and the fields `HMB`, `start_time_kernel_sqr_sum_vec` and
  `str_problem` of `hicma_parsec_params_t`. `SYNC_TIME_PRINT` is defined once.
  The sparse modes (`NOT_SPARSE`, `SPARSE_NORMAL`, `SPARSE_BALANCE`) and
  `EPS_DP` stay, and the code now compares `params->sparse` with the names
  instead of 0, 1 and 2.
  The local switches of the sources (`CALL_HCORE_DSYRK`, `ACC_DP`,
  `OWN_CONVERTOR`, `USE_OPENMP`, ...) and of the climate emulator are
  settable with `-D`, and each value compiles; two climate debug paths did
  not, fixed. The climate header no longer `#undef`s the genomics switches.
  The 28 unnamed `#if 0`/`#if 1` blocks are unwrapped, deleted (debug
  dumps, code that did not compile, superseded alternatives) or, for the
  genomics SYRK, named `GENOMICS_SYRK_ISYRK`. Matrix compression no longer
  scans every tile for non-zeros to feed a dead `1 || flag` test.
- GEMM reordering (`reorder_gemm.jdf`, `hicma_parsec_reorder_gemm`) is kept for
  future use, still not called. Its launch was an `#if 0` block that did not
  compile; it is now real code on the gathered rank array, so the build
  checks it. Its sort swapped the positions but not the keys it compared, and
  its destructor leaked the work pool; both fixed. `reorder_gemm.jdf` lists
  what wiring it into the Cholesky needs.
- Public headers include the PaRSEC and DPLASMA headers that those projects
  install; DPLASMA's test timing macros are replaced by `hicma_parsec_timing.h`.

### Build, install, tests

- `hicma_parsec_matrix_sum(parsec, A, Ar, decisions, lower)`: the sum of a
  tiled matrix whose tiles are stored in different precisions (FP64/FP32 per
  decision, low-rank U and V with their ranks), identical on every process and
  for every process grid; replaces `matrix_dsum` and `matrix_ssum`, which
  read every tile in one precision (FP64 or FP32) whatever its storage and
  added the per-tile sums in scheduling order. Test
  `testing_matrix_sum` (CTest `matrix_sum`, `matrix_sum_np2`), including
  low-rank tiles in a partial last tile row, where V has more rows than U.
- The compile-time switches of `hicma_parsec_internal.h` can be set with
  `-DNAME=value` in `CMAKE_C_FLAGS` (20 had no `#ifndef`); every non-default
  value was compiled on the CPU and CUDA trees; the dead `CHOLESKY_CPU_ONLY`,
  `PERFORMANCE_BAND_BOUND` and `WRITE_A` are gone; the bound-measurement
  switches `TLR_BOUND_WITHOUT_OFFBAND_*` warn at compile time; `_GNU_SOURCE`
  and `_POSIX_C_SOURCE` are no longer redefined. See `docs/code-review.md`,
  section 8.
- Embedding: `hicma_parsec_init` crashed when given `argc = 0, argv = NULL`
  and when the argument strings were read-only (`--opt=value` was cut in
  place); both work now and `argv` is only read. `libhicma_parsec.so` is
  linked with `-Bsymbolic-functions`: it exports generic names
  (`parse_arguments`, and from STARS-H `diff`, `cube`, ...), and an
  application function of the same name replaced the one the library called
  (`hicma_parsec_init` ran the application's `parse_arguments` and crashed).
  Six file-local JDF helpers with generic names are `static`.
- The BLAS/LAPACKE directories are recorded in the run-time path of the
  built and installed binaries and of executables linking the installed
  package; with an MKL module that sets `LIBRARY_PATH` only, every test of a
  fresh build failed to start ("libmkl_gf_lp64.so.2: cannot open shared
  object file") unless `LD_LIBRARY_PATH` was set.
- Integer options accept hex with a `0x` prefix (`--tensor_gemm 0x10`, as the
  masks are documented); they were rejected as invalid values.
- The CMake test presets run the HiCMA cases only (they ran DPLASMA's and
  PaRSEC's suites as well); the install consumer also builds and runs the
  conversion test.
- `find_package(HICMAParsec)` works: the package config is generated with
  `configure_package_config_file`, finds PaRSEC, DPLASMA, MPI and CUDA/HIP,
  and the library carries its own link interface. `cmake --install` is
  exercised by CI through `tests/install_consumer`. On HIP the config also
  finds `hipblas` and `rocsolver`, which DPLASMA's link interface names but
  DPLASMA's own config does not look for. With ROCm's Flang (Frontier),
  `cmake --install` stopped at PaRSEC's Fortran module directory, which PaRSEC
  installs but does not create when the compiler fails CMake's F90 check; the
  configure step creates it.
- One version: `project(VERSION 0.2.0)`, SOVERSION 0; `VERSION.txt` and the
  version updater script are gone.
- `cmake_minimum_required(3.21)`; configure no longer runs
  `git submodule update --remote --force`.
- One BLAS/LAPACKE stack: `hicma_parsec`, `hcore` and `starsh` link the
  `LAPACKE::LAPACKE` target that DPLASMA finds. The previous build loaded a
  second MKL interface and threading layer (`mkl_intel_lp64` +
  `mkl_gnu_thread` next to DPLASMA's `mkl_gf_lp64` + `mkl_sequential`), and
  `libhcore.so` recorded no dependency on LAPACKE at all, which made every
  driver fail to link with `--as-needed` (Ubuntu). Select the stack with
  `LAPACKE_ROOT` or `BLA_VENDOR`.
- The installed library and drivers carry a runtime search path (`$ORIGIN`,
  the prefix's lib dir, the directories of MPI/GSL/hwloc): with RUNPATH
  semantics a library's dependencies are searched with its own path, and the
  installed `libhicma_parsec.so` could not find `libdplasma.so.2` without
  `LD_LIBRARY_PATH`. The BLAS/LAPACKE directories are recorded as well (see
  above).
- `HICMA_PARSEC_GENOMICS` option: the genomics drivers are built only when it
  is on (they need a CUDA build: the genomics kernels have no HIP bodies); the
  default build no longer ships binaries that cannot run. The Cholesky CTest
  cases are not registered in such a build, where `testing_potrf` refuses to run.
- Every HiCMA CTest case requires DPLASMA's BLAS thread-safety test as a
  fixture: a BLAS that cannot take concurrent calls now reports "Not Run"
  instead of wrong residuals. The test gets the BLAS run-time path (on an MKL
  module it could not start). The CPU CI job prints the runner's CPU and
  OpenBLAS variant and sets `OPENBLAS_NUM_THREADS=1`; one run had failed
  inside DPLASMA's reference Cholesky on a single runner, while an otherwise
  identical run passed.
- CTest registers the HiCMA tests (labels `hicma`, `mpi`, `gpu`), all with
  `--check 1`; `scripts/test_CI.sh` runs the same cases and no longer depends
  on a private data path; CI runs them and a CUDA compile job. The script and
  `scripts/validation_matrix.sh` launch the two-rank cases with `-n` (mpirun,
  or srun inside a Slurm allocation; skipped without a launcher), skip the
  GPU cases of kinds 1 to 4 on HIP and use `device_hip_memory_use` there.
- `scripts/` reorganized: generic tools at the top level, site recipes under
  `scripts/machines/`, genomics data tools under `scripts/genomics/`,
  byte-identical and obsolete scripts removed; the stale Dockerfiles removed.
- The machine build scripts are rewritten for the current build: one
  configure of the whole tree, `[build-dir] [extra CMake options]`, modules
  loaded in a login shell. They built and installed STARS-H and HCORE
  separately (unused: the build compiles the submodules), passed PaRSEC's GPU
  flags without `HICMA_PARSEC_HAVE_CUDA` (Leonardo without GSL: HiCMA-X built
  without CUDA), ran CMake from the wrong directory (Fugaku), loaded Python 2
  (Shaheen; DPLASMA needs Python 3) or emptied an existing `build/`
  (`build_hicma_with_lapack.sh`). `build_hicma_with_lapack.sh` builds a pinned
  LAPACK (3.12.1) once and passes the search hints STARS-H and HCORE need;
  `build_release.sh` uses `cmake --build`. `scripts/machines/legacy/` (Summit,
  Saturn, ECRC, ExaGeoStat builds) is removed.
- CUDA builds compile for the documented default architectures, 70 80 90 90a
  (80 90 90a with CUDA 13), unless `CMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`
  is given. The default never applied: `enable_language(CUDA)` cached the
  compiler's default first, so a build with only `-DHICMA_PARSEC_HAVE_CUDA=ON`
  compiled its CUDA code for sm_52 alone, which newer GPUs ran after JIT
  compilation.
- `.gitignore` covers build trees, logs and editor state; LICENSE placeholder
  removed.

### GPU GEMM types (`--gemm_hp`, `--gemm_sp`; `--tensor_gemm`)

- The option was a bitmask of mutually exclusive choices that each GEMM body
  read bit by bit, unchecked. On a GPU: no FP16 variant (`0x3`) or two
  (`0x18`) gave wrong results in kind 3 (residual 43) and aborted kind 5
  mid-run; BF16 gave wrong results in kind 3; with `--adaptive_decision`
  the option was ignored, and with `0x10` in a TLR run the dense and the
  low-rank GEMMs of one tile disagreed on the type of C (NaNs, then a
  crash); `0x80` in the Cholesky exited 0 without factorizing.
- `--gemm_hp` names the GEMM type of the 16-bit tiles (`fp16`,
  `fp16_c16_acc16`, `bf16`, `bf16_c16`, `fp16_c16`) and `--gemm_sp` that of
  the FP32 tiles (`fp32`, `tf32`) (`TODOs` item 12); 0.1.0's `--tensor_gemm`
  remains accepted (one 16-bit type, plus 0x4 for TF32; 0x1 and 0x2 accepted,
  no effect), and the new options override its parts. Inside, the bitmask is
  gone: `params->gemm_hp` is an enum (`hicma_gemm_hp_t`, with
  `hicma_gemm_hp_is_bf16()` and `hicma_gemm_hp_c16()`), `params->gemm_sp_tf32`
  a flag, and the per-tile array `decisions_gemm_gpu`, which only repeated
  them, is removed with the compile-time switch `ENABLE_TF16_A16_B16_C16_OP16`
  (off; it would have given FP16 accumulation to tiles of tiny norm) and its
  threshold `EPS_HP_GPU`. The dense FP16 and BF16 GEMMs are one code path.
  `hicma_parsec_init` refuses malformed values and the types a path does not
  implement; the adaptive decisions use the chosen type and TF32. Results are
  bit-identical to the bitmask's (validation matrices).
- An independent review of the change found more paths that disagreed or
  were unchecked, now handled: BF16 with `--datatype_convert 2` read the
  FP16 tiles it sends as BF16 (residual 84); the TRMM drivers skipped the
  value check, so `fp16_c16` (0x80) was ignored there; the low-rank GEMMs
  now use the type of the dense GEMMs and keep an FP8 C in FP32;
  `fp16_c16_acc16` is refused when a low-rank tile has rank 0 (its skipped
  update would skip C's conversion);
  kind 10 accepts every variant unless the decisions are made at run time.
- GPU runs with a static FP16 band and low-rank tiles (kinds 1 and 5) gave
  wrong results (residuals 10 to 59) or segfaulted, also with 0.1.0's code.
  In the FP16 branch of `hicma_parsec_core_gemm_denseC_lrA_lrB_gpu` the
  low-rank B (U and V of rank Brank) was converted as a dense mb x nb tile,
  reading a LOW_RANK_DP B's FP64 bytes as FP32 and past its buffer; every
  FP16 tile with a low-rank x low-rank update received garbage. It is now
  converted as U and V, like A; residuals 4.3e-5 (FP32 band: 2.1e-5, CPU:
  3.5e-5), and two ranks agree with one.
- On GPUs with FP8 (H100), kind 8 with an FP8 band and low-rank tiles gave
  wrong results (residual 1.5e-2) or crashed: the low-rank GEMMs, CPU and
  GPU, converted a dense operand from FP32 only when it was SP or HP, so an
  FP8 tile (stored and sent as FP32 like them) was read as FP64. Thirteen
  conditions in five kernels and the core file now include DENSE_FP8;
  residual 1.6e-5.
- New CTest cases: BF16 with FP32 and with BF16 C, TF32, adaptive TLR with
  FP16 C, a static FP16 band with low-rank tiles in kinds 5 and 1, an FP8
  band with low-rank tiles in kind 8 (GPU), and the start-up refusal of
  `0x18` (CPU); `scripts/test_CI.sh` runs them too.

### Usability (external-user pass)

- `--nruns n` crashed in TLR runs: run 2 factorized run 1's factor, whose
  ranks outgrow the tile buffers. Where A cannot be regenerated in place,
  one run is done and a warning says why.
- Notes for three silent performance traps: GPUs visible in a GPU build run
  without `--gpus` (7x slower on an A100); kinds 1 and 2 without
  `--band_dense`, where every tile is dense (6.5x slower at N=30720); a
  launcher binding each process to one core, the Open MPI default (10x
  slower with two processes on a 36-core node).
- `--help` and `TESTS.md` gave wrong defaults: `--band_dense` defaults to
  NT (every tile dense), not 1; `--N` and `--NB` default to 2048, not
  "required"; `--HNB` to 300; `--cores` counts physical cores.
- One `R-LO` line per run, without the uninitialized analysis counters of
  dense runs (the drivers zero-initialize the analysis); the version and the
  `git describe` revision are printed (`GITHASH` was never set).
- Internal set-up notes print with `--verbose 1` only; two invalid-option
  exits returned 0.
- `--gpus` above the usable GPUs, or on a build without GPU support, used
  fewer silently (the note needed `--verbose 2`); and several processes per
  node each taking all its cores (`--bind-to none`) went unnoticed. Rank 0
  now says so in both cases.
- Several GPUs that cannot all read each other directly (8-GPU servers
  whose cross-socket pairs have no NVLink) make PaRSEC copy every GPU task's
  output to host memory: four GPUs across two sockets ran a dense N=40960
  four times slower than four linked ones. Rank 0 says so and points to
  `nvidia-smi topo -m` and `CUDA_VISIBLE_DEVICES`.
- `README.md` has a quick start; `scripts/build_release.sh --help` states
  its default build type (RelWithDebInfo).

- `-DBLA_VENDOR=OpenBLAS` stopped the configure step in STARS-H, whose
  find module names the vendor `Open`; the top-level CMake translates it for
  STARS-H and HCORE. Checked with OpenBLAS 0.3.28 on a node that also has
  MKL: every component links OpenBLAS, CTest 48 / 48.

### Frontier pass (HIP on MI210 / MI250X)

- The machine scripts took their first argument as the build directory even
  when it was a CMake option: `install_icl.sh -DFOO=ON` configured with an
  empty build directory and dropped the option. A first argument starting
  with `-` now goes to CMake and the build directory stays the default.
- `scripts/test_CI.sh` and `scripts/validation_matrix.sh` pass
  `--oversubscribe` (and `--bind-to none`) only to Open MPI's `mpirun`;
  MPICH's refuses them.
- `potrf_autoband_3d` (band auto-tuning, kind 4) is registered with CTest; it
  ran only in `scripts/test_CI.sh`.
- A passing check prints its residual and bound (`Check passed: ...`), as a
  failed one did.
- `--gemm_sp tf32` on a HIP build warns that AMD GPUs run those GEMMs in
  FP32.
- `--band_size_termination`: the help gave "default 3.0, on GPU"; the default
  is 0.67 and the value is used on CPUs only (with GPUs the factor comes from
  the performance model).
- The installed headers carry `@version 0.2.0` (they said 1.0.0).
- AMD GPUs flush FP16 subnormals in their FP16 GEMMs (see the kind-10 entry
  under Correctness). In the adaptive kinds 5, 8 and 9 the FP16 tiles hold
  small entries, so on an MI210 and an MI250X an adaptive kind-5 run at
  N=30720 gave 1.0e-5 for `--fixedacc 1e-8`, and `gpu_dense_adaptive` failed
  now and then (1.9e-6, 2.8e-5). The same tiles in BF16
  (`--gemm_hp bf16`) give 1.2e-8. `--gemm_hp` keeps choosing and the default
  stays FP16; a HIP run whose decisions produce FP16 tiles says how many and
  points to `bf16`, and the HIP builds' adaptive GPU tests use it.
- With BF16 GEMMs (`bf16`, `bf16_c16`) the adaptive decisions use BF16's epsilon
  (3.91e-3) instead of FP16's: BF16 tiles chosen with FP16's threshold missed
  `--fixedacc` by up to 8x. Static bands are unchanged.
- HIP: every rocBLAS/rocSOLVER handle is set up before the factorization.
  Their first calls happened inside it: the first dense factorization at
  N=8192 took 0.52 s on an MI210 and the next ones 0.055 s. Now the first one
  takes 0.058 s; at N=30720 FP64 matches DPLASMA (0.93 s) and mixed precision
  is faster than FP64 (adaptive 0.70 s, FP16 band 0.55 s), where it was slower.
  CUDA had the same cost: on an A100 at N = 32768 the first factorization of
  a process was 0.05 s (FP64) to 0.23 s (kind 10 at 1e-3) slower than the
  next ones. One warm-up now serves both backends: every BLAS and solver
  handle of each stream, and each OmniCast conversion kernel the Cholesky
  uses (CUDA loads a kernel at its first launch); the first factorization
  then takes as long as the next. Only the 16-bit GEMM type in use is warmed:
  BF16 GEMMs cost 0.67 s per process on gfx906, which has no BF16 hardware.
- The message for a GPU handle that cannot be created names
  `device_hip_memory_use` on HIP.
- Multi-rank GPU runs under Cray MPICH (Frontier) aborted at the first
  transfer (`process_vm_readv: Bad address`): PaRSEC sent from GPU memory, and
  GPU runs allocate host tiles with `hipHostMalloc`, neither of which Cray
  MPICH reads without `MPICH_GPU_SUPPORT_ENABLED=1` and its GTL library.
  Without them HiCMA-X keeps remote transfers in host memory and, when it
  initializes MPI, sets `MPICH_SMP_SINGLE_COPY_MODE=NONE`
  (`PARSEC_MCA_mpi_gpu_aware` and a user-set mode still win). With GTL and
  the variable set, two ranks with one MI250X GCD each pass as they are.
  CUDA builds set the same mode: their host tiles come from `cudaMallocHost`,
  also a driver mapping (no Cray system with NVIDIA GPUs was tested).

### Radeon VII pass (HIP on gfx906)

- HiCMA-X ran on an AMD Radeon VII (gfx906) with the ROCm 6.3.2 user space:
  CTest 46 / 46 (the 14 GPU cases, OmniCast's 4 tests, the two-rank cases),
  with OmniCast and the GPU operand cache. ROCm 6.4 and later ship no rocBLAS
  kernels for gfx906: build against ROCm 6.3 or earlier there
  (the report, chapter 3).
- gfx906 keeps FP16 subnormals in rocBLAS's FP16 GEMMs (FP32 and FP16 C) and
  has no BF16 hardware: BF16 GEMMs (`--gemm_hp bf16`) made an adaptive
  kind-5 run at N=30720 6x slower (12.7 s against 2.1 s). The start-up note
  that points HIP runs with FP16 tiles to BF16 is no longer printed on gfx906.
- The operand cache gives bit-identical residuals on gfx906 (11
  configurations; cache on, off and at 4 slots). Conversions are 2.6-2.9 % of
  the GPU kernel time there, so halving them leaves the factorization within
  noise (0.997-1.014x).

- **The GPU POTRF on HIP no longer calls rocSOLVER.** `rocsolver_?potrf`
  factors its diagonal blocks (127 columns in double, 180 in single) in a
  kernel (`potf2_simple`) where every thread reads the pivot from shared
  memory and thread 0 then overwrites it with its square root before the
  first barrier: a wave that reads late takes the square root twice, and
  `info` stays 0. ROCm 6.3 (rocSOLVER 3.27) has it; upstream added the
  barrier in March 2026 (ROCm/rocm-libraries#3794), and ROCm 6.4 and later
  do not support gfx906. The waves drift apart when other kernels share the
  GPU, as they always do in the tile Cholesky: on a Radeon VII at N=8192,
  19 of 3000 factorizations had a wrong diagonal tile (FP64 as often as
  adaptive; none with one execution stream, none on an A100), and one wrong
  factor passed its check. `hicma_potrf_lower_hip_d`/`_s`
  (`src/core/hicma_parsec_hip.cu`) factor each 64-column diagonal block in
  one workgroup, with a barrier between reading and writing the pivot, and
  the rest with hipBLAS TRSM and SYRK: 0 wrong factorizations in 3000, with
  the same residuals and `info` as rocSOLVER and 4.75 ms against 4.92 ms
  per 1024 tile (the report, chapter 13).

### Multi-node and multi-GPU pass (two Radeon VII nodes)

- Multi-rank GPU runs aborted at the first tile a GPU sent when the MPI
  library cannot read GPU memory (Open MPI 5.0.5 and UCX 1.15 built without
  ROCm: `ibv_reg_mr ... Bad address`, then the other rank waited forever).
  Two causes:
  - HiCMA-X told PaRSEC to send from GPU memory (`mpi_gpu_aware` 2) whatever
    the library. It now asks it (Open MPI's `MPIX_Query_rocm_support` and
    `MPIX_Query_cuda_support`, MPICH's `MPIX_GPU_query_support`) and keeps
    remote transfers in host memory when the answer is no, with a start-up
    note. Cray MPICH is handled as before, and a user-set
    `PARSEC_MCA_mpi_gpu_aware` still wins. On NVIDIA nodes Open MPI reports
    CUDA support and nothing changes.
  - PaRSEC sent from GPU memory even with `mpi_gpu_aware` 0. A GPU task
    forwards a flow it only reads in the GPU copy it read (the
    `potrf_*_send` tasks forward the POTRF and TRSM results that way), and
    the engine was handed that copy. PaRSEC (fork) now sends the host copy,
    and a task whose output a local GPU task forwards read-only writes the
    host copy back when there are other ranks. Two V100 ranks with
    `mpi_gpu_aware` 0 now send no tile from GPU memory, with the same
    residuals.
- With two GPUs in a process, GPUs faulted on host pages ("Memory access
  fault ... Page not present"): at nearly every run of the runtime decisions
  and of kind 10 on two nodes, and rarely on one. HIP pins pageable host
  memory for each copy from it, and the pageable sources were PaRSEC's arena
  buffers (received tiles, new and temporary tiles, host copies). PaRSEC
  (fork) lets an application choose the allocator of arena memory
  (`parsec_arena_data_allocate`), and HiCMA-X makes it pinned on HIP with
  more than one GPU per process. The matrix tiles are pinned already.
  `--arena_pinned_memory 0|1` overrides that default on either backend (it
  used to pin the Cholesky's own arenas only, on request). CUDA keeps
  pageable arenas by default: pinned ones made two processes sharing an A100
  6 % slower (N = 32768, FP64 and kind 5) and changed nothing with one.
- One of the two nodes still faulted now and then (17 of 132 runs) in the
  `--check`, always in its LL^T: a `malloc` buffer that PaRSEC registers
  (`hipHostRegister`) at its first GPU use. The LL^T is now allocated like
  the tiles (pinned when GPUs are enabled, on CUDA as well) and given a
  registration hook that does nothing; that node then passed 48 of 48.
- Validated on histamine2 and histamine3 (two Radeon VIIs each, InfiniBand),
  one rank per node: the two-rank CTest cases, the 14 GPU cases and the
  operand cache on two nodes with one GPU each, and the GPU cases and the
  cache on two nodes with two GPUs each and on one node with two GPUs
  (the report, chapter 3).
- Also run on two NVIDIA nodes, a V100 (leconte) and an A100 (methane), one
  rank each, over Ethernet with Open MPI and UCX built with CUDA, so tiles
  leave from GPU memory. The two-rank CTest cases, the 22 GPU cases and the
  operand cache pass, and sending from GPU memory and through host memory
  give the same residuals. One run in 144 gave a wrong factor and was not
  reproduced; other failures were clean aborts while another job used the
  same GPU (the report, chapter 3).

### Documentation

- `TESTS.md` regenerated from the option table; `BUILD.md`, `README.md` and
  `RELEASE.md` updated; `CHANGELOG.md` added.
- `docs/hicma-x-0.2.0-report.pdf`: how 0.2.0 was tested and what it measured,
  with figures and tables (machines and methods, correctness on every
  platform, performance, known limitations, and the OmniCast and operand
  cache work). It replaces the Markdown validation log and the reports, raw
  data and scripts that were under `docs/omnicast/`.

### Known limitations (see the report, chapter 5)

- Cholesky drivers need `N % NB == 0`.
- Kinds 1 to 4 have no HIP bodies. HIP GPU runs were validated on Frontier
  (MI210, MI250X) and on a Radeon VII (gfx906; the report, chapter 3).
- AMD gfx90a GPUs (MI210, MI250X) flush FP16 subnormals in their FP16 GEMMs:
  use `--gemm_hp bf16` with adaptive precisions in the dense
  layout. gfx906 keeps them and has no BF16 hardware: keep FP16 there.
- `--enable_stochastic_rounding` is not implemented for kinds 8, 9 and 10.
- DPLASMA's own HIP POTRF (its testers with GPUs) still calls rocSOLVER and is
  exposed to its race on AMD GPUs (the report, chapter 13); HiCMA-X's check
  runs its DPLASMA reference factorization on the CPU.
- The CPU and GPU runtime-decision GEMMs use different storage policies for
  FP16 updates.
- Mixed-precision runs reach the accuracy of the precisions they use, not an
  FP64-level `--fixedacc`; use `--check_tol`.

## 0.1.0 (2025-11-12)

First public release of HiCMA-X (then named HiCMA-PaRSEC): tile low-rank and
mixed-precision Cholesky factorizations on PaRSEC with CUDA and HIP support,
the climate emulator and the genomics (kernel ridge regression) applications.
