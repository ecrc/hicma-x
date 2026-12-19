/**
 * @file hicma_parsec_energy.h
 * @brief Energy of the Cholesky factorization from the hardware counters
 *
 * One process per node reads the cumulative energy counters at the start and
 * at the end of hicma_parsec_cholesky: NVML for the NVIDIA GPUs the node's
 * processes use (loaded at run time, so no link dependency), and the RAPL
 * package and DRAM counters through the perf "power" PMU. Neither needs root
 * where kernel.perf_event_paranoid is 0 or below. The sums over the nodes
 * reach rank 0. A counter that cannot be read is reported as -1.
 *
 * The readout is off by default: no counter is opened and no communication is
 * added. --energy (or HICMA_ENERGY=1 in the environment, which --energy 0
 * overrides) turns it on. Rank 0's setting is used on every rank.
 *
 * @copyright (c) 2023-2025     Saint Louis University (SLU)
 * @copyright (c) 2023-2025     Massachusetts Institute of Technology (MIT)
 * @copyright (c) 2023-2025     Nvidia Corporation
 * @copyright (c) 2018-2025     King Abdullah University of Science and Technology (KAUST)
 * @copyright (c) 2018-2023     The University of Tennessee and The University of Tennessee Research Foundation
 *                              All rights reserved.
 *
 * @version 0.2.0
 */

#ifndef HICMA_PARSEC_ENERGY_H
#define HICMA_PARSEC_ENERGY_H

#include "hicma_parsec.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Energy components, in joules; -1 when not measured */
enum { HICMA_ENERGY_GPU = 0, HICMA_ENERGY_PKG = 1, HICMA_ENERGY_DRAM = 2, HICMA_ENERGY_NB = 3 };

/**
 * @brief Open the counters (collective over MPI_COMM_WORLD)
 *
 * Broadcasts params->energy_enabled from rank 0 first. Call after the GPUs are set up (hicma_parsec_setup_parsec). Says on rank 0,
 * with --verbose 1, which counters it found.
 */
void hicma_parsec_energy_init(hicma_parsec_params_t *params);

/** @brief Read the counters at the start of a measured region (no communication) */
void hicma_parsec_energy_start(hicma_parsec_params_t *params);

/**
 * @brief Read the counters at the end of a measured region (collective; with
 *        --energy 0 it gives -1 everywhere and does not communicate)
 *
 * @param[out] joules on rank 0: the energy since hicma_parsec_energy_start of
 *             every component, summed over the nodes, or -1 for a component
 *             some node could not read. Other ranks get -1.
 */
void hicma_parsec_energy_stop(hicma_parsec_params_t *params, double joules[HICMA_ENERGY_NB]);

/** @brief Close the counters (collective over MPI_COMM_WORLD) */
void hicma_parsec_energy_fini(hicma_parsec_params_t *params);

#ifdef __cplusplus
}
#endif

#endif /* HICMA_PARSEC_ENERGY_H */
