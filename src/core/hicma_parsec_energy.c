/**
 * @file hicma_parsec_energy.c
 * @brief Energy of the Cholesky factorization from the hardware counters
 *
 * See hicma_parsec_energy.h. Per node, the process of rank 0 in the node's
 * shared-memory communicator (the leader) does all the reading:
 *  - GPUs: the NVML energy counter (mJ since the driver loaded, Volta and
 *    later) of every distinct GPU the node's processes use, matched by PCI
 *    bus id, so that a GPU shared by two processes counts once. NVML is
 *    opened with dlopen: a build needs no NVML, and a node without it reports
 *    the GPU energy as not measured.
 *  - CPUs: the perf "power" PMU (Intel RAPL, AMD RAPL), energy-pkg and
 *    energy-ram of every package, opened system-wide on the CPU the PMU's
 *    cpumask names. The kernel keeps these counts in 64 bits.
 * The counters cover whole devices and packages: anything else running on
 * them is counted too, and so is their idle draw.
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

#include "hicma_parsec.h"
#include "hicma_parsec_energy.h"

#include <dlfcn.h>
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#endif

#define HICMA_ENERGY_MAX_PROC_GPUS 16   /**< GPUs one process reports */
#define HICMA_ENERGY_MAX_NODE_GPUS 64   /**< distinct GPUs one node reads */
#define HICMA_ENERGY_MAX_PKG       16   /**< CPU packages one node reads */
#define HICMA_ENERGY_BUSID_LEN     32   /**< "0000:1A:00.0" and the terminating zero fit */

/* The part of the NVML API used here, declared locally so that no nvml.h is needed */
typedef int hicma_nvml_return_t;          /* nvmlReturn_t: 0 is NVML_SUCCESS */
typedef struct hicma_nvml_device_s *hicma_nvml_device_t;

/* State of one component on one node, reduced over the nodes */
enum { ENERGY_NONE = 0, ENERGY_OK = 1, ENERGY_FAILED = 2 };

typedef struct hicma_energy_s {
    MPI_Comm node_comm;
    int leader;                      /* rank 0 of node_comm: reads the counters of the node */
    int nb_leaders;                  /* number of nodes (leaders) in MPI_COMM_WORLD */
    int state[HICMA_ENERGY_NB];      /* ENERGY_NONE / OK / FAILED on this node */

    /* NVML */
    void *nvml_lib;
    hicma_nvml_return_t (*nvml_shutdown)(void);
    hicma_nvml_return_t (*nvml_energy)(hicma_nvml_device_t, unsigned long long *);
    int nb_gpus;
    hicma_nvml_device_t gpus[HICMA_ENERGY_MAX_NODE_GPUS];
    unsigned long long gpu_start[HICMA_ENERGY_MAX_NODE_GPUS];

    /* RAPL through perf */
    int nb_pkg;
    int fd_pkg[HICMA_ENERGY_MAX_PKG];
    int fd_ram[HICMA_ENERGY_MAX_PKG];
    double scale_pkg, scale_ram;     /* joules per count */
    uint64_t pkg_start[HICMA_ENERGY_MAX_PKG];
    uint64_t ram_start[HICMA_ENERGY_MAX_PKG];
} hicma_energy_t;

#if defined(__linux__)
static int energy_read_file(const char *path, char *buf, size_t n)
{
    FILE *f = fopen(path, "r");
    if( NULL == f ) return -1;
    size_t r = fread(buf, 1, n - 1, f);
    buf[r] = '\0';
    fclose(f);
    return 0;
}

/* The config of a perf power event ("event=0x02") and its scale (joules per count) */
static int energy_perf_event(const char *name, unsigned long long *config, double *scale)
{
    char path[256], buf[256];
    snprintf(path, sizeof(path), "/sys/bus/event_source/devices/power/events/%s", name);
    if( 0 != energy_read_file(path, buf, sizeof(buf)) ) return -1;
    char *e = strstr(buf, "event=");
    if( NULL == e ) return -1;
    *config = strtoull(e + 6, NULL, 0);
    snprintf(path, sizeof(path), "/sys/bus/event_source/devices/power/events/%s.scale", name);
    *scale = (0 == energy_read_file(path, buf, sizeof(buf))) ? atof(buf) : 2.3283064365386962890625e-10;
    return 0;
}

static int energy_perf_open(int type, unsigned long long config, int cpu)
{
    struct perf_event_attr a;
    memset(&a, 0, sizeof(a));
    a.type = type;
    a.size = sizeof(a);
    a.config = config;
    return (int)syscall(SYS_perf_event_open, &a, -1, cpu, -1, 0);
}

#endif /* __linux__ */

static int energy_perf_read(int fd, uint64_t *v)
{
    return (fd >= 0 && sizeof(*v) == read(fd, v, sizeof(*v))) ? 0 : -1;
}

/* Open energy-pkg and energy-ram of every package (leader only). A node with
 * no perf power PMU or no such event has no counter (ENERGY_NONE); a counter
 * that exists but cannot be opened, or more packages than the node can hold,
 * is a failure. */
static void energy_open_rapl(hicma_energy_t *en)
{
    en->state[HICMA_ENERGY_PKG] = ENERGY_NONE;
    en->state[HICMA_ENERGY_DRAM] = ENERGY_NONE;
#if defined(__linux__)
    char buf[256];
    unsigned long long cpkg = 0, cram = 0;
    int have_ram;

    if( 0 != energy_read_file("/sys/bus/event_source/devices/power/type", buf, sizeof(buf)) ) return;
    int type = atoi(buf);
    if( 0 != energy_perf_event("energy-pkg", &cpkg, &en->scale_pkg) ) return;
    have_ram = (0 == energy_perf_event("energy-ram", &cram, &en->scale_ram));
    en->state[HICMA_ENERGY_PKG] = ENERGY_FAILED;
    if( have_ram ) en->state[HICMA_ENERGY_DRAM] = ENERGY_FAILED;
    if( 0 != energy_read_file("/sys/bus/event_source/devices/power/cpumask", buf, sizeof(buf)) ) return;

    /* cpumask: one CPU per package, "0,40" or "0-1" */
    int pkg_ok = 1, ram_ok = have_ram;
    char *s = buf;
    while( *s >= '0' && *s <= '9' ) {
        int a = (int)strtol(s, &s, 10), b = a;
        if( '-' == *s ) { s++; b = (int)strtol(s, &s, 10); }
        for( int c = a; c <= b; c++ ) {
            if( en->nb_pkg == HICMA_ENERGY_MAX_PKG ) { pkg_ok = 0; ram_ok = 0; break; }
            int j = en->nb_pkg++;
            en->fd_pkg[j] = energy_perf_open(type, cpkg, c);
            en->fd_ram[j] = have_ram ? energy_perf_open(type, cram, c) : -1;
            if( en->fd_pkg[j] < 0 ) pkg_ok = 0;
            if( en->fd_ram[j] < 0 ) ram_ok = 0;
        }
        while( ',' == *s || '\n' == *s || ' ' == *s ) s++;
    }
    if( 0 == en->nb_pkg ) return;
    if( pkg_ok ) en->state[HICMA_ENERGY_PKG] = ENERGY_OK;
    if( have_ram && ram_ok ) en->state[HICMA_ENERGY_DRAM] = ENERGY_OK;
#endif /* __linux__ */
}

/* Open the NVML devices with these PCI bus ids (leader only) */
static void energy_open_nvml(hicma_energy_t *en, char (*busids)[HICMA_ENERGY_BUSID_LEN], int nb)
{
    hicma_nvml_return_t (*nvml_init)(void);
    hicma_nvml_return_t (*nvml_by_busid)(const char *, hicma_nvml_device_t *);

    if( 0 == nb ) { en->state[HICMA_ENERGY_GPU] = ENERGY_NONE; return; }
    en->state[HICMA_ENERGY_GPU] = ENERGY_FAILED;
    en->nvml_lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if( NULL == en->nvml_lib ) return;
    nvml_init        = (hicma_nvml_return_t (*)(void))dlsym(en->nvml_lib, "nvmlInit_v2");
    en->nvml_shutdown = (hicma_nvml_return_t (*)(void))dlsym(en->nvml_lib, "nvmlShutdown");
    nvml_by_busid    = (hicma_nvml_return_t (*)(const char *, hicma_nvml_device_t *))
                       dlsym(en->nvml_lib, "nvmlDeviceGetHandleByPciBusId_v2");
    en->nvml_energy  = (hicma_nvml_return_t (*)(hicma_nvml_device_t, unsigned long long *))
                       dlsym(en->nvml_lib, "nvmlDeviceGetTotalEnergyConsumption");
    if( NULL == nvml_init || NULL == en->nvml_shutdown || NULL == nvml_by_busid || NULL == en->nvml_energy
        || 0 != nvml_init() ) {
        dlclose(en->nvml_lib);
        en->nvml_lib = NULL;
        return;
    }
    for( int i = 0; i < nb; i++ ) {
        unsigned long long e;
        if( 0 != nvml_by_busid(busids[i], &en->gpus[i]) || 0 != en->nvml_energy(en->gpus[i], &e) ) {
            return;   /* GPU energy not measured on this node; fini closes NVML */
        }
    }
    en->nb_gpus = nb;
    en->state[HICMA_ENERGY_GPU] = ENERGY_OK;
}

/* PCI bus ids of the GPUs this process uses; 0 when they are all listed, 1 when
 * one is missing (no bus id, or more GPUs than HICMA_ENERGY_MAX_PROC_GPUS) */
static int energy_local_busids(hicma_parsec_params_t *params, char (*busids)[HICMA_ENERGY_BUSID_LEN])
{
    int nb = 0, missing = 0;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( params->gpus > 0 ) {
        for( int i = 0; i < (int)parsec_nb_devices; i++ ) {
            parsec_device_module_t *device = parsec_mca_device_get(i);
            if( NULL == device || PARSEC_DEV_CUDA != device->type ) continue;
            parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t *)device;
            if( nb == HICMA_ENERGY_MAX_PROC_GPUS ||
                cudaSuccess != cudaDeviceGetPCIBusId(busids[nb], HICMA_ENERGY_BUSID_LEN, cuda_device->cuda_index) ) {
                missing = 1;
                continue;
            }
            nb++;
        }
    }
#else
    (void)params; (void)busids; (void)nb;
#endif
    return missing;
}

void hicma_parsec_energy_init(hicma_parsec_params_t *params)
{
    hicma_energy_t *en;
    int node_rank, node_size;

    for( int c = 0; c < HICMA_ENERGY_NB; c++ ) params->energy_joules[c] = -1.0;
    params->energy = NULL;

    /* --energy (or HICMA_ENERGY) of rank 0 decides for every rank, so that
     * all of them make the same collective calls below and in _stop and _fini */
    MPI_Bcast(&params->energy_enabled, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if( !params->energy_enabled ) {
        if( 0 == params->rank && params->verbose > 0 )
            printf("Energy: not measured (off by default; --energy or HICMA_ENERGY=1 turns it on)\n");
        return;
    }

    en = calloc(1, sizeof(*en));
    params->energy = en;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &en->node_comm);
    MPI_Comm_rank(en->node_comm, &node_rank);
    MPI_Comm_size(en->node_comm, &node_size);
    en->leader = (0 == node_rank);
    for( int j = 0; j < HICMA_ENERGY_MAX_PKG; j++ ) { en->fd_pkg[j] = -1; en->fd_ram[j] = -1; }

    char (*mine)[HICMA_ENERGY_BUSID_LEN] = calloc(HICMA_ENERGY_MAX_PROC_GPUS, HICMA_ENERGY_BUSID_LEN);
    char (*all)[HICMA_ENERGY_BUSID_LEN] = NULL;
    int missing = 0, node_missing = 0;
    missing = energy_local_busids(params, mine);
    if( en->leader ) all = calloc((size_t)node_size * HICMA_ENERGY_MAX_PROC_GPUS, HICMA_ENERGY_BUSID_LEN);
    MPI_Gather(mine, HICMA_ENERGY_MAX_PROC_GPUS * HICMA_ENERGY_BUSID_LEN, MPI_CHAR,
               all, HICMA_ENERGY_MAX_PROC_GPUS * HICMA_ENERGY_BUSID_LEN, MPI_CHAR, 0, en->node_comm);
    MPI_Reduce(&missing, &node_missing, 1, MPI_INT, MPI_MAX, 0, en->node_comm);
    en->nb_leaders = en->leader;
    MPI_Allreduce(MPI_IN_PLACE, &en->nb_leaders, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if( en->leader ) {
        /* The distinct GPUs of the node, in the order the processes list them */
        char (*node_ids)[HICMA_ENERGY_BUSID_LEN] = calloc(HICMA_ENERGY_MAX_NODE_GPUS, HICMA_ENERGY_BUSID_LEN);
        int nb = 0, too_many = 0;
        for( int i = 0; i < node_size * HICMA_ENERGY_MAX_PROC_GPUS; i++ ) {
            if( '\0' == all[i][0] ) continue;
            int seen = 0;
            for( int j = 0; j < nb && !seen; j++ ) seen = (0 == strcasecmp(node_ids[j], all[i]));
            if( seen ) continue;
            if( nb == HICMA_ENERGY_MAX_NODE_GPUS ) { too_many = 1; break; }
            memcpy(node_ids[nb++], all[i], HICMA_ENERGY_BUSID_LEN);
        }
        energy_open_nvml(en, node_ids, (too_many || node_missing) ? 0 : nb);
        /* A GPU the node cannot read would leave the sum short: not measured */
        if( too_many || node_missing ) en->state[HICMA_ENERGY_GPU] = ENERGY_FAILED;
        energy_open_rapl(en);
        free(node_ids);
    }
    free(all);
    free(mine);

    /* Say what is measured: rank 0 sees the worst state of every component */
    int fails[HICMA_ENERGY_NB], oks[HICMA_ENERGY_NB];
    for( int c = 0; c < HICMA_ENERGY_NB; c++ ) {
        fails[c] = (ENERGY_FAILED == en->state[c]);
        oks[c]   = (ENERGY_OK == en->state[c]);
    }
    MPI_Allreduce(MPI_IN_PLACE, fails, HICMA_ENERGY_NB, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, oks, HICMA_ENERGY_NB, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if( 0 == params->rank && params->verbose > 0 ) {
        static const char *names[HICMA_ENERGY_NB] = { "GPU (NVML)", "CPU package (RAPL)", "DRAM (RAPL)" };
        for( int c = 0; c < HICMA_ENERGY_NB; c++ ) {
            const char *what;
            if( fails[c] )
                what = (HICMA_ENERGY_GPU == c) ? "not measured: a node could not read the energy of a GPU it uses (NVML)"
                                               : "not measured: a node could not open its counters (kernel.perf_event_paranoid > 0?)";
            else if( 0 == oks[c] )
                what = (HICMA_ENERGY_GPU == c) ? "not measured: no NVIDIA GPU in use" : "not measured: no counter";
            else if( HICMA_ENERGY_GPU != c && oks[c] < en->nb_leaders )
                what = "not measured: some nodes have no counter";
            else
                what = "measured";
            printf("Energy %s: %s\n", names[c], what);
        }
    }
}

void hicma_parsec_energy_start(hicma_parsec_params_t *params)
{
    hicma_energy_t *en = (hicma_energy_t *)params->energy;
    if( NULL == en || !en->leader ) return;
    if( ENERGY_OK == en->state[HICMA_ENERGY_GPU] ) {
        for( int i = 0; i < en->nb_gpus; i++ ) {
            if( 0 != en->nvml_energy(en->gpus[i], &en->gpu_start[i]) ) en->state[HICMA_ENERGY_GPU] = ENERGY_FAILED;
        }
    }
    for( int j = 0; j < en->nb_pkg; j++ ) {
        if( ENERGY_OK == en->state[HICMA_ENERGY_PKG] && 0 != energy_perf_read(en->fd_pkg[j], &en->pkg_start[j]) )
            en->state[HICMA_ENERGY_PKG] = ENERGY_FAILED;
        if( ENERGY_OK == en->state[HICMA_ENERGY_DRAM] && 0 != energy_perf_read(en->fd_ram[j], &en->ram_start[j]) )
            en->state[HICMA_ENERGY_DRAM] = ENERGY_FAILED;
    }
}

void hicma_parsec_energy_stop(hicma_parsec_params_t *params, double joules[HICMA_ENERGY_NB])
{
    hicma_energy_t *en = (hicma_energy_t *)params->energy;
    double sum[HICMA_ENERGY_NB] = { 0.0, 0.0, 0.0 };
    int fails[HICMA_ENERGY_NB] = { 0, 0, 0 }, oks[HICMA_ENERGY_NB] = { 0, 0, 0 };

    /* Readout off (the same on every rank): nothing read, nothing reduced */
    if( NULL == en ) {
        for( int c = 0; c < HICMA_ENERGY_NB; c++ ) joules[c] = -1.0;
        return;
    }

    if( en->leader ) {
        int state[HICMA_ENERGY_NB];
        memcpy(state, en->state, sizeof(state));
        if( ENERGY_OK == state[HICMA_ENERGY_GPU] ) {
            for( int i = 0; i < en->nb_gpus; i++ ) {
                unsigned long long e;
                if( 0 != en->nvml_energy(en->gpus[i], &e) ) { state[HICMA_ENERGY_GPU] = ENERGY_FAILED; break; }
                sum[HICMA_ENERGY_GPU] += (double)(e - en->gpu_start[i]) * 1.0e-3;
            }
        }
        for( int j = 0; j < en->nb_pkg; j++ ) {
            uint64_t v;
            if( ENERGY_OK == state[HICMA_ENERGY_PKG] ) {
                if( 0 != energy_perf_read(en->fd_pkg[j], &v) ) state[HICMA_ENERGY_PKG] = ENERGY_FAILED;
                else sum[HICMA_ENERGY_PKG] += (double)(v - en->pkg_start[j]) * en->scale_pkg;
            }
            if( ENERGY_OK == state[HICMA_ENERGY_DRAM] ) {
                if( 0 != energy_perf_read(en->fd_ram[j], &v) ) state[HICMA_ENERGY_DRAM] = ENERGY_FAILED;
                else sum[HICMA_ENERGY_DRAM] += (double)(v - en->ram_start[j]) * en->scale_ram;
            }
        }
        for( int c = 0; c < HICMA_ENERGY_NB; c++ ) {
            fails[c] = (ENERGY_FAILED == state[c]);
            oks[c]   = (ENERGY_OK == state[c]);
        }
    }

    /* Only rank 0 receives the reductions */
    double gsum[HICMA_ENERGY_NB] = { 0.0, 0.0, 0.0 };
    int gfails[HICMA_ENERGY_NB] = { 0, 0, 0 }, goks[HICMA_ENERGY_NB] = { 0, 0, 0 };
    MPI_Reduce(sum, gsum, HICMA_ENERGY_NB, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(fails, gfails, HICMA_ENERGY_NB, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(oks, goks, HICMA_ENERGY_NB, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    /* A GPU component counts the nodes that use GPUs: a node without one adds
     * nothing. The CPU components must come from every node, or the sum would
     * leave some out. */
    int nb_leaders = en->nb_leaders;
    for( int c = 0; c < HICMA_ENERGY_NB; c++ ) {
        int complete = (HICMA_ENERGY_GPU == c) ? (goks[c] > 0) : (nb_leaders > 0 && goks[c] == nb_leaders);
        joules[c] = (0 == params->rank && 0 == gfails[c] && complete) ? gsum[c] : -1.0;
    }
}

void hicma_parsec_energy_fini(hicma_parsec_params_t *params)
{
    hicma_energy_t *en = (hicma_energy_t *)params->energy;
    if( NULL == en ) return;
    for( int j = 0; j < en->nb_pkg; j++ ) {
        if( en->fd_pkg[j] >= 0 ) close(en->fd_pkg[j]);
        if( en->fd_ram[j] >= 0 ) close(en->fd_ram[j]);
    }
    if( NULL != en->nvml_lib ) {
        en->nvml_shutdown();
        dlclose(en->nvml_lib);
    }
    MPI_Comm_free(&en->node_comm);
    free(en);
    params->energy = NULL;
}
