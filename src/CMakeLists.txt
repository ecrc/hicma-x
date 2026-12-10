# @copyright (c) 2023-2025     Saint Louis University (SLU)
# @copyright (c) 2023-2025     Massachusetts Institute of Technology (MIT)
# Copyright (c) 2023-2025     Nvidia Corporation
# @copyright (c) 2018-2025     King Abdullah University of Science and Technology (KAUST)
# @copyright (c) 2018-2023     The University of Tennessee and The University of Tennessee Research Foundation
#                              All rights reserved.

# Source files for the main library
set(SRC
    # Core HICMA PARSEC files
    core/hicma_parsec.c
    core/hicma_parsec_internal.c
    core/hicma_parsec_core.c
    core/hicma_parsec_core_trmm.c
    core/hicma_parsec_gpu.c
    core/hicma_parsec_energy.c
    kernels/hicma_kernel_time.c
    kernels/potrf_common.c
    
    # Wrapper files
    kernels/potrf_L_dense_tlr_dp_wrapper.c
    kernels/potrf_L_sparse_tlr_dp_general_wrapper.c
    kernels/potrf_L_sparse_tlr_dp_balance_wrapper.c
    kernels/potrf_L_dense_tlr_mp_wrapper.c
    kernels/potrf_L_dense_mp_gpu_wrapper.c
    kernels/potrf_L_dense_sp_hp_band_wrapper.c
    kernels/potrf_L_dense_mp_band_wrapper.c
    kernels/potrf_L_dense_mp_gpu_fp8_wrapper.c
    kernels/potrf_L_dense_mp_gpu_fp8_sp_wrapper.c
    kernels/potrf_L_dense_mp_gpu_fp8_adaptive_wrapper.c
    kernels/trmm_mp_wrapper.c
    kernels/isyrk_wrapper.c
    kernels/gemm_wrapper.c
    kernels/gemmex_wrapper.c
    kernels/hamming_binary_wrapper.c
    
    # Utility files
    core/hicma_parsec_rank_statistics.c
    core/hicma_parsec_sparse_analysis.c
    core/hicma_parsec_check.c
    core/hicma_parsec_distribution.c
    core/hicma_parsec_decision.c
    core/hicma_parsec_flat_file.c
    core/hicma_parsec_datatype_convert.c
    core/hicma_parsec_io.c
    
    # Climate emulator files
    climate_emulator/climate_emulator.c
    climate_emulator/climate_emulator_gpu.c
    climate_emulator/climate_emulator_read_write.c
    
    # C++ files
    core/hicma_parsec.cpp
)

# Fugaku-specific files
if(ON_FUGAKU)
    list(APPEND SRC
        core/fortran_files/dgesdd.f
        core/fortran_files/droundup_lwork.f
        core/fortran_files/dorgqr.f
        core/fortran_files/dgeqrf.f
    )
    message(STATUS "Adding Fugaku-specific Fortran files")
endif(ON_FUGAKU)

# JDF (Job Description Files) for PARSEC
set(JDF
    # Core JDF files
    kernels/potrf_L_warmup.jdf
    kernels/band_free_memory.jdf
    kernels/band_regenerate.jdf
    kernels/band_size_dense_auto_tuning.jdf
    
    # POTRF JDF files
    kernels/potrf_L_dense_tlr_dp.jdf
    kernels/potrf_L_sparse_tlr_dp_general.jdf
    kernels/potrf_L_sparse_tlr_dp_balance.jdf
    kernels/potrf_L_dense_tlr_mp.jdf
    kernels/potrf_L_dense_mp_gpu.jdf
    kernels/potrf_L_dense_sp_hp_band.jdf
    kernels/potrf_L_dense_mp_band.jdf
    kernels/potrf_L_dense_mp_gpu_fp8.jdf
    kernels/potrf_L_dense_mp_gpu_fp8_sp.jdf
    kernels/potrf_L_dense_mp_gpu_fp8_adaptive.jdf
    kernels/trmm_mp_LLN.jdf
    
    # GEMM and related JDF files
    kernels/isyrk_LT.jdf
    kernels/gemmex_TN_summa.jdf
    kernels/gemm_TN.jdf
    kernels/gemmex_TN.jdf
    kernels/reorder_gemm.jdf
    
    # Utility JDF files
    kernels/rank_gather.jdf
    kernels/rank_check.jdf
    kernels/rank_print.jdf
    kernels/matrix_uncompress.jdf
    kernels/matrix_compress.jdf
    kernels/decision_make_comp.jdf
    kernels/decision_make_send.jdf
    kernels/decision_count.jdf
    
    # Conversion JDF files
    kernels/convert_d2s.jdf
    kernels/convert_s2d.jdf
    kernels/change_nb_elts.jdf
    kernels/datatype_convert_dense_static.jdf
    kernels/datatype_convert_dense_adaptive.jdf
    kernels/memory_allocation_dense_static.jdf
    kernels/memory_allocation_dense_decision.jdf
    kernels/memory_free_dense_decision.jdf
    kernels/matrix_check_norm_diff.jdf
    kernels/matrix_det.jdf
    
    # LAPACK to Tile conversion JDF files
    kernels/lapack_tile_convert.jdf
    kernels/matrix_sum.jdf
    
    # Other utility JDF files
    kernels/replicate_to_rows.jdf
    kernels/genotype_generator.jdf
    kernels/dist_allocate.jdf
    kernels/dist_allocate_sym.jdf
    kernels/convert_d2i.jdf
    kernels/convert_i2d.jdf
    kernels/convert_s2i.jdf
    kernels/sqr_sum_vec_cyclic.jdf
    kernels/copy_vector_bcdd.jdf
    kernels/matrix_add.jdf
    kernels/memory_free_tile.jdf
    kernels/dist_read.jdf
    kernels/matrix_sum_vec.jdf
    kernels/matrix_norm_get.jdf
    
    # Climate emulator JDF files
    climate_emulator/climate_emulator_read_csv_complex.jdf
    climate_emulator/climate_emulator_read_csv_double.jdf
    climate_emulator/climate_emulator_read_csv_double_timeslot.jdf
    climate_emulator/climate_emulator_read_csv_double2complex.jdf
    climate_emulator/climate_emulator_read_csv_double2complex_timeslot.jdf
    climate_emulator/climate_emulator_geqsht_forward_pre_computed_version.jdf
    climate_emulator/climate_emulator_diff_double.jdf
    climate_emulator/climate_emulator_geqsht_inverse_pre_computed_version.jdf
    climate_emulator/climate_emulator_mse.jdf
    climate_emulator/climate_emulator_geqsht_forward_reshape.jdf
    climate_emulator/climate_emulator_matrix_norm_get.jdf
    
    # Binary and Hamming JDF files
    kernels/hamming_binary.jdf
    kernels/dist_allocate_hamming.jdf
    kernels/hamming_binary_generator.jdf
    kernels/matrix_unique_element.jdf
)

# CUDA support
if(HICMA_PARSEC_HAVE_CUDA)
    if(ENABLE_CUTLASS)
        list(APPEND SRC 
            core/hicma_parsec.cu 
            core/hicma_parsec_mx.cu
            core/hicma_parsec_mx_gemm.cu
            core/hamming_distance.cu
        )
        message(STATUS "Adding CUDA files with CUTLASS support")
    else(ENABLE_CUTLASS)
        list(APPEND SRC
            core/hicma_parsec.cu
            core/hicma_parsec_mx.cu
            core/hicma_parsec_mx_gemm.cu
        )
        message(STATUS "Adding CUDA files")
    endif(ENABLE_CUTLASS)
endif(HICMA_PARSEC_HAVE_CUDA)

# HIP support
if(HICMA_PARSEC_HAVE_HIP)
    set_source_files_properties(core/hicma_parsec_hip.cu PROPERTIES LANGUAGE HIP)
    set_source_files_properties(core/hicma_parsec_hip.cu PROPERTIES COMPILE_FLAGS "-x hip")
    list(APPEND SRC
        core/hicma_parsec_hip.cu
    )
    message(STATUS "Adding HIP files")
endif(HICMA_PARSEC_HAVE_HIP)

# Create the library target
if(BUILD_SHARED_LIBS)
    add_library(hicma_parsec SHARED ${SRC})
    message(STATUS "Building shared library: libhicma_parsec.so")
else(BUILD_SHARED_LIBS)
    add_library(hicma_parsec STATIC ${SRC})
    message(STATUS "Building static library: libhicma_parsec.a")
endif(BUILD_SHARED_LIBS)

# Set target properties
set_target_properties(hicma_parsec PROPERTIES
    VERSION ${HICMA_PARSEC_VERSION}
    SOVERSION ${HICMA_PARSEC_VERSION_MAJOR}
    OUTPUT_NAME hicma_parsec
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)

# Add PARSEC PTG sources
target_ptg_sources(hicma_parsec PRIVATE ${JDF})

# GPU-specific target properties
if(HICMA_PARSEC_HAVE_CUDA)
    set_target_properties(hicma_parsec PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    message(STATUS "CUDA separable compilation enabled")
endif(HICMA_PARSEC_HAVE_CUDA)

if(HICMA_PARSEC_HAVE_HIP)
    set_target_properties(hicma_parsec PROPERTIES HIP_SEPARABLE_COMPILATION ON)
    message(STATUS "HIP separable compilation enabled")
endif(HICMA_PARSEC_HAVE_HIP)

# Link libraries. The runtimes and the matrix libraries that hicma_parsec is
# built on are part of its interface; BLAS/LAPACKE, MPI and the GPU libraries
# are implementation details of a shared library (NEEDED entries) but must be
# propagated when the library is static.
if(BUILD_SHARED_LIBS)
    set(_hicma_dep_scope PRIVATE)
else()
    set(_hicma_dep_scope PUBLIC)
endif()
set(_hicma_gpu_libs)
if(HICMA_PARSEC_HAVE_CUDA)
    set(_hicma_gpu_libs ${LD_LIB_CUDA_TARGETS})
elseif(HICMA_PARSEC_HAVE_HIP)
    set(_hicma_gpu_libs ${LD_LIB_HIP})
endif()
target_link_libraries(hicma_parsec
    PUBLIC parsec dplasma hcore starsh
    ${_hicma_dep_scope} omnicast LAPACKE::LAPACKE ${_hicma_gpu_libs} ${MPI_C_LIBRARIES} ${MPI_CXX_LIBRARIES} stdc++
    PRIVATE ${CMAKE_DL_LIBS})  # dlopen of NVML for the energy counters

# Calls inside the library bind to its own functions. The library exports
# generic names (parse_arguments, and from STARS-H diff, cube, Gaussian, ...);
# without this, an application function of the same name replaces the one
# HiCMA-X calls internally (hicma_parsec_init then ran the application's
# parse_arguments and crashed). Functions only: data symbols such as
# time_elapsed are shared with the application through the timing macros.
if(BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(CheckLinkerFlag)
    check_linker_flag(C "LINKER:-Bsymbolic-functions" HICMA_HAVE_BSYMBOLIC_FUNCTIONS)
    if(HICMA_HAVE_BSYMBOLIC_FUNCTIONS)
        target_link_options(hicma_parsec PRIVATE "LINKER:-Bsymbolic-functions")
    endif()
endif()

# Executables that link the library also link BLAS/LAPACKE directly (through
# hcore's interface) and need its directory in their own run-time path; see
# HICMA_BLAS_RUNTIME_DIRS in the top-level CMakeLists.txt
foreach(_d IN LISTS HICMA_BLAS_RUNTIME_DIRS)
    target_link_options(hicma_parsec INTERFACE "LINKER:-rpath,${_d}")
endforeach()

# Add dependencies for HIP device headers
if(HICMA_PARSEC_HAVE_HIP)
    add_dependencies(hicma_parsec parsec)
endif(HICMA_PARSEC_HAVE_HIP)

# Set include directories for the target
target_include_directories(hicma_parsec PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/omnicast/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hicma_parsec_compat>
)

# Add compile definitions. HICMA_PARSEC_BUILDING lets the public headers
# include the DPLASMA/PaRSEC internals that are not installed; GENOMICS=1
# selects the genomics (kernel ridge regression) mode of the library;
# HICMA_PARSEC_BLAS_MKL tells that the BLAS is MKL (top-level CMakeLists.txt).
target_compile_definitions(hicma_parsec
    PRIVATE
    HICMA_PARSEC_BUILDING
    $<$<BOOL:${HICMA_PARSEC_HAVE_CUDA}>:HICMA_PARSEC_HAVE_CUDA>
    $<$<BOOL:${HICMA_PARSEC_HAVE_HIP}>:HICMA_PARSEC_HAVE_HIP>
    $<$<BOOL:${ON_FUGAKU}>:ON_FUGAKU>
    $<$<BOOL:${ENABLE_SANITIZER}>:ENABLE_SANITIZER>
    $<$<BOOL:${HICMA_BLAS_IS_MKL}>:HICMA_PARSEC_BLAS_MKL>
    PUBLIC
    $<$<BOOL:${HICMA_PARSEC_GENOMICS}>:GENOMICS=1>
)

# Version and source revision printed with the run parameters and in the R-LO
# line; the revision is the one at configure time. Set on that one file only,
# so a new revision recompiles nothing else.
set(HICMA_PARSEC_REVISION "N/A")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
    execute_process(COMMAND ${GIT_EXECUTABLE} describe --tags --always --dirty
                    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                    OUTPUT_VARIABLE _hicma_rev OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE _hicma_rev_rc ERROR_QUIET)
    if(_hicma_rev_rc EQUAL 0 AND _hicma_rev)
        set(HICMA_PARSEC_REVISION "${_hicma_rev}")
    endif()
endif()
set_property(SOURCE core/hicma_parsec_internal.c APPEND PROPERTY COMPILE_DEFINITIONS
    "HICMA_PARSEC_VERSION_STRING=\"${HICMA_PARSEC_VERSION}\""
    "HICMA_PARSEC_REVISION=\"${HICMA_PARSEC_REVISION}\"")

