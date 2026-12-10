# @copyright (c) 2023-2025     Saint Louis University (SLU)
# @copyright (c) 2023-2025     Massachusetts Institute of Technology (MIT)
# @copyright (c) 2018-2025     King Abdullah University of Science and Technology (KAUST)
# @copyright (c) 2018-2023     The University of Tennessee and The University of Tennessee Research Foundation
#                              All rights reserved.

cmake_minimum_required (VERSION 3.21)  # PaRSEC needs 3.21; so do enable_language(HIP) and the presets

# Fix for CMake regeneration issues with Ninja
# This prevents system includes from being treated as dependencies
if (CMAKE_GENERATOR MATCHES "Ninja")
    set(CMAKE_USER_MAKE_RULES_OVERRIDE
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/GNUMakeRulesOverwrite.cmake"
        CACHE FILEPATH "Ninja dependency-file flags" FORCE)
endif()

project (HICMA_PARSEC VERSION 0.2.0 LANGUAGES C CXX Fortran)

set(CMAKE_NO_SYSTEM_FROM_IMPORTED True)

# Include required CMake modules
include(CMakeDependentOption)
include(CMakePushCheckState)
include(CheckSymbolExists)
include(CheckCSourceCompiles)
include(CheckIncludeFiles)
include(GNUInstallDirs)

# Version: the single source is project(VERSION) above
set(HICMA_PARSEC_VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
set(HICMA_PARSEC_VERSION_MINOR ${PROJECT_VERSION_MINOR})
set(HICMA_PARSEC_VERSION_PATCH ${PROJECT_VERSION_PATCH})
set(HICMA_PARSEC_VERSION ${PROJECT_VERSION})

# Set default build type if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Choose the type of build, options are None, Debug, Release, RelWithDebInfo and MinSizeRel." FORCE)
endif(NOT CMAKE_BUILD_TYPE)

# Project configuration options
option(BUILD_SHARED_LIBS "Enable building shared DPLASMA lib (default ON)" ON)
option(SUPPORT_C11 "Enable support for C11 capabilities. Might not work with OpenMP support due to an OpenMP compilers restriction (default ON)." ON)
option(HICMA_PARSEC_HAVE_CUDA "Support CUDA (default OFF)" OFF)
option(HICMA_PARSEC_HAVE_HIP "Support HIP (default OFF)" OFF)
option(ON_FUGAKU "Running on Fugaku Supercomputer (default OFF)" OFF)
option(ENABLE_SANITIZER "Enable AddressSanitizer (default OFF)" OFF)
option(ENABLE_CUTLASS "Enable CUTLASS (default OFF)" OFF)
option(GIT_SUBMODULE "Check submodules during build (default ON)" ON)
option(HICMA_PARSEC_GENOMICS "Build the genomics drivers (kernel ridge regression) and compile the library with GENOMICS=1; needs CUDA (default OFF)" OFF)

# C standard configuration
if(SUPPORT_C11)
  set(CMAKE_C_STANDARD 11)
else(SUPPORT_C11)
  set(CMAKE_C_STANDARD 99)
endif(SUPPORT_C11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# GPU support configuration
if(HICMA_PARSEC_HAVE_CUDA AND HICMA_PARSEC_HAVE_HIP)
    message(FATAL_ERROR "HICMA_PARSEC_HAVE_CUDA and HICMA_PARSEC_HAVE_HIP cannot be supported at the same time!")
endif(HICMA_PARSEC_HAVE_CUDA AND HICMA_PARSEC_HAVE_HIP)

if(HICMA_PARSEC_HAVE_CUDA)
    add_definitions(-DHICMA_PARSEC_HAVE_CUDA)
    set(DPLASMA_HAVE_CUDA ON)
    set(DPLASMA_GPU_WITH_CUDA ON)
    set(PARSEC_HAVE_CUDA ON)
    set(PARSEC_GPU_WITH_CUDA ON)
    set(DPLASMA_HAVE_HIP OFF)
    set(DPLASMA_GPU_WITH_HIP OFF)
    set(PARSEC_HAVE_HIP OFF)
    set(PARSEC_GPU_WITH_HIP OFF)
    # CUDA architectures: CMAKE_CUDA_ARCHITECTURES or CUDAARCHS if given, else
    # 70 80 90 90a (CUDA 13 dropped sm_70). Decided before enable_language(),
    # which otherwise caches the compiler's default (sm_52 with CUDA 12).
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(_hicma_default_cuda_archs TRUE)
    endif()
    enable_language(CUDA)
    if(_hicma_default_cuda_archs)
        set(_archs 80 90 90a)
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
            list(PREPEND _archs 70)
        endif()
        set(CMAKE_CUDA_ARCHITECTURES ${_archs} CACHE STRING "CUDA architectures to build for" FORCE)
        unset(_archs)
    endif()
    message(STATUS "CUDA support enabled")

    if(ENABLE_CUTLASS)
        if(NOT DEFINED CUTLASS_ROOT)
            message(FATAL_ERROR "CUTLASS_ROOT must be set when ENABLE_CUTLASS is ON")
        endif()
        if(NOT EXISTS "${CUTLASS_ROOT}/include")
            message(FATAL_ERROR "CUTLASS_ROOT does not contain include directory: ${CUTLASS_ROOT}")
        endif()
        include_directories(${CUTLASS_ROOT}/include)
        message(STATUS "CUTLASS support enabled")
    endif(ENABLE_CUTLASS)
endif(HICMA_PARSEC_HAVE_CUDA)

if(HICMA_PARSEC_HAVE_HIP)
    add_definitions(-DHICMA_PARSEC_HAVE_HIP)
    set(DPLASMA_HAVE_CUDA OFF)
    set(DPLASMA_GPU_WITH_CUDA OFF)
    set(PARSEC_HAVE_CUDA OFF)
    set(PARSEC_GPU_WITH_CUDA OFF)
    set(DPLASMA_HAVE_HIP ON)
    set(DPLASMA_GPU_WITH_HIP ON)
    set(PARSEC_HAVE_HIP ON)
    set(PARSEC_GPU_WITH_HIP ON)
    enable_language(HIP)
    message(STATUS "HIP support enabled")
endif(HICMA_PARSEC_HAVE_HIP)

if(HICMA_PARSEC_GENOMICS AND NOT HICMA_PARSEC_HAVE_CUDA)
    message(FATAL_ERROR "HICMA_PARSEC_GENOMICS needs HICMA_PARSEC_HAVE_CUDA: the genomics GEMM kernels (isyrk_LT, gemmex_TN*) have CUDA bodies only and their wrappers use CUDA devices only")
endif()

# Fugaku-specific configuration
if(ON_FUGAKU)
    add_definitions(-DON_FUGAKU)
    set(CMAKE_C_STANDARD_REQUIRED ON)
    message(STATUS "Fugaku configuration enabled")
endif(ON_FUGAKU)

# Check for in-place build
STRING(COMPARE EQUAL ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR} HICMA_PARSEC_BUILD_INPLACE)
if(HICMA_PARSEC_BUILD_INPLACE)
    message(WARNING "Building in source directory is not recommended. Consider using a separate build directory.")
endif()

# Add CMake module paths
# ECRC modules should come first to avoid conflicts with DPLASMA modules
LIST(APPEND CMAKE_MODULE_PATH 
     "${CMAKE_CURRENT_SOURCE_DIR}/stars-h/cmake_modules/ecrc/modules"
     "${CMAKE_CURRENT_SOURCE_DIR}/hcore/cmake_modules/ecrc/modules"
     "${CMAKE_CURRENT_SOURCE_DIR}/stars-h/cmake_modules/"
     "${CMAKE_CURRENT_SOURCE_DIR}/hcore/cmake_modules/"
     "${CMAKE_CURRENT_SOURCE_DIR}/dplasma/cmake_modules/"
     "${CMAKE_CURRENT_SOURCE_DIR}/dplasma/parsec/cmake_modules/"
     "${CMAKE_CURRENT_SOURCE_DIR}/dplasma/tools/PrecisionGenerator/"
     "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/"
     "${CMAKE_CURRENT_SOURCE_DIR}")

# Pull submodules if not exist
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/dplasma/CMakeLists.txt" OR NOT EXISTS "${PROJECT_SOURCE_DIR}/stars-h/CMakeLists.txt" OR NOT EXISTS "${PROJECT_SOURCE_DIR}/hcore/CMakeLists.txt" OR NOT EXISTS "${PROJECT_SOURCE_DIR}/stars-h/cmake_modules/ecrc/modules" OR NOT EXISTS "${PROJECT_SOURCE_DIR}/hcore/cmake_modules/ecrc/modules" OR NOT EXISTS "${PROJECT_SOURCE_DIR}/omnicast/CMakeLists.txt")
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
        if(GIT_SUBMODULE)
            message(STATUS "Checking out the submodules at their recorded commits...")
            execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                RESULT_VARIABLE GIT_SUBMOD_RESULT)
            if(NOT GIT_SUBMOD_RESULT EQUAL "0")
                message(FATAL_ERROR "git submodule update --init failed with ${GIT_SUBMOD_RESULT}, please checkout submodules")
            endif()
            message(STATUS "Submodules updated successfully")
        endif()
    else()
        message(FATAL_ERROR "Required submodules not found and git is not available. Please clone with --recursive or run 'git submodule update --init --recursive'")
    endif()
endif()

# CMake 3.31's FindMPI Cray fallback interrogates the MPI wrapper while also
# setting MPICH_CXX to that same wrapper.  On Frontier this recursively invokes
# mpic++ forever.  The compilers are already explicit MPI wrappers, so suppress
# the Cray fallback while MPI is discovered here and by the bundled projects.
set(_restore_pe_env FALSE)
if(DEFINED ENV{PE_ENV} AND
   CMAKE_CXX_COMPILER MATCHES "(mpic\\+\\+|mpicxx|/CC)$")
    set(_saved_pe_env "$ENV{PE_ENV}")
    unset(ENV{PE_ENV})
    set(_restore_pe_env TRUE)
endif()

# Find MPI C++ if not already found
if(NOT MPI_CXX_FOUND)
    find_package(MPI COMPONENTS CXX)
endif()

# PaRSEC performs its own MPI discovery while configuring DPLASMA.
add_subdirectory(dplasma)

if(_restore_pe_env)
    set(ENV{PE_ENV} "${_saved_pe_env}")
endif()

# PaRSEC installs its Fortran module directory whenever a Fortran compiler
# works, but only creates it when the compiler passes CMake's F90 check. Flang
# from ROCm (PrgEnv-amd on Frontier) fails that check, so `cmake --install`
# stopped at the missing directory. Create it so the install has nothing to copy.
if(DEFINED PARSEC_BINARY_DIR AND NOT CMAKE_Fortran_COMPILER_SUPPORTS_F90)
    file(MAKE_DIRECTORY ${PARSEC_BINARY_DIR}/parsec/include/fortran)
endif()

# STARS-H and HCORE find the BLAS with the ECRC FindBLAS, which names OpenBLAS
# "Open" where CMake's FindBLAS (DPLASMA above, LAPACKE below) names it
# "OpenBLAS": translate for them, then return to the user's value
if(BLA_VENDOR STREQUAL "OpenBLAS")
    set(BLA_VENDOR Open)
endif()
add_subdirectory(stars-h)
add_subdirectory(hcore)
if(BLA_VENDOR STREQUAL "Open")
    unset(BLA_VENDOR)
endif()

# HCORE's and STARS-H's own CMake files record no link dependency on the
# LAPACKE, CBLAS and BLAS routines they call. Without it libhcore.so has no
# DT_NEEDED entry for them, and an executable linked with --as-needed (the
# default on Ubuntu) fails with undefined LAPACKE_* references coming from
# libhcore.so. LAPACKE::LAPACKE (LAPACKE + CBLAS + BLAS) is the global imported
# target that DPLASMA's FindLAPACKE defines (add_subdirectory(dplasma) above);
# the installed dplasma-config.cmake finds it again for package consumers.
target_link_libraries(hcore PUBLIC LAPACKE::LAPACKE)
target_link_libraries(starsh PUBLIC LAPACKE::LAPACKE)

# STARS-H links GSL as "libgsl + libgslcblas" (GSL_LIBRARIES). libgslcblas is
# GSL's reference CBLAS: any CBLAS satisfies GSL, and when libgslcblas precedes
# the real BLAS on a link line it captures every cblas_* call of the process
# (DPLASMA's cblas_dgemm bound to it: 40x slower CPU GEMMs, different
# rounding). Drop it from the starsh target; LAPACKE::LAPACKE provides CBLAS.
foreach(_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
    get_target_property(_starsh_libs starsh ${_prop})
    if(_starsh_libs)
        list(FILTER _starsh_libs EXCLUDE REGEX "gslcblas")
        set_target_properties(starsh PROPERTIES ${_prop} "${_starsh_libs}")
    endif()
endforeach()
unset(_starsh_libs)

# Record the directories of the BLAS/LAPACKE libraries in the run-time path of
# the built and installed binaries. CMake leaves out a directory it treats as
# implicit, which includes every LIBRARY_PATH entry: with an MKL module that
# sets LIBRARY_PATH but not LD_LIBRARY_PATH, every driver and test of a fresh
# build failed to start ("libmkl_gf_lp64.so.2: cannot open shared object
# file"). System directories are left out so LD_LIBRARY_PATH keeps working.
#
# HICMA_BLAS_IS_MKL: the stack is MKL (mkl_core or mkl_rt among the
# libraries); src/core/hicma_parsec_core.c relies on how MKL blocks its GEMMs
# (ACC_DP_PANEL).
set(HICMA_BLAS_RUNTIME_DIRS)
set(HICMA_BLAS_IS_MKL OFF)
foreach(_t LAPACKE::LAPACKE LAPACKE::LAPACK LAPACKE::CBLAS LAPACKE::BLAS)
    if(NOT TARGET ${_t})
        continue()
    endif()
    set(_items)
    get_target_property(_type ${_t} TYPE)
    if(NOT _type STREQUAL "INTERFACE_LIBRARY")
        get_target_property(_loc ${_t} IMPORTED_LOCATION)
        list(APPEND _items ${_loc})
    endif()
    get_target_property(_ill ${_t} INTERFACE_LINK_LIBRARIES)
    list(APPEND _items ${_ill})
    if("${_items}" MATCHES "mkl_(core|rt)")
        set(HICMA_BLAS_IS_MKL ON)
    endif()
    foreach(_lib IN LISTS _items)
        if(_lib AND IS_ABSOLUTE "${_lib}" AND EXISTS "${_lib}")
            get_filename_component(_dir "${_lib}" DIRECTORY)
            if(NOT _dir MATCHES "^/(usr/|lib)")
                list(APPEND HICMA_BLAS_RUNTIME_DIRS "${_dir}")
            endif()
        endif()
    endforeach()
endforeach()
if(HICMA_BLAS_RUNTIME_DIRS)
    list(REMOVE_DUPLICATES HICMA_BLAS_RUNTIME_DIRS)
    message(STATUS "BLAS/LAPACKE run-time path: ${HICMA_BLAS_RUNTIME_DIRS}")
    list(APPEND CMAKE_BUILD_RPATH ${HICMA_BLAS_RUNTIME_DIRS})
    # targets created above, in the submodules, that load BLAS themselves
    set_property(TARGET hcore dplasma APPEND PROPERTY BUILD_RPATH ${HICMA_BLAS_RUNTIME_DIRS})
    set_property(TARGET hcore dplasma APPEND PROPERTY INSTALL_RPATH ${HICMA_BLAS_RUNTIME_DIRS})
    # DPLASMA's BLAS thread-safety test, the CTest fixture of every HiCMA case
    if(TARGET testing_blas_threadsafety)
        set_property(TARGET testing_blas_threadsafety APPEND PROPERTY BUILD_RPATH ${HICMA_BLAS_RUNTIME_DIRS})
    endif()
endif()
message(STATUS "BLAS is MKL: ${HICMA_BLAS_IS_MKL}")
unset(_items)
unset(_loc)
unset(_ill)
unset(_type)

# OmniCast (submodule): every data-type conversion of HiCMA-X, on the CPU and
# on the GPU backend chosen above. Built as a static, position-independent
# library inside libhicma_parsec; conversions run inside PaRSEC tasks, so
# OmniCast's own OpenMP threading is not needed.
if(HICMA_PARSEC_HAVE_CUDA)
    set(OMNICAST_GPU_BACKEND CUDA CACHE STRING "OmniCast GPU backend (set by HiCMA-X)" FORCE)
elseif(HICMA_PARSEC_HAVE_HIP)
    set(OMNICAST_GPU_BACKEND HIP CACHE STRING "OmniCast GPU backend (set by HiCMA-X)" FORCE)
else()
    set(OMNICAST_GPU_BACKEND NONE CACHE STRING "OmniCast GPU backend (set by HiCMA-X)" FORCE)
endif()
set(OMNICAST_OPENMP OFF CACHE BOOL "OmniCast host threads (not used by HiCMA-X)" FORCE)
set(OMNICAST_BUILD_TESTS ${BUILD_TESTING} CACHE BOOL "Build the OmniCast tests")
set(OMNICAST_BUILD_BENCHMARKS OFF CACHE BOOL "Build the OmniCast benchmarks")
set(OMNICAST_TEST_LABELS hicma)
add_subdirectory(omnicast)
message(STATUS "OmniCast configured from submodule (GPU backend ${OMNICAST_GPU_BACKEND})")
# HiCMA-X uses OmniCast's omnicast_ names only: the omc_ names of OmniCast 2.0
# and 2.1 (omnicast_compat.h) are hidden from everything built after this point
add_compile_definitions(OMNICAST_NO_COMPAT)

# Configure HCORE from submodule
# HCORE is now built as part of the project via submodule
# The hcore library target is available after add_subdirectory(hcore)

message(STATUS "HCORE configured from submodule")

# Configure STARSH from submodule
# STARSH is now built as part of the project via submodule
# The starsh library target is available after add_subdirectory(stars-h)

# STARSH exposes its GSL option through the CMake cache. Use that option
# directly instead of inspecting a previously-built archive: on a clean build
# (or when GSL is newly enabled) the archive does not exist yet or is stale.
# Mirror STARSH's own logic (option ON *and* package found): when GSL is
# missing, STARSH only turns GSL off in its own directory scope, so the cached
# value seen here can still be ON and a REQUIRED lookup would abort configure.
if(GSL)
    find_package(GSL)
    if(GSL_FOUND)
        message(STATUS "STARSH depends on GSL. Adding it to dependency list")
        add_definitions(-DGSL)
        include_directories(${GSL_INCLUDE_DIRS})
        message(STATUS "GSL support enabled")
    else()
        message(STATUS "GSL not found: building without GSL support")
    endif()
endif()

message(STATUS "STARSH configured from submodule")

# Sanitizer configuration.
if(ENABLE_SANITIZER)
    # Keep compile-time ASan instrumentation enabled.
    add_definitions(-DENABLE_SANITIZER)
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer -Wall)

    # Portable path: prefer compiler-driven sanitizer linking.
    # Do not pre-set the result variable: check_c_source_compiles() skips the
    # probe whenever the variable is already defined.
    cmake_push_check_state()
    string(APPEND CMAKE_REQUIRED_FLAGS " -fsanitize=address -fno-omit-frame-pointer")
    list(APPEND CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=address")
    check_c_source_compiles("int main(void) { return 0; }" HICMA_ASAN_LINKS_WITH_COMPILER_FLAGS)
    cmake_pop_check_state()

    if(HICMA_ASAN_LINKS_WITH_COMPILER_FLAGS)
        add_link_options(-fsanitize=address)
        message(STATUS "AddressSanitizer runtime: compiler-managed (-fsanitize=address)")
    else()
        # Fallback path for environments with broken/missing compiler runtime resolution.
        set(HICMA_ASAN_RUNTIME_LIBRARY "" CACHE FILEPATH
            "Optional absolute path to libasan runtime (e.g. /path/to/libasan.so.8)")
        if(HICMA_ASAN_RUNTIME_LIBRARY)
            if(EXISTS "${HICMA_ASAN_RUNTIME_LIBRARY}")
                add_link_options("-Wl,--no-as-needed" "${HICMA_ASAN_RUNTIME_LIBRARY}")
                message(STATUS "AddressSanitizer runtime: ${HICMA_ASAN_RUNTIME_LIBRARY}")
            else()
                message(FATAL_ERROR
                    "HICMA_ASAN_RUNTIME_LIBRARY is set but does not exist: "
                    "${HICMA_ASAN_RUNTIME_LIBRARY}")
            endif()
        else()
            message(FATAL_ERROR
                "ENABLE_SANITIZER is ON, but linker probe with -fsanitize=address failed.\n"
                "Provide -DHICMA_ASAN_RUNTIME_LIBRARY=/absolute/path/to/libasan.so "
                "or configure with -DENABLE_SANITIZER=OFF.")
        endif()
    endif()

    message(STATUS "AddressSanitizer enabled")
endif()

# Add include and link directories
include_directories(
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/dplasma
    ${PROJECT_SOURCE_DIR}/dplasma/src
    ${PROJECT_SOURCE_DIR}/dplasma/src/include
    ${PROJECT_SOURCE_DIR}/dplasma/parsec
    ${PROJECT_SOURCE_DIR}/dplasma/parsec/parsec
    ${PROJECT_SOURCE_DIR}/dplasma/parsec/parsec/include
    ${PROJECT_BINARY_DIR}/dplasma
    ${PROJECT_BINARY_DIR}
    ${PROJECT_BINARY_DIR}/dplasma
    ${PROJECT_BINARY_DIR}/dplasma/src
    ${PROJECT_BINARY_DIR}/dplasma/src/include
    ${PROJECT_BINARY_DIR}/dplasma/parsec
    ${PROJECT_BINARY_DIR}/dplasma/parsec/parsec
    ${PROJECT_BINARY_DIR}/dplasma/parsec/parsec/include
    ${PROJECT_SOURCE_DIR}/stars-h/include
    ${PROJECT_BINARY_DIR}/stars-h/include
    ${PROJECT_SOURCE_DIR}/hcore/src/include
    ${PROJECT_SOURCE_DIR}/hcore/src/misc/include
    ${PROJECT_BINARY_DIR}/hcore/src/include
    ${PROJECT_BINARY_DIR}/hcore/src/misc/include
    ${PROJECT_SOURCE_DIR}/src/core
    ${PROJECT_BINARY_DIR}/src/core
    ${PROJECT_SOURCE_DIR}/src/kernels
    ${PROJECT_BINARY_DIR}/src/kernels
    ${PROJECT_SOURCE_DIR}/src/climate_emulator
    ${PROJECT_BINARY_DIR}/src/climate_emulator
)

include(ParsecCompilePTG)

link_directories(
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_BINARY_DIR}/src
    ${PROJECT_BINARY_DIR}/stars-h/src
    ${PROJECT_BINARY_DIR}/hcore/src
)

# Set library dependencies
set(LD_LIB_BASIC
    parsec
    dplasma
    stdc++
)

# Add MPI C++ libraries if MPI is found and C++ is used
if(MPI_CXX_FOUND)
    list(APPEND LD_LIB_BASIC ${MPI_CXX_LIBRARIES})
    message(STATUS "MPI C++ libraries added: ${MPI_CXX_LIBRARIES}")
endif()

set(LD_LIB_CUDA
    cublas
    cublasLt
    cudart
    cusolver
)

set(LD_LIB_HIP
    hipblas
    rocsolver
)

# Configure CUDA dependencies
if(HICMA_PARSEC_HAVE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Use CUDA targets instead of library names
    set(LD_LIB_CUDA_TARGETS
        CUDA::cublas
        CUDA::cublasLt
        CUDA::cudart
        CUDA::cusolver
    )
    message(STATUS "CUDA dependencies configured")
endif(HICMA_PARSEC_HAVE_CUDA)

# Configure HIP dependencies
if(HICMA_PARSEC_HAVE_HIP)
    set(LD_LIB_BASIC ${LD_LIB_HIP} ${LD_LIB_BASIC})
    # Use CMake's find mechanism for HIP instead of hardcoded paths
    find_package(hip REQUIRED)
    message(STATUS "HIP dependencies configured")
endif(HICMA_PARSEC_HAVE_HIP)

# BLAS, CBLAS, LAPACK and LAPACKE come from one place: the LAPACKE::LAPACKE
# target that DPLASMA's find_package(LAPACKE) defines (add_subdirectory(dplasma)
# above). hicma_parsec, hcore and starsh link it, so one BLAS stack is loaded
# into the process, the one the DPLASMA reference routines of --check use.
# A separate discovery used to add a second MKL interface and threading layer
# (mkl_intel_lp64 + mkl_gnu_thread next to DPLASMA's mkl_gf_lp64 +
# mkl_sequential). Select the stack with LAPACKE_ROOT / LAPACKE_DIR or
# BLA_VENDOR, see dplasma/cmake_modules/FindLAPACKE.cmake.

# Print configuration summary
message(STATUS "=== HICMA PARSEC Configuration Summary ===")
message(STATUS "Version: ${HICMA_PARSEC_VERSION}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Shared libraries: ${BUILD_SHARED_LIBS}")
message(STATUS "C11 support: ${SUPPORT_C11}")
message(STATUS "CUDA support: ${HICMA_PARSEC_HAVE_CUDA}")
message(STATUS "HIP support: ${HICMA_PARSEC_HAVE_HIP}")
# FP8 (E4M3) GEMMs are built with CUDA; at runtime kinds 8, 9 and 10 use them
# when every GPU has compute capability >= 8.9, unless --fp8 0
if(HICMA_PARSEC_HAVE_CUDA)
    message(STATUS "FP8 GEMMs: ON (kinds 8-10, when every GPU has compute capability >= 8.9)")
else(HICMA_PARSEC_HAVE_CUDA)
    message(STATUS "FP8 GEMMs: OFF (needs CUDA)")
endif(HICMA_PARSEC_HAVE_CUDA)
message(STATUS "Fugaku mode: ${ON_FUGAKU}")
message(STATUS "AddressSanitizer: ${ENABLE_SANITIZER}")
message(STATUS "CUTLASS support: ${ENABLE_CUTLASS}")
message(STATUS "Dependencies:")
message(STATUS "  - HCORE: Built from submodule")
message(STATUS "  - DPLASMA: Built from submodule")
message(STATUS "  - STARS-H: Built from submodule")
message(STATUS "==========================================")

# Add subdirectories
# Installed binaries must find the libraries they were linked with without
# LD_LIBRARY_PATH: the library's own directory ($ORIGIN, where PaRSEC, DPLASMA
# and HCORE install as well), the prefix's lib dir for executables, and the
# directories of the external libraries outside the system paths (MPI, BLAS,
# GSL). With RUNPATH, the default of current toolchains, a library's
# dependencies are searched with the library's own path, not the executable's,
# so libhicma_parsec needs it itself (the installed consumer of CI failed with
# "libdplasma.so.2: cannot open shared object file"). Set here, after the
# submodules, so that it applies to hicma_parsec and the drivers only; PaRSEC
# and HCORE set their own.
set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../${CMAKE_INSTALL_LIBDIR};${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR};${HICMA_BLAS_RUNTIME_DIRS}")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

add_subdirectory(src)

# Testing configuration
include(CTest)
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
    message(STATUS "Testing enabled")
endif()

# Installation configuration
install(FILES
    src/core/hicma_parsec.h
    src/core/hicma_parsec_internal.h
    src/core/hicma_parsec_timing.h
    src/core/hicma_parsec_hip_cuda.h
    src/core/hicma_parsec_flat_file.h
    src/core/hicma_parsec_datatype_convert.h
    src/core/hicma_parsec_decision.h
    src/core/hicma_parsec_core.h
    src/core/hicma_parsec_sparse_analysis.h
    src/core/hicma_parsec_rank_statistics.h
    src/core/hicma_parsec_energy.h
    src/core/hicma_parsec_io.h
    src/core/hicma_parsec_gpu.h
    src/core/hicma_parsec_distribution.h
    src/core/hicma_parsec_check.h
    src/core/hicma_parsec_mx.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# hcore.h includes <cblas.h> and <lapacke.h>; DPLASMA ships generic versions
# of both (dplasma/src/include) that the in-tree build uses but does not
# install. Install them in a private directory that is on the exported include
# path, so that an installed hicma_parsec.h compiles without a system CBLAS
# header (MKL, for one, has none).
install(FILES
    dplasma/src/include/cblas.h
    dplasma/src/include/lapacke.h
    dplasma/src/include/lapacke_mangling.h
    ${PROJECT_BINARY_DIR}/dplasma/src/include/dplasma_f2c.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hicma_parsec_compat
    OPTIONAL
)

# OmniCast: its header is included by hicma_parsec_datatype_convert.h; the
# static library is part of the link interface of a static libhicma_parsec
install(FILES omnicast/include/omnicast/omnicast.h omnicast/include/omnicast/omnicast_compat.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/omnicast)
install(TARGETS omnicast
    EXPORT HICMAParsecTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

install(TARGETS hicma_parsec
    EXPORT HICMAParsecTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# CMake package: find_package(HICMAParsec) gives the HICMAParsec::hicma_parsec
# target with its dependencies (PaRSEC, DPLASMA, MPI, and CUDA or HIP)
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/HICMAParsecConfigVersion.cmake"
    VERSION ${HICMA_PARSEC_VERSION}
    COMPATIBILITY SameMinorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/HICMAParsecConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/HICMAParsecConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HICMAParsec
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/HICMAParsecConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/HICMAParsecConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HICMAParsec
)

install(EXPORT HICMAParsecTargets
    FILE HICMAParsecTargets.cmake
    NAMESPACE HICMAParsec::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HICMAParsec
)
