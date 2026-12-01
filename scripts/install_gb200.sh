#!/bin/bash
# Build HiCMA-X on a GB200 node (Grace aarch64 + Blackwell, compute capability
# 10.0), where --mx_format runs. Run from the root of the repository.
#
# Needs: gcc >= 11 with gfortran, an MPI, CMake, Ninja, git and a CUDA toolkit
# with the block-scaled GEMMs of cuBLASLt (12.9 or newer; tested with 13.1). The nodes this was
# written on have no BLAS/LAPACKE, so a sequential OpenBLAS is built into
# $DEPS.
#
#   DEPS       where OpenBLAS goes                    (default: $HOME/hicma-deps)
#   CUDA_HOME  CUDA toolkit                           (default: /usr/local/cuda)
#   BUILD_DIR  build directory                        (default: build)

set -e

DEPS=${DEPS:-$HOME/hicma-deps}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
BUILD_DIR=${BUILD_DIR:-build}
home=$PWD

module load gcc 2>/dev/null || true
# In a Slurm batch job, an Open MPI without Slurm's PMI does not start a
# program that is not under mpirun: the configure of PaRSEC, which runs one,
# stops with "hwloc and MPI are incompatible". The build needs nothing of the job.
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version | tail -2

echo "update submodules"
git submodule update --init --recursive

# Sequential OpenBLAS with CBLAS and LAPACKE. PaRSEC runs the threads:
# USE_THREAD=0, and USE_LOCKING=1 since several of them call it. OpenBLAS
# 0.3.30 has no Neoverse V2 target; N2 has the same vector length.
OB=$DEPS/openblas
if [ ! -f $OB/lib/libopenblas.so ]; then
    mkdir -p $DEPS/src && cd $DEPS/src
    [ -d OpenBLAS ] || git clone --depth 1 -b v0.3.30 https://github.com/OpenMathLib/OpenBLAS.git
    cd OpenBLAS
    make -j TARGET=NEOVERSEN2 USE_THREAD=0 USE_LOCKING=1 USE_OPENMP=0 CC=gcc FC=gfortran
    make install PREFIX=$OB TARGET=NEOVERSEN2 USE_THREAD=0 USE_LOCKING=1 USE_OPENMP=0
fi

export LD_LIBRARY_PATH=$OB/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export BLAS_DIR=$OB LAPACK_DIR=$OB LAPACKE_DIR=$OB CBLAS_DIR=$OB OPENBLAS_DIR=$OB

# gcc 14 makes errors of what HCORE and STARS-H still rely on; LAPACKE_UTILS
# has HCORE include lapacke_utils.h
cd $home && mkdir -p $BUILD_DIR && cd $BUILD_DIR
cmake .. -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DDPLASMA_PRECISIONS="s;d" \
    -DPARSEC_MAX_DEP_OUT_COUNT=16 \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_Fortran_COMPILER=gfortran \
    -DCMAKE_PREFIX_PATH=$OB \
    -DCMAKE_C_FLAGS="-DLAPACKE_UTILS -I$OB/include -Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration -Wno-error=int-conversion" \
    -DCMAKE_CXX_FLAGS="-I$OB/include" \
    -DCMAKE_CUDA_FLAGS="-I$OB/include" \
    -DHICMA_PARSEC_HAVE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=100a
ninja

echo
echo "Before running: export LD_LIBRARY_PATH=$OB/lib:$CUDA_HOME/lib64:\$LD_LIBRARY_PATH"
echo "Then: $BUILD_DIR/tests/testing_mx_quant && $BUILD_DIR/tests/testing_mx_native"
