ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -ffp-contract=off -Wall -Wextra
MPI_FLAGS = -DUSE_MPI -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

.PHONY: all cpu clean
all: cpu poisson_cuda
cpu: poisson_seq poisson_omp poisson_mpi poisson_hybrid

poisson_seq: cpu.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

poisson_omp: cpu.cpp
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

poisson_mpi: cpu.cpp
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) $< -o $@

poisson_hybrid: cpu.cpp
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) -fopenmp $< -o $@

poisson_cuda: poisson.cu
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) --fmad=false -Xcompiler=-ffp-contract=off $(MPI_FLAGS) $< -o $@

clean:
	rm -f poisson_seq poisson_omp poisson_mpi poisson_hybrid poisson_cuda
