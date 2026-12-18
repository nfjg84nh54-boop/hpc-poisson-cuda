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

poisson_seq: cpu.cpp driver.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

poisson_omp: cpu.cpp driver.hpp
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

poisson_mpi: cpu.cpp driver.hpp
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) $< -o $@

poisson_hybrid: cpu.cpp driver.hpp
	$(MPICXX) $(CXXFLAGS) $(MPI_FLAGS) -fopenmp $< -o $@

poisson_cuda: poisson.cu driver.hpp
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) --fmad=false -Xcompiler=-ffp-contract=off $(MPI_FLAGS) $< -o $@ -lstdc++ -lm

clean:
	rm -f poisson_seq poisson_omp poisson_mpi poisson_hybrid poisson_cuda
