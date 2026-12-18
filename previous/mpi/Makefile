CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -Wall -Wextra -std=c++11

.PHONY: all clean
all: poisson_seq poisson_mpi

poisson_seq: poisson.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

poisson_mpi: poisson.cpp
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX -DUSE_MPI $< -o $@

clean:
	rm -f poisson_seq poisson_mpi
