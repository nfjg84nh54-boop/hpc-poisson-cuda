CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -Wall -Wextra -std=c++11

.PHONY: all clean
all: poisson_seq poisson_hybrid

poisson_seq: poisson.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

poisson_hybrid: poisson.cpp
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX -DUSE_MPI -fopenmp $< -o $@

clean:
	rm -f poisson_seq poisson_hybrid
