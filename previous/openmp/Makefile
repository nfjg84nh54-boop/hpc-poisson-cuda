CXX      = g++
CXXFLAGS = -O3 -Wall -Wno-unknown-pragmas

all: poisson_seq poisson_omp

poisson_seq: poisson.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

poisson_omp: poisson.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

clean:
	rm -f poisson_seq poisson_omp
