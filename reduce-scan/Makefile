build/reduce-scan: main.cc linear-algebra.hh reduce-scan.hh ../scan-opencl.hh
	@mkdir -p build
	g++ -O3 -march=native -fopenmp main.cc -lOpenCL -o build/reduce-scan
