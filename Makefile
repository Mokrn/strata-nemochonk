NVCC     := /usr/local/cuda-12.8/bin/nvcc
CXX      := g++
CXXFLAGS := -O3 -std=c++17 -pthread -Wall -Wno-unused-function -Isrc
NVFLAGS  := -O3 -std=c++17 -arch=sm_75 -Xptxas -O3 --extra-device-vectorization -Xcompiler "-pthread -O3 -Wall -Wno-unused-function" -Isrc
LDFLAGS  := -L/usr/local/cuda-12.8/lib64 -lcublas -lcudart -lpthread -lm

TARGET   := build/strata-nemochonk
SRCS_CPP := src/gguf.cpp
SRCS_CU  := src/engine.cu src/main.cpp
OBJS     := build/gguf.o build/engine.o build/main.o

all: $(TARGET)

build/gguf.o: src/gguf.cpp src/gguf.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/engine.o: src/engine.cu src/engine.hpp src/gguf.hpp src/quant_turing.cuh src/ops_nemochonk.cuh src/tp_nvlink.cuh src/mtp_kernels.cuh src/mtp_impl.inl src/prefill_kernels.cuh src/prefill_impl.inl src/indexer_kernels.cuh
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/main.o: src/main.cpp src/engine.hpp src/gguf.hpp src/serve_mode.hpp src/prefix_cache.hpp src/sampler.hpp
	$(CXX) $(CXXFLAGS) -I/usr/local/cuda-12.8/include -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) $(NVFLAGS) $(OBJS) $(LDFLAGS) -o $@

clean:
	rm -rf build/*
