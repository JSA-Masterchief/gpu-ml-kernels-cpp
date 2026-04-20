# GPU-Accelerated ML Kernels

CUDA-style ML kernel implementations demonstrating GPU computing patterns.

## Kernels Implemented

### 1. Tiled Matrix Multiplication (GEMM)
```
Without tiling: O(N³) with poor cache usage
With tiling: Same complexity but 5-10x faster
             due to shared memory reuse

Tile loaded once into shared memory
→ TILE_SIZE² reuses vs 1 in naive version
```

### 2. Activation Functions
- ReLU, Leaky ReLU, GELU (Transformers)
- Sigmoid, Tanh
- ReLU backward (gradient computation)

### 3. Numerically Stable Softmax
```
Naive: exp(x) → overflow for large x
Stable: exp(x - max(x)) → always safe
```

### 4. Parallel Tree Reduction
```
Step 1: N elements
Step 2: N/2 (each thread adds pair)
Step 3: N/4 ...
Step K: 1 result
O(log N) depth vs O(N) sequential
```

### 5. Batch Normalization
```
For each feature:
  μ = mean across batch
  σ² = variance across batch
  x̂ = (x - μ) / √(σ² + ε)
  y = γ·x̂ + β
```

### 6. 1D/2D Convolution
- 1D signal convolution
- 2D image convolution with padding and stride
- Sobel edge detection example

### 7. Layer Normalization (Transformers)
Normalizes across feature dimension (not batch)

### 8. Full Neural Network Forward Pass
Tests all kernels together in a complete network

## Build & Run
```bash
g++ -std=c++17 -O2 -o ml_kernels main.cpp
./ml_kernels
```

## CUDA Mapping
```cpp
// CPU (this code)                // CUDA equivalent
for (int i = 0; i < N; i++)      __global__ void kernel(...)
    process(data[i]);             { int i = blockIdx.x*blockDim.x + threadIdx.x;
                                    process(data[i]); }

SharedMemory<float> As(...)       __shared__ float As[TILE][TILE];
// barrier simulated              __syncthreads();
```

## Concepts Covered
- Parallel Computation Patterns
- GPU Programming Concepts
- Memory Optimization Techniques

## Future Work
- CUDA implementation
- Kernel fusion
- Performance benchmarking
