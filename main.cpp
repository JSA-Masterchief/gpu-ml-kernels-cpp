/**
 * ============================================================
 * GPU-Accelerated ML Kernels (CUDA-style C++ Simulation)
 * ============================================================
 * Implements core ML kernels that run on GPU using CUDA
 * programming model concepts. Since this is CPU code,
 * it simulates CUDA execution semantics including:
 *   - Thread/Block/Grid hierarchy
 *   - Shared memory usage
 *   - Warp-level operations
 *   - Memory coalescing patterns
 *
 * Kernels Implemented:
 *   1. Matrix Multiplication (GEMM) with shared memory tiling
 *   2. 1D Convolution
 *   3. Softmax (with numerical stability)
 *   4. ReLU and Sigmoid activation
 *   5. Batch Normalization
 *   6. Reduction (sum, max) with tree reduction
 *   7. Dot Product
 *   8. Layer Normalization
 *
 * Author: Jujhaar Singh Aidhen
 * Relevance: CUDA Programming, HPC, Deep Learning, NVIDIA GPU
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <random>
#include <algorithm>
#include <iomanip>
#include <chrono>
#include <string>
#include <functional>
#include <numeric>
#include <stdexcept>

// ============================================================
// SECTION 1: CUDA EXECUTION MODEL SIMULATION
// ============================================================

// Simulate CUDA thread/block indexing
struct dim3 {
    int x, y, z;
    dim3(int x=1, int y=1, int z=1) : x(x), y(y), z(z) {}
};

// Thread execution context (simulates CUDA thread)
struct ThreadCtx {
    dim3 threadIdx;
    dim3 blockIdx;
    dim3 blockDim;
    dim3 gridDim;
};

// Simulate __shared__ memory
template<typename T>
class SharedMemory {
public:
    std::vector<T> data;
    SharedMemory(size_t size) : data(size) {}
    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
};

// Timer utility
class Timer {
    std::chrono::high_resolution_clock::time_point start;
public:
    Timer() : start(std::chrono::high_resolution_clock::now()) {}
    double elapsed() {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
};

// ============================================================
// SECTION 2: MATRIX CLASS
// ============================================================

class Matrix {
public:
    int rows, cols;
    std::vector<float> data;

    Matrix(int r, int c, float init=0.0f)
        : rows(r), cols(c), data(r*c, init) {}

    float& at(int r, int c) { return data[r*cols + c]; }
    const float& at(int r, int c) const { return data[r*cols + c]; }

    float& operator()(int r, int c) { return at(r, c); }
    const float& operator()(int r, int c) const { return at(r, c); }

    void randomFill(float lo=-1.0f, float hi=1.0f) {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : data) x = dist(rng);
    }

    void fill(float val) { std::fill(data.begin(), data.end(), val); }

    void print(const std::string& name="Matrix", int maxRows=4, int maxCols=4) const {
        std::cout << name << " [" << rows << "x" << cols << "]:\n";
        for (int i = 0; i < std::min(rows, maxRows); i++) {
            std::cout << "  [";
            for (int j = 0; j < std::min(cols, maxCols); j++) {
                std::cout << std::setw(8) << std::fixed << std::setprecision(4) << at(i,j);
                if (j < std::min(cols, maxCols)-1) std::cout << ",";
            }
            if (cols > maxCols) std::cout << " ...";
            std::cout << " ]\n";
        }
        if (rows > maxRows) std::cout << "  ...\n";
    }

    bool approxEqual(const Matrix& other, float eps=1e-4f) const {
        if (rows != other.rows || cols != other.cols) return false;
        for (size_t i = 0; i < data.size(); i++)
            if (std::abs(data[i] - other.data[i]) > eps) return false;
        return true;
    }
};

// ============================================================
// SECTION 3: MATRIX MULTIPLICATION WITH TILING
// ============================================================

class GEMMKernel {
private:
    static const int TILE_SIZE = 16;

public:
    // Naive GEMM: C = A * B
    // O(N^3), poor cache usage (for comparison)
    static Matrix naive(const Matrix& A, const Matrix& B) {
        assert(A.cols == B.rows);
        Matrix C(A.rows, B.cols, 0.0f);

        for (int i = 0; i < A.rows; i++)
            for (int k = 0; k < A.cols; k++)
                for (int j = 0; j < B.cols; j++)
                    C(i,j) += A(i,k) * B(k,j);

        return C;
    }

    // Tiled GEMM: simulates CUDA shared memory tiling
    // Each tile is loaded into "shared memory" for reuse
    static Matrix tiled(const Matrix& A, const Matrix& B) {
        assert(A.cols == B.rows);
        int M = A.rows, N = B.cols, K = A.cols;
        Matrix C(M, N, 0.0f);

        // Simulate CUDA kernel execution
        // Each "block" computes a TILE_SIZE x TILE_SIZE output tile
        for (int blockRow = 0; blockRow < (M + TILE_SIZE-1)/TILE_SIZE; blockRow++) {
            for (int blockCol = 0; blockCol < (N + TILE_SIZE-1)/TILE_SIZE; blockCol++) {

                // Simulate shared memory for this block
                SharedMemory<float> As(TILE_SIZE * TILE_SIZE);
                SharedMemory<float> Bs(TILE_SIZE * TILE_SIZE);

                // Accumulator for this thread block
                std::vector<float> Csub(TILE_SIZE * TILE_SIZE, 0.0f);

                // Loop over tiles in K dimension
                for (int tileK = 0; tileK < (K + TILE_SIZE-1)/TILE_SIZE; tileK++) {

                    // Load tile of A into shared memory (simulate all threads in block)
                    for (int ty = 0; ty < TILE_SIZE; ty++) {
                        for (int tx = 0; tx < TILE_SIZE; tx++) {
                            int row = blockRow * TILE_SIZE + ty;
                            int col = tileK * TILE_SIZE + tx;
                            As[ty * TILE_SIZE + tx] =
                                (row < M && col < K) ? A(row, col) : 0.0f;
                        }
                    }

                    // Load tile of B into shared memory
                    for (int ty = 0; ty < TILE_SIZE; ty++) {
                        for (int tx = 0; tx < TILE_SIZE; tx++) {
                            int row = tileK * TILE_SIZE + ty;
                            int col = blockCol * TILE_SIZE + tx;
                            Bs[ty * TILE_SIZE + tx] =
                                (row < K && col < N) ? B(row, col) : 0.0f;
                        }
                    }

                    // __syncthreads() - all threads loaded their tile

                    // Compute partial dot products from shared memory
                    for (int ty = 0; ty < TILE_SIZE; ty++) {
                        for (int tx = 0; tx < TILE_SIZE; tx++) {
                            float sum = 0.0f;
                            for (int k = 0; k < TILE_SIZE; k++) {
                                sum += As[ty * TILE_SIZE + k] *
                                       Bs[k * TILE_SIZE + tx];
                            }
                            Csub[ty * TILE_SIZE + tx] += sum;
                        }
                    }
                    // __syncthreads() - computation done
                }

                // Write tile result to global memory
                for (int ty = 0; ty < TILE_SIZE; ty++) {
                    for (int tx = 0; tx < TILE_SIZE; tx++) {
                        int row = blockRow * TILE_SIZE + ty;
                        int col = blockCol * TILE_SIZE + tx;
                        if (row < M && col < N)
                            C(row, col) = Csub[ty * TILE_SIZE + tx];
                    }
                }
            }
        }
        return C;
    }

    static void benchmark(int M, int N, int K) {
        std::cout << "\n[GEMM Benchmark] M=" << M
                  << " N=" << N << " K=" << K << "\n";

        Matrix A(M, K), B(K, N);
        A.randomFill(); B.randomFill();

        Timer t1;
        auto C1 = naive(A, B);
        double naiveTime = t1.elapsed();

        Timer t2;
        auto C2 = tiled(A, B);
        double tiledTime = t2.elapsed();

        bool correct = C1.approxEqual(C2);
        std::cout << "  Naive:  " << naiveTime << " ms\n";
        std::cout << "  Tiled:  " << tiledTime << " ms\n";
        std::cout << "  Speedup: " << naiveTime/tiledTime << "x\n";
        std::cout << "  Correct: " << (correct ? "YES" : "NO") << "\n";

        double flops = 2.0 * M * N * K;
        std::cout << "  GFLOPS (tiled): "
                  << flops / tiledTime / 1e6 << "\n";
    }
};

// ============================================================
// SECTION 4: ACTIVATION FUNCTIONS
// ============================================================

class ActivationKernels {
public:
    // ReLU: f(x) = max(0, x)
    static void relu(std::vector<float>& x) {
        // CUDA: each thread handles one element
        for (auto& v : x)
            v = std::max(0.0f, v);
    }

    // ReLU backward: gradient is 1 if x > 0, else 0
    static std::vector<float> reluGrad(const std::vector<float>& x,
                                        const std::vector<float>& grad) {
        std::vector<float> result(x.size());
        for (size_t i = 0; i < x.size(); i++)
            result[i] = (x[i] > 0) ? grad[i] : 0.0f;
        return result;
    }

    // Sigmoid: f(x) = 1 / (1 + e^(-x))
    static void sigmoid(std::vector<float>& x) {
        for (auto& v : x)
            v = 1.0f / (1.0f + std::exp(-v));
    }

    // Tanh
    static void tanh_act(std::vector<float>& x) {
        for (auto& v : x)
            v = std::tanh(v);
    }

    // GELU: Gaussian Error Linear Unit (used in transformers)
    // Approximation: 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))
    static void gelu(std::vector<float>& x) {
        const float sqrt_2_over_pi = 0.7978845608f;
        const float coeff = 0.044715f;
        for (auto& v : x) {
            float cube = v * v * v;
            float inner = sqrt_2_over_pi * (v + coeff * cube);
            v = 0.5f * v * (1.0f + std::tanh(inner));
        }
    }

    // Leaky ReLU
    static void leakyRelu(std::vector<float>& x, float alpha=0.01f) {
        for (auto& v : x)
            v = v > 0 ? v : alpha * v;
    }

    static void test() {
        std::cout << "\n[Activations] Testing activation functions:\n";
        std::vector<float> x = {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f};

        auto relu_x = x;
        relu(relu_x);
        std::cout << "  ReLU: ";
        for (auto v : relu_x) std::cout << std::setw(7) << std::setprecision(3) << v;

        auto sig_x = x;
        sigmoid(sig_x);
        std::cout << "\n  Sigmoid: ";
        for (auto v : sig_x) std::cout << std::setw(7) << std::setprecision(3) << v;

        auto gelu_x = x;
        gelu(gelu_x);
        std::cout << "\n  GELU: ";
        for (auto v : gelu_x) std::cout << std::setw(7) << std::setprecision(3) << v;
        std::cout << "\n";
    }
};

// ============================================================
// SECTION 5: SOFTMAX WITH NUMERICAL STABILITY
// ============================================================

class SoftmaxKernel {
public:
    // Numerically stable softmax
    // Key trick: subtract max before exp to prevent overflow
    static void softmax(std::vector<float>& x) {
        // Step 1: Find max (parallel reduction in CUDA)
        float maxVal = *std::max_element(x.begin(), x.end());

        // Step 2: Subtract max and compute exp
        float sumExp = 0.0f;
        for (auto& v : x) {
            v = std::exp(v - maxVal);
            sumExp += v;
        }

        // Step 3: Normalize
        for (auto& v : x) v /= sumExp;
    }

    // Batched softmax (one per row)
    static Matrix softmaxBatched(Matrix& input) {
        Matrix output(input.rows, input.cols);
        for (int i = 0; i < input.rows; i++) {
            std::vector<float> row(input.cols);
            for (int j = 0; j < input.cols; j++)
                row[j] = input(i, j);
            softmax(row);
            for (int j = 0; j < input.cols; j++)
                output(i, j) = row[j];
        }
        return output;
    }

    // Log softmax (numerically stable)
    static std::vector<float> logSoftmax(std::vector<float> x) {
        float maxVal = *std::max_element(x.begin(), x.end());
        float sumExp = 0.0f;
        for (auto& v : x) sumExp += std::exp(v - maxVal);
        float logSum = std::log(sumExp) + maxVal;
        for (auto& v : x) v = v - logSum;
        return x;
    }

    static void test() {
        std::cout << "\n[Softmax] Testing:\n";
        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f, 1.0f};
        std::cout << "  Input:  ";
        for (auto v : logits) std::cout << std::setw(6) << v;

        softmax(logits);
        std::cout << "\n  Output: ";
        float sum = 0;
        for (auto v : logits) { std::cout << std::setw(8) << std::setprecision(4) << v; sum += v; }
        std::cout << "\n  Sum (should be 1.0): " << sum << "\n";
    }
};

// ============================================================
// SECTION 6: PARALLEL REDUCTION KERNELS
// ============================================================

class ReductionKernel {
public:
    // Tree reduction (simulates CUDA warp reduction)
    // In CUDA: uses __shfl_down_sync for warp-level reduction
    static float sum(const std::vector<float>& data) {
        if (data.empty()) return 0.0f;

        // Simulate parallel reduction tree
        std::vector<float> temp = data;
        int n = temp.size();

        // Pad to power of 2
        int padded = 1;
        while (padded < n) padded *= 2;
        temp.resize(padded, 0.0f);

        // Tree reduction (each step halves active threads)
        for (int stride = padded/2; stride > 0; stride /= 2) {
            for (int i = 0; i < stride; i++) {
                temp[i] += temp[i + stride];
            }
        }
        return temp[0];
    }

    static float max_reduce(const std::vector<float>& data) {
        if (data.empty()) return 0.0f;
        std::vector<float> temp = data;
        int padded = 1;
        while (padded < (int)temp.size()) padded *= 2;
        temp.resize(padded, -std::numeric_limits<float>::infinity());

        for (int stride = padded/2; stride > 0; stride /= 2)
            for (int i = 0; i < stride; i++)
                temp[i] = std::max(temp[i], temp[i + stride]);

        return temp[0];
    }

    static float mean(const std::vector<float>& data) {
        return sum(data) / data.size();
    }

    static float variance(const std::vector<float>& data) {
        float mu = mean(data);
        std::vector<float> sq(data.size());
        for (size_t i = 0; i < data.size(); i++)
            sq[i] = (data[i] - mu) * (data[i] - mu);
        return mean(sq);
    }

    static void test() {
        std::cout << "\n[Reduction] Testing parallel reductions:\n";
        std::vector<float> data = {1,2,3,4,5,6,7,8};
        std::cout << "  Data: {1,2,3,4,5,6,7,8}\n";
        std::cout << "  Sum:      " << sum(data) << " (expected 36)\n";
        std::cout << "  Max:      " << max_reduce(data) << " (expected 8)\n";
        std::cout << "  Mean:     " << mean(data) << " (expected 4.5)\n";
        std::cout << "  Variance: " << variance(data) << "\n";
    }
};

// ============================================================
// SECTION 7: BATCH NORMALIZATION
// ============================================================

class BatchNormKernel {
public:
    struct BatchNormParams {
        std::vector<float> gamma;  // scale
        std::vector<float> beta;   // shift
        float eps = 1e-5f;

        BatchNormParams(int features)
            : gamma(features, 1.0f), beta(features, 0.0f) {}
    };

    // Forward pass: normalize across batch dimension
    static Matrix forward(const Matrix& input,
                          const BatchNormParams& params,
                          bool training = true) {
        int N = input.rows;  // batch size
        int C = input.cols;  // features
        Matrix output(N, C);

        for (int c = 0; c < C; c++) {
            // Compute mean and variance across batch
            float mean = 0.0f;
            for (int n = 0; n < N; n++) mean += input(n, c);
            mean /= N;

            float var = 0.0f;
            for (int n = 0; n < N; n++) {
                float diff = input(n, c) - mean;
                var += diff * diff;
            }
            var /= N;

            // Normalize
            float std_inv = 1.0f / std::sqrt(var + params.eps);
            for (int n = 0; n < N; n++) {
                float normalized = (input(n, c) - mean) * std_inv;
                output(n, c) = params.gamma[c] * normalized + params.beta[c];
            }
        }
        return output;
    }

    static void test() {
        std::cout << "\n[BatchNorm] Testing:\n";
        Matrix input(4, 3);
        input.randomFill(0, 10);
        input.print("  Input");

        BatchNormParams params(3);
        auto output = forward(input, params);
        output.print("  Output (normalized)");

        // Verify: mean ≈ 0, std ≈ 1 per feature
        std::cout << "  Feature stats after BN:\n";
        for (int c = 0; c < 3; c++) {
            float mean = 0, var = 0;
            for (int n = 0; n < 4; n++) mean += output(n, c);
            mean /= 4;
            for (int n = 0; n < 4; n++) var += (output(n,c)-mean)*(output(n,c)-mean);
            var /= 4;
            std::cout << "    Feature " << c << ": mean=" << mean
                      << " std=" << std::sqrt(var) << "\n";
        }
    }
};

// ============================================================
// SECTION 8: 1D CONVOLUTION
// ============================================================

class ConvKernel {
public:
    // 1D convolution: output[i] = sum(input[i+k] * kernel[k])
    static std::vector<float> conv1d(const std::vector<float>& input,
                                      const std::vector<float>& kernel,
                                      int stride=1, int padding=0) {
        int n = input.size();
        int k = kernel.size();
        int outSize = (n + 2*padding - k) / stride + 1;

        std::vector<float> padded(n + 2*padding, 0.0f);
        for (int i = 0; i < n; i++) padded[i + padding] = input[i];

        std::vector<float> output(outSize, 0.0f);

        // Simulate CUDA: each output element computed by one thread
        for (int i = 0; i < outSize; i++) {
            float sum = 0.0f;
            for (int j = 0; j < k; j++) {
                sum += padded[i * stride + j] * kernel[j];
            }
            output[i] = sum;
        }
        return output;
    }

    // 2D convolution (used in CNNs)
    static Matrix conv2d(const Matrix& input,
                          const Matrix& kernel,
                          int stride=1, int padding=0) {
        int H = input.rows, W = input.cols;
        int KH = kernel.rows, KW = kernel.cols;
        int OH = (H + 2*padding - KH) / stride + 1;
        int OW = (W + 2*padding - KW) / stride + 1;

        Matrix output(OH, OW, 0.0f);

        for (int oh = 0; oh < OH; oh++) {
            for (int ow = 0; ow < OW; ow++) {
                float sum = 0.0f;
                for (int kh = 0; kh < KH; kh++) {
                    for (int kw = 0; kw < KW; kw++) {
                        int ih = oh * stride - padding + kh;
                        int iw = ow * stride - padding + kw;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                            sum += input(ih, iw) * kernel(kh, kw);
                    }
                }
                output(oh, ow) = sum;
            }
        }
        return output;
    }

    static void test() {
        std::cout << "\n[Conv1D] Testing:\n";
        std::vector<float> signal = {1,2,3,4,5,6,7,8};
        std::vector<float> kernel = {0.25f, 0.5f, 0.25f}; // smoothing filter

        auto result = conv1d(signal, kernel, 1, 1);
        std::cout << "  Signal: {1,2,3,4,5,6,7,8}\n";
        std::cout << "  Kernel: {0.25, 0.5, 0.25}\n";
        std::cout << "  Output: {";
        for (size_t i = 0; i < result.size(); i++) {
            std::cout << std::setprecision(2) << result[i];
            if (i < result.size()-1) std::cout << ", ";
        }
        std::cout << "}\n";

        std::cout << "\n[Conv2D] Testing:\n";
        Matrix img(5, 5);
        img.randomFill(0, 5);

        Matrix sobel(3, 3);  // Sobel edge detection
        sobel(0,0)=-1; sobel(0,1)=0; sobel(0,2)=1;
        sobel(1,0)=-2; sobel(1,1)=0; sobel(1,2)=2;
        sobel(2,0)=-1; sobel(2,1)=0; sobel(2,2)=1;

        auto edges = conv2d(img, sobel, 1, 1);
        img.print("  Input Image");
        edges.print("  After Sobel Filter");
    }
};

// ============================================================
// SECTION 9: LAYER NORMALIZATION
// ============================================================

class LayerNormKernel {
public:
    // Normalize across feature dimension (used in Transformers)
    static std::vector<float> forward(const std::vector<float>& input,
                                       const std::vector<float>& gamma,
                                       const std::vector<float>& beta,
                                       float eps=1e-5f) {
        int n = input.size();
        float mean = 0.0f;
        for (auto v : input) mean += v;
        mean /= n;

        float var = 0.0f;
        for (auto v : input) var += (v - mean) * (v - mean);
        var /= n;

        float std_inv = 1.0f / std::sqrt(var + eps);
        std::vector<float> output(n);
        for (int i = 0; i < n; i++)
            output[i] = gamma[i] * (input[i] - mean) * std_inv + beta[i];

        return output;
    }

    static void test() {
        std::cout << "\n[LayerNorm] Testing:\n";
        std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> gamma(4, 1.0f);
        std::vector<float> beta(4, 0.0f);

        auto out = forward(x, gamma, beta);
        std::cout << "  Input:  {1, 2, 3, 4}\n";
        std::cout << "  Output: {";
        for (size_t i = 0; i < out.size(); i++) {
            std::cout << std::setprecision(4) << out[i];
            if (i < out.size()-1) std::cout << ", ";
        }
        std::cout << "}\n";
        float sum = 0;
        for (auto v : out) sum += v;
        std::cout << "  Sum (should ≈ 0): " << sum << "\n";
    }
};

// ============================================================
// SECTION 10: SIMPLE NEURAL NETWORK FORWARD PASS
// ============================================================

class NeuralNetwork {
private:
    struct Layer {
        Matrix weights;
        std::vector<float> bias;
        std::string activation;

        Layer(int in, int out, const std::string& act="relu")
            : weights(in, out), bias(out, 0.0f), activation(act) {
            weights.randomFill(-0.5f, 0.5f);
        }
    };

    std::vector<Layer> layers;

public:
    void addLayer(int in, int out, const std::string& act="relu") {
        layers.emplace_back(in, out, act);
    }

    Matrix forward(const Matrix& input) {
        Matrix current = input;

        for (auto& layer : layers) {
            // Linear transform: output = current * weights + bias
            Matrix output = GEMMKernel::tiled(current, layer.weights);

            // Add bias (broadcast)
            for (int i = 0; i < output.rows; i++)
                for (int j = 0; j < output.cols; j++)
                    output(i,j) += layer.bias[j];

            // Apply activation
            if (layer.activation == "relu") {
                ActivationKernels::relu(output.data);
            } else if (layer.activation == "sigmoid") {
                ActivationKernels::sigmoid(output.data);
            } else if (layer.activation == "softmax") {
                output = SoftmaxKernel::softmaxBatched(output);
            } else if (layer.activation == "gelu") {
                ActivationKernels::gelu(output.data);
            }

            current = output;
        }
        return current;
    }

    void test(int batchSize = 4) {
        std::cout << "\n[Neural Network] Forward pass test:\n";
        std::cout << "  Architecture: 8 → 16 (relu) → 8 (relu) → 4 (softmax)\n";
        std::cout << "  Batch size: " << batchSize << "\n";

        Matrix input(batchSize, 8);
        input.randomFill();
        input.print("  Input");

        auto output = forward(input);
        output.print("  Output");

        // Verify: each row sums to 1 (softmax property)
        std::cout << "  Row sums (should all be ≈ 1.0):\n  ";
        for (int i = 0; i < output.rows; i++) {
            float sum = 0;
            for (int j = 0; j < output.cols; j++) sum += output(i,j);
            std::cout << std::setprecision(6) << sum << " ";
        }
        std::cout << "\n";
    }
};

// ============================================================
// MAIN
// ============================================================

int main() {
    std::cout << "GPU ML KERNELS SIMULATOR\n";
    std::cout << "CUDA-style implementations on CPU\n";
    std::cout << std::string(60, '=') << "\n";

    // Test all kernels
    ActivationKernels::test();
    SoftmaxKernel::test();
    ReductionKernel::test();
    BatchNormKernel::test();
    ConvKernel::test();
    LayerNormKernel::test();

    // GEMM benchmarks
    std::cout << "\n[GEMM] Testing matrix multiplication:\n";
    GEMMKernel::benchmark(64, 64, 64);
    GEMMKernel::benchmark(128, 128, 128);

    // Full neural network
    NeuralNetwork nn;
    nn.addLayer(8, 16, "relu");
    nn.addLayer(16, 8, "relu");
    nn.addLayer(8, 4, "softmax");
    nn.test(4);

    std::cout << "\n[Done] All ML kernels tested!\n";
    std::cout << "These kernels map directly to CUDA implementations\n";
    std::cout << "on NVIDIA GPUs using the same algorithmic patterns.\n";

    return 0;
}
