#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += A[row*K+k] * B[k*N+col];
    C[row*N+col] = acc;
}

constexpr int TILE = 32;
__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y*TILE+ty, col = blockIdx.x*TILE+tx;
    float acc = 0.0f;
    int num_tiles = (K+TILE-1)/TILE;
    for (int t=0;t<num_tiles;++t) {
        int a_col=t*TILE+tx, b_row=t*TILE+ty;
        As[ty][tx] = (row<M && a_col<K) ? A[row*K+a_col] : 0.0f;
        Bs[ty][tx] = (b_row<K && col<N) ? B[b_row*N+col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k=0;k<TILE;++k) acc += As[ty][k]*Bs[k][tx];
        __syncthreads();
    }
    if (row<M && col<N) C[row*N+col]=acc;
}

constexpr int BM=64, BN=64, BK=16, TM=4;
__global__ void matmul_optimized_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                         float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    const int tx=threadIdx.x, ty=threadIdx.y;
    const int linear_tid = ty*BN+tx;
    const int num_threads = BN*(BM/TM);
    const int block_row0 = blockIdx.y*BM, block_col0 = blockIdx.x*BN;
    float acc[TM];
    #pragma unroll
    for (int i=0;i<TM;++i) acc[i]=0.0f;
    int num_k_tiles=(K+BK-1)/BK;
    for (int kt=0; kt<num_k_tiles; ++kt) {
        int k0=kt*BK;
        for (int idx=linear_tid; idx<BM*BK; idx+=num_threads) {
            int r=idx/BK, c=idx%BK;
            int g_row=block_row0+r, g_col=k0+c;
            As[r][c] = (g_row<M && g_col<K) ? A[g_row*K+g_col] : 0.0f;
        }
        for (int idx=linear_tid; idx<BK*BN; idx+=num_threads) {
            int r=idx/BN, c=idx%BN;
            int g_row=k0+r, g_col=block_col0+c;
            Bs[r][c] = (g_row<K && g_col<N) ? B[g_row*N+g_col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk=0; kk<BK; ++kk) {
            float b_val = Bs[kk][tx];
            #pragma unroll
            for (int i=0;i<TM;++i) {
                int r=ty*TM+i;
                acc[i] += As[r][kk]*b_val;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<TM;++i) {
        int g_row=block_row0+ty*TM+i, g_col=block_col0+tx;
        if (g_row<M && g_col<N) C[g_row*N+g_col]=acc[i];
    }
}

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while(0)

void cpu_matmul(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int M,int K,int N){
    for (int i=0;i<M;++i) for(int j=0;j<N;++j){ float acc=0; for(int k=0;k<K;++k) acc+=A[i*K+k]*B[k*N+j]; C[i*N+j]=acc; }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b){
    float m=0; for (size_t i=0;i<a.size();++i) m=std::max(m, std::fabs(a[i]-b[i])); return m;
}

int main(){
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.f,1.f);

    int sizes[] = {17, 63, 129, 256, 513, 1024};
    for (int n : sizes) {
        int M=n,K=n,N=n;
        std::vector<float> A(M*K), B(K*N), C_ref(M*N);
        for (auto& v: A) v=dist(rng);
        for (auto& v: B) v=dist(rng);
        cpu_matmul(A,B,C_ref,M,K,N);

        float *dA,*dB,*dC;
        CUDA_CHECK(cudaMalloc(&dA, A.size()*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB, B.size()*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC, C_ref.size()*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size()*sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> C_naive(M*N), C_tiled(M*N), C_opt(M*N);

        {
            dim3 block(16,16);
            dim3 grid((N+15)/16, (M+15)/16);
            matmul_naive_kernel<<<grid,block>>>(dA,dB,dC,M,K,N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(C_naive.data(), dC, C_naive.size()*sizeof(float), cudaMemcpyDeviceToHost));
        }
        {
            dim3 block(TILE,TILE);
            dim3 grid((N+TILE-1)/TILE, (M+TILE-1)/TILE);
            matmul_tiled_kernel<<<grid,block>>>(dA,dB,dC,M,K,N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(C_tiled.data(), dC, C_tiled.size()*sizeof(float), cudaMemcpyDeviceToHost));
        }
        {
            dim3 block(BN, BM/TM);
            dim3 grid((N+BN-1)/BN, (M+BM-1)/BM);
            matmul_optimized_kernel<<<grid,block>>>(dA,dB,dC,M,K,N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(C_opt.data(), dC, C_opt.size()*sizeof(float), cudaMemcpyDeviceToHost));
        }

        printf("N=%4d  naive_err=%.3e  tiled_err=%.3e  optimized_err=%.3e\n",
               n, max_abs_diff(C_ref,C_naive), max_abs_diff(C_ref,C_tiled), max_abs_diff(C_ref,C_opt));

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    return 0;
}
