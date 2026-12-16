// BF16 linear layer for few rows: out[m, n] = bf16(sum_k x[m, k] * w[n, k]), fp32 accumulation. It serves thin
// weights at the small M of decode and verify steps, such as the GDN layers' in_proj_ba (N = 96, K = 5,120 on
// Qwen3.8-27B). There cuBLAS is 7x slower at 2-4 rows than at 1 or 8 rows (RTX 5090: 29.8 us per call against 4.1
// and 4.9); an MTP verify window at batch 1 is 4 rows. cuBLAS keeps every other M.
//
// One CTA per weight row. Its threads split K in chunks of 8 elements, with 16-byte loads of the weight row and of
// each input row. So every load of the row is in flight at once. Each thread accumulates its chunks per input row with
// fp32 FMAs in k order. The CTA then sums the threads: warp sums first, then the warps in order. Each output is
// computed the same way at any M up to kMaxRows, so a row's result does not depend on the batch.
//
// Programmatic dependent launch (PDL, common.cuh): the kernel waits for its predecessor first, then lets the next
// kernel launch. The launcher adds the attribute while the library's flag is on (the runner's `dev.runner.cuda.pdl`).
#include "common.cuh"

namespace {

constexpr int kThreads = 128;
constexpr int kMaxRows = 8;

__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 t = __bfloat1622float2(p[j]);
    f[2 * j] = t.x;
    f[2 * j + 1] = t.y;
  }
}

template <int MT>
__global__ void __launch_bounds__(kThreads) linear_small_kernel(const bf16* __restrict__ x, int64_t xs,
                                                               const bf16* __restrict__ w, int64_t ws,
                                                               bf16* __restrict__ out, int64_t os, int M, int K) {
  lmk_pdl_wait();  // PDL: wait for the predecessor (common.cuh)
  lmk_pdl_trigger();
  __shared__ float red[MT][kThreads / 32];
  const int n = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float acc[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
  const bf16* wr = w + (int64_t)n * ws;
#pragma unroll 4
  for (int k = threadIdx.x * 8; k < K; k += kThreads * 8) {
    float wf[8];
    bf16x8(__ldg(reinterpret_cast<const uint4*>(wr + k)), wf);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (i < M) {
        float xf[8];
        bf16x8(__ldg(reinterpret_cast<const uint4*>(x + (int64_t)i * xs + k)), xf);
        float s = acc[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(xf[j], wf[j], s);
        acc[i] = s;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const float v = warp_sum(acc[i]);
    if (lane == 0) red[i][warp] = v;
  }
  __syncthreads();
  if (threadIdx.x < M) {
    const int i = threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < kThreads / 32; ++j) s += red[i][j];
    out[(int64_t)i * os + n] = f2bf(s);
  }
}

template <int MT>
int launch(const bf16* x, int64_t xs, const bf16* w, int64_t ws, bf16* out, int64_t os, int M, int N, int K,
           cudaStream_t stream) {
  return lmk_launch(linear_small_kernel<MT>, dim3(N), dim3(kThreads), 0, stream, x, xs, w, ws, out, os, M, K);
}

}  // namespace

// x [M, K] at row stride xs, w [N, K] at row stride ws (elements), out [M, N] at row stride os. Requires M <= 8,
// K, xs and ws multiples of 8, and 16-byte-aligned x and w. Returns -1 otherwise.
LMK_API int lmk_linear_small(const void* x, int64_t xs, const void* w, int64_t ws, void* out, int64_t os, int M, int N,
                             int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0) return 0;
  if (M > kMaxRows || K % 8 || xs % 8 || ws % 8 || ((uintptr_t)x & 15) || ((uintptr_t)w & 15)) return -1;
  const bf16* xp = (const bf16*)x;
  const bf16* wp = (const bf16*)w;
  bf16* op = (bf16*)out;
  if (M <= 1) return launch<1>(xp, xs, wp, ws, op, os, M, N, K, stream);
  if (M <= 2) return launch<2>(xp, xs, wp, ws, op, os, M, N, K, stream);
  if (M <= 4) return launch<4>(xp, xs, wp, ws, op, os, M, N, K, stream);
  return launch<8>(xp, xs, wp, ws, op, os, M, N, K, stream);
}

// BF16 linear layer whose row bits do not depend on M (batch invariance). It serves the GDN layers' in_proj_ba, also
// in Qwen3.8's FP8 checkpoints: out[m, n] = bf16(sum_k x[m, k] * w[n, k]) on tensor cores (mma.sync m16n8k16, fp32
// accumulation). K splits into S slices of K / S, with S = 8, 4, 2 or 1. S is the largest value that keeps whole
// 64-element stages, so it depends on K alone. A CTA computes a 32-row by 32-output tile over one slice, in
// 64-element stages.
// x and w go through shared memory, double-buffered with cp.async; rows and outputs past the matrix are zero-filled.
// Each of the 4 warps computes a 16 x 16 quarter of the tile, its k-steps in order. The CTA writes the tile's fp32
// partial sums. A second kernel adds each output's S partials in slice order and rounds once. A row's result depends
// on its own inputs, the weight and K only: not on M, on its tile, or on its place in the tile.
namespace {

constexpr int kRowsT = 32;  // rows and outputs per tile
constexpr int kStage = 64;  // K elements per stage
constexpr int kChunks = kStage / 8;  // 16-byte chunks per stage row

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Byte offset of 16-byte chunk c of row r in a [32][kChunks] stage, XOR-swizzled by r % 8.
__device__ __forceinline__ int swz8(int r, int c) { return (r * kChunks + (c ^ (r & 7))) * 16; }

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid (row tiles, output tiles, S); part is fp32 [S, M, N].
__global__ void __launch_bounds__(128) linear_rows_kernel(const bf16* __restrict__ x, int64_t xs,
                                                          const bf16* __restrict__ w, int64_t ws,
                                                          float* __restrict__ part, int M, int N, int slice) {
  lmk_pdl_wait();  // PDL: wait for the predecessor (common.cuh)
  lmk_pdl_trigger();
  __shared__ alignas(128) unsigned char sx[2][kRowsT * kStage * 2];
  __shared__ alignas(128) unsigned char sw[2][kRowsT * kStage * 2];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m0 = blockIdx.x * kRowsT, n0 = blockIdx.y * kRowsT, k0 = blockIdx.z * slice;
  const int stages = slice / kStage;
  auto load = [&](int st, int buf) {
    const int kb = k0 + st * kStage;
    for (int c = tid; c < 2 * kRowsT * kChunks; c += 128) {
      const int which = c / (kRowsT * kChunks), r = (c / kChunks) % kRowsT, ch = c % kChunks;
      if (which == 0) {
        const bool ok = m0 + r < M;
        cp16(smem_addr(sx[buf] + swz8(r, ch)), ok ? x + (int64_t)(m0 + r) * xs + kb + ch * 8 : x, ok);
      } else {
        const bool ok = n0 + r < N;
        cp16(smem_addr(sw[buf] + swz8(r, ch)), ok ? w + (int64_t)(n0 + r) * ws + kb + ch * 8 : w, ok);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  const int wr = 16 * (warp >> 1), wn = 16 * (warp & 1);  // this warp's quarter of the tile
  float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  load(0, 0);
  for (int st = 0; st < stages; ++st) {
    const int buf = st & 1;
    if (st + 1 < stages) {
      load(st + 1, buf ^ 1);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kStage / 16; ++kk) {  // k-steps in order
      uint32_t a[4], b[4];
      ldsm4(smem_addr(sx[buf] + swz8(wr + (lane & 7) + 8 * ((lane >> 3) & 1), 2 * kk + (lane >> 4))), a);
      ldsm4(smem_addr(sw[buf] + swz8(wn + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1))), b);
      mma16816(c[0], a, b[0], b[1]);
      mma16816(c[1], a, b[2], b[3]);
    }
    __syncthreads();  // the next iteration reloads this buffer
  }
  const int g = lane >> 2, t4 = lane & 3;
  float* dst = part + (int64_t)blockIdx.z * M * N;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int m = m0 + wr + g + 8 * (e >> 1), n = n0 + wn + 8 * j + 2 * t4 + (e & 1);
      if (m < M && n < N) dst[(int64_t)m * N + n] = c[j][e];
    }
  }
}

// out[m, n] = bf16(part[0][m][n] + part[1][m][n] + ... + part[S - 1][m][n]), added in slice order.
__global__ void linear_rows_sum_kernel(const float* __restrict__ part, bf16* __restrict__ out, int64_t os, int M,
                                       int N, int S) {
  lmk_pdl_wait();  // PDL: wait for the predecessor (common.cuh)
  lmk_pdl_trigger();
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N;
  if (i >= mn) return;
  float s = 0.0f;
  for (int j = 0; j < S; ++j) s += part[j * mn + i];
  out[(i / N) * os + i % N] = f2bf(s);
}

}  // namespace

// x [M, K] at row stride xs, w [N, K] at row stride ws (elements), out [M, N] at row stride os. part is fp32
// [S, M, N] scratch. S must be the largest of 8, 4, 2 or 1 that divides K into whole 64-element stages. Returns -1
// for another S, a K that is not a multiple of 64, or unaligned rows.
LMK_API int lmk_linear_rows(const void* x, int64_t xs, const void* w, int64_t ws, void* out, int64_t os, void* part,
                            int M, int N, int K, int S, cudaStream_t stream) {
  if (M <= 0 || N <= 0) return 0;
  int want = 8;
  while (want > 1 && K % (want * kStage)) want >>= 1;
  if (K <= 0 || K % kStage || S != want || xs % 8 || ws % 8 || ((uintptr_t)x & 15) || ((uintptr_t)w & 15)) return -1;
  const int st = lmk_launch(linear_rows_kernel, dim3((M + kRowsT - 1) / kRowsT, (N + kRowsT - 1) / kRowsT, S),
                            dim3(128), 0, stream, (const bf16*)x, xs, (const bf16*)w, ws, (float*)part, M, N, K / S);
  if (st) return st;
  const int64_t mn = (int64_t)M * N;
  return lmk_launch(linear_rows_sum_kernel, dim3((unsigned)((mn + 255) / 256)), dim3(256), 0, stream,
                    (const float*)part, (bf16*)out, os, M, N, S);
}

// BF16 GEMM whose every output has the same bits at any M and N (the LM head under batch invariance: both grammar-aware
// heads, `ops.invariant_gemm`; docs/architecture.md, "Batch invariance"). Each output is summed by one warp, in one
// order: the mma.sync m16n8k16 instructions j = 0, 1, ..., K / 16 - 1 take k = 16j to 16j + 15 in
// `linear_rows_kernel`'s fragment slots (the same swizzled 64-element stages and ldmatrix addresses); each pair of
// instructions j = 2p, 2p + 1 sums into a register started at zero, and an IEEE fp32 add (round to nearest) adds that
// partial into the output's running sum, started at zero; the sum is rounded to BF16 once. No K split, no sum across
// warps or CTAs: an output's bits depend on its row of x, its row of w and K alone. The pairs' adds round to nearest;
// on the GPUs measured an MMA's own accumulation does not, so more outputs are the exact sum rounded once than with one
// chain of MMAs over K (tests/kernels/test_invariant_gemm_gpu.py). The tile shapes (`kVariants`: rows and outputs a
// CTA, a warp, pipeline stages) change with M and N; they change which CTA and warp compute an output, never its
// arithmetic.
// x and w stream through shared memory with cp.async, ST stages deep; rows and outputs past the matrix are zero-filled
// and never stored. The grid is 1-D, M tiles fastest, so the CTAs that read one weight tile run together.
// The epilogue (EPI) stores the BF16 output (kBf16), or the head's fp32 logits from it in place of torch's ops after
// the GEMM: the BF16 value widened (kWiden), or Gemma 4's BF16 softcap `tanh(y / cap) * cap` first (kSoftcap), op by
// op as torch rounds it: the division by a host scalar as a product with its reciprocal (taken in fp64, rounded to
// fp32), then IEEE tanhf and the product, each rounded to BF16 (no fast math: build.py). tests/kernels/test_invariant_gemm_gpu.py checks every BF16
// value against torch's ops.
namespace {

enum { kBf16 = 0, kWiden = 1, kSoftcap = 2 };

template <int BM, int BN, int WM, int WN, int ST>
struct GemmTile {
  static constexpr int kWarpsN = BN / WN, kThreads = (BM / WM) * kWarpsN * 32;
  static constexpr int kMI = WM / 16, kNI = WN / 16;  // a warp's 16-row A fragments, 16-output B fragment pairs
  static constexpr int kXBytes = BM * kStage * 2, kWBytes = BN * kStage * 2, kSmem = ST * (kXBytes + kWBytes);
  static_assert(BM % WM == 0 && BN % WN == 0 && WM % 16 == 0 && WN % 16 == 0 && ST >= 2, "tile shape");
  static_assert(kSmem <= 99 * 1024, "shared memory a block (SM 12.0's opt-in limit)");
};

// The epilogue's value of one output: its BF16 rounding, and with kSoftcap torch's ops on it, widened.
template <int EPI>
__device__ __forceinline__ float head_value(bf16 r, float cap, float inv_cap) {
  float v = bf2f(r);
  if (EPI == kSoftcap) {
    v = bf2f(f2bf(fmul(v, inv_cap)));  // torch: y / cap, with cap a host scalar, is y * fp32(1 / cap) in fp32
    v = bf2f(f2bf(tanhf(v)));
    v = bf2f(f2bf(fmul(v, cap)));
  }
  return v;
}

template <int BM, int BN, int WM, int WN, int ST, int EPI>
__global__ void __launch_bounds__(GemmTile<BM, BN, WM, WN, ST>::kThreads)
    invariant_gemm_kernel(const bf16* __restrict__ x, int64_t xs, const bf16* __restrict__ w, int64_t ws,
                          void* __restrict__ out, int64_t os, int M, int N, int K, int m_tiles, int paired, float cap,
                          float inv_cap) {
  lmk_pdl_wait();  // PDL: wait for the predecessor (common.cuh); the sparse head's weight rows are a gather's output
  lmk_pdl_trigger();
  using T = GemmTile<BM, BN, WM, WN, ST>;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m0 = (int)(blockIdx.x % m_tiles) * BM, n0 = (int)(blockIdx.x / m_tiles) * BN;
  const int stages = K / kStage;
  auto load = [&](int st, int buf) {
    unsigned char* sx = smem + buf * (T::kXBytes + T::kWBytes);
    unsigned char* sw = sx + T::kXBytes;
    const int kb = st * kStage;
#pragma unroll
    for (int i = 0; i < (BM * kChunks + T::kThreads - 1) / T::kThreads; ++i) {
      const int c = tid + i * T::kThreads, r = c / kChunks, ch = c % kChunks;
      if (c < BM * kChunks) {
        const bool ok = m0 + r < M;
        cp16(smem_addr(sx + swz8(r, ch)), ok ? x + (int64_t)(m0 + r) * xs + kb + ch * 8 : x, ok);
      }
    }
#pragma unroll
    for (int i = 0; i < (BN * kChunks + T::kThreads - 1) / T::kThreads; ++i) {
      const int c = tid + i * T::kThreads, r = c / kChunks, ch = c % kChunks;
      if (c < BN * kChunks) {
        const bool ok = n0 + r < N;
        cp16(smem_addr(sw + swz8(r, ch)), ok ? w + (int64_t)(n0 + r) * ws + kb + ch * 8 : w, ok);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {  // the first ST - 1 stages in flight (an empty group past K)
    if (s < stages) load(s, s);
    asm volatile("cp.async.commit_group;\n" ::);
  }
  const int wm = (warp / T::kWarpsN) * WM, wn = (warp % T::kWarpsN) * WN;  // this warp's part of the tile
  float acc[T::kMI][2 * T::kNI][4];
#pragma unroll
  for (int i = 0; i < T::kMI; ++i)
#pragma unroll
    for (int j = 0; j < 2 * T::kNI; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
  for (int st = 0; st < stages; ++st) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");  // stage st has landed
    __syncthreads();  // ... for every thread, and every warp is done with the buffer the next load refills
    if (st + ST - 1 < stages) load(st + ST - 1, (st + ST - 1) % ST);
    asm volatile("cp.async.commit_group;\n" ::);
    const unsigned char* sx = smem + (st % ST) * (T::kXBytes + T::kWBytes);
    const unsigned char* sw = sx + T::kXBytes;
#pragma unroll
    for (int kp = 0; kp < kStage / 32; ++kp) {  // instructions j = 4 st + 2 kp and j + 1
      uint32_t a[2][T::kMI][4], b[2][T::kNI][4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kk = 2 * kp + h;
#pragma unroll
        for (int i = 0; i < T::kMI; ++i)
          ldsm4(smem_addr(sx + swz8(wm + 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), 2 * kk + (lane >> 4))), a[h][i]);
#pragma unroll
        for (int j = 0; j < T::kNI; ++j)
          ldsm4(smem_addr(sw + swz8(wn + 16 * j + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1))), b[h][j]);
      }
#pragma unroll
      for (int i = 0; i < T::kMI; ++i)
#pragma unroll
        for (int j = 0; j < T::kNI; ++j) {  // the pair into a partial from zero, then one IEEE add into the sum
          float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
          mma16816(t0, a[0][i], b[0][j][0], b[0][j][1]);
          mma16816(t1, a[0][i], b[0][j][2], b[0][j][3]);
          mma16816(t0, a[1][i], b[1][j][0], b[1][j][1]);
          mma16816(t1, a[1][i], b[1][j][2], b[1][j][3]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            acc[i][2 * j][e] = __fadd_rn(acc[i][2 * j][e], t0[e]);
            acc[i][2 * j + 1][e] = __fadd_rn(acc[i][2 * j + 1][e], t1[e]);
          }
        }
    }
  }
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int i = 0; i < T::kMI; ++i)
#pragma unroll
    for (int j = 0; j < 2 * T::kNI; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = m0 + wm + 16 * i + g + 8 * h, n = n0 + wn + 8 * j + 2 * t4;
        if (m >= M) continue;
        const bf16 v0 = f2bf(acc[i][j][2 * h]), v1 = f2bf(acc[i][j][2 * h + 1]);
        if (EPI == kBf16) {
          bf16* o = (bf16*)out + (int64_t)m * os + n;
          if (paired && n + 1 < N) {
            *reinterpret_cast<__nv_bfloat162*>(o) = __halves2bfloat162(v0, v1);
          } else {
            if (n < N) o[0] = v0;
            if (n + 1 < N) o[1] = v1;
          }
        } else {
          const float f0 = head_value<EPI>(v0, cap, inv_cap), f1 = head_value<EPI>(v1, cap, inv_cap);
          float* o = (float*)out + (int64_t)m * os + n;
          if (paired && n + 1 < N) {
            *reinterpret_cast<float2*>(o) = make_float2(f0, f1);
          } else {
            if (n < N) o[0] = f0;
            if (n + 1 < N) o[1] = f1;
          }
        }
      }
}

template <int BM, int BN, int WM, int WN, int ST, int EPI>
int invariant_gemm_launch(const bf16* x, int64_t xs, const bf16* w, int64_t ws, void* out, int64_t os, int M, int N,
                          int K, float cap, float inv_cap, cudaStream_t stream) {
  using T = GemmTile<BM, BN, WM, WN, ST>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(invariant_gemm_kernel<BM, BN, WM, WN, ST, EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         T::kSmem);
    init = true;
  }
  const int m_tiles = (M + BM - 1) / BM;
  const int64_t tiles = (int64_t)m_tiles * ((N + BN - 1) / BN);
  if (tiles > 0x7fffffff) return -1;
  const int bytes = EPI == kBf16 ? 2 : 4;  // two outputs a store: an even row stride, an aligned output
  const int paired = os % 2 == 0 && ((uintptr_t)out % (2 * bytes)) == 0;
  return lmk_launch(invariant_gemm_kernel<BM, BN, WM, WN, ST, EPI>, dim3((unsigned)tiles), dim3(T::kThreads),
                    T::kSmem, stream, x, xs, w, ws, out, os, M, N, K, m_tiles, paired, cap, inv_cap);
}

using InvariantGemm = int (*)(const bf16*, int64_t, const bf16*, int64_t, void*, int64_t, int, int, int, float, float,
                              cudaStream_t);
#define LMK_TILE(BM, BN, WM, WN, ST)                                                                \
  {invariant_gemm_launch<BM, BN, WM, WN, ST, kBf16>, invariant_gemm_launch<BM, BN, WM, WN, ST, kWiden>, \
   invariant_gemm_launch<BM, BN, WM, WN, ST, kSoftcap>}
// The tile shapes (`ops.INVARIANT_GEMM_VARIANTS`): <rows, outputs> a CTA, <rows, outputs> a warp, stages; each with
// the three epilogues.
constexpr InvariantGemm kVariants[][3] = {
    LMK_TILE(16, 64, 16, 16, 4),    // 0: few rows, narrow N (4 warps, 40 KB)
    LMK_TILE(16, 128, 16, 32, 4),   // 1: few rows (4 warps, 72 KB)
    LMK_TILE(64, 64, 32, 32, 4),    // 2: (4 warps, 64 KB)
    LMK_TILE(64, 128, 32, 64, 3),   // 3: (4 warps, 72 KB)
    LMK_TILE(128, 128, 64, 32, 3),  // 4: many rows (8 warps, 96 KB)
    LMK_TILE(128, 256, 64, 64, 2),  // 5: many rows, wide N (8 warps, 96 KB)
};
#undef LMK_TILE
constexpr int kNumVariants = (int)(sizeof(kVariants) / sizeof(kVariants[0]));

int sm_count() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) !=
                                                  cudaSuccess || n <= 0)
      n = 1;
  }
  return n;
}

// The tile shape for M and N, as timed on an RTX PRO 6000 (188 SMs). A head of a whole vocabulary (N at least 256
// outputs an SM) streams its weight at few rows, on many narrow CTAs, and is bound by the tensor cores at many. A
// narrower one, such as a gathered head, has few CTAs: the narrowest tiles longest. Any choice gives the same bits.
int choose_variant(int M, int N) {
  if ((int64_t)N >= 256 * (int64_t)sm_count()) return M <= 32 ? 0 : M <= 64 ? 2 : 5;
  return M <= 128 ? 0 : M <= 256 ? 1 : 2;
}

}  // namespace

// x [M, K] at row stride xs, w [N, K] at row stride ws (elements), out [M, N] at row stride os (elements: BF16 with
// `epilogue` 0, fp32 with 1, the widened output, and 2, Gemma 4's softcap of `cap` first, `inv_cap` its reciprocal
// taken in fp64 and rounded to fp32). Requires K a multiple of 64, xs and ws multiples of 8, and 16-byte-aligned x and w. `variant`: a tile
// shape (0 to `kNumVariants` - 1) or -1 for the choice by M and N. Returns -1 otherwise.
LMK_API int lmk_invariant_gemm(const void* x, int64_t xs, const void* w, int64_t ws, void* out, int64_t os, int M,
                               int N, int K, int variant, int epilogue, float cap, float inv_cap, cudaStream_t stream) {
  if (M <= 0 || N <= 0) return 0;
  if (K <= 0 || K % kStage || xs % 8 || ws % 8 || ((uintptr_t)x & 15) || ((uintptr_t)w & 15) || variant < -1 ||
      variant >= kNumVariants || epilogue < kBf16 || epilogue > kSoftcap)
    return -1;
  return kVariants[variant < 0 ? choose_variant(M, N) : variant][epilogue](
      (const bf16*)x, xs, (const bf16*)w, ws, out, os, M, N, K, cap, inv_cap, stream);
}
