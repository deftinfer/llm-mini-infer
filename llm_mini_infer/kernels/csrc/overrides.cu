// Draft overrides at the grammar's forced positions (runner/cuda/overrides.py; the keys and the hash:
// sched/forced_table.py): draft j's override for every sample row, in one launch, in place. The torch form
// (`DraftOverrides.apply_ref`) is the reference; every value is an int64 computed with the same wrapping arithmetic.
#include "common.cuh"

namespace {

constexpr int kMaxContext = 16;

// One thread a sample row c. Its key's tokens are the last n of [ctx[slot][0..n), y[r0 .. r0 + a], drafts[0 .. j)]
// (a: the row's accepted drafts, y the step's target samples from r0 = r_s0[row]); its hash
// gid · gmul + g_const + Σ t_i · pw[i]; PROBES slots from (h >> shift) & (cap − 1), or slot 0 alone when the row is
// gated (its first sample token unmasked, or grammar id 0). Where a slot holds the key, its token replaces the draft.
__global__ void draft_override_kernel(int64_t* __restrict__ drafts, int64_t drafts_stride, int j,
                                      const int64_t* __restrict__ ctx, const int64_t* __restrict__ c_row,
                                      const int64_t* __restrict__ c_slot, const int64_t* __restrict__ r_s0,
                                      const int64_t* __restrict__ s_mask, const int64_t* __restrict__ acc,
                                      const int64_t* __restrict__ y, int st, const int64_t* __restrict__ table,
                                      int64_t cap, int probes, int shift, const int64_t* __restrict__ pw,
                                      int64_t gmul, int64_t g_const, int n, unsigned long long* __restrict__ count,
                                      int cr) {
  lmk_pdl_wait();  // PDL: wait for the predecessor (common.cuh)
  lmk_pdl_trigger();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cr) return;
  const int64_t row = c_row[c], slot = c_slot[c];
  const int64_t r0 = r_s0[row];
  const int64_t* cx = ctx + slot * (n + 1);
  const int64_t gid = cx[n];
  const int64_t m = s_mask[min(r0, (int64_t)max(st - 1, 0))];
  const bool open = m >= 0 && gid != 0;  // not gated
  const int64_t a = acc[row];
  // The sequence [ctx (n), y_0 .. y_a (a + 1), drafts 0 .. j - 1 (j)]: its last n tokens, from index a + 1 + j
  unsigned long long h = (unsigned long long)gid * (unsigned long long)gmul + (unsigned long long)g_const;
  const int64_t from = a + 1 + j;
  for (int i = 0; i < n; ++i) {
    const int64_t q = from + i;
    int64_t t;
    if (q < n) {
      t = cx[q];
    } else if (q < n + a + 1) {
      t = y[min(r0 + (q - n), (int64_t)max(st - 1, 0))];
    } else {
      t = drafts[(q - n - a - 1) * drafts_stride + c];
    }
    h += (unsigned long long)t * (unsigned long long)pw[i];
  }
  const int64_t hk = (int64_t)h;
  const int64_t mask = open ? cap - 1 : 0;
  const int64_t base = hk >> shift;  // arithmetic, as torch's and numpy's on int64
  int64_t best = -1;
  for (int p = 0; p < probes; ++p) {
    const int64_t s = (base + p) & mask;
    const int64_t v = table[2 * s + 1];
    if (table[2 * s] == hk && v > best) best = v;
  }
  if (best >= 0) {
    int64_t* d = drafts + (int64_t)j * drafts_stride + c;
    const bool changed = *d != best;
    *d = best;
    atomicAdd(count, 1ULL);
    if (changed) atomicAdd(count + 1, 1ULL);
  }
}

}  // namespace

// drafts: int64 [k, drafts_stride] (step-major), draft j's row written in place; ctx int64 [slots, n + 1]; c_row,
// c_slot int64 [cr]; r_s0 int64 [rows]; s_mask, y int64 [>= st]; acc int64 [rows]; table int64 [cap, 2]; pw int64
// [n]; count int64 [2] (overridden, changed), added to.
LMK_API int lmk_draft_override(void* drafts, int64_t drafts_stride, int j, const void* ctx, const void* c_row,
                               const void* c_slot, const void* r_s0, const void* s_mask, const void* acc,
                               const void* y, int st, const void* table, int64_t cap, int probes, int shift,
                               const void* pw, int64_t gmul, int64_t g_const, int n, void* count, int cr,
                               cudaStream_t stream) {
  if (cr <= 0) return 0;
  if (n < 1 || n > kMaxContext || probes < 1 || (cap & (cap - 1)) || shift < 0 || shift > 63) return -1;
  return lmk_launch(draft_override_kernel, dim3((unsigned)((cr + 127) / 128)), dim3(128), 0, stream,
                    (int64_t*)drafts, drafts_stride, j, (const int64_t*)ctx, (const int64_t*)c_row,
                    (const int64_t*)c_slot, (const int64_t*)r_s0, (const int64_t*)s_mask, (const int64_t*)acc,
                    (const int64_t*)y, st, (const int64_t*)table, cap, probes, shift, (const int64_t*)pw, gmul,
                    g_const, n, (unsigned long long*)count, cr);
}
