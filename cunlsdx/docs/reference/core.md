# `core`: batch layout and memory helpers

**Namespace** `cunlsdx` · **Headers** `cunlsdx/core/items.h` (host and device),
`cunlsdx/core/memory.cuh`

`FactorItems` is the batch layout factors write and the normal equations read: residuals,
Jacobians and state pointers of many residual blocks. The memory helpers are the load and store
patterns that let memory-bound factor kernels reach copy bandwidth.

## At a glance

| Name | Header | What it is |
|---|---|---|
| [`FactorItems`](#factoritems) | `items.h` | Residuals, Jacobians and state pointers of a batch of items |
| [`LoadReadOnly`](#loadreadonly) | `memory.cuh` | A read through the read-only cache where that is legal |
| [`Load16`](#load16) | `memory.cuh` | 16 floats into registers, as four vector loads |
| [`Store16`](#store16) | `memory.cuh` | 16 floats from registers, as four vector stores |
| [`LoadsBarrier`](#loadsbarrier) | `memory.cuh` | Keeps a kernel's loads together before a branch |
| [`WriteWarpRows`](#writewarprows) | `memory.cuh` | Coalesced stores of one row per lane through shared memory |
| `CUNLSDX_HD` | `items.h` | `__host__ __device__` under a CUDA compiler, else empty |
| `CUNLSDX_INPUTS_IN_GLOBAL_MEMORY` | `memory.cuh` | Define it when every input is in global memory |

## `FactorItems`

A batch has N factors (measurements). Each factor reads B states and produces m residuals,
whose Jacobian has J columns (the sum of the states' tangent sizes). One evaluation covers n
**items**: item t evaluates factor f(t) at its own B states and writes its own rows.

| Field | Meaning |
|---|---|
| `int num_items` | n: items to evaluate |
| `int num_factors` | N: factors (measurements) in the batch |
| `const int *factor_ids` | n entries: f(t) per item; or `nullptr` for f(t) = t % N (n = kN evaluates the batch k times) |
| `float const *const *state_pointers` | n · B pointers: state b of item t is `state_pointers[t * B + b]`, pointing to the state's ambient floats |
| `float *residuals` | n · m floats: residual r of item t is `residuals[t * m + r]` |
| `float *jacobians` | n · m · J floats, or `nullptr` when not requested: entry (r, c) of item t is `jacobians[(t * m + r) * J + c]`, columns state by state |

Measurements are indexed by f(t); everything else is indexed by t. cuNLS's
`FactorBatch::Evaluate` uses the same contract, so cuNLS batches, cuNLSDx functions and user
kernels interoperate.

### `Factor`

```cpp
CUNLSDX_HD int Factor(int item) const;
```

| Parameter | | Meaning |
|---|---|---|
| `item` | in | The item, in [0, `num_items`) |

**Returns** the factor (measurement) the item evaluates: `factor_ids[item]`, or
`item % num_factors` when there are no factor ids.

## Memory helpers

### `LoadReadOnly`

```cpp
template <typename T> __device__ T LoadReadOnly(const T *p);
```

Reads `*p` through the read-only data cache (`__ldg`) when `p` points to global memory, and
with a plain load otherwise (`__ldg` on another address space is CUDA error 717). Every
read-only load in cuNLSDx goes through it, so inputs may live in registers, local, shared or
global memory.

The address-space test costs up to ~20% in latency-bound kernels. If every input pointer is in
global memory, define `CUNLSDX_INPUTS_IN_GLOBAL_MEMORY` (cuNLS does) to skip it.

| Parameter | | Meaning |
|---|---|---|
| `T` | template | Any type `__ldg` supports (`float`, `float2`, `float4`, `int`, ...) |
| `p` | in | The address, in any memory space |

**Returns** `*p`.

### `Load16`

```cpp
__device__ void Load16(const float *p, float (&v)[16]);
```

Loads 16 floats (a 4 x 4 matrix) into registers. It uses four 16-byte vector loads when `p` is
16-byte aligned, which is always true for `cudaMalloc`'d batches of 16-float elements, and
scalar loads otherwise.

| Parameter | | Meaning |
|---|---|---|
| `p` | in | 16 floats, in any memory space |
| `v` | out | The 16 values |

### `Store16`

```cpp
__device__ void Store16(float *p, const float (&v)[16]);
```

Stores 16 floats from registers, as four 16-byte vector stores when `p` is aligned. Compute a
16-float result (SE(3), Sim(3), SL(4)) into a local array and store it with `Store16`:
per-float stores to global memory reach only 38–66% of copy bandwidth.

| Parameter | | Meaning |
|---|---|---|
| `p` | out | 16 floats of destination |
| `v` | in | The 16 values |

### `LoadsBarrier`

```cpp
template <int N> __device__ void LoadsBarrier(const float (&v)[N]);
```

Makes every value in `v` available at this point, and emits no instruction. Call it after
issuing all of a kernel's loads, before a rarely taken branch (a singularity check, a slow
path). Otherwise the compiler may sink some loads past the branch, and each thread then pays two
memory round trips instead of one.

| Parameter | | Meaning |
|---|---|---|
| `N` | template | Number of values |
| `v` | in | The loaded values |

### `WriteWarpRows`

```cpp
template <int kMaxColumns, int kRowStride>
__device__ void WriteWarpRows(float *stage, int lane, const float *values, int n, int count,
                              float *dst, size_t item_stride);
```

Coalesced stores of one row of n floats per lane, for a warp's `count` consecutive items. Each
lane stages its row in shared memory; then the warp stores the rows, with consecutive lanes on
consecutive addresses. All 32 lanes call it. Use it for results whose size is not 16 (3 x 3
rotations, residual rows).

| Parameter | | Meaning |
|---|---|---|
| `kMaxColumns` | template | Upper bound of n known at compile time (unrolls the staging) |
| `kRowStride` | template | Floats between staged rows (≥ `kMaxColumns`; `kMaxColumns + 1` avoids bank conflicts) |
| `stage` | in, out | This warp's shared memory, 32 · `kRowStride` floats |
| `lane` | in | The calling lane, 0–31; lane k holds the row of item k |
| `values` | in | `n` floats: this lane's row |
| `n` | in | Floats per row |
| `count` | in | Items (lanes) whose rows are stored, ≤ 32 |
| `dst` | out | Destination of lane 0's row; lane k's row goes to `dst + k * item_stride` |
| `item_stride` | in | Floats between consecutive items' rows in `dst` |
