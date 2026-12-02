# `normal`: normal equations

**Namespace** `cunlsdx::normal` · **Header** `cunlsdx/normal/assembly.cuh`

Builds the Gauss-Newton normal equations H δ = −g, with H = Σ JᵀJ and g = Σ Jᵀr, one residual
block (item) at a time. Entries go directly into the storage your linear solver takes: dense,
CSR or BSR. This is where cuNLSDx stops and the linear solver starts. The module also gives the
step curvatures (δᵀHδ and δᵀ diag(H) δ) that LM step control needs.

## Conventions

- **Item**: one residual block, with `num_residuals` residuals and a row-major Jacobian. The
  columns go state by state: `state_tangent_sizes[b]` columns for state slot b, so
  J = Σ `state_tangent_sizes` columns in all. Apply any robust loss first (`loss::ApplyLoss`).
- **State offsets**: state slot b starts at row and column `state_offsets[b]` of H. A negative
  offset marks a fixed state, which has no rows or columns.
- **Zero first**: accumulation adds, so zero H and g before each linearization.
- **Both triangles**: off-diagonal item entries go to both triangles, unless a `View` keeps only
  one.

## At a glance

| Name | What it is |
|---|---|
| [`View`](#view) | Which triangle of H a storage keeps |
| [`DenseStorage`](#densestorage) | Row-major n x n H and g |
| [`BsrStorage`](#bsrstorage) | Block sparse rows with square tiles |
| [`CsrStorage`](#csrstorage) | Scalar CSR (BSR with 1 x 1 tiles), as cuDSS takes it |
| [Storage interface](#storage-interface) | `HessianEntry`, `GradientEntry`: write your own storage |
| [`AccumulateItemWarp`](#accumulateitemwarp) | Adds an item with a warp (the default) |
| [`AccumulateItem`](#accumulateitem) | Adds an item on one thread |
| [`WarpStageFloats`](#warpstagefloats), `kMaxWarpStageFloats` | Shared memory per warp |
| [`FindWriteOffsets`](#findwriteoffsets) | Sparse write offsets of an item, once per pattern |
| [`FindTileInRow`](#findtileinrow) | One tile's position in a pattern row |
| [`StepCurvatureRow`](#stepcurvaturerow) | One row's share of δᵀHδ and δᵀ diag(H) δ |

| Storage | Layout | Typical solvers |
|---|---|---|
| `DenseStorage` | row-major n x n | cuSolverDx `potrf` / `posv`, Warp `tile_cholesky` |
| `BsrStorage` | square s x s tiles, row-major within a tile | Warp `BsrMatrix`, cuSPARSE BSR, AmgX block CSR |
| `CsrStorage` | scalar CSR, base zero, 32- or 64-bit offsets | cuDSS (`cudssMatrixCreateCsr`), cuSOLVER, AmgX |

## Storages

### `View`

```cpp
enum class View : int { kFull = 0, kLower = 1, kUpper = 2 };
```

| Value | Keeps |
|---|---|
| `kFull` | Every entry |
| `kLower` | Entries with row ≥ column (half the atomics) |
| `kUpper` | Entries with row ≤ column |

BSR selects whole tiles, and keeps diagonal tiles entire.

### `DenseStorage`

Row-major n x n H and its gradient g, for one system. Build one per item, in the accumulating
kernel.

| Field | Meaning |
|---|---|
| `const int *state_offsets` | One per state slot of the item: its first row and column in H (negative: fixed) |
| `float *hessian` | H, n x n, row-major |
| `int leading_dimension` | Floats between consecutive rows of H (n for a packed matrix) |
| `float *gradient` | g, n floats |
| `View view` | Which triangle to keep (default `kFull`) |

H is symmetric, so a column-major solver reads the same matrix. For a column-major lower
triangle, use `kUpper`.

### `BsrStorage`

```cpp
template <typename Offset> struct BsrStorage;
```

Block sparse rows with square `tile_size` x `tile_size` tiles, row-major within a tile.

| Field | Meaning |
|---|---|
| `const int *state_offsets` | One per state slot of the item: its first scalar row and column (negative: fixed) |
| `int num_states` | State slots per item |
| `int tile_size` | Tile side s (1: scalar CSR) |
| `const Offset *row_offsets` | Tile rows + 1 offsets of the pattern (`int`, or `long long` for 64-bit offsets) |
| `const int *write_offsets` | The item's `num_states x num_states` table from `FindWriteOffsets` |
| `float *tile_values` | s x s tiles in pattern order |
| `float *gradient` | g, one entry per scalar row |
| `View view` | Which triangle to keep (default `kFull`) |

Requirements:

- `tile_size` divides every free state's tangent size and offset. For example, s = 3 works with
  poses of 6 and points of 3.
- The pattern is sorted within each tile row.
- Every tile row of a state holds the same tile columns. A pattern built from the factors'
  state blocks does.

Building the pattern is host work (for example `warp.sparse.bsr_from_triplets`).

### `CsrStorage`

```cpp
template <typename Offset>
__device__ BsrStorage<Offset> CsrStorage(const int *state_offsets, int num_states,
                                         const Offset *row_offsets, const int *write_offsets,
                                         float *values, float *gradient,
                                         View view = View::kFull);
```

Scalar CSR, base zero, as cuDSS takes it (`cudssMatrixCreateCsr`, any view): a `BsrStorage`
with 1 x 1 tiles.

| Parameter | | Meaning |
|---|---|---|
| `Offset` | template | Type of `row_offsets`: `int` or `long long` |
| `state_offsets` | in | One per state slot of the item: its first row and column (negative: fixed) |
| `num_states` | in | State slots per item |
| `row_offsets` | in | Rows + 1 offsets of the CSR pattern |
| `write_offsets` | in | The item's table from `FindWriteOffsets` (with `tile_size = 1`) |
| `values` | out | The CSR values, in pattern order (zeroed beforehand) |
| `gradient` | out | g, one entry per row (zeroed beforehand) |
| `view` | in | Which triangle the pattern holds |

**Returns** the storage.

### Storage interface

Any type with these two members works with `AccumulateItem` and `AccumulateItemWarp`.
`DenseStorage` and `BsrStorage` implement them:

```cpp
__device__ float *HessianEntry(int a, int i, int b, int j) const;
__device__ float *GradientEntry(int a, int i) const;
```

| Parameter | | Meaning |
|---|---|---|
| `a` | in | State slot of the row, in [0, the item's number of states) |
| `i` | in | Row within state a's tangent |
| `b` | in | State slot of the column |
| `j` | in | Column within state b's tangent |

**Returns** the entry's address, or `nullptr` when the storage does not keep it (a fixed state,
or the triangle the view leaves out).

## Accumulation

### `AccumulateItemWarp`

```cpp
template <typename Storage>
__device__ void AccumulateItemWarp(const float *jacobian, const float *residuals,
                                   int num_residuals, int num_states,
                                   const int *state_tangent_sizes, float *stage, int lane,
                                   const Storage &storage);
template <typename Storage>
__device__ void AccumulateItemWarp(const FactorItems &items, int item, int num_residuals,
                                   int num_states, const int *state_tangent_sizes,
                                   float *stage, int lane, const Storage &storage);
```

Adds one item's JᵀJ to H and Jᵀr to g with the 32 lanes of a warp. This is the default way to
build the normal equations: 4x to 28x faster than a thread per item for 12-column items.

How it works:

- All 32 lanes call it with the same item, so exit per warp, not per lane.
- The lanes load the item into `stage` with coalesced loads.
- They split the J(J + 1)/2 Hessian and J gradient entries among them, each written with an
  `atomicAdd`.

| Parameter | | Meaning |
|---|---|---|
| `Storage` | template | `DenseStorage`, `BsrStorage`, or your own (see [Storage interface](#storage-interface)) |
| `jacobian` | in | `num_residuals x J` floats, row-major, columns state by state |
| `residuals` | in | `num_residuals` floats |
| `items`, `item` | in | Second form: the batch ([`FactorItems`](core.md#factoritems), with Jacobians) and the item, the same for all lanes |
| `num_residuals` | in | Residuals of the item |
| `num_states` | in | State slots of the item |
| `state_tangent_sizes` | in | `num_states` entries: the tangent size of each state slot |
| `stage` | in, out | This warp's own shared memory, at least `WarpStageFloats(num_residuals, J)` floats; free for the warp's next item once the call returns |
| `lane` | in | The calling lane, 0–31 |
| `storage` | in | Where the entries go; its arrays are updated (zero them first) |

### `AccumulateItem`

```cpp
template <bool kAtomic, typename Storage>
__device__ void AccumulateItem(const float *jacobian, const float *residuals, int num_residuals,
                               int num_states, const int *state_tangent_sizes,
                               const Storage &storage);
template <bool kAtomic, typename Storage>
__device__ void AccumulateItem(const FactorItems &items, int item, int num_residuals,
                               int num_states, const int *state_tangent_sizes,
                               const Storage &storage);
```

The same sum on the calling thread, with O(num_residuals · J²) work. Use it for tiny Jacobians,
or when the caller already runs one item per thread.

| Parameter | | Meaning |
|---|---|---|
| `kAtomic` | template | `true`: `atomicAdd`, for threads adding to one system at once. `false`: plain adds, one thread per system |
| `Storage` | template | As above |
| `jacobian`, `residuals`, `items`, `item`, `num_residuals`, `num_states`, `state_tangent_sizes`, `storage` | in | As for `AccumulateItemWarp` |

### `WarpStageFloats`

```cpp
__host__ __device__ constexpr int WarpStageFloats(int num_residuals, int num_columns);
constexpr int kMaxWarpStageFloats = WarpStageFloats(15, 30);  // 465
```

| Parameter | | Meaning |
|---|---|---|
| `num_residuals` | in | Residuals of the item |
| `num_columns` | in | Jacobian columns J of the item |

**Returns** num_residuals · (J + 1): the shared-memory floats `AccumulateItemWarp` needs per warp.
`kMaxWarpStageFloats` fits every built-in factor; the largest is the SL(4) between factor.

## Sparse write offsets

### `FindWriteOffsets`

```cpp
template <typename Offset>
__device__ void FindWriteOffsets(int num_states, const int *state_offsets, int tile_size,
                                 const Offset *row_offsets, const int *column_indices,
                                 int *write_offsets);
```

Fills one item's `write_offsets` table, which `BsrStorage` and `CsrStorage` read. Run it once per
pattern (a thread per item), not per iteration. It requires a pattern at state granularity: every
tile row of a state holds the same tile columns.

| Parameter | | Meaning |
|---|---|---|
| `Offset` | template | Type of `row_offsets` (`int` or `long long`) |
| `num_states` | in | State slots of the item |
| `state_offsets` | in | `num_states` entries: each slot's first scalar row and column (negative: fixed) |
| `tile_size` | in | Tile side s of the pattern (1 for CSR) |
| `row_offsets` | in | Tile rows + 1 offsets of the pattern |
| `column_indices` | in | Tile column of each stored tile, sorted within each row |
| `write_offsets` | out | `num_states x num_states` ints; see below |

Entry a · num_states + b of `write_offsets` is where state b's first tile sits in state a's
first tile row, counted from the row's start. It is −1 for a fixed state, or for a block the
pattern does not hold.

### `FindTileInRow`

```cpp
template <typename Offset>
__device__ int FindTileInRow(const Offset *row_offsets, const int *column_indices,
                             int tile_row, int tile_column);
```

A binary search for one tile column in one tile row of a sorted pattern.

| Parameter | | Meaning |
|---|---|---|
| `row_offsets` | in | Tile rows + 1 offsets of the pattern |
| `column_indices` | in | Tile column of each stored tile, sorted within each row |
| `tile_row` | in | The row to search |
| `tile_column` | in | The column to find |

**Returns** its position counted from the row's start, or −1 if the row does not hold it.

## Step curvature

### `StepCurvatureRow`

```cpp
struct StepCurvature { float curvature; float diagonal_curvature; };
__device__ StepCurvature StepCurvatureRow(const float *hessian_row, int size, const float *step,
                                          int row);
```

One row's share of the step curvatures that LM step control needs, for a dense undamped H. Sum
the rows (a thread per row, then a reduction) into `step::StepMeasurements::step_curvature` and
`step_diagonal_curvature`. Sparse engines compute the same sums from their own storage.

| Parameter | | Meaning |
|---|---|---|
| `hessian_row` | in | `size` floats: row `row` of the undamped H |
| `size` | in | Unknowns of the system |
| `step` | in | `size` floats: the step δ |
| `row` | in | The row, in [0, size) |

**Returns** `curvature` = δ_row (Hδ)_row and `diagonal_curvature` = δ_row² H_row,row.
